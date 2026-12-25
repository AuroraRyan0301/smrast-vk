// Part of VkLayer_SMRAST_calllog (layer_wsi)
#include "layer_internal.h"

#pragma GCC visibility push(hidden)
namespace smrast::capture::layer {

void destroy_virtual_swapchain_resources(DevData* dd, VkDevice d, VkSwapchainKHR sc, ScInfo& si) {
    if (dd->DeviceWaitIdle) dd->DeviceWaitIdle(d);
    for (VkFence f : si.v_slot_fences) { if (f && dd->DestroyFence) dd->DestroyFence(d, f, nullptr); }
    for (VkImage im : si.images) { if (im && dd->DestroyImage) dd->DestroyImage(d, im, nullptr); }
    for (VkDeviceMemory m : si.v_mems) { if (m && dd->FreeMemory) dd->FreeMemory(d, m, nullptr); }
    si.v_slot_fences.clear(); si.images.clear(); si.v_mems.clear();
    delete reinterpret_cast<uint64_t*>(sc);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSwapchainKHR(
    VkDevice d, const VkSwapchainCreateInfoKHR* ci, const VkAllocationCallbacks* c, VkSwapchainKHR* out) {
    DevData* dd = get_dev(d);
    if (!g_sm_calllog_enabled || !ci) return dd->CreateSwapchainKHR(d, ci, c, out);

    // Zero-Xvfb-overhead GPU-only Virtual Headless Swapchain (SMRAST_CALLLOG_HEADLESS_WSI=1):
    // Eliminates the ~40ms/frame Xvfb software framebuffer readback stall in vkQueuePresentKHR
    // while keeping 100% identical DEVICE_LOCAL swapchain images, 3-frame GPU fence pacing,
    // ground-truth live_frames PPM readback, and identical SmCallLog replay records!
    if (dd->headless_wsi && out && dd->CreateImage && dd->GetImageMemoryRequirements &&
        dd->AllocateMemory && dd->BindImageMemory && dd->CreateFence) {
        const uint32_t img_cnt = std::max<uint32_t>(3u, std::min<uint32_t>(ci->minImageCount, 6u));
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        if (ci->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) {
            ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        }
        VkImageFormatListCreateInfo fmt_list{};
        std::vector<VkFormat> fmt_vec;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                const auto* src_fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(n);
                if (src_fl->viewFormatCount > 0 && src_fl->pViewFormats) {
                    fmt_vec.assign(src_fl->pViewFormats, src_fl->pViewFormats + src_fl->viewFormatCount);
                    fmt_list.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
                    fmt_list.viewFormatCount = (uint32_t)fmt_vec.size();
                    fmt_list.pViewFormats = fmt_vec.data();
                    ici.pNext = &fmt_list;
                }
                break;
            }
        }
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = ci->imageFormat;
        ici.extent = {ci->imageExtent.width, ci->imageExtent.height, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = std::max<uint32_t>(1u, ci->imageArrayLayers);
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = ci->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = ci->imageSharingMode;
        ici.queueFamilyIndexCount = ci->queueFamilyIndexCount;
        ici.pQueueFamilyIndices = ci->pQueueFamilyIndices;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        ScInfo vsi;
        vsi.format = ci->imageFormat;
        vsi.width = ci->imageExtent.width;
        vsi.height = ci->imageExtent.height;
        vsi.has_transfer_src = true;
        vsi.is_virtual = true;
        vsi.v_next_idx = 0u;
        bool ok = true;
        for (uint32_t i = 0; i < img_cnt && ok; ++i) {
            VkImage im = VK_NULL_HANDLE;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            VkFence fn = VK_NULL_HANDLE;
            if (dd->CreateImage(d, &ici, nullptr, &im) != VK_SUCCESS) { ok = false; break; }
            VkMemoryRequirements mr{};
            dd->GetImageMemoryRequirements(d, im, &mr);
            uint32_t mti = find_mem_type(dd->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
            if (dd->AllocateMemory(d, &mai, nullptr, &mem) != VK_SUCCESS ||
                dd->BindImageMemory(d, im, mem, 0) != VK_SUCCESS) {
                if (mem) dd->FreeMemory(d, mem, nullptr);
                dd->DestroyImage(d, im, nullptr);
                ok = false; break;
            }
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
            if (dd->CreateFence(d, &fci, nullptr, &fn) != VK_SUCCESS) {
                dd->DestroyImage(d, im, nullptr);
                dd->FreeMemory(d, mem, nullptr);
                ok = false; break;
            }
            vsi.images.push_back(im);
            vsi.v_mems.push_back(mem);
            vsi.v_slot_fences.push_back(fn);
        }
        if (ok) {
            // Cleanly wait on retired virtual oldSwapchain fences before handing out new swapchain
            if (ci->oldSwapchain != VK_NULL_HANDLE && dd->WaitForFences) {
                std::vector<VkFence> old_fences;
                {
                    std::lock_guard<std::mutex> lk(dd->res_mtx);
                    auto oit = dd->swapchains.find(ci->oldSwapchain);
                    if (oit != dd->swapchains.end() && oit->second.is_virtual) {
                        old_fences = oit->second.v_slot_fences;
                    }
                }
                if (!old_fences.empty()) {
                    dd->WaitForFences(d, (uint32_t)old_fences.size(), old_fences.data(), VK_TRUE, 5000000000ULL);
                }
            }
            uint64_t* tag = new uint64_t(0x534D575356495254ull);
            VkSwapchainKHR vsc = reinterpret_cast<VkSwapchainKHR>(tag);
            *out = vsc;
            if (dd->has_app_info) {
                VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                    dd->app_name.empty() ? nullptr : dd->app_name.c_str(), dd->app_ver,
                    dd->engine_name.empty() ? nullptr : dd->engine_name.c_str(), dd->engine_ver, dd->api_ver};
                sm_calllog_on_app_info(&ai);
            }
            {
                std::lock_guard<std::mutex> lk(dd->res_mtx);
                dd->swapchains[vsc] = std::move(vsi);
            }
            fprintf(stderr, "[SmCallLog-Layer] Virtual Headless Swapchain created (%ux%u fmt=%d imgs=%u)\n",
                    ci->imageExtent.width, ci->imageExtent.height, (int)ci->imageFormat, img_cnt);
            return VK_SUCCESS;
        }
        for (VkFence f : vsi.v_slot_fences) dd->DestroyFence(d, f, nullptr);
        for (VkImage im : vsi.images) dd->DestroyImage(d, im, nullptr);
        for (VkDeviceMemory m : vsi.v_mems) dd->FreeMemory(d, m, nullptr);
    }

    VkSwapchainCreateInfoKHR sci = *ci;
    if (sci.oldSwapchain != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(sci.oldSwapchain);
        if (it != dd->swapchains.end() && it->second.is_virtual) {
            sci.oldSwapchain = VK_NULL_HANDLE;
        }
    }
    bool added_tsrc = false;
    if ((dd->want_live_dump || g_sm_calllog_enabled) && !(sci.imageUsage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        sci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        added_tsrc = true;
    }
    VkResult r = dd->CreateSwapchainKHR(d, &sci, c, out);
    if (r != VK_SUCCESS && added_tsrc) {
        added_tsrc = false;
        sci.imageUsage = ci->imageUsage;
        r = dd->CreateSwapchainKHR(d, &sci, c, out);
    }
    if (r == VK_SUCCESS && out && *out) {
        if (dd->has_app_info) {
            VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                dd->app_name.empty() ? nullptr : dd->app_name.c_str(), dd->app_ver,
                dd->engine_name.empty() ? nullptr : dd->engine_name.c_str(), dd->engine_ver, dd->api_ver};
            sm_calllog_on_app_info(&ai);
        }
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        ScInfo& si = dd->swapchains[*out];
        si.format = sci.imageFormat;
        si.width = sci.imageExtent.width;
        si.height = sci.imageExtent.height;
        si.has_transfer_src = (sci.imageUsage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
        si.is_virtual = false;
        si.images.clear();
    }
    return r;
}

VKAPI_ATTR void VKAPI_CALL hk_DestroySwapchainKHR(VkDevice d, VkSwapchainKHR sc, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (sc) {
        ScInfo removed;
        std::vector<VkImage> removed_imgs;
        bool was_virtual = false;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            if (it != dd->swapchains.end()) {
                was_virtual = it->second.is_virtual;
                removed_imgs = it->second.images;
                if (was_virtual) removed = std::move(it->second);
                dd->swapchains.erase(it);
            }
        }
        if (g_sm_calllog_enabled) {
            for (VkImage im : removed_imgs) {
                if (im) sm_calllog_on_destroy_obj(SMCL_DESTROY_IMG, (uint64_t)(uintptr_t)im);
            }
        }
        if (was_virtual) {
            destroy_virtual_swapchain_resources(dd, d, sc, removed);
            return;
        }
    }
    dd->DestroySwapchainKHR(d, sc, c);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_GetSwapchainImagesKHR(VkDevice d, VkSwapchainKHR sc, uint32_t* cnt, VkImage* imgs) {
    DevData* dd = get_dev(d);
    {
        bool is_virt = false;
        VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM;
        uint32_t w = 0, h = 0;
        std::vector<VkImage> vimgs;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            if (it != dd->swapchains.end() && it->second.is_virtual) {
                is_virt = true;
                fmt = it->second.format; w = it->second.width; h = it->second.height;
                vimgs = it->second.images;
            }
        }
        if (is_virt) {
            const uint32_t total = (uint32_t)vimgs.size();
            if (!imgs) { *cnt = total; return VK_SUCCESS; }
            const uint32_t n = std::min<uint32_t>(*cnt, total);
            for (uint32_t i = 0; i < n; ++i) imgs[i] = vimgs[i];
            *cnt = n;
            if (g_sm_calllog_enabled) {
                for (uint32_t i = 0; i < n; ++i) {
                    sm_calllog_on_swapchain_image(imgs[i], fmt, w, h);
                    if (sm_calllog_is_snapshot_mode()) {
                        smrast::capture::mid_session_tracker().on_swapchain_img_meta(imgs[i], fmt, w, h, true);
                    }
                }
            }
            return (n < total) ? VK_INCOMPLETE : VK_SUCCESS;
        }
    }
    VkResult r = dd->GetSwapchainImagesKHR(d, sc, cnt, imgs);
    if ((r == VK_SUCCESS || r == VK_INCOMPLETE) && g_sm_calllog_enabled && cnt && imgs) {
        VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM; uint32_t w = 0, h = 0; bool can_tsrc = false;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            if (it != dd->swapchains.end()) {
                fmt = it->second.format; w = it->second.width; h = it->second.height;
                can_tsrc = it->second.has_transfer_src;
                it->second.images.assign(imgs, imgs + *cnt);
            }
        }
        for (uint32_t i = 0; i < *cnt; ++i) {
            sm_calllog_on_swapchain_image(imgs[i], fmt, w, h);
            if (sm_calllog_is_snapshot_mode()) {
                smrast::capture::mid_session_tracker().on_swapchain_img_meta(imgs[i], fmt, w, h, can_tsrc);
            }
        }
    }
    return r;
}

static VkResult virtual_acquire_next_image(DevData* dd, VkDevice d, VkSwapchainKHR sc,
                                           VkSemaphore sem, VkFence fence, uint32_t* pImgIdx) {
    uint32_t idx = 0u;
    VkFence slot_fence = VK_NULL_HANDLE;
    VkQueue acq_q = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(sc);
        if (it == dd->swapchains.end() || !it->second.is_virtual || it->second.images.empty()) {
            return VK_ERROR_OUT_OF_DATE_KHR;
        }
        idx = it->second.v_next_idx;
        it->second.v_next_idx = (idx + 1u) % (uint32_t)it->second.images.size();
        if (idx < it->second.v_slot_fences.size()) slot_fence = it->second.v_slot_fences[idx];
        acq_q = dd->default_gfx_q;
    }
    if (slot_fence && dd->WaitForFences) {
        dd->WaitForFences(d, 1, &slot_fence, VK_TRUE, UINT64_MAX);
    }
    if ((sem || fence) && acq_q && dd->QueueSubmit) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        if (sem) {
            si.signalSemaphoreCount = 1u;
            si.pSignalSemaphores = &sem;
        }
        std::lock_guard<std::mutex> hlk(dd->headless_q_mtx);
        dd->QueueSubmit(acq_q, 1u, &si, fence);
    }
    if (pImgIdx) *pImgIdx = idx;
    if (g_sm_calllog_enabled) {
        if (sm_calllog_is_snapshot_mode() && sem) smrast::capture::mid_session_tracker().on_binary_sem_signal(sem);
        sm_calllog_on_acquire_sync((uint64_t)(uintptr_t)sc, idx,
                                   (uint64_t)(uintptr_t)sem, (uint64_t)(uintptr_t)fence, (int32_t)VK_SUCCESS);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_AcquireNextImageKHR(
    VkDevice d, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem, VkFence fence, uint32_t* pImgIdx) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi) {
        bool is_virt = false;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            is_virt = (it != dd->swapchains.end() && it->second.is_virtual);
        }
        if (is_virt) return virtual_acquire_next_image(dd, d, sc, sem, fence, pImgIdx);
    }
    if (!dd->AcquireNextImageKHR) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->AcquireNextImageKHR(d, sc, timeout, sem, fence, pImgIdx);
    if (g_sm_calllog_enabled) {
        if ((r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) && sm_calllog_is_snapshot_mode() && sem) {
            smrast::capture::mid_session_tracker().on_binary_sem_signal(sem);
        }
        sm_calllog_on_acquire_sync((uint64_t)(uintptr_t)sc, pImgIdx ? *pImgIdx : 0u,
                                   (uint64_t)(uintptr_t)sem, (uint64_t)(uintptr_t)fence, (int32_t)r);
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_AcquireNextImage2KHR(
    VkDevice d, const VkAcquireNextImageInfoKHR* info, uint32_t* pImgIdx) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi && info) {
        bool is_virt = false;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(info->swapchain);
            is_virt = (it != dd->swapchains.end() && it->second.is_virtual);
        }
        if (is_virt) return virtual_acquire_next_image(dd, d, info->swapchain, info->semaphore, info->fence, pImgIdx);
    }
    if (!dd->AcquireNextImage2KHR) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->AcquireNextImage2KHR(d, info, pImgIdx);
    if (g_sm_calllog_enabled && info) {
        if ((r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) && sm_calllog_is_snapshot_mode() && info->semaphore) {
            smrast::capture::mid_session_tracker().on_binary_sem_signal(info->semaphore);
        }
        sm_calllog_on_acquire_sync((uint64_t)(uintptr_t)info->swapchain, pImgIdx ? *pImgIdx : 0u,
                                   (uint64_t)(uintptr_t)info->semaphore, (uint64_t)(uintptr_t)info->fence, (int32_t)r);
    }
    return r;
}

#ifdef VK_KHR_present_wait
VKAPI_ATTR VkResult VKAPI_CALL hk_WaitForPresentKHR(
    VkDevice d, VkSwapchainKHR sc, uint64_t presentId, uint64_t timeout) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi) {
        bool is_virt = false;
        VkFence wait_fn = VK_NULL_HANDLE;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            if (it != dd->swapchains.end() && it->second.is_virtual) {
                is_virt = true;
                auto pit = it->second.v_pid_to_slot.find(presentId);
                if (pit != it->second.v_pid_to_slot.end() && pit->second < it->second.v_slot_fences.size()) {
                    wait_fn = it->second.v_slot_fences[pit->second];
                }
            }
        }
        if (is_virt) {
            if (wait_fn && dd->WaitForFences) return dd->WaitForFences(d, 1u, &wait_fn, VK_TRUE, timeout);
            return VK_SUCCESS;
        }
    }
    return dd->WaitForPresentKHR ? dd->WaitForPresentKHR(d, sc, presentId, timeout) : VK_SUCCESS;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL hk_WaitForPresent2KHR(
    VkDevice d, VkSwapchainKHR sc, const SmPresentWait2InfoKHR* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi && info) {
        bool is_virt = false;
        VkFence wait_fn = VK_NULL_HANDLE;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            if (it != dd->swapchains.end() && it->second.is_virtual) {
                is_virt = true;
                auto pit = it->second.v_pid_to_slot.find(info->presentId);
                if (pit != it->second.v_pid_to_slot.end() && pit->second < it->second.v_slot_fences.size()) {
                    wait_fn = it->second.v_slot_fences[pit->second];
                }
            }
        }
        if (is_virt) {
            if (wait_fn && dd->WaitForFences) return dd->WaitForFences(d, 1u, &wait_fn, VK_TRUE, info->timeout);
            return VK_SUCCESS;
        }
    }
    using PfnWfp2 = VkResult (VKAPI_PTR *)(VkDevice, VkSwapchainKHR, const SmPresentWait2InfoKHR*);
    return dd->WaitForPresent2KHR ? reinterpret_cast<PfnWfp2>(dd->WaitForPresent2KHR)(d, sc, info) : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_AcquireFullScreenExclusiveModeEXT(VkDevice d, VkSwapchainKHR sc) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi) {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(sc);
        if (it != dd->swapchains.end() && it->second.is_virtual) return VK_SUCCESS;
    }
    using PfnFse = VkResult (VKAPI_PTR *)(VkDevice, VkSwapchainKHR);
    return dd->AcquireFullScreenExclusiveModeEXT ? reinterpret_cast<PfnFse>(dd->AcquireFullScreenExclusiveModeEXT)(d, sc) : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_ReleaseFullScreenExclusiveModeEXT(VkDevice d, VkSwapchainKHR sc) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi) {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(sc);
        if (it != dd->swapchains.end() && it->second.is_virtual) return VK_SUCCESS;
    }
    using PfnFse = VkResult (VKAPI_PTR *)(VkDevice, VkSwapchainKHR);
    return dd->ReleaseFullScreenExclusiveModeEXT ? reinterpret_cast<PfnFse>(dd->ReleaseFullScreenExclusiveModeEXT)(d, sc) : VK_SUCCESS;
}

#ifdef VK_EXT_swapchain_maintenance1
VKAPI_ATTR VkResult VKAPI_CALL hk_ReleaseSwapchainImagesEXT(
    VkDevice d, const VkReleaseSwapchainImagesInfoEXT* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi && info) {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(info->swapchain);
        if (it != dd->swapchains.end() && it->second.is_virtual) return VK_SUCCESS;
    }
    return dd->ReleaseSwapchainImagesEXT ? dd->ReleaseSwapchainImagesEXT(d, info) : VK_SUCCESS;
}
#endif

#ifdef VK_KHR_shared_presentable_image
VKAPI_ATTR VkResult VKAPI_CALL hk_GetSwapchainStatusKHR(VkDevice d, VkSwapchainKHR sc) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi) {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(sc);
        if (it != dd->swapchains.end() && it->second.is_virtual) return VK_SUCCESS;
    }
    return dd->GetSwapchainStatusKHR ? dd->GetSwapchainStatusKHR(d, sc) : VK_SUCCESS;
}
#endif

static bool is_virtual_swapchain_locked_check(DevData* dd, VkSwapchainKHR sc) {
    if (!dd || !dd->headless_wsi || sc == VK_NULL_HANDLE) return false;
    std::lock_guard<std::mutex> lk(dd->res_mtx);
    auto it = dd->swapchains.find(sc);
    return (it != dd->swapchains.end() && it->second.is_virtual);
}

#ifdef VK_NV_low_latency2
VKAPI_ATTR VkResult VKAPI_CALL hk_SetLatencySleepModeNV(
    VkDevice d, VkSwapchainKHR sc, const VkLatencySleepModeInfoNV* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (is_virtual_swapchain_locked_check(dd, sc)) return VK_SUCCESS;
    return dd->SetLatencySleepModeNV ? dd->SetLatencySleepModeNV(d, sc, info) : VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_LatencySleepNV(
    VkDevice d, VkSwapchainKHR sc, const VkLatencySleepInfoNV* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (is_virtual_swapchain_locked_check(dd, sc)) {
        if (info && info->signalSemaphore != VK_NULL_HANDLE) {
            VkSemaphoreSignalInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, info->signalSemaphore, info->value};
            if (dd->SignalSemaphore) dd->SignalSemaphore(d, &ssi);
            else if (dd->SignalSemaphoreKHR) dd->SignalSemaphoreKHR(d, &ssi);
        }
        return VK_SUCCESS;
    }
    return dd->LatencySleepNV ? dd->LatencySleepNV(d, sc, info) : VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL hk_SetLatencyMarkerNV(
    VkDevice d, VkSwapchainKHR sc, const VkSetLatencyMarkerInfoNV* info) {
    DevData* dd = get_dev(d);
    if (!dd || is_virtual_swapchain_locked_check(dd, sc)) return;
    if (dd->SetLatencyMarkerNV) dd->SetLatencyMarkerNV(d, sc, info);
}
VKAPI_ATTR void VKAPI_CALL hk_GetLatencyTimingsNV(
    VkDevice d, VkSwapchainKHR sc, VkGetLatencyMarkerInfoNV* info) {
    DevData* dd = get_dev(d);
    if (!dd) return;
    if (is_virtual_swapchain_locked_check(dd, sc)) {
        if (info) info->timingCount = 0u;
        return;
    }
    if (dd->GetLatencyTimingsNV) dd->GetLatencyTimingsNV(d, sc, info);
}
#endif

#ifdef VK_EXT_hdr_metadata
VKAPI_ATTR void VKAPI_CALL hk_SetHdrMetadataEXT(
    VkDevice d, uint32_t scCnt, const VkSwapchainKHR* scs, const VkHdrMetadataEXT* meta) {
    DevData* dd = get_dev(d);
    if (!dd) return;
    if (dd->headless_wsi && scs) {
        for (uint32_t i = 0; i < scCnt; ++i) {
            if (is_virtual_swapchain_locked_check(dd, scs[i])) return;
        }
    }
    if (dd->SetHdrMetadataEXT) dd->SetHdrMetadataEXT(d, scCnt, scs, meta);
}
#endif

#ifdef VK_GOOGLE_display_timing
VKAPI_ATTR VkResult VKAPI_CALL hk_GetRefreshCycleDurationGOOGLE(
    VkDevice d, VkSwapchainKHR sc, VkRefreshCycleDurationGOOGLE* props) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (is_virtual_swapchain_locked_check(dd, sc)) {
        if (props) props->refreshDuration = 8333333ull; // 120 Hz nominal
        return VK_SUCCESS;
    }
    return dd->GetRefreshCycleDurationGOOGLE ? dd->GetRefreshCycleDurationGOOGLE(d, sc, props) : VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_GetPastPresentationTimingGOOGLE(
    VkDevice d, VkSwapchainKHR sc, uint32_t* cnt, VkPastPresentationTimingGOOGLE* timings) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (is_virtual_swapchain_locked_check(dd, sc)) {
        if (cnt) *cnt = 0u;
        return VK_SUCCESS;
    }
    return dd->GetPastPresentationTimingGOOGLE ? dd->GetPastPresentationTimingGOOGLE(d, sc, cnt, timings) : VK_SUCCESS;
}
#endif

#ifdef VK_EXT_debug_utils
VKAPI_ATTR VkResult VKAPI_CALL hk_SetDebugUtilsObjectNameEXT(
    VkDevice d, const VkDebugUtilsObjectNameInfoEXT* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi && info && info->objectType == VK_OBJECT_TYPE_SWAPCHAIN_KHR) {
        if (is_virtual_swapchain_locked_check(dd, (VkSwapchainKHR)(uintptr_t)info->objectHandle)) return VK_SUCCESS;
    }
    return dd->SetDebugUtilsObjectNameEXT ? dd->SetDebugUtilsObjectNameEXT(d, info) : VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_SetDebugUtilsObjectTagEXT(
    VkDevice d, const VkDebugUtilsObjectTagInfoEXT* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi && info && info->objectType == VK_OBJECT_TYPE_SWAPCHAIN_KHR) {
        if (is_virtual_swapchain_locked_check(dd, (VkSwapchainKHR)(uintptr_t)info->objectHandle)) return VK_SUCCESS;
    }
    return dd->SetDebugUtilsObjectTagEXT ? dd->SetDebugUtilsObjectTagEXT(d, info) : VK_SUCCESS;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL hk_QueuePresentKHR(VkQueue q, const VkPresentInfoKHR* pi) {
    DevData* dd = get_dev(q);
    if (!g_sm_calllog_enabled || !pi || pi->swapchainCount == 0) return dd->QueuePresentKHR(q, pi);

    VkImage pimg = VK_NULL_HANDLE;
    uint32_t pw = 0, ph = 0;
    VkFormat pfmt = VK_FORMAT_B8G8R8A8_UNORM;
    bool can_tsrc = false;
    bool is_virtual_sc = false;
    VkFence v_slot_fence = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(pi->pSwapchains[0]);
        if (it != dd->swapchains.end()) {
            pw = it->second.width; ph = it->second.height; pfmt = it->second.format;
            can_tsrc = it->second.has_transfer_src;
            is_virtual_sc = it->second.is_virtual;
            uint32_t idx = pi->pImageIndices[0];
            if (idx < it->second.images.size()) pimg = it->second.images[idx];
            if (is_virtual_sc && idx < it->second.v_slot_fences.size()) v_slot_fence = it->second.v_slot_fences[idx];
        }
    }

    std::unordered_map<VkImage, smrast::capture::DepthPassHit> depth_cands;
    bool frame_had_mid_zsnap = false;
    smrast::capture::MainDepthSnapInfo mid_depth_info{};
    bool from_pending_zsnap = false;
    std::string live_path;
    std::string depth_path;
    {
        std::lock_guard<std::mutex> dlk(dd->depth_cand_mtx);
        if (!dd->frame_depth_cands.empty()) {
            depth_cands.swap(dd->frame_depth_cands);
            dd->last_frame_depth_cands = depth_cands;
        } else {
            depth_cands = dd->last_frame_depth_cands;
        }
        if (dd->frame_wrote_zsnap_mid) {
            frame_had_mid_zsnap = true;
            mid_depth_info.w = dd->frame_zsnap_mid_w;
            mid_depth_info.h = dd->frame_zsnap_mid_h;
            mid_depth_info.fmt = dd->frame_zsnap_mid_fmt;
            mid_depth_info.clear_z = dd->frame_zsnap_mid_clear_z;
            mid_depth_info.has_clear = dd->frame_zsnap_mid_has_clear;
            dd->frame_wrote_zsnap_mid = false;
        }
        if (dd->zsnap_pending_valid) {
            from_pending_zsnap = true;
            live_path = std::move(dd->zsnap_pending_rgb_path);
            depth_path = std::move(dd->zsnap_pending_depth_path);
            dd->zsnap_pending_rgb_path.clear();
            dd->zsnap_pending_depth_path.clear();
            dd->zsnap_pending_valid = false;
        }
    }

    uint64_t next_fid = sm_calllog_next_frame_id();
    const bool want_snap = from_pending_zsnap || sm_calllog_should_dump_live_frame_ex(next_fid, live_path, depth_path);
    bool want_rgb = want_snap && !live_path.empty() && (pimg != VK_NULL_HANDLE) && can_tsrc;
    bool want_depth = want_snap && !depth_path.empty();

    const bool was_mid_active = dd->zsnap_mid_active.load(std::memory_order_relaxed);
    if (want_depth) {
        dd->zsnap_active_until_frame.store(next_fid + 120ull, std::memory_order_relaxed);
    }
    const bool zsnap_window_open = (next_fid <= dd->zsnap_active_until_frame.load(std::memory_order_relaxed));
    if (!zsnap_window_open && was_mid_active) {
        dd->zsnap_mid_active.store(false, std::memory_order_release);
    }

    smrast::capture::MainDepthSnapInfo depth_info{};
    if ((want_depth || zsnap_window_open) && sm_calllog_is_snapshot_mode()) {
        (void)smrast::capture::mid_session_tracker().pick_main_scene_depth(depth_cands, pw, ph, depth_info);
    }

    bool mid_buf_ready = false;
    bool mid_can_fit_cur = false;
    if (zsnap_window_open && sm_calllog_is_snapshot_mode() && depth_info.img != VK_NULL_HANDLE) {
        const uint32_t dbpp = smrast::capture::depth_format_bytes_per_pixel(depth_info.fmt);
        const VkDeviceSize dbytes = static_cast<VkDeviceSize>(depth_info.w) *
                                    static_cast<VkDeviceSize>(depth_info.h) * dbpp;
        mid_can_fit_cur = (dbpp > 0u && dbytes > 0ull && dbytes <= DevData::kZsnapMidBufSize);
        if (mid_can_fit_cur) {
            mid_buf_ready = ensure_zsnap_mid_buf(dd);
            if (mid_buf_ready) {
                {
                    std::lock_guard<std::mutex> zlk(dd->zsnap_mid_mtx);
                    uint32_t found_idx = DevData::kZsnapRecentTargetCap;
                    for (uint32_t i = 0u; i < dd->zsnap_recent_target_cnt; ++i) {
                        if (dd->zsnap_recent_targets[i] == depth_info.img) {
                            found_idx = i;
                            break;
                        }
                    }
                    if (found_idx == DevData::kZsnapRecentTargetCap) {
                        const uint32_t ins = std::min<uint32_t>(dd->zsnap_recent_target_cnt, DevData::kZsnapRecentTargetCap - 1u);
                        for (uint32_t i = ins; i > 0u; --i) {
                            dd->zsnap_recent_targets[i] = dd->zsnap_recent_targets[i - 1u];
                        }
                        dd->zsnap_recent_targets[0] = depth_info.img;
                        if (dd->zsnap_recent_target_cnt < DevData::kZsnapRecentTargetCap) {
                            ++dd->zsnap_recent_target_cnt;
                        }
                    } else if (found_idx > 0u) {
                        VkImage tmp = dd->zsnap_recent_targets[found_idx];
                        for (uint32_t i = found_idx; i > 0u; --i) {
                            dd->zsnap_recent_targets[i] = dd->zsnap_recent_targets[i - 1u];
                        }
                        dd->zsnap_recent_targets[0] = tmp;
                    }
                    dd->zsnap_target_w = depth_info.w;
                    dd->zsnap_target_h = depth_info.h;
                    dd->zsnap_target_fmt = depth_info.fmt;
                    dd->zsnap_target_prev_draws = depth_info.draws;
                    if (depth_info.has_clear) {
                        dd->zsnap_target_clear_z = depth_info.clear_z;
                        dd->zsnap_target_has_clear = true;
                    }
                }
                dd->zsnap_mid_active.store(true, std::memory_order_release);
            }
        }
    }

    if (want_depth && !from_pending_zsnap && !was_mid_active && !frame_had_mid_zsnap &&
        mid_buf_ready && mid_can_fit_cur && depth_info.img != VK_NULL_HANDLE) {
        {
            std::lock_guard<std::mutex> dlk(dd->depth_cand_mtx);
            dd->zsnap_pending_rgb_path = std::move(live_path);
            dd->zsnap_pending_depth_path = std::move(depth_path);
            dd->zsnap_pending_valid = true;
        }
        want_rgb = false;
        want_depth = false;
    }

    bool use_mid_zsnap_buf = false;
    if (want_depth && frame_had_mid_zsnap && mid_depth_info.w > 0u && mid_depth_info.h > 0u) {
        const uint32_t mbpp = smrast::capture::depth_format_bytes_per_pixel(mid_depth_info.fmt);
        const VkDeviceSize mbytes = static_cast<VkDeviceSize>(mid_depth_info.w) *
                                    static_cast<VkDeviceSize>(mid_depth_info.h) * mbpp;
        bool has_buf = false;
        {
            std::lock_guard<std::mutex> zlk(dd->zsnap_mid_mtx);
            has_buf = (dd->zsnap_mid_buf != VK_NULL_HANDLE);
            if (!mid_depth_info.has_clear) {
                if (depth_info.has_clear && depth_info.w == mid_depth_info.w &&
                    depth_info.h == mid_depth_info.h && depth_info.fmt == mid_depth_info.fmt) {
                    mid_depth_info.has_clear = true;
                    mid_depth_info.clear_z = depth_info.clear_z;
                } else if (dd->zsnap_target_has_clear && dd->zsnap_target_w == mid_depth_info.w &&
                           dd->zsnap_target_h == mid_depth_info.h && dd->zsnap_target_fmt == mid_depth_info.fmt) {
                    mid_depth_info.has_clear = true;
                    mid_depth_info.clear_z = dd->zsnap_target_clear_z;
                }
            }
        }
        if (has_buf && mbpp > 0u && mbytes > 0ull && mbytes <= DevData::kZsnapMidBufSize) {
            use_mid_zsnap_buf = true;
        }
    }

    const smrast::capture::MainDepthSnapInfo* active_depth_ptr = nullptr;
    if (want_depth) {
        if (use_mid_zsnap_buf) active_depth_ptr = &mid_depth_info;
        else if (depth_info.img != VK_NULL_HANDLE) active_depth_ptr = &depth_info;
    }

    bool wrote_empty_depth = false;
    if (want_depth && !want_rgb && active_depth_ptr == nullptr) {
        smrast::capture::SmzHeader empty_hdr{};
        std::memcpy(empty_hdr.magic, "SMZ1", 4);
        smrast::capture::write_live_smz_atomic(depth_path, empty_hdr, nullptr);
        wrote_empty_depth = true;
    }

    const bool do_live_dump = want_rgb || (want_depth && active_depth_ptr != nullptr);

    uint64_t tp_drv0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
    VkResult r = VK_SUCCESS;
    if (is_virtual_sc) {
        std::vector<VkFence> app_present_fences;
        uint64_t app_present_id = 0ull;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(pi->pNext); n; n = n->pNext) {
#ifdef VK_EXT_swapchain_maintenance1
            if (n->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
                const auto* pf = reinterpret_cast<const VkSwapchainPresentFenceInfoEXT*>(n);
                if (pf->pFences) {
                    for (uint32_t i = 0; i < pf->swapchainCount; ++i) {
                        if (pf->pFences[i]) app_present_fences.push_back(pf->pFences[i]);
                    }
                }
            }
#endif
#ifdef VK_KHR_present_id
            if (n->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
                const auto* pid = reinterpret_cast<const VkPresentIdKHR*>(n);
                if (pid->swapchainCount > 0 && pid->pPresentIds && pid->pPresentIds[0] != 0ull) {
                    app_present_id = pid->pPresentIds[0];
                }
            }
#endif
        }
        if (app_present_id != 0ull) {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(pi->pSwapchains[0]);
            if (it != dd->swapchains.end() && it->second.is_virtual) {
                uint32_t slot_idx = pi->pImageIndices ? pi->pImageIndices[0] : 0u;
                it->second.v_pid_to_slot[app_present_id] = slot_idx;
                if (app_present_id > it->second.v_last_present_id) it->second.v_last_present_id = app_present_id;
                if (it->second.v_pid_to_slot.size() > 32u) {
                    uint64_t cutoff = (it->second.v_last_present_id > 16u) ? (it->second.v_last_present_id - 16u) : 0ull;
                    for (auto mit = it->second.v_pid_to_slot.begin(); mit != it->second.v_pid_to_slot.end(); ) {
                        if (mit->first < cutoff) mit = it->second.v_pid_to_slot.erase(mit);
                        else ++mit;
                    }
                }
            }
        }
        if (v_slot_fence && dd->ResetFences) dd->ResetFences(dd->device, 1u, &v_slot_fence);
        VkSemaphore live_done_sem = VK_NULL_HANDLE;
        const bool dumped_async = do_live_dump &&
            enqueue_live_frame_dump(dd, q,
                                    want_rgb ? pimg : VK_NULL_HANDLE,
                                    want_rgb ? pw : 0u, want_rgb ? ph : 0u, pfmt,
                                    want_rgb ? live_path : std::string{},
                                    pi->waitSemaphoreCount, pi->pWaitSemaphores, &live_done_sem,
                                    active_depth_ptr,
                                    want_depth ? depth_path : std::string{},
                                    use_mid_zsnap_buf);
        if (!dumped_async && want_depth && !wrote_empty_depth) {
            smrast::capture::SmzHeader empty_hdr{};
            std::memcpy(empty_hdr.magic, "SMZ1", 4);
            smrast::capture::write_live_smz_atomic(depth_path, empty_hdr, nullptr);
        }
        VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        VkPipelineStageFlags live_wstage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        std::vector<VkPipelineStageFlags> wstages;
        if (dumped_async && live_done_sem) {
            sub.waitSemaphoreCount = 1u;
            sub.pWaitSemaphores = &live_done_sem;
            sub.pWaitDstStageMask = &live_wstage;
        } else if (pi->waitSemaphoreCount > 0 && pi->pWaitSemaphores) {
            wstages.assign(pi->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            sub.waitSemaphoreCount = pi->waitSemaphoreCount;
            sub.pWaitSemaphores = pi->pWaitSemaphores;
            sub.pWaitDstStageMask = wstages.data();
        }
        {
            std::lock_guard<std::mutex> hlk(dd->headless_q_mtx);
            r = dd->QueueSubmit(q, 1u, &sub, v_slot_fence);
            if (r == VK_SUCCESS) {
                for (VkFence af : app_present_fences) {
                    VkSubmitInfo empty_sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    dd->QueueSubmit(q, 1u, &empty_sub, af);
                }
            }
        }
        if (pi->pResults) {
            for (uint32_t i = 0; i < pi->swapchainCount; ++i) pi->pResults[i] = r;
        }
    } else {
        VkSemaphore live_done_sem = VK_NULL_HANDLE;
        const bool dumped_async = do_live_dump &&
            enqueue_live_frame_dump(dd, q,
                                    want_rgb ? pimg : VK_NULL_HANDLE,
                                    want_rgb ? pw : 0u, want_rgb ? ph : 0u, pfmt,
                                    want_rgb ? live_path : std::string{},
                                    pi->waitSemaphoreCount, pi->pWaitSemaphores, &live_done_sem,
                                    active_depth_ptr,
                                    want_depth ? depth_path : std::string{},
                                    use_mid_zsnap_buf);
        if (!dumped_async && want_depth && !wrote_empty_depth) {
            smrast::capture::SmzHeader empty_hdr{};
            std::memcpy(empty_hdr.magic, "SMZ1", 4);
            smrast::capture::write_live_smz_atomic(depth_path, empty_hdr, nullptr);
        }
        if (dumped_async && live_done_sem) {
            VkPresentInfoKHR pi2 = *pi;
            pi2.waitSemaphoreCount = 1u;
            pi2.pWaitSemaphores = &live_done_sem;
            r = dd->QueuePresentKHR(q, &pi2);
        } else {
            r = dd->QueuePresentKHR(q, pi);
        }
    }
    uint64_t tp_drv1 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
    if (__builtin_expect(dd->profile_cap, 0)) {
        dd->prof_pres_drv_ns.fetch_add(tp_drv1 - tp_drv0, std::memory_order_relaxed);
    }

    // Emit canonical binary-semaphore Present sync record (P0-04)
    {
        std::vector<uint64_t> wsems;
        if (pi->waitSemaphoreCount > 0 && pi->pWaitSemaphores) {
            wsems.reserve(pi->waitSemaphoreCount);
            for (uint32_t i = 0; i < pi->waitSemaphoreCount; ++i)
                wsems.push_back((uint64_t)(uintptr_t)pi->pWaitSemaphores[i]);
        }
        sm_calllog_on_present_sync((uint64_t)(uintptr_t)q, (uint64_t)(uintptr_t)pi->pSwapchains[0],
                                   pi->pImageIndices ? pi->pImageIndices[0] : 0u,
                                   wsems.empty() ? nullptr : wsems.data(), (uint32_t)wsems.size(), (int32_t)r);
    }

    if (dd->lockstep && sm_calllog_is_recording()) {
        dd->QueueWaitIdle(q);
    }

    // Flush any timeline-parked submits whose dependencies are now satisfied; only force-drain stale orphans (>=4 frames old)
    {
        std::lock_guard<std::mutex> slk(dd->submit_mtx);
        flush_ready_submits_locked(dd);
        if (!dd->pending_submits.empty()) {
            bool any_forced = false;
            for (size_t i = 0; i < dd->pending_submits.size(); ) {
                const auto& ps = dd->pending_submits[i];
                if (next_fid >= ps.parked_fid + 4u) {
                    dd->stat_forced_drains++;
                    any_forced = true;
                    if (!ps.raw_ops.empty()) sm_calllog_emit_raw_ops(ps.raw_ops.data(), ps.raw_ops.size());
                    if (!ps.cbs.empty()) {
                        sm_calllog_harvest_dirty();
                        sm_calllog_emit_cb_refs(ps.cbs.data(), (uint32_t)ps.cbs.size());
                    }
                    for (const auto& sg : ps.signals) {
                        if (sg.second > dd->sem_val[sg.first]) dd->sem_val[sg.first] = sg.second;
                    }
                    dd->pending_submits.erase(dd->pending_submits.begin() + (ptrdiff_t)i);
                } else {
                    ++i;
                }
            }
            if (any_forced) {
                flush_ready_submits_locked(dd);
                if (dd->stat_forced_drains <= 10 || (dd->stat_forced_drains % 50) == 0) {
                    fprintf(stderr, "[SmCallLog-Layer] Timeline parked=%llu sparse_parked=%llu forced_drains=%llu rem=%zu at fid=%llu\n",
                            (unsigned long long)dd->stat_parked_submits, (unsigned long long)dd->stat_sparse_parked,
                            (unsigned long long)dd->stat_forced_drains, dd->pending_submits.size(), (unsigned long long)next_fid);
                }
            }
        }
        if ((next_fid % 300u) == 0u) {
            fprintf(stderr, "[SmCallLog-Layer] SyncStats fid=%llu parked=%llu sparse_parked=%llu forced_drains=%llu rem=%zu\n",
                    (unsigned long long)next_fid, (unsigned long long)dd->stat_parked_submits,
                    (unsigned long long)dd->stat_sparse_parked, (unsigned long long)dd->stat_forced_drains, dd->pending_submits.size());
        }
    }

    std::call_once(g_vclock_resolve_once, []() {
        g_vclock_on_present = (PfnVclockOnPresent)dlsym(RTLD_DEFAULT, "smrast_vclock_on_present");
        if (!g_vclock_on_present) {
            if (const char* cb = getenv("SMRAST_VCLOCK_CB_PTR"); cb && *cb) {
                int pid = 0;
                unsigned long long ptr = 0;
                if (sscanf(cb, "%d:%llx", &pid, &ptr) == 2 && pid == (int)getpid() && ptr != 0ULL) {
                    g_vclock_on_present = reinterpret_cast<PfnVclockOnPresent>((uintptr_t)ptr);
                }
            }
        }
        if (g_vclock_on_present) {
            fprintf(stderr, "[SmCallLog-Layer] Linked smrast_vclock_on_present=%p (pid=%d)\n",
                    (void*)g_vclock_on_present, (int)getpid());
        }
    });

    uint64_t seq = dd->present_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    uint64_t vclock_ns = 0, aud_start = 0;
    uint32_t aud_cnt = 0;
    if (g_vclock_on_present) {
        g_vclock_on_present(next_fid, &vclock_ns, &aud_start, &aud_cnt);
    }
    if (sm_calllog_is_snapshot_mode()) {
        smrast::capture::mid_session_tracker().on_present_apply(pimg, pi->pWaitSemaphores, pi->waitSemaphoreCount);
    }
    sm_calllog_on_present(seq, pimg, pw, ph, pfmt, vclock_ns, aud_start, aud_cnt);
    if (__builtin_expect(dd->live_inflight_cnt.load(std::memory_order_acquire) > 0u && !sm_calllog_is_recording(), 0)) {
        drain_live_dumps(dd);
    }
    if (__builtin_expect(dd->profile_cap, 0)) {
        uint64_t now_ns = layer_now_ns();
        dd->prof_pres_cl_ns.fetch_add(now_ns - tp_drv1, std::memory_order_relaxed);
        uint64_t w0 = dd->prof_win_start_ns.load(std::memory_order_relaxed);
        if (w0 == 0ull) {
            dd->prof_win_start_ns.store(now_ns, std::memory_order_relaxed);
        } else if ((seq % 120u) == 0u) {
            double win_ms = (double)(now_ns - w0) / 1e6;
            double fps = (win_ms > 0.0) ? (120000.0 / win_ms) : 0.0;
            auto take_ms = [](std::atomic<uint64_t>& a) { return (double)a.exchange(0ull, std::memory_order_relaxed) / 120e6; };
            auto take_cnt = [](std::atomic<uint64_t>& a) { return (double)a.exchange(0ull, std::memory_order_relaxed) / 120.0; };
            double upd_ms = take_ms(dd->prof_upd_ds_ns), upd_c = take_cnt(dd->prof_upd_ds_cnt);
            double cb_ms  = take_ms(dd->prof_end_cb_ns), cb_c  = take_cnt(dd->prof_end_cb_cnt);
            double sd_ms  = take_ms(dd->prof_sub_dirty_ns), sr_ms = take_ms(dd->prof_sub_rest_ns);
            double drv_ms = take_ms(dd->prof_sub_drv_ns), sub_c = take_cnt(dd->prof_sub_cnt);
            double pcl_ms = take_ms(dd->prof_pres_cl_ns), pdr_ms = take_ms(dd->prof_pres_drv_ns);
            dd->prof_win_start_ns.store(now_ns, std::memory_order_relaxed);
            fprintf(stderr, "[SmCallLog-Prof] seq=%llu fps=%.2f frame=%.2fms | sub_dirty=%.2fms sub_rest=%.2fms drv_sub=%.2fms end_cb=%.2fms upd_ds=%.2fms pres_cl=%.2fms pres_drv=%.2fms | sub=%.1f/f cb=%.1f/f upd_ds=%.1f/f\n",
                    (unsigned long long)seq, fps, win_ms / 120.0,
                    sd_ms, sr_ms, drv_ms, cb_ms, upd_ms, pcl_ms, pdr_ms,
                    sub_c, cb_c, upd_c);
        }
    }
    return r;
}

// =============================================================================
// Command Buffer Lifecycle & Lock-Free SmSecCmd Recording Hooks
// =============================================================================

} // namespace smrast::capture::layer
#pragma GCC visibility pop
