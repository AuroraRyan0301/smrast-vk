// icd_wsi_seccmd.cpp — WSI surface/swapchain and secondary command buffer replay
#include "icd_local.h"

// =============================================================================
// WSI Surface & Swapchain Implementation (XCB + Xlib -> Xvfb!)
// =============================================================================
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateXcbSurfaceKHR(VkInstance, const VkXcbSurfaceCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSurfaceKHR* out) {
    auto* s = new SmSurface();
    s->is_xcb = true; s->xcb_conn = ci->connection; s->xcb_win = ci->window;
    *out = to_h<VkSurfaceKHR>(s);
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateXlibSurfaceKHR(VkInstance, const VkXlibSurfaceCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSurfaceKHR* out) {
    auto* s = new SmSurface();
    s->is_xcb = false; s->xlib_dpy = ci->dpy; s->xlib_win = ci->window;
    *out = to_h<VkSurfaceKHR>(s);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroySurfaceKHR(VkInstance, VkSurfaceKHR s, const VkAllocationCallbacks*) {
    if (s) delete from_h<SmSurface>(s);
}
VKAPI_ATTR VkBool32 VKAPI_CALL sm_GetPhysicalDeviceXcbPresentationSupportKHR(VkPhysicalDevice, uint32_t, xcb_connection_t*, xcb_visualid_t) {
    return VK_TRUE;
}
VKAPI_ATTR VkBool32 VKAPI_CALL sm_GetPhysicalDeviceXlibPresentationSupportKHR(VkPhysicalDevice, uint32_t, Display*, VisualID) {
    return VK_TRUE;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32* sup) {
    *sup = VK_TRUE; return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice, VkSurfaceKHR s, VkSurfaceCapabilitiesKHR* cap) {
    auto* surf = from_h<SmSurface>(s);
    uint32_t w = 800, h = 600;
    if (surf && surf->is_xcb && surf->xcb_conn) {
        auto cookie = xcb_get_geometry(surf->xcb_conn, surf->xcb_win);
        if (auto* g = xcb_get_geometry_reply(surf->xcb_conn, cookie, nullptr)) {
            w = g->width; h = g->height; free(g);
        }
    } else if (surf && !surf->is_xcb && surf->xlib_dpy) {
        XWindowAttributes wa{};
        if (XGetWindowAttributes(surf->xlib_dpy, surf->xlib_win, &wa)) { w = wa.width; h = wa.height; }
    }
    memset(cap, 0, sizeof(*cap));
    cap->minImageCount = 3u;
    cap->maxImageCount = 6u;
    cap->currentExtent = {w, h};
    cap->minImageExtent = {1, 1};
    cap->maxImageExtent = {4096, 4096};
    cap->maxImageArrayLayers = 1;
    cap->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    cap->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    cap->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    // Do NOT advertise STORAGE_BIT on swapchain so DXVK Presenter uses Graphics/Transfer path -> SmRast attach_buf!
    cap->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkSurfaceFormatKHR* fmts) {
    static const VkSurfaceFormatKHR list[] = {
        { VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
        { VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
        { VK_FORMAT_B8G8R8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
        { VK_FORMAT_R8G8B8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
    };
    uint32_t n = 4;
    if (!fmts) { *count = n; return VK_SUCCESS; }
    uint32_t c = std::min(*count, n);
    memcpy(fmts, list, c * sizeof(VkSurfaceFormatKHR));
    *count = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkPresentModeKHR* modes) {
    static const VkPresentModeKHR list[] = { VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR };
    uint32_t n = 3;
    if (!modes) { *count = n; return VK_SUCCESS; }
    uint32_t c = std::min(*count, n);
    memcpy(modes, list, c * sizeof(VkPresentModeKHR));
    *count = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSwapchainKHR(VkDevice d, const VkSwapchainCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSwapchainKHR* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sc = new SmSwapchain();
    sc->dev = dev;
    sc->surface = from_h<SmSurface>(ci->surface);
    sc->format = ci->imageFormat;
    sc->extent = ci->imageExtent;

    uint32_t n = std::max(3u, ci->minImageCount);
    VkDeviceSize sz = (VkDeviceSize)sc->extent.width * sc->extent.height * 4;
    bool host_is_cached = false;
    auto cleanup_swapchain_fail = [&]() {
        for (int p = 0; p < 2; ++p) {
            if (sc->present_fences[p]) dev->fn.DestroyFence(dev->real_dev, sc->present_fences[p], nullptr);
            if (sc->present_pools[p])  dev->fn.DestroyCommandPool(dev->real_dev, sc->present_pools[p], nullptr);
        }
        for (auto* simg : sc->images) sm_DestroyImage(d, to_h<VkImage>(simg), nullptr);
        delete sc;
        *out = VK_NULL_HANDLE;
    };

    for (uint32_t i = 0; i < n; ++i) {
        auto* img = new SmImage();
        img->format = sc->format;
        img->extent = {sc->extent.width, sc->extent.height, 1};
        img->usage = ci->imageUsage;
        img->is_swapchain = true;
        sc->images.push_back(img);
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_swapchain_image(to_h<VkImage>(img), sc->format, sc->extent.width, sc->extent.height);

        // Backing VkImage (MUTABLE_FORMAT for VK_KHR_swapchain_mutable_format UNORM/SRGB views!) + linear attach_buf + host staging
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_TYPE_2D, sc->format,
                              img->extent, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                              VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        VkResult r = dev->fn.CreateImage(dev->real_dev, &ici, nullptr, &img->real_img);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        VkMemoryRequirements mr{};
        dev->fn.GetImageMemoryRequirements(dev->real_dev, img->real_img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                 sm_find_mem_type(dev->pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &img->real_img_mem);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        r = dev->fn.BindImageMemory(dev->real_dev, img->real_img, img->real_img_mem, 0);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }

        sm_ensure_image_attach_buf(dev, img);
        VkBufferCreateInfo hbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        r = dev->fn.CreateBuffer(dev->real_dev, &hbci, nullptr, &img->host_buf);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        VkMemoryRequirements hmr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, img->host_buf, &hmr);
        // CRITICAL: Use HOST_CACHED (write-back system RAM, ~30 GB/s CPU read!) instead of uncached WC PCIe (~40 MB/s = 85ms/frame!)
        uint32_t host_mt = UINT32_MAX;
        VkMemoryPropertyFlags want_cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t m = 0; m < dev->pd->mem_props.memoryTypeCount; ++m) {
            if ((hmr.memoryTypeBits & (1u << m)) && ((dev->pd->mem_props.memoryTypes[m].propertyFlags & want_cached) == want_cached)) {
                host_mt = m; host_is_cached = true; break;
            }
        }
        if (host_mt == UINT32_MAX) {
            host_mt = sm_find_mem_type(dev->pd, hmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        VkMemoryAllocateInfo hmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, hmr.size, host_mt};
        r = dev->fn.AllocateMemory(dev->real_dev, &hmai, nullptr, &img->host_mem);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        r = dev->fn.BindBufferMemory(dev->real_dev, img->host_buf, img->host_mem, 0);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        r = dev->fn.MapMemory(dev->real_dev, img->host_mem, 0, sz, 0, &img->host_ptr);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
    }

    for (int p = 0; p < 2; ++p) {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, dev->pd->backend_compute_qf};
        VkResult r = dev->fn.CreateCommandPool(dev->real_dev, &cpci, nullptr, &sc->present_pools[p]);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, sc->present_pools[p], VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        r = dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, &sc->present_cmds[p]);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        r = dev->fn.CreateFence(dev->real_dev, &fci, nullptr, &sc->present_fences[p]);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
    }

    // Zero host staging buffers on CPU (never QueueWaitIdle during CreateSwapchain so vkd3d-proton timeline submits never deadlock!)
    for (auto* img : sc->images) {
        if (img->host_ptr) memset(img->host_ptr, 0, (size_t)sz);
    }

    fprintf(stderr, "[SmRast-WSI] Created swapchain %ux%u fmt=%d imgs=%u host_cached=%d\n",
            sc->extent.width, sc->extent.height, (int)sc->format, n, host_is_cached ? 1 : 0);
    fflush(stderr);
    *out = to_h<VkSwapchainKHR>(sc);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroySwapchainKHR(VkDevice d, VkSwapchainKHR s, const VkAllocationCallbacks*) {
    if (!s) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sc = from_h<SmSwapchain>(s);
    dev->fn.DeviceWaitIdle(dev->real_dev);
    sm_wsi_cleanup_swapchain(sc);
    for (int p = 0; p < 2; ++p) {
        if (sc->present_fences[p]) dev->fn.DestroyFence(dev->real_dev, sc->present_fences[p], nullptr);
        if (sc->present_pools[p]) dev->fn.DestroyCommandPool(dev->real_dev, sc->present_pools[p], nullptr);
    }
    for (auto* img : sc->images) sm_DestroyImage(d, to_h<VkImage>(img), nullptr);
    delete sc;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetSwapchainImagesKHR(VkDevice, VkSwapchainKHR s, uint32_t* count, VkImage* imgs) {
    auto* sc = from_h<SmSwapchain>(s);
    uint32_t n = (uint32_t)sc->images.size();
    if (!imgs) { *count = n; return VK_SUCCESS; }
    uint32_t c = std::min(*count, n);
    for (uint32_t i = 0; i < c; ++i) imgs[i] = to_h<VkImage>(sc->images[i]);
    *count = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_AcquireNextImageKHR(
        VkDevice d, VkSwapchainKHR s, uint64_t, VkSemaphore sem, VkFence fence, uint32_t* idx) {
    uint64_t t0_a = g_sm_tldiag_env ? sm_prof_now_us() : 0;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sc = from_h<SmSwapchain>(s);
    *idx = sc->next_image % (uint32_t)sc->images.size();
    sc->next_image++;
    // Signal semaphore/fence immediately via empty submit on compute queue so app sync never blocks!
    if (sem != VK_NULL_HANDLE || fence != VK_NULL_HANDLE) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 0, nullptr,
                        (sem != VK_NULL_HANDLE) ? 1u : 0u, (sem != VK_NULL_HANDLE) ? &sem : nullptr};
        std::lock_guard<std::mutex> qlk(dev->main_queue->mtx);
        dev->fn.QueueSubmit(dev->main_queue->real_q, 1, &si, fence);
    }
    if (g_sm_tldiag_env) sm_tldiag_rec("ACQUIRE", t0_a, sm_prof_now_us() - t0_a, *idx, sem != VK_NULL_HANDLE, fence != VK_NULL_HANDLE);
    SM_TRACE("AcquireNextImageKHR -> idx=%u sem=%p fence=%p", *idx, (void*)sem, (void*)fence);
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pi) {
    uint64_t t0_p = g_sm_tldiag_env ? sm_prof_now_us() : 0;
    auto* q = reinterpret_cast<SmQueue*>(queue);
    // v0.9: Fuse waitSemaphores directly into the first swapchain's DMA QueueSubmit (eliminates 1 empty QueueSubmit/frame!)
    bool sem_fused = false;
    for (uint32_t i = 0; i < pi->swapchainCount; ++i) {
        auto* sc = from_h<SmSwapchain>(pi->pSwapchains[i]);
        uint32_t idx = pi->pImageIndices[i];
        if (idx < sc->images.size()) {
            uint32_t wc = (!sem_fused && pi->waitSemaphoreCount > 0 && pi->waitSemaphoreCount <= 8u) ? pi->waitSemaphoreCount : 0u;
            if (wc > 0) sem_fused = true;
            sm_wsi_blit_to_surface(sc, sc->images[idx], q, wc, wc ? pi->pWaitSemaphores : nullptr);
            if (__builtin_expect(g_sm_tap_enabled, 0)) sm_tap_on_present(q, sc, sc->images[idx]);
            if (__builtin_expect(g_sm_calllog_enabled, 0)) {
                auto* pimg = sc->images[idx];
                sm_calllog_on_present(sc->present_frames, to_h<VkImage>(pimg),
                                      pimg ? pimg->extent.width : 0u, pimg ? pimg->extent.height : 0u,
                                      pimg ? pimg->format : VK_FORMAT_UNDEFINED);
            }
        }
        if (pi->pResults) pi->pResults[i] = VK_SUCCESS;
        SM_GRAPH("PRESENT");
        if (g_sm_cpu_prof_env) {
            uint64_t nf = g_sm_cpu_prof.frames.fetch_add(1, std::memory_order_relaxed) + 1u;
            if ((nf % 30u) == 0u) {
                auto tk = [](std::atomic<uint64_t>& a) { return a.exchange(0, std::memory_order_relaxed); };
                double inv = 1.0 / 30.0e6; // ns -> ms/frame
                double inc = 1.0 / 30.0;
                fprintf(stderr,
                    "[SmCpuProf] F#%llu: draw=%.2fms(%.0f fast=%.0f | ds=%.2f mat=%.2f[h=%.0f m=%.0f nm=%.0f] ubo=%.2f) flush=%.2fms(%.0f | wfl=%.2f/%.0f) updDS=%.2fms(%.0f cp=%.0f w16=%.0f nlk=%.0f lk=%.0f slow=%.0f | real=%.2f) bindDS=%.2fms(%.0f) bar2=%.2fms(%.0f) rp=%.2fms(%.0f) endCB=%.2fms(%.0f)\n",
                    (unsigned long long)sc->present_frames,
                    tk(g_sm_cpu_prof.draw_ns) * inv, tk(g_sm_cpu_prof.draw_n) * inc, tk(g_sm_cpu_prof.draw_fast_n) * inc,
                    tk(g_sm_cpu_prof.draw_ds_ns) * inv, tk(g_sm_cpu_prof.draw_mat_ns) * inv,
                    tk(g_sm_cpu_prof.mat_hit_n) * inc, tk(g_sm_cpu_prof.mat_miss_n) * inc, tk(g_sm_cpu_prof.mat_nomru_n) * inc,
                    tk(g_sm_cpu_prof.draw_ubo_ns) * inv,
                    tk(g_sm_cpu_prof.flush_ns) * inv, tk(g_sm_cpu_prof.flush_n) * inc,
                    tk(g_sm_cpu_prof.wave_fl_ns) * inv, tk(g_sm_cpu_prof.wave_fl_n) * inc,
                    tk(g_sm_cpu_prof.upd_ds_ns) * inv, tk(g_sm_cpu_prof.upd_ds_n) * inc,
                    tk(g_sm_cpu_prof.upd_ds_cp_fast_n) * inc, tk(g_sm_cpu_prof.upd_ds_w16_fast_n) * inc,
                    tk(g_sm_cpu_prof.upd_ds_fnlk_n) * inc, tk(g_sm_cpu_prof.upd_ds_flk_n) * inc,
                    tk(g_sm_cpu_prof.upd_ds_slow_n) * inc, tk(g_sm_cpu_prof.upd_ds_real_ns) * inv,
                    tk(g_sm_cpu_prof.bind_ds_ns) * inv, tk(g_sm_cpu_prof.bind_ds_n) * inc,
                    tk(g_sm_cpu_prof.bar_ns) * inv, tk(g_sm_cpu_prof.bar_n) * inc,
                    tk(g_sm_cpu_prof.rp_ns) * inv, tk(g_sm_cpu_prof.rp_n) * inc,
                    tk(g_sm_cpu_prof.endcb_ns) * inv, tk(g_sm_cpu_prof.endcb_n) * inc);
                fflush(stderr);
            }
        }
        if (g_sm_tldiag_env) {
            sm_tldiag_rec("PRESENT", t0_p, sm_prof_now_us() - t0_p, idx, sc->present_frames, pi->waitSemaphoreCount);
            if (g_sm_tldiag_frames.load(std::memory_order_relaxed) > 0) {
                if (g_sm_tldiag_frames.fetch_sub(1, std::memory_order_relaxed) - 1 <= 0) {
                    sm_tldiag_dump_and_clear();
                }
            } else if (access("/tmp/smrast_tldiag.trigger", F_OK) == 0) {
                unlink("/tmp/smrast_tldiag.trigger");
                {
                    std::lock_guard<std::mutex> lk(g_sm_tldiag_mtx);
                    g_sm_tldiag_evts.clear();
                    g_sm_tldiag_t0_us = 0;
                }
                g_sm_tldiag_frames.store(3, std::memory_order_relaxed);
            }
        }
        if (g_sm_xray_env) {
            if (g_sm_xray_frames.load(std::memory_order_relaxed) > 0) {
                int rem = g_sm_xray_frames.fetch_sub(1, std::memory_order_relaxed) - 1;
                {
                    std::lock_guard<std::mutex> qlk(q->mtx);
                    q->dev->fn.QueueWaitIdle(q->real_q);
                }
                sm_xray_gpu_dump(q->dev, rem <= 0);
                fprintf(stderr, "[SmXRay] === PRESENT FRAME #%llu (rem=%d | vs_cache=%zu/%u fs_cache=%zu/%u) ===\n",
                        (unsigned long long)sc->present_frames, rem,
                        q->dev->vs_pipe_cache.size(), q->dev->vs_pipe_cache_hits,
                        q->dev->fs_pipe_cache.size(), q->dev->fs_pipe_cache_hits);
                fflush(stderr);
            } else if (access("/tmp/smrast_xray.trigger", F_OK) == 0) {
                unlink("/tmp/smrast_xray.trigger");
                {
                    std::lock_guard<std::mutex> qlk(q->mtx);
                    q->dev->fn.QueueWaitIdle(q->real_q);
                }
                {
                    std::lock_guard<std::mutex> lk(g_xray_gpu.mtx);
                    g_xray_gpu.next_q = 0;
                    g_xray_gpu.dump_start_evt = 0;
                    g_xray_gpu.evts.clear();
                }
                g_sm_xray_frames.store(3, std::memory_order_relaxed);
            }
        }
    }
    if (!sem_fused && pi->waitSemaphoreCount > 0) {
        std::vector<VkPipelineStageFlags> st(pi->waitSemaphoreCount, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, pi->waitSemaphoreCount, pi->pWaitSemaphores, st.data()};
        std::lock_guard<std::mutex> qlk(q->mtx);
        q->dev->fn.QueueSubmit(q->real_q, 1, &si, VK_NULL_HANDLE);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceCapabilities2KHR(
        VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* info, VkSurfaceCapabilities2KHR* caps) {
    return sm_GetPhysicalDeviceSurfaceCapabilitiesKHR(pd, info->surface, &caps->surfaceCapabilities);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceFormats2KHR(
        VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* info, uint32_t* count, VkSurfaceFormat2KHR* fmts) {
    if (!fmts) return sm_GetPhysicalDeviceSurfaceFormatsKHR(pd, info->surface, count, nullptr);
    std::vector<VkSurfaceFormatKHR> tmp(*count);
    VkResult r = sm_GetPhysicalDeviceSurfaceFormatsKHR(pd, info->surface, count, tmp.data());
    for (uint32_t i = 0; i < *count; ++i) {
        fmts[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
        fmts[i].surfaceFormat = tmp[i];
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceQueue2(VkDevice d, const VkDeviceQueueInfo2* info, VkQueue* q) {
    sm_GetDeviceQueue(d, info->queueFamilyIndex, info->queueIndex, q);
}
VKAPI_ATTR void VKAPI_CALL sm_GetBufferMemoryRequirements2(VkDevice d, const VkBufferMemoryRequirementsInfo2* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(info->buffer);
    auto fn = (PFN_vkGetBufferMemoryRequirements2)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetBufferMemoryRequirements2");
    if (fn && sb) {
        VkBufferMemoryRequirementsInfo2 m = *info;
        m.buffer = sb->real_buf;
        fn(dev->real_dev, &m, mr);
        return;
    }
    sm_GetBufferMemoryRequirements(d, info->buffer, &mr->memoryRequirements);
}
VKAPI_ATTR void VKAPI_CALL sm_GetImageMemoryRequirements2(VkDevice d, const VkImageMemoryRequirementsInfo2* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(info->image);
    auto fn = (PFN_vkGetImageMemoryRequirements2)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetImageMemoryRequirements2");
    if (fn && si) {
        VkImageMemoryRequirementsInfo2 m = *info;
        m.image = si->real_img;
        fn(dev->real_dev, &m, mr);
        if (si->real_img_mem != VK_NULL_HANDLE) {
            smrast::replay::adjust_private_image_mem_reqs(dev->pd->mem_props, si->orig_mr, mr->memoryRequirements);
        } else if (si->linear_aliased && si->attach_buf) {
            VkMemoryRequirements bmr{};
            dev->fn.GetBufferMemoryRequirements(dev->real_dev, si->attach_buf, &bmr);
            if (bmr.size > mr->memoryRequirements.size) mr->memoryRequirements.size = bmr.size;
            if (bmr.alignment > mr->memoryRequirements.alignment) mr->memoryRequirements.alignment = bmr.alignment;
            if (mr->memoryRequirements.memoryTypeBits & bmr.memoryTypeBits)
                mr->memoryRequirements.memoryTypeBits &= bmr.memoryTypeBits;
        }
        for (auto* n = reinterpret_cast<VkBaseOutStructure*>(mr->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
                auto* dr = reinterpret_cast<VkMemoryDedicatedRequirements*>(n);
                dr->prefersDedicatedAllocation = si->orig_pref_ded ? VK_TRUE : VK_FALSE;
                dr->requiresDedicatedAllocation = si->orig_req_ded ? VK_TRUE : VK_FALSE;
            }
        }
        return;
    }
    sm_GetImageMemoryRequirements(d, info->image, &mr->memoryRequirements);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_BindBufferMemory2(VkDevice d, uint32_t count, const VkBindBufferMemoryInfo* infos) {
    for (uint32_t i = 0; i < count; ++i) {
        VkResult r = sm_BindBufferMemory(d, infos[i].buffer, infos[i].memory, infos[i].memoryOffset);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_BindImageMemory2(VkDevice d, uint32_t count, const VkBindImageMemoryInfo* infos) {
    for (uint32_t i = 0; i < count; ++i) {
        VkResult r = sm_BindImageMemory(d, infos[i].image, infos[i].memory, infos[i].memoryOffset);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetLineWidth(VkCommandBuffer cb, float w) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_LW; c.f[0] = w; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_line_width = true; scb->dyn_line_width = std::max(1.0f, w); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetLineStippleEXT(VkCommandBuffer cb, uint32_t factor, uint16_t pattern) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_LSTIP; c.u[0] = factor; c.u[1] = pattern;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    scb->has_dyn_line_stipple = true;
    scb->dyn_line_stipple_factor = std::clamp(factor, 1u, 256u);
    scb->dyn_line_stipple_pattern = pattern;
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBias(VkCommandBuffer cb, float c, float cl, float sl) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd sc{}; sc.type = SmSecCmd::SET_DBIAS; sc.f[0] = c; sc.f[1] = cl; sc.f[2] = sl; scb->sec_cmds.push_back(std::move(sc)); return; }
    scb->has_dyn_depth_bias = true;
    scb->dyn_depth_bias_const = c;
    scb->dyn_depth_bias_clamp = cl;
    scb->dyn_depth_bias_slope = sl;
    scb->has_dyn_depth_bias_repr = false;
    scb->dyn_depth_bias_repr = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    scb->dyn_depth_bias_exact = false;
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBias2EXT(VkCommandBuffer cb, const VkDepthBiasInfoEXT* info) {
    if (!info) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    VkDepthBiasRepresentationEXT repr = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    bool exact = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(info->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT) {
            const auto* ri = reinterpret_cast<const VkDepthBiasRepresentationInfoEXT*>(n);
            repr = ri->depthBiasRepresentation;
            exact = (ri->depthBiasExact == VK_TRUE);
        }
    }
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_DBIAS2;
        sc.f[0] = info->depthBiasConstantFactor; sc.f[1] = info->depthBiasClamp; sc.f[2] = info->depthBiasSlopeFactor;
        sc.u[0] = (uint32_t)repr; sc.u[1] = exact ? 1u : 0u;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_depth_bias = true;
    scb->dyn_depth_bias_const = info->depthBiasConstantFactor;
    scb->dyn_depth_bias_clamp = info->depthBiasClamp;
    scb->dyn_depth_bias_slope = info->depthBiasSlopeFactor;
    scb->has_dyn_depth_bias_repr = true;
    scb->dyn_depth_bias_repr = repr;
    scb->dyn_depth_bias_exact = exact;
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetColorWriteEnableEXT(VkCommandBuffer cb, uint32_t count, const VkBool32* enables) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_CWE; sc.u[0] = std::min(count, SM_MAX_MRT);
        uint32_t mask = 0u;
        for (uint32_t i = 0; i < sc.u[0] && enables; ++i) if (enables[i] == VK_TRUE) mask |= (1u << i);
        sc.u[1] = mask;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_cwe = true;
    scb->dyn_cwe_cnt = std::min(count, SM_MAX_MRT);
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i)
        scb->dyn_cwe[i] = (i < scb->dyn_cwe_cnt && enables) ? (enables[i] == VK_TRUE) : true;
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDiscardRectangleEXT(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkRect2D* rects) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!rects || count == 0) return;
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_DRECT; sc.u[0] = first; sc.u[1] = count;
        sc.blob.resize((size_t)count * sizeof(VkRect2D));
        memcpy(sc.blob.data(), rects, (size_t)count * sizeof(VkRect2D));
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_drect = true;
    for (uint32_t i = 0; i < count && (first + i) < 8u; ++i) {
        scb->dyn_drects[first + i] = rects[i];
        scb->dyn_drect_mask |= (1u << (first + i));
    }
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDiscardRectangleEnableEXT(VkCommandBuffer cb, VkBool32 enable) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_DRECT_EN; sc.u[0] = (enable == VK_TRUE) ? 1u : 0u;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_drect_en = true;
    scb->dyn_drect_en = (enable == VK_TRUE);
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDiscardRectangleModeEXT(VkCommandBuffer cb, VkDiscardRectangleModeEXT mode) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_DRECT_MODE; sc.u[0] = (uint32_t)mode;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_drect_mode = true;
    scb->dyn_drect_mode = mode;
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetVertexInputEXT(
        VkCommandBuffer cb,
        uint32_t bindingCount, const VkVertexInputBindingDescription2EXT* pBindings,
        uint32_t attrCount, const VkVertexInputAttributeDescription2EXT* pAttrs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_VTX_IN; sc.u[0] = bindingCount; sc.u[1] = attrCount;
        size_t bsz = (size_t)bindingCount * sizeof(VkVertexInputBindingDescription2EXT);
        size_t asz = (size_t)attrCount * sizeof(VkVertexInputAttributeDescription2EXT);
        sc.blob.resize(bsz + asz);
        if (bsz && pBindings) memcpy(sc.blob.data(), pBindings, bsz);
        if (asz && pAttrs)    memcpy(sc.blob.data() + bsz, pAttrs, asz);
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_vtx_input = true;
    scb->dyn_vtx_input.bindings.clear();
    scb->dyn_vtx_input.attrs.clear();
    for (uint32_t k = 0; k < SM_MAX_VTX_BINDINGS; ++k) {
        scb->dyn_vtx_input.divisors[k] = 1u;
        scb->dyn_vtx_input_strides[k] = 16u;
    }
    scb->dyn_vtx_input_inst_mask = 0u;
    scb->dyn_vtx_input_vb_mask = 0u;
    uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 0x100000001b3ULL; };
    mix(bindingCount); mix(attrCount);
    for (uint32_t i = 0; i < bindingCount && pBindings; ++i) {
        VkVertexInputBindingDescription bd{};
        bd.binding   = pBindings[i].binding;
        bd.stride    = pBindings[i].stride;
        bd.inputRate = pBindings[i].inputRate;
        scb->dyn_vtx_input.bindings.push_back(bd);
        if (bd.binding < SM_MAX_VTX_BINDINGS) {
            scb->dyn_vtx_input.divisors[bd.binding] = pBindings[i].divisor;
            scb->dyn_vtx_input_strides[bd.binding]  = bd.stride;
            scb->dyn_vtx_input_vb_mask |= (1u << bd.binding);
            if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
                scb->dyn_vtx_input_inst_mask |= (1u << bd.binding);
        }
        mix(bd.binding); mix(bd.stride); mix((uint64_t)bd.inputRate); mix(pBindings[i].divisor);
    }
    for (uint32_t i = 0; i < attrCount && pAttrs; ++i) {
        VkVertexInputAttributeDescription ad{};
        ad.location = pAttrs[i].location;
        ad.binding  = pAttrs[i].binding;
        ad.format   = pAttrs[i].format;
        ad.offset   = pAttrs[i].offset;
        scb->dyn_vtx_input.attrs.push_back(ad);
        mix(ad.location); mix(ad.binding); mix((uint64_t)ad.format); mix(ad.offset);
    }
    scb->dyn_vtx_input_hash = h;
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMultisamplePropertiesEXT(
        VkPhysicalDevice, VkSampleCountFlagBits samples, VkMultisamplePropertiesEXT* props) {
    if (!props) return;
    if (samples == VK_SAMPLE_COUNT_1_BIT || samples == VK_SAMPLE_COUNT_2_BIT || samples == VK_SAMPLE_COUNT_4_BIT)
        props->maxSampleLocationGridSize = {1u, 1u};
    else
        props->maxSampleLocationGridSize = {0u, 0u};
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetSampleLocationsEXT(
        VkCommandBuffer cb, const VkSampleLocationsInfoEXT* info) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!info) return;
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_SAMPLE_LOCS;
        uint32_t cnt = std::min(info->sampleLocationsCount, 4u);
        sc.u[0] = cnt;
        sc.u[1] = (uint32_t)info->sampleLocationsPerPixel;
        sc.blob.resize(cnt * sizeof(VkSampleLocationEXT));
        if (cnt > 0u && info->pSampleLocations)
            memcpy(sc.blob.data(), info->pSampleLocations, cnt * sizeof(VkSampleLocationEXT));
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_sample_locs = true;
    scb->dyn_sample_locs_cnt = std::min(info->sampleLocationsCount, 4u);
    for (uint32_t k = 0; k < 4u; ++k) {
        if (k < scb->dyn_sample_locs_cnt && info->pSampleLocations) {
            scb->dyn_sample_locs[k][0] = info->pSampleLocations[k].x;
            scb->dyn_sample_locs[k][1] = info->pSampleLocations[k].y;
        } else {
            scb->dyn_sample_locs[k][0] = 0.5f;
            scb->dyn_sample_locs[k][1] = 0.5f;
        }
    }
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetSampleLocationsEnableEXT(VkCommandBuffer cb, VkBool32 enable) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_SAMPLE_LOCS;
        sc.u[0] = 0xFFFFFFFFu;
        sc.u[1] = (enable == VK_TRUE) ? 1u : 0u;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_sample_locs_en = true;
    scb->dyn_sample_locs_en = (enable == VK_TRUE);
    scb->fast_ind.valid = false;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceFragmentShadingRatesKHR(
        VkPhysicalDevice, uint32_t* pCount, VkPhysicalDeviceFragmentShadingRateKHR* pRates) {
    static const VkPhysicalDeviceFragmentShadingRateKHR kRates[] = {
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {4u, 4u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {4u, 2u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {2u, 4u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {4u, 1u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {1u, 4u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {2u, 2u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {2u, 1u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {1u, 2u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, ~0u, {1u, 1u}},
    };
    const uint32_t n = (uint32_t)(sizeof(kRates) / sizeof(kRates[0]));
    if (!pRates) { *pCount = n; return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, n);
    for (uint32_t i = 0; i < copy; ++i) {
        void* pn = pRates[i].pNext;
        pRates[i] = kRates[i];
        pRates[i].pNext = pn;
    }
    *pCount = copy;
    return (copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetFragmentShadingRateKHR(
        VkCommandBuffer cb, const VkExtent2D* pFragmentSize, const VkFragmentShadingRateCombinerOpKHR combinerOps[2]) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    uint32_t w = pFragmentSize ? std::clamp(pFragmentSize->width, 1u, 4u) : 1u;
    uint32_t h = pFragmentSize ? std::clamp(pFragmentSize->height, 1u, 4u) : 1u;
    VkFragmentShadingRateCombinerOpKHR c0 = combinerOps ? combinerOps[0] : VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    VkFragmentShadingRateCombinerOpKHR c1 = combinerOps ? combinerOps[1] : VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_VRS;
        sc.u[0] = w; sc.u[1] = h; sc.u[2] = (uint32_t)c0; sc.u[3] = (uint32_t)c1;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_vrs = true;
    scb->dyn_vrs_w = w;
    scb->dyn_vrs_h = h;
    scb->dyn_vrs_comb[0] = c0;
    scb->dyn_vrs_comb[1] = c1;
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetRenderingAttachmentLocationsKHR(
        VkCommandBuffer cb, const VkRenderingAttachmentLocationInfoKHR* info) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!info) return;
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_REND_ATT_LOCS;
        uint32_t nc = std::min(info->colorAttachmentCount, SM_MAX_MRT);
        sc.u[0] = nc;
        sc.u[1] = (info->pColorAttachmentLocations != nullptr) ? 1u : 0u;
        if (nc > 0u && info->pColorAttachmentLocations) {
            sc.blob.resize(nc * sizeof(uint32_t));
            memcpy(sc.blob.data(), info->pColorAttachmentLocations, nc * sizeof(uint32_t));
        }
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    sm_flush_draw_batch(scb);
    scb->has_dyn_att_locs = true;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) scb->dyn_att_locs[i] = i;
    if (info->pColorAttachmentLocations) {
        uint32_t nc = std::min(info->colorAttachmentCount, SM_MAX_MRT);
        for (uint32_t i = 0; i < nc; ++i)
            scb->dyn_att_locs[i] = info->pColorAttachmentLocations[i];
    }
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetRenderingInputAttachmentIndicesKHR(
        VkCommandBuffer cb, const VkRenderingInputAttachmentIndexInfoKHR* info) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!info) return;
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_REND_IN_ATT_IDXS;
        uint32_t nc = std::min(info->colorAttachmentCount, SM_MAX_MRT);
        sc.u[0] = nc;
        sc.u[1] = (info->pColorAttachmentInputIndices != nullptr) ? 1u : 0u;
        if (nc > 0u && info->pColorAttachmentInputIndices) {
            sc.blob.resize(nc * sizeof(uint32_t));
            memcpy(sc.blob.data(), info->pColorAttachmentInputIndices, nc * sizeof(uint32_t));
        }
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_in_att_idxs = true;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) scb->dyn_in_att_idxs[i] = i;
    if (info->pColorAttachmentInputIndices) {
        uint32_t nc = std::min(info->colorAttachmentCount, SM_MAX_MRT);
        for (uint32_t i = 0; i < nc; ++i)
            scb->dyn_in_att_idxs[i] = info->pColorAttachmentInputIndices[i];
    }
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetBlendConstants(VkCommandBuffer cb, const float c[4]) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd sc{}; sc.type = SmSecCmd::SET_BCONST; for (int k = 0; k < 4; ++k) sc.f[k] = c[k]; scb->sec_cmds.push_back(std::move(sc)); return; }
    scb->has_dyn_blend_const = true;
    for (int k = 0; k < 4; ++k) scb->dyn_blend_const[k] = c[k];
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBounds(VkCommandBuffer cb, float minB, float maxB) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DB; c.f[0] = minB; c.f[1] = maxB; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_bounds = true;
    scb->dyn_min_depth_bounds = minB;
    scb->dyn_max_depth_bounds = maxB;
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilCompareMask(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t cmpMask) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_SCMASK; c.u[0] = mask; c.u[1] = cmpMask; scb->sec_cmds.push_back(std::move(c)); return; }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_cmask[0] = true; scb->dyn_stencil_cmask[0] = cmpMask & 0xFFu; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_cmask[1] = true; scb->dyn_stencil_cmask[1] = cmpMask & 0xFFu; }
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilWriteMask(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t wMask) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_SWMASK; c.u[0] = mask; c.u[1] = wMask; scb->sec_cmds.push_back(std::move(c)); return; }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_wmask[0] = true; scb->dyn_stencil_wmask[0] = wMask & 0xFFu; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_wmask[1] = true; scb->dyn_stencil_wmask[1] = wMask & 0xFFu; }
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilReference(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t ref) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_SREF; c.u[0] = mask; c.u[1] = ref; scb->sec_cmds.push_back(std::move(c)); return; }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_ref[0] = true; scb->dyn_stencil_ref[0] = ref & 0xFFu; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_ref[1] = true; scb->dyn_stencil_ref[1] = ref & 0xFFu; }
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_GetDescriptorSetLayoutSupport(
        VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, VkDescriptorSetLayoutSupport* sup) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDescriptorSetLayoutSupport)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDescriptorSetLayoutSupport");
    if (!fn || !ci) { if (sup) sup->supported = VK_TRUE; return; }
    std::vector<VkDescriptorSetLayoutBinding> b(ci->bindingCount);
    for (uint32_t i = 0; i < ci->bindingCount; ++i) {
        b[i] = ci->pBindings[i];
        b[i].stageFlags = (VkShaderStageFlags)VK_SHADER_STAGE_COMPUTE_BIT;
        if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && b[i].descriptorCount > 1u)
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    VkDescriptorSetLayoutCreateInfo mci = *ci;
    mci.pBindings = b.data();
    fn(dev->real_dev, &mci, sup);
}
VKAPI_ATTR void VKAPI_CALL sm_TrimCommandPool(VkDevice d, VkCommandPool p, VkCommandPoolTrimFlags f) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkTrimCommandPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkTrimCommandPool");
    if (fn) fn(dev->real_dev, p, f);
}
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceGroupPeerMemoryFeatures(
        VkDevice, uint32_t, uint32_t, uint32_t, VkPeerMemoryFeatureFlags* f) {
    if (f) *f = VK_PEER_MEMORY_FEATURE_COPY_SRC_BIT | VK_PEER_MEMORY_FEATURE_COPY_DST_BIT |
                VK_PEER_MEMORY_FEATURE_GENERIC_SRC_BIT | VK_PEER_MEMORY_FEATURE_GENERIC_DST_BIT;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDeviceMask(VkCommandBuffer, uint32_t) {}
VKAPI_ATTR void VKAPI_CALL sm_CmdDispatchBase(VkCommandBuffer cb, uint32_t, uint32_t, uint32_t, uint32_t x, uint32_t y, uint32_t z) {
    sm_CmdDispatch(cb, x, y, z);
}
VKAPI_ATTR uint64_t VKAPI_CALL sm_GetBufferOpaqueCaptureAddress(VkDevice d, const VkBufferDeviceAddressInfo* info) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetBufferOpaqueCaptureAddress)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetBufferOpaqueCaptureAddress");
    if (!fn || !info) return 0;
    VkBufferDeviceAddressInfo m = *info; m.buffer = from_h<SmBuffer>(info->buffer)->real_buf;
    return fn(dev->real_dev, &m);
}
VKAPI_ATTR uint64_t VKAPI_CALL sm_GetDeviceMemoryOpaqueCaptureAddress(VkDevice d, const VkDeviceMemoryOpaqueCaptureAddressInfo* info) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceMemoryOpaqueCaptureAddress)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceMemoryOpaqueCaptureAddress");
    return (fn && info) ? fn(dev->real_dev, info) : 0;
}
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageSparseMemoryRequirements(
        VkDevice d, const VkDeviceImageMemoryRequirements* info, uint32_t* count, VkSparseImageMemoryRequirements2* reqs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceImageSparseMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceImageSparseMemoryRequirements");
    if (fn && info && info->pCreateInfo) {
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
        VkDeviceImageMemoryRequirements m = *info; m.pCreateInfo = &ici;
        fn(dev->real_dev, &m, count, reqs);
        return;
    }
    if (count) *count = 0;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreatePrivateDataSlot(VkDevice, const VkPrivateDataSlotCreateInfo*, const VkAllocationCallbacks*, VkPrivateDataSlot* out) {
    if (out) *out = (VkPrivateDataSlot)(uintptr_t)(new std::unordered_map<uint64_t, uint64_t>());
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyPrivateDataSlot(VkDevice, VkPrivateDataSlot s, const VkAllocationCallbacks*) {
    if (s) delete reinterpret_cast<std::unordered_map<uint64_t, uint64_t>*>((uintptr_t)s);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_SetPrivateData(VkDevice, VkObjectType, uint64_t obj, VkPrivateDataSlot s, uint64_t data) {
    if (s) (*reinterpret_cast<std::unordered_map<uint64_t, uint64_t>*>((uintptr_t)s))[obj] = data;
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_GetPrivateData(VkDevice, VkObjectType, uint64_t obj, VkPrivateDataSlot s, uint64_t* out) {
    if (!out) return;
    *out = 0;
    if (s) {
        auto* m = reinterpret_cast<std::unordered_map<uint64_t, uint64_t>*>((uintptr_t)s);
        auto it = m->find(obj);
        if (it != m->end()) *out = it->second;
    }
}
VKAPI_ATTR VkResult VKAPI_CALL sm_AcquireNextImage2KHR(VkDevice d, const VkAcquireNextImageInfoKHR* info, uint32_t* idx) {
    return sm_AcquireNextImageKHR(d, info->swapchain, info->timeout, info->semaphore, info->fence, idx);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSet2KHR(VkCommandBuffer cb, const VkPushDescriptorSetInfoKHR* info) {
    if (!info) return;
    if (info->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_VERTEX_BIT |
                            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                            VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                            VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT))
        sm_CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, info->layout, info->set, info->descriptorWriteCount, info->pDescriptorWrites);
    if (info->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
        sm_CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, info->layout, info->set, info->descriptorWriteCount, info->pDescriptorWrites);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSetWithTemplate2KHR(VkCommandBuffer cb, const VkPushDescriptorSetWithTemplateInfoKHR* info) {
    if (!info) return;
    sm_CmdPushDescriptorSetWithTemplateKHR(cb, info->descriptorUpdateTemplate, info->layout, info->set, info->pData);
}

extern void sm_flush_layered_stack(SmCommandBuffer* scb);
VKAPI_ATTR void VKAPI_CALL sm_CmdNextSubpass(VkCommandBuffer cb, VkSubpassContents contents) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::NEXT_SUBPASS; c.u[0] = (uint32_t)contents; scb->sec_cmds.push_back(std::move(c)); return; }
    sm_flush_layered_stack(scb);
    sm_flush_draw_batch(scb);
    sm_resolve_subpass_attachments(scb);
    emit_compute_barrier(scb);
    if (scb->cur_rp && scb->cur_subpass + 1u < scb->cur_rp->subpasses.size()) {
        scb->cur_subpass++;
        const auto& sp = scb->cur_rp->subpasses[scb->cur_subpass];
        scb->cur_view_mask = sp.view_mask;
        sm_sync_subpass_inputs(scb);
    }
}

void sm_replay_cmds_vec(SmCommandBuffer* primary, const std::vector<SmSecCmd>& cmds, uint32_t depth) {
    if (depth >= 64u) return;
    VkCommandBuffer pcb = reinterpret_cast<VkCommandBuffer>(primary);
    for (const auto& c : cmds) {
        switch (c.type) {
            case SmSecCmd::BIND_PIPE:
                sm_CmdBindPipeline(pcb, (VkPipelineBindPoint)c.u[0], (VkPipeline)(uintptr_t)c.h[0]); break;
            case SmSecCmd::BIND_DS:
                sm_CmdBindDescriptorSets(pcb, (VkPipelineBindPoint)c.u[0], (VkPipelineLayout)(uintptr_t)c.h[0],
                    c.u[1], c.u[2], c.blob.empty() ? nullptr : reinterpret_cast<const VkDescriptorSet*>(c.blob.data()),
                    (uint32_t)c.dyn_offs.size(), c.dyn_offs.empty() ? nullptr : c.dyn_offs.data()); break;
            case SmSecCmd::PUSH_CONST:
                sm_CmdPushConstants(pcb, (VkPipelineLayout)(uintptr_t)c.h[0], c.u[0], c.u[1], c.u[2],
                    c.blob.empty() ? nullptr : c.blob.data()); break;
            case SmSecCmd::SET_VP:
                sm_CmdSetViewport(pcb, c.u[0], c.u[1], reinterpret_cast<const VkViewport*>(c.blob.data())); break;
            case SmSecCmd::SET_SC:
                sm_CmdSetScissor(pcb, c.u[0], c.u[1], reinterpret_cast<const VkRect2D*>(c.blob.data())); break;
            case SmSecCmd::SET_CULL:
                sm_CmdSetCullMode(pcb, (VkCullModeFlags)c.u[0]); break;
            case SmSecCmd::SET_FF:
                sm_CmdSetFrontFace(pcb, (VkFrontFace)c.u[0]); break;
            case SmSecCmd::SET_TOPO:
                sm_CmdSetPrimitiveTopology(pcb, (VkPrimitiveTopology)c.u[0]); break;
            case SmSecCmd::SET_DTEST:
                sm_CmdSetDepthTestEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DWRITE:
                sm_CmdSetDepthWriteEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DOP:
                sm_CmdSetDepthCompareOp(pcb, (VkCompareOp)c.u[0]); break;
            case SmSecCmd::SET_DB_EN:
                sm_CmdSetDepthBoundsTestEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DB:
                sm_CmdSetDepthBounds(pcb, c.f[0], c.f[1]); break;
            case SmSecCmd::SET_STEST:
                sm_CmdSetStencilTestEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_SOP:
                sm_CmdSetStencilOp(pcb, c.u[0], (VkStencilOp)c.u[1], (VkStencilOp)c.u[2], (VkStencilOp)c.u[3], (VkCompareOp)c.u[4]); break;
            case SmSecCmd::SET_SREF:
                sm_CmdSetStencilReference(pcb, c.u[0], c.u[1]); break;
            case SmSecCmd::SET_SCMASK:
                sm_CmdSetStencilCompareMask(pcb, c.u[0], c.u[1]); break;
            case SmSecCmd::SET_SWMASK:
                sm_CmdSetStencilWriteMask(pcb, c.u[0], c.u[1]); break;
            case SmSecCmd::SET_DBIAS_EN:
                sm_CmdSetDepthBiasEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DBIAS:
                sm_CmdSetDepthBias(pcb, c.f[0], c.f[1], c.f[2]); break;
            case SmSecCmd::SET_DBIAS2: {
                VkDepthBiasRepresentationInfoEXT ri{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT, nullptr,
                    (VkDepthBiasRepresentationEXT)c.u[0], c.u[1] ? VK_TRUE : VK_FALSE};
                VkDepthBiasInfoEXT dbi{VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT, &ri, c.f[0], c.f[1], c.f[2]};
                sm_CmdSetDepthBias2EXT(pcb, &dbi);
                break;
            }
            case SmSecCmd::SET_RDISC:
                sm_CmdSetRasterizerDiscardEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_PREST:
                sm_CmdSetPrimitiveRestartEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_LW:
                sm_CmdSetLineWidth(pcb, c.f[0]); break;
            case SmSecCmd::SET_LSTIP:
                sm_CmdSetLineStippleEXT(pcb, c.u[0], (uint16_t)c.u[1]); break;
            case SmSecCmd::SET_BCONST:
                sm_CmdSetBlendConstants(pcb, c.f); break;
            case SmSecCmd::CLEAR_ATT: {
                const auto* atts = reinterpret_cast<const VkClearAttachment*>(c.blob.data());
                const auto* rects = reinterpret_cast<const VkClearRect*>(c.blob.data() + c.u[0] * sizeof(VkClearAttachment));
                sm_CmdClearAttachments(pcb, c.u[0], atts, c.u[1], rects); break;
            }
            case SmSecCmd::BARRIER: {
                if (c.u[6] == 1u) {
                    uint32_t mbc = c.u[3], bbc = c.u[4], ibc = c.u[5];
                    size_t need = mbc * sizeof(VkMemoryBarrier) + bbc * sizeof(VkBufferMemoryBarrier) + ibc * sizeof(VkImageMemoryBarrier);
                    if (c.blob.size() >= need) {
                        const uint8_t* p = c.blob.data();
                        const auto* mbs = mbc ? reinterpret_cast<const VkMemoryBarrier*>(p) : nullptr;
                        p += mbc * sizeof(VkMemoryBarrier);
                        const auto* bbs = bbc ? reinterpret_cast<const VkBufferMemoryBarrier*>(p) : nullptr;
                        p += bbc * sizeof(VkBufferMemoryBarrier);
                        const auto* ibs = ibc ? reinterpret_cast<const VkImageMemoryBarrier*>(p) : nullptr;
                        sm_CmdPipelineBarrier(pcb, (VkPipelineStageFlags)c.u[0], (VkPipelineStageFlags)c.u[1],
                                              (VkDependencyFlags)c.u[2], mbc, mbs, bbc, bbs, ibc, ibs);
                        break;
                    }
                } else if (c.u[6] == 2u) {
                    uint32_t mbc = c.u[3], bbc = c.u[4], ibc = c.u[5];
                    size_t need = mbc * sizeof(VkMemoryBarrier2) + bbc * sizeof(VkBufferMemoryBarrier2) + ibc * sizeof(VkImageMemoryBarrier2);
                    if (c.blob.size() >= need) {
                        const uint8_t* p = c.blob.data();
                        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                        di.dependencyFlags = (VkDependencyFlags)c.u[2];
                        di.memoryBarrierCount = mbc;
                        di.pMemoryBarriers = mbc ? reinterpret_cast<const VkMemoryBarrier2*>(p) : nullptr;
                        p += mbc * sizeof(VkMemoryBarrier2);
                        di.bufferMemoryBarrierCount = bbc;
                        di.pBufferMemoryBarriers = bbc ? reinterpret_cast<const VkBufferMemoryBarrier2*>(p) : nullptr;
                        p += bbc * sizeof(VkBufferMemoryBarrier2);
                        di.imageMemoryBarrierCount = ibc;
                        di.pImageMemoryBarriers = ibc ? reinterpret_cast<const VkImageMemoryBarrier2*>(p) : nullptr;
                        sm_CmdPipelineBarrier2(pcb, &di);
                        break;
                    }
                }
                sm_flush_draw_batch(primary);
                if (primary->in_render_pass) sm_sync_subpass_inputs(primary);
                emit_compute_barrier(primary);
                break;
            }
            case SmSecCmd::BEGIN_REND: {
                VkRenderingInfo ri{};
                size_t off = 0;
                memcpy(&ri, c.blob.data() + off, sizeof(VkRenderingInfo)); off += sizeof(VkRenderingInfo);
                ri.pNext = nullptr;
                uint32_t nc = c.u[0], has_dep = c.u[1], has_stn = c.u[2];
                ri.colorAttachmentCount = nc;
                ri.pColorAttachments = nc ? reinterpret_cast<const VkRenderingAttachmentInfo*>(c.blob.data() + off) : nullptr;
                off += nc * sizeof(VkRenderingAttachmentInfo);
                ri.pDepthAttachment = has_dep ? reinterpret_cast<const VkRenderingAttachmentInfo*>(c.blob.data() + off) : nullptr;
                off += has_dep * sizeof(VkRenderingAttachmentInfo);
                ri.pStencilAttachment = has_stn ? reinterpret_cast<const VkRenderingAttachmentInfo*>(c.blob.data() + off) : nullptr;
                sm_CmdBeginRendering(pcb, &ri); break;
            }
            case SmSecCmd::END_REND:
                sm_CmdEndRendering(pcb); break;
            case SmSecCmd::BEGIN_RP: {
                VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                rbi.renderPass = (VkRenderPass)(uintptr_t)c.h[0];
                rbi.framebuffer = (VkFramebuffer)(uintptr_t)c.h[1];
                rbi.renderArea = {{c.i[0], c.i[1]}, {c.u[0], c.u[1]}};
                rbi.clearValueCount = c.u[2];
                rbi.pClearValues = (c.u[2] && c.blob.size() >= c.u[2] * sizeof(VkClearValue))
                    ? reinterpret_cast<const VkClearValue*>(c.blob.data()) : nullptr;
                sm_CmdBeginRenderPass(pcb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                break;
            }
            case SmSecCmd::END_RP:
                sm_CmdEndRenderPass(pcb); break;
            case SmSecCmd::NEXT_SUBPASS:
                sm_CmdNextSubpass(pcb, (VkSubpassContents)c.u[0]); break;
            case SmSecCmd::COPY_BUF_TO_IMG:
                sm_CmdCopyBufferToImage(pcb, (VkBuffer)(uintptr_t)c.h[0], (VkImage)(uintptr_t)c.h[1],
                    (VkImageLayout)c.u[0], c.u[1], reinterpret_cast<const VkBufferImageCopy*>(c.blob.data())); break;
            case SmSecCmd::COPY_IMG_TO_BUF:
                sm_CmdCopyImageToBuffer(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    (VkBuffer)(uintptr_t)c.h[1], c.u[1], reinterpret_cast<const VkBufferImageCopy*>(c.blob.data())); break;
            case SmSecCmd::BIND_VB: {
                const VkBuffer* bs = reinterpret_cast<const VkBuffer*>(c.blob.data());
                const VkDeviceSize* os = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + c.u[1] * sizeof(VkBuffer));
                sm_CmdBindVertexBuffers(pcb, c.u[0], c.u[1], bs, os); break;
            }
            case SmSecCmd::BIND_IB:
                sm_CmdBindIndexBuffer(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkIndexType)c.u[0]); break;
            case SmSecCmd::DRAW:
                if (c.u[4] != 0u) sm_execute_draw_core(primary, c.u[0], c.u[1], c.u[2], 0, c.u[3], false, nullptr, 0, nullptr, 0, c.u[4]);
                else              sm_CmdDraw(pcb, c.u[0], c.u[1], c.u[2], c.u[3]);
                break;
            case SmSecCmd::DRAW_IDX:
                if (c.u[4] != 0u) sm_execute_draw_core(primary, c.u[0], c.u[1], c.u[2], c.i[0], c.u[3], true, nullptr, 0, nullptr, 0, c.u[4]);
                else              sm_CmdDrawIndexed(pcb, c.u[0], c.u[1], c.u[2], c.i[0], c.u[3]);
                break;
            case SmSecCmd::DRAW_IND:
                sm_CmdDrawIndirect(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.u[0], c.u[1]); break;
            case SmSecCmd::DRAW_IDX_IND:
                sm_CmdDrawIndexedIndirect(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.u[0], c.u[1]); break;
            case SmSecCmd::DRAW_IND_CNT:
                sm_CmdDrawIndirectCount(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0],
                    (VkBuffer)(uintptr_t)c.h[1], c.off[1], c.u[0], c.u[1]); break;
            case SmSecCmd::DRAW_IDX_IND_CNT:
                sm_CmdDrawIndexedIndirectCount(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0],
                    (VkBuffer)(uintptr_t)c.h[1], c.off[1], c.u[0], c.u[1]); break;
            case SmSecCmd::BEGIN_COND_REND: {
                VkConditionalRenderingBeginInfoEXT cr{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT, nullptr,
                    (VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkConditionalRenderingFlagsEXT)c.u[0]};
                sm_CmdBeginConditionalRenderingEXT(pcb, &cr); break;
            }
            case SmSecCmd::END_COND_REND:
                sm_CmdEndConditionalRenderingEXT(pcb); break;
            case SmSecCmd::BEGIN_Q:
                sm_CmdBeginQuery(pcb, (VkQueryPool)(uintptr_t)c.h[0], c.u[0], c.u[1]); break;
            case SmSecCmd::END_Q:
                sm_CmdEndQuery(pcb, (VkQueryPool)(uintptr_t)c.h[0], c.u[0]); break;
            case SmSecCmd::DISPATCH:
                sm_CmdDispatch(pcb, c.u[0], c.u[1], c.u[2]); break;
            case SmSecCmd::DISPATCH_IND:
                sm_CmdDispatchIndirect(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0]); break;
            case SmSecCmd::COPY_BUF:
                sm_CmdCopyBuffer(pcb, (VkBuffer)(uintptr_t)c.h[0], (VkBuffer)(uintptr_t)c.h[1],
                    c.u[0], reinterpret_cast<const VkBufferCopy*>(c.blob.data())); break;
            case SmSecCmd::FILL_BUF:
                sm_CmdFillBuffer(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.off[1], c.u[0]); break;
            case SmSecCmd::UPD_BUF:
                sm_CmdUpdateBuffer(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.off[1], c.blob.data()); break;
            case SmSecCmd::CLR_COL:
                sm_CmdClearColorImage(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    reinterpret_cast<const VkClearColorValue*>(c.blob.data()), c.u[1],
                    c.u[1] ? reinterpret_cast<const VkImageSubresourceRange*>(c.blob.data() + sizeof(VkClearColorValue)) : nullptr); break;
            case SmSecCmd::CLR_DEP:
                sm_CmdClearDepthStencilImage(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    reinterpret_cast<const VkClearDepthStencilValue*>(c.blob.data()), c.u[1],
                    c.u[1] ? reinterpret_cast<const VkImageSubresourceRange*>(c.blob.data() + sizeof(VkClearDepthStencilValue)) : nullptr); break;
            case SmSecCmd::BLIT_IMG:
                sm_CmdBlitImage(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    (VkImage)(uintptr_t)c.h[1], (VkImageLayout)c.u[1], c.u[2],
                    reinterpret_cast<const VkImageBlit*>(c.blob.data()), (VkFilter)c.u[3]); break;
            case SmSecCmd::COPY_IMG:
                sm_CmdCopyImage(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    (VkImage)(uintptr_t)c.h[1], (VkImageLayout)c.u[1], c.u[2],
                    reinterpret_cast<const VkImageCopy*>(c.blob.data())); break;
            case SmSecCmd::RESOLVE_IMG:
                sm_CmdResolveImage(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    (VkImage)(uintptr_t)c.h[1], (VkImageLayout)c.u[1], c.u[2],
                    reinterpret_cast<const VkImageResolve*>(c.blob.data())); break;
            case SmSecCmd::BIND_VB2_STRIDE: {
                bool has_strides = (c.u[2] != 0u || (c.u[2] == 0u && c.u[3] == 0u));
                if (has_strides && c.blob.size() >= c.u[1] * sizeof(VkDeviceSize)) {
                    const auto* strides = reinterpret_cast<const VkDeviceSize*>(c.blob.data());
                    for (uint32_t i = 0; i < c.u[1] && (c.u[0] + i) < SM_MAX_VTX_BINDINGS; ++i) {
                        primary->dyn_vtx_strides[c.u[0] + i] = (uint32_t)strides[i];
                        primary->has_dyn_vtx_stride[c.u[0] + i] = true;
                    }
                    primary->fast_ind.valid = false;
                }
                break;
            }
            case SmSecCmd::PUSH_DESC: {
                uint32_t wc = c.u[2];
                std::vector<VkWriteDescriptorSet> ws(wc);
                memcpy(ws.data(), c.blob.data(), wc * sizeof(VkWriteDescriptorSet));
                size_t off = wc * sizeof(VkWriteDescriptorSet);
                for (uint32_t i = 0; i < wc; ++i) {
                    ws[i].pNext = nullptr;
                    if (ws[i].pImageInfo) { ws[i].pImageInfo = reinterpret_cast<const VkDescriptorImageInfo*>(c.blob.data() + off); off += ws[i].descriptorCount * sizeof(VkDescriptorImageInfo); }
                    if (ws[i].pBufferInfo) { ws[i].pBufferInfo = reinterpret_cast<const VkDescriptorBufferInfo*>(c.blob.data() + off); off += ws[i].descriptorCount * sizeof(VkDescriptorBufferInfo); }
                    if (ws[i].pTexelBufferView) { ws[i].pTexelBufferView = reinterpret_cast<const VkBufferView*>(c.blob.data() + off); off += ws[i].descriptorCount * sizeof(VkBufferView); }
                }
                sm_CmdPushDescriptorSetKHR(pcb, (VkPipelineBindPoint)c.u[0], (VkPipelineLayout)(uintptr_t)c.h[0], c.u[1], wc, ws.data());
                break;
            }
            case SmSecCmd::SET_CWE: {
                VkBool32 en[SM_MAX_MRT];
                uint32_t cnt = std::min(c.u[0], SM_MAX_MRT);
                for (uint32_t k = 0; k < cnt; ++k) en[k] = ((c.u[1] & (1u << k)) != 0u) ? VK_TRUE : VK_FALSE;
                sm_CmdSetColorWriteEnableEXT(pcb, cnt, en);
                break;
            }
            case SmSecCmd::SET_DRECT:
                if (c.blob.size() >= (size_t)c.u[1] * sizeof(VkRect2D))
                    sm_CmdSetDiscardRectangleEXT(pcb, c.u[0], c.u[1], reinterpret_cast<const VkRect2D*>(c.blob.data()));
                break;
            case SmSecCmd::SET_DRECT_EN:
                sm_CmdSetDiscardRectangleEnableEXT(pcb, c.u[0] ? VK_TRUE : VK_FALSE);
                break;
            case SmSecCmd::SET_DRECT_MODE:
                sm_CmdSetDiscardRectangleModeEXT(pcb, (VkDiscardRectangleModeEXT)c.u[0]);
                break;
            case SmSecCmd::SET_VTX_IN: {
                size_t bsz = (size_t)c.u[0] * sizeof(VkVertexInputBindingDescription2EXT);
                size_t asz = (size_t)c.u[1] * sizeof(VkVertexInputAttributeDescription2EXT);
                if (c.blob.size() >= bsz + asz) {
                    const auto* bs = c.u[0] ? reinterpret_cast<const VkVertexInputBindingDescription2EXT*>(c.blob.data()) : nullptr;
                    const auto* as = c.u[1] ? reinterpret_cast<const VkVertexInputAttributeDescription2EXT*>(c.blob.data() + bsz) : nullptr;
                    sm_CmdSetVertexInputEXT(pcb, c.u[0], bs, c.u[1], as);
                }
                break;
            }
            case SmSecCmd::EXEC_CMDS: {
                uint32_t cnt = c.u[0];
                if (c.blob.size() >= (size_t)cnt * sizeof(VkCommandBuffer)) {
                    const auto* child_cbs = reinterpret_cast<const VkCommandBuffer*>(c.blob.data());
                    for (uint32_t k = 0; k < cnt; ++k) {
                        auto* child = reinterpret_cast<SmCommandBuffer*>(child_cbs[k]);
                        if (child && child->is_secondary) sm_replay_secondary_cb(primary, child, depth + 1u);
                    }
                }
                break;
            }
            case SmSecCmd::BEGIN_Q_IDX:
                sm_CmdBeginQueryIndexedEXT(pcb, (VkQueryPool)(uintptr_t)c.h[0], c.u[0], c.u[1], c.u[2]);
                break;
            case SmSecCmd::END_Q_IDX:
                sm_CmdEndQueryIndexedEXT(pcb, (VkQueryPool)(uintptr_t)c.h[0], c.u[0], c.u[1]);
                break;
            case SmSecCmd::SET_SAMPLE_LOCS: {
                if (c.u[0] == 0xFFFFFFFFu) {
                    sm_CmdSetSampleLocationsEnableEXT(pcb, c.u[1] ? VK_TRUE : VK_FALSE);
                } else {
                    VkSampleLocationsInfoEXT sli{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr,
                        (VkSampleCountFlagBits)c.u[1], {1u, 1u}, c.u[0],
                        c.u[0] > 0u && c.blob.size() >= c.u[0] * sizeof(VkSampleLocationEXT)
                            ? reinterpret_cast<const VkSampleLocationEXT*>(c.blob.data()) : nullptr};
                    sm_CmdSetSampleLocationsEXT(pcb, &sli);
                }
                break;
            }
            case SmSecCmd::SET_VRS: {
                VkExtent2D fs{c.u[0], c.u[1]};
                VkFragmentShadingRateCombinerOpKHR ops[2] = {
                    (VkFragmentShadingRateCombinerOpKHR)c.u[2],
                    (VkFragmentShadingRateCombinerOpKHR)c.u[3]
                };
                sm_CmdSetFragmentShadingRateKHR(pcb, &fs, ops);
                break;
            }
            case SmSecCmd::SET_REND_ATT_LOCS: {
                VkRenderingAttachmentLocationInfoKHR li{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, nullptr,
                    c.u[0], (c.u[1] && c.blob.size() >= c.u[0] * sizeof(uint32_t))
                                ? reinterpret_cast<const uint32_t*>(c.blob.data()) : nullptr};
                sm_CmdSetRenderingAttachmentLocationsKHR(pcb, &li);
                break;
            }
            case SmSecCmd::SET_REND_IN_ATT_IDXS: {
                VkRenderingInputAttachmentIndexInfoKHR ii{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR, nullptr,
                    c.u[0], (c.u[1] && c.blob.size() >= c.u[0] * sizeof(uint32_t))
                                ? reinterpret_cast<const uint32_t*>(c.blob.data()) : nullptr, nullptr, nullptr};
                sm_CmdSetRenderingInputAttachmentIndicesKHR(pcb, &ii);
                break;
            }
            case SmSecCmd::DRAW_MESH_TASKS:
                sm_CmdDrawMeshTasksEXT(pcb, c.u[0], c.u[1], c.u[2]);
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND:
                sm_CmdDrawMeshTasksIndirectEXT(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.u[0], c.u[1]);
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                sm_CmdDrawMeshTasksIndirectCountEXT(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0],
                                                    (VkBuffer)(uintptr_t)c.h[1], c.off[1], c.u[0], c.u[1]);
                break;
            default: break;
        }
    }
}
void sm_replay_secondary_cb(SmCommandBuffer* primary, SmCommandBuffer* sec, uint32_t depth) {
    sm_replay_cmds_vec(primary, sec->sec_cmds, depth);
}

