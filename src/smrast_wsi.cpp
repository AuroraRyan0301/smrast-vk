// smrast_wsi.cpp — Zero-Copy MIT-SHM XCB & Xlib WSI Presentation Bridge for SmRast-VK v0.7
// Copies H20 HBM3 swapchain framebuffer -> host staging buffer via pure Compute Queue (qf[2])
// and blits to Xvfb / X11 via xcb_shm_put_image OR XShmPutImage (zero-socket-copy for both XCB & Wine Xlib!).

#include "smrast_internal.h"
#include <xcb/xcb.h>
#include <xcb/shm.h>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/extensions/XShm.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

static uint64_t wsi_now_us() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

static void init_xcb_shm(SmSwapchain* sc, size_t bytes) {
    sc->shm_checked = true;
    SmSurface* surf = sc->surface;
    if (!surf || !surf->is_xcb || !surf->xcb_conn) return;

    sc->xcb_gc = xcb_generate_id(surf->xcb_conn);
    xcb_create_gc(surf->xcb_conn, sc->xcb_gc, surf->xcb_win, 0, nullptr);

    auto q_cookie = xcb_shm_query_version(surf->xcb_conn);
    auto* q_rep = xcb_shm_query_version_reply(surf->xcb_conn, q_cookie, nullptr);
    if (!q_rep) return;
    free(q_rep);

    for (int k = 0; k < 2; ++k) {
        int shmid = shmget(IPC_PRIVATE, bytes, IPC_CREAT | 0666);
        if (shmid < 0) goto fail_xcb;
        void* ptr = shmat(shmid, nullptr, 0);
        if (ptr == (void*)-1) { shmctl(shmid, IPC_RMID, nullptr); goto fail_xcb; }
        xcb_shm_seg_t seg = xcb_generate_id(surf->xcb_conn);
        auto att_c = xcb_shm_attach_checked(surf->xcb_conn, seg, (uint32_t)shmid, 0);
        xcb_generic_error_t* err = xcb_request_check(surf->xcb_conn, att_c);
        shmctl(shmid, IPC_RMID, nullptr);
        if (err) { free(err); shmdt(ptr); goto fail_xcb; }
        sc->shm_ids[k]  = shmid;
        sc->shm_segs[k] = seg;
        sc->shm_ptrs[k] = (uint8_t*)ptr;
    }
    sc->use_shm = true;
    sc->shm_bytes = bytes;
    return;
fail_xcb:
    for (int k = 0; k < 2; ++k) {
        if (sc->shm_segs[k]) { xcb_shm_detach(surf->xcb_conn, sc->shm_segs[k]); sc->shm_segs[k] = 0; }
        if (sc->shm_ptrs[k]) { shmdt(sc->shm_ptrs[k]); sc->shm_ptrs[k] = nullptr; }
    }
}

static bool g_xshm_err_flag = false;
static int xshm_err_handler(Display*, XErrorEvent*) { g_xshm_err_flag = true; return 0; }

static void init_xlib_shm(SmSwapchain* sc, Display* dpy, uint32_t w, uint32_t h) {
    sc->shm_checked = true;
    SmSurface* surf = sc->surface;
    if (!surf || surf->is_xcb || !dpy) return;
    sc->xlib_gc = (void*)XCreateGC(dpy, surf->xlib_win, 0, nullptr);
    if (!XShmQueryExtension(dpy)) return;

    int screen = DefaultScreen(dpy);
    Visual* vis = DefaultVisual(dpy, screen);
    size_t bytes = 0;
    for (int k = 0; k < 2; ++k) {
        auto* shminfo = new XShmSegmentInfo();
        memset(shminfo, 0, sizeof(*shminfo));
        XImage* ximg = XShmCreateImage(dpy, vis, 24, ZPixmap, nullptr, shminfo, w, h);
        if (!ximg) { delete shminfo; goto fail_xlib; }
        bytes = (size_t)ximg->bytes_per_line * (size_t)ximg->height;
        int shmid = shmget(IPC_PRIVATE, bytes, IPC_CREAT | 0666);
        if (shmid < 0) { XDestroyImage(ximg); delete shminfo; goto fail_xlib; }
        void* ptr = shmat(shmid, nullptr, 0);
        if (ptr == (void*)-1) { shmctl(shmid, IPC_RMID, nullptr); XDestroyImage(ximg); delete shminfo; goto fail_xlib; }
        shminfo->shmid = shmid;
        shminfo->shmaddr = (char*)ptr;
        shminfo->readOnly = False;
        ximg->data = (char*)ptr;

        g_xshm_err_flag = false;
        auto prev_err = XSetErrorHandler(xshm_err_handler);
        Status st = XShmAttach(dpy, shminfo);
        XSync(dpy, False);
        XSetErrorHandler(prev_err);
        shmctl(shmid, IPC_RMID, nullptr);
        if (!st || g_xshm_err_flag) {
            shmdt(ptr);
            ximg->data = nullptr;
            XDestroyImage(ximg);
            delete shminfo;
            goto fail_xlib;
        }
        sc->shm_ids[k] = shmid;
        sc->shm_ptrs[k] = (uint8_t*)ptr;
        sc->xlib_shm_imgs[k] = (void*)ximg;
        sc->xlib_shminfos[k] = (void*)shminfo;
    }
    sc->use_shm = true;
    sc->shm_bytes = bytes;
    return;
fail_xlib:
    for (int k = 0; k < 2; ++k) {
        if (sc->xlib_shminfos[k]) {
            auto* si = (XShmSegmentInfo*)sc->xlib_shminfos[k];
            XShmDetach(dpy, si);
            XSync(dpy, False);
            delete si;
            sc->xlib_shminfos[k] = nullptr;
        }
        if (sc->xlib_shm_imgs[k]) {
            XImage* xi = (XImage*)sc->xlib_shm_imgs[k];
            xi->data = nullptr;
            XDestroyImage(xi);
            sc->xlib_shm_imgs[k] = nullptr;
        }
        if (sc->shm_ptrs[k]) { shmdt(sc->shm_ptrs[k]); sc->shm_ptrs[k] = nullptr; }
    }
}

static void sm_wsi_stop_async_thread(SmSwapchain* sc) {
    if (!sc || !sc->wsi_thread_started) return;
    {
        std::lock_guard<std::mutex> lk(sc->wsi_mtx);
        sc->wsi_stop = true;
    }
    sc->wsi_cv.notify_all();
    if (sc->wsi_thread.joinable()) sc->wsi_thread.join();
    sc->wsi_thread_started = false;
    sc->wsi_stop = false;
    sc->wsi_has_job = false;
    sc->wsi_job_img = nullptr;
    sc->wsi_busy_img = nullptr;
}

void sm_wsi_cleanup_swapchain(SmSwapchain* sc) {
    if (!sc || !sc->surface) return;
    sm_wsi_stop_async_thread(sc);
    SmSurface* surf = sc->surface;
    if (surf->is_xcb && surf->xcb_conn) {
        if (sc->use_shm) {
            for (int k = 0; k < 2; ++k) {
                if (sc->shm_segs[k]) { xcb_shm_detach(surf->xcb_conn, sc->shm_segs[k]); sc->shm_segs[k] = 0; }
                if (sc->shm_ptrs[k]) { shmdt(sc->shm_ptrs[k]); sc->shm_ptrs[k] = nullptr; }
            }
            sc->use_shm = false;
        }
        if (sc->xcb_gc) {
            xcb_free_gc(surf->xcb_conn, sc->xcb_gc);
            sc->xcb_gc = 0;
        }
        xcb_flush(surf->xcb_conn);
    } else if (!surf->is_xcb && surf->xlib_dpy) {
        Display* dpy = surf->xlib_dpy;
        if (sc->use_shm) {
            for (int k = 0; k < 2; ++k) {
                if (sc->xlib_shminfos[k]) {
                    auto* shminfo = (XShmSegmentInfo*)sc->xlib_shminfos[k];
                    XShmDetach(dpy, shminfo);
                    XSync(dpy, False);
                    delete shminfo;
                    sc->xlib_shminfos[k] = nullptr;
                }
                if (sc->xlib_shm_imgs[k]) {
                    XImage* xi = (XImage*)sc->xlib_shm_imgs[k];
                    xi->data = nullptr;
                    XDestroyImage(xi);
                    sc->xlib_shm_imgs[k] = nullptr;
                }
                if (sc->shm_ptrs[k]) { shmdt(sc->shm_ptrs[k]); sc->shm_ptrs[k] = nullptr; }
            }
            sc->use_shm = false;
        }
        if (sc->xlib_gc) {
            XFreeGC(dpy, (GC)sc->xlib_gc);
            sc->xlib_gc = nullptr;
        }
        XFlush(dpy);
    }
}

static uint64_t g_prof_last_report_us = 0;
static uint64_t g_prof_last_frames = 0;

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2")))
static void sm_copy_rgba_to_bgra_avx2(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) {
    const __m256i shuf = _mm256_setr_epi8(
        2, 1, 0, 3,  6, 5, 4, 7,  10, 9, 8, 11,  14, 13, 12, 15,
        2, 1, 0, 3,  6, 5, 4, 7,  10, 9, 8, 11,  14, 13, 12, 15);
    const __m256i alpha = _mm256_set1_epi32((int)0xFF000000u);
    size_t i = 0;
    for (; i + 64 <= bytes; i += 64) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(src + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + i + 32));
        v0 = _mm256_or_si256(_mm256_shuffle_epi8(v0, shuf), alpha);
        v1 = _mm256_or_si256(_mm256_shuffle_epi8(v1, shuf), alpha);
        _mm256_storeu_si256((__m256i*)(dst + i), v0);
        _mm256_storeu_si256((__m256i*)(dst + i + 32), v1);
    }
    for (; i + 4 <= bytes; i += 4) {
        uint32_t p; memcpy(&p, src + i, 4);
        uint32_t q = (p & 0x0000FF00u) | ((p & 0x000000FFu) << 16) | ((p >> 16) & 0x000000FFu) | 0xFF000000u;
        memcpy(dst + i, &q, 4);
    }
}
#endif

static inline void sm_copy_rgba_to_bgra_fast(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t bytes) {
#if defined(__x86_64__) && defined(__GNUC__)
    static int has_avx2 = -1;
    if (has_avx2 < 0) has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
    if (has_avx2) { sm_copy_rgba_to_bgra_avx2(dst, src, bytes); return; }
#endif
    uint32_t* __restrict d32 = reinterpret_cast<uint32_t*>(dst);
    const uint32_t* __restrict s32 = reinterpret_cast<const uint32_t*>(src);
    const size_t n = bytes >> 2;
    for (size_t i = 0; i < n; ++i) {
        uint32_t p = s32[i];
        d32[i] = (p & 0x0000FF00u) | ((p & 0x000000FFu) << 16) | ((p >> 16) & 0x000000FFu) | 0xFF000000u;
    }
}

static void sm_wsi_run_x11_blit_sync(SmSwapchain* sc, SmSurface* surf, Display* xlib_dpy,
                                     const uint8_t* src, uint32_t w, uint32_t h, size_t bytes, bool need_swap) {
    uint32_t sidx = sc->shm_idx & 1u;
    if (surf->is_xcb && surf->xcb_conn) {
        if (!sc->shm_checked) init_xcb_shm(sc, bytes);
        if (sc->use_shm && sc->shm_ptrs[sidx] && sc->shm_bytes >= bytes) {
            if (!need_swap) {
                memcpy(sc->shm_ptrs[sidx], src, bytes);
            } else {
                sm_copy_rgba_to_bgra_fast(sc->shm_ptrs[sidx], src, bytes);
            }
            if (sc->shm_in_flight)
                free(xcb_get_input_focus_reply(surf->xcb_conn, xcb_get_input_focus(surf->xcb_conn), nullptr));
            xcb_shm_put_image(surf->xcb_conn, surf->xcb_win, sc->xcb_gc,
                              (uint16_t)w, (uint16_t)h, 0, 0, (uint16_t)w, (uint16_t)h,
                              0, 0, 24, XCB_IMAGE_FORMAT_Z_PIXMAP, 0, sc->shm_segs[sidx], 0);
            xcb_flush(surf->xcb_conn);
            sc->shm_idx++;
            sc->shm_in_flight = true;
        } else {
            std::vector<uint8_t> tmp;
            if (need_swap) {
                tmp.resize(bytes);
                for (size_t i = 0; i < bytes; i += 4) {
                    tmp[i+0] = src[i+2]; tmp[i+1] = src[i+1]; tmp[i+2] = src[i+0]; tmp[i+3] = 255;
                }
                src = tmp.data();
            }
            const uint32_t strip_h = 64;
            for (uint32_t y = 0; y < h; y += strip_h) {
                uint32_t ch = (y + strip_h <= h) ? strip_h : (h - y);
                xcb_put_image(surf->xcb_conn, XCB_IMAGE_FORMAT_Z_PIXMAP, surf->xcb_win, sc->xcb_gc,
                              (uint16_t)w, (uint16_t)ch, 0, (int16_t)y, 0, 24,
                              (uint32_t)(ch * w * 4), src + (size_t)y * w * 4);
            }
            xcb_flush(surf->xcb_conn);
        }
    } else if (!surf->is_xcb && xlib_dpy) {
        if (!sc->shm_checked) init_xlib_shm(sc, xlib_dpy, w, h);
        if (sc->use_shm && sc->shm_ptrs[sidx] && sc->xlib_shm_imgs[sidx] && sc->xlib_gc && sc->shm_bytes >= bytes) {
            if (!need_swap) {
                memcpy(sc->shm_ptrs[sidx], src, bytes);
            } else {
                sm_copy_rgba_to_bgra_fast(sc->shm_ptrs[sidx], src, bytes);
            }
            if (sc->shm_in_flight) XSync(xlib_dpy, False);
            XShmPutImage(xlib_dpy, surf->xlib_win, (GC)sc->xlib_gc, (XImage*)sc->xlib_shm_imgs[sidx],
                         0, 0, 0, 0, w, h, False);
            XFlush(xlib_dpy);
            sc->shm_idx++;
            sc->shm_in_flight = true;
        } else {
            std::vector<uint8_t> tmp;
            if (need_swap) {
                tmp.resize(bytes);
                for (size_t i = 0; i < bytes; i += 4) {
                    tmp[i+0] = src[i+2]; tmp[i+1] = src[i+1]; tmp[i+2] = src[i+0]; tmp[i+3] = 255;
                }
                src = tmp.data();
            }
            GC gc = sc->xlib_gc ? (GC)sc->xlib_gc : XCreateGC(xlib_dpy, surf->xlib_win, 0, nullptr);
            int screen = DefaultScreen(xlib_dpy);
            Visual* vis = DefaultVisual(xlib_dpy, screen);
            XImage* xi = XCreateImage(xlib_dpy, vis, 24, ZPixmap, 0, (char*)src, w, h, 32, (int)(w * 4));
            if (xi) {
                XPutImage(xlib_dpy, surf->xlib_win, gc, xi, 0, 0, 0, 0, w, h);
                xi->data = nullptr;
                XDestroyImage(xi);
            }
            if (!sc->xlib_gc) XFreeGC(xlib_dpy, gc);
            XFlush(xlib_dpy);
        }
    }
}

static bool sm_wsi_ensure_async_thread(SmSwapchain* sc) {
    if (sc->wsi_thread_started) return true;
    if (sc->wsi_async_failed || !sc->surface) return false;
    SmSurface* surf = sc->surface;
    Display* priv_dpy = nullptr;
    if (!surf->is_xcb) {
        if (!surf->xlib_dpy) { sc->wsi_async_failed = true; return false; }
        const char* dname = DisplayString(surf->xlib_dpy);
        priv_dpy = XOpenDisplay(dname);
        if (!priv_dpy) { sc->wsi_async_failed = true; return false; }
    } else if (!surf->xcb_conn) {
        sc->wsi_async_failed = true;
        return false;
    }
    sc->wsi_stop = false;
    sc->wsi_has_job = false;
    sc->wsi_job_img = nullptr;
    sc->wsi_busy_img = nullptr;
    sc->wsi_thread_started = true;
    sc->wsi_thread = std::thread([sc, priv_dpy]() {
        SmSurface* s = sc->surface;
        while (true) {
            SmImage* jimg = nullptr;
            uint32_t jw = 0, jh = 0;
            bool jswap = false;
            {
                std::unique_lock<std::mutex> lk(sc->wsi_mtx);
                sc->wsi_cv.wait(lk, [&] { return sc->wsi_stop || sc->wsi_has_job; });
                if (sc->wsi_stop && !sc->wsi_has_job) break;
                jimg = sc->wsi_job_img;
                jw = sc->wsi_job_w;
                jh = sc->wsi_job_h;
                jswap = sc->wsi_job_swap;
                sc->wsi_job_img = nullptr;
                sc->wsi_has_job = false;
                sc->wsi_busy_img = jimg;
            }
            if (jimg && jimg->host_ptr) {
                size_t jbytes = (size_t)jw * (size_t)jh * 4u;
                sm_wsi_run_x11_blit_sync(sc, s, priv_dpy, (const uint8_t*)jimg->host_ptr, jw, jh, jbytes, jswap);
            }
            {
                std::lock_guard<std::mutex> lk(sc->wsi_mtx);
                sc->wsi_busy_img = nullptr;
            }
            sc->wsi_cv.notify_all();
        }
        // Clean up private Xlib SHM/GC/Display on thread exit before sm_wsi_cleanup_swapchain returns!
        if (priv_dpy) {
            if (sc->use_shm) {
                for (int k = 0; k < 2; ++k) {
                    if (sc->xlib_shminfos[k]) {
                        auto* shminfo = (XShmSegmentInfo*)sc->xlib_shminfos[k];
                        XShmDetach(priv_dpy, shminfo);
                        XSync(priv_dpy, False);
                        delete shminfo;
                        sc->xlib_shminfos[k] = nullptr;
                    }
                    if (sc->xlib_shm_imgs[k]) {
                        XImage* xi = (XImage*)sc->xlib_shm_imgs[k];
                        xi->data = nullptr;
                        XDestroyImage(xi);
                        sc->xlib_shm_imgs[k] = nullptr;
                    }
                    if (sc->shm_ptrs[k]) { shmdt(sc->shm_ptrs[k]); sc->shm_ptrs[k] = nullptr; }
                }
                sc->use_shm = false;
            }
            if (sc->xlib_gc) { XFreeGC(priv_dpy, (GC)sc->xlib_gc); sc->xlib_gc = nullptr; }
            XFlush(priv_dpy);
            XCloseDisplay(priv_dpy);
            sc->shm_checked = false;
            sc->shm_in_flight = false;
        }
    });
    return true;
}

void sm_wsi_blit_to_surface(SmSwapchain* sc, SmImage* img, SmQueue* present_q,
                            uint32_t wait_sem_cnt, const VkSemaphore* wait_sems) {
    if (!sc || !sc->surface || !img || !img->host_ptr) return;
    SmDevice* dev = sc->dev;
    SmQueue* pq = present_q ? present_q : dev->main_queue;
    uint32_t w = sc->extent.width;
    uint32_t h = sc->extent.height;
    size_t bytes = (size_t)w * h * 4;

    uint64_t t0 = g_sm_prof_en ? wsi_now_us() : 0;

    // 1. Pipelined 2-slot Present Ring (for >=3 swapchain images):
    //    Submit Frame N's GPU->Host DMA copy asynchronously, then wait & XShmPutImage Frame N-1!
    //    Completely hides X11 swizzle/blit + CPU command recording behind GPU compute execution!
    //    v1.6: Only fall back to synchronous wait during actively triggered X-Ray capture frames (g_sm_xray_frames > 0).
    static const bool kNoPipePresent = (getenv("SMRAST_NO_PIPELINE_PRESENT") != nullptr);
    static const bool kNoAsyncWsi    = (getenv("SMRAST_NO_ASYNC_WSI") != nullptr);
    bool pipeline_ok = (!kNoPipePresent && sc->images.size() >= 3u &&
                        sc->present_fences[0] && sc->present_fences[1] &&
                        g_sm_xray_frames.load(std::memory_order_relaxed) <= 0);
    // Ensure async presenter thread is not still reading img->host_ptr before GPU DMA overwrites it!
    if (sc->wsi_thread_started) {
        std::unique_lock<std::mutex> lk(sc->wsi_mtx);
        sc->wsi_cv.wait(lk, [&] { return sc->wsi_busy_img != img && sc->wsi_job_img != img; });
    }
    uint32_t cur  = sc->present_ring_idx & 1u;
    uint32_t prev = 1u - cur;
    sc->present_ring_idx++;

    // Ensure cur slot's previous DMA (from Frame N-2) is complete before resetting its command pool
    if (sc->pending_present_img[cur] && sc->present_fences[cur]) {
        dev->fn.WaitForFences(dev->real_dev, 1, &sc->present_fences[cur], VK_TRUE, UINT64_MAX);
        sc->pending_present_img[cur] = nullptr;
    }

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    dev->fn.ResetCommandPool(dev->real_dev, sc->present_pools[cur], 0);
    dev->fn.BeginCommandBuffer(sc->present_cmds[cur], &bi);
    VkMemoryBarrier pmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT};
    dev->fn.CmdPipelineBarrier(sc->present_cmds[cur],
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pmb, 0, nullptr, 0, nullptr);
    if (img->attach_buf && (img->attach_dirty || !img->real_img || !img->real_layout_inited)) {
        VkBufferCopy cp{0, 0, bytes};
        dev->fn.CmdCopyBuffer(sc->present_cmds[cur], img->attach_buf, img->host_buf, 1, &cp);
    } else if (img->real_img) {
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        dev->fn.CmdPipelineBarrier(sc->present_cmds[cur],
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {w, h, 1};
        dev->fn.CmdCopyImageToBuffer(sc->present_cmds[cur], img->real_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img->host_buf, 1, &bic);
        ib.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        dev->fn.CmdPipelineBarrier(sc->present_cmds[cur],
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &ib);
    }
    dev->fn.EndCommandBuffer(sc->present_cmds[cur]);

    VkPipelineStageFlags wait_stages[8];
    uint32_t nw = std::min(wait_sem_cnt, 8u);
    for (uint32_t i = 0; i < nw; ++i) wait_stages[i] = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, nw, nw ? wait_sems : nullptr, nw ? wait_stages : nullptr, 1, &sc->present_cmds[cur]};
    if (sc->present_fences[cur]) {
        dev->fn.ResetFences(dev->real_dev, 1, &sc->present_fences[cur]);
        {
            std::lock_guard<std::mutex> qlk(pq->mtx);
            dev->fn.QueueSubmit(pq->real_q, 1, &si, sc->present_fences[cur]);
        }
    } else {
        std::lock_guard<std::mutex> qlk(pq->mtx);
        dev->fn.QueueSubmit(pq->real_q, 1, &si, VK_NULL_HANDLE);
    }
    sc->pending_present_img[cur] = img;

    SmImage* blit_img = nullptr;
    if (pipeline_ok && sc->present_frames > 0) {
        if (sc->pending_present_img[prev]) {
            dev->fn.WaitForFences(dev->real_dev, 1, &sc->present_fences[prev], VK_TRUE, UINT64_MAX);
            blit_img = sc->pending_present_img[prev];
            sc->pending_present_img[prev] = nullptr;
        }
    } else {
        if (sc->pending_present_img[prev] && sc->present_fences[prev]) {
            dev->fn.WaitForFences(dev->real_dev, 1, &sc->present_fences[prev], VK_TRUE, UINT64_MAX);
            sc->pending_present_img[prev] = nullptr;
        }
        if (sc->present_fences[cur]) dev->fn.WaitForFences(dev->real_dev, 1, &sc->present_fences[cur], VK_TRUE, UINT64_MAX);
        else { std::lock_guard<std::mutex> qlk(pq->mtx); dev->fn.QueueWaitIdle(pq->real_q); }
        blit_img = img;
        sc->pending_present_img[cur] = nullptr;
    }

    uint64_t t1 = g_sm_prof_en ? wsi_now_us() : 0;
    if (g_sm_prof_en) g_sm_prof.wsi_gpu_us.fetch_add(t1 - t0, std::memory_order_relaxed);
    if (!blit_img || !blit_img->host_ptr) { sc->present_frames++; return; }

    const uint8_t* src = (const uint8_t*)blit_img->host_ptr;
    bool need_swap = (sc->format == VK_FORMAT_R8G8B8A8_UNORM || sc->format == VK_FORMAT_R8G8B8A8_SRGB);

    SmSurface* surf = sc->surface;
    bool use_async_wsi = (!kNoAsyncWsi && pipeline_ok && (sc->wsi_thread_started || (!sc->shm_checked && sm_wsi_ensure_async_thread(sc))));
    if (use_async_wsi) {
        std::unique_lock<std::mutex> lk(sc->wsi_mtx);
        sc->wsi_cv.wait(lk, [&] { return !sc->wsi_has_job; });
        sc->wsi_job_img = blit_img;
        sc->wsi_job_w = w;
        sc->wsi_job_h = h;
        sc->wsi_job_swap = need_swap;
        sc->wsi_has_job = true;
        lk.unlock();
        sc->wsi_cv.notify_one();
    } else {
        if (sc->wsi_thread_started) {
            // Drain async presenter cleanly before synchronous blit (e.g., X-Ray frame)
            std::unique_lock<std::mutex> lk(sc->wsi_mtx);
            sc->wsi_cv.wait(lk, [&] { return !sc->wsi_has_job && sc->wsi_busy_img == nullptr; });
            // Reuse the async thread even on X-Ray frames so private Display*/SHM ownership never crosses threads!
            sc->wsi_job_img = blit_img;
            sc->wsi_job_w = w;
            sc->wsi_job_h = h;
            sc->wsi_job_swap = need_swap;
            sc->wsi_has_job = true;
            lk.unlock();
            sc->wsi_cv.notify_one();
            lk.lock();
            sc->wsi_cv.wait(lk, [&] { return !sc->wsi_has_job && sc->wsi_busy_img == nullptr; });
        } else {
            sm_wsi_run_x11_blit_sync(sc, surf, surf->xlib_dpy, src, w, h, bytes, need_swap);
        }
    }

    uint64_t t2 = g_sm_prof_en ? wsi_now_us() : 0;
    if (g_sm_prof_en) g_sm_prof.wsi_x11_us.fetch_add(t2 - t1, std::memory_order_relaxed);

    sc->present_frames++;
    if (g_sm_prof_en) {
        if (g_prof_last_report_us == 0) {
            g_prof_last_report_us = t2;
            g_prof_last_frames = sc->present_frames;
        } else if (sc->present_frames - g_prof_last_frames >= 30 || (t2 - g_prof_last_report_us) >= 3000000ULL) {
            uint64_t df = sc->present_frames - g_prof_last_frames;
            double dt_ms = (double)(t2 - g_prof_last_report_us) / 1000.0;
            double ms_pf = df ? (dt_ms / df) : 0.0;
            double fps   = dt_ms > 0.0 ? (df * 1000.0 / dt_ms) : 0.0;
            auto take = [](std::atomic<uint64_t>& a) { return a.exchange(0, std::memory_order_relaxed); };
            double invf = df ? (1.0 / (double)df) : 0.0;
            uint64_t rp   = take(g_sm_prof.rp_begins);
            uint64_t rclr = take(g_sm_prof.rp_clears);
            uint64_t rsk  = take(g_sm_prof.rp_skip_clears);
            uint64_t si2a = take(g_sm_prof.sync_i2a);
            uint64_t sa2i = take(g_sm_prof.sync_a2i);
            uint64_t sask = take(g_sm_prof.sync_a2i_skip);
            uint64_t dr   = take(g_sm_prof.draws_total);
            uint64_t dsm  = take(g_sm_prof.draws_small_tri);
            uint64_t dind = take(g_sm_prof.draws_indirect);
            uint64_t ddep = take(g_sm_prof.draws_depth_only);
            uint64_t dbat = take(g_sm_prof.draws_batchable);
            uint64_t mbat = take(g_sm_prof.mega_batches);
            uint64_t mdrw = take(g_sm_prof.mega_draws_merged);
            uint64_t mbl  = take(g_sm_prof.bindless_draws);
            uint64_t acs  = take(g_sm_prof.app_dispatches);
            uint64_t blt  = take(g_sm_prof.blits);
            uint64_t cpy  = take(g_sm_prof.copies);
            uint64_t sub  = take(g_sm_prof.submits);
            uint64_t wfu  = take(g_sm_prof.wait_fences_us);
            uint64_t wsu  = take(g_sm_prof.wait_sems_us);
            uint64_t wgu  = take(g_sm_prof.wsi_gpu_us);
            uint64_t wxu  = take(g_sm_prof.wsi_x11_us);
            fprintf(stderr,
                "[SmRast-PROF] F#%llu: %.2f FPS (%.1f ms/f) | WSI(gpu=%.1fms x11=%.1fms shm=%d) Wait(f=%.1fms s=%.1fms) | "
                "RP=%.1f (clr=%.1f skip=%.1f) Sync(i2a=%.1f a2i=%.1f skip=%.1f) | "
                "Draws=%.1f (quad=%.1f ind=%.1f dep=%.1f batchable=%.1f) Mega(b=%.1f d=%.1f bl=%.1f) AppCS=%.1f Blit=%.1f Cpy=%.1f Sub=%.1f\n",
                (unsigned long long)sc->present_frames, fps, ms_pf,
                wgu * invf / 1000.0, wxu * invf / 1000.0, sc->use_shm ? 1 : 0,
                wfu * invf / 1000.0, wsu * invf / 1000.0,
                rp * invf, rclr * invf, rsk * invf,
                si2a * invf, sa2i * invf, sask * invf,
                dr * invf, dsm * invf, dind * invf, ddep * invf, dbat * invf,
                mbat * invf, mdrw * invf, mbl * invf,
                acs * invf, blt * invf, cpy * invf, sub * invf);
            if (g_sm_diag_en) {
                fprintf(stderr,
                    "[SmRast-DIAG] F#%llu: Breaks(ind=%.1f fspipe=%.1f rtds=%.1f nonbl_set=%.1f push=%.1f state=%.1f cap=%.1f ext=%.1f) "
                    "NonBatch(blend=%.1f dtest=%.1f pushdesc=%.1f other=%.1f) VsRuns=%.1f BlFull=%.1f\n",
                    (unsigned long long)sc->present_frames,
                    take(g_sm_prof.brk_ind) * invf, take(g_sm_prof.brk_fspipe) * invf,
                    take(g_sm_prof.brk_rtds) * invf, take(g_sm_prof.brk_nonbl_set) * invf,
                    take(g_sm_prof.brk_push) * invf, take(g_sm_prof.brk_state) * invf,
                    take(g_sm_prof.brk_cap) * invf, take(g_sm_prof.brk_ext) * invf,
                    take(g_sm_prof.nb_blend) * invf, take(g_sm_prof.nb_dtest) * invf,
                    take(g_sm_prof.nb_pushdesc) * invf, take(g_sm_prof.nb_other) * invf,
                    take(g_sm_prof.vs_runs_total) * invf, take(g_sm_prof.bl_full_set_draws) * invf);
            }
            {
                uint64_t wdef = take(g_sm_prof.wave_rt_deferred);
                uint64_t xdef = take(g_sm_prof.wave_cross_rp_defer);
                uint64_t s1p  = take(g_sm_prof.wave_stage1_paired);
                if (wdef > 0u || xdef > 0u || s1p > 0u) {
                    fprintf(stderr,
                        "[SmWave-PROF] F#%llu: xRP(def=%.1f mrg=%.1f | bar=%.1f cpy=%.1f dsp=%.1f nm=%.1f oth=%.1f) S1pair=%.1f | RT(def=%.1f fl=%.1f w1=%.1f w2+=%.1f j2+=%.1f | img=%.1f buf=%.1f slot=%.1f end=%.1f)\n",
                        (unsigned long long)sc->present_frames,
                        xdef * invf, take(g_sm_prof.wave_cross_rp_merged) * invf,
                        take(g_sm_prof.wave_xrp_bar) * invf, take(g_sm_prof.wave_xrp_cpy) * invf,
                        take(g_sm_prof.wave_xrp_disp) * invf, take(g_sm_prof.wave_xrp_nomatch) * invf,
                        take(g_sm_prof.wave_xrp_other) * invf, s1p * invf,
                        wdef * invf, take(g_sm_prof.wave_flushes) * invf,
                        take(g_sm_prof.wave_waves_n1) * invf, take(g_sm_prof.wave_waves_n2p) * invf,
                        take(g_sm_prof.wave_jobs_in_n2p) * invf,
                        take(g_sm_prof.wave_flush_img) * invf, take(g_sm_prof.wave_flush_buf) * invf,
                        take(g_sm_prof.wave_flush_slot) * invf, take(g_sm_prof.wave_flush_end) * invf);
                }
            }
            fflush(stderr);
            g_prof_last_report_us = t2;
            g_prof_last_frames = sc->present_frames;
        }
    }
    if (sc->present_frames <= 10 || sc->present_frames == 30 || (sc->present_frames % 60) == 0) {
        const uint32_t* px32 = reinterpret_cast<const uint32_t*>(src);
        uint32_t mid = px32[(h / 2) * w + (w / 2)];
        uint32_t nz = 0;
        for (size_t k = 0; k < (size_t)w * h; k += 37) if ((px32[k] & 0x00FFFFFFu) != 0) nz++;
        fprintf(stderr, "[SmRast-WSI] Presented frame #%llu (%ux%u, shm=%d, mid=0x%08x, lit_samples=%u)\n",
                (unsigned long long)sc->present_frames, w, h, sc->use_shm ? 1 : 0, mid, nz);
        fflush(stderr);
    }
}
