#include "smrast/capture/calllog_internal.h"
#include "smrast/common/host_quota.h"
#include "smrast/capture/serialize_arena.h"

bool g_sm_calllog_enabled = false;

namespace smrast::capture {
CallLogState g_cl;
bool g_cl_standalone_layer = false;
} // namespace smrast::capture

using namespace smrast::capture;

void sm_calllog_set_standalone_layer(bool standalone) {
    smrast::capture::g_cl_standalone_layer = standalone;
}

void sm_calllog_init_env() {
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.inited) return;
    g_cl.inited = true;
    if (!smrast::capture::g_cl_standalone_layer) {
        // Avoid double-recording when VkLayer_SMRAST_calllog.so is active above libvulkan_smrast.so!
        if (const char* act = getenv("SMRAST_CALLLOG_LAYER_ACTIVE"); act && atoi(act) != 0) return;
        if (const char* layers = getenv("VK_INSTANCE_LAYERS"); layers && strstr(layers, "VK_LAYER_SMRAST_calllog")) return;
    }
    const char* d = getenv("SMRAST_CALLLOG_DIR");
    if (!d || !*d) return;
    if (const char* pf = getenv("SMRAST_CALLLOG_PROC"); pf && *pf) {
        char cmdline[4096]{};
        FILE* cf = fopen("/proc/self/cmdline", "rb");
        size_t n = 0;
        if (cf) { n = fread(cmdline, 1, sizeof(cmdline) - 1, cf); fclose(cf); }
        cmdline[n] = '\0';
        // Match ONLY argv[0] (first NUL-terminated token) so wrapper launchers (proton/umu.exe) never match!
        if (!strstr(cmdline, pf)) return;
    }
    g_cl.dir = d;
    mkdir(g_cl.dir.c_str(), 0755);
    const char* p = getenv("SMRAST_CALLLOG_POOL");
    g_cl.pool_dir = (p && *p) ? std::string(p) : (g_cl.dir + "/pool");
    mkdir(g_cl.pool_dir.c_str(), 0755);

    if (const char* ld = getenv("SMRAST_CALLLOG_LIVE_DUMP"); ld && *ld) {
        g_cl.live_dump.parse(ld);
        if (g_cl.live_dump.enabled) {
            g_cl.live_dir = g_cl.dir + "/live_frames";
            mkdir(g_cl.live_dir.c_str(), 0755);
        }
    }
    if (const char* g = getenv("SMRAST_CALLLOG_GOP"); g && *g) {
        int gv = atoi(g);
        if (gv > 0) g_cl.gop_interval = (uint32_t)gv;
    }
    if (const char* lv = getenv("SMRAST_CALLLOG_ZSTD_LEVEL"); lv && *lv) {
        int v = atoi(lv);
        if (v >= 1 && v <= 19) g_cl.zstd.level = v;
    }
    if (const char* pf = getenv("SMRAST_CALLLOG_PROFILE"); pf && atoi(pf) != 0) {
        g_cl.profile_dirty = true;
    }
    if (const char* fc = getenv("SMRAST_CALLLOG_FASTCDC"); fc && *fc) {
        g_cl.fastcdc_enabled = (atoi(fc) != 0);
    }
    const char* dm = getenv("SMRAST_CALLLOG_DIRTY_MODE");
    if (dm && *dm) {
        if (strcmp(dm, "writewatch") == 0) g_cl.dirty_mode = DirtyMode::WRITEWATCH;
        else if (strcmp(dm, "uffd") == 0 || strcmp(dm, "pagemap_scan") == 0) g_cl.dirty_mode = DirtyMode::UFFD_WP;
        else if (strcmp(dm, "softdirty") == 0) g_cl.dirty_mode = DirtyMode::SOFTDIRTY;
        else if (strcmp(dm, "memcmp") == 0) g_cl.dirty_mode = DirtyMode::MEMCMP;
        else if (strcmp(dm, "touched") == 0 || strcmp(dm, "touched_range") == 0) g_cl.dirty_mode = DirtyMode::TOUCHED;
        else g_cl.dirty_mode = DirtyMode::AUTO;
    }
    g_cl.async_diff = (g_cl.dirty_mode != DirtyMode::MEMCMP);
    if (const char* ad = getenv("SMRAST_CALLLOG_ASYNC_DIFF"); ad && *ad) {
        g_cl.async_diff = (atoi(ad) != 0);
    }
    if (const char* dd = getenv("SMRAST_CALLLOG_DEDUP_DS"); dd && *dd) {
        g_cl.dedup_ds = (atoi(dd) != 0);
    }
    if (const char* sr = getenv("SMRAST_CALLLOG_SKIP_READBACK"); sr && *sr) {
        g_cl.skip_readback_enabled = (atoi(sr) != 0);
    }
    if (g_cl.dirty_mode == DirtyMode::SOFTDIRTY || g_cl.dirty_mode == DirtyMode::AUTO || g_cl.dirty_mode == DirtyMode::UFFD_WP) {
        g_cl.clear_refs_fd = open("/proc/self/clear_refs", O_WRONLY | O_CLOEXEC);
        g_cl.pagemap_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    }
    if (g_cl.dirty_mode == DirtyMode::AUTO || g_cl.dirty_mode == DirtyMode::UFFD_WP) {
        uffd_wp_probe_init();
    }
    if (const char* ru = getenv("SMRAST_REQUIRE_UFFD"); ru && atoi(ru) != 0 && !g_cl.uffd_wp_ready) {
        const auto hq = smrast::common::probe_host_quota(/*probe_uffd=*/true);
        fprintf(stderr, "[SmCallLog] FATAL: SMRAST_REQUIRE_UFFD=1 but uffd_wp is unavailable (%s); refusing silent fallback to writewatch\n",
                hq.uffd_errno ? strerror(hq.uffd_errno) : (g_cl.pagemap_fd < 0 ? "pagemap_fd unavailable" : "self-test/mode failed"));
        fflush(stderr);
        g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
        g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
        if (g_cl.clear_refs_fd >= 0) { close(g_cl.clear_refs_fd); g_cl.clear_refs_fd = -1; }
        if (g_cl.pagemap_fd >= 0) { close(g_cl.pagemap_fd); g_cl.pagemap_fd = -1; }
        if (getenv("SMRAST_REQUIRE_UFFD_NO_EXIT") && atoi(getenv("SMRAST_REQUIRE_UFFD_NO_EXIT")) != 0) return;
        std::_Exit(18);
    }
    bool auto_touched = true;
    if (const char* at = getenv("SMRAST_CALLLOG_AUTO_TOUCHED"); at && *at) {
        auto_touched = (atoi(at) != 0);
    }
    // Enable per-slab CB touched-range tracking when explicitly requested OR in AUTO mode
    // (on hosts without userfaultfd, handles all non-BDA slabs at zero SIGSEGV/mprotect cost;
    //  on UFFD hosts, also handles HOST_CACHED non-BDA staging slabs that UFFD cannot redirect).
    g_cl.touched_mode_enabled = (g_cl.dirty_mode == DirtyMode::TOUCHED) ||
                                (g_cl.dirty_mode == DirtyMode::AUTO && auto_touched);

    g_cl.zstd.lib = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (g_cl.zstd.lib) {
        g_cl.zstd.compress      = (PfnZstdCompress)dlsym(g_cl.zstd.lib, "ZSTD_compress");
        g_cl.zstd.bound         = (PfnZstdBound)dlsym(g_cl.zstd.lib, "ZSTD_compressBound");
        g_cl.zstd.is_err        = (PfnZstdIsErr)dlsym(g_cl.zstd.lib, "ZSTD_isError");
        g_cl.zstd.create_cctx   = (PfnZstdCreateCCtx)dlsym(g_cl.zstd.lib, "ZSTD_createCCtx");
        g_cl.zstd.free_cctx     = (PfnZstdFreeCCtx)dlsym(g_cl.zstd.lib, "ZSTD_freeCCtx");
        g_cl.zstd.compress_cctx = (PfnZstdCompressCCtx)dlsym(g_cl.zstd.lib, "ZSTD_compressCCtx");
    }

    std::string idx_path = g_cl.dir + "/index.jsonl";
    g_cl.index_f = fopen(idx_path.c_str(), "a");
    if (!g_cl.index_f) {
        fprintf(stderr, "[SmCallLog] ERROR: failed opening capture index %s: %s\n",
                idx_path.c_str(), strerror(errno));
        g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
        g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
        return;
    }
    if (const char* a = getenv("SMRAST_CALLLOG_AUTO"); a && atoi(a) != 0) g_cl.recording = true;
    g_cl.scanner.start();
    g_cl.e_stop = false;
    g_cl.w_stop = false;
    g_cl.p_stop = false;
    g_cl.w_started = true;
    g_cl.e_thread = std::thread(encoder_loop);
    for (int t = 0; t < CallLogState::kFrameWriterThreads; ++t) {
        g_cl.w_threads[t] = std::thread(writer_loop);
    }
    for (int t = 0; t < CallLogState::kPoolWriterThreads; ++t) {
        g_cl.p_threads[t] = std::thread(pool_writer_loop);
    }
    g_sm_calllog_enabled = true;
    const char* dm_str = (g_cl.dirty_mode == DirtyMode::WRITEWATCH) ? "writewatch" :
                         (g_cl.dirty_mode == DirtyMode::UFFD_WP) ? (g_cl.uffd_wp_ready ? "uffd_wp" : "uffd_wp->writewatch") :
                         (g_cl.dirty_mode == DirtyMode::SOFTDIRTY) ? "softdirty" :
                         (g_cl.dirty_mode == DirtyMode::MEMCMP) ? "memcmp" :
                         (g_cl.dirty_mode == DirtyMode::TOUCHED) ? "touched(+ww_bda)" :
                         (g_cl.uffd_wp_ready ? (g_cl.touched_mode_enabled ? "auto(uffd_wp+touched)" : "auto(uffd_wp+pagemap_scan)")
                                             : (g_cl.touched_mode_enabled ? "auto(touched+writewatch)" : "auto(writewatch)"));
    g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Recording), std::memory_order_release);
    const ClPageGeom& init_pg = cl_page_geom();
    fprintf(stderr, "[SmCallLog] Enabled v4.1 dir=%s pool=%s dirty=%s ww_gran=%zuKB(mmc=%llu) async_diff=%d dedup_ds=%d fastcdc=%d zstd=%d(L%d,w=%d+%d) gop=%u recording=%d live_dump=%d\n",
            g_cl.dir.c_str(), g_cl.pool_dir.c_str(), dm_str,
            (static_cast<size_t>(init_pg.ww_gran_pages) * init_pg.size) / 1024u,
            (unsigned long long)init_pg.vm_max_map_count,
            (int)g_cl.async_diff, (int)g_cl.dedup_ds, (int)g_cl.fastcdc_enabled,
            (int)g_cl.zstd.ready(), g_cl.zstd.level, CallLogState::kFrameWriterThreads, CallLogState::kPoolWriterThreads, g_cl.gop_interval, (int)g_cl.recording, (int)g_cl.live_dump.enabled);
    if (!g_cl.uffd_wp_ready && (g_cl.dirty_mode == DirtyMode::AUTO || g_cl.dirty_mode == DirtyMode::UFFD_WP)) {
        const auto hq = smrast::common::probe_host_quota(/*probe_uffd=*/true);
        fprintf(stderr, "[SmCallLog] Fallback: uffd_wp unavailable (%s) -> using %s\n",
                hq.uffd_errno ? strerror(hq.uffd_errno) : (g_cl.pagemap_fd < 0 ? "pagemap_fd unavailable" : "self-test failed"),
                g_cl.touched_mode_enabled ? "touched+writewatch" : "writewatch");
    }
}

SmCaptureSessionState sm_calllog_session_state() {
    return static_cast<SmCaptureSessionState>(g_cl.session_state.load(std::memory_order_acquire));
}

uint64_t sm_calllog_capture_errors() {
    return g_cl.capture_errors.load(std::memory_order_acquire);
}

void sm_calllog_shutdown() {
    g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Sealing), std::memory_order_release);
    uint64_t total_ww_faults = 0;
    for (uint32_t i = 0; i < kMaxWwSlabs; ++i) total_ww_faults += g_ww_slabs[i].fault_hits.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        for (auto& kv : g_cl.mapped) {
            if (kv.second.ww_slot >= 0) {
                ww_unregister_slab(kv.second.ww_slot);
                kv.second.ww_slot = -1;
            }
            ww_release_shadow(kv.second, false);
            if (kv.second.track_mode == SlabTrackMode::UFFD_WP) {
                uffd_wp_unregister_slab(kv.second, false);
            }
        }
        fprintf(stderr, "[SmCallLog] DirtyStats: uffd_slabs=%llu uffd_scans=%llu uffd_dirty_pages=%llu ww_faults=%llu touched_slabs=%llu touched_upgraded=%llu touched_submits=%llu touched_mb=%.2f\n",
                (unsigned long long)g_cl.uffd_slabs_created, (unsigned long long)g_cl.uffd_scans,
                (unsigned long long)g_cl.uffd_dirty_pages, (unsigned long long)total_ww_faults,
                (unsigned long long)g_cl.touched_slabs_created, (unsigned long long)g_cl.touched_slabs_upgraded,
                (unsigned long long)g_cl.touched_submits, (double)g_cl.touched_scan_bytes / (1024.0 * 1024.0));
        flush_ds_pending_locked();
        enqueue_init_flush_locked();
        if (g_cl.recording && g_cl.present_frames == 0 && (!g_cl.cur_stream.empty() || !g_cl.cur_cuts.empty()) && !g_cl.dir.empty()) {
            EncodeJob fj;
            fj.frame_id = 1;
            fj.is_gop = true;
            fj.path = g_cl.dir + "/f000001.smcl" + (g_cl.zstd.ready() ? ".zst" : "");
            fj.raw_ops = std::move(g_cl.cur_stream);
            fj.cuts = std::move(g_cl.cur_cuts);
            fj.arena = std::move(g_cl.cur_arena);
            fj.draws = g_cl.frame_draws;
            fj.dispatches = g_cl.frame_dispatches;
            fj.scan_us = g_cl.frame_scan_us;
            {
                std::lock_guard<std::mutex> elk(g_cl.e_mtx);
                g_cl.e_queue.push_back(std::move(fj));
            }
            g_cl.e_cv.notify_one();
            g_cl.cur_stream.clear();
            g_cl.cur_cuts.clear();
        }
        g_sm_calllog_enabled = false;
    }
    g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Flushing), std::memory_order_release);
    g_cl.scanner.shutdown();
    if (g_cl.w_started) {
        {
            std::lock_guard<std::mutex> lk(g_cl.e_mtx);
            g_cl.e_stop = true;
        }
        g_cl.e_cv.notify_all();
        if (g_cl.e_thread.joinable()) g_cl.e_thread.join();
        {
            std::lock_guard<std::mutex> lk(g_cl.p_mtx);
            g_cl.p_stop = true;
        }
        g_cl.p_cv.notify_all();
        for (int t = 0; t < CallLogState::kPoolWriterThreads; ++t) {
            if (g_cl.p_threads[t].joinable()) g_cl.p_threads[t].join();
        }
        {
            std::lock_guard<std::mutex> lk(g_cl.w_mtx);
            g_cl.w_stop = true;
        }
        g_cl.w_cv.notify_all();
        for (int t = 0; t < CallLogState::kFrameWriterThreads; ++t) {
            if (g_cl.w_threads[t].joinable()) g_cl.w_threads[t].join();
        }
        g_cl.w_started = false;
    }
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::lock_guard<std::mutex> ilk(g_cl.index_mtx);
    if (g_cl.index_f) {
        if (fflush(g_cl.index_f) != 0 || ferror(g_cl.index_f) != 0) {
            g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
        }
        if (fclose(g_cl.index_f) != 0) {
            g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
        }
        g_cl.index_f = nullptr;
    }
    const bool any_err = (g_cl.capture_errors.load(std::memory_order_acquire) > 0u);
    if (any_err && !g_cl.dir.empty()) {
        std::string idx_path = g_cl.dir + "/index.jsonl";
        remove(idx_path.c_str());
    }
    g_cl.session_state.store(static_cast<uint8_t>(any_err ? SmCaptureSessionState::Failed : SmCaptureSessionState::Closed),
                             std::memory_order_release);
}

void sm_calllog_on_app_info(const VkApplicationInfo* ai) {
    if (!g_sm_calllog_enabled || !ai) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.dir.empty()) return;
    auto esc = [](const char* s) -> std::string {
        std::string r;
        if (!s) return r;
        for (; *s; ++s) {
            if (*s == '"' || *s == '\\') r.push_back('\\');
            if ((unsigned char)*s >= 0x20u) r.push_back(*s);
        }
        return r;
    };
    std::string path = g_cl.dir + "/app_info.json";
    FILE* f = fopen(path.c_str(), "w");
    if (f) {
        fprintf(f, "{\"app_name\":\"%s\",\"app_version\":%u,\"engine_name\":\"%s\",\"engine_version\":%u,\"api_version\":%u}\n",
                esc(ai->pApplicationName).c_str(), ai->applicationVersion,
                esc(ai->pEngineName).c_str(), ai->engineVersion, ai->apiVersion);
        fclose(f);
    }
}

bool sm_calllog_is_recording() {
    return g_sm_calllog_enabled && g_cl.recording;
}

uint64_t sm_calllog_next_frame_id() {
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    return g_cl.present_frames + 1ull;
}

bool sm_calllog_should_dump_live_frame(uint64_t mono_fid, std::string& out_path) {
    if (!g_sm_calllog_enabled) return false;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording || !g_cl.live_dump.match(mono_fid)) return false;
    char buf[512];
    snprintf(buf, sizeof(buf), "%s/live_f%06llu.ppm", g_cl.live_dir.c_str(), (unsigned long long)mono_fid);
    out_path = buf;
    return true;
}

std::string sm_calllog_get_dir() {
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    return g_cl.dir;
}

// =============================================================================
// Object Creation Hooks (persisted in <dir>/init.smcl.zst or active frame stream)
// =============================================================================
void sm_calllog_on_alloc_memory(VkDeviceMemory mem, VkDeviceSize size, uint32_t mem_type_idx, uint32_t host_visible,
                                uint32_t alloc_flags, uint64_t opaque_addr, VkImage ded_img, VkBuffer ded_buf) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.alloc_sizes[mem] = size;
    if (host_visible) g_cl.hv_mems.insert(mem);
    else g_cl.hv_mems.erase(mem);
    auto& dst = obj_sink_locked();
    if (alloc_flags != 0u || opaque_addr != 0ULL || ded_img != VK_NULL_HANDLE || ded_buf != VK_NULL_HANDLE) {
        append_u8(dst, SMCL_OP_ALLOC_MEM_V2);
        append_u64(dst, (uint64_t)(uintptr_t)mem);
        append_u64(dst, size);
        append_u32(dst, mem_type_idx);
        append_u32(dst, host_visible);
        append_u32(dst, alloc_flags);
        append_u64(dst, opaque_addr);
        append_u64(dst, (uint64_t)(uintptr_t)ded_img);
        append_u64(dst, (uint64_t)(uintptr_t)ded_buf);
    } else {
        append_u8(dst, SMCL_OP_ALLOC_MEM);
        append_u64(dst, (uint64_t)(uintptr_t)mem);
        append_u64(dst, size);
        append_u32(dst, mem_type_idx);
        append_u32(dst, host_visible);
    }
}

void sm_calllog_on_free_memory(VkDeviceMemory mem) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto mit = g_cl.mapped.find(mem);
    if (mit != g_cl.mapped.end()) {
        if (mit->second.ww_slot >= 0) {
            ww_unregister_slab(mit->second.ww_slot);
            mit->second.ww_slot = -1;
        }
        ww_release_shadow(mit->second, true);
        if (mit->second.track_mode == SlabTrackMode::UFFD_WP) {
            uffd_wp_unregister_slab(mit->second, true);
        }
        if (mit->second.track_mode == SlabTrackMode::TOUCHED_RANGE && g_cl.touched_slabs_active > 0) {
            g_cl.touched_slabs_active--;
        }
        g_cl.mapped.erase(mit);
    }
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_FREE_MEM);
    append_u64(dst, (uint64_t)(uintptr_t)mem);
    g_cl.alloc_sizes.erase(mem);
    g_cl.hv_mems.erase(mem);
    g_cl.mem_usage.erase(mem);
    g_cl.mem_active_ranges.erase(mem);
    g_cl.mem_bda_ranges.erase(mem);
    g_cl.mem_has_any_bind.erase(mem);
    g_cl.mem_has_image.erase(mem);
    if (g_cl.async_diff && g_cl.w_started) {
        auto& cuts = g_cl.recording ? g_cl.cur_cuts : g_cl.init_cuts;
        StreamCut cut;
        cut.stream_off = dst.size();
        cut.free_mem = mem;
        cuts.push_back(std::move(cut));
    } else {
        g_cl.shadows.erase(mem);
    }
}

void sm_calllog_on_destroy_obj(SmClDestroyKind kind, uint64_t handle_id) {
    if (!g_sm_calllog_enabled || !handle_id) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_DESTROY_OBJ);
    append_u8(dst, (uint8_t)kind);
    append_u64(dst, handle_id);
    if (kind == SMCL_DESTROY_BUF) {
        VkBuffer b = (VkBuffer)(uintptr_t)handle_id;
        g_cl.buf_app_usage.erase(b);
        g_cl.buf_sizes.erase(b);
        g_cl.buf_bindings.erase(b);
    } else if (kind == SMCL_DESTROY_IMG) {
        VkImage im = (VkImage)(uintptr_t)handle_id;
        g_cl.img_formats.erase(im);
        g_cl.img_infos.erase(im);
        auto ibit = g_cl.img_bindings.find(im);
        if (ibit != g_cl.img_bindings.end()) {
            if (g_cl.hv_mems.count(ibit->second.mem) && g_cl.hv_img_count > 0u) g_cl.hv_img_count--;
            g_cl.img_bindings.erase(ibit);
        }
    } else if (kind == SMCL_DESTROY_IVIEW) {
        g_cl.iview_imgs.erase((VkImageView)(uintptr_t)handle_id);
    } else if (kind == SMCL_DESTROY_BVIEW) {
        g_cl.bview_slices.erase((VkBufferView)(uintptr_t)handle_id);
    } else if (kind == SMCL_DESTROY_MOD) {
        g_cl.bda_mods.erase(handle_id);
    } else if (kind == SMCL_DESTROY_PIPE) {
        VkPipeline p = (VkPipeline)(uintptr_t)handle_id;
        g_cl.bda_pipes.erase(p);
        g_cl.pipe_vtx_info.erase(p);
    } else if (kind == SMCL_DESTROY_AS) {
        g_cl.as_sizes.erase(handle_id);
    }
}

static VkDeviceSize cl_vk_format_copy_bytes(VkFormat fmt, uint32_t rw, uint32_t rh, uint32_t depth, uint32_t layers) {
    uint64_t d = std::max(1u, depth), l = std::max(1u, layers);
    auto bc_sz = [&](uint64_t bpb) -> VkDeviceSize {
        uint64_t bx = (rw + 3u) / 4u, by = (rh + 3u) / 4u;
        return (VkDeviceSize)(bx * by * bpb * d * l);
    };
    switch (fmt) {
        case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC4_SNORM_BLOCK:
            return bc_sz(8ull);
        case VK_FORMAT_BC2_UNORM_BLOCK: case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK: case VK_FORMAT_BC5_SNORM_BLOCK:
        case VK_FORMAT_BC6H_UFLOAT_BLOCK: case VK_FORMAT_BC6H_SFLOAT_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK: case VK_FORMAT_BC7_SRGB_BLOCK:
            return bc_sz(16ull);
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SRGB: case VK_FORMAT_S8_UINT: case kSmVkFormatA8Unorm:
            return (VkDeviceSize)rw * rh * d * l * 1ull;
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_R5G6B5_UNORM_PACK16: case VK_FORMAT_B5G6R5_UNORM_PACK16:
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16: case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
            return (VkDeviceSize)rw * rh * d * l * 2ull;
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return (VkDeviceSize)rw * rh * d * l * 8ull;
        case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32_SFLOAT:
            return (VkDeviceSize)rw * rh * d * l * 12ull;
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT:
            return (VkDeviceSize)rw * rh * d * l * 16ull;
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SNORM: case VK_FORMAT_B8G8R8A8_UINT:
        case VK_FORMAT_B8G8R8A8_SINT: case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32: case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32: case VK_FORMAT_A2R10G10B10_UINT_PACK32:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_X8_D24_UNORM_PACK32:
            return (VkDeviceSize)rw * rh * d * l * 4ull;
        default:
            // Conservative upper bound for uncommon wide formats (e.g. 64/128-bit); clamped to buffer size by caller.
            return (VkDeviceSize)rw * rh * d * l * 16ull;
    }
}

static constexpr VkBufferUsageFlags kTouchedDenyUsage =
    0u
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    | VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR
#endif
    ;
static inline bool is_pure_readback_usage(VkBufferUsageFlags u) {
    return (u != 0u) && ((u & ~VK_BUFFER_USAGE_TRANSFER_DST_BIT) == 0u);
}

static void promote_readback_to_ww_locked(VkDeviceMemory mem) {
    auto mpit = g_cl.mapped.find(mem);
    if (mpit == g_cl.mapped.end()) return;
    MappedRegion& r = mpit->second;
    if (r.track_mode != SlabTrackMode::READBACK_SKIP) return;
    auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
    if (r.host_ptr && r.size > 0 && r.size <= 2048ull * 1024ull * 1024ull) {
        std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)r.size}};
        scan_mapped_ranges_locked(mem, r, full, sink);
    }
    if (!g_cl.recording) g_cl.init_dirty = true;
    const ClPageGeom& pg_geom = cl_page_geom();
    uintptr_t raw_lo = (uintptr_t)r.host_ptr;
    uintptr_t raw_hi = raw_lo + (size_t)r.size;
    uintptr_t p_lo = (raw_lo + pg_geom.mask) & ~static_cast<uintptr_t>(pg_geom.mask);
    uintptr_t p_hi = raw_hi & ~static_cast<uintptr_t>(pg_geom.mask);
    if (p_hi > p_lo) {
        int slot = ww_register_slab(p_lo, p_hi);
        if (slot >= 0) {
            r.track_mode = SlabTrackMode::WRITEWATCH;
            r.ww_slot = slot;
            r.page_lo = p_lo;
            r.page_hi = p_hi;
            r.head_unaligned = (size_t)(p_lo - raw_lo);
            r.tail_off = (size_t)(p_hi - raw_lo);
            r.tail_unaligned = (size_t)(raw_hi - p_hi);
            return;
        }
    }
    r.track_mode = SlabTrackMode::TOUCHED_RANGE;
    g_cl.touched_slabs_active++;
}


static inline bool buf_is_hv_locked(VkBuffer buf) {
    if (!buf || g_cl.hv_mems.empty()) return false;
    auto bit = g_cl.buf_bindings.find(buf);
    return (bit != g_cl.buf_bindings.end() && g_cl.hv_mems.count(bit->second.mem) != 0u);
}

static inline bool iview_is_hv_locked(VkImageView iv) {
    if (!iv || g_cl.hv_img_count == 0u || g_cl.hv_mems.empty()) return false;
    auto vit = g_cl.iview_imgs.find(iv);
    if (vit == g_cl.iview_imgs.end() || !vit->second) return false;
    auto iit = g_cl.img_bindings.find(vit->second);
    return (iit != g_cl.img_bindings.end() && g_cl.hv_mems.count(iit->second.mem) != 0u);
}

// Fail-closed runtime promotion: if a slab tracked in TOUCHED_RANGE later gains a BDA/RT
// buffer, immediately flush any prior CPU writes and switch it to hardware writewatch
// (or full-slab MEMCMP if writewatch registration cannot arm it).
static bool upgrade_touched_slab_to_ww_locked(VkDeviceMemory mem) {
    if (!mem) return false;
    auto mpit = g_cl.mapped.find(mem);
    if (mpit == g_cl.mapped.end()) return false;
    MappedRegion& r = mpit->second;
    if (r.track_mode != SlabTrackMode::TOUCHED_RANGE) return false;

    auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
    std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)r.size}};
    scan_mapped_ranges_locked(mem, r, full, sink);
    if (!g_cl.recording) g_cl.init_dirty = true;

    if (g_cl.touched_slabs_active > 0) g_cl.touched_slabs_active--;
    g_cl.touched_slabs_upgraded++;

    const ClPageGeom& pg_geom = cl_page_geom();
    uintptr_t raw_lo = reinterpret_cast<uintptr_t>(r.host_ptr);
    uintptr_t raw_hi = raw_lo + (size_t)r.size;
    uintptr_t p_lo = (raw_lo + pg_geom.mask) & ~static_cast<uintptr_t>(pg_geom.mask);
    uintptr_t p_hi = raw_hi & ~static_cast<uintptr_t>(pg_geom.mask);
    if (p_hi > p_lo) {
        int slot = ww_register_slab(p_lo, p_hi);
        if (slot >= 0) {
            r.track_mode = SlabTrackMode::WRITEWATCH;
            r.ww_slot = slot;
            r.page_lo = p_lo;
            r.page_hi = p_hi;
            r.head_unaligned = (size_t)(p_lo - raw_lo);
            r.tail_off = (size_t)(p_hi - raw_lo);
            r.tail_unaligned = (size_t)(raw_hi - p_hi);
            return true;
        }
    }
    static int s_upf_log = 0;
    if (s_upf_log < 10) {
        s_upf_log++;
        fprintf(stderr, "[SmCallLog] WARN: upgrade_touched ww_register_slab failed for %.1f MB slab, keeping TOUCHED_RANGE\n",
                (double)r.size / (1024.0 * 1024.0));
    }
    r.track_mode = SlabTrackMode::TOUCHED_RANGE;
    g_cl.touched_slabs_active++;
    return false;
}

static void activate_real_bda_locked() {
    if (g_cl.has_real_bda_shader) return;
    g_cl.has_real_bda_shader = true;
    for (const auto& kv : g_cl.mem_bda_ranges) {
        if (!kv.second.empty()) upgrade_touched_slab_to_ww_locked(kv.first);
    }
}

void sm_calllog_on_create_buffer(VkBuffer buf, const VkBufferCreateInfo* ci, VkBufferUsageFlags merged_usage, uint64_t opaque_addr) {
    if (!g_sm_calllog_enabled || !buf || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    VkBufferUsageFlags u = merged_usage ? merged_usage : ci->usage;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            u |= (VkBufferUsageFlags)reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n)->usage;
        }
    }
    g_cl.obj_gen[(uint64_t)(uintptr_t)buf] = ++g_cl.next_obj_gen;
    g_cl.buf_app_usage[buf] = u;
    g_cl.buf_sizes[buf] = ci->size;
    auto& dst = obj_sink_locked();
    if (ci->flags != 0u || opaque_addr != 0ULL) {
        append_u8(dst, SMCL_OP_CREATE_BUFFER_V2);
        append_u64(dst, (uint64_t)(uintptr_t)buf);
        append_u64(dst, ci->size);
        append_u32(dst, (uint32_t)u);
        append_u32(dst, (uint32_t)ci->sharingMode);
        append_u32(dst, (uint32_t)ci->flags);
        append_u64(dst, opaque_addr);
    } else {
        append_u8(dst, SMCL_OP_CREATE_BUFFER);
        append_u64(dst, (uint64_t)(uintptr_t)buf);
        append_u64(dst, ci->size);
        append_u32(dst, (uint32_t)u);
        append_u32(dst, (uint32_t)ci->sharingMode);
    }
}

static void add_bda_range_locked(VkDeviceMemory mem, VkDeviceSize lo, VkDeviceSize hi) {
    if (!mem || hi <= lo) return;
    auto& v = g_cl.mem_bda_ranges[mem];
    for (auto& rg : v) {
        if (lo <= rg.second && hi >= rg.first) {
            if (lo < rg.first) rg.first = lo;
            if (hi > rg.second) rg.second = hi;
            return;
        }
    }
    v.push_back({lo, hi});
}

static bool serialize_bind_sparse_locked(std::vector<uint8_t>& dst, uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
    bool any_work = false;
    for (uint32_t i = 0; i < bind_info_cnt; ++i) {
        if (infos[i].bufferBindCount || infos[i].imageOpaqueBindCount || infos[i].imageBindCount) {
            any_work = true;
            break;
        }
    }
    if (!any_work) return false;
    append_u8(dst, SMCL_OP_QUEUE_BIND_SPARSE);
    append_u32(dst, bind_info_cnt);
    for (uint32_t i = 0; i < bind_info_cnt; ++i) {
        const auto& bi = infos[i];
        append_u32(dst, bi.bufferBindCount);
        for (uint32_t j = 0; j < bi.bufferBindCount; ++j) {
            const auto& bb = bi.pBufferBinds[j];
            append_u64(dst, (uint64_t)(uintptr_t)bb.buffer);
            append_u32(dst, bb.bindCount);
            for (uint32_t k = 0; k < bb.bindCount; ++k) {
                const auto& b = bb.pBinds[k];
                append_u64(dst, b.resourceOffset);
                append_u64(dst, b.size);
                append_u64(dst, (uint64_t)(uintptr_t)b.memory);
                append_u64(dst, b.memoryOffset);
                append_u32(dst, (uint32_t)b.flags);
                if (b.memory && g_cl.hv_mems.count(b.memory) && b.size > 0) {
                    add_bda_range_locked(b.memory, b.memoryOffset, b.memoryOffset + b.size);
                }
            }
        }
        append_u32(dst, bi.imageOpaqueBindCount);
        for (uint32_t j = 0; j < bi.imageOpaqueBindCount; ++j) {
            const auto& ob = bi.pImageOpaqueBinds[j];
            append_u64(dst, (uint64_t)(uintptr_t)ob.image);
            append_u32(dst, ob.bindCount);
            for (uint32_t k = 0; k < ob.bindCount; ++k) {
                const auto& b = ob.pBinds[k];
                append_u64(dst, b.resourceOffset);
                append_u64(dst, b.size);
                append_u64(dst, (uint64_t)(uintptr_t)b.memory);
                append_u64(dst, b.memoryOffset);
                append_u32(dst, (uint32_t)b.flags);
            }
        }
        append_u32(dst, bi.imageBindCount);
        for (uint32_t j = 0; j < bi.imageBindCount; ++j) {
            const auto& ib = bi.pImageBinds[j];
            append_u64(dst, (uint64_t)(uintptr_t)ib.image);
            append_u32(dst, ib.bindCount);
            for (uint32_t k = 0; k < ib.bindCount; ++k) {
                const auto& b = ib.pBinds[k];
                append_bytes(dst, &b.subresource, sizeof(VkImageSubresource));
                append_bytes(dst, &b.offset, sizeof(VkOffset3D));
                append_bytes(dst, &b.extent, sizeof(VkExtent3D));
                append_u64(dst, (uint64_t)(uintptr_t)b.memory);
                append_u64(dst, b.memoryOffset);
                append_u32(dst, (uint32_t)b.flags);
            }
        }
    }
    return true;
}

void sm_calllog_on_bind_sparse(uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
    if (!g_sm_calllog_enabled || !infos || bind_info_cnt == 0u) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    serialize_bind_sparse_locked(obj_sink_locked(), bind_info_cnt, infos);
}

bool sm_calllog_serialize_bind_sparse(uint32_t bind_info_cnt, const VkBindSparseInfo* infos, std::vector<uint8_t>& out_pkt) {
    if (!g_sm_calllog_enabled || !infos || bind_info_cnt == 0u) return false;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    out_pkt.clear();
    return serialize_bind_sparse_locked(out_pkt, bind_info_cnt, infos);
}

void sm_calllog_emit_raw_ops(const uint8_t* data, size_t len) {
    if (!g_sm_calllog_enabled || !data || len == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_bytes(dst, data, len);
}

void sm_calllog_on_bind_buffer_mem(VkBuffer buf, VkDeviceMemory mem, VkBufferUsageFlags usage, VkDeviceSize offset, VkDeviceSize size) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    VkBufferUsageFlags app_u = usage;
    VkDeviceSize eff_sz = size;
    if (buf) {
        auto ait = g_cl.buf_app_usage.find(buf);
        if (ait != g_cl.buf_app_usage.end()) app_u = ait->second;
        if (eff_sz == 0) {
            auto sit = g_cl.buf_sizes.find(buf);
            if (sit != g_cl.buf_sizes.end()) eff_sz = sit->second;
        }
    }
    g_cl.mem_usage[mem] |= app_u;
    g_cl.mem_has_any_bind[mem] = true;
    if ((app_u & (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) != 0u) {
        auto mit = g_cl.mapped.find(mem);
        if (mit != g_cl.mapped.end() && mit->second.host_ptr != mit->second.real_ptr && !mit->second.uffd_may_gpu_write) {
            // CRITICAL: Flush any pending dirty CPU writes in r.host_ptr -> r.real_ptr BEFORE initializing
            // uffd_submit_shadow! Otherwise uffd_submit_shadow would absorb un-flushed CPU writes and
            // writeback_diff_bytes would skip writing them to r.real_ptr!
            if (mit->second.track_mode == SlabTrackMode::UFFD_WP) {
                auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
                scan_single_mapped_locked(mem, mit->second, sink, /*is_unmap=*/false);
                if (!g_cl.recording) g_cl.init_dirty = true;
                mit->second.uffd_may_gpu_write = true;
                if (mit->second.uffd_submit_shadow.empty() && mit->second.size > 0 && mit->second.host_ptr) {
                    mit->second.uffd_submit_shadow.assign(mit->second.host_ptr, mit->second.host_ptr + (size_t)mit->second.size);
                }
            } else {
                mit->second.uffd_may_gpu_write = true;
            }
        }
    }
    bool pure_staging = (app_u != 0 && (app_u & ~(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) == 0);
    if (!pure_staging && eff_sz > 0) {
        g_cl.mem_active_ranges[mem].push_back({offset, offset + eff_sz});
    }
    if ((app_u & kTouchedDenyUsage) != 0u) {
        upgrade_touched_slab_to_ww_locked(mem);
    }
    {
        auto mit_rb = g_cl.mapped.find(mem);
        if (mit_rb != g_cl.mapped.end()) {
            MappedRegion& r_rb = mit_rb->second;
            const VkBufferUsageFlags total_u = g_cl.mem_usage[mem];
            if (r_rb.track_mode == SlabTrackMode::READBACK_SKIP && !is_pure_readback_usage(total_u)) {
                promote_readback_to_ww_locked(mem);
            } else if (g_cl.skip_readback_enabled && r_rb.is_cached &&
                       r_rb.track_mode == SlabTrackMode::WRITEWATCH &&
                       r_rb.host_ptr == r_rb.real_ptr &&
                       g_cl.mem_has_image.count(mem) == 0u &&
                       is_pure_readback_usage(total_u)) {
                if (r_rb.ww_slot >= 0) {
                    ww_unregister_slab(r_rb.ww_slot);
                    r_rb.ww_slot = -1;
                }
                ww_release_shadow(r_rb, true);
                r_rb.track_mode = SlabTrackMode::READBACK_SKIP;
            }
        }
    }
    if (buf) {
        g_cl.buf_bindings[buf] = {mem, offset, eff_sz, app_u};
        auto& dst = obj_sink_locked();
        append_u8(dst, SMCL_OP_BIND_BUF_MEM);
        append_u64(dst, (uint64_t)(uintptr_t)buf);
        append_u64(dst, (uint64_t)(uintptr_t)mem);
        append_u64(dst, offset);
    }
}

void sm_calllog_on_get_bda(VkBuffer buf, VkDeviceAddress bda) {
    if (!g_sm_calllog_enabled || !buf) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    VkDeviceSize bsz = 0;
    auto bsit = g_cl.buf_sizes.find(buf);
    if (bsit != g_cl.buf_sizes.end()) bsz = bsit->second;
    auto bit = g_cl.buf_bindings.find(buf);
    if (bit != g_cl.buf_bindings.end() && bit->second.size > 0) {
        if (bit->second.size > bsz) bsz = bit->second.size;
        add_bda_range_locked(bit->second.mem, bit->second.off, bit->second.off + bit->second.size);
        // Only upgrade this slab to writewatch if the process actually has a shader/RT pass
        // that can dereference 64-bit BDA pointers (avoids DXVK 2.6 eager GetBDA false promotion).
        if (g_cl.has_real_bda_shader) {
            upgrade_touched_slab_to_ww_locked(bit->second.mem);
        }
    }
    if (bda != 0ULL) {
        auto& dst = obj_sink_locked();
        append_u8(dst, SMCL_OP_GET_BDA);
        append_u64(dst, (uint64_t)(uintptr_t)buf);
        append_u64(dst, (uint64_t)bda);
        append_u64(dst, (uint64_t)bsz);
    }
}

void sm_calllog_on_create_image(VkImage img, const VkImageCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !img || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.img_formats[img] = ci->format;
    g_cl.img_infos[img] = {ci->format, ci->extent.width, ci->extent.height, ci->extent.depth, ci->mipLevels, ci->arrayLayers};
    const VkImageFormatListCreateInfo* fl = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
            fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(n);
            break;
        }
    }
    uint32_t vfc = (fl && fl->pViewFormats) ? fl->viewFormatCount : 0u;
    auto& dst = obj_sink_locked();
    append_u8(dst, vfc ? SMCL_OP_CREATE_IMAGE_V2 : SMCL_OP_CREATE_IMAGE);
    append_u64(dst, (uint64_t)(uintptr_t)img);
    append_u32(dst, (uint32_t)ci->imageType);
    append_u32(dst, (uint32_t)ci->format);
    append_u32(dst, ci->extent.width);
    append_u32(dst, ci->extent.height);
    append_u32(dst, ci->extent.depth);
    append_u32(dst, ci->mipLevels);
    append_u32(dst, ci->arrayLayers);
    append_u32(dst, (uint32_t)ci->samples);
    append_u32(dst, (uint32_t)ci->tiling);
    append_u32(dst, (uint32_t)ci->usage);
    append_u32(dst, (uint32_t)ci->flags);
    if (vfc) {
        append_u32(dst, vfc);
        append_bytes(dst, fl->pViewFormats, vfc * sizeof(VkFormat));
    }
}

void sm_calllog_on_bind_image_mem(VkImage img, VkDeviceMemory mem, VkDeviceSize offset) {
    if (!g_sm_calllog_enabled || !img || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.mem_has_image.insert(mem);
    promote_readback_to_ww_locked(mem);
    VkDeviceSize est = 4ull * 1024ull * 1024ull;
    auto iit = g_cl.img_infos.find(img);
    if (iit != g_cl.img_infos.end()) {
        const auto& ii = iit->second;
        uint32_t rw_pad = (ii.w + 255u) & ~255u;
        VkDeviceSize base = cl_vk_format_copy_bytes(ii.fmt, rw_pad, ii.h, ii.d, ii.layers);
        est = (ii.mips > 1) ? (base * 3ull / 2ull) : base;
        est = (est + 65535ull) & ~65535ull;
    }
    auto prev_ib = g_cl.img_bindings.find(img);
    if (prev_ib != g_cl.img_bindings.end() && g_cl.hv_mems.count(prev_ib->second.mem) && g_cl.hv_img_count > 0u) {
        g_cl.hv_img_count--;
    }
    g_cl.img_bindings[img] = {mem, offset, est};
    if (g_cl.hv_mems.count(mem)) g_cl.hv_img_count++;
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_BIND_IMG_MEM);
    append_u64(dst, (uint64_t)(uintptr_t)img);
    append_u64(dst, (uint64_t)(uintptr_t)mem);
    append_u64(dst, offset);
}

void sm_calllog_on_swapchain_image(VkImage img, VkFormat fmt, uint32_t w, uint32_t h) {
    if (!g_sm_calllog_enabled || !img) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_SWAPCHAIN_IMG);
    append_u64(dst, (uint64_t)(uintptr_t)img);
    append_u32(dst, (uint32_t)fmt);
    append_u32(dst, w);
    append_u32(dst, h);
}

void sm_calllog_on_create_image_view(VkImageView view, const VkImageViewCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !view || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.obj_gen[(uint64_t)(uintptr_t)view] = ++g_cl.next_obj_gen;
    g_cl.iview_imgs[view] = ci->image;
    uint8_t ext_mask = 0u;
    VkImageUsageFlags ivu_usage = 0u;
    float min_lod = 0.0f;
    uint32_t slice_off = 0u, slice_cnt = 1u;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO) {
            ivu_usage = reinterpret_cast<const VkImageViewUsageCreateInfo*>(n)->usage;
            ext_mask |= 1u;
        } else if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT) {
            min_lod = reinterpret_cast<const VkImageViewMinLodCreateInfoEXT*>(n)->minLod;
            ext_mask |= 2u;
        } else if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT) {
            const auto* sl = reinterpret_cast<const VkImageViewSlicedCreateInfoEXT*>(n);
            slice_off = sl->sliceOffset;
            slice_cnt = sl->sliceCount;
            ext_mask |= 4u;
        }
    }
    auto& dst = obj_sink_locked();
    append_u8(dst, ext_mask ? SMCL_OP_CREATE_IMG_VIEW_V2 : SMCL_OP_CREATE_IMG_VIEW);
    append_u64(dst, (uint64_t)(uintptr_t)view);
    append_u64(dst, (uint64_t)(uintptr_t)ci->image);
    append_u32(dst, (uint32_t)ci->viewType);
    append_u32(dst, (uint32_t)ci->format);
    append_u32(dst, (uint32_t)ci->subresourceRange.aspectMask);
    append_u32(dst, ci->subresourceRange.baseMipLevel);
    append_u32(dst, ci->subresourceRange.levelCount);
    append_u32(dst, ci->subresourceRange.baseArrayLayer);
    append_u32(dst, ci->subresourceRange.layerCount);
    append_u8(dst, (uint8_t)ci->components.r);
    append_u8(dst, (uint8_t)ci->components.g);
    append_u8(dst, (uint8_t)ci->components.b);
    append_u8(dst, (uint8_t)ci->components.a);
    if (ext_mask) {
        append_u8(dst, ext_mask);
        if (ext_mask & 1u) append_u32(dst, (uint32_t)ivu_usage);
        if (ext_mask & 2u) append_bytes(dst, &min_lod, sizeof(min_lod));
        if (ext_mask & 4u) { append_u32(dst, slice_off); append_u32(dst, slice_cnt); }
    }
}

void sm_calllog_on_create_buffer_view(VkBufferView bv, const VkBufferViewCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !bv || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.obj_gen[(uint64_t)(uintptr_t)bv] = ++g_cl.next_obj_gen;
    g_cl.bview_slices[bv] = {ci->buffer, ci->offset, ci->range};
    uint64_t usage2 = 0ULL;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            usage2 = reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n)->usage;
            break;
        }
    }
    auto& dst = obj_sink_locked();
    if (usage2 != 0ULL) {
        append_u8(dst, SMCL_OP_CREATE_BUF_VIEW_V2);
        append_u64(dst, (uint64_t)(uintptr_t)bv);
        append_u64(dst, (uint64_t)(uintptr_t)ci->buffer);
        append_u32(dst, (uint32_t)ci->format);
        append_u64(dst, ci->offset);
        append_u64(dst, ci->range);
        append_u64(dst, usage2);
    } else {
        append_u8(dst, SMCL_OP_CREATE_BUF_VIEW);
        append_u64(dst, (uint64_t)(uintptr_t)bv);
        append_u64(dst, (uint64_t)(uintptr_t)ci->buffer);
        append_u32(dst, (uint32_t)ci->format);
        append_u64(dst, ci->offset);
        append_u64(dst, ci->range);
    }
}

void sm_calllog_on_create_sampler(VkSampler samp, const VkSamplerCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !samp || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.obj_gen[(uint64_t)(uintptr_t)samp] = ++g_cl.next_obj_gen;
    uint8_t ext_mask = 0u;
    VkClearColorValue cbc_val{};
    VkFormat cbc_fmt = VK_FORMAT_UNDEFINED;
    VkSamplerReductionMode red_mode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT) {
            const auto* cbc = reinterpret_cast<const VkSamplerCustomBorderColorCreateInfoEXT*>(n);
            cbc_val = cbc->customBorderColor;
            cbc_fmt = cbc->format;
            ext_mask |= 1u;
        } else if (n->sType == VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO) {
            red_mode = reinterpret_cast<const VkSamplerReductionModeCreateInfo*>(n)->reductionMode;
            ext_mask |= 2u;
        }
    }
    VkSamplerCreateInfo pod = *ci;
    pod.pNext = nullptr;
    auto& dst = obj_sink_locked();
    append_u8(dst, ext_mask ? SMCL_OP_CREATE_SAMPLER_V2 : SMCL_OP_CREATE_SAMPLER);
    append_u64(dst, (uint64_t)(uintptr_t)samp);
    append_bytes(dst, &pod, sizeof(pod));
    if (ext_mask) {
        append_u8(dst, ext_mask);
        if (ext_mask & 1u) { append_bytes(dst, &cbc_val, sizeof(cbc_val)); append_u32(dst, (uint32_t)cbc_fmt); }
        if (ext_mask & 2u) append_u32(dst, (uint32_t)red_mode);
    }
}

void sm_calllog_on_shader_module(uint64_t mod_handle, const uint32_t* code, size_t code_bytes) {
    if (!g_sm_calllog_enabled || !code || code_bytes == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (spirv_uses_physical_storage_buffer(code, code_bytes)) {
        g_cl.bda_mods.insert(mod_handle);
        activate_real_bda_locked();
    } else {
        g_cl.bda_mods.erase(mod_handle);
    }
    Hash128 h = store_pool_blob_locked(code, code_bytes, "spv");
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_SHADER_MODULE);
    append_u64(dst, mod_handle);
    append_u32(dst, (uint32_t)code_bytes);
    append_u64(dst, h.h0);
    append_u64(dst, h.h1);
}

void sm_calllog_on_create_dsl(VkDescriptorSetLayout dsl, const VkDescriptorSetLayoutCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !dsl || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    const VkDescriptorSetLayoutBindingFlagsCreateInfo* bf = nullptr;
    const VkMutableDescriptorTypeCreateInfoEXT* mut = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO)
            bf = reinterpret_cast<const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(n);
        else if (n->sType == VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT)
            mut = reinterpret_cast<const VkMutableDescriptorTypeCreateInfoEXT*>(n);
    }
    bool any_immut = false;
    for (uint32_t i = 0; i < ci->bindingCount; ++i) {
        const auto& b = ci->pBindings[i];
        if (b.pImmutableSamplers && b.descriptorCount > 0 &&
            (b.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER || b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
            any_immut = true;
            break;
        }
    }
    bool need_v2 = any_immut || (bf && bf->bindingCount > 0 && bf->pBindingFlags) ||
                   (mut && mut->mutableDescriptorTypeListCount > 0 && mut->pMutableDescriptorTypeLists);
    auto& dst = obj_sink_locked();
    if (need_v2) {
        append_u8(dst, SMCL_OP_CREATE_DSL_V2);
        append_u64(dst, (uint64_t)(uintptr_t)dsl);
        append_u32(dst, (uint32_t)ci->flags);
        append_u32(dst, ci->bindingCount);
        for (uint32_t i = 0; i < ci->bindingCount; ++i) {
            const auto& b = ci->pBindings[i];
            append_u32(dst, b.binding);
            append_u32(dst, (uint32_t)b.descriptorType);
            append_u32(dst, b.descriptorCount);
            append_u32(dst, (uint32_t)b.stageFlags);
            bool has_is = (b.pImmutableSamplers && b.descriptorCount > 0 &&
                (b.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER || b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER));
            append_u8(dst, has_is ? 1u : 0u);
            if (has_is) {
                for (uint32_t k = 0; k < b.descriptorCount; ++k)
                    append_u64(dst, (uint64_t)(uintptr_t)b.pImmutableSamplers[k]);
            }
        }
        uint32_t bfc = (bf && bf->pBindingFlags) ? bf->bindingCount : 0u;
        append_u32(dst, bfc);
        for (uint32_t i = 0; i < bfc; ++i) append_u32(dst, (uint32_t)bf->pBindingFlags[i]);
        uint32_t mlc = (mut && mut->pMutableDescriptorTypeLists) ? mut->mutableDescriptorTypeListCount : 0u;
        append_u32(dst, mlc);
        for (uint32_t i = 0; i < mlc; ++i) {
            const auto& ml = mut->pMutableDescriptorTypeLists[i];
            uint32_t tc = ml.pDescriptorTypes ? ml.descriptorTypeCount : 0u;
            append_u32(dst, tc);
            for (uint32_t k = 0; k < tc; ++k) append_u32(dst, (uint32_t)ml.pDescriptorTypes[k]);
        }
    } else {
        append_u8(dst, SMCL_OP_CREATE_DSL);
        append_u64(dst, (uint64_t)(uintptr_t)dsl);
        append_u32(dst, (uint32_t)ci->flags);
        append_u32(dst, ci->bindingCount);
        for (uint32_t i = 0; i < ci->bindingCount; ++i) {
            const auto& b = ci->pBindings[i];
            append_u32(dst, b.binding);
            append_u32(dst, (uint32_t)b.descriptorType);
            append_u32(dst, b.descriptorCount);
            append_u32(dst, (uint32_t)b.stageFlags);
        }
    }
}

void sm_calllog_on_create_pipe_layout(VkPipelineLayout pl, const VkPipelineLayoutCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pl || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_PIPE_LAYOUT);
    append_u64(dst, (uint64_t)(uintptr_t)pl);
    append_u32(dst, ci->setLayoutCount);
    for (uint32_t i = 0; i < ci->setLayoutCount; ++i)
        append_u64(dst, (uint64_t)(uintptr_t)ci->pSetLayouts[i]);
    append_u32(dst, ci->pushConstantRangeCount);
    for (uint32_t i = 0; i < ci->pushConstantRangeCount; ++i)
        append_bytes(dst, &ci->pPushConstantRanges[i], sizeof(VkPushConstantRange));
}

void sm_calllog_on_create_render_pass(VkRenderPass rp, const VkRenderPassCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !rp || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_RENDER_PASS);
    append_u64(dst, (uint64_t)(uintptr_t)rp);
    append_u32(dst, ci->attachmentCount);
    for (uint32_t i = 0; i < ci->attachmentCount; ++i)
        append_bytes(dst, &ci->pAttachments[i], sizeof(VkAttachmentDescription));
    append_u32(dst, ci->subpassCount);
    for (uint32_t s = 0; s < ci->subpassCount; ++s) {
        const auto& sp = ci->pSubpasses[s];
        append_u32(dst, sp.colorAttachmentCount);
        for (uint32_t c = 0; c < sp.colorAttachmentCount; ++c)
            append_bytes(dst, &sp.pColorAttachments[c], sizeof(VkAttachmentReference));
        uint32_t has_dep = sp.pDepthStencilAttachment ? 1u : 0u;
        append_u32(dst, has_dep);
        if (has_dep) append_bytes(dst, sp.pDepthStencilAttachment, sizeof(VkAttachmentReference));
        append_u32(dst, sp.inputAttachmentCount);
        for (uint32_t k = 0; k < sp.inputAttachmentCount; ++k)
            append_bytes(dst, &sp.pInputAttachments[k], sizeof(VkAttachmentReference));
    }
}

void sm_calllog_on_create_framebuffer(VkFramebuffer fb, const VkFramebufferCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !fb || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_FRAMEBUFFER);
    append_u64(dst, (uint64_t)(uintptr_t)fb);
    append_u64(dst, (uint64_t)(uintptr_t)ci->renderPass);
    append_u32(dst, ci->width);
    append_u32(dst, ci->height);
    append_u32(dst, ci->layers);
    append_u32(dst, ci->attachmentCount);
    for (uint32_t i = 0; i < ci->attachmentCount; ++i)
        append_u64(dst, (uint64_t)(uintptr_t)ci->pAttachments[i]);
}

static bool append_shader_stage_extras_locked(std::vector<uint8_t>& out, const VkPipelineShaderStageCreateInfo& st) {
    bool stage_uses_bda = (st.module != VK_NULL_HANDLE && g_cl.bda_mods.count((uint64_t)(uintptr_t)st.module) != 0);
    const VkShaderModuleCreateInfo* inline_sm = nullptr;
    uint32_t req_sg_size = 0u;
    if (st.pNext) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(st.pNext); n; n = n->pNext) {
            if (st.module == VK_NULL_HANDLE && n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                inline_sm = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
            } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) {
                req_sg_size = reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(n)->requiredSubgroupSize;
            }
        }
    }
    bool has_inline = (inline_sm && inline_sm->pCode && inline_sm->codeSize >= 4);
    uint8_t ext_mask = (has_inline ? 1u : 0u) | (st.flags ? 2u : 0u) | (req_sg_size ? 4u : 0u);
    append_u8(out, ext_mask);
    if (has_inline) {
        if (spirv_uses_physical_storage_buffer(inline_sm->pCode, inline_sm->codeSize)) {
            stage_uses_bda = true;
            activate_real_bda_locked();
        }
        Hash128 h = store_pool_blob_locked(inline_sm->pCode, inline_sm->codeSize, "spv");
        append_u64(out, h.h0);
        append_u64(out, h.h1);
    }
    if (ext_mask & 2u) append_u32(out, (uint32_t)st.flags);
    if (ext_mask & 4u) append_u32(out, req_sg_size);
    const VkSpecializationInfo* spec = st.pSpecializationInfo;
    if (spec && spec->mapEntryCount > 0 && spec->pMapEntries && spec->dataSize > 0 && spec->pData) {
        append_u8(out, 1u);
        append_u32(out, spec->mapEntryCount);
        append_bytes(out, spec->pMapEntries, spec->mapEntryCount * sizeof(VkSpecializationMapEntry));
        append_u32(out, (uint32_t)spec->dataSize);
        append_bytes(out, spec->pData, spec->dataSize);
    } else {
        append_u8(out, 0u);
    }
    return stage_uses_bda;
}

void sm_calllog_on_create_gfx_pipe(VkPipeline pipe, const VkGraphicsPipelineCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_GFX_PIPE_V2);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u64(dst, (uint64_t)(uintptr_t)ci->layout);
    append_u64(dst, (uint64_t)(uintptr_t)ci->renderPass);
    append_u32(dst, ci->subpass);
    uint32_t stc = (ci->pStages) ? ci->stageCount : 0u;
    append_u32(dst, stc);
    bool pipe_bda = false;
    for (uint32_t i = 0; i < stc; ++i) {
        append_u32(dst, (uint32_t)ci->pStages[i].stage);
        append_u64(dst, (uint64_t)(uintptr_t)ci->pStages[i].module);
        append_str(dst, ci->pStages[i].pName);
        if (append_shader_stage_extras_locked(dst, ci->pStages[i])) pipe_bda = true;
    }
    if (pipe_bda) g_cl.bda_pipes.insert(pipe);
    else g_cl.bda_pipes.erase(pipe);
    uint32_t vbc = (ci->pVertexInputState && ci->pVertexInputState->pVertexBindingDescriptions) ? ci->pVertexInputState->vertexBindingDescriptionCount : 0u;
    uint32_t vac = (ci->pVertexInputState && ci->pVertexInputState->pVertexAttributeDescriptions) ? ci->pVertexInputState->vertexAttributeDescriptionCount : 0u;
    CallLogState::PipeVtxInfo pvi{};
    for (uint32_t i = 0; i < vbc; ++i) {
        const auto& bd = ci->pVertexInputState->pVertexBindingDescriptions[i];
        if (bd.binding < 16u) {
            pvi.strides[bd.binding] = bd.stride;
            if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE) pvi.inst_mask |= (1u << bd.binding);
        }
    }
    g_cl.pipe_vtx_info[pipe] = pvi;
    append_u32(dst, vbc);
    if (vbc) append_bytes(dst, ci->pVertexInputState->pVertexBindingDescriptions, vbc * sizeof(VkVertexInputBindingDescription));
    append_u32(dst, vac);
    if (vac) append_bytes(dst, ci->pVertexInputState->pVertexAttributeDescriptions, vac * sizeof(VkVertexInputAttributeDescription));
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    if (ci->pInputAssemblyState) { ia = *ci->pInputAssemblyState; ia.pNext = nullptr; }
    append_bytes(dst, &ia, sizeof(ia));
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    if (ci->pRasterizationState) { rs = *ci->pRasterizationState; rs.pNext = nullptr; }
    append_bytes(dst, &rs, sizeof(rs));
    uint32_t has_ds = ci->pDepthStencilState ? 1u : 0u;
    append_u32(dst, has_ds);
    if (has_ds) {
        VkPipelineDepthStencilStateCreateInfo ds = *ci->pDepthStencilState; ds.pNext = nullptr;
        append_bytes(dst, &ds, sizeof(ds));
    }
    uint32_t cbc = (ci->pColorBlendState && ci->pColorBlendState->pAttachments) ? ci->pColorBlendState->attachmentCount : 0u;
    append_u32(dst, cbc);
    if (cbc) append_bytes(dst, ci->pColorBlendState->pAttachments, cbc * sizeof(VkPipelineColorBlendAttachmentState));
    float bconst[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t lop_en = 0u, lop = (uint32_t)VK_LOGIC_OP_COPY;
    if (ci->pColorBlendState) {
        std::memcpy(bconst, ci->pColorBlendState->blendConstants, sizeof(bconst));
        lop_en = (uint32_t)ci->pColorBlendState->logicOpEnable;
        lop = (uint32_t)ci->pColorBlendState->logicOp;
    }
    append_bytes(dst, bconst, sizeof(bconst));
    append_u32(dst, lop_en);
    append_u32(dst, lop);
    uint32_t has_svp = (ci->pViewportState && ci->pViewportState->viewportCount > 0 && ci->pViewportState->pViewports) ? 1u : 0u;
    append_u32(dst, has_svp);
    if (has_svp) append_bytes(dst, &ci->pViewportState->pViewports[0], sizeof(VkViewport));
    uint32_t has_ssc = (ci->pViewportState && ci->pViewportState->scissorCount > 0 && ci->pViewportState->pScissors) ? 1u : 0u;
    append_u32(dst, has_ssc);
    if (has_ssc) append_bytes(dst, &ci->pViewportState->pScissors[0], sizeof(VkRect2D));
    uint32_t dsc = (ci->pDynamicState && ci->pDynamicState->pDynamicStates) ? ci->pDynamicState->dynamicStateCount : 0u;
    append_u32(dst, dsc);
    if (dsc) append_bytes(dst, ci->pDynamicState->pDynamicStates, dsc * sizeof(VkDynamicState));
    const VkPipelineRenderingCreateInfo* pri = nullptr;
    for (const auto* n = (const VkBaseInStructure*)ci->pNext; n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
            pri = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(n);
            break;
        }
    }
    if (pri) {
        uint32_t dc = (pri->pColorAttachmentFormats) ? pri->colorAttachmentCount : 0u;
        append_u32(dst, 1u);
        append_u32(dst, dc);
        if (dc) append_bytes(dst, pri->pColorAttachmentFormats, dc * sizeof(VkFormat));
        append_u32(dst, (uint32_t)pri->depthAttachmentFormat);
        append_u32(dst, (uint32_t)pri->stencilAttachmentFormat);
    } else {
        append_u32(dst, 0u);
    }
    uint32_t ext_mask = 0u;
    const VkPipelineVertexInputDivisorStateCreateInfoEXT* vdiv = nullptr;
    if (ci->pVertexInputState) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pVertexInputState->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT) {
                vdiv = reinterpret_cast<const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(n);
                break;
            }
        }
    }
    const VkPipelineRasterizationDepthClipStateCreateInfoEXT* dclip = nullptr;
    const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT* pvert = nullptr;
    const VkPipelineRasterizationLineStateCreateInfoEXT* lstate = nullptr;
    const VkPipelineRasterizationConservativeStateCreateInfoEXT* crast = nullptr;
    const VkDepthBiasRepresentationInfoEXT* dbrep = nullptr;
    if (ci->pRasterizationState) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pRasterizationState->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT)
                dclip = reinterpret_cast<const VkPipelineRasterizationDepthClipStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT)
                pvert = reinterpret_cast<const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT)
                lstate = reinterpret_cast<const VkPipelineRasterizationLineStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT)
                crast = reinterpret_cast<const VkPipelineRasterizationConservativeStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT)
                dbrep = reinterpret_cast<const VkDepthBiasRepresentationInfoEXT*>(n);
        }
    }
    const VkPipelineFragmentShadingRateStateCreateInfoKHR* fsr = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR) {
            fsr = reinterpret_cast<const VkPipelineFragmentShadingRateStateCreateInfoKHR*>(n);
            break;
        }
    }
    const VkPipelineViewportDepthClipControlCreateInfoEXT* vp_dcc = nullptr;
    if (ci->pViewportState) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pViewportState->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT) {
                vp_dcc = reinterpret_cast<const VkPipelineViewportDepthClipControlCreateInfoEXT*>(n);
                break;
            }
        }
    }
    if (ci->pMultisampleState) ext_mask |= (1u << 0);
    if (ci->pTessellationState && ci->pTessellationState->patchControlPoints > 0) ext_mask |= (1u << 1);
    if (vdiv && vdiv->vertexBindingDivisorCount > 0 && vdiv->pVertexBindingDivisors) ext_mask |= (1u << 2);
    if (dclip) ext_mask |= (1u << 3);
    if (pvert) ext_mask |= (1u << 4);
    if (vp_dcc) ext_mask |= (1u << 5);
    ext_mask |= (1u << 6);
    if (lstate) ext_mask |= (1u << 7);
    if (crast) ext_mask |= (1u << 8);
    if (fsr) ext_mask |= (1u << 9);
    if (dbrep) ext_mask |= (1u << 10);
    append_u32(dst, ext_mask);
    if (ext_mask & (1u << 0)) {
        VkPipelineMultisampleStateCreateInfo ms = *ci->pMultisampleState;
        uint32_t smask = ms.pSampleMask ? ms.pSampleMask[0] : 0xFFFFFFFFu;
        uint8_t has_smask = ms.pSampleMask ? 1u : 0u;
        ms.pNext = nullptr; ms.pSampleMask = nullptr;
        append_bytes(dst, &ms, sizeof(ms));
        append_u8(dst, has_smask);
        append_u32(dst, smask);
    }
    if (ext_mask & (1u << 1)) {
        append_u32(dst, ci->pTessellationState->patchControlPoints);
    }
    if (ext_mask & (1u << 2)) {
        append_u32(dst, vdiv->vertexBindingDivisorCount);
        append_bytes(dst, vdiv->pVertexBindingDivisors, vdiv->vertexBindingDivisorCount * sizeof(VkVertexInputBindingDivisorDescriptionEXT));
    }
    if (ext_mask & (1u << 3)) append_u32(dst, (uint32_t)dclip->depthClipEnable);
    if (ext_mask & (1u << 4)) append_u32(dst, (uint32_t)pvert->provokingVertexMode);
    if (ext_mask & (1u << 5)) append_u32(dst, (uint32_t)vp_dcc->negativeOneToOne);
    if (ext_mask & (1u << 6)) {
        append_u32(dst, pri ? pri->viewMask : 0u);
        append_u32(dst, ci->pViewportState ? ci->pViewportState->viewportCount : 0u);
        append_u32(dst, ci->pViewportState ? ci->pViewportState->scissorCount : 0u);
    }
    if (ext_mask & (1u << 7)) {
        append_u32(dst, (uint32_t)lstate->lineRasterizationMode);
        append_u32(dst, (uint32_t)lstate->stippledLineEnable);
        append_u32(dst, lstate->lineStippleFactor);
        append_u32(dst, (uint32_t)lstate->lineStipplePattern);
    }
    if (ext_mask & (1u << 8)) {
        append_u32(dst, (uint32_t)crast->conservativeRasterizationMode);
        append_bytes(dst, &crast->extraPrimitiveOverestimationSize, sizeof(float));
    }
    if (ext_mask & (1u << 9)) {
        append_u32(dst, fsr->fragmentSize.width);
        append_u32(dst, fsr->fragmentSize.height);
        append_u32(dst, (uint32_t)fsr->combinerOps[0]);
        append_u32(dst, (uint32_t)fsr->combinerOps[1]);
    }
    if (ext_mask & (1u << 10)) {
        append_u32(dst, (uint32_t)dbrep->depthBiasRepresentation);
        append_u32(dst, (uint32_t)dbrep->depthBiasExact);
    }
}

void sm_calllog_on_create_comp_pipe(VkPipeline pipe, const VkComputePipelineCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_COMP_PIPE);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u64(dst, (uint64_t)(uintptr_t)ci->layout);
    append_u64(dst, (uint64_t)(uintptr_t)ci->stage.module);
    append_str(dst, ci->stage.pName);
    if (append_shader_stage_extras_locked(dst, ci->stage)) g_cl.bda_pipes.insert(pipe);
    else g_cl.bda_pipes.erase(pipe);
}

void sm_calllog_on_alloc_ds(VkDescriptorSet ds, VkDescriptorSetLayout dsl, uint32_t var_desc_cnt) {
    if (!g_sm_calllog_enabled || !ds || !dsl) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.touched_mode_enabled) {
        if (!g_cl.ds_bufs.empty()) g_cl.ds_bufs.erase(ds);
        if (!g_cl.ds_imgs.empty()) g_cl.ds_imgs.erase(ds);
    }
    auto& dst = obj_sink_locked();
    if (var_desc_cnt > 0u) {
        append_u8(dst, SMCL_OP_ALLOC_DS_V2);
        append_u64(dst, (uint64_t)(uintptr_t)ds);
        append_u64(dst, (uint64_t)(uintptr_t)dsl);
        append_u32(dst, var_desc_cnt);
    } else {
        append_u8(dst, SMCL_OP_ALLOC_DS);
        append_u64(dst, (uint64_t)(uintptr_t)ds);
        append_u64(dst, (uint64_t)(uintptr_t)dsl);
    }
}

void sm_calllog_on_update_ds(uint32_t write_cnt, const VkWriteDescriptorSet* writes, uint32_t copy_cnt, const VkCopyDescriptorSet* copies) {
    if (!g_sm_calllog_enabled) return;
    if ((!writes || write_cnt == 0u) && (!copies || copy_cnt == 0u)) return;

    // P2-2: Pre-serialize entire SMCL_OP_UPDATE_DS + SMCL_OP_COPY_DS payload into a thread-local
    // scratch arena OUTSIDE g_cl.mtx — eliminates per-scalar vector::insert churn and slashes lock contention!
    thread_local std::vector<uint8_t> t_ds_bin;
    const uint32_t kept_cnt = smrast::capture::serialize_update_ds_ops(write_cnt, writes, copy_cnt, copies, t_ds_bin);
    if (t_ds_bin.empty()) return;

    if (!g_cl.touched_mode_enabled) {
        std::lock_guard<std::mutex> dlk(g_cl.ds_pending_mtx);
        const size_t old_sz = g_cl.ds_pending_buf.size();
        const size_t add_sz = t_ds_bin.size();
        if (g_cl.ds_pending_buf.capacity() < old_sz + add_sz) {
            g_cl.ds_pending_buf.reserve(std::max<size_t>(std::max<size_t>(g_cl.ds_pending_buf.capacity() * 2u, 65536u), old_sz + add_sz));
        }
        g_cl.ds_pending_buf.resize(old_sz + add_sz);
        std::memcpy(g_cl.ds_pending_buf.data() + old_sz, t_ds_bin.data(), add_sz);
        return;
    }

    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    const size_t old_sz = dst.size();
    const size_t add_sz = t_ds_bin.size();
    if (dst.capacity() < old_sz + add_sz) {
        dst.reserve(std::max(dst.capacity() * 2u, old_sz + add_sz));
    }
    dst.resize(old_sz + add_sz);
    std::memcpy(dst.data() + old_sz, t_ds_bin.data(), add_sz);

    // Touched-mode descriptor binding tracking (only when touched_mode_enabled is active)
    if (kept_cnt > 0u && writes && write_cnt > 0u) {
        const bool track_img = (g_cl.hv_img_count > 0u || !g_cl.ds_imgs.empty());
        for (uint32_t i = 0u; i < write_cnt; ++i) {
            const auto& w = writes[i];
            const uint8_t kind = smrast::capture::classify_ds_write_kind(w);
            if (kind == 1u) {
                const bool is_dyn = (w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                                     w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
                auto dit_cur = g_cl.ds_bufs.find(w.dstSet);
                for (uint32_t k = 0u; k < w.descriptorCount; ++k) {
                    VkBuffer b = w.pBufferInfo[k].buffer;
                    uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                    if (is_dyn || (b && buf_is_hv_locked(b))) {
                        if (dit_cur == g_cl.ds_bufs.end()) dit_cur = g_cl.ds_bufs.emplace(w.dstSet, std::unordered_map<uint64_t, CallLogState::DsBufEntry>{}).first;
                        dit_cur->second[dk] = {b, w.pBufferInfo[k].offset, w.pBufferInfo[k].range, is_dyn};
                    } else if (dit_cur != g_cl.ds_bufs.end()) {
                        dit_cur->second.erase(dk);
                    }
                }
            } else if (kind == 2u && track_img) {
                auto iit_cur = g_cl.ds_imgs.find(w.dstSet);
                for (uint32_t k = 0u; k < w.descriptorCount; ++k) {
                    VkImageView iv = w.pImageInfo[k].imageView;
                    uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                    if (iv && iview_is_hv_locked(iv)) {
                        if (iit_cur == g_cl.ds_imgs.end()) iit_cur = g_cl.ds_imgs.emplace(w.dstSet, std::unordered_map<uint64_t, VkImageView>{}).first;
                        iit_cur->second[dk] = iv;
                    } else if (iit_cur != g_cl.ds_imgs.end()) {
                        iit_cur->second.erase(dk);
                    }
                }
            } else if (kind == 3u) {
                auto dit_cur = g_cl.ds_bufs.find(w.dstSet);
                for (uint32_t k = 0u; k < w.descriptorCount; ++k) {
                    VkBufferView bv = w.pTexelBufferView[k];
                    uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                    auto bvit = g_cl.bview_slices.find(bv);
                    if (bvit != g_cl.bview_slices.end() && bvit->second.buf && buf_is_hv_locked(bvit->second.buf)) {
                        if (dit_cur == g_cl.ds_bufs.end()) dit_cur = g_cl.ds_bufs.emplace(w.dstSet, std::unordered_map<uint64_t, CallLogState::DsBufEntry>{}).first;
                        dit_cur->second[dk] = {bvit->second.buf, bvit->second.off, bvit->second.range, false};
                    } else if (dit_cur != g_cl.ds_bufs.end()) {
                        dit_cur->second.erase(dk);
                    }
                }
            }
        }
    }
    if (copies && copy_cnt > 0u) {
        const bool track_copy_buf = !g_cl.ds_bufs.empty();
        const bool track_copy_img = !g_cl.ds_imgs.empty();
        thread_local std::vector<std::pair<bool, CallLogState::DsBufEntry>> t_buf_snap;
        thread_local std::vector<std::pair<bool, VkImageView>> t_img_snap;
        for (uint32_t i = 0u; i < copy_cnt; ++i) {
            const auto& cp = copies[i];
            if (track_copy_buf) {
                auto sbit = g_cl.ds_bufs.find(cp.srcSet);
                auto dbit = g_cl.ds_bufs.find(cp.dstSet);
                if (sbit != g_cl.ds_bufs.end() || dbit != g_cl.ds_bufs.end()) {
                    t_buf_snap.assign(cp.descriptorCount, {false, {}});
                    if (sbit != g_cl.ds_bufs.end()) {
                        for (uint32_t k = 0u; k < cp.descriptorCount; ++k) {
                            uint64_t sk = ((uint64_t)cp.srcBinding << 32) | (uint64_t)(cp.srcArrayElement + k);
                            auto se = sbit->second.find(sk);
                            if (se != sbit->second.end()) t_buf_snap[k] = {true, se->second};
                        }
                    }
                    for (uint32_t k = 0u; k < cp.descriptorCount; ++k) {
                        uint64_t dk = ((uint64_t)cp.dstBinding << 32) | (uint64_t)(cp.dstArrayElement + k);
                        if (t_buf_snap[k].first) {
                            g_cl.ds_bufs[cp.dstSet][dk] = t_buf_snap[k].second;
                        } else {
                            auto db = g_cl.ds_bufs.find(cp.dstSet);
                            if (db != g_cl.ds_bufs.end()) db->second.erase(dk);
                        }
                    }
                }
            }
            if (track_copy_img) {
                auto siit = g_cl.ds_imgs.find(cp.srcSet);
                auto diit = g_cl.ds_imgs.find(cp.dstSet);
                if (siit != g_cl.ds_imgs.end() || diit != g_cl.ds_imgs.end()) {
                    t_img_snap.assign(cp.descriptorCount, {false, VK_NULL_HANDLE});
                    if (siit != g_cl.ds_imgs.end()) {
                        for (uint32_t k = 0u; k < cp.descriptorCount; ++k) {
                            uint64_t sk = ((uint64_t)cp.srcBinding << 32) | (uint64_t)(cp.srcArrayElement + k);
                            auto se = siit->second.find(sk);
                            if (se != siit->second.end()) t_img_snap[k] = {true, se->second};
                        }
                    }
                    for (uint32_t k = 0u; k < cp.descriptorCount; ++k) {
                        uint64_t dk = ((uint64_t)cp.dstBinding << 32) | (uint64_t)(cp.dstArrayElement + k);
                        if (t_img_snap[k].first) {
                            g_cl.ds_imgs[cp.dstSet][dk] = t_img_snap[k].second;
                        } else {
                            auto di = g_cl.ds_imgs.find(cp.dstSet);
                            if (di != g_cl.ds_imgs.end()) di->second.erase(dk);
                        }
                    }
                }
            }
        }
    }
}

void sm_calllog_on_create_query_pool(VkQueryPool qp, const VkQueryPoolCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !qp || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_QUERY_POOL);
    append_u64(dst, (uint64_t)(uintptr_t)qp);
    append_u32(dst, (uint32_t)ci->flags);
    append_u32(dst, (uint32_t)ci->queryType);
    append_u32(dst, ci->queryCount);
    append_u32(dst, (uint32_t)ci->pipelineStatistics);
}

void sm_calllog_on_host_reset_query_pool(VkQueryPool qp, uint32_t first_query, uint32_t query_count) {
    if (!g_sm_calllog_enabled || !qp || query_count == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_HOST_RESET_QPOOL);
    append_u64(dst, (uint64_t)(uintptr_t)qp);
    append_u32(dst, first_query);
    append_u32(dst, query_count);
}

#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
void sm_calllog_on_create_as(VkAccelerationStructureKHR as, const VkAccelerationStructureCreateInfoKHR* ci, uint64_t as_bda) {
    if (!g_sm_calllog_enabled || !as || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.obj_gen[(uint64_t)(uintptr_t)as] = ++g_cl.next_obj_gen;
    g_cl.as_sizes[(uint64_t)(uintptr_t)as] = ci->size;
    activate_real_bda_locked();
    if (ci->buffer) {
        auto bit = g_cl.buf_bindings.find(ci->buffer);
        if (bit != g_cl.buf_bindings.end()) upgrade_touched_slab_to_ww_locked(bit->second.mem);
    }
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_AS);
    append_u64(dst, (uint64_t)(uintptr_t)as);
    append_u32(dst, (uint32_t)ci->createFlags);
    append_u64(dst, (uint64_t)(uintptr_t)ci->buffer);
    append_u64(dst, ci->offset);
    append_u64(dst, ci->size);
    append_u32(dst, (uint32_t)ci->type);
    append_u64(dst, as_bda ? as_bda : ci->deviceAddress);
}

void sm_calllog_on_get_as_bda(VkAccelerationStructureKHR as, VkDeviceAddress bda) {
    if (!g_sm_calllog_enabled || !as || !bda) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    uint64_t as_id = (uint64_t)(uintptr_t)as;
    uint64_t sz = 0;
    auto sit = g_cl.as_sizes.find(as_id);
    if (sit != g_cl.as_sizes.end()) sz = sit->second;
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_GET_AS_BDA);
    append_u64(dst, as_id);
    append_u64(dst, (uint64_t)bda);
    append_u64(dst, sz);
}
#endif

#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
void sm_calllog_on_create_rt_pipe(VkPipeline pipe, const VkRayTracingPipelineCreateInfoKHR* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_RT_PIPE);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u32(dst, (uint32_t)ci->flags);
    append_u64(dst, (uint64_t)(uintptr_t)ci->layout);
    append_u32(dst, ci->maxPipelineRayRecursionDepth);
    uint32_t stc = ci->pStages ? ci->stageCount : 0u;
    append_u32(dst, stc);
    bool pipe_bda = false;
    for (uint32_t i = 0; i < stc; ++i) {
        append_u32(dst, (uint32_t)ci->pStages[i].stage);
        append_u64(dst, (uint64_t)(uintptr_t)ci->pStages[i].module);
        append_str(dst, ci->pStages[i].pName);
        if (append_shader_stage_extras_locked(dst, ci->pStages[i])) pipe_bda = true;
    }
    if (pipe_bda) g_cl.bda_pipes.insert(pipe);
    uint32_t grc = ci->pGroups ? ci->groupCount : 0u;
    append_u32(dst, grc);
    for (uint32_t i = 0; i < grc; ++i) {
        const auto& g = ci->pGroups[i];
        append_u32(dst, (uint32_t)g.type);
        append_u32(dst, g.generalShader);
        append_u32(dst, g.closestHitShader);
        append_u32(dst, g.anyHitShader);
        append_u32(dst, g.intersectionShader);
    }
    uint32_t dsc = (ci->pDynamicState && ci->pDynamicState->pDynamicStates) ? ci->pDynamicState->dynamicStateCount : 0u;
    append_u32(dst, dsc);
    if (dsc) append_bytes(dst, ci->pDynamicState->pDynamicStates, dsc * sizeof(VkDynamicState));
}

void sm_calllog_on_rt_group_handles(VkPipeline pipe, uint32_t first_group, uint32_t group_count, uint32_t handle_size, const void* data) {
    if (!g_sm_calllog_enabled || !pipe || !data || group_count == 0 || handle_size == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_RT_GROUP_HANDLES);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u32(dst, first_group);
    append_u32(dst, group_count);
    append_u32(dst, handle_size);
    append_bytes(dst, data, (size_t)group_count * (size_t)handle_size);
}
#endif

#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
void sm_calllog_on_create_micromap(VkMicromapEXT mm, const VkMicromapCreateInfoEXT* ci, uint64_t mm_bda) {
    if (!g_sm_calllog_enabled || !mm || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    activate_real_bda_locked();
    if (ci->buffer) {
        auto bit = g_cl.buf_bindings.find(ci->buffer);
        if (bit != g_cl.buf_bindings.end()) upgrade_touched_slab_to_ww_locked(bit->second.mem);
    }
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_MICROMAP);
    append_u64(dst, (uint64_t)(uintptr_t)mm);
    append_u32(dst, (uint32_t)ci->createFlags);
    append_u64(dst, (uint64_t)(uintptr_t)ci->buffer);
    append_u64(dst, ci->offset);
    append_u64(dst, ci->size);
    append_u32(dst, (uint32_t)ci->type);
    append_u64(dst, mm_bda ? mm_bda : ci->deviceAddress);
}
#endif

// =============================================================================
// Memory Map / Unmap (with Hardware Dirty-Page Arming!) & Transfer Hooks
// =============================================================================
void sm_calllog_on_map_memory(VkDeviceMemory mem, void* host_ptr, VkDeviceSize offset, VkDeviceSize size,
                              bool is_device_local, uint32_t mem_prop_flags, void** out_app_ptr) {
    if (!g_sm_calllog_enabled || !mem || !host_ptr) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.hv_mems.insert(mem);
    if (size == VK_WHOLE_SIZE) {
        auto it = g_cl.alloc_sizes.find(mem);
        size = (it != g_cl.alloc_sizes.end() && it->second > offset) ? (it->second - offset) : 0;
    }
    if (size == 0) return;

    auto old_it = g_cl.mapped.find(mem);
    if (old_it != g_cl.mapped.end()) {
        if (old_it->second.ww_slot >= 0) {
            ww_unregister_slab(old_it->second.ww_slot);
            old_it->second.ww_slot = -1;
        }
        ww_release_shadow(old_it->second, true);
        if (old_it->second.track_mode == SlabTrackMode::UFFD_WP) {
            uffd_wp_unregister_slab(old_it->second, true);
        }
        if (old_it->second.track_mode == SlabTrackMode::TOUCHED_RANGE && g_cl.touched_slabs_active > 0) {
            g_cl.touched_slabs_active--;
        }
    }

    MappedRegion r{};
    r.host_ptr = reinterpret_cast<uint8_t*>(host_ptr);
    r.real_ptr = reinterpret_cast<uint8_t*>(host_ptr);
    r.offset = offset;
    r.size = size;
    // Uncached HOST_VISIBLE heaps (both BAR1 DEVICE_LOCAL and WC sysmem !HOST_CACHED) are Write-Combined
    // on x86-64 NVIDIA Linux drivers; mark them WC so any unshadowed reads use MOVNTDQA instead of slow memcpy.
    const bool is_wc_mem = (is_device_local || ((mem_prop_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) == 0u));
    r.is_device_local = is_wc_mem;
    r.track_mode = SlabTrackMode::MEMCMP;
    r.ww_slot = -1;

    const ClPageGeom& pg_geom = cl_page_geom();
    uintptr_t raw_lo = (uintptr_t)host_ptr;
    uintptr_t raw_hi = raw_lo + (size_t)size;
    uintptr_t p_lo = (raw_lo + pg_geom.mask) & ~static_cast<uintptr_t>(pg_geom.mask);
    uintptr_t p_hi = raw_hi & ~static_cast<uintptr_t>(pg_geom.mask);

    bool is_cached = (mem_prop_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u;
    r.is_cached = is_cached;
    auto uit_map = g_cl.mem_usage.find(mem);
    VkBufferUsageFlags bound_usage = (uit_map != g_cl.mem_usage.end()) ? uit_map->second : 0u;
    // Uncached (!is_cached) HOST_VISIBLE heaps are CPU->GPU upload rings (DXVK tags dynamic VB/IB/CBs
    // with TRANSFER_DST_BIT for CopyResource/UpdateSubresource, never for CPU readback); only exclude
    // STORAGE_BUFFER from AUTO UFFD_WP so DXVK upload heaps keep zero-fault UFFD_WP (~4 ms vs 800 ms).
    const bool may_gpu_write = (bound_usage & (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) != 0u;
    // Uncached (!is_cached) HOST_VISIBLE slabs (BAR1 pf=0x7 & WC upload pf=0x6) are CPU write-only in D3D11/D3D12/Vulkan
    // (DXVK sub-allocator tags all heaps with usage=0x219ff incl. STORAGE_BUFFER_BIT, but CPU never reads back from BAR1).
    // Shadowing them in cached DDR5 + byte-selective writeback (when may_gpu_write) eliminates 237 MB/s BAR1 readbacks
    // while never clobbering any GPU-written bytes on the same page!
    bool want_uffd = (g_cl.dirty_mode == DirtyMode::UFFD_WP || g_cl.dirty_mode == DirtyMode::AUTO) &&
                     g_cl.uffd_wp_ready && out_app_ptr != nullptr && !is_cached && size >= 65536u &&
                     size <= 1024ull * 1024ull * 1024ull;
    auto bit_bda = g_cl.mem_bda_ranges.find(mem);
    const bool has_bda = g_cl.has_real_bda_shader &&
                         (bit_bda != g_cl.mem_bda_ranges.end() && !bit_bda->second.empty());
    const bool has_touched_deny = (bound_usage & kTouchedDenyUsage) != 0u;
    bool touched_bar1 = (g_cl.dirty_mode == DirtyMode::TOUCHED);
    if (const char* tb = getenv("SMRAST_CALLLOG_TOUCHED_BAR1"); tb && *tb) touched_bar1 = (atoi(tb) != 0);
    bool ww_shadow_avail = (!is_cached && out_app_ptr != nullptr && size >= 65536u && size <= 1024ull * 1024ull * 1024ull);
    if (const char* ws = getenv("SMRAST_CALLLOG_WW_SHADOW"); ws && *ws && atoi(ws) == 0) ww_shadow_avail = false;
    // In AUTO mode without UFFD_WP: uncached WC BAR1 uses DDR5 ww_shadow + VecWB (eliminating 237 MB/s PCIe reads),
    // while HOST_CACHED and small non-BDA slabs use zero-SIGSEGV TOUCHED_RANGE (unless TOUCHED_BAR1=1 or DIRTY_MODE=touched).
    const bool defer_bar1_to_ww_shadow = (g_cl.dirty_mode == DirtyMode::AUTO) && ww_shadow_avail && !touched_bar1;
    const bool want_touched = g_cl.touched_mode_enabled && !has_bda && !has_touched_deny && !defer_bar1_to_ww_shadow;
    bool want_ww = (g_cl.dirty_mode == DirtyMode::AUTO || g_cl.dirty_mode == DirtyMode::WRITEWATCH ||
                    g_cl.dirty_mode == DirtyMode::UFFD_WP || g_cl.dirty_mode == DirtyMode::TOUCHED);
    bool want_sd = (g_cl.dirty_mode == DirtyMode::SOFTDIRTY);

#ifdef __linux__
    if (want_uffd) {
        size_t aligned_sz = ((size_t)size + pg_geom.mask) & ~pg_geom.mask;
        void* sh = mmap(nullptr, aligned_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (sh != MAP_FAILED) {
            // Preserve existing contents (if remapped) AND fault-in PTEs before arming WP
            if (is_device_local) cl_copy_wc_streaming(reinterpret_cast<uint8_t*>(sh), reinterpret_cast<const uint8_t*>(host_ptr), (size_t)size);
            else std::memcpy(sh, host_ptr, (size_t)size);
            struct uffdio_register reg{};
            reg.range.start = (uint64_t)(uintptr_t)sh;
            reg.range.len = (uint64_t)aligned_sz;
            reg.mode = UFFDIO_REGISTER_MODE_WP;
            struct uffdio_writeprotect wp{};
            wp.range.start = (uint64_t)(uintptr_t)sh;
            wp.range.len = (uint64_t)aligned_sz;
            wp.mode = UFFDIO_WRITEPROTECT_MODE_WP;
            if (ioctl(g_cl.uffd_fd, UFFDIO_REGISTER, &reg) == 0 &&
                ioctl(g_cl.uffd_fd, UFFDIO_WRITEPROTECT, &wp) == 0) {
                r.host_ptr = reinterpret_cast<uint8_t*>(sh);
                r.real_ptr = reinterpret_cast<uint8_t*>(host_ptr);
                r.uffd_len = aligned_sz;
                r.is_device_local = false; // shadow is fast cached RAM (no WC streaming load needed!)
                r.track_mode = SlabTrackMode::UFFD_WP;
                r.uffd_initial_done = false;
                r.uffd_may_gpu_write = may_gpu_write;
                if (may_gpu_write) {
                    r.uffd_submit_shadow.assign(reinterpret_cast<const uint8_t*>(sh),
                                                reinterpret_cast<const uint8_t*>(sh) + (size_t)size);
                }
                *out_app_ptr = sh;
                g_cl.uffd_slabs_created++;
            } else {
                struct uffdio_range urg{(uint64_t)(uintptr_t)sh, (uint64_t)aligned_sz};
                ioctl(g_cl.uffd_fd, UFFDIO_UNREGISTER, &urg);
                munmap(sh, aligned_sz);
            }
        }
    }
#endif

    const bool sd_vma_ok = (want_sd && !is_device_local && g_cl.clear_refs_fd >= 0 && g_cl.pagemap_fd >= 0 &&
                            vma_supports_softdirty((uintptr_t)host_ptr));
    if (want_sd && !is_device_local && !sd_vma_ok) {
        static std::atomic<bool> warned_pfn{false};
        if (!warned_pfn.exchange(true)) {
            fprintf(stderr, "[SmCallLog] WARN: softdirty unsupported on VM_PFNMAP/VM_IO VMA (e.g. NVIDIA vkMapMemory); failing closed to VMA-safe writewatch\n");
        }
    }
    if (r.track_mode == SlabTrackMode::MEMCMP && g_cl.skip_readback_enabled && is_cached &&
        g_cl.mem_has_any_bind[mem] && g_cl.mem_has_image.count(mem) == 0u &&
        is_pure_readback_usage(bound_usage)) {
        r.track_mode = SlabTrackMode::READBACK_SKIP;
    } else if (r.track_mode == SlabTrackMode::MEMCMP && sd_vma_ok) {
        // Harvest existing soft-dirty pages BEFORE clearing clear_refs for the new mapping
        auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
        harvest_softdirty_all_locked(sink);
        if (!g_cl.recording) g_cl.init_dirty = true;
        r.track_mode = SlabTrackMode::SOFTDIRTY;
        r.sd_dirty_ever = true;
    } else if (r.track_mode == SlabTrackMode::MEMCMP && want_touched) {
        r.track_mode = SlabTrackMode::TOUCHED_RANGE;
        g_cl.touched_slabs_active++;
        g_cl.touched_slabs_created++;
    } else if (r.track_mode == SlabTrackMode::MEMCMP && (want_ww || (want_sd && !sd_vma_ok))) {
        // Anonymous cached-RAM shadow for uncached WC (!is_cached) non-GPU-write slabs under WRITEWATCH:
        // eliminates slow PCIe BAR1 / WC readbacks AND avoids mprotect on NVIDIA VM_PFNMAP VMAs!
        bool ww_shadow_en = true;
        if (const char* ws = getenv("SMRAST_CALLLOG_WW_SHADOW"); ws && *ws) ww_shadow_en = (atoi(ws) != 0);
        const bool want_ww_shadow = ww_shadow_en && !is_cached && out_app_ptr != nullptr &&
                                    size >= 65536u && size <= 1024ull * 1024ull * 1024ull;
        if (want_ww_shadow) {
            size_t aligned_sz = ((size_t)size + pg_geom.mask) & ~pg_geom.mask;
            void* sh = mmap(nullptr, aligned_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (sh != MAP_FAILED) {
                cl_copy_wc_streaming(reinterpret_cast<uint8_t*>(sh), reinterpret_cast<const uint8_t*>(host_ptr), (size_t)size);
                void* hsh = mmap(nullptr, aligned_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                uintptr_t sh_lo = (uintptr_t)sh;
                uintptr_t sh_hi = sh_lo + aligned_sz;
                int slot = ww_register_slab(sh_lo, sh_hi);
                if (slot >= 0) {
                    r.host_ptr = reinterpret_cast<uint8_t*>(sh);
                    r.real_ptr = reinterpret_cast<uint8_t*>(host_ptr);
                    r.uffd_len = aligned_sz;
                    r.is_device_local = false; // shadow is cached DDR5 RAM!
                    r.uffd_may_gpu_write = may_gpu_write;
                    r.track_mode = SlabTrackMode::WRITEWATCH;
                    r.ww_slot = slot;
                    r.page_lo = sh_lo;
                    r.page_hi = sh_hi;
                    r.head_unaligned = 0u;
                    r.tail_off = aligned_sz;
                    r.tail_unaligned = 0u;
                    if (hsh != MAP_FAILED) {
                        std::memcpy(hsh, sh, (size_t)size);
                        r.ww_hot_shadow = reinterpret_cast<uint8_t*>(hsh);
                        r.ww_hot_shadow_len = aligned_sz;
                        r.ww_hot_ttl.assign((size_t)g_ww_slabs[slot].num_pages, 0u);
                    }
                    *out_app_ptr = sh;
                } else {
                    if (hsh != MAP_FAILED) munmap(hsh, aligned_sz);
                    munmap(sh, aligned_sz);
                }
            }
        }
        if (r.track_mode == SlabTrackMode::MEMCMP && p_hi > p_lo) {
            int slot = ww_register_slab(p_lo, p_hi);
            if (slot >= 0) {
                r.track_mode = SlabTrackMode::WRITEWATCH;
                r.ww_slot = slot;
                r.page_lo = p_lo;
                r.page_hi = p_hi;
                r.head_unaligned = (size_t)(p_lo - raw_lo);
                r.tail_off = (size_t)(p_hi - raw_lo);
                r.tail_unaligned = (size_t)(raw_hi - p_hi);
                static const bool s_ww_hot_optin = []() {
                    const char* e = getenv("SMRAST_CALLLOG_WW_HOT");
                    return (e && *e && atoi(e) != 0);
                }();
                size_t hlen = (size_t)(p_hi - p_lo);
                if (s_ww_hot_optin && hlen > 0u) {
                    void* hsh = mmap(nullptr, hlen, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (hsh != MAP_FAILED) {
                        r.ww_hot_shadow = reinterpret_cast<uint8_t*>(hsh);
                        r.ww_hot_shadow_len = hlen;
                        r.ww_hot_ttl.assign((size_t)g_ww_slabs[slot].num_pages, 0u);
                    }
                }
            } else {
                static int s_wwf_log = 0;
                if (size >= 1024u * 1024u && s_wwf_log < 10) {
                    s_wwf_log++;
                    fprintf(stderr, "[SmCallLog] WARN: ww_register_slab failed for %.1f MB slab (dl=%d pf=0x%x u=0x%x), fallback TOUCHED_RANGE\n",
                            (double)size / (1024.0 * 1024.0), (int)is_device_local, (unsigned)mem_prop_flags, (unsigned)bound_usage);
                }
                if (g_cl.dirty_mode == DirtyMode::AUTO || g_cl.dirty_mode == DirtyMode::UFFD_WP || g_cl.dirty_mode == DirtyMode::TOUCHED) {
                    r.track_mode = SlabTrackMode::TOUCHED_RANGE;
                    g_cl.touched_slabs_active++;
                    g_cl.touched_slabs_created++;
                }
            }
        }
    }
    if (size >= 4u * 1024u * 1024u && getenv("SMRAST_CALLLOG_DEBUG")) {
        static int s_map_log = 0;
        if (s_map_log < 32) {
            s_map_log++;
            fprintf(stderr, "[SmCallLog] Map %.1f MB mem=%p dl=%d mode=%d ww_slot=%d\n",
                    (double)size / (1024.0 * 1024.0), (void*)mem, (int)is_device_local, (int)r.track_mode, r.ww_slot);
        }
    }

    g_cl.mapped[mem] = r;
}

void sm_calllog_on_unmap_memory(VkDeviceMemory mem) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto it = g_cl.mapped.find(mem);
    if (it != g_cl.mapped.end()) {
        auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
        if (it->second.track_mode != SlabTrackMode::READBACK_SKIP) scan_single_mapped_locked(mem, it->second, sink, /*is_unmap=*/true);
        if (!g_cl.recording) g_cl.init_dirty = true;
        if (it->second.ww_slot >= 0) {
            ww_unregister_slab(it->second.ww_slot);
            it->second.ww_slot = -1;
        }
        ww_release_shadow(it->second, true);
        if (it->second.track_mode == SlabTrackMode::UFFD_WP) {
            uffd_wp_unregister_slab(it->second, true);
        }
        if (it->second.track_mode == SlabTrackMode::TOUCHED_RANGE && g_cl.touched_slabs_active > 0) {
            g_cl.touched_slabs_active--;
        }
        g_cl.mapped.erase(it);
    }
}

void sm_calllog_on_copy_buf(void* cb_key, VkBuffer src, VkBuffer dst, uint32_t region_cnt, const VkBufferCopy* regions) {
    if (!g_sm_calllog_enabled || !src || !dst || !regions || region_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, SMCL_OP_COPY_BUF);
    append_u64(s, (uint64_t)(uintptr_t)src);
    append_u64(s, (uint64_t)(uintptr_t)dst);
    append_u32(s, region_cnt);
    for (uint32_t i = 0; i < region_cnt; ++i) {
        append_u64(s, regions[i].srcOffset);
        append_u64(s, regions[i].dstOffset);
        append_u64(s, regions[i].size);
    }
}

void sm_calllog_on_copy_buf_to_img(void* cb_key, VkBuffer src, VkImage dst, uint32_t region_cnt, const VkBufferImageCopy* regions) {
    if (!g_sm_calllog_enabled || !src || !dst || !regions || region_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, SMCL_OP_COPY_BUF_TO_IMG);
    append_u64(s, (uint64_t)(uintptr_t)src);
    append_u64(s, (uint64_t)(uintptr_t)dst);
    append_u32(s, region_cnt);
    for (uint32_t i = 0; i < region_cnt; ++i) {
        append_u64(s, regions[i].bufferOffset);
        append_u32(s, regions[i].imageExtent.width);
        append_u32(s, regions[i].imageExtent.height);
        append_u32(s, regions[i].imageSubresource.mipLevel);
    }
}

// =============================================================================
// Full SmSecCmd CB Serialization & Content-Addressed Pool Dedup
// =============================================================================
void sm_calllog_register_cb(void* cb_key, const std::vector<SmSecCmd>& cmds) {
    if (!g_sm_calllog_enabled || !cb_key) return;
    thread_local std::vector<uint8_t> bin;
    smrast::capture::serialize_seccmd_stream(cmds, bin);
    CallLogState::CbScanMeta meta{};
    const bool need_legacy_meta = (g_cl.dirty_mode == DirtyMode::MEMCMP) || g_cl.touched_mode_enabled;

    VkBuffer cur_vb[16]{};
    VkDeviceSize cur_vb_off[16]{};
    VkDeviceSize cur_vb_stride[16]{};
    VkDeviceSize cur_vb_size[16]{};
    uint32_t cur_vb_mask = 0u;
    bool has_dyn_vtx_in = false;
    VkPipeline cur_pipe = VK_NULL_HANDLE;
    VkBuffer cur_ib = VK_NULL_HANDLE;
    VkDeviceSize cur_ib_off = 0;
    uint32_t cur_ib_type = 0;
    struct PendingDrawVb {
        VkPipeline pipe; uint32_t binding;
        VkBuffer vb; VkDeviceSize vb_off; VkDeviceSize vb_stride;
        uint64_t max_el;
    };
    struct PendingDrawIdxVb {
        VkPipeline pipe; uint32_t binding;
        VkBuffer vb; VkDeviceSize vb_off; VkDeviceSize vb_stride;
        VkBuffer ib; VkDeviceSize ib_off; uint32_t ib_type;
        uint32_t idx_cnt; uint32_t inst_cnt; uint32_t first_idx; int32_t vtx_off; uint32_t first_inst;
        bool dyn_vtx_in;
    };
    thread_local std::vector<PendingDrawVb> pending_draw;
    thread_local std::vector<PendingDrawIdxVb> pending_didx;
    thread_local std::vector<VkPipeline> bound_pipes;
    pending_draw.clear();
    pending_didx.clear();
    bound_pipes.clear();

    for (const auto& c : cmds) {

        switch (c.type) {
            case SmSecCmd::DRAW:
            case SmSecCmd::DRAW_IDX:
            case SmSecCmd::DRAW_IND:
            case SmSecCmd::DRAW_IDX_IND:
            case SmSecCmd::DRAW_IND_CNT:
            case SmSecCmd::DRAW_IDX_IND_CNT:
            case SmSecCmd::DRAW_MESH_TASKS:
            case SmSecCmd::DRAW_MESH_TASKS_IND:
            case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                meta.draw_cnt++;
                meta.has_gpu_work = true;
                break;
            case SmSecCmd::DISPATCH:
            case SmSecCmd::DISPATCH_IND:
            case SmSecCmd::TRACE_RAYS:
            case SmSecCmd::TRACE_RAYS_IND:
            case SmSecCmd::TRACE_RAYS_IND2:
            case SmSecCmd::BUILD_AS:
            case SmSecCmd::BUILD_AS_IND:
                meta.dispatch_cnt++;
                meta.has_gpu_work = true;
                break;
            case SmSecCmd::COPY_BUF: {
                uint32_t rc = c.u[0];
                if (c.h[0] && c.h[1] && rc && c.blob.size() >= rc * sizeof(VkBufferCopy)) {
                    const auto* rgs = reinterpret_cast<const VkBufferCopy*>(c.blob.data());
                    for (uint32_t k = 0; k < rc; ++k) {
                        if (rgs[k].size > 0) {
                            CallLogState::CbBufWrite bw{};
                            bw.kind = 0u;
                            bw.src = (VkBuffer)(uintptr_t)c.h[0];
                            bw.dst = (VkBuffer)(uintptr_t)c.h[1];
                            bw.src_off = rgs[k].srcOffset;
                            bw.dst_off = rgs[k].dstOffset;
                            bw.size = rgs[k].size;
                            meta.dst_buf_writes.push_back(std::move(bw));
                        }
                    }
                }
                break;
            }
            case SmSecCmd::UPD_BUF: {
                if (c.h[0] && c.off[1] > 0 && c.blob.size() >= (size_t)c.off[1]) {
                    CallLogState::CbBufWrite bw{};
                    bw.kind = 1u;
                    bw.dst = (VkBuffer)(uintptr_t)c.h[0];
                    bw.dst_off = c.off[0];
                    bw.size = c.off[1];
                    bw.data.assign(c.blob.begin(), c.blob.begin() + (ptrdiff_t)c.off[1]);
                    meta.dst_buf_writes.push_back(std::move(bw));
                }
                break;
            }
            case SmSecCmd::FILL_BUF: {
                if (c.h[0] && c.off[1] > 0) {
                    CallLogState::CbBufWrite bw{};
                    bw.kind = 2u;
                    bw.dst = (VkBuffer)(uintptr_t)c.h[0];
                    bw.dst_off = c.off[0];
                    bw.size = c.off[1];
                    bw.fill_val = c.u[0];
                    meta.dst_buf_writes.push_back(std::move(bw));
                }
                break;
            }
            default: break;
        }
        if (!need_legacy_meta) continue;

        switch (c.type) {
            case SmSecCmd::BIND_PIPE: {
                VkPipeline bp = (VkPipeline)(uintptr_t)c.h[0];
                if (bp) bound_pipes.push_back(bp);
                if (c.u[0] == (uint32_t)VK_PIPELINE_BIND_POINT_GRAPHICS) cur_pipe = bp;
                break;
            }
            case SmSecCmd::SET_VTX_IN:
                has_dyn_vtx_in = true;
                for (uint32_t b = 0; b < 16; ++b) cur_vb_stride[b] = 0u;
                break;
            case SmSecCmd::BUILD_AS:
            case SmSecCmd::BUILD_AS_IND:
            case SmSecCmd::TRACE_RAYS:
            case SmSecCmd::TRACE_RAYS_IND:
            case SmSecCmd::TRACE_RAYS_IND2:
            case SmSecCmd::BUILD_MICROMAP:
                meta.uses_bda_pipe = true;
                break;
            case SmSecCmd::DRAW: {
                uint64_t max_el = (uint64_t)c.u[2] + (uint64_t)c.u[0] + (uint64_t)c.u[3] + (uint64_t)c.u[1];
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        if (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE) {
                            meta.slices.push_back({cur_vb[b], cur_vb_off[b], cur_vb_size[b], true});
                        } else if (has_dyn_vtx_in) {
                            meta.slices.push_back({cur_vb[b], cur_vb_off[b], 0ull, false});
                        } else {
                            pending_draw.push_back({cur_pipe, b, cur_vb[b], cur_vb_off[b], cur_vb_stride[b], max_el});
                        }
                    }
                }
                break;
            }
            case SmSecCmd::DRAW_IDX: {
                if (cur_ib) {
                    VkDeviceSize ib_es = (cur_ib_type == VK_INDEX_TYPE_UINT16) ? 2ull :
                                         (cur_ib_type == 1000265000u /* VK_INDEX_TYPE_UINT8_EXT */) ? 1ull : 4ull;
                    VkDeviceSize ib_sz = ((uint64_t)c.u[2] + (uint64_t)c.u[0]) * ib_es;
                    meta.slices.push_back({cur_ib, cur_ib_off, std::max<VkDeviceSize>(4096ull, ib_sz), true});
                }
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        if (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE) {
                            meta.slices.push_back({cur_vb[b], cur_vb_off[b], cur_vb_size[b], true});
                        } else {
                            pending_didx.push_back({cur_pipe, b, cur_vb[b], cur_vb_off[b], cur_vb_stride[b],
                                                    cur_ib, cur_ib_off, cur_ib_type,
                                                    c.u[0], c.u[1], c.u[2], c.i[0], c.u[3], has_dyn_vtx_in});
                        }
                    }
                }
                break;
            }
            case SmSecCmd::DRAW_IND:
            case SmSecCmd::DRAW_IDX_IND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(16u, c.u[1]), true});
                if (cur_ib) meta.slices.push_back({cur_ib, cur_ib_off, 0ull, false});
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        bool has_sz = (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE);
                        meta.slices.push_back({cur_vb[b], cur_vb_off[b], has_sz ? cur_vb_size[b] : 0ull, has_sz});
                    }
                }
                break;
            case SmSecCmd::DRAW_IND_CNT:
            case SmSecCmd::DRAW_IDX_IND_CNT:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(16u, c.u[1]), true});
                if (c.h[1]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[1], c.off[1], 4ull, true});
                if (cur_ib) meta.slices.push_back({cur_ib, cur_ib_off, 0ull, false});
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        bool has_sz = (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE);
                        meta.slices.push_back({cur_vb[b], cur_vb_off[b], has_sz ? cur_vb_size[b] : 0ull, has_sz});
                    }
                }
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(12u, c.u[1]), true});
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(12u, c.u[1]), true});
                if (c.h[1]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[1], c.off[1], 4ull, true});
                break;
            case SmSecCmd::BEGIN_COND_REND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], 4ull, true});
                break;
            case SmSecCmd::DISPATCH_IND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], 16ull, true});
                break;
            case SmSecCmd::BIND_VB: {
                uint32_t first = c.u[0], cnt = c.u[1];
                if (cnt && c.blob.size() >= cnt * 16u) {
                    const uint64_t* bs = reinterpret_cast<const uint64_t*>(c.blob.data());
                    const VkDeviceSize* os = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + cnt * 8u);
                    for (uint32_t k = 0; k < cnt && (first + k) < 16u; ++k) {
                        cur_vb[first + k] = (VkBuffer)(uintptr_t)bs[k];
                        cur_vb_off[first + k] = os[k];
                        cur_vb_size[first + k] = 0ull;
                        if (bs[k]) cur_vb_mask |= (1u << (first + k));
                        else cur_vb_mask &= ~(1u << (first + k));
                    }
                }
                break;
            }
            case SmSecCmd::BIND_VB2_STRIDE: {
                uint32_t first = c.u[0], cnt = c.u[1];
                bool has_st = (c.u[2] != 0u || (c.u[2] == 0u && c.u[3] == 0u));
                bool has_sz = (c.u[3] != 0u);
                size_t off = 0u;
                if (has_st && cnt && c.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                    const VkDeviceSize* st = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + off);
                    for (uint32_t k = 0; k < cnt && (first + k) < 16u; ++k) cur_vb_stride[first + k] = st[k];
                    off += cnt * sizeof(VkDeviceSize);
                }
                if (has_sz && cnt && c.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                    const VkDeviceSize* sz = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + off);
                    for (uint32_t k = 0; k < cnt && (first + k) < 16u; ++k) cur_vb_size[first + k] = sz[k];
                }
                break;
            }
            case SmSecCmd::BIND_IB:
                cur_ib = (VkBuffer)(uintptr_t)c.h[0];
                cur_ib_off = c.off[0];
                cur_ib_type = c.u[0];
                break;
            case SmSecCmd::BIND_DS: {
                uint32_t cnt = c.u[2];
                if (cnt && c.blob.size() >= cnt * 8u) {
                    const uint64_t* sets = reinterpret_cast<const uint64_t*>(c.blob.data());
                    CallLogState::CbDsBind dsb;
                    dsb.sets.reserve(cnt);
                    for (uint32_t k = 0; k < cnt; ++k) dsb.sets.push_back((VkDescriptorSet)(uintptr_t)sets[k]);
                    dsb.dyn_offs = c.dyn_offs;
                    meta.ds_binds.push_back(std::move(dsb));
                }
                break;
            }
            case SmSecCmd::PUSH_DESC: {
                uint32_t wc = c.u[2];
                if (wc && c.blob.size() >= wc * sizeof(VkWriteDescriptorSet)) {
                    const auto* ws = reinterpret_cast<const VkWriteDescriptorSet*>(c.blob.data());
                    size_t off = wc * sizeof(VkWriteDescriptorSet);
                    for (uint32_t k = 0; k < wc; ++k) {
                        uint32_t dc = ws[k].descriptorCount;
                        if (ws[k].pImageInfo && off + dc * sizeof(VkDescriptorImageInfo) <= c.blob.size()) {
                            const auto* ii = reinterpret_cast<const VkDescriptorImageInfo*>(c.blob.data() + off);
                            for (uint32_t j = 0; j < dc; ++j) if (ii[j].imageView) meta.iv_binds.push_back(ii[j].imageView);
                            off += dc * sizeof(VkDescriptorImageInfo);
                        } else if (ws[k].pBufferInfo && off + dc * sizeof(VkDescriptorBufferInfo) <= c.blob.size()) {
                            const auto* bi = reinterpret_cast<const VkDescriptorBufferInfo*>(c.blob.data() + off);
                            for (uint32_t j = 0; j < dc; ++j) {
                                if (bi[j].buffer) meta.slices.push_back({bi[j].buffer, bi[j].offset, bi[j].range, bi[j].range != VK_WHOLE_SIZE});
                            }
                            off += dc * sizeof(VkDescriptorBufferInfo);
                        } else if (ws[k].pTexelBufferView && off + dc * sizeof(VkBufferView) <= c.blob.size()) {
                            const auto* bvs = reinterpret_cast<const VkBufferView*>(c.blob.data() + off);
                            for (uint32_t j = 0; j < dc; ++j) if (bvs[j]) meta.bv_binds.push_back(bvs[j]);
                            off += dc * sizeof(VkBufferView);
                        } else if (ws[k].pNext == (const void*)(uintptr_t)1u && off + dc * sizeof(uint64_t) <= c.blob.size()) {
                            off += dc * sizeof(uint64_t);
                        }
                    }
                }
                break;
            }
            case SmSecCmd::COPY_IMG:
            case SmSecCmd::COPY_IMG_TO_BUF:
            case SmSecCmd::BLIT_IMG:
            case SmSecCmd::RESOLVE_IMG:
                if (c.h[0]) meta.img_binds.push_back((VkImage)(uintptr_t)c.h[0]);
                break;
            case SmSecCmd::COPY_BUF: {
                uint32_t rc = c.u[0];
                if (c.h[0] && rc && c.blob.size() >= rc * sizeof(VkBufferCopy)) {
                    const auto* rgs = reinterpret_cast<const VkBufferCopy*>(c.blob.data());
                    for (uint32_t k = 0; k < rc; ++k) {
                        if (rgs[k].size > 0) meta.copy_buf_slices.push_back({(VkBuffer)(uintptr_t)c.h[0], rgs[k].srcOffset, rgs[k].size, true});
                    }
                }
                break;
            }
            case SmSecCmd::COPY_BUF_TO_IMG: {
                uint32_t rc = c.u[1];
                if (c.h[0] && c.h[1] && rc && c.blob.size() >= rc * sizeof(VkBufferImageCopy)) {
                    const auto* rgs = reinterpret_cast<const VkBufferImageCopy*>(c.blob.data());
                    for (uint32_t k = 0; k < rc; ++k) {
                        meta.copy_img_slices.push_back({(VkBuffer)(uintptr_t)c.h[0], (VkImage)(uintptr_t)c.h[1], rgs[k]});
                    }
                }
                break;
            }
            default: break;
        }
    }
    // Pre-hash CB blob OUTSIDE g_cl.mtx on the game's parallel command-recording worker threads!
    meta.pre_hash = hash128(bin.data(), bin.size());
    meta.has_pre_hash = true;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (need_legacy_meta) {
        for (VkPipeline p : bound_pipes) {
            if (g_cl.bda_pipes.count(p)) { meta.uses_bda_pipe = true; break; }
        }
        for (const auto& pd : pending_draw) {
            VkDeviceSize stride = pd.vb_stride;
            auto pit = g_cl.pipe_vtx_info.find(pd.pipe);
            if (pit != g_cl.pipe_vtx_info.end() && pd.binding < 16u && pit->second.strides[pd.binding] > stride) {
                stride = pit->second.strides[pd.binding];
            }
            if (stride == 0 && pit == g_cl.pipe_vtx_info.end()) {
                meta.slices.push_back({pd.vb, pd.vb_off, 0ull, false});
            } else {
                VkDeviceSize bsz = std::max<VkDeviceSize>(4096ull, pd.max_el * std::max<VkDeviceSize>(stride, 256ull));
                meta.slices.push_back({pd.vb, pd.vb_off, bsz, true});
            }
        }
        for (const auto& pd : pending_didx) {
            if (pd.dyn_vtx_in) {
                meta.slices.push_back({pd.vb, pd.vb_off, 0ull, false});
                continue;
            }
            auto pit = g_cl.pipe_vtx_info.find(pd.pipe);
            if (pit == g_cl.pipe_vtx_info.end() || pd.binding >= 16u) {
                // Unknown pipeline vertex rate (e.g. secondary CB): fail-closed to full bound VB.
                meta.slices.push_back({pd.vb, pd.vb_off, 0ull, false});
                continue;
            }
            VkDeviceSize stride = pd.vb_stride;
            if (stride == 0 && pit->second.strides[pd.binding] > 0) stride = pit->second.strides[pd.binding];
            bool is_inst = (pit->second.inst_mask & (1u << pd.binding)) != 0u;
            if (is_inst) {
                VkDeviceSize es = std::max<VkDeviceSize>(stride, 256ull);
                VkDeviceSize sz = std::max<VkDeviceSize>(4096ull, ((uint64_t)pd.first_inst + (uint64_t)pd.inst_cnt) * es);
                meta.slices.push_back({pd.vb, pd.vb_off, sz, true});
            } else {
                meta.draw_idx_vbs.push_back({pd.vb, pd.vb_off, stride, pd.ib, pd.ib_off, pd.ib_type,
                                             pd.idx_cnt, pd.first_idx, pd.vtx_off});
            }
        }
    }
    auto& dst_bin = g_cl.cb_blobs[cb_key];
    dst_bin.resize(bin.size());
    if (!bin.empty()) std::memcpy(dst_bin.data(), bin.data(), bin.size());
    g_cl.cb_meta[cb_key] = std::move(meta);
}

void sm_calllog_on_reset_cb(void* cb_key) {
    if (!g_sm_calllog_enabled || !cb_key) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.cb_blobs.erase(cb_key);
    g_cl.cb_meta.erase(cb_key);
}

void sm_calllog_on_begin_rendering(void* cb_key, const VkRenderingInfo* ri) {
    if (!g_sm_calllog_enabled || !ri) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    if (g_cl.in_rp_block && g_cl.rp_owner != cb_key) return;
    g_cl.in_rp_block = true;
    g_cl.rp_owner = cb_key;
    g_cl.active_rp_buf.clear();
    append_u8(g_cl.active_rp_buf, SMCL_OP_BEGIN_RENDERING);
    append_u32(g_cl.active_rp_buf, ri->renderArea.extent.width);
    append_u32(g_cl.active_rp_buf, ri->renderArea.extent.height);
    append_u32(g_cl.active_rp_buf, ri->colorAttachmentCount);
}

void sm_calllog_on_end_rendering(void* cb_key) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.in_rp_block || g_cl.rp_owner != cb_key) return;
    append_u8(g_cl.active_rp_buf, SMCL_OP_END_RENDERING);
    Hash128 h = hash128(g_cl.active_rp_buf.data(), g_cl.active_rp_buf.size());
    uint64_t bh = h.h0 ^ h.h1;
    if (g_cl.prev_frame_rp_hashes.count(bh)) {
        append_u8(g_cl.cur_stream, SMCL_OP_REPEAT_RP_BLOCK);
        append_u64(g_cl.cur_stream, bh);
        append_u32(g_cl.cur_stream, (uint32_t)g_cl.active_rp_buf.size());
        g_cl.frame_rp_repeats++;
    } else {
        append_bytes(g_cl.cur_stream, g_cl.active_rp_buf.data(), g_cl.active_rp_buf.size());
    }
    g_cl.cur_rp_blocks.push_back({bh});
    g_cl.active_rp_buf.clear();
    g_cl.in_rp_block = false;
    g_cl.rp_owner = nullptr;
}

void sm_calllog_on_bind_pipe(void* cb_key, VkPipelineBindPoint bp, VkPipeline pipe) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, SMCL_OP_BIND_PIPE);
    append_u8(s, (uint8_t)bp);
    append_u64(s, (uint64_t)(uintptr_t)pipe);
}

void sm_calllog_on_draw(void* cb_key, uint8_t op, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e, uint64_t ind_buf, uint64_t ind_off) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, op);
    append_u32(s, a); append_u32(s, b); append_u32(s, c); append_i32(s, d); append_u32(s, e);
    if (op == SMCL_OP_DRAW_IND || op == SMCL_OP_DRAW_IDX_IND) {
        append_u64(s, ind_buf);
        append_u64(s, ind_off);
    }
    g_cl.frame_draws++;
}

void sm_calllog_on_dispatch(void* cb_key, uint32_t gx, uint32_t gy, uint32_t gz, uint64_t ind_buf, uint64_t ind_off) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    if (ind_buf) {
        append_u8(s, SMCL_OP_DISPATCH_IND);
        append_u64(s, ind_buf);
        append_u64(s, ind_off);
    } else {
        append_u8(s, SMCL_OP_DISPATCH);
        append_u32(s, gx); append_u32(s, gy); append_u32(s, gz);
    }
    g_cl.frame_dispatches++;
}

// Restored from e758f8a (SmCallLog v3.0): exact CB touched-range batch slice collector.
// Scans ONLY slabs tracked in SlabTrackMode::TOUCHED_RANGE (never double-scanning UFFD/WW slabs),
// feeding merged byte ranges into scan_mapped_ranges_locked() (async DirtyArena + MOVNTDQA + FastCDC).
static void harvest_touched_range_locked(void* const* cb_keys, uint32_t cb_cnt, std::vector<uint8_t>& sink) {
    if (g_cl.touched_slabs_active == 0u) return;
    struct timespec dp_t0{};
    if (__builtin_expect(g_cl.profile_dirty, 0)) clock_gettime(CLOCK_MONOTONIC, &dp_t0);
    const uint64_t bytes_before = g_cl.touched_scan_bytes;
    auto dp_finish = [&]() {
        if (__builtin_expect(g_cl.profile_dirty, 0)) {
            struct timespec dp_t1{};
            clock_gettime(CLOCK_MONOTONIC, &dp_t1);
            g_cl.dp_touched_ns += (uint64_t)(dp_t1.tv_sec - dp_t0.tv_sec) * 1000000000ull +
                                  (uint64_t)(dp_t1.tv_nsec - dp_t0.tv_nsec);
            g_cl.dp_touched_bytes += (g_cl.touched_scan_bytes - bytes_before);
        }
    };

    // Fail-closed: if caller has no CB list (e.g. calllog.req start, forced drain, or unit test),
    // flush all TOUCHED_RANGE slabs completely so zero bytes can ever be missed.
    if (!cb_keys || cb_cnt == 0u) {
        for (auto& kv : g_cl.mapped) {
            if (kv.second.track_mode == SlabTrackMode::TOUCHED_RANGE && kv.second.host_ptr && kv.second.size > 0) {
                std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)kv.second.size}};
                scan_mapped_ranges_locked(kv.first, kv.second, full, sink);
                g_cl.touched_scan_bytes += kv.second.size;
            }
        }
        dp_finish();
        return;
    }

    g_cl.touched_submits++;
    std::unordered_map<VkDeviceMemory, std::vector<std::pair<size_t, size_t>>> per_mem;
    auto add_buf_range = [&](VkBuffer buf, VkDeviceSize boff, VkDeviceSize bsz, bool bounded) {
        auto bit = g_cl.buf_bindings.find(buf);
        if (bit == g_cl.buf_bindings.end()) return;
        const auto& bb = bit->second;
        auto mpit = g_cl.mapped.find(bb.mem);
        if (mpit == g_cl.mapped.end() || !mpit->second.host_ptr ||
            mpit->second.track_mode != SlabTrackMode::TOUCHED_RANGE) return;
        const auto& r = mpit->second;
        VkDeviceSize abs_lo = bb.off + boff;
        VkDeviceSize abs_hi = (bounded && bsz != VK_WHOLE_SIZE)
            ? std::min<VkDeviceSize>(bb.off + bb.size, abs_lo + bsz)
            : (bb.off + bb.size);
        if (abs_hi <= r.offset || abs_lo >= r.offset + r.size) return;
        size_t lo = (abs_lo > r.offset) ? (size_t)(abs_lo - r.offset) : 0u;
        size_t hi = (size_t)std::min<VkDeviceSize>(abs_hi - r.offset, r.size);
        if (lo < hi) per_mem[bb.mem].push_back({lo, hi});
    };
    auto add_img_range = [&](VkImage img) {
        auto iit = g_cl.img_bindings.find(img);
        if (iit == g_cl.img_bindings.end()) return;
        const auto& ib = iit->second;
        auto mpit = g_cl.mapped.find(ib.mem);
        if (mpit == g_cl.mapped.end() || !mpit->second.host_ptr ||
            mpit->second.track_mode != SlabTrackMode::TOUCHED_RANGE) return;
        const auto& r = mpit->second;
        VkDeviceSize abs_lo = ib.off, abs_hi = ib.off + ib.size;
        if (abs_hi <= r.offset || abs_lo >= r.offset + r.size) return;
        size_t lo = (abs_lo > r.offset) ? (size_t)(abs_lo - r.offset) : 0u;
        size_t hi = (size_t)std::min<VkDeviceSize>(abs_hi - r.offset, r.size);
        if (lo < hi) per_mem[ib.mem].push_back({lo, hi});
    };
    auto add_iv_range = [&](VkImageView iv) {
        auto vit = g_cl.iview_imgs.find(iv);
        if (vit != g_cl.iview_imgs.end() && vit->second) add_img_range(vit->second);
    };

    bool any_bda_pipe = false;
    bool any_missing_meta = false;
    std::unordered_set<VkDescriptorSet> scanned_static_ds;
    std::vector<uint8_t> ib_scratch;

    for (uint32_t i = 0; i < cb_cnt; ++i) {
        auto mit = g_cl.cb_meta.find(cb_keys[i]);
        if (mit == g_cl.cb_meta.end()) {
            any_missing_meta = true;
            continue;
        }
        const auto& m = mit->second;
        // 1. Exact submit-time staging copy slices (exact VkFormat byte size!)
        for (const auto& cs : m.copy_buf_slices) {
            add_buf_range(cs.buf, cs.off, cs.size, true);
        }
        for (const auto& ci : m.copy_img_slices) {
            auto fit = g_cl.img_formats.find(ci.dst);
            VkFormat fmt = (fit != g_cl.img_formats.end()) ? fit->second : VK_FORMAT_UNDEFINED;
            uint32_t rw = ci.reg.bufferRowLength ? ci.reg.bufferRowLength : ci.reg.imageExtent.width;
            uint32_t rh = ci.reg.bufferImageHeight ? ci.reg.bufferImageHeight : ci.reg.imageExtent.height;
            uint32_t layers = ci.reg.imageSubresource.layerCount;
            bool exact_ok = (fit != g_cl.img_formats.end());
            if (layers == VK_REMAINING_ARRAY_LAYERS) {
                auto iit = g_cl.img_infos.find(ci.dst);
                if (iit != g_cl.img_infos.end() && iit->second.layers > ci.reg.imageSubresource.baseArrayLayer) {
                    layers = iit->second.layers - ci.reg.imageSubresource.baseArrayLayer;
                } else {
                    exact_ok = false;
                }
            }
            if (exact_ok) {
                VkDeviceSize exact_sz = cl_vk_format_copy_bytes(fmt, rw, rh, ci.reg.imageExtent.depth, layers);
                add_buf_range(ci.src, ci.reg.bufferOffset, exact_sz, true);
            } else {
                add_buf_range(ci.src, ci.reg.bufferOffset, 0ull, false);
            }
        }
        for (VkImage im : m.img_binds) add_img_range(im);

        // 2. Exact GPU-work bound buffer / descriptor / HOST_VISIBLE image / texel-buffer slices
        if (m.has_gpu_work) {
            for (const auto& sl : m.slices) add_buf_range(sl.buf, sl.off, sl.size, sl.bounded);
            for (const auto& dv : m.draw_idx_vbs) {
                auto vbit = g_cl.buf_bindings.find(dv.vb);
                if (vbit == g_cl.buf_bindings.end()) continue;
                auto vmp = g_cl.mapped.find(vbit->second.mem);
                if (vmp == g_cl.mapped.end() || vmp->second.track_mode != SlabTrackMode::TOUCHED_RANGE) continue;
                bool bounded_ok = false;
                if (dv.ib && dv.idx_cnt > 0 && dv.idx_cnt <= 262144u && dv.vb_stride > 0 &&
                    (dv.ib_type == VK_INDEX_TYPE_UINT16 || dv.ib_type == VK_INDEX_TYPE_UINT32 || dv.ib_type == 1000265000u)) {
                    auto ibit = g_cl.buf_bindings.find(dv.ib);
                    if (ibit != g_cl.buf_bindings.end()) {
                        auto imp = g_cl.mapped.find(ibit->second.mem);
                        if (imp != g_cl.mapped.end() && imp->second.host_ptr) {
                            VkDeviceSize es = (dv.ib_type == VK_INDEX_TYPE_UINT16) ? 2ull :
                                              (dv.ib_type == 1000265000u) ? 1ull : 4ull;
                            VkDeviceSize ib_abs = ibit->second.off + dv.ib_off + (uint64_t)dv.first_idx * es;
                            VkDeviceSize ib_bytes = (uint64_t)dv.idx_cnt * es;
                            if (ib_abs >= imp->second.offset && ib_abs + ib_bytes <= imp->second.offset + imp->second.size) {
                                const uint8_t* raw_ip = imp->second.host_ptr + (ib_abs - imp->second.offset);
                                ib_scratch.resize((size_t)ib_bytes);
                                cl_snapshot_copy(ib_scratch.data(), raw_ip, (size_t)ib_bytes, imp->second.is_device_local);
                                const uint8_t* ip = ib_scratch.data();
                                uint32_t mn = 0xFFFFFFFFu, mx = 0u;
                                if (es == 1ull) {
                                    for (uint32_t k = 0; k < dv.idx_cnt; ++k) {
                                        uint32_t v = ip[k];
                                        if (v == 0xFFu) continue;
                                        if (v < mn) mn = v;
                                        if (v > mx) mx = v;
                                    }
                                } else if (es == 2ull) {
                                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ip);
                                    for (uint32_t k = 0; k < dv.idx_cnt; ++k) {
                                        uint32_t v = p16[k];
                                        if (v == 0xFFFFu) continue;
                                        if (v < mn) mn = v;
                                        if (v > mx) mx = v;
                                    }
                                } else {
                                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ip);
                                    for (uint32_t k = 0; k < dv.idx_cnt; ++k) {
                                        uint32_t v = p32[k];
                                        if (v == 0xFFFFFFFFu) continue;
                                        if (v < mn) mn = v;
                                        if (v > mx) mx = v;
                                    }
                                }
                                if (mn <= mx) {
                                    int64_t v0 = std::max<int64_t>(0, (int64_t)mn + (int64_t)dv.vtx_off);
                                    int64_t v1 = std::max<int64_t>(v0 + 1, (int64_t)mx + (int64_t)dv.vtx_off + 1);
                                    add_buf_range(dv.vb, dv.vb_off + (VkDeviceSize)v0 * dv.vb_stride,
                                                  (VkDeviceSize)(v1 - v0) * dv.vb_stride, true);
                                    bounded_ok = true;
                                }
                            }
                        }
                    }
                }
                if (!bounded_ok) add_buf_range(dv.vb, dv.vb_off, 0ull, false);
            }
            for (VkImageView iv : m.iv_binds) add_iv_range(iv);
            for (VkBufferView bv : m.bv_binds) {
                auto bvit = g_cl.bview_slices.find(bv);
                if (bvit != g_cl.bview_slices.end() && bvit->second.buf)
                    add_buf_range(bvit->second.buf, bvit->second.off, bvit->second.range, bvit->second.range != VK_WHOLE_SIZE);
            }
            for (const auto& db : m.ds_binds) {
                size_t dyn_i = 0;
                const bool has_dyn = !db.dyn_offs.empty();
                for (VkDescriptorSet ds : db.sets) {
                    if (!ds) continue;
                    if (!has_dyn && !scanned_static_ds.insert(ds).second) continue;
                    auto dit = g_cl.ds_bufs.find(ds);
                    if (dit != g_cl.ds_bufs.end()) {
                        if (has_dyn) {
                            std::vector<std::pair<uint64_t, CallLogState::DsBufEntry>> sorted_ds(dit->second.begin(), dit->second.end());
                            std::sort(sorted_ds.begin(), sorted_ds.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
                            for (const auto& kv : sorted_ds) {
                                const auto& e = kv.second;
                                VkDeviceSize off = e.off;
                                if (e.is_dyn && dyn_i < db.dyn_offs.size()) off += db.dyn_offs[dyn_i++];
                                if (e.buf) add_buf_range(e.buf, off, e.range, e.range != VK_WHOLE_SIZE);
                            }
                        } else {
                            for (const auto& kv : dit->second) {
                                const auto& e = kv.second;
                                if (e.buf) add_buf_range(e.buf, e.off, e.range, e.range != VK_WHOLE_SIZE);
                            }
                        }
                    }
                    if (!g_cl.ds_imgs.empty()) {
                        auto iit = g_cl.ds_imgs.find(ds);
                        if (iit != g_cl.ds_imgs.end()) {
                            for (const auto& kv : iit->second) add_iv_range(kv.second);
                        }
                    }
                }
            }
            if (m.uses_bda_pipe) any_bda_pipe = true;
        }
    }

    if (any_missing_meta) {
        // Fail-closed: if any submitted CB was not found in cb_meta, scan all TOUCHED_RANGE slabs.
        for (auto& kv : g_cl.mapped) {
            if (kv.second.track_mode == SlabTrackMode::TOUCHED_RANGE && kv.second.host_ptr && kv.second.size > 0) {
                per_mem[kv.first].push_back({0u, (size_t)kv.second.size});
            }
        }
    } else if (any_bda_pipe) {
        activate_real_bda_locked();
        for (const auto& kv : g_cl.mem_bda_ranges) {
            auto mpit = g_cl.mapped.find(kv.first);
            if (mpit == g_cl.mapped.end() || !mpit->second.host_ptr ||
                mpit->second.track_mode != SlabTrackMode::TOUCHED_RANGE) continue;
            const auto& r = mpit->second;
            for (const auto& rg : kv.second) {
                if (rg.second <= r.offset || rg.first >= r.offset + r.size) continue;
                size_t lo = (rg.first > r.offset) ? (size_t)(rg.first - r.offset) : 0u;
                size_t hi = (size_t)std::min<VkDeviceSize>(rg.second - r.offset, r.size);
                if (lo < hi) per_mem[kv.first].push_back({lo, hi});
            }
        }
    }

    for (auto& kv : per_mem) {
        auto mpit = g_cl.mapped.find(kv.first);
        if (mpit == g_cl.mapped.end()) continue;
        auto& rgs = kv.second;
        std::sort(rgs.begin(), rgs.end());
        std::vector<std::pair<size_t, size_t>> merged;
        merged.reserve(rgs.size());
        for (const auto& rg : rgs) {
            if (merged.empty() || rg.first > merged.back().second) merged.push_back(rg);
            else if (rg.second > merged.back().second) merged.back().second = rg.second;
        }
        for (const auto& rg : merged) g_cl.touched_scan_bytes += (rg.second - rg.first);
        scan_mapped_ranges_locked(kv.first, mpit->second, merged, sink);
    }
    dp_finish();
}

static void harvest_dirty_locked(void* const* cb_keys = nullptr, uint32_t cb_cnt = 0) {
    if (!g_cl.recording) {
        if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
            harvest_all_hw_dirty_locked(g_cl.init_stream);
            harvest_touched_range_locked(cb_keys, cb_cnt, g_cl.init_stream);
            mirror_gpu_buf_writes_locked(cb_keys, cb_cnt, g_cl.init_stream);
            g_cl.init_dirty = true;
        }
        return;
    }
    uint64_t st0 = cl_now_us();
    bool any_memcmp_slab = false;
    if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
        harvest_all_hw_dirty_locked(g_cl.cur_stream);
        harvest_touched_range_locked(cb_keys, cb_cnt, g_cl.cur_stream);
        for (const auto& kv : g_cl.mapped) {
            if (kv.second.track_mode == SlabTrackMode::MEMCMP) { any_memcmp_slab = true; break; }
        }
    } else {
        any_memcmp_slab = true;
    }
    if (any_memcmp_slab) {
        for (auto& kv : g_cl.mapped) {
            if (kv.second.track_mode == SlabTrackMode::MEMCMP) {
                struct timespec ts0{}, ts1{};
                if (__builtin_expect(g_cl.profile_dirty, 0)) clock_gettime(CLOCK_MONOTONIC, &ts0);
                std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)kv.second.size}};
                scan_mapped_ranges_locked(kv.first, kv.second, full, g_cl.cur_stream);
                if (__builtin_expect(g_cl.profile_dirty, 0)) {
                    clock_gettime(CLOCK_MONOTONIC, &ts1);
                    g_cl.dp_memcmp_ns += (uint64_t)(ts1.tv_sec - ts0.tv_sec)*1000000000ull + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
                    g_cl.dp_memcmp_bytes += (uint64_t)kv.second.size;
                }
            }
        }
    }
    mirror_gpu_buf_writes_locked(cb_keys, cb_cnt, g_cl.cur_stream);
    g_cl.frame_scan_us += (cl_now_us() - st0);
}

static void emit_cbs_locked(void* const* cb_keys, uint32_t count) {
    flush_ds_pending_locked();
    if (!cb_keys || count == 0) return;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
            g_cl.init_dirty = true;
            for (uint32_t i = 0; i < count; ++i) {
                auto it = g_cl.cb_blobs.find(cb_keys[i]);
                if (it == g_cl.cb_blobs.end() || it->second.empty()) continue;
                const auto& blob = it->second;
                Hash128 h = store_pool_blob_locked(blob.data(), blob.size(), "cb");
                append_u8(g_cl.init_stream, SMCL_OP_SUBMIT_CB_POOL);
                append_u64(g_cl.init_stream, h.h0);
                append_u64(g_cl.init_stream, h.h1);
                append_u32(g_cl.init_stream, (uint32_t)blob.size());
            }
        }
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        auto mit = g_cl.cb_meta.find(cb_keys[i]);
        if (mit != g_cl.cb_meta.end()) {
            g_cl.frame_draws += mit->second.draw_cnt;
            g_cl.frame_dispatches += mit->second.dispatch_cnt;
        }
        auto it = g_cl.cb_blobs.find(cb_keys[i]);
        if (it == g_cl.cb_blobs.end() || it->second.empty()) continue;
        const auto& blob = it->second;
        Hash128 h = store_pool_blob_locked(blob.data(), blob.size(), "cb");
        append_u8(g_cl.cur_stream, SMCL_OP_SUBMIT_CB_POOL);
        append_u64(g_cl.cur_stream, h.h0);
        append_u64(g_cl.cur_stream, h.h1);
        append_u32(g_cl.cur_stream, (uint32_t)blob.size());
    }
}

bool sm_calllog_snapshot_cb_ref(void* cb_key, SmClCbRef& out_ref) {
    if (!g_sm_calllog_enabled || !cb_key) return false;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto it = g_cl.cb_blobs.find(cb_key);
    if (it == g_cl.cb_blobs.end() || it->second.empty()) return false;
    const auto& blob = it->second;
    auto mit = g_cl.cb_meta.find(cb_key);
    Hash128 h = (mit != g_cl.cb_meta.end() && mit->second.has_pre_hash)
        ? store_pool_blob_prehashed(blob.data(), blob.size(), "cb", mit->second.pre_hash)
        : store_pool_blob_locked(blob.data(), blob.size(), "cb");
    out_ref.h0 = h.h0;
    out_ref.h1 = h.h1;
    out_ref.raw_len = (uint32_t)blob.size();
    out_ref.draws = 0;
    out_ref.dispatches = 0;
    if (mit != g_cl.cb_meta.end()) {
        out_ref.draws = mit->second.draw_cnt;
        out_ref.dispatches = mit->second.dispatch_cnt;
    }
    return true;
}

void sm_calllog_emit_cb_refs(const SmClCbRef* refs, uint32_t count) {
    if (!g_sm_calllog_enabled || !refs || count == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    flush_ds_pending_locked();
    if (!g_cl.recording) {
        if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
            g_cl.init_dirty = true;
            for (uint32_t i = 0; i < count; ++i) {
                append_u8(g_cl.init_stream, SMCL_OP_SUBMIT_CB_POOL);
                append_u64(g_cl.init_stream, refs[i].h0);
                append_u64(g_cl.init_stream, refs[i].h1);
                append_u32(g_cl.init_stream, refs[i].raw_len);
            }
        }
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        g_cl.frame_draws += refs[i].draws;
        g_cl.frame_dispatches += refs[i].dispatches;
        append_u8(g_cl.cur_stream, SMCL_OP_SUBMIT_CB_POOL);
        append_u64(g_cl.cur_stream, refs[i].h0);
        append_u64(g_cl.cur_stream, refs[i].h1);
        append_u32(g_cl.cur_stream, refs[i].raw_len);
    }
}

void sm_calllog_on_create_semaphore(VkSemaphore sem, uint8_t sem_type, uint64_t initial_val) {
    if (!g_sm_calllog_enabled || !sem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_SEMAPHORE);
    append_u64(dst, (uint64_t)(uintptr_t)sem);
    append_u8(dst, sem_type);
    append_u64(dst, initial_val);
}

void sm_calllog_on_host_signal_sem(VkSemaphore sem, uint64_t value) {
    if (!g_sm_calllog_enabled || !sem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_HOST_SIGNAL_SEM);
    append_u64(dst, (uint64_t)(uintptr_t)sem);
    append_u64(dst, value);
}

static std::atomic<uint64_t> g_next_submit_id{1ull};

void sm_calllog_on_register_queue(uint64_t queue_id, uint32_t family, uint32_t index,
                                  uint32_t create_flags, uint32_t qfam_flags, uint8_t compat_slot) {
    if (!g_sm_calllog_enabled || queue_id == 0ull) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = g_cl.init_stream;
    g_cl.init_dirty = true;
    append_u8(dst, SMCL_OP_REGISTER_QUEUE);
    append_u64(dst, queue_id);
    append_u32(dst, family);
    append_u32(dst, index);
    append_u32(dst, create_flags);
    append_u32(dst, qfam_flags);
    append_u8(dst, compat_slot);
}

uint64_t sm_calllog_emit_submit_mq_v2(uint64_t queue_id, uint8_t compat_slot, uint8_t flags,
                                      const SmClSemOpV2* waits, uint32_t wait_cnt,
                                      const SmClCbRef* cbs, uint32_t cb_cnt,
                                      const SmClSemOpV2* sigs, uint32_t sig_cnt) {
    if (!g_sm_calllog_enabled) return 0ull;
    if (wait_cnt == 0 && cb_cnt == 0 && sig_cnt == 0) return 0ull;
    const uint64_t submit_id = g_next_submit_id.fetch_add(1ull, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = nullptr;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return 0ull;
        g_cl.init_dirty = true;
        dst_p = &g_cl.init_stream;
    } else {
        dst_p = &g_cl.cur_stream;
        for (uint32_t i = 0; i < cb_cnt; ++i) {
            g_cl.frame_draws += cbs[i].draws;
            g_cl.frame_dispatches += cbs[i].dispatches;
        }
    }
    auto& dst = *dst_p;
    flush_ds_pending_locked();
    append_u8(dst, SMCL_OP_SUBMIT_MQ_V2);
    append_u64(dst, submit_id);
    append_u64(dst, queue_id);
    append_u8(dst, compat_slot);
    append_u8(dst, flags);
    append_u32(dst, wait_cnt);
    for (uint32_t i = 0; i < wait_cnt; ++i) {
        append_u64(dst, waits[i].sem_id);
        append_u64(dst, waits[i].value);
        append_u64(dst, waits[i].stage_mask);
        append_u8(dst, waits[i].is_timeline);
    }
    append_u32(dst, cb_cnt);
    for (uint32_t i = 0; i < cb_cnt; ++i) {
        append_u64(dst, cbs[i].h0);
        append_u64(dst, cbs[i].h1);
        append_u32(dst, cbs[i].raw_len);
    }
    append_u32(dst, sig_cnt);
    for (uint32_t i = 0; i < sig_cnt; ++i) {
        append_u64(dst, sigs[i].sem_id);
        append_u64(dst, sigs[i].value);
        append_u64(dst, sigs[i].stage_mask);
        append_u8(dst, sigs[i].is_timeline);
    }
    return submit_id;
}

void sm_calllog_emit_submit_commit(uint64_t submit_id, int32_t vk_result) {
    if (!g_sm_calllog_enabled || submit_id == 0ull) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_SUBMIT_COMMIT);
    append_u64(dst, submit_id);
    append_u32(dst, static_cast<uint32_t>(vk_result));
    if (vk_result != VK_SUCCESS) {
        g_cl.capture_errors.fetch_add(1u, std::memory_order_relaxed);
    }
}

void sm_calllog_on_host_wait_sync(uint8_t wait_kind, uint64_t obj_id, uint64_t value_or_count, int32_t vk_result) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_HOST_WAIT_SYNC);
    append_u8(dst, wait_kind);
    append_u64(dst, obj_id);
    append_u64(dst, value_or_count);
    append_u32(dst, static_cast<uint32_t>(vk_result));
}

void sm_calllog_on_acquire_sync(uint64_t swapchain_id, uint32_t img_idx, uint64_t sem_id, uint64_t fence_id, int32_t vk_result) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_ACQUIRE_SYNC);
    append_u64(dst, swapchain_id);
    append_u32(dst, img_idx);
    append_u64(dst, sem_id);
    append_u64(dst, fence_id);
    append_u32(dst, static_cast<uint32_t>(vk_result));
}

void sm_calllog_on_present_sync(uint64_t queue_id, uint64_t swapchain_id, uint32_t img_idx,
                                const uint64_t* wait_sems, uint32_t wait_cnt, int32_t vk_result) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_PRESENT_SYNC);
    append_u64(dst, queue_id);
    append_u64(dst, swapchain_id);
    append_u32(dst, img_idx);
    append_u32(dst, static_cast<uint32_t>(vk_result));
    const uint32_t n = wait_sems ? wait_cnt : 0u;
    append_u32(dst, n);
    for (uint32_t i = 0; i < n; ++i) append_u64(dst, wait_sems[i]);
}

void sm_calllog_emit_submit_mq(uint8_t queue_slot,
                               const SmClSemOp* waits, uint32_t wait_cnt,
                               const SmClCbRef* cbs, uint32_t cb_cnt,
                               const SmClSemOp* sigs, uint32_t sig_cnt) {
    if (!g_sm_calllog_enabled) return;
    if (wait_cnt == 0 && cb_cnt == 0 && sig_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = nullptr;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
        dst_p = &g_cl.init_stream;
    } else {
        dst_p = &g_cl.cur_stream;
        for (uint32_t i = 0; i < cb_cnt; ++i) {
            g_cl.frame_draws += cbs[i].draws;
            g_cl.frame_dispatches += cbs[i].dispatches;
        }
    }
    auto& dst = *dst_p;
    flush_ds_pending_locked();
    append_u8(dst, SMCL_OP_SUBMIT_MQ);
    append_u8(dst, queue_slot);
    append_u32(dst, wait_cnt);
    for (uint32_t i = 0; i < wait_cnt; ++i) {
        append_u64(dst, waits[i].sem_id);
        append_u64(dst, waits[i].value);
        append_u64(dst, waits[i].stage_mask);
    }
    append_u32(dst, cb_cnt);
    for (uint32_t i = 0; i < cb_cnt; ++i) {
        append_u64(dst, cbs[i].h0);
        append_u64(dst, cbs[i].h1);
        append_u32(dst, cbs[i].raw_len);
    }
    append_u32(dst, sig_cnt);
    for (uint32_t i = 0; i < sig_cnt; ++i) {
        append_u64(dst, sigs[i].sem_id);
        append_u64(dst, sigs[i].value);
        append_u64(dst, sigs[i].stage_mask);
    }
}

void sm_calllog_emit_bind_sparse_mq(uint8_t queue_slot,
                                    const SmClSemOp* waits, uint32_t wait_cnt,
                                    const SmClSemOp* sigs, uint32_t sig_cnt,
                                    uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
    if (!g_sm_calllog_enabled || !infos || bind_info_cnt == 0u) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t> sp_pkt;
    if (!serialize_bind_sparse_locked(sp_pkt, bind_info_cnt, infos) || sp_pkt.size() <= 1) return;
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_BIND_SPARSE_MQ);
    append_u8(dst, queue_slot);
    append_u32(dst, wait_cnt);
    for (uint32_t i = 0; i < wait_cnt; ++i) {
        append_u64(dst, waits[i].sem_id);
        append_u64(dst, waits[i].value);
    }
    append_u32(dst, sig_cnt);
    for (uint32_t i = 0; i < sig_cnt; ++i) {
        append_u64(dst, sigs[i].sem_id);
        append_u64(dst, sigs[i].value);
    }
    // Embed exact payload after the leading SMCL_OP_QUEUE_BIND_SPARSE opcode byte
    append_bytes(dst, sp_pkt.data() + 1, sp_pkt.size() - 1);
}

void sm_calllog_harvest_dirty(void* const* cb_keys, uint32_t cb_cnt) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    harvest_dirty_locked(cb_keys, cb_cnt);
}

void sm_calllog_on_submit(void* const* cb_keys, uint32_t count) {
    if (!g_sm_calllog_enabled || !cb_keys || count == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    harvest_dirty_locked(cb_keys, count);
    emit_cbs_locked(cb_keys, count);
}

void sm_calllog_on_present(uint64_t frame_id, VkImage present_img, uint32_t w, uint32_t h, VkFormat fmt,
                           uint64_t vclock_ns, uint64_t audio_sample_start, uint32_t audio_sample_count) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::string req = g_cl.dir + "/calllog.req";
    if (access(req.c_str(), F_OK) == 0) {
        FILE* rf = fopen(req.c_str(), "r");
        char buf[64]{};
        if (rf) { if (fgets(buf, sizeof(buf), rf)) {} fclose(rf); }
        unlink(req.c_str());
        if (strncmp(buf, "start", 5) == 0) {
            flush_ds_pending_locked();
            if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
                harvest_all_hw_dirty_locked(g_cl.init_stream);
                harvest_touched_range_locked(nullptr, 0u, g_cl.init_stream);
                g_cl.init_dirty = true;
            }
            g_cl.recording = true;
            g_cl.cur_stream.clear(); g_cl.cur_cuts.clear(); g_cl.cur_arena.clear(); g_cl.cur_rp_blocks.clear(); g_cl.prev_frame_rp_hashes.clear();
            fprintf(stderr, "[SmCallLog] Recording STARTED at frame %llu\n", (unsigned long long)frame_id);
        } else if (strncmp(buf, "stop", 4) == 0) {
            flush_ds_pending_locked();
            g_cl.recording = false;
            enqueue_init_flush_locked();
            drain_writer();
            if (g_cl.index_f) fflush(g_cl.index_f);
            fprintf(stderr, "[SmCallLog] Recording STOPPED at frame %llu (async queue drained)\n", (unsigned long long)frame_id);
        }
    }
    if (!g_cl.recording) return;
    uint64_t pt0 = cl_now_us();
    uint64_t scan_us = g_cl.frame_scan_us;
    if (__builtin_expect(g_cl.profile_dirty, 0)) {
        g_cl.dp_frames++;
        if ((g_cl.dp_frames % 120u) == 0u) {
            uint32_t nu=0, nw=0, nt=0, nm=0, nrb=0; double u_mb=0, w_mb=0, t_mb=0, m_mb=0, rb_mb=0;
            uint64_t cur_ww_f = 0, cur_ww_hot = 0;
            std::unordered_map<uint64_t, std::pair<uint32_t, double>> usage_hist;
            for (const auto& kv : g_cl.mapped) {
                double mb = (double)kv.second.size / 1048576.0;
                uint32_t u = 0;
                auto uit = g_cl.mem_usage.find(kv.first);
                if (uit != g_cl.mem_usage.end()) u = uit->second;
                uint64_t hk = ((uint64_t)kv.second.track_mode << 40) | ((uint64_t)kv.second.is_cached << 32) | (uint64_t)u;
                usage_hist[hk].first++;
                usage_hist[hk].second += mb;
                if (kv.second.track_mode == SlabTrackMode::UFFD_WP) { nu++; u_mb += mb; }
                else if (kv.second.track_mode == SlabTrackMode::WRITEWATCH) {
                    nw++; w_mb += mb;
                    cur_ww_hot += kv.second.ww_hot_pages.size();
                    if (kv.second.ww_slot >= 0) cur_ww_f += g_ww_slabs[kv.second.ww_slot].fault_hits.load(std::memory_order_relaxed);
                } else if (kv.second.track_mode == SlabTrackMode::TOUCHED_RANGE) {
                    nt++; t_mb += mb;
                } else if (kv.second.track_mode == SlabTrackMode::READBACK_SKIP) {
                    nrb++; rb_mb += mb;
                } else { nm++; m_mb += mb; }
            }
            uint64_t dfaults = (cur_ww_f >= g_cl.dp_prev_ww_faults) ? (cur_ww_f - g_cl.dp_prev_ww_faults) : cur_ww_f;
            g_cl.dp_prev_ww_faults = cur_ww_f;
            fprintf(stderr, "[SmCallLog-DirtyProf] f=%llu | UFFD(%u,%.0fMB): scan=%.2fms copy=%.2fms wb=%.2fms %.1fKB/f | WW(%u,%.0fMB,hot=%llu): mprot=%.2fms(%.0f/f) copy=%.2fms wb=%.2fms faults=%.0f/f %.1fKB/f | SKIP_RB(%u,%.0fMB) | TOUCHED(%u,%.0fMB): %.2fms %.1fKB/f | MEMCMP(%u,%.0fMB): %.2fms %.1fMB/f\n",
                    (unsigned long long)g_cl.dp_frames,
                    nu, u_mb, g_cl.dp_uffd_scan_ns/120e6, g_cl.dp_uffd_copy_ns/120e6, g_cl.dp_uffd_wb_ns/120e6, g_cl.dp_uffd_bytes/(120.0*1024.0),
                    nw, w_mb, (unsigned long long)cur_ww_hot, g_cl.dp_ww_mprot_ns/120e6, g_cl.dp_ww_mprot_calls/120.0, g_cl.dp_ww_copy_ns/120e6, g_cl.dp_ww_wb_ns/120e6, dfaults/120.0, g_cl.dp_ww_bytes/(120.0*1024.0),
                    nrb, rb_mb,
                    nt, t_mb, g_cl.dp_touched_ns/120e6, g_cl.dp_touched_bytes/(120.0*1024.0),
                    nm, m_mb, g_cl.dp_memcmp_ns/120e6, g_cl.dp_memcmp_bytes/(120.0*1048576.0));
            std::vector<std::pair<double, uint64_t>> top_u;
            for (const auto& uh : usage_hist) top_u.push_back({uh.second.second, uh.first});
            std::sort(top_u.begin(), top_u.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            fprintf(stderr, "[SmCallLog-SlabAudit] f=%llu:", (unsigned long long)g_cl.dp_frames);
            for (size_t ui = 0; ui < top_u.size() && ui < 6u; ++ui) {
                uint64_t hk = top_u[ui].second;
                auto cnt = usage_hist[hk].first;
                fprintf(stderr, " [m=%u c=%u u=0x%x: %u/%.0fMB]",
                        (unsigned)(hk >> 40), (unsigned)((hk >> 32) & 1u), (unsigned)(hk & 0xFFFFFFFFu), cnt, top_u[ui].first);
            }
            fprintf(stderr, "\n");
            g_cl.dp_uffd_scan_ns=g_cl.dp_uffd_copy_ns=g_cl.dp_uffd_wb_ns=g_cl.dp_uffd_pages=g_cl.dp_uffd_bytes=0;
            g_cl.dp_ww_mprot_ns=g_cl.dp_ww_copy_ns=g_cl.dp_ww_wb_ns=g_cl.dp_ww_pages=g_cl.dp_ww_bytes=g_cl.dp_ww_mprot_calls=0;
            g_cl.dp_touched_ns=g_cl.dp_touched_bytes=0;
            g_cl.dp_memcmp_ns=g_cl.dp_memcmp_bytes=0;
        }
    }

    if (present_img != VK_NULL_HANDLE) {
        if (vclock_ns != 0 || audio_sample_count != 0) {
            append_u8(g_cl.cur_stream, SMCL_OP_PRESENT_V2);
            append_u64(g_cl.cur_stream, (uint64_t)(uintptr_t)present_img);
            append_u32(g_cl.cur_stream, w);
            append_u32(g_cl.cur_stream, h);
            append_u32(g_cl.cur_stream, (uint32_t)fmt);
            append_u64(g_cl.cur_stream, vclock_ns);
            append_u64(g_cl.cur_stream, audio_sample_start);
            append_u32(g_cl.cur_stream, audio_sample_count);
        } else {
            append_u8(g_cl.cur_stream, SMCL_OP_PRESENT);
            append_u64(g_cl.cur_stream, (uint64_t)(uintptr_t)present_img);
            append_u32(g_cl.cur_stream, w);
            append_u32(g_cl.cur_stream, h);
            append_u32(g_cl.cur_stream, (uint32_t)fmt);
        }
    }
    flush_ds_pending_locked();
    if (g_cl.cur_stream.empty() && g_cl.cur_cuts.empty()) return;
    uint64_t mono_fid = ++g_cl.present_frames;
    if ((mono_fid % 300u) == 0u) {
        uint64_t ww_f = 0;
        for (uint32_t i = 0; i < kMaxWwSlabs; ++i) ww_f += g_ww_slabs[i].fault_hits.load(std::memory_order_relaxed);
        fprintf(stderr, "[SmCallLog] DirtyStats(f=%llu): uffd_slabs=%llu uffd_scans=%llu ww_faults=%llu touched_active=%llu touched_created=%llu touched_upgraded=%llu touched_submits=%llu touched_mb=%.2f real_bda=%d\n",
                (unsigned long long)mono_fid,
                (unsigned long long)g_cl.uffd_slabs_created, (unsigned long long)g_cl.uffd_scans,
                (unsigned long long)ww_f,
                (unsigned long long)g_cl.touched_slabs_active, (unsigned long long)g_cl.touched_slabs_created,
                (unsigned long long)g_cl.touched_slabs_upgraded, (unsigned long long)g_cl.touched_submits,
                (double)g_cl.touched_scan_bytes / (1024.0 * 1024.0), (int)g_cl.has_real_bda_shader);
    }

    enqueue_init_flush_locked();

    bool is_gop = (g_cl.gop_interval > 0 && (mono_fid % g_cl.gop_interval) == 0);
    char fpath[512];
    snprintf(fpath, sizeof(fpath), "%s/f%06llu.smcl%s",
             g_cl.dir.c_str(), (unsigned long long)mono_fid, g_cl.zstd.ready() ? ".zst" : "");

    if (g_cl.async_diff && g_cl.w_started) {
        // O(1) zero-copy move to Stage-1 ordered Delta-Encoder thread!
        EncodeJob ej;
        ej.is_init = false;
        ej.frame_id = mono_fid;
        ej.is_gop = is_gop;
        ej.path = fpath;
        ej.raw_ops = std::move(g_cl.cur_stream);
        ej.cuts = std::move(g_cl.cur_cuts);
        ej.arena = std::move(g_cl.cur_arena);
        ej.draws = g_cl.frame_draws;
        ej.dispatches = g_cl.frame_dispatches;
        ej.rp_cnt = g_cl.cur_rp_blocks.size();
        ej.rp_rep = g_cl.frame_rp_repeats;
        ej.scan_us = scan_us;
        ej.vclock_ns = vclock_ns;
        ej.aud_start = audio_sample_start;
        ej.aud_cnt = audio_sample_count;
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
        {
            std::unique_lock<std::mutex> elk(g_cl.e_mtx);
            if (g_cl.e_queue.size() >= 64u) {
                g_cl.e_drain_cv.wait(elk, [] { return g_cl.e_queue.size() < 32u || g_cl.e_stop; });
            }
            ej.present_us = cl_now_us() - pt0;
            g_cl.e_queue.push_back(std::move(ej));
            if (!g_cl.free_arenas.empty()) {
                g_cl.cur_arena = std::move(g_cl.free_arenas.back());
                g_cl.free_arenas.pop_back();
            }
        }
        g_cl.e_cv.notify_one();
    } else {
        std::vector<uint8_t> pkt;
        pkt.reserve(g_cl.cur_stream.size() + 32);
        append_u64(pkt, 0x0031304C434D53ull); // "SMCL01\0"
        append_u64(pkt, mono_fid);
        append_u32(pkt, is_gop ? 1u : 0u);
        append_u32(pkt, g_cl.frame_draws);
        append_u32(pkt, g_cl.frame_dispatches);
        append_bytes(pkt, g_cl.cur_stream.data(), g_cl.cur_stream.size());

        WriteJob job;
        job.frame_id = mono_fid;
        job.is_gop = is_gop;
        job.path = fpath;
        job.pkt = std::move(pkt);
        job.delta_b = g_cl.frame_buf_delta_bytes;
        job.draws = g_cl.frame_draws;
        job.dispatches = g_cl.frame_dispatches;
        job.rp_cnt = g_cl.cur_rp_blocks.size();
        job.rp_rep = g_cl.frame_rp_repeats;
        job.scan_us = scan_us;
        job.present_us = cl_now_us() - pt0;
        job.pool_hits = g_cl.pool_hits.load(std::memory_order_relaxed);
        job.pool_misses = g_cl.pool_misses.load(std::memory_order_relaxed);
        job.pool_disk_b = g_cl.pool_disk_bytes.load(std::memory_order_relaxed);
        job.vclock_ns = vclock_ns;
        job.aud_start = audio_sample_start;
        job.aud_cnt = audio_sample_count;

        {
            std::unique_lock<std::mutex> wlk(g_cl.w_mtx);
            if (g_cl.w_queue.size() >= 256u) {
                g_cl.w_drain_cv.wait(wlk, [] { return g_cl.w_queue.size() < 128u || g_cl.w_stop; });
            }
            g_cl.w_queue.push_back(std::move(job));
        }
        g_cl.w_cv.notify_one();
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
    }

    g_cl.prev_frame_rp_hashes.clear();
    if (!is_gop) {
        for (const auto& b : g_cl.cur_rp_blocks) g_cl.prev_frame_rp_hashes.insert(b.hash);
    }
    g_cl.cur_rp_blocks.clear();
    g_cl.frame_buf_delta_bytes = 0;
    g_cl.frame_scan_us = 0;
    g_cl.frame_draws = 0;
    g_cl.frame_dispatches = 0;
    g_cl.frame_rp_repeats = 0;
}
