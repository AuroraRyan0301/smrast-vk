#include "smrast/capture/calllog_internal.h"
#include "skip_render.h"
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
    g_cl.base_dir = d;
    g_cl.dir = d;
    mkdir(g_cl.dir.c_str(), 0755);
    const char* p = getenv("SMRAST_CALLLOG_POOL");
    g_cl.pool_dir = (p && *p) ? std::string(p) : (g_cl.base_dir + "/pool");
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
    g_cl.init_chunk_seq = 0u;
    g_cl.init_flush_bytes = 32ull * 1024ull * 1024ull;
    g_cl.post_stop_idle = false;
    g_cl.snapshot_mode = false;
    g_cl.snapshot_auto_pending = false;
    g_cl.clip_seq = 0u;
    if (const char* sm = getenv("SMRAST_CALLLOG_SNAPSHOT_MODE"); sm && atoi(sm) != 0) {
        g_cl.snapshot_mode = true;
    }
    g_cl.ww_idle_disarmed = g_cl.snapshot_mode;
    if (const char* ifm = getenv("SMRAST_CALLLOG_INIT_FLUSH_MB"); ifm && *ifm) {
        long mb = atol(ifm);
        if (mb <= 0) g_cl.init_flush_bytes = 0u;
        else g_cl.init_flush_bytes = (size_t)std::min<long>(mb, 1024L) * 1024ull * 1024ull;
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

    if (!g_cl.snapshot_mode) {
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
    } else {
        g_cl.index_f = nullptr;
        g_cl.recording = false;
        if (const char* a = getenv("SMRAST_CALLLOG_AUTO"); a && atoi(a) != 0) g_cl.snapshot_auto_pending = true;
    }
    smrast::capture::skip_render().init_from_env();
    if (g_cl.recording) {
        smrast::capture::skip_render().on_recording_start();
    }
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
    fprintf(stderr, "[SmCallLog] Enabled v4.1 dir=%s pool=%s dirty=%s ww_gran=%zuKB(mmc=%llu) init_flush=%zuMB async_diff=%d dedup_ds=%d fastcdc=%d zstd=%d(L%d,w=%d+%d) gop=%u recording=%d snapshot_mode=%d live_dump=%d\n",
            g_cl.dir.c_str(), g_cl.pool_dir.c_str(), dm_str,
            (static_cast<size_t>(init_pg.ww_gran_pages) * init_pg.size) / 1024u,
            (unsigned long long)init_pg.vm_max_map_count,
            static_cast<size_t>(g_cl.init_flush_bytes / (1024ull * 1024ull)),
            (int)g_cl.async_diff, (int)g_cl.dedup_ds, (int)g_cl.fastcdc_enabled,
            (int)g_cl.zstd.ready(), g_cl.zstd.level, CallLogState::kFrameWriterThreads, CallLogState::kPoolWriterThreads, g_cl.gop_interval, (int)g_cl.recording, (int)g_cl.snapshot_mode, (int)g_cl.live_dump.enabled);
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
        g_cl.shadowed_slab_count.store(0u, std::memory_order_release);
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
        if (g_cl.recording) {
            smrast::capture::skip_render().on_recording_stop(g_cl.present_frames);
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
    g_cl.dsl_dyn_layouts.clear();
    g_cl.ds_dyn_layouts.clear();
    g_cl.pool_ds_sets.clear();
    g_cl.ds_to_pool.clear();
    g_cl.ds_bufs.clear();
    g_cl.ds_imgs.clear();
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
    char jbuf[1024];
    int n = snprintf(jbuf, sizeof(jbuf),
                     "{\"app_name\":\"%s\",\"app_version\":%u,\"engine_name\":\"%s\",\"engine_version\":%u,\"api_version\":%u}\n",
                     esc(ai->pApplicationName).c_str(), ai->applicationVersion,
                     esc(ai->pEngineName).c_str(), ai->engineVersion, ai->apiVersion);
    if (n > 0) g_cl.app_info_json.assign(jbuf, (size_t)std::min<int>(n, (int)sizeof(jbuf) - 1));
    if (!g_cl.snapshot_mode && !g_cl.app_info_json.empty()) {
        std::string path = g_cl.dir + "/app_info.json";
        FILE* f = fopen(path.c_str(), "w");
        if (f) {
            fwrite(g_cl.app_info_json.data(), 1, g_cl.app_info_json.size(), f);
            fclose(f);
        }
    }
}

bool sm_calllog_is_recording() {
    return g_sm_calllog_enabled && g_cl.recording;
}

bool sm_calllog_is_snapshot_mode() {
    return g_sm_calllog_enabled && g_cl.snapshot_mode;
}

void sm_calllog_on_free_ds(uint64_t ds_id) {
    if (!g_sm_calllog_enabled || !ds_id) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    VkDescriptorSet ds = (VkDescriptorSet)(uintptr_t)ds_id;
    g_cl.ds_dyn_layouts.erase(ds);
    g_cl.ds_bufs.erase(ds);
    g_cl.ds_imgs.erase(ds);
    auto pit = g_cl.ds_to_pool.find(ds);
    if (pit != g_cl.ds_to_pool.end()) {
        auto sit = g_cl.pool_ds_sets.find(pit->second);
        if (sit != g_cl.pool_ds_sets.end()) {
            sit->second.erase(ds);
            if (sit->second.empty()) g_cl.pool_ds_sets.erase(sit);
        }
        g_cl.ds_to_pool.erase(pit);
    }
    if (g_cl.snapshot_mode && g_cl.mid_snap_hook.on_obj_destroy) {
        g_cl.mid_snap_hook.on_obj_destroy(MID_SNAP_DESCRIPTOR_SET, ds_id, 0u, nullptr, 0u);
    }
}

void sm_calllog_on_reset_or_destroy_ds_pool(VkDescriptorPool pool) {
    if (!g_sm_calllog_enabled || !pool) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto sit = g_cl.pool_ds_sets.find(pool);
    if (sit != g_cl.pool_ds_sets.end()) {
        for (VkDescriptorSet ds : sit->second) {
            g_cl.ds_dyn_layouts.erase(ds);
            g_cl.ds_bufs.erase(ds);
            g_cl.ds_imgs.erase(ds);
            g_cl.ds_to_pool.erase(ds);
        }
        g_cl.pool_ds_sets.erase(sit);
    }
}

uint64_t sm_calllog_next_frame_id() {
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    return g_cl.present_frames + 1ull;
}

bool sm_calllog_should_dump_live_frame_ex(uint64_t mono_fid, std::string& out_rgb_path, std::string& out_depth_path) {
    out_rgb_path.clear();
    out_depth_path.clear();
    if (!g_sm_calllog_enabled) return false;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    const std::string& ctrl_dir = !g_cl.base_dir.empty() ? g_cl.base_dir : g_cl.dir;
    auto resolve_dest = [&](const std::string& tok, const char* fallback_name) -> std::string {
        if (tok.empty()) return ctrl_dir + "/" + fallback_name;
        if (tok[0] == '/') return tok;
        return ctrl_dir + "/" + tok;
    };
    auto trim_tail = [](std::string& s) {
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
            s.pop_back();
        }
    };
    auto is_delim = [](char c) -> bool {
        return c == '\0' || c == '\n' || c == '\r' || c == ' ' || c == '\t' || c == ':';
    };
    auto parse_snap_dest = [&](const char* raw, bool allow_bare_path) -> bool {
        if (!raw) return false;
        const char* p = raw;
        while (*p == ' ' || *p == '\t') ++p;
        if (strncmp(p, "snap_rgbd", 9) == 0 && is_delim(p[9])) {
            p += 9;
            while (*p == ' ' || *p == '\t' || *p == ':') ++p;
            std::string rest(p);
            trim_tail(rest);
            std::string tok0, tok1;
            size_t i = 0;
            while (i < rest.size() && rest[i] != ' ' && rest[i] != '\t') ++i;
            tok0 = rest.substr(0, i);
            while (i < rest.size() && (rest[i] == ' ' || rest[i] == '\t')) ++i;
            if (i < rest.size()) {
                size_t j = i;
                while (j < rest.size() && rest[j] != ' ' && rest[j] != '\t') ++j;
                tok1 = rest.substr(i, j - i);
            }
            out_rgb_path = resolve_dest(tok0, "snap.ppm");
            out_depth_path = resolve_dest(tok1, "snap_depth.smz");
            return true;
        }
        if (strncmp(p, "snap_depth", 10) == 0 && is_delim(p[10])) {
            p += 10;
            while (*p == ' ' || *p == '\t' || *p == ':') ++p;
            std::string rest(p);
            trim_tail(rest);
            out_rgb_path.clear();
            out_depth_path = resolve_dest(rest, "snap_depth.smz");
            return true;
        }
        if (strncmp(p, "snap", 4) == 0 && is_delim(p[4])) {
            p += 4;
            while (*p == ' ' || *p == '\t' || *p == ':') ++p;
        } else if (!allow_bare_path) {
            return false;
        }
        std::string custom(p);
        trim_tail(custom);
        out_rgb_path = resolve_dest(custom, "snap.ppm");
        out_depth_path.clear();
        return true;
    };
    // Dedicated <base_dir>/calllog.snap checked FIRST (zero race with calllog.req start/stop!)
    if (!ctrl_dir.empty()) {
        std::string snap_req = ctrl_dir + "/calllog.snap";
        if (access(snap_req.c_str(), F_OK) == 0) {
            FILE* rf = fopen(snap_req.c_str(), "r");
            char rbuf[1024]{};
            if (rf) { if (fgets(rbuf, sizeof(rbuf), rf)) {} fclose(rf); }
            unlink(snap_req.c_str());
            (void)parse_snap_dest(rbuf, /*allow_bare_path=*/true);
            fprintf(stderr, "[SmCallLog] Zero-trace SNAP (calllog.snap) -> rgb=%s depth=%s (recording=%d)\n",
                    out_rgb_path.empty() ? "<none>" : out_rgb_path.c_str(),
                    out_depth_path.empty() ? "<none>" : out_depth_path.c_str(),
                    (int)g_cl.recording);
            return true;
        }
        // Backward compatibility: <base_dir>/calllog.req containing "snap*"
        std::string req = ctrl_dir + "/calllog.req";
        if (access(req.c_str(), F_OK) == 0) {
            FILE* rf = fopen(req.c_str(), "r");
            char rbuf[1024]{};
            if (rf) { if (fgets(rbuf, sizeof(rbuf), rf)) {} fclose(rf); }
            if (parse_snap_dest(rbuf, /*allow_bare_path=*/false)) {
                unlink(req.c_str());
                fprintf(stderr, "[SmCallLog] Zero-trace SNAP (calllog.req) -> rgb=%s depth=%s (recording=%d)\n",
                        out_rgb_path.empty() ? "<none>" : out_rgb_path.c_str(),
                        out_depth_path.empty() ? "<none>" : out_depth_path.c_str(),
                        (int)g_cl.recording);
                return true;
            }
        }
    }
    if (!g_cl.recording || !g_cl.live_dump.match(mono_fid)) return false;
    char buf[512];
    snprintf(buf, sizeof(buf), "%s/live_f%06llu.ppm", g_cl.live_dir.c_str(), (unsigned long long)mono_fid);
    out_rgb_path = buf;
    out_depth_path.clear();
    return true;
}

bool sm_calllog_should_dump_live_frame(uint64_t mono_fid, std::string& out_path) {
    std::string depth_unused;
    return sm_calllog_should_dump_live_frame_ex(mono_fid, out_path, depth_unused);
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
    const size_t snap_op_off = dst.size();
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
    uint8_t dk[2]; uint64_t di[2]; size_t dc = 0u;
    if (ded_img != VK_NULL_HANDLE) { dk[dc] = MID_SNAP_IMAGE; di[dc++] = (uint64_t)(uintptr_t)ded_img; }
    if (ded_buf != VK_NULL_HANDLE) { dk[dc] = MID_SNAP_BUFFER; di[dc++] = (uint64_t)(uintptr_t)ded_buf; }
    mid_snap_notify_create_locked(MID_SNAP_MEMORY, (uint64_t)(uintptr_t)mem, dst, snap_op_off, dk, di, dc);
}

void sm_calllog_on_free_memory(VkDeviceMemory mem) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto mit = g_cl.mapped.find(mem);
    if (mit != g_cl.mapped.end()) {
        const bool was_shadowed = (mit->second.host_ptr && mit->second.real_ptr &&
                                   mit->second.host_ptr != mit->second.real_ptr);
        if (mit->second.ww_slot >= 0) {
            ww_unregister_slab(mit->second.ww_slot);
            mit->second.ww_slot = -1;
        }
        ww_release_shadow(mit->second, true);
        if (mit->second.track_mode == SlabTrackMode::UFFD_WP) {
            uffd_wp_unregister_slab(mit->second, true);
        }
        if (was_shadowed && g_cl.shadowed_slab_count.load(std::memory_order_relaxed) > 0u) {
            g_cl.shadowed_slab_count.fetch_sub(1u, std::memory_order_release);
        }
        if (mit->second.track_mode == SlabTrackMode::TOUCHED_RANGE && g_cl.touched_slabs_active > 0) {
            g_cl.touched_slabs_active--;
        }
        g_cl.mapped.erase(mit);
    }
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_FREE_MEM);
    append_u64(dst, (uint64_t)(uintptr_t)mem);
    mid_snap_notify_destroy_locked(MID_SNAP_MEMORY, (uint64_t)(uintptr_t)mem, dst, snap_op_off);
    g_cl.alloc_sizes.erase(mem);
    if (g_cl.hv_mems.erase(mem) > 0u && !g_cl.hv_bufs.empty()) {
        for (auto bit = g_cl.hv_bufs.begin(); bit != g_cl.hv_bufs.end(); ) {
            auto bbit = g_cl.buf_bindings.find(*bit);
            if (bbit == g_cl.buf_bindings.end() || bbit->second.mem == mem) bit = g_cl.hv_bufs.erase(bit);
            else ++bit;
        }
    }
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
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_DESTROY_OBJ);
    append_u8(dst, (uint8_t)kind);
    append_u64(dst, handle_id);
    if (g_cl.snapshot_mode) {
        uint8_t sk = 255u;
        switch (kind) {
            case SMCL_DESTROY_BUF:      sk = MID_SNAP_BUFFER; break;
            case SMCL_DESTROY_IMG:      sk = MID_SNAP_IMAGE; break;
            case SMCL_DESTROY_IVIEW:    sk = MID_SNAP_IMAGE_VIEW; break;
            case SMCL_DESTROY_BVIEW:    sk = MID_SNAP_BUFFER_VIEW; break;
            case SMCL_DESTROY_MOD:      sk = MID_SNAP_SHADER_MODULE; break;
            case SMCL_DESTROY_PIPE:     sk = MID_SNAP_PIPELINE; break;
            case SMCL_DESTROY_SAMP:     sk = MID_SNAP_SAMPLER; break;
            case SMCL_DESTROY_DSL:      sk = MID_SNAP_DSL; break;
            case SMCL_DESTROY_PL:       sk = MID_SNAP_PIPE_LAYOUT; break;
            case SMCL_DESTROY_FB:       sk = MID_SNAP_FRAMEBUFFER; break;
            case SMCL_DESTROY_RP:       sk = MID_SNAP_RENDER_PASS; break;
            case SMCL_DESTROY_QPOOL:    sk = MID_SNAP_QUERY_POOL; break;
            case SMCL_DESTROY_AS:       sk = MID_SNAP_ACCEL_STRUCT; break;
            case SMCL_DESTROY_MICROMAP: sk = MID_SNAP_MICROMAP; break;
            case SMCL_DESTROY_SEM:      sk = MID_SNAP_SEMAPHORE; break;
            default: break;
        }
        if (sk != 255u) mid_snap_notify_destroy_locked(sk, handle_id, dst, snap_op_off);
    }
    if (kind == SMCL_DESTROY_BUF) {
        VkBuffer b = (VkBuffer)(uintptr_t)handle_id;
        g_cl.buf_app_usage.erase(b);
        g_cl.buf_sizes.erase(b);
        g_cl.buf_bindings.erase(b);
        g_cl.hv_bufs.erase(b);
    } else if (kind == SMCL_DESTROY_IMG) {
        VkImage im = (VkImage)(uintptr_t)handle_id;
        g_cl.img_formats.erase(im);
        g_cl.img_infos.erase(im);
        auto ibit = g_cl.img_bindings.find(im);
        if (ibit != g_cl.img_bindings.end()) {
            if (g_cl.hv_mems.count(ibit->second.mem) && g_cl.hv_img_count > 0u) {
                g_cl.hv_img_count--;
                g_cl.hv_img_count_atomic.store(g_cl.hv_img_count, std::memory_order_release);
            }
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
    } else if (kind == SMCL_DESTROY_DSL) {
        g_cl.dsl_dyn_layouts.erase((VkDescriptorSetLayout)(uintptr_t)handle_id);
    } else if (kind == SMCL_DESTROY_AS) {
        g_cl.as_sizes.erase(handle_id);
    }
}

VkDeviceSize cl_vk_format_copy_bytes(VkFormat fmt, uint32_t rw, uint32_t rh, uint32_t depth, uint32_t layers) {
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

// (kTouchedDenyUsage defined in calllog_internal.h)
bool is_pure_readback_usage(VkBufferUsageFlags u) {
    return (u != 0u) && ((u & ~VK_BUFFER_USAGE_TRANSFER_DST_BIT) == 0u);
}

static void promote_readback_to_ww_locked(VkDeviceMemory mem) {
    auto mpit = g_cl.mapped.find(mem);
    if (mpit == g_cl.mapped.end()) return;
    MappedRegion& r = mpit->second;
    if (r.track_mode != SlabTrackMode::READBACK_SKIP) return;
    if (!(g_cl.snapshot_mode && !g_cl.recording)) {
        auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
        if (r.host_ptr && r.size > 0 && r.size <= 2048ull * 1024ull * 1024ull) {
            std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)r.size}};
            scan_mapped_ranges_locked(mem, r, full, sink);
        }
        if (!g_cl.recording) g_cl.init_dirty = true;
    }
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


bool buf_is_hv_locked(VkBuffer buf) {
    if (!buf || g_cl.hv_bufs.empty()) return false;
    return g_cl.hv_bufs.count(buf) != 0u;
}

bool iview_is_hv_locked(VkImageView iv) {
    if (!iv || g_cl.hv_img_count == 0u || g_cl.hv_mems.empty()) return false;
    auto vit = g_cl.iview_imgs.find(iv);
    if (vit == g_cl.iview_imgs.end() || !vit->second) return false;
    auto iit = g_cl.img_bindings.find(vit->second);
    return (iit != g_cl.img_bindings.end() && g_cl.hv_mems.count(iit->second.mem) != 0u);
}

// Fail-closed runtime promotion: if a slab tracked in TOUCHED_RANGE later gains a BDA/RT
// buffer, immediately flush any prior CPU writes and switch it to hardware writewatch
// (or full-slab MEMCMP if writewatch registration cannot arm it).
bool upgrade_touched_slab_to_ww_locked(VkDeviceMemory mem) {
    if (!mem) return false;
    auto mpit = g_cl.mapped.find(mem);
    if (mpit == g_cl.mapped.end()) return false;
    MappedRegion& r = mpit->second;
    if (r.track_mode != SlabTrackMode::TOUCHED_RANGE) return false;

    if (!(g_cl.snapshot_mode && !g_cl.recording)) {
        auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
        std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)r.size}};
        scan_mapped_ranges_locked(mem, r, full, sink);
        if (!g_cl.recording) g_cl.init_dirty = true;
    }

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
            const size_t hlen = (size_t)(p_hi - p_lo);
            if (ww_hot_enabled_default() && hlen > 0u) {
                void* hsh = mmap(nullptr, hlen, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (hsh != MAP_FAILED) {
                    // Copy current live host_ptr bytes into ww_hot_shadow so memcmp never misses/corrupts dynamic writes!
                    cl_snapshot_copy(reinterpret_cast<uint8_t*>(hsh), reinterpret_cast<const uint8_t*>(p_lo), hlen, r.is_device_local);
                    r.ww_hot_shadow = reinterpret_cast<uint8_t*>(hsh);
                    r.ww_hot_shadow_len = hlen;
                    r.ww_hot_ttl.assign((size_t)g_ww_slabs[slot].num_pages, 0u);
                }
            }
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

void activate_real_bda_locked() {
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
    const size_t snap_op_off = dst.size();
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
    mid_snap_notify_create_locked(MID_SNAP_BUFFER, (uint64_t)(uintptr_t)buf, dst, snap_op_off);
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

bool serialize_bind_sparse_locked(std::vector<uint8_t>& dst, uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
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
    if (g_cl.snapshot_mode && g_cl.mid_snap_hook.on_sparse_bind) {
        g_cl.mid_snap_hook.on_sparse_bind(bind_info_cnt, infos);
    }
    serialize_bind_sparse_locked(obj_sink_locked(), bind_info_cnt, infos);
}

bool sm_calllog_serialize_bind_sparse(uint32_t bind_info_cnt, const VkBindSparseInfo* infos, std::vector<uint8_t>& out_pkt) {
    if (!g_sm_calllog_enabled || !infos || bind_info_cnt == 0u) return false;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.snapshot_mode && g_cl.mid_snap_hook.on_sparse_bind) {
        g_cl.mid_snap_hook.on_sparse_bind(bind_info_cnt, infos);
    }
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
                if (!(g_cl.snapshot_mode && !g_cl.recording)) {
                    auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
                    scan_single_mapped_locked(mem, mit->second, sink, /*is_unmap=*/false);
                    if (!g_cl.recording) g_cl.init_dirty = true;
                } else {
                    flush_single_shadow_writeback_locked(mit->second, /*rearm=*/true);
                }
                mit->second.uffd_may_gpu_write = true;
                if (mit->second.uffd_submit_shadow.empty() && mit->second.size > 0 && mit->second.host_ptr) {
                    mit->second.uffd_submit_shadow.assign(mit->second.host_ptr, mit->second.host_ptr + (size_t)mit->second.size);
                }
            } else {
                if (g_cl.snapshot_mode && !g_cl.recording) {
                    flush_single_shadow_writeback_locked(mit->second, /*rearm=*/true);
                }
                mit->second.uffd_may_gpu_write = true;
                if (mit->second.track_mode == SlabTrackMode::WRITEWATCH && !mit->second.ww_hot_shadow &&
                    mit->second.uffd_len > 0u && mit->second.host_ptr && mit->second.ww_slot >= 0) {
                    void* hsh = mmap(nullptr, mit->second.uffd_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (hsh != MAP_FAILED) {
                        std::memcpy(hsh, mit->second.host_ptr, (size_t)mit->second.size);
                        mit->second.ww_hot_shadow = reinterpret_cast<uint8_t*>(hsh);
                        mit->second.ww_hot_shadow_len = mit->second.uffd_len;
                        mit->second.ww_hot_ttl.assign((size_t)g_ww_slabs[mit->second.ww_slot].num_pages, 0u);
                    }
                }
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
        if (g_cl.hv_mems.count(mem) != 0u) g_cl.hv_bufs.insert(buf);
        else g_cl.hv_bufs.erase(buf);
        auto& dst = obj_sink_locked();
        const size_t snap_op_off = dst.size();
        append_u8(dst, SMCL_OP_BIND_BUF_MEM);
        append_u64(dst, (uint64_t)(uintptr_t)buf);
        append_u64(dst, (uint64_t)(uintptr_t)mem);
        append_u64(dst, offset);
        const uint8_t dk = MID_SNAP_MEMORY;
        const uint64_t di = (uint64_t)(uintptr_t)mem;
        mid_snap_notify_attach_locked(MID_SNAP_BUFFER, (uint64_t)(uintptr_t)buf, dst, snap_op_off, &dk, &di, 1u);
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
        const size_t snap_op_off = dst.size();
        append_u8(dst, SMCL_OP_GET_BDA);
        append_u64(dst, (uint64_t)(uintptr_t)buf);
        append_u64(dst, (uint64_t)bda);
        append_u64(dst, (uint64_t)bsz);
        mid_snap_notify_attach_locked(MID_SNAP_BUFFER, (uint64_t)(uintptr_t)buf, dst, snap_op_off);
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
    const size_t snap_op_off = dst.size();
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
    mid_snap_notify_create_locked(MID_SNAP_IMAGE, (uint64_t)(uintptr_t)img, dst, snap_op_off);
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
    g_cl.hv_img_count_atomic.store(g_cl.hv_img_count, std::memory_order_release);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_BIND_IMG_MEM);
    append_u64(dst, (uint64_t)(uintptr_t)img);
    append_u64(dst, (uint64_t)(uintptr_t)mem);
    append_u64(dst, offset);
    const uint8_t dk = MID_SNAP_MEMORY;
    const uint64_t di = (uint64_t)(uintptr_t)mem;
    mid_snap_notify_attach_locked(MID_SNAP_IMAGE, (uint64_t)(uintptr_t)img, dst, snap_op_off, &dk, &di, 1u);
}

void sm_calllog_on_swapchain_image(VkImage img, VkFormat fmt, uint32_t w, uint32_t h) {
    if (!g_sm_calllog_enabled || !img) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_CREATE_SWAPCHAIN_IMG);
    append_u64(dst, (uint64_t)(uintptr_t)img);
    append_u32(dst, (uint32_t)fmt);
    append_u32(dst, w);
    append_u32(dst, h);
    mid_snap_notify_create_locked(MID_SNAP_IMAGE, (uint64_t)(uintptr_t)img, dst, snap_op_off);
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
    const size_t snap_op_off = dst.size();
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
    const uint8_t dk = MID_SNAP_IMAGE;
    const uint64_t di = (uint64_t)(uintptr_t)ci->image;
    mid_snap_notify_create_locked(MID_SNAP_IMAGE_VIEW, (uint64_t)(uintptr_t)view, dst, snap_op_off, &dk, &di, 1u);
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
    const size_t snap_op_off = dst.size();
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
    const uint8_t dk = MID_SNAP_BUFFER;
    const uint64_t di = (uint64_t)(uintptr_t)ci->buffer;
    mid_snap_notify_create_locked(MID_SNAP_BUFFER_VIEW, (uint64_t)(uintptr_t)bv, dst, snap_op_off, &dk, &di, 1u);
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
    const size_t snap_op_off = dst.size();
    append_u8(dst, ext_mask ? SMCL_OP_CREATE_SAMPLER_V2 : SMCL_OP_CREATE_SAMPLER);
    append_u64(dst, (uint64_t)(uintptr_t)samp);
    append_bytes(dst, &pod, sizeof(pod));
    if (ext_mask) {
        append_u8(dst, ext_mask);
        if (ext_mask & 1u) { append_bytes(dst, &cbc_val, sizeof(cbc_val)); append_u32(dst, (uint32_t)cbc_fmt); }
        if (ext_mask & 2u) append_u32(dst, (uint32_t)red_mode);
    }
    mid_snap_notify_create_locked(MID_SNAP_SAMPLER, (uint64_t)(uintptr_t)samp, dst, snap_op_off);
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
    Hash128 h = store_spv_blob_locked(code, code_bytes);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_SHADER_MODULE);
    append_u64(dst, mod_handle);
    append_u32(dst, (uint32_t)code_bytes);
    append_u64(dst, h.h0);
    append_u64(dst, h.h1);
    mid_snap_notify_create_locked(MID_SNAP_SHADER_MODULE, mod_handle, dst, snap_op_off);
}

void sm_calllog_on_create_dsl(VkDescriptorSetLayout dsl, const VkDescriptorSetLayoutCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !dsl || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    {
        auto lay = std::make_shared<CallLogState::DslDynLayout>();
        if (ci->pBindings && ci->bindingCount > 0u) {
            for (uint32_t i = 0; i < ci->bindingCount; ++i) {
                const auto& b = ci->pBindings[i];
                if (b.descriptorCount > 0u &&
                    (b.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                     b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                    lay->bindings.push_back({b.binding, b.descriptorCount, 0u});
                }
            }
            std::sort(lay->bindings.begin(), lay->bindings.end(),
                      [](const CallLogState::DslDynBinding& a, const CallLogState::DslDynBinding& b) {
                          return a.binding < b.binding;
                      });
            uint32_t off = 0u;
            for (auto& db : lay->bindings) {
                db.dyn_base = off;
                off += db.count;
            }
            lay->total_dyn = off;
        }
        g_cl.dsl_dyn_layouts[dsl] = std::move(lay);
    }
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
    const size_t snap_op_off = dst.size();
    // snap_op_off captures leading DSL create op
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
    if (g_cl.snapshot_mode) {
        std::vector<uint8_t> dk;
        std::vector<uint64_t> di;
        if (any_immut) {
            for (uint32_t i = 0; i < ci->bindingCount; ++i) {
                const auto& b = ci->pBindings[i];
                if (b.pImmutableSamplers && b.descriptorCount > 0 &&
                    (b.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
                     b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
                    for (uint32_t k = 0; k < b.descriptorCount; ++k) {
                        if (b.pImmutableSamplers[k]) {
                            dk.push_back(MID_SNAP_SAMPLER);
                            di.push_back((uint64_t)(uintptr_t)b.pImmutableSamplers[k]);
                        }
                    }
                }
            }
        }
        mid_snap_notify_create_locked(MID_SNAP_DSL, (uint64_t)(uintptr_t)dsl, dst, snap_op_off,
                                      dk.data(), di.data(), dk.size());
    }
}

void sm_calllog_on_create_pipe_layout(VkPipelineLayout pl, const VkPipelineLayoutCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pl || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_CREATE_PIPE_LAYOUT);
    append_u64(dst, (uint64_t)(uintptr_t)pl);
    append_u32(dst, ci->setLayoutCount);
    for (uint32_t i = 0; i < ci->setLayoutCount; ++i)
        append_u64(dst, (uint64_t)(uintptr_t)ci->pSetLayouts[i]);
    append_u32(dst, ci->pushConstantRangeCount);
    for (uint32_t i = 0; i < ci->pushConstantRangeCount; ++i)
        append_bytes(dst, &ci->pPushConstantRanges[i], sizeof(VkPushConstantRange));
    if (g_cl.snapshot_mode) {
        std::vector<uint8_t> dk;
        std::vector<uint64_t> di;
        dk.reserve(ci->setLayoutCount);
        di.reserve(ci->setLayoutCount);
        for (uint32_t i = 0; i < ci->setLayoutCount; ++i) {
            if (ci->pSetLayouts[i]) {
                dk.push_back(MID_SNAP_DSL);
                di.push_back((uint64_t)(uintptr_t)ci->pSetLayouts[i]);
            }
        }
        mid_snap_notify_create_locked(MID_SNAP_PIPE_LAYOUT, (uint64_t)(uintptr_t)pl, dst, snap_op_off,
                                      dk.data(), di.data(), dk.size());
    }
}

void sm_calllog_on_create_render_pass(VkRenderPass rp, const VkRenderPassCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !rp || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    bool use_v2 = (ci->dependencyCount > 0u && ci->pDependencies != nullptr);
    if (!use_v2) {
        for (uint32_t s = 0; s < ci->subpassCount; ++s) {
            if (ci->pSubpasses[s].pResolveAttachments && ci->pSubpasses[s].colorAttachmentCount > 0u) {
                use_v2 = true;
                break;
            }
        }
    }
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, use_v2 ? SMCL_OP_CREATE_RENDER_PASS_V2 : SMCL_OP_CREATE_RENDER_PASS);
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
        if (use_v2) {
            const uint32_t has_res = (sp.pResolveAttachments && sp.colorAttachmentCount > 0u) ? 1u : 0u;
            append_u32(dst, has_res);
            if (has_res) {
                for (uint32_t c = 0; c < sp.colorAttachmentCount; ++c)
                    append_bytes(dst, &sp.pResolveAttachments[c], sizeof(VkAttachmentReference));
            }
        }
        uint32_t has_dep = sp.pDepthStencilAttachment ? 1u : 0u;
        append_u32(dst, has_dep);
        if (has_dep) append_bytes(dst, sp.pDepthStencilAttachment, sizeof(VkAttachmentReference));
        append_u32(dst, sp.inputAttachmentCount);
        for (uint32_t k = 0; k < sp.inputAttachmentCount; ++k)
            append_bytes(dst, &sp.pInputAttachments[k], sizeof(VkAttachmentReference));
    }
    if (use_v2) {
        const uint32_t dc = (ci->pDependencies ? ci->dependencyCount : 0u);
        append_u32(dst, dc);
        for (uint32_t d_i = 0; d_i < dc; ++d_i)
            append_bytes(dst, &ci->pDependencies[d_i], sizeof(VkSubpassDependency));
    }
    mid_snap_notify_create_locked(MID_SNAP_RENDER_PASS, (uint64_t)(uintptr_t)rp, dst, snap_op_off);
}

void sm_calllog_on_create_framebuffer(VkFramebuffer fb, const VkFramebufferCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !fb || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_CREATE_FRAMEBUFFER);
    append_u64(dst, (uint64_t)(uintptr_t)fb);
    append_u64(dst, (uint64_t)(uintptr_t)ci->renderPass);
    append_u32(dst, ci->width);
    append_u32(dst, ci->height);
    append_u32(dst, ci->layers);
    append_u32(dst, ci->attachmentCount);
    for (uint32_t i = 0; i < ci->attachmentCount; ++i)
        append_u64(dst, (uint64_t)(uintptr_t)ci->pAttachments[i]);
    if (g_cl.snapshot_mode) {
        std::vector<uint8_t> dk;
        std::vector<uint64_t> di;
        if (ci->renderPass) { dk.push_back(MID_SNAP_RENDER_PASS); di.push_back((uint64_t)(uintptr_t)ci->renderPass); }
        if (!(ci->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) && ci->pAttachments) {
            for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
                if (ci->pAttachments[i]) {
                    dk.push_back(MID_SNAP_IMAGE_VIEW);
                    di.push_back((uint64_t)(uintptr_t)ci->pAttachments[i]);
                }
            }
        }
        mid_snap_notify_create_locked(MID_SNAP_FRAMEBUFFER, (uint64_t)(uintptr_t)fb, dst, snap_op_off,
                                      dk.data(), di.data(), dk.size());
    }
}

