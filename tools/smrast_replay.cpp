#include "smrast_config.h"
#include "smrast/common/cache_key.h"
#include "smrast/common/host_quota.h"
// Standalone offline SmRast Call-Log (.smcl / .smcl.zst) verifier & Vulkan Replayer CLI
// Thin CLI frontend backed by libsmrast_replay (Section 5.6).

#include "smrast/replay/replay_engine.h"
#include "smrast/replay/dump_frames.h"
#include <fstream>
#include <sys/resource.h>
#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#include <malloc.h>
#endif

using Cursor = smrast::trace::CheckedCursor;
using smrast::replay::VkReplayEngine;
using smrast::replay::ZstdDec;
using smrast::replay::SharedBlobCache;
using smrast::replay::PrefetchedFrame;
using smrast::replay::FramePrefetcher;
using smrast::replay::GopPrefetcher;

static void sm_replay_crash_handler(int sig) {
    void* bt[32];
    int n = backtrace(bt, 32);
    fprintf(stderr, "\n[smrast_replay] FATAL SIGNAL %d:\n", sig);
    backtrace_symbols_fd(bt, n, 2);
    _exit(128 + sig);
}

int main(int argc, char** argv) {
    uint32_t cli_workers = 0u;
    uint64_t cli_mem_budget_mb = 0ull;
    signal(SIGSEGV, sm_replay_crash_handler);
    signal(SIGABRT, sm_replay_crash_handler);
    auto print_usage = [&]() {
        fprintf(stderr, "Usage: %s [--trace] <calllog_dir> [--verify] [--render <out_dir> --icd <icd.so> [--gpu N] [--max-frames N] [--dump-from N] [--dump-frames A,B,C-D] [--bench-range A-B] [--mfr-json <path>] [--workers N] [--mem-budget-mb M]]\n"
                        "  Unified Data Export (--tap-* works identically on HW Vulkan and Software SmRast ICD):\n"
                        "    [--tap-dir <dir>] [--tap-probe] [--tap-gbuf auto|<rp>] [--tap-preui auto|<rp>|fs:<HEX>]\n"
                        "    [--tap-id-pass] [--tap-hide-auto x0,y0,x1,y1[,min_z]] [--tap-hide-draws <csv>]\n"
                        "    [--tap-hide-fs <hex_csv>] [--tap-hide-vs <hex_csv>] [--tap-hide-vb0 <hex_csv>]\n"
                        "    [--tap-hide-ib <hex_csv>] [--tap-hide-ind <hex_csv>] [--tap-no-propagate-mesh] [--tap-preview|--tap-no-preview]\n",
                argv[0]);
    };
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string dir;
    std::string vk_icd, render_out, mfr_json, pcache_path;
    SmReplayTapConfig tap_cfg{};
    bool verify_mem = false;
    bool sync_mode = (getenv("SMRAST_REPLAY_SYNC") != nullptr && atoi(getenv("SMRAST_REPLAY_SYNC")) != 0);
    bool strict_replay_cli = false;
    bool validate_sync_graph_cli = false;
    bool warmup_cache_only = false;
    bool warmup_all_pipes = false;
    bool warmup_auto_render_dir = false;
    std::string schedule_mode_cli = "native"; // native | single-queue | auto
    uint32_t gpu_index = 0;
    std::string save_ckpt_path;
    std::string load_ckpt_path;
    std::string save_snap_path;
    std::string load_snap_path;
    bool bake_init_snap = false;
    bool snapshot_only = false;
    bool no_snapshot = false;
    uint64_t ckpt_frame_id = UINT64_MAX;
    bool allow_partial_ckpt = false;
    uint64_t max_frames = 0, dump_from = 0, bench_lo = 0, bench_hi = 0;
    std::unordered_set<uint64_t> dump_set;
    uint64_t dump_set_max = 0ull;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--trace") == 0 && i + 1 < argc) { dir = argv[++i]; }
        else if (strncmp(argv[i], "--trace=", 8) == 0) { dir = argv[i] + 8; }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(); return 0; }
        else if (strcmp(argv[i], "--verify") == 0) verify_mem = true;
        else if (strcmp(argv[i], "--sync") == 0) sync_mode = true;
        else if (strcmp(argv[i], "--strict-replay") == 0) strict_replay_cli = true;
        else if (strcmp(argv[i], "--validate-sync-graph") == 0) validate_sync_graph_cli = true;
        else if (strcmp(argv[i], "--warmup-cache-only") == 0) warmup_cache_only = true;
        else if (strcmp(argv[i], "--warmup-all") == 0 || strcmp(argv[i], "--compile-all-pipelines") == 0) { warmup_cache_only = true; warmup_all_pipes = true; }
        else if (strncmp(argv[i], "--schedule=", 11) == 0) schedule_mode_cli = argv[i] + 11;
        else if (strcmp(argv[i], "--schedule") == 0 && i + 1 < argc) schedule_mode_cli = argv[++i];
        else if ((strcmp(argv[i], "--vk-check") == 0 || strcmp(argv[i], "--icd") == 0) && i + 1 < argc) vk_icd = argv[++i];
        else if (strcmp(argv[i], "--render") == 0 && i + 1 < argc) render_out = argv[++i];
        else if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_index = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--pcache") == 0 && i + 1 < argc) pcache_path = argv[++i];
        else if (strcmp(argv[i], "--max-frames") == 0 && i + 1 < argc) max_frames = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--dump-from") == 0 && i + 1 < argc) dump_from = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--dump-frames") == 0 && i + 1 < argc) {
            std::string derr;
            if (!smrast::replay::parse_dump_frames_spec(argv[++i], dump_set, &dump_set_max, &derr)) {
                fprintf(stderr, "[smrast_replay] ERROR: --dump-frames: %s\n", derr.c_str());
                return 1;
            }
        }
        else if (strcmp(argv[i], "--bench-range") == 0 && i + 1 < argc) {
            const char* rstr = argv[++i];
            const char* dash = strchr(rstr, '-');
            if (dash) {
                bench_lo = strtoull(rstr, nullptr, 10);
                bench_hi = strtoull(dash + 1, nullptr, 10);
            }
        }
        else if (strcmp(argv[i], "--mfr-json") == 0 && i + 1 < argc) mfr_json = argv[++i];
        else if (strcmp(argv[i], "--tap-dir") == 0 && i + 1 < argc) { tap_cfg.out_dir = argv[++i]; tap_cfg.enabled = true; }
        else if (strcmp(argv[i], "--tap-probe") == 0) { tap_cfg.probe = true; tap_cfg.enabled = true; }
        else if (strcmp(argv[i], "--tap-gbuf") == 0 && i + 1 < argc) {
            const char* v = argv[++i];
            tap_cfg.gbuf_enabled = true; tap_cfg.enabled = true;
            tap_cfg.gbuf_rp = (strcmp(v, "auto") == 0) ? -1 : (int32_t)strtol(v, nullptr, 10);
        }
        else if (strcmp(argv[i], "--tap-preui") == 0 && i + 1 < argc) {
            const char* v = argv[++i];
            tap_cfg.preui_enabled = true; tap_cfg.enabled = true;
            if (strcmp(v, "auto") == 0) { tap_cfg.preui_rp = -1; }
            else if (strncmp(v, "fs:", 3) == 0) { tap_cfg.preui_first_fs = strtoull(v + 3, nullptr, 16); }
            else { tap_cfg.preui_rp = (int32_t)strtol(v, nullptr, 10); }
        }
        else if (strcmp(argv[i], "--tap-id-pass") == 0) { tap_cfg.id_pass_enabled = true; tap_cfg.enabled = true; }
        else if (strcmp(argv[i], "--tap-hide-auto") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[smrast_replay] ERROR: --tap-hide-auto requires integer pixel ROI x0,y0,x1,y1[,min_z]\n");
                return 1;
            }
            const char* spec = argv[++i];
            if (!sm_replay_tap_parse_roi(spec, tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1, tap_cfg.roi_min_z)) {
                fprintf(stderr, "[smrast_replay] ERROR: invalid --tap-hide-auto ROI '%s' (expected integer pixels x0,y0,x1,y1[,min_z])\n", spec);
                return 1;
            }
            tap_cfg.auto_roi_enabled = true;
            tap_cfg.id_pass_enabled = true;
            tap_cfg.dual_hide_enabled = true;
            tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-draws") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_dec_csv(argv[++i], tap_cfg.skip_draws);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-fs") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_hex_csv(argv[++i], tap_cfg.skip_fs);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-vs") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_hex_csv(argv[++i], tap_cfg.skip_vs);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-vb0") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_hex_csv(argv[++i], tap_cfg.skip_vb0);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-ib") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_hex_csv(argv[++i], tap_cfg.skip_ib);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-ind") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_hex_csv(argv[++i], tap_cfg.skip_ind);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-continuous") == 0) {
            tap_cfg.hide_continuous = true; tap_cfg.dual_hide_enabled = false; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-mask-only") == 0) {
            tap_cfg.mask_only = true; tap_cfg.dual_hide_enabled = false; tap_cfg.id_pass_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-asset-mrt") == 0) {
            tap_cfg.asset_mrt_enabled = true; tap_cfg.mask_only = true; tap_cfg.dual_hide_enabled = false; tap_cfg.id_pass_enabled = false; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--asset-index") == 0 && i + 1 < argc) {
            tap_cfg.asset_index_path = argv[++i];
        }
        else if (strcmp(argv[i], "--tap-hide-asset") == 0 && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) tap_cfg.hide_asset_substrs.push_back(tok);
            }
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-dump-assets") == 0 && i + 1 < argc) {
            tap_cfg.dump_asset_catalog_path = argv[++i];
        }
        else if (strcmp(argv[i], "--tap-no-propagate-mesh") == 0) { tap_cfg.hide_propagate_mesh = false; }
        else if (strcmp(argv[i], "--tap-preview") == 0) { tap_cfg.export_previews = true; }
        else if (strcmp(argv[i], "--tap-no-preview") == 0) { tap_cfg.export_previews = false; }
        else if (strcmp(argv[i], "--tap-format") == 0 && i + 1 < argc) {
            std::string fm = argv[++i];
            if (fm == "v2") tap_cfg.export_format = 0u;
            else if (fm == "exr") tap_cfg.export_format = 1u;
            else if (fm == "both") tap_cfg.export_format = 2u;
            else {
                fprintf(stderr, "[smrast_replay] ERROR: unknown --tap-format '%s' (expected v2|exr|both)\n", fm.c_str());
                return 2;
            }
        }
        else if (strcmp(argv[i], "--save-checkpoint") == 0 && i + 1 < argc) { save_ckpt_path = argv[++i]; }
        else if (strcmp(argv[i], "--checkpoint-frame") == 0 && i + 1 < argc) { ckpt_frame_id = strtoull(argv[++i], nullptr, 10); }
        else if (strcmp(argv[i], "--load-checkpoint") == 0 && i + 1 < argc) { load_ckpt_path = argv[++i]; }
        else if (strcmp(argv[i], "--allow-partial-checkpoint") == 0) { allow_partial_ckpt = true; }
        else if (strcmp(argv[i], "--save-snapshot") == 0 && i + 1 < argc) { save_snap_path = argv[++i]; }
        else if (strcmp(argv[i], "--load-snapshot") == 0 && i + 1 < argc) { load_snap_path = argv[++i]; }
        else if (strcmp(argv[i], "--bake-init-snapshot") == 0) { bake_init_snap = true; snapshot_only = true; }
        else if (strcmp(argv[i], "--snapshot-only") == 0) { snapshot_only = true; }
        else if (strcmp(argv[i], "--no-snapshot") == 0) { no_snapshot = true; }
        else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc) { cli_workers = static_cast<uint32_t>(std::max(1ul, strtoul(argv[++i], nullptr, 10))); }
        else if (strcmp(argv[i], "--mem-budget-mb") == 0 && i + 1 < argc) { cli_mem_budget_mb = strtoull(argv[++i], nullptr, 10); }
        else if (dir.empty() && argv[i][0] != '-') { dir = argv[i]; }
    }
    if (dir.empty()) {
        print_usage();
        return 1;
    }
    while (dir.size() > 1u && dir.back() == '/') dir.pop_back();
    std::string pool_dir = smrast::replay::resolve_clip_pool_dir(dir);
    if (pool_dir != dir + "/pool") {
        printf("[smrast_replay] Using shared parent pool directory: %s\n", pool_dir.c_str());
        fflush(stdout);
    }

#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    // Keep glibc's dynamic mmap/trim threshold intact (avoid pinning arenas via M_TRIM_THRESHOLD=-1),
    // and bound arena fan-out to limit RSS bloat under multi-process farm replay.
    {
        const auto& hq = smrast::common::cached_host_quota();
        const uint32_t est_w = cli_workers ? std::clamp(cli_workers, 1u, 64u)
                                           : std::clamp(hq.effective_cpus > 1u ? (hq.effective_cpus / 2u) : 1u, 1u, 16u);
        const uint32_t arena_max = std::clamp(std::min(hq.effective_cpus, est_w + std::min(4u, est_w)), 2u, 8u);
        (void)mallopt(M_ARENA_MAX, static_cast<int>(arena_max));
    }
#endif
    ZstdDec zstd;
    if (!zstd.init()) fprintf(stderr, "[smrast_replay] WARNING: libzstd.so.1 not available\n");

    std::vector<std::string> frame_files;
    std::vector<std::string> gop_files;
    std::vector<std::string> init_chunk_files;
    if (DIR* d = opendir(dir.c_str())) {
        while (auto* e = readdir(d)) {
            std::string name = e->d_name;
            if (name.size() > 6 && name[0] == 'f' && name[1] >= '0' && name[1] <= '9' && name.find(".smcl") != std::string::npos) frame_files.push_back(name);
            else if (((name.rfind("gop_", 0) == 0) || (name.size() > 6 && name[0] == 'g' && name[1] >= '0' && name[1] <= '9')) && name.find(".smgp") != std::string::npos) gop_files.push_back(name);
            else if ((name.rfind("init_p", 0) == 0 || name.rfind("init_chunk_", 0) == 0) && name.find(".smcl") != std::string::npos) init_chunk_files.push_back(name);
        }
        closedir(d);
    }
    std::sort(frame_files.begin(), frame_files.end());
    std::sort(gop_files.begin(), gop_files.end());
    std::sort(init_chunk_files.begin(), init_chunk_files.end());

    // R3-15: If trace_manifest.json is present, cross-check listed artifacts and fail closed on stale unlisted GOPs/frames!
    {
        const std::string mpath = dir + "/trace_manifest.json";
        std::ifstream mifs(mpath);
        if (mifs) {
            std::ostringstream mss;
            mss << mifs.rdbuf();
            const std::string mbody = mss.str();
            std::unordered_set<std::string> listed;
            size_t pos = 0u;
            while ((pos = mbody.find("\"file\"", pos)) != std::string::npos) {
                pos += 6u;
                while (pos < mbody.size() && (mbody[pos] == ' ' || mbody[pos] == '\t' || mbody[pos] == ':')) pos++;
                if (pos >= mbody.size() || mbody[pos] != '"') break;
                pos++;
                size_t q = mbody.find('"', pos);
                if (q == std::string::npos) break;
                listed.insert(mbody.substr(pos, q - pos));
                pos = q + 1u;
            }
            if (!listed.empty()) {
                for (const auto& gf : gop_files) {
                    if (!listed.count(gf)) {
                        fprintf(stderr, "[smrast_replay] ERROR: stale unlisted GOP '%s' found alongside trace_manifest.json (refusing mixed-generation replay)\n", gf.c_str());
                        return 3;
                    }
                }
                for (const auto& fn : listed) {
                    struct stat ast{};
                    if (stat((dir + "/" + fn).c_str(), &ast) != 0) {
                        fprintf(stderr, "[smrast_replay] ERROR: trace_manifest.json references missing artifact '%s'\n", fn.c_str());
                        return 3;
                    }
                }
            }
        }
    }
    const bool use_gop_packs = !gop_files.empty();
    const bool truncated_by_max_frames = (!use_gop_packs && max_frames > 0 && frame_files.size() > max_frames);
    if (truncated_by_max_frames) frame_files.resize((size_t)max_frames);

    // Offline 100% Vulkan Render Mode (--render <out_dir> --icd <icd_or_loader.so>)
    if (bake_init_snap && save_snap_path.empty()) {
        save_snap_path = dir + "/init_snapshot.smsn";
    }
    if ((warmup_cache_only || (snapshot_only && !save_snap_path.empty())) && render_out.empty()) {
        render_out = "/tmp/smrast_warmup_" + std::to_string((int)getpid());
        warmup_auto_render_dir = true;
    }
    if (!render_out.empty()) {
        std::string auto_tel_path;
        if (!getenv("SMRAST_ICD_TELEMETRY_FILE") || !getenv("SMRAST_ICD_TELEMETRY_FILE")[0]) {
            auto_tel_path = "/tmp/smrast_tel_" + std::to_string((int)getpid()) + ".txt";
            setenv("SMRAST_ICD_TELEMETRY_FILE", auto_tel_path.c_str(), 1);
        }
        struct TelCleanup {
            std::string tel_p, ren_p; bool rm_ren;
            ~TelCleanup() {
                if (!tel_p.empty()) std::remove(tel_p.c_str());
                if (rm_ren && !ren_p.empty()) rmdir(ren_p.c_str());
            }
        } _tel_cleanup{auto_tel_path, render_out, warmup_auto_render_dir};
        if (warmup_cache_only) {
            setenv("SMRAST_EAGER_MODE_VARIANTS", "1", 0);
            const uint32_t eff = smrast::common::cached_host_quota().effective_cpus;
            const std::string nw = std::to_string(std::max(4u, std::min(eff, 16u)));
            setenv("SMRAST_ASYNC_COMPILE_WORKERS", nw.c_str(), 0);
            tap_cfg.enabled = false;
        }
        if (!warmup_cache_only && tap_cfg.enabled) {
            setenv("SMRAST_STRICT_NO_DROP", "1", 0);
        }
        const bool strict_no_drop_active = (getenv("SMRAST_STRICT_NO_DROP") != nullptr && atoi(getenv("SMRAST_STRICT_NO_DROP")) != 0);
        const auto warmup_t0 = std::chrono::steady_clock::now();
        if (vk_icd.empty()) { fprintf(stderr, "[smrast_replay] ERROR: --render requires --icd <libvulkan_smrast.so|libvulkan.so.1>\n"); return 1; }
        mkdir(render_out.c_str(), 0755);
        VkReplayEngine eng;
        eng.sync_mode = sync_mode;
        eng.strict_replay = strict_replay_cli;
        eng.tap_cfg = tap_cfg;
        eng.requested_workers = cli_workers;
        eng.requested_mem_budget_mb = cli_mem_budget_mb;
        if (!eng.init_asset_index()) {
            fprintf(stderr, "[smrast_replay] ERROR: aborting because --asset-index '%s' failed validation\n",
                    tap_cfg.asset_index_path.c_str());
            return 4;
        }
        if (tap_cfg.enabled) {
            printf("[smrast_replay --tap] Enabled: probe=%d gbuf=%d(rp=%d) preui=%d(rp=%d,fs=0x%llx) id_pass=%d hide=%d auto_roi=%d(%u,%u-%u,%u,z=%.3f) out=%s\n",
                   (int)tap_cfg.probe, (int)tap_cfg.gbuf_enabled, tap_cfg.gbuf_rp,
                   (int)tap_cfg.preui_enabled, tap_cfg.preui_rp, (unsigned long long)tap_cfg.preui_first_fs,
                   (int)tap_cfg.id_pass_enabled, (int)tap_cfg.dual_hide_enabled, (int)tap_cfg.auto_roi_enabled,
                   tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1, tap_cfg.roi_min_z,
                   tap_cfg.out_dir.empty() ? render_out.c_str() : tap_cfg.out_dir.c_str());
            fflush(stdout);
        }
        if (!eng.init(vk_icd, gpu_index, dir)) { fprintf(stderr, "[smrast_replay] ERROR: failed to initialize Vulkan ICD %s\n", vk_icd.c_str()); return 2; }
        if (schedule_mode_cli == "single-queue") {
            eng.schedule_single_queue = true;
        }
        if (validate_sync_graph_cli || schedule_mode_cli == "auto" || schedule_mode_cli == "single-queue") {
            smrast::sync::SyncGraph sg;
            smrast::trace::TraceScanSummary ssum{};
            if (!smrast::trace::scan_trace_dir_to_sync_graph(dir, sg, ssum)) {
                fprintf(stderr, "[smrast_replay] ERROR: sync-graph pre-scan failed: %s\n", ssum.error_detail.c_str());
                if (validate_sync_graph_cli || strict_replay_cli) return 3;
            } else {
                smrast::sync::PhysicalQueueTopology topo{};
                topo.num_hw_queues = eng.num_hw_queues;
                auto plan = sg.solve(topo);
                auto alias_dl = sg.check_capture_order_deadlocks(topo);
                printf("[smrast_replay --sync-graph] nodes=%zu ok=%d future_waits=%llu hw_queues=%u capture_alias_deadlocks=%zu\n",
                       sg.nodes().size(), (int)plan.ok, (unsigned long long)plan.cross_frame_future_waits,
                       eng.num_hw_queues, alias_dl.size());
                if (!plan.ok && (validate_sync_graph_cli || strict_replay_cli)) {
                    for (size_t di = 0; di < std::min<size_t>(plan.diagnostics.size(), 10u); ++di) {
                        fprintf(stderr, "[smrast_replay --sync-graph] DIAG: %s\n", plan.diagnostics[di].detail.c_str());
                    }
                    return 3;
                }
                if (schedule_mode_cli == "auto" && (!alias_dl.empty() || eng.num_hw_queues <= 1u)) {
                    auto sqp = sg.plan_single_queue();
                    if (sqp.ok) {
                        eng.schedule_single_queue = true;
                        printf("[smrast_replay --schedule=auto] Switched to deadlock-free single-queue schedule with barriers\n");
                    }
                }
                if (schedule_mode_cli == "single-queue") {
                    auto sqp = sg.plan_single_queue();
                    if (!sqp.ok) {
                        fprintf(stderr, "[smrast_replay --schedule=single-queue] ERROR: trace cannot be safely flattened to single queue!\n");
                        return 3;
                    }
                }
            }
        }
        eng.init_pcache(pcache_path);
        SharedBlobCache shared_cb_cache;
        SharedBlobCache shared_chunk_cache;
        eng.shared_cb_cache = &shared_cb_cache;
        eng.shared_chunk_cache = &shared_chunk_cache;

        if (warmup_cache_only) {
            // Fast metadata-only warmup: 0 VRAM allocations, 0 GPU submits; registers all pipeline dependencies
            // across init + init_p* + frames/GOPs, scans live-bound CB pipes (unless --warmup-all), and compiles
            // in parallel batches with incremental pcache saves.
            const bool has_frame_stream = (!gop_files.empty() || !frame_files.empty());
            const bool use_live_only = (!warmup_all_pipes && has_frame_stream);
            std::vector<uint64_t> live_pipe_ids;
            std::unordered_set<uint64_t> live_pipe_set;
            std::unordered_set<uint64_t> seen_cb;
            std::vector<smrast::replay::PrefetchRef> refs;
            auto scan_cb_refs = [&](const uint8_t* ptr, size_t len, size_t start_off) {
                if (!ptr || len <= start_off) return;
                refs.clear();
                smrast::replay::scan_stream_pool_refs(ptr, len, start_off, refs);
                for (const auto& r : refs) {
                    if (r.ext[0] != 'c' || r.ext[1] != 'b') continue;
                    const uint64_t ck = smrast::replay::pool_cache_key(r.h0, r.h1);
                    if (!seen_cb.insert(ck).second) continue;
                    auto b = shared_cb_cache.get_or_load(pool_dir, zstd, r.h0, r.h1, r.ext);
                    if (b) smrast::replay::scan_cb_blob_bind_pipes(b->data(), b->size(), live_pipe_ids);
                }
            };
            std::vector<uint8_t> tmp_buf;
            if (use_live_only) {
                if (use_gop_packs) {
                    std::vector<SmGopFrameEntry> gents;
                    for (const auto& gf : gop_files) {
                        tmp_buf.clear(); gents.clear();
                        if (!zstd.read_file(dir + "/" + gf, tmp_buf)) continue;
                        std::vector<SmGopBlobEntry> gblobs;
                        sm_decode_gop_pack_index(tmp_buf.data(), tmp_buf.size(), gents, &gblobs);
                        for (const auto& be : gblobs) {
                            shared_cb_cache.insert_prebuilt(be.h0, be.h1,
                                std::make_shared<std::vector<uint8_t>>(tmp_buf.data() + be.raw_off, tmp_buf.data() + be.raw_off + be.raw_len));
                        }
                        for (const auto& ge : gents) {
                            if (ge.raw_len >= 28u && static_cast<size_t>(ge.raw_off) + ge.raw_len <= tmp_buf.size()) {
                                scan_cb_refs(tmp_buf.data() + ge.raw_off, ge.raw_len, 28u);
                            }
                        }
                    }
                } else {
                    for (const auto& ff : frame_files) {
                        tmp_buf.clear();
                        if (!zstd.read_file(dir + "/" + ff, tmp_buf)) continue;
                        scan_cb_refs(tmp_buf.data(), tmp_buf.size(), 28u);
                    }
                }
                if (live_pipe_ids.size() > 1u) {
                    std::sort(live_pipe_ids.begin(), live_pipe_ids.end());
                    live_pipe_ids.erase(std::unique(live_pipe_ids.begin(), live_pipe_ids.end()), live_pipe_ids.end());
                }
                live_pipe_set.reserve(live_pipe_ids.size());
                for (uint64_t pid : live_pipe_ids) live_pipe_set.insert(pid);
            }

            eng.warmup_metadata_only = true;
            eng.warmup_live_pipe_filter = use_live_only ? &live_pipe_set : nullptr;
            size_t dummy_rendered = 0;
            auto exec_meta_pkt = [&](const uint8_t* ptr, size_t len, size_t hdr_bytes) -> bool {
                if (!ptr || len < hdr_bytes) return false;
                Cursor mc{ptr, len, hdr_bytes, true};
                return eng.exec_stream(mc, pool_dir, zstd, "", 0, dummy_rendered);
            };
            std::string ipath0 = dir + "/init.smcl.zst";
            struct stat ist0{};
            if (stat(ipath0.c_str(), &ist0) != 0) ipath0 = dir + "/init.smcl";
            const bool warmup_has_init = (stat(ipath0.c_str(), &ist0) == 0) || !init_chunk_files.empty();
            if (stat(ipath0.c_str(), &ist0) == 0) {
                tmp_buf.clear();
                if (!zstd.read_file(ipath0, tmp_buf) || !exec_meta_pkt(tmp_buf.data(), tmp_buf.size(), 16u)) {
                    fprintf(stderr, "[smrast_replay --warmup] ERROR: failed scanning %s\n", ipath0.c_str());
                    return 2;
                }
            } else if (!warmup_has_init) {
                const std::string warm_snap = dir + "/snapshot.smsn";
                struct stat wst{};
                if (stat(warm_snap.c_str(), &wst) == 0 && smrast::replay::is_replay_snapshot_file(warm_snap)) {
                    smrast::replay::SnapshotReader sr;
                    smrast::replay::SnapshotHeader shdr{};
                    std::string serr;
                    if (!sr.open(warm_snap, zstd, shdr, &serr)) {
                        fprintf(stderr, "[smrast_replay --warmup] ERROR: failed opening %s: %s\n", warm_snap.c_str(), serr.c_str());
                        return 2;
                    }
                    smrast::replay::SnapshotSectionView sec;
                    bool seof = false;
                    while (!seof) {
                        if (!sr.next_section(sec, seof, &serr)) {
                            fprintf(stderr, "[smrast_replay --warmup] ERROR: failed reading %s: %s\n", warm_snap.c_str(), serr.c_str());
                            return 2;
                        }
                        if (sec.tag == smrast::replay::kSnapSecObjStream && !sec.data.empty()) {
                            if (!exec_meta_pkt(sec.data.data(), sec.data.size(), 0u)) {
                                fprintf(stderr, "[smrast_replay --warmup] ERROR: failed scanning OBJS in %s\n", warm_snap.c_str());
                                return 2;
                            }
                            break;
                        }
                    }
                    sr.close();
                }
            }
            for (const auto& icfn : init_chunk_files) {
                tmp_buf.clear();
                if (!zstd.read_file(dir + "/" + icfn, tmp_buf) || !exec_meta_pkt(tmp_buf.data(), tmp_buf.size(), 16u)) {
                    fprintf(stderr, "[smrast_replay --warmup] ERROR: failed scanning %s\n", icfn.c_str());
                    return 2;
                }
            }
            if (use_gop_packs) {
                std::vector<SmGopFrameEntry> gents;
                for (const auto& gf : gop_files) {
                    tmp_buf.clear(); gents.clear();
                    if (!zstd.read_file(dir + "/" + gf, tmp_buf)) continue;
                    sm_decode_gop_pack_index(tmp_buf.data(), tmp_buf.size(), gents);
                    for (const auto& ge : gents) {
                        if (ge.raw_len >= 28u && static_cast<size_t>(ge.raw_off) + ge.raw_len <= tmp_buf.size()) {
                            (void)exec_meta_pkt(tmp_buf.data() + ge.raw_off, ge.raw_len, 28u);
                        }
                    }
                }
            } else {
                for (const auto& ff : frame_files) {
                    tmp_buf.clear();
                    if (!zstd.read_file(dir + "/" + ff, tmp_buf)) continue;
                    (void)exec_meta_pkt(tmp_buf.data(), tmp_buf.size(), 28u);
                }
            }
            eng.warmup_metadata_only = false;
            eng.warmup_live_pipe_filter = nullptr;

            const uint32_t w_th = std::max(1u, std::min(eng.host_quota.effective_cpus, 16u));
            const size_t total_lazy = eng.lazy_pipes.size();
            const size_t live_cands = use_live_only ? live_pipe_ids.size() : total_lazy;
            const uint32_t compiled_lazy = eng.warmup_compile_all_lazy_pipes(
                w_th, pool_dir, zstd, use_live_only ? &live_pipe_ids : nullptr, /*flush_every=*/32u);
            eng.save_pcache();
            eng.shutdown_icd_async_and_save(/*drain_queue=*/true);
            const double warmup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - warmup_t0).count();
            const char* tel_env = getenv("SMRAST_ICD_TELEMETRY_FILE");
            const auto icd_tel = (tel_env && tel_env[0]) ? smrast::common::read_icd_telemetry_file(tel_env) : smrast::common::IcdTelemetry{};
            const auto croot = smrast::common::resolve_cache_root(sm_config().shader_cache_dir);
            const std::string eff_cdir = icd_tel.present && !icd_tel.shader_cache_dir.empty() ? icd_tel.shader_cache_dir : croot.dir;
            const bool eff_ceph = icd_tel.present ? icd_tel.shader_cache_ephemeral : croot.is_ephemeral;
            const std::string eff_abi = icd_tel.present && !icd_tel.compiler_abi.empty() ? icd_tel.compiler_abi : SMRAST_COMPILER_ABI_SRC_SHA;
            printf("[smrast_replay --warmup-cache-only] DONE! mode=%s metadata_only=1 live_cands=%zu lazy=%u/%zu total_compiled=%llu wall_ms=%.1f ptx_jit_ms=%.1f first10_ms=%.1f cache=%s (ephemeral=%d)\n",
                   use_live_only ? "live-only" : "all", live_cands, compiled_lazy, total_lazy,
                   (unsigned long long)eng.stat_pipes_compiled, warmup_ms,
                   icd_tel.ptx_jit_ms, eng.first_10_pipes_compile_ms, eff_cdir.c_str(), (int)eff_ceph);
            if (!mfr_json.empty()) {
                if (FILE* jf = fopen(mfr_json.c_str(), "w")) {
                    fprintf(jf, "{\n  \"warmup_cache_only\": true,\n  \"warmup_metadata_only\": true,\n  \"warmup_live_only\": %s,\n  \"warmup_live_candidates\": %zu,\n  \"gpu\": \"%s\",\n  \"device_uuid\": \"%s\",\n  \"driver_version_str\": \"%s\",\n  \"icd_kind\": \"%s\",\n  \"warmup_lazy_total\": %zu,\n  \"warmup_pipes_compiled\": %u,\n  \"warmup_wall_ms\": %.4f,\n  \"ptx_jit_ms\": %.4f,\n  \"ptx_cubin_hits\": %u,\n  \"ptx_cubin_misses\": %u,\n  \"first_10_pipes_compile_ms\": %.4f,\n  \"shader_cache_dir\": \"%s\",\n  \"shader_cache_ephemeral\": %s,\n  \"compiler_abi\": \"%s\"\n}\n",
                            use_live_only ? "true" : "false", live_cands,
                            smrast::common::json_escape_basic(eng.gpu_name).c_str(),
                            eng.device_uuid_hex.c_str(), eng.driver_version_str.c_str(),
                            eng.caps.is_sw_icd ? "sw" : "hw",
                            total_lazy, compiled_lazy, warmup_ms,
                            icd_tel.ptx_jit_ms, icd_tel.ptx_cubin_hits, icd_tel.ptx_cubin_misses,
                            eng.first_10_pipes_compile_ms,
                            smrast::common::json_escape_basic(eff_cdir).c_str(),
                            eff_ceph ? "true" : "false", eff_abi.c_str());
                    fclose(jf);
                }
            }
            return 0;
        }

        auto prescan_init_pipes = [&](const std::vector<uint8_t>& pkt) {
            eng.init_chunk_bind_pipes.clear();
            std::vector<smrast::replay::PrefetchRef> refs;
            smrast::replay::scan_stream_pool_refs(pkt.data(), pkt.size(), 16u, refs);
            if (refs.empty()) return;
            std::unordered_set<uint64_t> seen_cb;
            seen_cb.reserve(refs.size());
            for (const auto& r : refs) {
                if (r.ext[0] != 'c' || r.ext[1] != 'b') continue;
                const uint64_t ck = smrast::replay::pool_cache_key(r.h0, r.h1);
                if (!seen_cb.insert(ck).second) continue;
                auto b = shared_cb_cache.get_or_load(pool_dir, zstd, r.h0, r.h1, r.ext);
                if (b) smrast::replay::scan_cb_blob_bind_pipes(b->data(), b->size(), eng.init_chunk_bind_pipes);
            }
            if (eng.init_chunk_bind_pipes.size() > 1u) {
                std::sort(eng.init_chunk_bind_pipes.begin(), eng.init_chunk_bind_pipes.end());
                eng.init_chunk_bind_pipes.erase(
                    std::unique(eng.init_chunk_bind_pipes.begin(), eng.init_chunk_bind_pipes.end()),
                    eng.init_chunk_bind_pipes.end());
            }
        };
        // R3-17: Compute real content SHA-256 over init packets (+ first frame header) BEFORE init replay
        // so both full init snapshots (SMSN01) and GOP checkpoints (SMCK01) verify trace identity fail-closed!
        {
            std::string fp_acc;
            auto hash_file_into = [&](const std::string& p) {
                std::ifstream ifs(p, std::ios::binary);
                if (!ifs) return;
                std::vector<uint8_t> head(65536u);
                ifs.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()));
                const auto got = static_cast<size_t>(ifs.gcount());
                ifs.seekg(0, std::ios::end);
                const uint64_t fsz = static_cast<uint64_t>(std::max<std::streamoff>(0, ifs.tellg()));
                fp_acc += smrast::common::sha256_hex(smrast::common::sha256_bytes(head.data(), got));
                fp_acc += ":" + std::to_string(static_cast<unsigned long long>(fsz)) + "|";
            };
            std::string ip0 = dir + "/init.smcl.zst";
            struct stat ist0{};
            if (stat(ip0.c_str(), &ist0) != 0) ip0 = dir + "/init.smcl";
            if (stat(ip0.c_str(), &ist0) == 0) hash_file_into(ip0);
            for (const auto& ic : init_chunk_files) hash_file_into(dir + "/" + ic);
            if (!gop_files.empty()) hash_file_into(dir + "/" + gop_files.front());
            else if (!frame_files.empty()) hash_file_into(dir + "/" + frame_files.front());
            eng.trace_content_sha256 = smrast::common::sha256_hex(
                smrast::common::sha256_bytes(reinterpret_cast<const uint8_t*>(fp_acc.data()), fp_acc.size()));
        }

        // If --load-checkpoint points to a full SMSN01 snapshot, route it seamlessly to snapshot restore!
        if (load_snap_path.empty() && !load_ckpt_path.empty() && smrast::replay::is_replay_snapshot_file(load_ckpt_path)) {
            load_snap_path = load_ckpt_path;
            load_ckpt_path.clear();
        }
        // If --save-checkpoint is used at the init boundary (no --checkpoint-frame or frame 0), save full SMSN01 snapshot!
        if (save_snap_path.empty() && !save_ckpt_path.empty() && (ckpt_frame_id == UINT64_MAX || ckpt_frame_id == 0ull)) {
            save_snap_path = save_ckpt_path;
            save_ckpt_path.clear();
        }

        size_t rendered = 0;
        uint64_t ckpt_skip_until_fid = UINT64_MAX;
        bool restored_from_snapshot = false;

        struct stat init_st0{}, init_st1{}, mid_snap_st{};
        const bool has_init_files =
            (stat((dir + "/init.smcl.zst").c_str(), &init_st0) == 0) ||
            (stat((dir + "/init.smcl").c_str(), &init_st1) == 0) ||
            !init_chunk_files.empty();
        const std::string mid_snap_path = dir + "/snapshot.smsn";
        const bool has_mid_snap = (stat(mid_snap_path.c_str(), &mid_snap_st) == 0);

        // Auto-detect mid-session snapshot clip (<clip_dir>/snapshot.smsn) fail-closed!
        if (load_snap_path.empty() && load_ckpt_path.empty() && save_snap_path.empty() &&
            save_ckpt_path.empty() && has_mid_snap) {
            smrast::replay::SnapshotHeader mhdr{};
            std::string merr;
            const bool valid_magic = smrast::replay::is_replay_snapshot_file(mid_snap_path);
            const bool hdr_parsed = valid_magic && smrast::replay::inspect_replay_snapshot_header(mid_snap_path, mhdr, &merr);
            const bool is_mid_hdr = hdr_parsed && smrast::replay::is_mid_session_snapshot_header(mhdr);
            if (!has_init_files || is_mid_hdr) {
                if (no_snapshot) {
                    if (!has_init_files) {
                        fprintf(stderr, "[smrast_replay --snapshot] ERROR: --no-snapshot specified on mid-session clip %s with no init.smcl* fallback\n",
                                mid_snap_path.c_str());
                        return 3;
                    }
                } else {
                    if (!valid_magic || !hdr_parsed) {
                        fprintf(stderr, "[smrast_replay --snapshot] ERROR: invalid mid-session snapshot %s (%s)\n",
                                mid_snap_path.c_str(), merr.empty() ? "bad SMSN01 magic" : merr.c_str());
                        return 3;
                    }
                    uint64_t sfid = 0ull;
                    bool is_mid_restored = false;
                    if (!eng.restore_init_snapshot(mid_snap_path, pool_dir, zstd, sfid, &merr, &is_mid_restored)) {
                        fprintf(stderr, "[smrast_replay --snapshot] ERROR: mid-session snapshot restore failed (%s): %s\n",
                                mid_snap_path.c_str(), merr.c_str());
                        return 3;
                    }
                    restored_from_snapshot = true;
                    // Mid-session snapshots capture state BEFORE clip frames f000001..fNNNNNN, so never skip clip frames!
                    if (!is_mid_restored && has_init_files && sfid > 0ull) ckpt_skip_until_fid = sfid;
                    printf("[smrast_replay --snapshot] Auto-loaded mid-session snapshot %s (snap_fid=%llu, clip_frames=%zu, gop_packs=%zu)\n",
                           mid_snap_path.c_str(), (unsigned long long)sfid, frame_files.size(), gop_files.size());
                    fflush(stdout);
                }
            }
        }

        // Auto-detect validated <dir>/init_snapshot.smsn when no explicit snapshot/checkpoint override is set
        if (!restored_from_snapshot && load_snap_path.empty() && load_ckpt_path.empty() && save_snap_path.empty() &&
            save_ckpt_path.empty() && !no_snapshot) {
            const std::string auto_snap = dir + "/init_snapshot.smsn";
            struct stat ast{};
            if (stat(auto_snap.c_str(), &ast) == 0 && smrast::replay::is_replay_snapshot_file(auto_snap)) {
                smrast::replay::SnapshotHeader ahdr{};
                std::string aerr;
                const std::string cur_icd = eng.caps.is_sw_icd ? "sw" : "hw";
                const bool hdr_ok = smrast::replay::inspect_replay_snapshot_header(auto_snap, ahdr, &aerr) &&
                    (smrast::replay::is_mid_session_snapshot_header(ahdr) || ahdr.trace_digest_sha256 == eng.trace_content_sha256) &&
                    (ahdr.icd_kind == cur_icd) &&
                    (ahdr.device_uuid_hex.empty() || eng.device_uuid_hex.empty() || ahdr.device_uuid_hex == eng.device_uuid_hex) &&
                    ((ahdr.driver_version_str.empty() || eng.driver_version_str.empty() || ahdr.driver_version_str == eng.driver_version_str) &&
                     (ahdr.driver_version == 0u || eng.driver_version == 0u || ahdr.driver_version == eng.driver_version));
                if (hdr_ok) {
                    if (smrast::replay::verify_replay_snapshot_file(auto_snap, ahdr, &aerr)) {
                        uint64_t sfid = 0ull;
                        bool is_mid_restored = false;
                        if (!eng.restore_init_snapshot(auto_snap, pool_dir, zstd, sfid, &aerr, &is_mid_restored)) {
                            fprintf(stderr, "[smrast_replay --snapshot] ERROR: auto snapshot restore failed (%s): %s\n",
                                    auto_snap.c_str(), aerr.c_str());
                            return 3;
                        }
                        restored_from_snapshot = true;
                        if (!is_mid_restored && sfid > 0ull) ckpt_skip_until_fid = sfid;
                        printf("[smrast_replay --snapshot] Auto-loaded validated init snapshot %s\n", auto_snap.c_str());
                    } else {
                        fprintf(stderr, "[smrast_replay --snapshot] WARN: ignoring corrupt auto snapshot %s (%s); falling back to full init replay\n",
                                auto_snap.c_str(), aerr.c_str());
                        if (eng.strict_replay) return 3;
                    }
                } else {
                    fprintf(stderr, "[smrast_replay --snapshot] WARN: ignoring incompatible auto snapshot %s (%s); falling back to full init replay\n",
                            auto_snap.c_str(), aerr.empty() ? "trace/device/driver mismatch" : aerr.c_str());
                }
            }
        }

        if (!load_snap_path.empty()) {
            std::string serr;
            uint64_t sfid = 0ull;
            bool is_mid_restored = false;
            if (!eng.restore_init_snapshot(load_snap_path, pool_dir, zstd, sfid, &serr, &is_mid_restored)) {
                fprintf(stderr, "[smrast_replay] ERROR: --load-snapshot %s failed: %s\n",
                        load_snap_path.c_str(), serr.c_str());
                return 3;
            }
            restored_from_snapshot = true;
            if (!is_mid_restored && sfid > 0ull) ckpt_skip_until_fid = sfid;
        }

        if (!restored_from_snapshot) {
            if (!save_snap_path.empty()) {
                eng.snapshot_recording = true;
            }
            std::string init_path = dir + "/init.smcl.zst";
            struct stat st{};
            if (stat(init_path.c_str(), &st) != 0) init_path = dir + "/init.smcl";
            if (stat(init_path.c_str(), &st) == 0) {
                std::vector<uint8_t> init_pkt;
                if (!zstd.read_file(init_path, init_pkt) || init_pkt.size() < 16) {
                    fprintf(stderr, "[smrast_replay] ERROR: unreadable %s\n", init_path.c_str());
                    return 2;
                }
                Cursor ic{init_pkt.data(), init_pkt.size(), 0, true};
                uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
                if (im != 0x003230494C434D53ull || iv != 2u) {
                    fprintf(stderr, "[smrast_replay] ERROR: bad init.smcl header\n");
                    return 2;
                }
                prescan_init_pipes(init_pkt);
                if (!eng.exec_stream(ic, pool_dir, zstd, "", 0, rendered)) {
                    fprintf(stderr, "[smrast_replay] ERROR: failed replaying init.smcl\n");
                    return 2;
                }
            }
            size_t init_ci = 0;
            for (const auto& icfn : init_chunk_files) {
                std::vector<uint8_t> ipkt;
                std::string ipath = dir + "/" + icfn;
                if (!zstd.read_file(ipath, ipkt) || ipkt.size() < 16) {
                    fprintf(stderr, "[smrast_replay] ERROR: unreadable %s\n", ipath.c_str());
                    return 2;
                }
                Cursor ic{ipkt.data(), ipkt.size(), 0, true};
                uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
                if (im != 0x003230494C434D53ull || iv != 2u) {
                    fprintf(stderr, "[smrast_replay] ERROR: bad header in %s\n", ipath.c_str());
                    return 2;
                }
                prescan_init_pipes(ipkt);
                if (!eng.exec_stream(ic, pool_dir, zstd, "", 0, rendered)) {
                    fprintf(stderr, "[smrast_replay] ERROR: failed replaying %s\n", ipath.c_str());
                    return 2;
                }
                init_ci++;
                if (init_ci == 1 || (init_ci % 10u) == 0u || init_ci == init_chunk_files.size()) {
                    printf("[smrast_replay --init] chunk %zu/%zu (%s): mq=%llu pending_reord=%zu unres=%zu\n",
                           init_ci, init_chunk_files.size(), icfn.c_str(),
                           (unsigned long long)eng.stat_mq_submits, eng.mq_reorderer.pending_count(), eng.dag_tracker.unresolved_count());
                    fflush(stdout);
                }
            }
        }
        eng.init_chunk_bind_pipes.clear();
        eng.mark_init_phase_complete();
#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
        if (eng.resource_plan.tight_budget) (void)malloc_trim(0);
#endif
        printf("[smrast_replay --render] Reconstructed init objects (init_chunks=%zu, from_snapshot=%d): mems=%zu bufs=%zu imgs=%zu views=%zu mods=%zu pipes=%zu dss=%zu\n",
               init_chunk_files.size(), (int)restored_from_snapshot, eng.mems.size(), eng.bufs.size(), eng.imgs.size(), eng.views.size(), eng.mods.size(), eng.pipes.size(), eng.dss.size());
        fflush(stdout);

        if (!save_snap_path.empty() && (ckpt_frame_id == UINT64_MAX || ckpt_frame_id == 0ull)) {
            std::string serr;
            if (!eng.export_init_snapshot(save_snap_path, 0ull, static_cast<uint32_t>(init_chunk_files.size()), &serr)) {
                fprintf(stderr, "[smrast_replay] ERROR: --save-snapshot %s failed: %s\n",
                        save_snap_path.c_str(), serr.c_str());
                return 3;
            }
            eng.snapshot_recording = false;
            eng.snap_tracker.clear();
            if (snapshot_only) {
                eng.save_pcache();
                return 0;
            }
        }

        if (!load_ckpt_path.empty()) {
            std::string lerr;
            uint64_t cfid = 0u;
            if (!eng.restore_gop_checkpoint(load_ckpt_path, cfid, &lerr, allow_partial_ckpt)) {
                fprintf(stderr, "[smrast_replay] ERROR: --load-checkpoint %s failed: %s\n",
                        load_ckpt_path.c_str(), lerr.c_str());
                return 3;
            }
            ckpt_skip_until_fid = cfid;
            printf("[smrast_replay] Restored GOP checkpoint at fid=%llu from %s (resuming at fid > %llu)\n",
                   (unsigned long long)cfid, load_ckpt_path.c_str(), (unsigned long long)cfid);
        }

        std::unique_ptr<FramePrefetcher> prefetcher;
        std::unique_ptr<GopPrefetcher> gop_prefetcher;
        if (!sync_mode) {
            if (use_gop_packs) {
                gop_prefetcher = std::make_unique<GopPrefetcher>(dir, pool_dir, zstd, gop_files, shared_cb_cache, shared_chunk_cache, std::max<size_t>(1u, eng.resource_plan.gop_prefetch_workers));
            } else if (frame_files.size() > 1) {
                prefetcher = std::make_unique<FramePrefetcher>(dir, pool_dir, zstd, frame_files, shared_cb_cache, shared_chunk_cache, std::max<size_t>(1u, eng.resource_plan.prefetch_workers));
            }
        }
        // Sync-mode GOP unpacking cursor
        size_t sync_gop_idx = 0;
        std::vector<uint8_t> sync_gop_buf;
        std::vector<SmGopFrameEntry> sync_gop_entries;
        size_t sync_gop_entry_pos = 0;

        size_t fi = 0;
        uint64_t reported_tap_writer_errors = 0ull;
        std::vector<std::pair<uint64_t, double>> bench_ms;
        std::vector<std::pair<uint64_t, double>> bench_full_ms;
        bool bench_started = false;
        std::chrono::steady_clock::time_point bench_wall_t0;
        double bench_wall_ms = 0.0;
        double bench_full_wall_ms = 0.0;
        double bench_dump_ms_total = 0.0;
        double prof_prefetch_wait_ms = 0.0;
        double b_mem0 = 0.0, b_ds0 = 0.0, b_cb0 = 0.0, b_sub0 = 0.0, b_wait0 = 0.0, b_io0 = 0.0;
        double b_tfz0 = 0.0, b_trs0 = 0.0, b_thw0 = 0.0, b_pipe0 = 0.0;
        uint64_t b_drains0 = 0, b_batches0 = 0, b_scopies0 = 0, b_sbytes0 = 0, b_dsren0 = 0;
        double b_mem1 = 0.0, b_ds1 = 0.0, b_cb1 = 0.0, b_sub1 = 0.0, b_wait1 = 0.0, b_io1 = 0.0;
        double b_tfz1 = 0.0, b_trs1 = 0.0, b_thw1 = 0.0, b_pipe1 = 0.0;
        uint64_t b_drains1 = 0, b_batches1 = 0, b_scopies1 = 0, b_sbytes1 = 0, b_dsren1 = 0;

        for (size_t idx = 0; ; ++idx) {
            if (max_frames > 0 && fi >= max_frames) break;
            if (!use_gop_packs && idx >= frame_files.size()) break;
            std::shared_ptr<PrefetchedFrame> pf;
            std::vector<uint8_t> sync_pkt;
            const uint8_t* pkt_ptr = nullptr;
            size_t pkt_len = 0;
            auto it0 = std::chrono::steady_clock::now();
            if (gop_prefetcher) {
                pf = gop_prefetcher->take_next();
                if (!pf) break;
                if (!pf->valid) continue;
                pkt_ptr = pf->data();
                pkt_len = pf->size();
            } else if (use_gop_packs) {
                while (sync_gop_entry_pos >= sync_gop_entries.size()) {
                    if (sync_gop_idx >= gop_files.size()) break;
                    sync_gop_buf.clear();
                    sync_gop_entries.clear();
                    sync_gop_entry_pos = 0;
                    if (zstd.read_file(dir + "/" + gop_files[sync_gop_idx++], sync_gop_buf)) {
                        std::vector<SmGopBlobEntry> sync_gblobs;
                        sm_decode_gop_pack_index(sync_gop_buf.data(), sync_gop_buf.size(), sync_gop_entries, &sync_gblobs);
                        for (const auto& be : sync_gblobs) {
                            shared_cb_cache.insert_prebuilt(be.h0, be.h1,
                                std::make_shared<std::vector<uint8_t>>(sync_gop_buf.data() + be.raw_off, sync_gop_buf.data() + be.raw_off + be.raw_len));
                        }
                    }
                }
                if (sync_gop_entry_pos >= sync_gop_entries.size()) break;
                const auto& ge = sync_gop_entries[sync_gop_entry_pos++];
                if (ge.raw_len < 28u || static_cast<size_t>(ge.raw_off) + ge.raw_len > sync_gop_buf.size()) {
                    eng.stat_decode_errors++;
                    fprintf(stderr, "[smrast_replay] ERROR: corrupt GOP frame entry idx=%zu (off=%u len=%u)\n", idx, ge.raw_off, ge.raw_len);
                    if (eng.strict_replay) break;
                    continue;
                }
                pkt_ptr = sync_gop_buf.data() + ge.raw_off;
                pkt_len = ge.raw_len;
            } else if (prefetcher) {
                pf = prefetcher->take(idx);
                if (!pf || !pf->valid) {
                    eng.stat_decode_errors++;
                    fprintf(stderr, "[smrast_replay] ERROR: failed prefetching frame idx=%zu\n", idx);
                    if (eng.strict_replay) break;
                    continue;
                }
                pkt_ptr = pf->data();
                pkt_len = pf->size();
            } else {
                if (!zstd.read_file(dir + "/" + frame_files[idx], sync_pkt) || sync_pkt.size() < 28) {
                    eng.stat_decode_errors++;
                    fprintf(stderr, "[smrast_replay] ERROR: failed reading frame %s\n", frame_files[idx].c_str());
                    if (eng.strict_replay) break;
                    continue;
                }
                pkt_ptr = sync_pkt.data();
                pkt_len = sync_pkt.size();
            }
            prof_prefetch_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - it0).count();

            Cursor fc{pkt_ptr, pkt_len, 0, true};
            uint64_t magic = fc.u64(), fid = fc.u64(); (void)fc.u32(); (void)fc.u32(); (void)fc.u32();
            if (magic != 0x0031304C434D53ull) {
                eng.stat_decode_errors++;
                fprintf(stderr, "[smrast_replay] ERROR: bad frame magic 0x%llx at idx=%zu\n", (unsigned long long)magic, idx);
                if (eng.strict_replay) break;
                continue;
            }
            if (ckpt_skip_until_fid != UINT64_MAX && fid <= ckpt_skip_until_fid) {
                continue;
            }

            if (!bench_started && bench_hi >= bench_lo && bench_hi > 0 && fid >= bench_lo && fid <= bench_hi) {
                // Drain prior frames cleanly before starting bench wall clock so timing is 100% honest!
                eng.drain_all_gpu(VkReplayEngine::DrainReason::BenchBegin);
                eng.flush_gpu_ts_samples();
                eng.reset_gpu_ts_samples();
                eng.in_steady_state = true;
                bench_started = true;
                bench_wall_t0 = std::chrono::steady_clock::now();
                b_mem0 = eng.prof_mem_ms; b_ds0 = eng.prof_ds_ms; b_cb0 = eng.prof_cb_rec_ms;
                b_sub0 = eng.prof_submit_ms; b_wait0 = eng.prof_wait_ms; b_io0 = prof_prefetch_wait_ms;
                b_tfz0 = eng.prof_tap_freeze_ms; b_trs0 = eng.prof_tap_resolve_ms; b_thw0 = eng.prof_tap_harvest_wait_ms;
                b_drains0 = eng.stat_drains; b_batches0 = eng.stat_batches_submitted;
                b_scopies0 = eng.stat_staging_copies; b_sbytes0 = eng.stat_staging_bytes;
                b_pipe0 = eng.prof_pipe_ms; b_dsren0 = eng.ds_renamer.stat_renames;
            }

            double dump_ms = 0.0;
            auto ft0 = std::chrono::steady_clock::now();
            eng.cur_bench_fid = fid;
            eng.cur_prefetched = pf.get();
            if (pf && !pf->bind_pipe_ids.empty() && !eng.lazy_pipes.empty()) {
                const uint32_t p_th = std::clamp<uint32_t>(eng.host_quota.effective_cpus / 2u, 4u, 16u);
                eng.precompile_lazy_pipe_subset(pf->bind_pipe_ids, p_th, pool_dir, zstd);
            }
            eng.begin_frame();
            bool want_tap_frame = false;
            if (eng.tap_cfg.enabled) {
                if (!dump_set.empty()) want_tap_frame = (dump_set.count(fid) != 0);
                else if (dump_from != UINT64_MAX && fid >= dump_from) want_tap_frame = true;
            }
            eng.tap_begin_frame(fid, want_tap_frame);
            if (!eng.exec_stream(fc, pool_dir, zstd, render_out, fid, rendered, dump_from,
                                 dump_set.empty() ? nullptr : &dump_set, &dump_ms)) {
                eng.stat_decode_errors++;
                fprintf(stderr, "[smrast_replay] ERROR: exec_stream failed at fid=%llu\n", (unsigned long long)fid);
                if (eng.strict_replay) { eng.cur_prefetched = nullptr; break; }
            }
            eng.cur_prefetched = nullptr;
            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ft0).count();
            if (bench_hi >= bench_lo && bench_hi > 0 && fid >= bench_lo && fid <= bench_hi) {
                bench_ms.push_back({fid, std::max(0.001, total_ms - dump_ms)});
                bench_full_ms.push_back({fid, std::max(0.001, total_ms)});
                bench_dump_ms_total += dump_ms;
                if (fid == bench_hi) {
                    eng.in_steady_state = false;
                    // Drain all in-flight GPU work for bench_hi before stopping bench wall clock!
                    eng.drain_all_gpu(VkReplayEngine::DrainReason::BenchEnd);
                    bench_full_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bench_wall_t0).count();
                    eng.flush_gpu_ts_samples();
                    eng.bench_gpu_ts_summary = smrast::common::sm_summarize_gpu_ts_intervals(eng.bench_gpu_ts_intervals, bench_ms.size());
                    eng.refresh_memory_budget();
                    bench_wall_ms = std::max(0.001, bench_full_wall_ms - bench_dump_ms_total);
                    b_mem1 = eng.prof_mem_ms; b_ds1 = eng.prof_ds_ms; b_cb1 = eng.prof_cb_rec_ms;
                    b_sub1 = eng.prof_submit_ms; b_wait1 = eng.prof_wait_ms; b_io1 = prof_prefetch_wait_ms;
                    b_tfz1 = eng.prof_tap_freeze_ms; b_trs1 = eng.prof_tap_resolve_ms; b_thw1 = eng.prof_tap_harvest_wait_ms;
                    b_drains1 = eng.stat_drains; b_batches1 = eng.stat_batches_submitted;
                    b_scopies1 = eng.stat_staging_copies; b_sbytes1 = eng.stat_staging_bytes;
                    b_pipe1 = eng.prof_pipe_ms; b_dsren1 = eng.ds_renamer.stat_renames;
                }
            }
            const bool dumped_this_frame = !dump_set.empty() && dump_set.count(fid) != 0 &&
                                           (!render_out.empty() || eng.tap_cfg.enabled);
            if (smrast::replay::should_flush_dump_segment(dumped_this_frame, fid, dump_set, eng.device_lost, eng.in_steady_state)) {
                if (!eng.flush_all_pending_tap_epochs()) {
                    fprintf(stderr, "[smrast_replay] ERROR: segment-end tap/present flush failed at fid=%llu\n",
                            (unsigned long long)fid);
                    if (eng.strict_replay) { fi++; break; }
                }
                if (!eng.tap_writer.flush_and_check()) {
                    const uint64_t cur_err = eng.tap_writer.error_count();
                    if (cur_err > reported_tap_writer_errors) {
                        eng.stat_decode_errors += (cur_err - reported_tap_writer_errors);
                        reported_tap_writer_errors = cur_err;
                    }
                    fprintf(stderr, "[smrast_replay] ERROR: AsyncTapWriter reported %llu errors at segment end fid=%llu (last=%s)\n",
                            (unsigned long long)cur_err, (unsigned long long)fid, eng.tap_writer.last_error().c_str());
                    if (eng.strict_replay) { fi++; break; }
                }
            }
            fi++;
            if (eng.device_lost) {
                fprintf(stderr, "[smrast_replay] ABORTING: VK_ERROR_DEVICE_LOST at fid=%llu\n", (unsigned long long)fid);
                break;
            }
            if (!save_snap_path.empty() && ckpt_frame_id != UINT64_MAX && ckpt_frame_id > 0ull && fid == ckpt_frame_id) {
                std::string serr;
                if (!eng.export_init_snapshot(save_snap_path, fid, static_cast<uint32_t>(init_chunk_files.size()), &serr)) {
                    fprintf(stderr, "[smrast_replay] ERROR: --save-snapshot %s at fid=%llu failed: %s\n",
                            save_snap_path.c_str(), (unsigned long long)fid, serr.c_str());
                    return 3;
                }
                eng.snapshot_recording = false;
                eng.snap_tracker.clear();
                if (snapshot_only) { break; }
            }
            if (!save_ckpt_path.empty() && fid == ckpt_frame_id) {
                std::string cerr;
                if (!eng.export_gop_checkpoint(save_ckpt_path, fid, &cerr)) {
                    fprintf(stderr, "[smrast_replay] ERROR: export_gop_checkpoint(%s) failed: %s\n",
                            save_ckpt_path.c_str(), cerr.c_str());
                    if (eng.strict_replay) return 3;
                } else {
                    printf("[smrast_replay] Saved GOP checkpoint at fid=%llu -> %s\n",
                           (unsigned long long)fid, save_ckpt_path.c_str());
                }
            }
            if (fi == 1 || (fi % 16) == 0) eng.refresh_memory_budget();
            if (fi == 1 || (fi % 50) == 0) {
                printf("[smrast_replay --render] Progress: %zu/%zu frames (fid=%llu, pipes=%llu/%llu, mems=%zu, bda_exact=%llu, bda_reloc=%llu, rendered=%zu)\n",
                       fi, use_gop_packs ? (gop_files.size() * 32u) : frame_files.size(), (unsigned long long)fid,
                       (unsigned long long)eng.stat_pipes_compiled, (unsigned long long)eng.stat_pipes_deferred,
                       eng.mems.size(), (unsigned long long)eng.stat_bda_exact, (unsigned long long)eng.stat_bda_reloc, rendered);
                fflush(stdout);
            }
            if (bench_hi > 0 && fid >= bench_hi && (dump_set.empty() || fid >= dump_set_max)) {
                break;
            }
            if (bench_hi == 0 && eng.tap_cfg.enabled && !dump_set.empty() && fid >= dump_set_max) {
                break;
            }
        }
        if (eng.mq_reorderer.pending_count() > 0u) {
            auto diags = eng.mq_reorderer.diagnose_stuck();
            eng.sync_faulted = true;
            fprintf(stderr, "[smrast_replay] ERROR: %zu buffered MQ submits remained unsatisfied at trace EOF:\n",
                    eng.mq_reorderer.pending_count());
            for (const auto& d : diags) fprintf(stderr, "  [mq-stuck] %s\n", d.c_str());
        }
        const bool stopped_early = truncated_by_max_frames || (use_gop_packs && max_frames > 0 && fi >= max_frames);
        if (!eng.pending_v2_commits.empty()) {
            if (eng.strict_replay && !stopped_early) {
                fprintf(stderr, "[smrast_replay] ERROR: %zu SUBMIT_MQ_V2 record(s) missing paired SUBMIT_COMMIT at trace EOF\n",
                        eng.pending_v2_commits.size());
                eng.stat_decode_errors++;
                eng.sync_faulted = true;
            } else if (!eng.strict_replay) {
                eng.flush_uncommitted_v2_submits();
            }
            eng.pending_v2_commits.clear();
            eng.pending_v2_order.clear();
        }
        eng.in_steady_state = false;
        eng.drain_all_gpu(VkReplayEngine::DrainReason::Eof);
        eng.refresh_memory_budget();
        prefetcher.reset();
        gop_prefetcher.reset();

        // Flush pending Tap epochs & AsyncTapWriter BEFORE writing --mfr-json so ALL end-to-end
        // latency, EXR compression, and writer telemetry are captured honestly!
        const auto tail_t0 = std::chrono::steady_clock::now();
        eng.flush_all_pending_tap_epochs();
        if (!eng.tap_writer.flush_and_check()) {
            const uint64_t cur_err = eng.tap_writer.error_count();
            if (cur_err > reported_tap_writer_errors) {
                eng.stat_decode_errors += (cur_err - reported_tap_writer_errors);
                reported_tap_writer_errors = cur_err;
            }
            fprintf(stderr, "[smrast_replay] ERROR: AsyncTapWriter reported %llu errors (last=%s)\n",
                    (unsigned long long)eng.tap_writer.error_count(), eng.tap_writer.last_error().c_str());
        }
        const double tail_flush_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tail_t0).count();
        eng.tap_writer.stop();
#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
        (void)malloc_trim(0);
#endif

        double avg_ms = 0.0, fps = 0.0, med_ms = 0.0, p95_ms = 0.0, p99_ms = 0.0;
        double full_avg_ms = 0.0, full_fps = 0.0, full_med_ms = 0.0, full_p95_ms = 0.0, full_p99_ms = 0.0;
        if (!bench_ms.empty()) {
            std::vector<double> vals;
            vals.reserve(bench_ms.size());
            for (const auto& kv : bench_ms) { avg_ms += kv.second; vals.push_back(kv.second); }
            if (bench_wall_ms > 0.0) {
                avg_ms = bench_wall_ms / (double)vals.size();
            } else {
                avg_ms /= (double)vals.size();
            }
            fps = (avg_ms > 0.0) ? (1000.0 / avg_ms) : 0.0;
            std::sort(vals.begin(), vals.end());
            med_ms = vals[vals.size() / 2];
            p95_ms = vals[std::min(vals.size() - 1, (size_t)std::floor(0.95 * (double)(vals.size() - 1)))];
            p99_ms = vals[std::min(vals.size() - 1, (size_t)std::floor(0.99 * (double)(vals.size() - 1)))];

            std::vector<double> fvals;
            fvals.reserve(bench_full_ms.size());
            for (const auto& kv : bench_full_ms) { full_avg_ms += kv.second; fvals.push_back(kv.second); }
            if (bench_full_wall_ms > 0.0) {
                full_avg_ms = (bench_full_wall_ms + tail_flush_ms) / (double)fvals.size();
            } else if (!fvals.empty()) {
                full_avg_ms = (full_avg_ms + tail_flush_ms) / (double)fvals.size();
            }
            full_fps = (full_avg_ms > 0.0) ? (1000.0 / full_avg_ms) : 0.0;
            if (!fvals.empty()) {
                std::sort(fvals.begin(), fvals.end());
                full_med_ms = fvals[fvals.size() / 2];
                full_p95_ms = fvals[std::min(fvals.size() - 1, (size_t)std::floor(0.95 * (double)(fvals.size() - 1)))];
                full_p99_ms = fvals[std::min(fvals.size() - 1, (size_t)std::floor(0.99 * (double)(fvals.size() - 1)))];
            }

            printf("[smrast_replay --bench] Range %llu-%llu (%zu frames): avg=%.3f ms (%.2f FPS), median=%.3f ms, p95=%.3f ms, p99=%.3f ms | full_export_avg=%.3f ms (%.2f FPS, tail_flush=%.2f ms)\n",
                   (unsigned long long)bench_lo, (unsigned long long)bench_hi, vals.size(), avg_ms, fps, med_ms, p95_ms, p99_ms,
                   full_avg_ms, full_fps, tail_flush_ms);
            if (b_mem1 > 0.0 || b_cb1 > 0.0 || b_wait1 > 0.0) {
                double nf = (double)vals.size();
                printf("[smrast_replay --prof] per-frame ms: io_wait=%.2f mem=%.2f ds=%.2f cb_rec=%.2f pipe=%.2f submit=%.2f gpu_wait=%.2f tap_fz=%.2f tap_res=%.2f | drains=%llu (steady=%llu mem=%llu ds=%llu frame=%llu) batches=%.1f/f ds_ren=%llu ds_rec=%llu dp=%zu staging=%.2f MB/f (%llu copies)\n",
                       (b_io1 - b_io0) / nf, (b_mem1 - b_mem0) / nf, (b_ds1 - b_ds0) / nf,
                       (b_cb1 - b_cb0) / nf, (b_pipe1 - b_pipe0) / nf, (b_sub1 - b_sub0) / nf, (b_wait1 - b_wait0) / nf,
                       (b_tfz1 - b_tfz0) / nf, (b_trs1 - b_trs0) / nf,
                       (unsigned long long)(b_drains1 - b_drains0), (unsigned long long)eng.stat_drains_steady,
                       (unsigned long long)eng.stat_drain_mem, (unsigned long long)eng.stat_drain_ds, (unsigned long long)eng.stat_drain_frame,
                       (double)(b_batches1 - b_batches0) / nf, (unsigned long long)(b_dsren1 - b_dsren0),
                       (unsigned long long)eng.ds_recycler.stat_reuses, eng.dp_list.size() + eng.dp_uab_list.size(),
                       (double)(b_sbytes1 - b_sbytes0) / (nf * 1024.0 * 1024.0), (unsigned long long)(b_scopies1 - b_scopies0));
                if (eng.bench_gpu_ts_summary.valid) {
                    const auto& ts = eng.bench_gpu_ts_summary;
                    printf("[smrast_replay --gpu-ts] samples=%zu active=%.3f ms/f (med=%.3f) bubble=%.3f ms/f (med=%.3f) span=%.3f ms/f chunks_split=%llu\n",
                           ts.samples, ts.active_ms, ts.active_median_ms, ts.bubble_ms, ts.bubble_median_ms, ts.span_ms,
                           (unsigned long long)eng.stat_submit_chunks_split);
                }
            }
        }
        uint64_t peak_rss_kib = 0u;
        {
            struct rusage ru{};
            if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
#ifdef __APPLE__
                peak_rss_kib = static_cast<uint64_t>(ru.ru_maxrss) / 1024ull;
#else
                peak_rss_kib = static_cast<uint64_t>(ru.ru_maxrss);
#endif
            }
        }
        if (!mfr_json.empty()) {
            FILE* jf = fopen(mfr_json.c_str(), "w");
            if (jf) {
                fprintf(jf, "{\n");
                fprintf(jf, "  \"gpu\": \"%s\",\n", eng.gpu_name.c_str());
                fprintf(jf, "  \"device_uuid\": \"%s\",\n", eng.device_uuid_hex.c_str());
                fprintf(jf, "  \"driver_version\": %u,\n", eng.driver_version);
                fprintf(jf, "  \"driver_version_str\": \"%s\",\n", eng.driver_version_str.c_str());
                fprintf(jf, "  \"icd_kind\": \"%s\",\n", eng.caps.is_sw_icd ? "sw" : "hw");
                fprintf(jf, "  \"cc_major\": %u,\n", eng.caps.cc_major);
                fprintf(jf, "  \"cc_minor\": %u,\n", eng.caps.cc_minor);
                fprintf(jf, "  \"sm_count\": %u,\n", eng.caps.sm_count);
                fprintf(jf, "  \"vram_bytes\": %llu,\n", (unsigned long long)eng.caps.vram_total_bytes);
                fprintf(jf, "  \"vram_budget_bytes\": %llu,\n", (unsigned long long)eng.caps.vram_budget_bytes);
                fprintf(jf, "  \"vram_usage_bytes\": %llu,\n", (unsigned long long)eng.caps.vram_usage_bytes);
                fprintf(jf, "  \"peak_vram_used_bytes\": %llu,\n", (unsigned long long)eng.peak_vram_used_bytes);
                fprintf(jf, "  \"peak_vram_delta_bytes\": %llu,\n", (unsigned long long)eng.peak_vram_delta_bytes);
                fprintf(jf, "  \"pcie_gen\": %u,\n", eng.caps.pcie_gen);
                fprintf(jf, "  \"pcie_width\": %u,\n", eng.caps.pcie_width);
                fprintf(jf, "  \"avail_cpus\": %u,\n", eng.host_quota.effective_cpus);
                fprintf(jf, "  \"avail_ram_bytes\": %llu,\n", (unsigned long long)eng.host_quota.effective_ram_bytes);
                fprintf(jf, "  \"workers\": %u,\n", eng.resource_plan.workers);
                fprintf(jf, "  \"mem_budget_mb\": %llu,\n", (unsigned long long)(eng.resource_plan.mem_budget_bytes >> 20));
                fprintf(jf, "  \"rb_slots\": %u,\n", eng.active_tap_rb_slots);
                fprintf(jf, "  \"staging_slots\": %u,\n", eng.active_tap_staging_slots);
                fprintf(jf, "  \"dedicated_rb_queue\": %s,\n", eng.has_dedicated_rb_queue ? "true" : "false");
                fprintf(jf, "  \"dev_scratch_active\": %s,\n", eng.tap_dev_scratch_active ? "true" : "false");
                fprintf(jf, "  \"dev_scratch_frames\": %llu,\n", (unsigned long long)eng.stat_tap_dev_scratch_frames);
                fprintf(jf, "  \"dev_scratch_overwrites\": %llu,\n", (unsigned long long)eng.stat_tap_dev_scratch_overwrites);
                fprintf(jf, "  \"max_coalesce_cbs\": %u,\n", eng.resource_plan.max_coalesce_cbs);
                fprintf(jf, "  \"prefer_host_cached_rb\": %s,\n", eng.prefer_host_cached_rb ? "true" : "false");
                fprintf(jf, "  \"policy_notes\": \"%s\",\n", eng.resource_plan.policy_notes.c_str());
                fprintf(jf, "  \"micro_probe\": {\"valid\": %s, \"from_cache\": %s, \"vram_bw_gbps\": %.4f, \"vram_ce_bw_gbps\": %.4f, \"vram_cs_bw_gbps\": %.4f, \"pcie_d2h_bw_gbps\": %.4f, \"vram_to_pcie_ratio\": %.4f, \"host_cached_read_gbps\": %.4f, \"host_wc_read_gbps\": %.4f, \"empty_submit_us\": %.4f, \"spirv_jit_ms\": %.4f, \"probe_wall_ms\": %.4f},\n",
                        eng.caps.micro_probe.valid ? "true" : "false",
                        eng.caps.micro_probe.from_cache ? "true" : "false",
                        eng.caps.micro_probe.vram_bw_gbps,
                        eng.caps.micro_probe.vram_ce_bw_gbps,
                        eng.caps.micro_probe.vram_cs_bw_gbps,
                        eng.caps.micro_probe.pcie_d2h_bw_gbps,
                        eng.caps.micro_probe.vram_to_pcie_ratio,
                        eng.caps.micro_probe.host_cached_read_gbps,
                        eng.caps.micro_probe.host_wc_read_gbps,
                        eng.caps.micro_probe.empty_submit_us,
                        eng.caps.micro_probe.spirv_jit_ms,
                        eng.caps.micro_probe.probe_wall_ms);
                {
                    const char* tel_env = getenv("SMRAST_ICD_TELEMETRY_FILE");
                    const auto icd_tel = (tel_env && tel_env[0]) ? smrast::common::read_icd_telemetry_file(tel_env) : smrast::common::IcdTelemetry{};
                    const auto croot = smrast::common::resolve_cache_root(sm_config().shader_cache_dir);
                    const std::string eff_cdir = icd_tel.present && !icd_tel.shader_cache_dir.empty() ? icd_tel.shader_cache_dir : croot.dir;
                    const bool eff_ceph = icd_tel.present ? icd_tel.shader_cache_ephemeral : croot.is_ephemeral;
                    const std::string eff_abi = icd_tel.present && !icd_tel.compiler_abi.empty() ? icd_tel.compiler_abi : SMRAST_COMPILER_ABI_SRC_SHA;
                    fprintf(jf, "  \"ptx_jit_ms\": %.4f,\n  \"ptx_cubin_hits\": %u,\n  \"ptx_cubin_misses\": %u,\n  \"first_10_pipes_compile_ms\": %.4f,\n  \"shader_cache_dir\": \"%s\",\n  \"shader_cache_ephemeral\": %s,\n  \"compiler_abi\": \"%s\",\n  \"dropped_draws\": %llu,\n  \"tcs_fail_count\": %llu,\n",
                            icd_tel.ptx_jit_ms, icd_tel.ptx_cubin_hits, icd_tel.ptx_cubin_misses,
                            eng.first_10_pipes_compile_ms,
                            smrast::common::json_escape_basic(eff_cdir).c_str(),
                            eff_ceph ? "true" : "false", eff_abi.c_str(),
                            (unsigned long long)icd_tel.dropped_draws,
                            (unsigned long long)icd_tel.tcs_fail_count);
                }
                fprintf(jf, "  \"rss_kib\": %llu,\n", (unsigned long long)peak_rss_kib);
                fprintf(jf, "  \"frames_executed\": %zu,\n", fi);
                fprintf(jf, "  \"frames_dumped\": %zu,\n", rendered);
                fprintf(jf, "  \"bench_range\": [%llu, %llu],\n", (unsigned long long)bench_lo, (unsigned long long)bench_hi);
                fprintf(jf, "  \"bench_count\": %zu,\n", bench_ms.size());
                fprintf(jf, "  \"avg_ms\": %.4f,\n", avg_ms);
                fprintf(jf, "  \"fps\": %.4f,\n", fps);
                fprintf(jf, "  \"median_ms\": %.4f,\n", med_ms);
                fprintf(jf, "  \"p95_ms\": %.4f,\n", p95_ms);
                fprintf(jf, "  \"p99_ms\": %.4f,\n", p99_ms);
                fprintf(jf, "  \"full_export_avg_ms\": %.4f,\n", full_avg_ms);
                fprintf(jf, "  \"full_export_fps\": %.4f,\n", full_fps);
                fprintf(jf, "  \"full_export_median_ms\": %.4f,\n", full_med_ms);
                fprintf(jf, "  \"full_export_p95_ms\": %.4f,\n", full_p95_ms);
                fprintf(jf, "  \"full_export_p99_ms\": %.4f,\n", full_p99_ms);
                fprintf(jf, "  \"tail_flush_ms\": %.4f,\n", tail_flush_ms);
                const double bench_gpu_wait_ms = (b_wait1 > 0.0) ? (b_wait1 - b_wait0) : eng.prof_wait_ms;
                const double gpu_wait_pf_ms = bench_ms.empty() ? 0.0 : (bench_gpu_wait_ms / static_cast<double>(bench_ms.size()));
                fprintf(jf, "  \"gpu_wait_per_frame_ms\": %.4f,\n", gpu_wait_pf_ms);
                fprintf(jf, "  \"submit_chunks_split\": %llu,\n", (unsigned long long)eng.stat_submit_chunks_split);
                {
                    const auto& ts = eng.bench_gpu_ts_summary;
                    fprintf(jf, "  \"gpu_timestamp_valid\": %s,\n", ts.valid ? "true" : "false");
                    fprintf(jf, "  \"gpu_ts_samples\": %zu,\n", ts.samples);
                    fprintf(jf, "  \"gpu_active_ms\": %.4f,\n", ts.active_ms);
                    fprintf(jf, "  \"gpu_active_median_ms\": %.4f,\n", ts.active_median_ms);
                    fprintf(jf, "  \"gpu_bubble_ms\": %.4f,\n", ts.bubble_ms);
                    fprintf(jf, "  \"gpu_bubble_median_ms\": %.4f,\n", ts.bubble_median_ms);
                    fprintf(jf, "  \"gpu_span_ms\": %.4f,\n", ts.span_ms);
                }
                fprintf(jf, "  \"prof\": {\"io_wait_ms\": %.4f, \"mem_ms\": %.4f, \"ds_ms\": %.4f, \"cb_rec_ms\": %.4f, \"submit_ms\": %.4f, \"gpu_wait_ms\": %.4f, \"tap_freeze_ms\": %.4f, \"tap_resolve_ms\": %.4f, \"tap_harvest_wait_ms\": %.4f},\n",
                        b_io1 > 0.0 ? (b_io1 - b_io0) : prof_prefetch_wait_ms,
                        b_mem1 > 0.0 ? (b_mem1 - b_mem0) : eng.prof_mem_ms,
                        b_ds1 > 0.0 ? (b_ds1 - b_ds0) : eng.prof_ds_ms,
                        b_cb1 > 0.0 ? (b_cb1 - b_cb0) : eng.prof_cb_rec_ms,
                        b_sub1 > 0.0 ? (b_sub1 - b_sub0) : eng.prof_submit_ms,
                        b_wait1 > 0.0 ? (b_wait1 - b_wait0) : eng.prof_wait_ms,
                        b_tfz1 > 0.0 ? (b_tfz1 - b_tfz0) : eng.prof_tap_freeze_ms,
                        b_trs1 > 0.0 ? (b_trs1 - b_trs0) : eng.prof_tap_resolve_ms,
                        b_thw1 > 0.0 ? (b_thw1 - b_thw0) : eng.prof_tap_harvest_wait_ms);
                fprintf(jf, "  \"drains\": {\"total\": %llu, \"bench_delta\": %llu, \"steady_state\": %llu, \"mem\": %llu, \"ds\": %llu, \"frame\": %llu, \"wait_mq_lanes\": %llu, \"by_reason\": {\"init\": %llu, \"bench_begin\": %llu, \"bench_end\": %llu, \"eof\": %llu, \"mem_hazard\": %llu, \"ds_hazard\": %llu, \"frame_slot\": %llu, \"tap_boundary\": %llu, \"checkpoint\": %llu, \"other\": %llu}},\n",
                        (unsigned long long)eng.stat_drains,
                        (unsigned long long)(b_drains1 >= b_drains0 ? (b_drains1 - b_drains0) : 0ull),
                        (unsigned long long)eng.stat_drains_steady,
                        (unsigned long long)eng.stat_drain_mem,
                        (unsigned long long)eng.stat_drain_ds,
                        (unsigned long long)eng.stat_drain_frame,
                        (unsigned long long)eng.stat_wait_mq_lanes,
                        (unsigned long long)eng.stat_drains_by_reason[1],
                        (unsigned long long)eng.stat_drains_by_reason[2],
                        (unsigned long long)eng.stat_drains_by_reason[3],
                        (unsigned long long)eng.stat_drains_by_reason[4],
                        (unsigned long long)eng.stat_drains_by_reason[5],
                        (unsigned long long)eng.stat_drains_by_reason[6],
                        (unsigned long long)eng.stat_drains_by_reason[7],
                        (unsigned long long)eng.stat_drains_by_reason[8],
                        (unsigned long long)eng.stat_drains_by_reason[9],
                        (unsigned long long)eng.stat_drains_by_reason[10]);
                fprintf(jf, "  \"tap\": {\"slot0_submits\": %llu, \"slot1_submits\": %llu, \"slot_alternations\": %llu, \"max_pending_epochs\": %u, \"immediate_harvests\": %llu},\n",
                        (unsigned long long)eng.stat_tap_slot_submits[0],
                        (unsigned long long)eng.stat_tap_slot_submits[1],
                        (unsigned long long)eng.stat_tap_slot_alternations,
                        eng.stat_tap_max_pending_epochs,
                        (unsigned long long)eng.stat_tap_immediate_harvests);
                fprintf(jf, "  \"writer\": {\"files_written\": %llu, \"bytes_written\": %llu, \"error_count\": %llu, \"peak_queued_bytes\": %llu, \"throttle_waits\": %llu, \"throttle_wait_ns\": %llu},\n",
                        (unsigned long long)eng.tap_writer.files_written(),
                        (unsigned long long)eng.tap_writer.bytes_written(),
                        (unsigned long long)eng.tap_writer.error_count(),
                        (unsigned long long)eng.tap_writer.peak_queued_bytes(),
                        (unsigned long long)eng.tap_writer.throttle_waits(),
                        (unsigned long long)eng.tap_writer.throttle_wait_ns());
                fprintf(jf, "  \"stats\": {\"bda_exact\": %llu, \"bda_reloc\": %llu, \"bda_cr_fallback\": %llu, \"sparse_binds\": %llu, \"sparse_fail\": %llu, \"mem_fail\": %llu, \"buf_fail\": %llu, \"buf_bind_fail\": %llu, \"img_fail\": %llu, \"pipe_fail\": %llu, \"ds_fail\": %llu, \"dsl_fail\": %llu, \"missing_handle\": %llu, \"img_ovl_dedicated\": %llu, \"destroys\": %llu, \"suspended_batches\": %llu, \"decode_errors\": %llu, \"submit_fail\": %llu},\n",
                        (unsigned long long)eng.stat_bda_exact, (unsigned long long)eng.stat_bda_reloc,
                        (unsigned long long)eng.stat_bda_cr_fallback, (unsigned long long)eng.stat_sparse_binds,
                        (unsigned long long)eng.stat_sparse_fail, (unsigned long long)eng.stat_mem_fail,
                        (unsigned long long)eng.stat_buf_fail, (unsigned long long)eng.stat_buf_bind_fail,
                        (unsigned long long)eng.stat_img_fail, (unsigned long long)eng.stat_pipe_fail,
                        (unsigned long long)eng.stat_ds_fail, (unsigned long long)eng.stat_dsl_fail,
                        (unsigned long long)eng.stat_missing_handle, (unsigned long long)eng.stat_img_ovl_dedicated,
                        (unsigned long long)eng.stat_destroys, (unsigned long long)eng.stat_suspended_batches,
                        (unsigned long long)eng.stat_decode_errors, (unsigned long long)eng.stat_submit_fail);
                fprintf(jf, "  \"frame_times_ms\": [");
                for (size_t k = 0; k < bench_ms.size(); ++k) {
                    fprintf(jf, "%s%.4f", k ? ", " : "", bench_ms[k].second);
                }
                fprintf(jf, "],\n  \"full_export_frame_times_ms\": [");
                for (size_t k = 0; k < bench_full_ms.size(); ++k) {
                    fprintf(jf, "%s%.4f", k ? ", " : "", bench_full_ms[k].second);
                }
                fprintf(jf, "]\n}\n");
                fclose(jf);
            }
        }
        eng.save_pcache();
        eng.shutdown_icd_async_and_save(/*drain_queue=*/false);
        eng.dump_asset_catalog_if_needed();
        if (strict_no_drop_active) {
            const char* tel_env = getenv("SMRAST_ICD_TELEMETRY_FILE");
            const auto icd_tel = (tel_env && tel_env[0]) ? smrast::common::read_icd_telemetry_file(tel_env) : smrast::common::IcdTelemetry{};
            if (icd_tel.dropped_draws > 0ull || icd_tel.tcs_fail_count > 0ull) {
                fprintf(stderr, "[smrast_replay] ERROR: SMRAST_STRICT_NO_DROP=1 triggered (dropped_draws=%llu tcs_fail_count=%llu)\n",
                        (unsigned long long)icd_tel.dropped_draws, (unsigned long long)icd_tel.tcs_fail_count);
                return 17;
            }
        }
        printf("[smrast_replay --render] DONE! Executed=%zu, Dumped=%zu -> %s (pipes_compiled=%llu/%llu)\n",
               fi, rendered, render_out.c_str(), (unsigned long long)eng.stat_pipes_compiled, (unsigned long long)eng.stat_pipes_deferred);
        printf("[smrast_replay --stats] bda_exact=%llu bda_reloc=%llu bda_cr_fb=%llu sparse_binds=%llu sparse_fail=%llu pipe_fail=%llu ds_fail=%llu dsl_fail=%llu mem_fail=%llu buf_fail=%llu buf_bfail=%llu img_fail=%llu iv_fail=%llu bv_fail=%llu samp_fail=%llu mod_fail=%llu pl_fail=%llu miss_h=%llu img_fb(ovl=%llu sz=%llu al=%llu mt=%llu err=%llu) destroys=%llu susp_batch=%llu mem_wmiss=%llu xor_ops=%llu sub_fail=%llu v4(chunks=%llu as=%llu rays=%llu sbt=%llu qops=%llu mq=%llu)\n",
               (unsigned long long)eng.stat_bda_exact, (unsigned long long)eng.stat_bda_reloc,
               (unsigned long long)eng.stat_bda_cr_fallback, (unsigned long long)eng.stat_sparse_binds,
               (unsigned long long)eng.stat_sparse_fail, (unsigned long long)eng.stat_pipe_fail,
               (unsigned long long)eng.stat_ds_fail, (unsigned long long)eng.stat_dsl_fail,
               (unsigned long long)eng.stat_mem_fail, (unsigned long long)eng.stat_buf_fail,
               (unsigned long long)eng.stat_buf_bind_fail, (unsigned long long)eng.stat_img_fail,
               (unsigned long long)eng.stat_iview_fail, (unsigned long long)eng.stat_bview_fail,
               (unsigned long long)eng.stat_samp_fail, (unsigned long long)eng.stat_mod_fail,
               (unsigned long long)eng.stat_pl_fail, (unsigned long long)eng.stat_missing_handle,
               (unsigned long long)eng.stat_img_ovl_dedicated, (unsigned long long)eng.stat_img_fit_size,
               (unsigned long long)eng.stat_img_fit_align, (unsigned long long)eng.stat_img_fit_mti,
               (unsigned long long)eng.stat_img_bind_fail, (unsigned long long)eng.stat_destroys,
               (unsigned long long)eng.stat_suspended_batches, (unsigned long long)eng.stat_mem_write_miss,
               (unsigned long long)eng.stat_xor_ops, (unsigned long long)eng.stat_submit_fail,
               (unsigned long long)eng.stat_chunks_replayed, (unsigned long long)eng.stat_as_built,
               (unsigned long long)eng.stat_trace_rays, (unsigned long long)eng.stat_sbt_patched,
               (unsigned long long)eng.stat_qpool_ops, (unsigned long long)eng.stat_mq_submits);
        fflush(stdout); fflush(stderr);
        bool ok_exit = (fi > 0) && (rendered > 0 || !bench_ms.empty()) && !eng.device_lost;
        if (eng.strict_replay && (eng.sync_faulted || eng.stat_decode_errors > 0 || eng.stat_submit_fail > 0 ||
                                  eng.stat_img_alias_broken > 0 || eng.stat_mem_fail > 0 || eng.stat_img_bind_fail > 0)) {
            fprintf(stderr, "[smrast_replay] STRICT FAILURE: sync_faulted=%d decode_errors=%llu submit_fail=%llu img_alias_broken=%llu mem_fail=%llu img_bind_fail=%llu\n",
                    (int)eng.sync_faulted, (unsigned long long)eng.stat_decode_errors, (unsigned long long)eng.stat_submit_fail,
                    (unsigned long long)eng.stat_img_alias_broken, (unsigned long long)eng.stat_mem_fail, (unsigned long long)eng.stat_img_bind_fail);
            ok_exit = false;
        }
        _exit(ok_exit ? 0 : 2);
    }

    // Fast Decode & Verify Mode (--verify): delegated to smrast::replay::run_trace_verify (P1-01/P1-02)
    return smrast::replay::run_trace_verify(
        dir, pool_dir, init_chunk_files, frame_files, gop_files, verify_mem, max_frames);
}
