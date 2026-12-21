#include "smrast_config.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace {

inline bool env_present(const char* name) {
    return std::getenv(name) != nullptr;
}

inline const char* env_nonempty(const char* name) {
    const char* s = std::getenv(name);
    return (s && s[0]) ? s : nullptr;
}

inline int32_t env_int_or(const char* name, int32_t fallback) {
    const char* s = env_nonempty(name);
    return s ? std::atoi(s) : fallback;
}

} // namespace

SmConfig sm_config_load_from_env() {
    SmConfig c;

    // 1. Public Runtime & Device Selection Controls
    if (const char* s = env_nonempty("SMRAST_BACKEND_ICD"))      c.backend_icd = s;
    if (const char* s = env_nonempty("SMRAST_SHADER_DIR"))       c.shader_dir = s;
    if (const char* s = env_nonempty("SMRAST_SHADER_CACHE_DIR")) c.shader_cache_dir = s;
    if (const char* s = env_nonempty("SMRAST_PCACHE_MAX_MB")) { int v = std::atoi(s); if (v > 0) c.pcache_max_mb = (uint32_t)(v < 64 ? 64 : (v > 8192 ? 8192 : v)); }
    if (const char* s = env_nonempty("SMRAST_ASYNC_COMPILE_WORKERS")) { int v = std::atoi(s); if (v > 0) c.async_compile_workers = (uint32_t)(v > 64 ? 64 : v); }
    c.eager_mode_variants  = (env_int_or("SMRAST_EAGER_MODE_VARIANTS", 0) != 0);
    c.strict_no_drop       = (env_int_or("SMRAST_STRICT_NO_DROP", 0) != 0);
    if (const char* s = env_nonempty("SMRAST_PROFILE"))          c.profile = s;
    if (const char* s = env_nonempty("SMRAST_RASTER_PATH"))      c.raster_path = s;
    if (const char* s = env_nonempty("SMRAST_HOPPER_PTX"))       c.hopper_ptx = s;
    if (const char* s = env_nonempty("SMRAST_GPU_INDEX"))        c.gpu_index = std::atoi(s);
    if (const char* s = env_nonempty("SMRAST_FORCE_COMPUTE_QF")) c.force_compute_qf = std::atoi(s);
    if (const char* s = env_nonempty("SMRAST_VRAM_CAP_MB")) {
        long long mb = std::atoll(s);
        if (mb > 0) c.vram_cap_bytes = (uint64_t)mb << 20;
    }
    if (const char* s = env_nonempty("SMRAST_NUM_SLOTS")) {
        int v = std::atoi(s);
        if (v > 0) c.num_slots = (uint32_t)v;
    }
    c.single_queue         = env_present("SMRAST_SINGLE_QUEUE");
    c.allow_bar1_hvv       = env_present("SMRAST_ALLOW_BAR1_HVV");
    c.disable_bda          = env_present("SMRAST_DISABLE_BDA");
    c.disable_bindless     = env_present("SMRAST_NO_BINDLESS") || env_present("SMRAST_DISABLE_BINDLESS");
    c.disable_linear_alias = env_present("SMRAST_DISABLE_LINEAR_ALIAS");
    c.no_rebar             = env_present("SMRAST_NO_REBAR");
    c.no_rt                = env_present("SMRAST_NO_RT");
    c.async_dag            = env_present("SMRAST_ASYNC_DAG");
    c.no_persistent        = env_present("SMRAST_NO_PERSISTENT");
    c.persistent_wgs_explicit = env_present("SMRAST_PERSISTENT_WGS");
    if (const char* s = env_nonempty("SMRAST_PERSISTENT_WGS")) {
        int v = std::atoi(s);
        if (v >= 16 && v <= 2048) c.persistent_wgs = (uint32_t)v;
    }
    c.pers_mask_explicit = (env_nonempty("SMRAST_PERS_MASK") != nullptr);
    if (c.no_persistent) {
        c.pers_mask = 0u;
    } else if (const char* s = env_nonempty("SMRAST_PERS_MASK")) {
        c.pers_mask = (uint32_t)std::strtoul(s, nullptr, 0);
    }

    // 2. Diagnostics, Profiling & X-Ray Controls
    c.dump_config    = env_present("SMRAST_DUMP_CONFIG");
    c.debug_caps     = env_present("SMRAST_DEBUG_CAPS");
    c.debug_dispatch = env_present("SMRAST_DEBUG_DISPATCH");
    c.debug_cb_filter = env_present("SMRAST_DEBUG_CB_FILTER");
    c.prof           = env_present("SMRAST_PROF");
    c.diag           = env_present("SMRAST_DIAG");
    c.cpu_prof       = env_present("SMRAST_CPU_PROF");
    c.bar_prof       = env_present("SMRAST_BAR_PROF");
    c.perf_diag      = env_present("SMRAST_PERF_DIAG");
    c.timeline_diag  = env_present("SMRAST_TIMELINE_DIAG");
    c.wave_diag      = env_present("SMRAST_WAVE_DIAG");
    c.trace          = env_present("SMRAST_TRACE");
    c.trace_sync     = env_present("SMRAST_TRACE_SYNC");
    c.dump_graph     = env_present("SMRAST_DUMP_GRAPH");
    c.log_missing    = env_present("SMRAST_LOG_MISSING");
    c.fault_trace    = env_present("SMRAST_FAULT_TRACE");
    c.fault_sync     = env_present("SMRAST_FAULT_SYNC");
    c.device_fault   = env_int_or("SMRAST_DEVICE_FAULT", 0);
    c.ring_strict    = env_present("SMRAST_RING_STRICT");
    c.ring_stats     = env_present("SMRAST_RING_STATS");
    c.sync_audit     = env_present("SMRAST_SYNC_AUDIT");
    c.xray           = env_present("SMRAST_XRAY");
    c.xray_quiet     = env_present("SMRAST_XRAY_QUIET");
    c.xray_sub       = env_present("SMRAST_XRAY_SUB");
    c.xray_sub_start = env_int_or("SMRAST_XRAY_SUB_START", 0);
    c.xray_sub_end   = env_int_or("SMRAST_XRAY_SUB_END", 0);
    if (const char* s = env_nonempty("SMRAST_XRAY_MIN_US")) {
        double ms = (double)std::atoi(s) / 1000.0;
        c.xray_min_top_ms = ms;
        c.xray_min_sub_ms = ms;
    }
    c.m4_inspect   = env_present("SMRAST_M4_INSPECT");
    c.m5_xray      = env_present("SMRAST_M5_XRAY");
    c.rt_dbg       = env_present("SMRAST_RT_DBG");
    c.hopper_debug = env_present("SMRAST_HOPPER_DEBUG");

#if SMRAST_ENABLE_INTERNAL_KNOBS
    // 3. Internal Feature & Ablation Switches
    if (const char* s = std::getenv("SMRAST_HOPPER_CLUSTER")) {
        c.hopper_cluster = true;
        c.hopper_cluster_eq1 = (std::strcmp(s, "1") == 0);
    }
    c.hopper_cluster_init = env_present("SMRAST_HOPPER_CLUSTER_INIT");
    if (const char* s = std::getenv("SMRAST_HOPPER_MEGA_UBER")) {
        c.hopper_mega_uber = (std::strcmp(s, "1") == 0);
    }
    if (const char* s = std::getenv("SMRAST_HOPPER_UBER")) {
        c.hopper_uber_present = true;
        c.hopper_uber = (std::strcmp(s, "1") == 0);
    }
    c.hopper_fip_legacy        = env_present("SMRAST_HOPPER_FIP_LEGACY");
    c.hopper_fip_multi         = env_present("SMRAST_HOPPER_FIP_MULTI");
    c.hopper_no_clear          = env_present("SMRAST_HOPPER_NO_CLEAR");
    c.hopper_no_copy           = env_present("SMRAST_HOPPER_NO_COPY");
    c.hopper_no_depth          = env_present("SMRAST_HOPPER_NO_DEPTH");
    c.hopper_no_depth64        = env_present("SMRAST_HOPPER_NO_DEPTH64");
    c.hopper_no_dpx_bin        = env_present("SMRAST_HOPPER_NO_DPX_BIN");
    c.hopper_no_fine           = env_present("SMRAST_HOPPER_NO_FINE");
    c.hopper_no_fine_stn       = env_present("SMRAST_HOPPER_NO_FINE_STN");
    c.hopper_no_fine_v17       = env_present("SMRAST_HOPPER_NO_FINE_V17");
    c.hopper_no_fused_ip       = env_present("SMRAST_HOPPER_NO_FUSED_IP");
    c.hopper_no_hiz            = env_present("SMRAST_HOPPER_NO_HIZ");
    c.hopper_no_idx_cache      = env_present("SMRAST_HOPPER_NO_IDX_CACHE");
    c.hopper_no_m5_cls         = env_present("SMRAST_HOPPER_NO_M5_CLS");
    c.hopper_no_painter64      = env_present("SMRAST_HOPPER_NO_PAINTER64");
    c.hopper_no_small_stn      = env_present("SMRAST_HOPPER_NO_SMALL_STN");
    c.hopper_no_sub_painter    = env_present("SMRAST_HOPPER_NO_SUB_PAINTER");
    c.hopper_no_uber           = env_present("SMRAST_HOPPER_NO_UBER");
    c.no_hopper_l2             = env_present("SMRAST_NO_HOPPER_L2");
    c.no_dead_mrt_slice        = env_present("SMRAST_NO_DEAD_MRT_SLICE");
    c.pipe_stats               = env_present("SMRAST_PIPE_STATS") || env_present("SMRAST_SHADER_STATS");
    if (const char* sj = std::getenv("SMRAST_SHADER_STATS_JSON"); sj && sj[0]) c.shader_stats_json = sj;

    c.no_async_compile        = env_present("SMRAST_NO_ASYNC_COMPILE");
    c.no_direct_depth         = env_present("SMRAST_NO_DIRECT_DEPTH");
    c.no_fine_stencil         = env_present("SMRAST_NO_FINE_STENCIL");
    c.no_vs_sort              = env_present("SMRAST_NO_VS_SORT");

    // 4. Tuning Parameters (derived cleanly after boolean flags)
    if (const char* s = env_nonempty("SMRAST_ALIAS_PRIV_CAP_MB")) {
        uint64_t mb = (uint64_t)std::max(64, std::atoi(s));
        c.alias_priv_cap_bytes = mb * 1024ULL * 1024ULL;
    }
    if (const char* s = env_nonempty("SMRAST_BIN_CTAS_PER_SM")) {
        c.bin_ctas_per_sm = (uint32_t)std::clamp(std::atoi(s), 1, 16);
    }
    if (const char* s = env_nonempty("SMRAST_WAVE_SPLIT_CTAS")) {
        c.wave_split_ctas = (uint32_t)std::clamp(std::atoi(s), 0, 3);
    }

    if (const char* s = env_nonempty("SMRAST_DAG_VS_LANES")) {
        c.dag_vs_lanes = (uint32_t)std::clamp(std::atoi(s), 1, 6);
    }
    if (const char* s = env_nonempty("SMRAST_DAG_VS_MIN_RUNS")) {
        c.dag_vs_min_runs = (uint32_t)std::max(2, std::atoi(s));
    }
    if (const char* s = env_nonempty("SMRAST_DAG_FS_LANES")) {
        c.dag_fs_lanes = (uint32_t)std::clamp(std::atoi(s), 1, 6);
    }
    if (const char* s = env_nonempty("SMRAST_DAG_FS_MIN_M")) {
        c.dag_fs_min_m = (uint32_t)std::max(2, std::atoi(s));
    }
    if (const char* s = env_nonempty("SMRAST_HOPPER_CLUSTER_MAX_TRIS")) {
        int v = std::atoi(s);
        if (v > 0) c.hopper_cluster_max_tris = (uint32_t)v;
    }
    if (const char* s = env_nonempty("SMRAST_HOPPER_UBER_CTAS")) {
        int v = std::atoi(s);
        if (v >= 1) c.hopper_uber_ctas = (uint32_t)v;
    }
    if (const char* s = env_nonempty("SMRAST_CURAST_MAX_PX")) {
        c.curast_max_px = (uint32_t)std::clamp(std::atoi(s), 0, 256);
    }
    if (const char* s = env_nonempty("SMRAST_CURAST_DEP_MAX_PX")) {
        c.curast_dep_max_px = (uint32_t)std::clamp(std::atoi(s), 0, 256);
    }
    if (const char* s = env_nonempty("SMRAST_BIG_TRI_TILES")) {
        c.big_tri_tiles = (uint32_t)std::clamp(std::atoi(s), 1, 256);
    }
    if (const char* s = env_nonempty("SMRAST_HOPPER_FIP_1CTA_MAX")) {
        c.hopper_fip_1cta_max = std::atoi(s);
    }
    if (const char* s = env_nonempty("SMRAST_HOPPER_FIP_DPC")) {
        c.hopper_fip_dpc = std::atoi(s);
    }
    if (const char* s = env_nonempty("SMRAST_HOPPER_FINE_CTA_MULT")) {
        c.hopper_fine_cta_mult = std::clamp(std::atoi(s), 0, 8);
    }
    if (const char* s = env_nonempty("SMRAST_HOPPER_OVF_CTA_MULT")) {
        c.hopper_ovf_cta_mult = std::clamp(std::atoi(s), 0, 8);
    }
    if (const char* s = env_nonempty("SMRAST_LIGHT_MAX_PAIRS")) {
        c.light_max_pairs = (uint32_t)std::clamp(std::atoi(s), 1, 63);
    }

    if (const char* s = std::getenv("SMRAST_MDI_COMPACT_MIN")) {
        c.mdi_compact_min = (uint32_t)std::max(1, std::atoi(s));
    } else {
        c.mdi_compact_min = 256u;
    }
#endif // SMRAST_ENABLE_INTERNAL_KNOBS

    return c;
}

const SmConfig& sm_config() {
    static const SmConfig kCfg = []() {
        SmConfig c = sm_config_load_from_env();
        if (c.dump_config) {
            sm_config_dump(c, stderr);
        }
        return c;
    }();
    return kCfg;
}

std::string sm_config_format_summary(const SmConfig& c) {
    const SmConfig def{};
    std::ostringstream os;
    os << "[SmConfig] internal_knobs=" << SMRAST_ENABLE_INTERNAL_KNOBS;
    auto add_str = [&](const char* k, const std::string& v) {
        if (!v.empty()) os << " " << k << "=" << v;
    };
    auto add_bool = [&](const char* k, bool v, bool d) {
        if (v != d) os << " " << k << "=" << (v ? 1 : 0);
    };
    auto add_u64 = [&](const char* k, uint64_t v, uint64_t d) {
        if (v != d) os << " " << k << "=" << v;
    };
    auto add_i32 = [&](const char* k, int32_t v, int32_t d) {
        if (v != d) os << " " << k << "=" << v;
    };

    add_str("backend_icd", c.backend_icd);
    add_str("shader_dir", c.shader_dir);
    add_str("shader_cache_dir", c.shader_cache_dir);
    add_u64("pcache_max_mb", c.pcache_max_mb, def.pcache_max_mb);
    add_u64("async_compile_workers", c.async_compile_workers, def.async_compile_workers);
    add_bool("eager_mode_variants", c.eager_mode_variants, def.eager_mode_variants);
    add_bool("strict_no_drop", c.strict_no_drop, def.strict_no_drop);
    if (c.profile != def.profile) add_str("profile", c.profile);
    add_str("raster_path", c.raster_path);
    add_str("hopper_ptx", c.hopper_ptx);
    add_i32("gpu_index", c.gpu_index, def.gpu_index);
    add_i32("force_compute_qf", c.force_compute_qf, def.force_compute_qf);
    add_u64("vram_cap_bytes", c.vram_cap_bytes, def.vram_cap_bytes);
    add_u64("num_slots", c.num_slots, def.num_slots);
    add_bool("disable_bda", c.disable_bda, def.disable_bda);
    add_bool("disable_bindless", c.disable_bindless, def.disable_bindless);
    add_bool("no_rt", c.no_rt, def.no_rt);
    add_bool("single_queue", c.single_queue, def.single_queue);
    add_bool("async_dag", c.async_dag, def.async_dag);
    add_bool("no_persistent", c.no_persistent, def.no_persistent);
    add_u64("persistent_wgs", c.persistent_wgs, def.persistent_wgs);
    add_u64("pers_mask", c.pers_mask, def.pers_mask);
    add_bool("prof", c.prof, def.prof);
    add_bool("diag", c.diag, def.diag);
    add_bool("xray", c.xray, def.xray);
    add_bool("debug_caps", c.debug_caps, def.debug_caps);
    add_bool("debug_dispatch", c.debug_dispatch, def.debug_dispatch);
    add_u64("mdi_compact_min", c.mdi_compact_min, def.mdi_compact_min);
    add_bool("no_vs_sort", c.no_vs_sort, def.no_vs_sort);
    add_bool("pipe_stats", c.pipe_stats, def.pipe_stats);
    add_bool("rt_dbg", c.rt_dbg, def.rt_dbg);
    return os.str();
}

void sm_config_dump(const SmConfig& cfg, FILE* out) {
    if (!out) return;
    std::string s = sm_config_format_summary(cfg);
    std::fprintf(out, "%s\n", s.c_str());
}
