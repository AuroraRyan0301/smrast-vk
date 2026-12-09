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
    c.no_multi_queue       = env_present("SMRAST_NO_MULTI_QUEUE");
    c.allow_bar1_hvv       = env_present("SMRAST_ALLOW_BAR1_HVV");
    c.disable_bda          = env_present("SMRAST_DISABLE_BDA");
    c.disable_bindless     = env_present("SMRAST_NO_BINDLESS") || env_present("SMRAST_DISABLE_BINDLESS");
    c.disable_linear_alias = env_present("SMRAST_DISABLE_LINEAR_ALIAS");
    c.no_rebar             = env_present("SMRAST_NO_REBAR");
    c.no_stencil_alias     = env_present("SMRAST_NO_STENCIL_ALIAS");
    c.no_rt                = env_present("SMRAST_NO_RT");
    c.no_pipeline_present  = env_present("SMRAST_NO_PIPELINE_PRESENT");
    c.no_async_wsi         = env_present("SMRAST_NO_ASYNC_WSI");
    c.no_async_dag         = env_present("SMRAST_NO_ASYNC_DAG");
    c.async_dag            = env_present("SMRAST_ASYNC_DAG") && !c.no_async_dag;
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
    c.eager_pipe          = env_present("SMRAST_EAGER_PIPE");
    c.force_a4_lower      = env_present("SMRAST_FORCE_A4_LOWER");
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
    c.hopper_no_fine_bpeel     = env_present("SMRAST_HOPPER_NO_FINE_BPEEL");
    c.hopper_no_fine_bpeel_cont= env_present("SMRAST_HOPPER_NO_FINE_BPEEL_CONT");
    c.hopper_no_fine_sp        = env_present("SMRAST_HOPPER_NO_FINE_SP");
    c.hopper_no_fine_sp_cont   = env_present("SMRAST_HOPPER_NO_FINE_SP_CONT");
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
    c.discard_ret              = env_present("SMRAST_DISCARD_RET");
    c.m4_no_qbatch             = env_present("SMRAST_M4_NO_QBATCH");
    c.q2_planar                = env_present("SMRAST_Q2_PLANAR");
    c.no_bl_ext                = env_present("SMRAST_NO_BL_EXT");
    c.no_dead_mrt_slice        = env_present("SMRAST_NO_DEAD_MRT_SLICE");
    c.no_se_equal_batch        = env_present("SMRAST_NO_SE_EQUAL_BATCH");
    c.no_trivial_fd            = env_present("SMRAST_NO_TRIVIAL_FD");
    c.nanite_ind_blend         = env_present("SMRAST_NANITE_IND_BLEND");
    c.pipe_stats               = env_present("SMRAST_PIPE_STATS");
    c.strict_ts_flush          = env_present("SMRAST_STRICT_TS_FLUSH");

    c.no_alias_rt_linear      = env_present("SMRAST_NO_ALIAS_RT_LINEAR");
    c.no_async_compile        = env_present("SMRAST_NO_ASYNC_COMPILE");
    c.no_atomic_dep_wave      = env_present("SMRAST_NO_ATOMIC_DEP_WAVE");
    c.no_bar2_rar_opt         = env_present("SMRAST_NO_BAR2_RAR_OPT");
    c.no_batch_blend          = env_present("SMRAST_NO_BATCH_BLEND");
    c.no_cross_rp             = env_present("SMRAST_NO_CROSS_RP");
    c.no_cube6_batch          = env_present("SMRAST_NO_CUBE6_BATCH");
    c.no_depth_alias          = env_present("SMRAST_NO_DEPTH_ALIAS");
    c.no_direct_depth         = env_present("SMRAST_NO_DIRECT_DEPTH");
    c.no_direct_depth_curast  = env_present("SMRAST_NO_DIRECT_DEPTH_CURAST");
    c.no_direct_storage_rt    = env_present("SMRAST_NO_DIRECT_STORAGE_RT");
    c.no_dx12_barrier_sync    = env_present("SMRAST_NO_DX12_BARRIER_SYNC");
    c.no_equal_kdp1           = env_present("SMRAST_NO_EQUAL_KDP1");
    c.no_fine_stencil         = env_present("SMRAST_NO_FINE_STENCIL");
    c.no_fq_depth_write       = env_present("SMRAST_NO_FQ_DEPTH_WRITE");
    c.no_fs_pipe_cache        = env_present("SMRAST_NO_FS_PIPE_CACHE");
    c.no_fused_blend          = env_present("SMRAST_NO_FUSED_BLEND");
    c.no_fused_depth          = env_present("SMRAST_NO_FUSED_DEPTH");
    c.no_hopper_ovf_direct    = env_present("SMRAST_NO_HOPPER_OVF_DIRECT");
    c.no_idx_reuse            = env_present("SMRAST_NO_IDX_REUSE");
    c.no_idx_snap             = env_present("SMRAST_NO_IDX_SNAP");
    c.no_lazy_bar_wave        = env_present("SMRAST_NO_LAZY_BAR_WAVE");
    c.no_light_coalesce       = env_present("SMRAST_NO_LIGHT_COALESCE");
    c.no_linear_alias         = env_present("SMRAST_NO_LINEAR_ALIAS");
    c.no_m4_presort           = env_present("SMRAST_NO_M4_PRESORT");
    c.no_m4_spec              = env_present("SMRAST_NO_M4_SPEC");
    c.no_m5_split             = env_present("SMRAST_NO_M5_SPLIT");
    c.no_mdi_compact          = env_present("SMRAST_NO_MDI_COMPACT");
    c.no_mode5                = env_present("SMRAST_NO_MODE5");
    c.no_msaa4                = env_present("SMRAST_NO_MSAA4");
    c.no_multifs_light        = env_present("SMRAST_NO_MULTIFS_LIGHT");
    c.no_nanite_blend         = env_present("SMRAST_NO_NANITE_BLEND");
    c.no_nanite_discard       = env_present("SMRAST_NO_NANITE_DISCARD");
    c.no_nanite_fs            = env_present("SMRAST_NO_NANITE_FS");
    c.no_occ_batch            = env_present("SMRAST_NO_OCC_BATCH");
    c.no_opt_v4               = env_present("SMRAST_NO_OPT_V4");
    c.no_opt_v5               = env_present("SMRAST_NO_OPT_V5");
    c.no_opt_v7               = env_present("SMRAST_NO_OPT_V7");
    c.no_opt_v8               = env_present("SMRAST_NO_OPT_V8");
    c.no_opt_v9               = env_present("SMRAST_NO_OPT_V9");
    c.no_opt_v10              = env_present("SMRAST_NO_OPT_V10");
    c.no_opt_v11              = env_present("SMRAST_NO_OPT_V11");
    c.no_opt_v13              = env_present("SMRAST_NO_OPT_V13");
    c.no_opt_v26_bar          = env_present("SMRAST_NO_OPT_V26_BAR");
    c.no_opt_v26_img          = env_present("SMRAST_NO_OPT_V26_IMG");
    c.no_opt_v28_xfer         = env_present("SMRAST_NO_OPT_V28_XFER");
    c.no_opt_v29_bar          = env_present("SMRAST_NO_OPT_V29_BAR");
    c.no_opt_v29_copy         = env_present("SMRAST_NO_OPT_V29_COPY");
    c.no_opt_v31_mega_doa     = env_present("SMRAST_NO_OPT_V31_MEGA_DOA");
    c.no_opt_v32_pers_ovf_fs  = env_present("SMRAST_NO_OPT_V32_PERS_OVF_FS");
    c.no_opt_v33_pfp          = env_present("SMRAST_NO_OPT_V33_PFP");
    c.no_opt_v33_spk10        = env_present("SMRAST_NO_OPT_V33_SPK10");
    c.no_opt_v34_draw3d_pers  = env_present("SMRAST_NO_OPT_V34_DRAW3D_PERS");
    c.no_opt_v34_m4_64        = env_present("SMRAST_NO_OPT_V34_M4_64");
    c.no_pf_msaa2             = env_present("SMRAST_NO_PF_MSAA2");
    c.no_quad_inline          = env_present("SMRAST_NO_QUAD_INLINE");
    c.no_quad_tighten         = env_present("SMRAST_NO_QUAD_TIGHTEN");
    c.no_rg_barrier_elide     = env_present("SMRAST_NO_RG_BARRIER_ELIDE");
    c.no_ring_copy_pass       = env_present("SMRAST_NO_RING_COPY_PASS");
    c.no_ro_painter           = env_present("SMRAST_NO_RO_PAINTER");
    c.no_rp_reorder           = env_present("SMRAST_NO_RP_REORDER");
    c.no_sp_ovf               = env_present("SMRAST_NO_SP_OVF");
    c.no_sp_peel              = env_present("SMRAST_NO_SP_PEEL");
    c.no_storage_alias_rt     = env_present("SMRAST_NO_STORAGE_ALIAS_RT");
    c.no_storage_linear_alias = env_present("SMRAST_NO_STORAGE_LINEAR_ALIAS");
    c.no_vsfs_quad            = env_present("SMRAST_NO_VSFS_QUAD");
    c.no_vs_bda               = env_present("SMRAST_NO_VS_BDA");
    c.no_vs_quad_fuse         = env_present("SMRAST_NO_VS_QUAD_FUSE");
    c.no_vs_sort              = env_present("SMRAST_NO_VS_SORT");
    c.no_vs_tbuf              = env_present("SMRAST_NO_VS_TBUF");
    c.no_wave_bin_hoist       = env_present("SMRAST_NO_WAVE_BIN_HOIST");
    c.no_wave_cwd             = env_present("SMRAST_NO_WAVE_CWD");
    c.no_wave_hiz_defer       = env_present("SMRAST_NO_WAVE_HIZ_DEFER");
    c.no_wave_op_first        = env_present("SMRAST_NO_WAVE_OP_FIRST");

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

    c.discard_peels = c.no_opt_v33_spk10 ? 6u : 10u;
    if (const char* s = env_nonempty("SMRAST_DISCARD_PEELS")) {
        int v = std::atoi(s);
        if (v >= 1 && v <= 10) c.discard_peels = (uint32_t)v;
    }

    c.blend_peels = c.no_opt_v33_spk10 ? 6u : 10u;
    if (const char* s = env_nonempty("SMRAST_BLEND_PEELS")) {
        int v = std::atoi(s);
        if (v >= 1 && v <= 10) c.blend_peels = (uint32_t)v;
    }

    if (c.no_sp_ovf) {
        c.sp_ovf_rounds = 0u;
        c.sp_ovf_blend_rounds = 0u;
    } else {
        c.sp_ovf_rounds = c.no_opt_v11 ? 8u : 4u;
        c.sp_ovf_rounds_explicit = env_present("SMRAST_SP_OVF_ROUNDS");
        if (const char* s = env_nonempty("SMRAST_SP_OVF_ROUNDS")) {
            c.sp_ovf_rounds = (uint32_t)std::clamp(std::atoi(s), 0, 8);
        }
        c.sp_ovf_blend_rounds = 4u;
        c.sp_ovf_blend_rounds_explicit = env_present("SMRAST_SP_OVF_BLEND_ROUNDS");
        if (const char* s = env_nonempty("SMRAST_SP_OVF_BLEND_ROUNDS")) {
            c.sp_ovf_blend_rounds = (uint32_t)std::clamp(std::atoi(s), 0, 8);
        }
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
    } else if (c.no_opt_v5) {
        c.mdi_compact_min = 8u;
    } else if (c.no_opt_v9) {
        c.mdi_compact_min = 64u;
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
    add_bool("no_multi_queue", c.no_multi_queue, def.no_multi_queue);
    add_bool("async_dag", c.async_dag, def.async_dag);
    add_bool("no_persistent", c.no_persistent, def.no_persistent);
    add_u64("persistent_wgs", c.persistent_wgs, def.persistent_wgs);
    add_u64("pers_mask", c.pers_mask, def.pers_mask);
    add_bool("prof", c.prof, def.prof);
    add_bool("diag", c.diag, def.diag);
    add_bool("xray", c.xray, def.xray);
    add_bool("debug_caps", c.debug_caps, def.debug_caps);
    add_bool("debug_dispatch", c.debug_dispatch, def.debug_dispatch);
    add_u64("discard_peels", c.discard_peels, def.discard_peels);
    add_u64("blend_peels", c.blend_peels, def.blend_peels);
    add_u64("sp_ovf_rounds", c.sp_ovf_rounds, def.sp_ovf_rounds);
    add_u64("sp_ovf_blend_rounds", c.sp_ovf_blend_rounds, def.sp_ovf_blend_rounds);
    add_u64("mdi_compact_min", c.mdi_compact_min, def.mdi_compact_min);
    add_bool("no_equal_kdp1", c.no_equal_kdp1, def.no_equal_kdp1);
    add_bool("no_sp_peel", c.no_sp_peel, def.no_sp_peel);
    add_bool("no_fused_blend", c.no_fused_blend, def.no_fused_blend);
    add_bool("no_vs_sort", c.no_vs_sort, def.no_vs_sort);
    add_bool("no_msaa4", c.no_msaa4, def.no_msaa4);
    add_bool("pipe_stats", c.pipe_stats, def.pipe_stats);
    add_bool("rt_dbg", c.rt_dbg, def.rt_dbg);
    return os.str();
}

void sm_config_dump(const SmConfig& cfg, FILE* out) {
    if (!out) return;
    std::string s = sm_config_format_summary(cfg);
    std::fprintf(out, "%s\n", s.c_str());
}
