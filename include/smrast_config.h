#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

// ============================================================================
// SMRast-VK Centralized Runtime Configuration (SmConfig)
//
// Parses SMRAST_* environment variables once at startup into a strongly-typed
// struct, eliminating scattered/duplicate getenv() calls across the ICD.
//
// Compile with -DSMRAST_ENABLE_INTERNAL_KNOBS=0 to lock internal ablation and
// debug toggles to their compiled defaults (zero runtime knob matrix surface).
// ============================================================================

#ifndef SMRAST_ENABLE_INTERNAL_KNOBS
#define SMRAST_ENABLE_INTERNAL_KNOBS 1
#endif

struct SmConfig {
    // ------------------------------------------------------------------------
    // 1. Public Runtime & Device Selection Controls
    // ------------------------------------------------------------------------
    std::string backend_icd;          // SMRAST_BACKEND_ICD
    std::string shader_dir;           // SMRAST_SHADER_DIR
    std::string shader_cache_dir;     // SMRAST_SHADER_CACHE_DIR
    std::string profile = "auto";     // SMRAST_PROFILE (auto|h20|h100|rtx|mi300x|rdna|intel|generic)
    std::string raster_path;          // SMRAST_RASTER_PATH (auto|reference|optimized)
    std::string hopper_ptx;           // SMRAST_HOPPER_PTX ("0" disables Hopper PTX)
    int32_t     gpu_index = -1;       // SMRAST_GPU_INDEX (-1 = auto/all)
    int32_t     force_compute_qf = -1;// SMRAST_FORCE_COMPUTE_QF (-1 = auto)
    uint64_t    vram_cap_bytes = 0;   // SMRAST_VRAM_CAP_MB (0 = uncapped)
    uint32_t    num_slots = 0;        // SMRAST_NUM_SLOTS (0 = auto)
    bool        single_queue = false; // SMRAST_SINGLE_QUEUE
    bool        no_multi_queue = false; // SMRAST_NO_MULTI_QUEUE
    bool        allow_bar1_hvv = false; // SMRAST_ALLOW_BAR1_HVV
    bool        disable_bda = false;  // SMRAST_DISABLE_BDA
    bool        disable_bindless = false; // SMRAST_NO_BINDLESS || SMRAST_DISABLE_BINDLESS
    bool        disable_linear_alias = false; // SMRAST_DISABLE_LINEAR_ALIAS
    bool        no_rebar = false;     // SMRAST_NO_REBAR
    bool        no_stencil_alias = false; // SMRAST_NO_STENCIL_ALIAS
    bool        no_rt = false;        // SMRAST_NO_RT
    bool        no_pipeline_present = false; // SMRAST_NO_PIPELINE_PRESENT
    bool        no_async_wsi = false; // SMRAST_NO_ASYNC_WSI
    bool        async_dag = false;    // SMRAST_ASYNC_DAG && !SMRAST_NO_ASYNC_DAG
    bool        no_async_dag = false; // SMRAST_NO_ASYNC_DAG
    bool        no_persistent = false;// SMRAST_NO_PERSISTENT
    bool        persistent_wgs_explicit = false; // SMRAST_PERSISTENT_WGS present
    uint32_t    persistent_wgs = 0;   // SMRAST_PERSISTENT_WGS (0 = use profile default, [16..2048])
    bool        pers_mask_explicit = false; // SMRAST_PERS_MASK present
    uint32_t    pers_mask = 0x0Bu;    // SMRAST_PERS_MASK (0 if no_persistent)

    // ------------------------------------------------------------------------
    // 2. Diagnostics, Profiling & X-Ray Controls
    // ------------------------------------------------------------------------
    bool        dump_config = false;  // SMRAST_DUMP_CONFIG
    bool        debug_caps = false;   // SMRAST_DEBUG_CAPS
    bool        debug_dispatch = false; // SMRAST_DEBUG_DISPATCH
    bool        prof = false;         // SMRAST_PROF
    bool        diag = false;         // SMRAST_DIAG
    bool        cpu_prof = false;     // SMRAST_CPU_PROF
    bool        bar_prof = false;     // SMRAST_BAR_PROF
    bool        perf_diag = false;    // SMRAST_PERF_DIAG
    bool        timeline_diag = false;// SMRAST_TIMELINE_DIAG
    bool        wave_diag = false;    // SMRAST_WAVE_DIAG
    bool        trace = false;        // SMRAST_TRACE
    bool        trace_sync = false;   // SMRAST_TRACE_SYNC
    bool        dump_graph = false;   // SMRAST_DUMP_GRAPH
    bool        log_missing = false;  // SMRAST_LOG_MISSING
    bool        fault_trace = false;  // SMRAST_FAULT_TRACE
    bool        fault_sync = false;   // SMRAST_FAULT_SYNC
    bool        sync_audit = false;   // SMRAST_SYNC_AUDIT
    bool        xray = false;         // SMRAST_XRAY
    bool        xray_quiet = false;   // SMRAST_XRAY_QUIET
    bool        xray_sub = false;     // SMRAST_XRAY_SUB
    int32_t     xray_sub_start = 0;   // SMRAST_XRAY_SUB_START
    int32_t     xray_sub_end = 0;     // SMRAST_XRAY_SUB_END
    double      xray_min_top_ms = 0.08; // SMRAST_XRAY_MIN_US / 1000.0
    double      xray_min_sub_ms = 0.05; // SMRAST_XRAY_MIN_US / 1000.0
    bool        m4_inspect = false;   // SMRAST_M4_INSPECT
    bool        m5_xray = false;      // SMRAST_M5_XRAY
    bool        rt_dbg = false;       // SMRAST_RT_DBG
    bool        hopper_debug = false; // SMRAST_HOPPER_DEBUG

    // ------------------------------------------------------------------------
    // 3. Tuning Parameters (clamped to safe bounds at startup)
    // ------------------------------------------------------------------------
    uint64_t    alias_priv_cap_bytes = 2048ULL * 1024ULL * 1024ULL; // SMRAST_ALIAS_PRIV_CAP_MB
    uint32_t    bin_ctas_per_sm = 5u;      // SMRAST_BIN_CTAS_PER_SM [1..16]
    uint32_t    wave_split_ctas = 1u;      // SMRAST_WAVE_SPLIT_CTAS [0..3]
    uint32_t    discard_peels = 10u;       // SMRAST_DISCARD_PEELS [1..10] (6 if no_opt_v33_spk10)
    uint32_t    blend_peels = 10u;         // SMRAST_BLEND_PEELS [1..10] (6 if no_opt_v33_spk10)
    uint32_t    sp_ovf_rounds = 4u;        // SMRAST_SP_OVF_ROUNDS [0..8] (0 if no_sp_ovf, 8 if no_opt_v11)
    bool        sp_ovf_rounds_explicit = false;
    uint32_t    sp_ovf_blend_rounds = 4u;  // SMRAST_SP_OVF_BLEND_ROUNDS [0..8] (0 if no_sp_ovf)
    bool        sp_ovf_blend_rounds_explicit = false;
    uint32_t    dag_vs_lanes = 3u;         // SMRAST_DAG_VS_LANES [1..6]
    uint32_t    dag_vs_min_runs = 16u;     // SMRAST_DAG_VS_MIN_RUNS [>=2]
    uint32_t    dag_fs_lanes = 3u;         // SMRAST_DAG_FS_LANES [1..6]
    uint32_t    dag_fs_min_m = 16u;        // SMRAST_DAG_FS_MIN_M [>=2]
    uint32_t    hopper_cluster_max_tris = 16384u; // SMRAST_HOPPER_CLUSTER_MAX_TRIS
    uint32_t    hopper_uber_ctas = 0u;     // SMRAST_HOPPER_UBER_CTAS (0 = auto)
    uint32_t    curast_max_px = 32u;       // SMRAST_CURAST_MAX_PX [0..256]
    uint32_t    curast_dep_max_px = 32u;   // SMRAST_CURAST_DEP_MAX_PX [0..256]
    uint32_t    big_tri_tiles = 16u;       // SMRAST_BIG_TRI_TILES [1..256]
    int32_t     hopper_fip_1cta_max = -1;  // SMRAST_HOPPER_FIP_1CTA_MAX (-1 = default)
    int32_t     hopper_fip_dpc = -1;       // SMRAST_HOPPER_FIP_DPC (-1 = default)
    int32_t     hopper_fine_cta_mult = -1; // SMRAST_HOPPER_FINE_CTA_MULT (-1 = default, [0..8])
    int32_t     hopper_ovf_cta_mult = -1;  // SMRAST_HOPPER_OVF_CTA_MULT (-1 = default, [0..8])
    uint32_t    light_max_pairs = 0u;      // SMRAST_LIGHT_MAX_PAIRS [0..63]
    uint32_t    mdi_compact_min = 256u;    // SMRAST_MDI_COMPACT_MIN (8 if v5, 64 if v9)

    // ------------------------------------------------------------------------
    // 4. Feature & Internal Ablation Switches
    //    (Locked to defaults when SMRAST_ENABLE_INTERNAL_KNOBS == 0)
    // ------------------------------------------------------------------------
    bool        eager_pipe = false;               // SMRAST_EAGER_PIPE
    bool        force_a4_lower = false;           // SMRAST_FORCE_A4_LOWER
    bool        hopper_cluster = false;           // SMRAST_HOPPER_CLUSTER (present)
    bool        hopper_cluster_eq1 = false;       // SMRAST_HOPPER_CLUSTER == "1"
    bool        hopper_cluster_init = false;      // SMRAST_HOPPER_CLUSTER_INIT
    bool        hopper_mega_uber = false;         // SMRAST_HOPPER_MEGA_UBER == "1"
    bool        hopper_uber = false;              // SMRAST_HOPPER_UBER == "1"
    bool        hopper_uber_present = false;      // SMRAST_HOPPER_UBER != nullptr
    bool        hopper_fip_legacy = false;        // SMRAST_HOPPER_FIP_LEGACY
    bool        hopper_fip_multi = false;         // SMRAST_HOPPER_FIP_MULTI
    bool        hopper_no_clear = false;          // SMRAST_HOPPER_NO_CLEAR
    bool        hopper_no_copy = false;           // SMRAST_HOPPER_NO_COPY
    bool        hopper_no_depth = false;          // SMRAST_HOPPER_NO_DEPTH
    bool        hopper_no_depth64 = false;        // SMRAST_HOPPER_NO_DEPTH64
    bool        hopper_no_dpx_bin = false;        // SMRAST_HOPPER_NO_DPX_BIN
    bool        hopper_no_fine = false;           // SMRAST_HOPPER_NO_FINE
    bool        hopper_no_fine_bpeel = false;     // SMRAST_HOPPER_NO_FINE_BPEEL
    bool        hopper_no_fine_bpeel_cont = false;// SMRAST_HOPPER_NO_FINE_BPEEL_CONT
    bool        hopper_no_fine_sp = false;        // SMRAST_HOPPER_NO_FINE_SP
    bool        hopper_no_fine_sp_cont = false;   // SMRAST_HOPPER_NO_FINE_SP_CONT
    bool        hopper_no_fine_stn = false;       // SMRAST_HOPPER_NO_FINE_STN
    bool        hopper_no_fine_v17 = false;       // SMRAST_HOPPER_NO_FINE_V17
    bool        hopper_no_fused_ip = false;       // SMRAST_HOPPER_NO_FUSED_IP
    bool        hopper_no_hiz = false;            // SMRAST_HOPPER_NO_HIZ
    bool        hopper_no_idx_cache = false;      // SMRAST_HOPPER_NO_IDX_CACHE
    bool        hopper_no_m5_cls = false;         // SMRAST_HOPPER_NO_M5_CLS
    bool        hopper_no_painter64 = false;      // SMRAST_HOPPER_NO_PAINTER64
    bool        hopper_no_small_stn = false;      // SMRAST_HOPPER_NO_SMALL_STN
    bool        hopper_no_sub_painter = false;    // SMRAST_HOPPER_NO_SUB_PAINTER
    bool        hopper_no_uber = false;           // SMRAST_HOPPER_NO_UBER
    bool        no_hopper_l2 = false;             // SMRAST_NO_HOPPER_L2
    bool        discard_ret = false;              // SMRAST_DISCARD_RET
    bool        m4_no_qbatch = false;             // SMRAST_M4_NO_QBATCH
    bool        q2_planar = false;                // SMRAST_Q2_PLANAR
    bool        no_bl_ext = false;                // SMRAST_NO_BL_EXT
    bool        no_dead_mrt_slice = false;        // SMRAST_NO_DEAD_MRT_SLICE
    bool        no_se_equal_batch = false;        // SMRAST_NO_SE_EQUAL_BATCH
    bool        no_trivial_fd = false;            // SMRAST_NO_TRIVIAL_FD
    bool        nanite_ind_blend = false;         // SMRAST_NANITE_IND_BLEND
    bool        pipe_stats = false;               // SMRAST_PIPE_STATS
    bool        strict_ts_flush = false;          // SMRAST_STRICT_TS_FLUSH

    bool        no_alias_rt_linear = false;       // SMRAST_NO_ALIAS_RT_LINEAR
    bool        no_async_compile = false;         // SMRAST_NO_ASYNC_COMPILE
    bool        no_atomic_dep_wave = false;       // SMRAST_NO_ATOMIC_DEP_WAVE
    bool        no_bar2_rar_opt = false;          // SMRAST_NO_BAR2_RAR_OPT
    bool        no_batch_blend = false;           // SMRAST_NO_BATCH_BLEND
    bool        no_cross_rp = false;              // SMRAST_NO_CROSS_RP
    bool        no_cube6_batch = false;           // SMRAST_NO_CUBE6_BATCH
    bool        no_depth_alias = false;           // SMRAST_NO_DEPTH_ALIAS
    bool        no_direct_depth = false;          // SMRAST_NO_DIRECT_DEPTH
    bool        no_direct_depth_curast = false;   // SMRAST_NO_DIRECT_DEPTH_CURAST
    bool        no_direct_storage_rt = false;     // SMRAST_NO_DIRECT_STORAGE_RT
    bool        no_dx12_barrier_sync = false;     // SMRAST_NO_DX12_BARRIER_SYNC
    bool        no_equal_kdp1 = false;            // SMRAST_NO_EQUAL_KDP1
    bool        no_fine_stencil = false;          // SMRAST_NO_FINE_STENCIL
    bool        no_fq_depth_write = false;        // SMRAST_NO_FQ_DEPTH_WRITE
    bool        no_fs_pipe_cache = false;         // SMRAST_NO_FS_PIPE_CACHE
    bool        no_fused_blend = false;           // SMRAST_NO_FUSED_BLEND
    bool        no_fused_depth = false;           // SMRAST_NO_FUSED_DEPTH
    bool        no_hopper_ovf_direct = false;     // SMRAST_NO_HOPPER_OVF_DIRECT
    bool        no_idx_reuse = false;             // SMRAST_NO_IDX_REUSE
    bool        no_idx_snap = false;              // SMRAST_NO_IDX_SNAP
    bool        no_lazy_bar_wave = false;         // SMRAST_NO_LAZY_BAR_WAVE
    bool        no_light_coalesce = false;        // SMRAST_NO_LIGHT_COALESCE
    bool        no_linear_alias = false;          // SMRAST_NO_LINEAR_ALIAS
    bool        no_m4_presort = false;            // SMRAST_NO_M4_PRESORT
    bool        no_m4_spec = false;               // SMRAST_NO_M4_SPEC
    bool        no_m5_split = false;              // SMRAST_NO_M5_SPLIT
    bool        no_mdi_compact = false;           // SMRAST_NO_MDI_COMPACT
    bool        no_mode5 = false;                 // SMRAST_NO_MODE5
    bool        no_msaa4 = false;                 // SMRAST_NO_MSAA4
    bool        no_multifs_light = false;         // SMRAST_NO_MULTIFS_LIGHT
    bool        no_nanite_blend = false;          // SMRAST_NO_NANITE_BLEND
    bool        no_nanite_discard = false;        // SMRAST_NO_NANITE_DISCARD
    bool        no_nanite_fs = false;             // SMRAST_NO_NANITE_FS
    bool        no_occ_batch = false;             // SMRAST_NO_OCC_BATCH
    bool        no_opt_v4 = false;                // SMRAST_NO_OPT_V4
    bool        no_opt_v5 = false;                // SMRAST_NO_OPT_V5
    bool        no_opt_v7 = false;                // SMRAST_NO_OPT_V7
    bool        no_opt_v8 = false;                // SMRAST_NO_OPT_V8
    bool        no_opt_v9 = false;                // SMRAST_NO_OPT_V9
    bool        no_opt_v10 = false;               // SMRAST_NO_OPT_V10
    bool        no_opt_v11 = false;               // SMRAST_NO_OPT_V11
    bool        no_opt_v13 = false;               // SMRAST_NO_OPT_V13
    bool        no_opt_v26_bar = false;           // SMRAST_NO_OPT_V26_BAR
    bool        no_opt_v26_img = false;           // SMRAST_NO_OPT_V26_IMG
    bool        no_opt_v28_xfer = false;          // SMRAST_NO_OPT_V28_XFER
    bool        no_opt_v29_bar = false;           // SMRAST_NO_OPT_V29_BAR
    bool        no_opt_v29_copy = false;          // SMRAST_NO_OPT_V29_COPY
    bool        no_opt_v31_mega_doa = false;      // SMRAST_NO_OPT_V31_MEGA_DOA
    bool        no_opt_v32_pers_ovf_fs = false;   // SMRAST_NO_OPT_V32_PERS_OVF_FS
    bool        no_opt_v33_pfp = false;           // SMRAST_NO_OPT_V33_PFP
    bool        no_opt_v33_spk10 = false;         // SMRAST_NO_OPT_V33_SPK10
    bool        no_opt_v34_draw3d_pers = false;   // SMRAST_NO_OPT_V34_DRAW3D_PERS
    bool        no_opt_v34_m4_64 = false;         // SMRAST_NO_OPT_V34_M4_64
    bool        no_pf_msaa2 = false;              // SMRAST_NO_PF_MSAA2
    bool        no_quad_inline = false;           // SMRAST_NO_QUAD_INLINE
    bool        no_quad_tighten = false;          // SMRAST_NO_QUAD_TIGHTEN
    bool        no_rg_barrier_elide = false;      // SMRAST_NO_RG_BARRIER_ELIDE
    bool        no_ring_copy_pass = false;        // SMRAST_NO_RING_COPY_PASS
    bool        no_ro_painter = false;            // SMRAST_NO_RO_PAINTER
    bool        no_rp_reorder = false;            // SMRAST_NO_RP_REORDER
    bool        no_sp_ovf = false;                // SMRAST_NO_SP_OVF
    bool        no_sp_peel = false;               // SMRAST_NO_SP_PEEL
    bool        no_storage_alias_rt = false;      // SMRAST_NO_STORAGE_ALIAS_RT
    bool        no_storage_linear_alias = false;  // SMRAST_NO_STORAGE_LINEAR_ALIAS
    bool        no_vsfs_quad = false;             // SMRAST_NO_VSFS_QUAD
    bool        no_vs_bda = false;                // SMRAST_NO_VS_BDA
    bool        no_vs_quad_fuse = false;          // SMRAST_NO_VS_QUAD_FUSE
    bool        no_vs_sort = false;               // SMRAST_NO_VS_SORT
    bool        no_vs_tbuf = false;               // SMRAST_NO_VS_TBUF
    bool        no_wave_bin_hoist = false;        // SMRAST_NO_WAVE_BIN_HOIST
    bool        no_wave_cwd = false;              // SMRAST_NO_WAVE_CWD
    bool        no_wave_hiz_defer = false;        // SMRAST_NO_WAVE_HIZ_DEFER
    bool        no_wave_op_first = false;         // SMRAST_NO_WAVE_OP_FIRST
};

// Parse a fresh SmConfig snapshot from the current process environment.
SmConfig sm_config_load_from_env();

// Process-wide immutable config parsed once on first access.
const SmConfig& sm_config();

// Format a human-readable summary of all non-default settings.
std::string sm_config_format_summary(const SmConfig& cfg);

// Print non-default configuration overrides to `out`.
void sm_config_dump(const SmConfig& cfg, FILE* out = stderr);
