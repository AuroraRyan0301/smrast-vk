// smrast_hopper_ptx.h — Native NVIDIA Hopper (sm_90a / H20 / H100 / H200) CUDA/PTX 8.2 Backend
// Inline VK_NVX_binary_import (zero external-memory/semaphore handoff, raw 64-bit BDA pointers) +
// Hopper TMA Async Bulk Engine + DPX 3-way Min/Max + Hardware redux.sync + Single-Launch
// Co-Resident Persistent Bin+GridSync+Fine+HiZ Uber-Kernel + CUDA Driver API Cluster/DSMEM Engine.
#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include <atomic>
#include <mutex>
#include <vector>

// Exact 0-ULP-identical PTX translation of GLSL sm_interp_depth() (shaders/smrast_bin.comp:184-206):
// 48-bit compensated FP32 (e0*z0 + e1*z1 + e2*z2) / (e0 + e1 + e2) with strict .rn.f32 rounding.
// Safe when OUT aliases any input register.
#define SM_PTX_INTERP_DEPTH(E0, E1, E2, Z0, Z1, Z2, OUT) \
    "\n    {\n" \
    "        .reg .f32 %smz_e0, %smz_e1, %smz_e2, %smz_z0, %smz_z1, %smz_z2;\n" \
    "        .reg .f32 %smz_p0, %smz_r0, %smz_p1, %smz_r1, %smz_p2, %smz_r2;\n" \
    "        .reg .f32 %smz_t0, %smz_t1, %smz_s01, %smz_e01, %smz_nh, %smz_nl;\n" \
    "        .reg .f32 %smz_d01, %smz_ed01, %smz_dh, %smz_dl, %smz_id, %smz_q, %smz_rem;\n" \
    "        mov.f32 %smz_e0, " E0 "; mov.f32 %smz_e1, " E1 "; mov.f32 %smz_e2, " E2 ";\n" \
    "        mov.f32 %smz_z0, " Z0 "; mov.f32 %smz_z1, " Z1 "; mov.f32 %smz_z2, " Z2 ";\n" \
    "        mul.rn.f32 %smz_p0, %smz_e0, %smz_z0; neg.f32 %smz_t0, %smz_p0; fma.rn.f32 %smz_r0, %smz_e0, %smz_z0, %smz_t0;\n" \
    "        mul.rn.f32 %smz_p1, %smz_e1, %smz_z1; neg.f32 %smz_t0, %smz_p1; fma.rn.f32 %smz_r1, %smz_e1, %smz_z1, %smz_t0;\n" \
    "        mul.rn.f32 %smz_p2, %smz_e2, %smz_z2; neg.f32 %smz_t0, %smz_p2; fma.rn.f32 %smz_r2, %smz_e2, %smz_z2, %smz_t0;\n" \
    "        add.rn.f32 %smz_s01, %smz_p0, %smz_p1;\n" \
    "        sub.rn.f32 %smz_t0, %smz_s01, %smz_p0;\n" \
    "        sub.rn.f32 %smz_t1, %smz_s01, %smz_t0; sub.rn.f32 %smz_t1, %smz_p0, %smz_t1;\n" \
    "        sub.rn.f32 %smz_t0, %smz_p1, %smz_t0; add.rn.f32 %smz_e01, %smz_t1, %smz_t0;\n" \
    "        add.rn.f32 %smz_nh, %smz_s01, %smz_p2;\n" \
    "        sub.rn.f32 %smz_t0, %smz_nh, %smz_s01;\n" \
    "        sub.rn.f32 %smz_t1, %smz_nh, %smz_t0; sub.rn.f32 %smz_t1, %smz_s01, %smz_t1;\n" \
    "        sub.rn.f32 %smz_t0, %smz_p2, %smz_t0; add.rn.f32 %smz_t0, %smz_t1, %smz_t0;\n" \
    "        add.rn.f32 %smz_nl, %smz_e01, %smz_t0; add.rn.f32 %smz_nl, %smz_nl, %smz_r0;\n" \
    "        add.rn.f32 %smz_t1, %smz_r1, %smz_r2; add.rn.f32 %smz_nl, %smz_nl, %smz_t1;\n" \
    "        add.rn.f32 %smz_d01, %smz_e0, %smz_e1;\n" \
    "        sub.rn.f32 %smz_t0, %smz_d01, %smz_e0;\n" \
    "        sub.rn.f32 %smz_t1, %smz_d01, %smz_t0; sub.rn.f32 %smz_t1, %smz_e0, %smz_t1;\n" \
    "        sub.rn.f32 %smz_t0, %smz_e1, %smz_t0; add.rn.f32 %smz_ed01, %smz_t1, %smz_t0;\n" \
    "        add.rn.f32 %smz_dh, %smz_d01, %smz_e2;\n" \
    "        sub.rn.f32 %smz_t0, %smz_dh, %smz_d01;\n" \
    "        sub.rn.f32 %smz_t1, %smz_dh, %smz_t0; sub.rn.f32 %smz_t1, %smz_d01, %smz_t1;\n" \
    "        sub.rn.f32 %smz_t0, %smz_e2, %smz_t0; add.rn.f32 %smz_t0, %smz_t1, %smz_t0;\n" \
    "        add.rn.f32 %smz_dl, %smz_ed01, %smz_t0;\n" \
    "        rcp.rn.f32 %smz_id, %smz_dh;\n" \
    "        mul.rn.f32 %smz_q, %smz_nh, %smz_id;\n" \
    "        neg.f32 %smz_t0, %smz_dh;\n" \
    "        fma.rn.f32 %smz_t1, %smz_t0, %smz_q, %smz_nh;\n" \
    "        fma.rn.f32 %smz_q, %smz_id, %smz_t1, %smz_q;\n" \
    "        fma.rn.f32 %smz_rem, %smz_t0, %smz_q, %smz_nh;\n" \
    "        add.rn.f32 %smz_rem, %smz_rem, %smz_nl;\n" \
    "        mul.rn.f32 %smz_t1, %smz_q, %smz_dl;\n" \
    "        sub.rn.f32 %smz_rem, %smz_rem, %smz_t1;\n" \
    "        fma.rn.f32 " OUT ", %smz_rem, %smz_id, %smz_q;\n" \
    "    }\n"

struct SmDevice;
struct SmCommandBuffer;
struct SmImage;

struct SmHopperStats {
    std::atomic<uint64_t> tma_clears{0};
    std::atomic<uint64_t> tma_copies{0};
    std::atomic<uint64_t> hiz_redux{0};
    std::atomic<uint64_t> depth_only{0};
    std::atomic<uint64_t> direct_depth_only{0};
    std::atomic<uint64_t> dpx_fine{0};
    std::atomic<uint64_t> uber_bin_fine{0};
    std::atomic<uint64_t> uber_mega_bin_fine{0};
    std::atomic<uint64_t> cluster_dsmem{0};
    std::atomic<uint64_t> fused_indprep_idxscan{0};
    std::atomic<uint64_t> painter_subtile_fine{0};
    std::atomic<uint64_t> dpx_fine_sp{0};
    std::atomic<uint64_t> small_stencil_only{0};
    std::atomic<uint64_t> dpx_fine_stencil{0};
    std::atomic<uint64_t> dpx_bin{0};
    std::atomic<uint64_t> dpx_fine_v17{0};
    std::atomic<uint64_t> dpx_fine_bpeel{0};
    std::atomic<uint64_t> def_light_fine{0};
    std::atomic<uint64_t> painter64{0};
    std::atomic<uint64_t> m5_bin_cls{0};
    std::atomic<uint64_t> clear_act_tiles{0};
};

struct SmHopperBackend {
    bool enabled = false;           // Master switch (auto on Hopper + VK_NVX_binary_import + BDA)
    bool ready = false;             // True once PTX modules compiled & sync buffers allocated
    bool has_nvx_binary = false;    // VK_NVX_binary_import enabled on real_dev
    bool has_cluster_launch = false;// Hopper Thread Block Cluster support (libcuda.so.1)
    bool use_tma_clear = true;
    bool use_hiz_redux = true;
    bool use_depth_only = true;
    bool use_dpx_fine = true;
    bool use_uber_kernel = true;
    bool use_tma_copy = true;

    uint32_t sm_count = 78;         // Dynamically probed via libcuda (78 on H20, 132 on H100/H200)
    uint32_t uber_ctas = 78;        // Co-resident CTAs for grid-barrier Uber-Kernel (1 CTA/SM guaranteed)
    uint32_t max_smem_optin = 232448;
    uint32_t l2_cache_bytes = 62914560;
    uint32_t cc_major = 0;
    uint32_t cc_minor = 0;

    // Inline Vulkan-CUDA (VK_NVX_binary_import) modules & functions
    VkCuModuleNVX   mod_tma_clear    = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_tma_clear_u32 = VK_NULL_HANDLE; // TMA bulk fill 32-bit pattern (depth/stencil/4B color/tile_counts)
    VkCuFunctionNVX fn_tma_clear_u64 = VK_NULL_HANDLE; // TMA bulk fill 64-bit pattern (vis_px / tile_hiz / 8B color)
    VkCuFunctionNVX fn_tma_clear_16b = VK_NULL_HANDLE; // TMA bulk fill 128-bit pattern (16B HDR color)
    VkCuFunctionNVX fn_tma_copy_buf  = VK_NULL_HANDLE; // TMA double-buffered async bulk copy (global -> SMEM -> global)
    VkCuFunctionNVX fn_bda_copy_buf   = VK_NULL_HANDLE; // Opt 29.1: 256-thread vectorized BDA compute copy (any alignment/mem type, 0 CE handoff!)
    VkCuFunctionNVX fn_bda_copy_batch = VK_NULL_HANDLE; // Batched 1-warp-per-region BDA scatter copy (eliminates per-region CE/compute launch overhead)

    VkCuModuleNVX   mod_hiz_redux    = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_hiz_redux     = VK_NULL_HANDLE; // Hardware redux.sync.min/max.u32 Hi-Z + optional VisBuf clear

    VkCuModuleNVX   mod_depth_only   = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_depth_only    = VK_NULL_HANDLE; // Persistent work-stealing Depth-Only flush + VisBuf self-clear
    VkCuFunctionNVX fn_direct_ddo    = VK_NULL_HANDLE; // Hopper DPX 3-way AABB + L1/L2 atomic Depth-Only fast path

    VkCuModuleNVX   mod_dpx_fine     = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_dpx_fine      = VK_NULL_HANDLE; // Native sm_90a Persistent Work-Stealing Fine + Fused Depth + Redux Hi-Z

    VkCuModuleNVX   mod_uber_rast    = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_uber_bin_fine = VK_NULL_HANDLE;      // Single-Launch Co-Resident Persistent Bin + GridBarrier + Fine + Depth + Hi-Z
    VkCuModuleNVX   mod_uber_mega    = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_uber_mega_bf  = VK_NULL_HANDLE;      // Full Indirect Mega-Batch + BDA Index Reuse + Near Clip + GridBarrier + Fine + Nanite/Depth+HiZ
    VkCuModuleNVX   mod_fused_ip     = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_fused_ip      = VK_NULL_HANDLE;      // v1.7 Fused Reset + Parallel BDA IndPrep + 1-Warp-Per-Draw redux.sync IdxScan
    VkCuFunctionNVX fn_fused_ip_1cta = VK_NULL_HANDLE;      // v1.9 Single-CTA 1-Thread-Per-Draw FusedIP + Warp-Ballot Miss Scan (0 Global Barrier!)
    VkCuModuleNVX   mod_painter_sub  = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_painter_sub   = VK_NULL_HANDLE;      // v1.7 4-Way 8x8 Sub-Tile Reverse Painter-Only Fine (64 CTAs on 64x64!)
    VkCuModuleNVX   mod_painter64_bin  = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_painter64_bin   = VK_NULL_HANDLE;    // v2.0 Zero-Atomic 64-bit 8x8 Bitmask Painter Bin (W<=64, H<=64)
    VkCuModuleNVX   mod_painter64_fine = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_painter64_fine  = VK_NULL_HANDLE;    // v2.0 4-Warp Strict-Descending Early-Exit Painter64 Fine (256x128)
    VkCuModuleNVX   mod_depth64_fine   = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_depth64_fine    = VK_NULL_HANDLE;    // v2.0 64-CTA 8x8 Sub-Tile Zero-Reduction Exact Depth64 Fine (64x64)
    VkCuModuleNVX   mod_dpx_fine_sp  = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_dpx_fine_sp   = VK_NULL_HANDLE;      // v1.7 Dedicated sm_90a Single-Pass Top-K Discard Fine (BATCH=128, 8x4 s_sub, Nanite PL)
    VkCuModuleNVX   mod_small_stn    = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_small_stn     = VK_NULL_HANDLE;      // v1.7 Zero-Bin Single-Launch Small-Tri Stencil-Only Rasterizer
    VkCuModuleNVX   mod_fine_stn     = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_fine_stn      = VK_NULL_HANDLE;      // v1.7 Dedicated sm_90a Mode-6 Stencil-Only Fine (BATCH=128, 8x4 s_sub)
    VkCuModuleNVX   mod_def_light    = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_def_light     = VK_NULL_HANDLE;      // v1.9 Coalesced Deferred Lighting In-Register Stencil + Multi-Layer Light Fine
    VkCuModuleNVX   mod_dpx_bin      = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_dpx_bin       = VK_NULL_HANDLE;      // v1.7 1.8KB-SMEM 8-CTA/SM Hopper sm_90a DPX Mega-Bin & Single-Bin
    VkCuModuleNVX   mod_dpx_fine_v17 = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_dpx_fine_v17  = VK_NULL_HANDLE;      // v1.7 Upgraded Mode-0 Fine (BATCH=128, 8x4 s_sub, s_tkey, HiZ-EQ, Early/Compact Stn)
    VkCuModuleNVX   mod_dpx_fine_bpeel = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_dpx_fine_bpeel  = VK_NULL_HANDLE;    // v1.7 Mode-5 sp_blend Fine (32-bit Top-K t0..t5, k=2..6, Early/Compact Stn, Nanite PL)
    VkCuModuleNVX   mod_m5_bin_cls     = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_m5_bin_cls      = VK_NULL_HANDLE;    // Wave 3G Native sm_90a Mode-8 Material/Z-Bucket Classifier
    VkCuModuleNVX   mod_clear_act      = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_clear_act       = VK_NULL_HANDLE;    // Wave 3G Fast 256-tiles/WG Active Tile Count & Flag Clear

    // Dedicated GPU-resident sync buffer for sense-reversing Grid Barrier & work-stealing cursors (4 KB, BDA)
    // Layout (uint32_t): [0]=arrive_cnt, [1]=gen, [2]=bin_cursor, [3]=fine_cursor, [4..15]=scratch
    VkBuffer       sync_buf = VK_NULL_HANDLE;
    VkDeviceMemory sync_mem = VK_NULL_HANDLE;
    uint64_t       sync_bda = 0;

    // Real VK_KHR_external_memory_fd + VK_KHR_external_semaphore_fd 4-SM Cluster+DSMEM Engine state
    bool has_ext_mem_fd = false;
    bool has_ext_sem_fd = false;
    bool cluster_ext_ready = false;
    bool use_cluster_dsmem = false;
    void* cu_stream = nullptr;
    void* cu_cluster_raster_mod = nullptr;
    void* cu_cluster_dsmem_fine_fn = nullptr;
    static constexpr uint32_t CLUSTER_SEM_RING = 8;
    VkSemaphore vk_to_cu_sem[CLUSTER_SEM_RING] = {};
    VkSemaphore cu_to_vk_sem[CLUSTER_SEM_RING] = {};
    void*       cu_wait_ext_sem[CLUSTER_SEM_RING] = {};
    void*       cu_sig_ext_sem[CLUSTER_SEM_RING] = {};
    uint32_t    cluster_sem_idx = 0;

    // Optional Multi-Queue Async Compute pool (backed by H20's 8 hardware VK_QUEUE_COMPUTE_BIT queues)
    std::vector<VkQueue> async_queues;
    std::atomic<uint32_t> async_q_cursor{0};

    // Optional libcuda.so.1 handle for Hopper Cluster + DSMEM (cuLaunchKernelEx)
    void* libcuda_dl = nullptr;
    void* cu_ctx = nullptr;
    void* cu_cluster_mod = nullptr;
    void* cu_cluster_fn = nullptr;

    SmHopperStats stats;
};

// Lifecycle
bool sm_hopper_init(SmDevice* dev);
void sm_hopper_destroy(SmDevice* dev);
void sm_hopper_print_stats(const SmHopperBackend& H);
// Opt 16.1: Shared PTX 8.2 compiler with Hopper 60MB L2 cache policy expansion & safe automatic fallback
bool sm_hopper_compile_ptx_module(SmDevice* dev, const char* name, const char* raw_ptx, VkCuModuleNVX* out_mod);

// Inline VK_NVX_binary_import dispatch hooks (return true if executed via Hopper PTX, false -> Vulkan fallback)
bool sm_hopper_try_clear(SmCommandBuffer* scb,
                         SmImage* const col_imgs[8],
                         SmImage* dep_img,
                         uint32_t W, uint32_t H,
                         uint32_t clear_mask,
                         const uint32_t clear_words[8][4],
                         float clear_depth,
                         uint32_t clear_stencil,
                         bool is_partial,
                         const uint32_t clear_rect[4]);

bool sm_hopper_try_clear_u32_range(SmCommandBuffer* scb,
                                   uint64_t dst_bda,
                                   uint64_t byte_size,
                                   uint32_t value);

bool sm_hopper_try_copy_buf(SmCommandBuffer* scb,
                            uint64_t src_bda, uint64_t dst_bda,
                            uint64_t byte_size);

bool sm_hopper_try_bda_copy_buf(SmCommandBuffer* scb,
                                uint64_t src_bda, uint64_t dst_bda,
                                uint64_t byte_size);

bool sm_hopper_try_bda_copy_batch(SmCommandBuffer* scb,
                                  uint64_t src_bda, uint64_t dst_bda,
                                  const VkBufferCopy* regions, uint32_t count);

bool sm_hopper_try_hiz_update(SmCommandBuffer* scb,
                              uint64_t active_tiles_bda,
                              uint64_t depth_bda,
                              uint64_t hiz_bda,
                              uint64_t disp_cmds_bda,
                              uint64_t vis_bda,
                              uint32_t W, uint32_t H,
                              uint32_t tx, uint32_t ty,
                              uint32_t direct_2d_flags,
                              uint32_t ws_cursor,
                              uint32_t launch_wgs);

bool sm_hopper_try_depth_only(SmCommandBuffer* scb,
                              uint64_t tris_bda,
                              uint64_t vis_bda,
                              uint64_t depth_bda,
                              uint64_t active_tiles_bda,
                              uint64_t disp_cmds_bda,
                              uint32_t W, uint32_t H,
                              uint32_t depth_write,
                              uint32_t tx, uint32_t ty,
                              bool direct_2d,
                              uint32_t ws_cursor,
                              uint32_t launch_wgs);

bool sm_hopper_try_fine(SmCommandBuffer* scb,
                        uint64_t tris_bda,
                        uint64_t tile_counts_bda,
                        uint64_t tile_bins_bda,
                        uint64_t vis_bda,
                        uint64_t depth_bda,
                        uint64_t active_tiles_bda,
                        uint64_t tile_hiz_bda,
                        uint64_t disp_cmds_bda,
                        uint32_t W, uint32_t H,
                        uint32_t tx, uint32_t ty,
                        uint32_t max_tris_per_tile,
                        uint32_t flags,
                        uint32_t flags2,
                        float min_db, float max_db,
                        uint32_t meta_idx,
                        uint32_t launch_wgs);

// Single-Launch Co-Resident Persistent Uber-Kernel:
// Fuses Bin (DPX 3-way AABB + CuRast micro-tri atomic) -> GPU Grid Barrier -> Fine (+ optional Fused Depth + Redux Hi-Z)
bool sm_hopper_try_uber_bin_fine_hiz(SmCommandBuffer* scb,
                                     uint64_t clip_verts_bda,
                                     uint64_t tris_bda,
                                     uint64_t tile_counts_bda,
                                     uint64_t tile_bins_bda,
                                     uint64_t vis_bda,
                                     uint64_t depth_bda,
                                     uint64_t active_tiles_bda,
                                     uint64_t tile_hiz_bda,
                                     uint64_t disp_cmds_bda,
                                     uint32_t total_tris,
                                     uint32_t vert_stride_vec4,
                                     uint32_t W, uint32_t H,
                                     uint32_t tx, uint32_t ty,
                                     uint32_t max_tris_per_tile,
                                     uint32_t bin_flags,
                                     uint32_t fine_flags,
                                     uint32_t fine_flags2,
                                     float vp_x, float vp_y, float vp_w, float vp_h,
                                     float vp_min_d, float vp_max_d,
                                     int32_t sc_x0, int32_t sc_y0, int32_t sc_x1, int32_t sc_y1,
                                     uint32_t tris_per_inst, uint32_t verts_per_inst,
                                     float min_db, float max_db,
                                     uint32_t meta_idx,
                                     uint64_t sync_bda = 0ULL);

// Standalone Hopper Thread Block Cluster + DSMEM + TMA self-test & benchmark via libcuda cuLaunchKernelEx
bool sm_hopper_run_cluster_dsmem_selftest(SmDevice* dev, double* out_us = nullptr);

// Full Indirect Mega-Batch + BDA Index Reuse + Near-Plane Clip + CuRast + GridBarrier + Fine + Nanite/Depth+HiZ
bool sm_hopper_init_mega_uber(SmDevice* dev);
void sm_hopper_destroy_mega_uber(SmDevice* dev);
bool sm_hopper_try_uber_mega_bin_fine(SmCommandBuffer* scb,
                                      uint64_t clip_verts_bda,
                                      uint64_t tris_bda,
                                      uint64_t tile_counts_bda,
                                      uint64_t tile_bins_bda,
                                      uint64_t vis_bda,
                                      uint64_t depth_bda,
                                      uint64_t active_tiles_bda,
                                      uint64_t tile_hiz_bda,
                                      uint64_t disp_cmds_bda,
                                      uint64_t mega_meta_bda,
                                      uint64_t mega_idx_bda,
                                      uint32_t mega_base,
                                      uint32_t K,
                                      uint32_t vert_stride_vec4,
                                      uint32_t W, uint32_t H,
                                      uint32_t tx, uint32_t ty,
                                      uint32_t max_tris_per_tile,
                                      uint32_t bin_flags,
                                      uint32_t bin_flags2,
                                      uint32_t fine_flags,
                                      uint32_t fine_flags2,
                                      float vp_x, float vp_y, float vp_w, float vp_h,
                                      float vp_min_d, float vp_max_d,
                                      int32_t sc_x0, int32_t sc_y0, int32_t sc_x1, int32_t sc_y1,
                                      float dbias_const, float dbias_slope, float dbias_clamp,
                                      float min_db, float max_db,
                                      uint32_t extra_v_base, uint32_t extra_t_base,
                                      uint32_t meta_idx,
                                      uint64_t sync_bda = 0ULL);

// v1.7 Native Hopper sm_90a Live-Gameplay Accelerators (src/smrast_hopper_v17.cpp)
bool sm_hopper_init_v17(SmDevice* dev);
void sm_hopper_destroy_v17(SmDevice* dev);
bool sm_hopper_try_fused_indprep_idxscan(SmCommandBuffer* scb,
                                         uint32_t meta_base,
                                         uint32_t K,
                                         uint32_t max_verts,
                                         uint32_t max_tris,
                                         uint32_t meta_idx,
                                         uint32_t num_ws_vs_runs,
                                         uint32_t nanite_topo_packed,
                                         uint32_t mode_flags,
                                         uint32_t slot_idx = 0u);
bool sm_hopper_try_painter_subtile_fine(SmCommandBuffer* scb,
                                        uint64_t tris_bda,
                                        uint64_t tile_counts_bda,
                                        uint64_t tile_bins_bda,
                                        uint64_t vis_bda,
                                        uint64_t depth_bda,
                                        uint32_t W, uint32_t H_px,
                                        uint32_t tx, uint32_t ty,
                                        uint32_t max_tris_per_tile,
                                        uint32_t flags,
                                        uint32_t flags2,
                                        float min_db, float max_db,
                                        uint32_t meta_idx,
                                        uint64_t sync_bda = 0ULL);
bool sm_hopper_try_fine_sp(SmCommandBuffer* scb,
                           uint64_t tris_bda,
                           uint64_t tile_counts_bda,
                           uint64_t tile_bins_bda,
                           uint64_t vis_bda,
                           uint64_t depth_bda,
                           uint64_t active_tiles_bda,
                           uint64_t tile_hiz_bda,
                           uint64_t disp_cmds_bda,
                           uint32_t W, uint32_t H_px,
                           uint32_t tx, uint32_t ty,
                           uint32_t max_tris_per_tile,
                           uint32_t flags,
                           uint32_t flags2,
                           float min_db, float max_db,
                           uint32_t meta_idx,
                           uint32_t launch_wgs,
                           uint32_t active_base = 0u,
                           uint32_t in_hdr_idx = 8u);

// v1.7 Native Hopper sm_90a Stencil-Only Accelerators (src/smrast_hopper_stencil.cpp)
bool sm_hopper_init_stencil(SmDevice* dev);
void sm_hopper_destroy_stencil(SmDevice* dev);
bool sm_hopper_try_small_stencil_only(SmCommandBuffer* scb,
                                      uint64_t clip_verts_bda,
                                      uint64_t depth_bda,
                                      uint64_t stencil_bda,
                                      uint32_t tri_count,
                                      uint32_t vert_stride_vec4,
                                      uint32_t W, uint32_t H_px,
                                      uint32_t tx, uint32_t ty,
                                      uint32_t flags,
                                      uint32_t flags2,
                                      float vp_x, float vp_y, float vp_w, float vp_h,
                                      float vp_min_d, float vp_max_d,
                                      int32_t sc_x0, int32_t sc_y0, int32_t sc_x1, int32_t sc_y1,
                                      float min_db, float max_db,
                                      uint32_t stn_front_cfg,
                                      uint32_t stn_back_cfg,
                                      uint32_t stn_refs,
                                      uint32_t stn_flags);
bool sm_hopper_try_fine_stencil(SmCommandBuffer* scb,
                                uint64_t tris_bda,
                                uint64_t tile_counts_bda,
                                uint64_t tile_bins_bda,
                                uint64_t depth_bda,
                                uint64_t active_tiles_bda,
                                uint64_t disp_cmds_bda,
                                uint64_t stencil_bda,
                                uint32_t W, uint32_t H_px,
                                uint32_t tx, uint32_t ty,
                                uint32_t max_tris_per_tile,
                                uint32_t flags,
                                uint32_t flags2,
                                float min_db, float max_db,
                                uint32_t meta_idx,
                                uint32_t stn_front_cfg,
                                uint32_t stn_back_cfg,
                                uint32_t stn_refs,
                                uint32_t stn_flags,
                                uint32_t launch_wgs);

// v1.9 Coalesced Deferred Lighting In-Register Stencil-Volume + Multi-Layer Additive Light-Shade Fine
bool sm_hopper_try_deferred_light_fine(SmCommandBuffer* scb,
                                       uint64_t tris_bda,
                                       uint64_t tile_counts_bda,
                                       uint64_t tile_bins_bda,
                                       uint64_t vis_bda,
                                       uint64_t depth_bda,
                                       uint64_t stencil_bda,
                                       uint64_t active_tiles_bda,
                                       uint64_t disp_cmds_bda,
                                       uint32_t W, uint32_t H_px,
                                       uint32_t tx, uint32_t ty,
                                       uint32_t max_tris_per_tile,
                                       uint32_t meta_idx,
                                       uint32_t num_pairs,
                                       uint32_t max_layers,
                                       uint32_t dop_packed,
                                       uint32_t mark_stn_f,
                                       uint32_t mark_stn_b,
                                       uint32_t mark_stn_refs,
                                       uint32_t shade_stn_f,
                                       uint32_t shade_stn_b,
                                       uint32_t shade_stn_refs,
                                       uint64_t shade_dtest_mask,
                                       uint32_t launch_wgs);

// v1.7 Native Hopper sm_90a DPX Mega-Bin & Single-Bin Accelerator (src/smrast_hopper_bin.cpp)
bool sm_hopper_init_bin(SmDevice* dev);
void sm_hopper_destroy_bin(SmDevice* dev);
bool sm_hopper_try_dpx_bin(SmCommandBuffer* scb,
                           uint64_t clip_verts_bda,
                           uint64_t tris_bda,
                           uint64_t tile_counts_bda,
                           uint64_t tile_bins_bda,
                           uint64_t vis_bda,
                           uint64_t depth_bda,
                           uint64_t active_tiles_bda,
                           uint64_t disp_cmds_bda,
                           uint64_t tile_hiz_bda,
                           uint64_t mega_meta_bda,
                           uint64_t mega_idx_bda,
                           uint32_t tri_count,
                           uint32_t vert_stride_vec4,
                           uint32_t W, uint32_t H_px,
                           uint32_t tx, uint32_t ty,
                           uint32_t max_tris_per_tile,
                           uint32_t flags,
                           uint32_t flags2,
                           float vp_x, float vp_y, float vp_w, float vp_h,
                           float vp_min_d, float vp_max_d,
                           int32_t sc_x0, int32_t sc_y0, int32_t sc_x1, int32_t sc_y1,
                           uint32_t tpi, uint32_t vpi,
                           uint32_t extra_v_base, uint32_t extra_t_base,
                           float dbias_const, float dbias_slope, float dbias_clamp,
                           float min_db, float max_db,
                           uint32_t base0, uint32_t base1,
                           uint32_t meta_idx,
                           uint32_t grid_ctas);

// v2.0 Native Hopper sm_90a Zero-Atomic 64-bit 8x8 Bitmask Painter64 Bin + Strict-Descending Fine (W<=64, H<=64)
bool sm_hopper_try_painter64_bin(SmCommandBuffer* scb,
                                 uint64_t clip_verts_bda,
                                 uint64_t tris_bda,
                                 uint64_t tile_counts_bda,
                                 uint64_t tile_bins_bda,
                                 uint64_t disp_cmds_bda,
                                 uint32_t tri_count,
                                 uint32_t vert_stride_vec4,
                                 uint32_t W, uint32_t H_px,
                                 uint32_t flags,
                                 uint32_t flags2,
                                 float vp_x, float vp_y, float vp_w, float vp_h,
                                 float vp_min_d, float vp_max_d,
                                 int32_t sc_x0, int32_t sc_y0, int32_t sc_x1, int32_t sc_y1,
                                 uint32_t tpi, uint32_t vpi,
                                 uint32_t extra_v_base, uint32_t extra_t_base,
                                 float dbias_const, float dbias_slope, float dbias_clamp,
                                 uint32_t meta_idx);

bool sm_hopper_try_painter64_fine(SmCommandBuffer* scb,
                                  uint64_t tris_bda,
                                  uint64_t tile_counts_bda,
                                  uint64_t tile_bins_bda,
                                  uint64_t vis_bda,
                                  uint64_t depth_bda,
                                  uint32_t tri_count,
                                  uint32_t W, uint32_t H_px,
                                  uint32_t tx, uint32_t ty,
                                  uint32_t flags,
                                  float min_db, float max_db,
                                  uint32_t meta_idx);

bool sm_hopper_try_depth64_fine(SmCommandBuffer* scb,
                                uint64_t tris_bda,
                                uint64_t tile_counts_bda,
                                uint64_t tile_bins_bda,
                                uint64_t vis_bda,
                                uint64_t depth_bda,
                                uint32_t tri_count,
                                uint32_t W, uint32_t H_px,
                                uint32_t tx, uint32_t ty,
                                uint32_t flags,
                                float min_db, float max_db,
                                uint32_t meta_idx);

// v1.7 Native Hopper sm_90a Upgraded Mode-0 & Mode-5 Fine Rasterizers (src/smrast_hopper_fine_v17.cpp)
bool sm_hopper_init_fine_v17(SmDevice* dev);
void sm_hopper_destroy_fine_v17(SmDevice* dev);
bool sm_hopper_try_fine_v17(SmCommandBuffer* scb,
                            uint64_t tris_bda,
                            uint64_t tile_counts_bda,
                            uint64_t tile_bins_bda,
                            uint64_t vis_bda,
                            uint64_t depth_bda,
                            uint64_t active_tiles_bda,
                            uint64_t tile_hiz_bda,
                            uint64_t disp_cmds_bda,
                            uint64_t stencil_bda,
                            uint32_t W, uint32_t H_px,
                            uint32_t tx, uint32_t ty,
                            uint32_t max_tris_per_tile,
                            uint32_t flags,
                            uint32_t flags2,
                            float min_db, float max_db,
                            uint32_t meta_idx,
                            uint32_t stn_front_cfg,
                            uint32_t stn_back_cfg,
                            uint32_t stn_refs,
                            uint32_t stn_flags,
                            uint32_t launch_wgs);
bool sm_hopper_try_fine_bpeel(SmCommandBuffer* scb,
                              uint64_t tris_bda,
                              uint64_t tile_counts_bda,
                              uint64_t tile_bins_bda,
                              uint64_t vis_bda,
                              uint64_t depth_bda,
                              uint64_t active_tiles_bda,
                              uint64_t disp_cmds_bda,
                              uint64_t stencil_bda,
                              uint32_t W, uint32_t H_px,
                              uint32_t tx, uint32_t ty,
                              uint32_t max_tris_per_tile,
                              uint32_t flags,
                              uint32_t flags2,
                              float min_db, float max_db,
                              uint32_t meta_idx,
                              uint32_t stn_front_cfg,
                              uint32_t stn_back_cfg,
                              uint32_t stn_refs,
                              uint32_t stn_flags,
                              uint32_t launch_wgs,
                              uint32_t active_base = 0u,
                              uint32_t in_hdr_idx = 8u);
bool sm_hopper_try_m5_bin_cls(SmCommandBuffer* scb,
                              uint64_t tris_bda,
                              uint64_t tile_counts_bda,
                              uint64_t tile_bins_bda,
                              uint64_t active_tiles_bda,
                              uint64_t disp_cmds_bda,
                              uint32_t tx, uint32_t ty,
                              uint32_t max_tris_per_tile,
                              uint32_t flags,
                              uint32_t flags2,
                              uint32_t ws_cursor,
                              uint32_t launch_wgs);
bool sm_hopper_try_clear_active_tiles(SmCommandBuffer* scb,
                                      uint64_t tile_counts_bda,
                                      uint64_t active_tiles_bda,
                                      uint64_t disp_cmds_bda,
                                      uint32_t meta_idx,
                                      uint32_t direct_2d,
                                      uint32_t num_tiles);

// Real VK_KHR_external_memory_fd + VK_KHR_external_semaphore_fd 4-SM Cluster + TMA + Cross-SM DSMEM Engine
bool sm_hopper_cluster_init(SmDevice* dev);
void sm_hopper_cluster_destroy(SmDevice* dev);
bool sm_hopper_cluster_export_and_import_mem(SmDevice* dev, VkDeviceMemory mem, VkDeviceSize size, uint64_t* out_cu_ptr, void** out_cu_ext_mem);
void sm_hopper_cluster_free_imported_mem(SmDevice* dev, void* cu_ext_mem, uint64_t cu_ptr);
bool sm_hopper_cluster_exec_supertile_bin_fine(SmDevice* dev,
                                               VkQueue real_q,
                                               VkCommandBuffer pre_cb,
                                               uint64_t cu_tris_ptr,
                                               uint64_t cu_vis_ptr,
                                               uint64_t cu_depth_ptr,
                                               uint64_t cu_hiz_ptr,
                                               uint32_t total_tris,
                                               uint32_t W, uint32_t H,
                                               uint32_t tx, uint32_t ty,
                                               uint32_t fine_flags,
                                               uint32_t fine_flags2,
                                               float min_db, float max_db,
                                               VkSemaphore* out_wait_sem,
                                               uint32_t in_wait_cnt = 0,
                                               const VkSemaphore* in_wait_sems = nullptr,
                                               const VkPipelineStageFlags* in_wait_stages = nullptr);

