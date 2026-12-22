// lower_meta.h — SPIR-V lowering output metadata structs and SmProfCounters
#pragma once

#include "smrast/icd/pipeline.h"
struct SmVsLowerMeta {
    bool writes_point_size = false;
    bool writes_prim_vrs = false;
    bool writes_clip_dist = false;
    bool writes_cull_dist = false;
    bool writes_prim_id = false;
    bool writes_layer = false;
    uint32_t clip_count = 0;
    uint32_t cull_count = 0;
    uint32_t stride_vec4 = 2;
    bool uses_push_constants = true;
    bool batched_push_ok = false;
    bool batched_dyn_ubo_ok = false;
    uint32_t dyn_ubo_set = 0;
    uint32_t dyn_ubo_binding = 0;
    uint32_t dyn_ubo_slot = 0;
    uint32_t used_set_mask = 0xFFFFFFFFu;
    bool vs_bindless_ok = false;
    bool vs_uses_bindless_heap = false;
    bool vs_reads_img = false;
    bool vs_has_side_effects = false;
    uint32_t vs_bindless_set_mask = 0u;
    std::vector<SmBindlessSlot> vs_bindless_slots;
};

bool sm_lower_vertex_spirv(const std::vector<uint32_t>& in_spv,
                           const SmVertexInputState& vtx_in,
                           const VkSpecializationInfo* spec,
                           uint32_t sm_set_idx,
                           std::vector<uint32_t>& out_comp_spv,
                           std::string& err,
                           SmVsLowerMeta* out_meta = nullptr,
                           const std::vector<SmDynUboDesc>* dyn_ubos = nullptr,
                           bool enable_vs_bda = false,
                           bool enable_vs_tbuf = false);

struct SmGsLowerMeta {
    uint32_t in_verts = 3;      // 1, 2, 3, 4, 6
    uint32_t out_topo = 0;      // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t invocations = 1;
    uint32_t max_verts = 3;
    uint32_t out_stride_vec4 = 2;
    bool writes_point_size = false;
    bool writes_clip_dist = false;
    bool writes_cull_dist = false;
    bool writes_prim_id = false;
    bool writes_layer = false;
    bool passthrough_layer = false;
    uint8_t layer_in_loc = 0u;
    uint8_t layer_in_comp = 0u;
    uint32_t clip_count = 0;
    uint32_t cull_count = 0;
};

bool sm_lower_geometry_spirv(const std::vector<uint32_t>& in_spv,
                             const VkSpecializationInfo* spec,
                             uint32_t sm_set_idx,
                             std::vector<uint32_t>& out_comp_spv,
                             std::string& err,
                             SmGsLowerMeta* out_meta = nullptr);

struct SmTaskLowerMeta {
    uint32_t local_x = 1, local_y = 1, local_z = 1;
    bool has_task_payload = false;
};
struct SmMeshLowerMeta {
    uint32_t local_x = 1, local_y = 1, local_z = 1;
    uint32_t max_verts = 3;
    uint32_t max_prims = 1;
    uint32_t out_topo = 0;      // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t out_stride_vec4 = 2;
    bool has_task_payload = false;
    bool writes_point_size = false;
    bool writes_clip_dist = false;
    bool writes_cull_dist = false;
    bool writes_prim_id = false;
    bool writes_layer = false;
    bool writes_vrs = false;
    uint32_t clip_count = 0;
    uint32_t cull_count = 0;
};
bool sm_lower_task_spirv(const std::vector<uint32_t>& in_spv,
                         const VkSpecializationInfo* spec,
                         uint32_t sm_set_idx,
                         std::vector<uint32_t>& out_comp_spv,
                         std::string& err,
                         SmTaskLowerMeta* out_meta = nullptr);
bool sm_lower_mesh_spirv(const std::vector<uint32_t>& in_spv,
                         const VkSpecializationInfo* spec,
                         uint32_t sm_set_idx,
                         bool has_task_shader,
                         std::vector<uint32_t>& out_comp_spv,
                         std::string& err,
                         SmMeshLowerMeta* out_meta = nullptr);

struct SmTessCtrlLowerMeta {
    uint32_t out_cp = 3;
    uint32_t out_stride_vec4 = 2;
    uint32_t patch_stride_vec4 = 4;
    bool writes_point_size = false;
    bool writes_clip_dist = false;
    bool writes_cull_dist = false;
    uint32_t clip_count = 0;
    uint32_t cull_count = 0;
    // Tessellation execution modes declared on TCS (per Vulkan spec, DXVK/HLSL emits these on TCS).
    bool has_domain = false;
    bool has_spacing = false;
    bool has_ccw = false;
    bool has_point_mode = false;
    uint32_t domain = 0;      // 0=triangles, 1=quads, 2=isolines
    uint32_t spacing = 0;     // 0=equal, 1=frac_even, 2=frac_odd
    uint32_t ccw = 1;
    uint32_t point_mode = 0;
};

struct SmTessEvalLowerMeta {
    uint32_t domain = 0;      // 0=triangles, 1=quads, 2=isolines
    uint32_t spacing = 0;     // 0=equal, 1=frac_even, 2=frac_odd
    uint32_t ccw = 1;
    uint32_t point_mode = 0;
    uint32_t out_topo = 0;    // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t out_stride_vec4 = 2;
    bool writes_point_size = false;
    bool writes_clip_dist = false;
    bool writes_cull_dist = false;
    bool writes_prim_id = false;
    bool writes_layer = false;
    uint32_t clip_count = 0;
    uint32_t cull_count = 0;
};

bool sm_lower_tess_ctrl_spirv(const std::vector<uint32_t>& in_spv,
                              const VkSpecializationInfo* spec,
                              uint32_t sm_set_idx,
                              std::vector<uint32_t>& out_comp_spv,
                              std::string& err,
                              SmTessCtrlLowerMeta* out_meta = nullptr);

bool sm_lower_tess_eval_spirv(const std::vector<uint32_t>& in_spv,
                              const VkSpecializationInfo* spec,
                              uint32_t sm_set_idx,
                              std::vector<uint32_t>& out_comp_spv,
                              std::string& err,
                              SmTessEvalLowerMeta* out_meta = nullptr,
                              const SmTessCtrlLowerMeta* tcs_meta = nullptr);

struct SmFsBindlessMeta {
    bool     bindless_ok = false;
    uint32_t used_set_mask = 0xFFFFFFFFu;
    uint32_t bindless_set_mask = 0u;
    std::vector<uint64_t> used_bindings; // sorted ((set << 32) | binding)
    bool     has_used_bindings = false;
    bool     fused_blend_ok = false;
    bool     fused_depth_ok = false;
    bool     mode5_atest_ok = false;
    std::vector<SmBindlessSlot> slots;
};

static constexpr uint32_t SM_FS_MODE_SPEC_ID = 1023u;
static constexpr uint32_t SM_M4_STENCIL_SPEC_ID = 1025u;
static constexpr uint32_t SM_M4_DWRITE_SPEC_ID  = 1026u;
static constexpr uint32_t SM_M4_DTEST_SPEC_ID   = 1027u;
static constexpr uint32_t SM_M4_MSAA_SPEC_ID    = 1028u;
static constexpr uint32_t SM_M4_WG_SIZE_SPEC_ID = 1029u;
static constexpr uint32_t SM_M4_PSTATS_SPEC_ID  = 1030u;
static constexpr uint32_t SM_M4_WIN_SPEC_ID     = 1031u; // Mode-4 SMEM window size (2048 for WG=256, 512 for MSAA=2 WG=64)
static constexpr uint32_t SM_M4_CHUNK_SPEC_ID   = 1032u; // Mode-4 SMEM chunk size (64 for WG=256, 32 for MSAA=2 WG=64)
static constexpr uint32_t SM_M4_NWARPS_SPEC_ID  = 1033u; // Mode-4 warp-summary array length (8 for WG=256, 2 for MSAA=2 WG=64)

bool sm_lower_fragment_spirv(const std::vector<uint32_t>& in_spv,
                             const VkSpecializationInfo* spec,
                             uint32_t sm_set_idx,
                             const SmFsCompileHints& hints,
                             std::vector<uint32_t>& out_comp_spv,
                             std::string& err,
                             bool* out_fs_uses_push = nullptr,
                             bool* out_fs_has_discard = nullptr,
                             bool* out_fs_writes_depth = nullptr,
                             const std::vector<SmDynUboDesc>* dyn_ubos = nullptr,
                             bool* out_fs_batched_push_ok = nullptr,
                             SmDynUboDesc* out_batched_dyn_ubo = nullptr,
                             uint32_t* out_stride_vec4 = nullptr,
                             bool enable_bindless = false,
                             SmFsBindlessMeta* out_bindless = nullptr,
                             bool* out_uses_flat_or_primid = nullptr);

bool sm_lower_fragment_spirv_mode4(const std::vector<uint32_t>& in_spv,
                                   const VkSpecializationInfo* spec,
                                   uint32_t sm_set_idx,
                                   const SmFsCompileHints& hints,
                                   std::vector<uint32_t>& out_comp_spv,
                                   std::string& err,
                                   const std::vector<SmDynUboDesc>* dyn_ubos,
                                   bool enable_bindless,
                                   const std::vector<SmBindlessSlot>* pinned_bl_slots,
                                   bool pinned_batched_push,
                                   const SmDynUboDesc* pinned_dyn_ubo);

bool sm_lower_fragment_spirv_mode2(const std::vector<uint32_t>& in_spv,
                                   const VkSpecializationInfo* spec,
                                   uint32_t sm_set_idx,
                                   const SmFsCompileHints& hints,
                                   std::vector<uint32_t>& out_comp_spv,
                                   std::string& err,
                                   const std::vector<SmDynUboDesc>* dyn_ubos,
                                   bool enable_bindless,
                                   const std::vector<SmBindlessSlot>* pinned_bl_slots,
                                   bool pinned_batched_push,
                                   const SmDynUboDesc* pinned_dyn_ubo);
bool sm_lower_fragment_spirv_mode5(const std::vector<uint32_t>& in_spv,
                                   const VkSpecializationInfo* spec,
                                   uint32_t sm_set_idx,
                                   const SmFsCompileHints& hints,
                                   std::vector<uint32_t>& out_comp_spv,
                                   std::string& err,
                                   const std::vector<SmDynUboDesc>* dyn_ubos,
                                   bool enable_bindless,
                                   const std::vector<SmBindlessSlot>* pinned_bl_slots,
                                   bool pinned_batched_push,
                                   const SmDynUboDesc* pinned_dyn_ubo);

struct SmFusedVsQuadMeta {
    uint8_t  vb_count = 0;
    uint8_t  vb_binds[2] = {0, 0};
    uint32_t vb_min_elem_bytes[2] = {0, 0};
    uint32_t stride_vec4 = 2;
};

bool sm_lower_fused_vsfs_quad_spirv(const std::vector<uint32_t>& vs_spv,
                                    const std::vector<uint32_t>& fs_spv,
                                    const SmVertexInputState& vtx_in,
                                    uint32_t sm_set_idx,
                                    const SmFsCompileHints& hints,
                                    std::vector<uint32_t>& out_comp_spv,
                                    std::string& err,
                                    SmFusedVsQuadMeta* out_meta,
                                    bool enable_direct_storage = false);

bool sm_build_null_fs_stencil_spv(uint32_t sm_set_idx,
                                  std::vector<uint32_t>& out_comp_spv,
                                  std::string& err);

bool sm_sanitize_divergent_workgroup_barrier(std::vector<uint32_t>& spv);
bool sm_compile_glsl_stage_to_spv(const std::string& glsl, uint32_t stage_hint, const char* tag,
                                  std::vector<uint32_t>& out_spv, std::string& err);

void sm_wsi_blit_to_surface(SmSwapchain* sc, SmImage* img, SmQueue* present_q,
                            uint32_t wait_sem_cnt = 0, const VkSemaphore* wait_sems = nullptr);
void sm_wsi_cleanup_swapchain(SmSwapchain* sc);

struct SmProfCounters {
    std::atomic<uint64_t> rp_begins{0}, rp_clears{0}, rp_skip_clears{0};
    std::atomic<uint64_t> sync_i2a{0}, sync_a2i{0}, sync_a2i_skip{0};
    std::atomic<uint64_t> draws_total{0}, draws_small_tri{0}, draws_indirect{0}, draws_depth_only{0}, draws_batchable{0};
    std::atomic<uint64_t> mega_batches{0}, mega_draws_merged{0}, bindless_draws{0};
    std::atomic<uint64_t> app_dispatches{0}, blits{0}, copies{0}, submits{0};
    std::atomic<uint64_t> wait_fences_us{0}, wait_sems_us{0}, wsi_gpu_us{0}, wsi_x11_us{0};
    // SMRAST_DIAG=1 granular batch-break & non-batchable diagnostics
    std::atomic<uint64_t> brk_ind{0}, brk_fspipe{0}, brk_rtds{0}, brk_nonbl_set{0}, brk_push{0}, brk_state{0}, brk_cap{0}, brk_ext{0};
    std::atomic<uint64_t> nb_blend{0}, nb_dtest{0}, nb_pushdesc{0}, nb_other{0};
    std::atomic<uint64_t> vs_runs_total{0}, bl_full_set_draws{0};
    // Dual-Pipeline Correctness-First Dispatch Counters
    std::atomic<uint64_t> dispatch_optimized{0}, dispatch_reference{0};
    std::atomic<uint64_t> fb_forced_ref{0}, fb_side_effects{0}, fb_interlock{0};
    std::atomic<uint64_t> fb_blend{0}, fb_stencil{0}, fb_frag_depth{0}, fb_other{0};
    // v2.0 Cross-RP + Single-Queue Hopper CWD Wave Engine Telemetry
    std::atomic<uint64_t> wave_cross_rp_defer{0}, wave_cross_rp_merged{0}, wave_stage1_paired{0};
    std::atomic<uint64_t> wave_xrp_bar{0}, wave_xrp_cpy{0}, wave_xrp_disp{0}, wave_xrp_nomatch{0}, wave_xrp_other{0};
    std::atomic<uint64_t> wave_rt_deferred{0}, wave_flushes{0}, wave_waves_n1{0}, wave_waves_n2p{0}, wave_jobs_in_n2p{0};
    std::atomic<uint64_t> wave_flush_img{0}, wave_flush_buf{0}, wave_flush_slot{0}, wave_flush_end{0};
};
extern bool g_sm_prof_en;
extern bool g_sm_diag_en;
extern std::atomic<int> g_sm_xray_frames;
extern SmProfCounters g_sm_prof;
