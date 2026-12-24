// command_buffer.h — Batching, WaveRT jobs, SmCommandBuffer, and raster engine decls
#pragma once

#include "smrast/icd/device.h"
#include "smrast/icd/barrier_tracker.h"
#include "smrast/icd/bda_copy_queue.h"
#include "smrast_batch_plan.h"
struct SmPushDescSet {
    bool active = false;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<std::vector<VkDescriptorBufferInfo>> bufs;
    std::vector<std::vector<VkDescriptorImageInfo>>  imgs;
    std::vector<std::vector<SmImage*>>               sm_imgs;
    std::vector<std::vector<VkBufferView>>           bvs;
    std::vector<SmDsResourceRec>                     recs;
    void clear() {
        active = false; layout = VK_NULL_HANDLE;
        writes.clear(); bufs.clear(); imgs.clear();
        sm_imgs.clear(); bvs.clear(); recs.clear();
    }
};

struct SmBatchedDraw {
    bool is_indirect = false;
    VkDescriptorSet ind_prep_ds = VK_NULL_HANDLE;
    uint64_t ind_buf_bda = 0;
    uint64_t cnt_buf_bda = 0;
    uint32_t ind_w_off = 0;
    uint32_t count_w_off = 0xFFFFFFFFu;
    uint32_t draw_idx = 0;
    uint32_t indexed = 0;
    uint32_t topo_code = 0;
    uint32_t vs_slot = 0;
    uint32_t total_verts = 0;
    uint32_t total_tris = 0;
    uint32_t tris_per_inst = 0;
    uint32_t verts_per_inst = 0;
    uint32_t clip_vert_base = 0;
    uint32_t tri_setup_base = 0;
    uint32_t bin_rflags = 0;
    uint32_t bin_rflags2 = 0;
    uint32_t clip_cull_slot = 0;
    float min_db = 0.0f, max_db = 1.0f;
    VkPipeline vs_pipe = VK_NULL_HANDLE;
    VkPipelineLayout vs_layout = VK_NULL_HANDLE;
    uint64_t vs_run_key = 0;
    uint32_t sm_set_index = 0;
    VkDescriptorSet vs_ds = VK_NULL_HANDLE;
    VkDescriptorSet app_sets[8];
    uint32_t app_set_mask = 0;
    static constexpr uint32_t MAX_DYN = 8u;
    uint32_t app_dyn_cnt[8];
    uint32_t app_dyn_off[8][MAX_DYN];
    uint32_t push_pool_off = 0;
    uint32_t push_size = 0;
    uint32_t fs_dyn_ubo_byte_off = 0;
    uint32_t vs_dyn_ubo_byte_off = 0;
    int32_t  mat_pool_idx = -1;
    bool has_mat_entry = false;
    const SmPipeline* vs_owner_pipe = nullptr;
    const SmPipelineLayout* vs_pl = nullptr;
    uint32_t tap_global_draw_id = 0xFFFFFFFFu;
    VkViewport vp{};
    int32_t sc_x0 = 0, sc_y0 = 0, sc_x1 = 0, sc_y1 = 0;
    float dbias_const = 0.f, dbias_slope = 0.f, dbias_clamp = 0.f, line_width = 1.f;
    uint64_t idx_bda = 0;
    uint32_t idx_byte_off = 0;
    uint32_t idx_first = 0;
    uint32_t idx_max_elem = 0;
    uint32_t idx_cache_gen = 0;
    uint32_t idx_bda_epoch = 0;
    uint8_t  idx_type_code = 0; // 0=none, 1=u16, 2=u32, 3=u8
    bool     idx_prim_restart = false;
    uint32_t occ_query_idx = 0; // Opt 15.2: per-draw occlusion query index for Multi-Query OccBatch
};

struct SmDrawBatch {
    bool active = false;
    bool is_indirect = false;
    bool is_occ_direct = false;
    SmQueryPool* occ_qp = nullptr;
    bool is_mdi_gpu_compact = false;
    bool mdi_indexed = false;
    uint64_t mdi_ind_bda = 0;
    uint64_t mdi_cnt_bda = 0;
    uint32_t mdi_draw_count = 0;
    uint32_t mdi_base_draw_id = 0;
    uint32_t mdi_stride_words = 0;
    uint32_t mdi_vslot_base = 0;
    bool fs_has_discard = false;
    bool is_blend_peel = false;
    bool eff_dtest = false;
    bool eff_stest = false;
    bool has_col_rt = false;
    uint32_t fs_extra_cfg = 0;
    SmFsParamsUBO fs_ubo_cpu{};
    SmPipeline* fs_owner_pipe = nullptr;
    uint32_t W = 0, H = 0, tx = 0, ty = 0;
    uint32_t slot_id = 0;
    uint32_t vert_stride_vec4 = SM_VERT_STRIDE_VEC4;
    uint32_t fs_slot = 0;
    uint32_t fs_peel_slots[6] = {0, 0, 0, 0, 0, 0};
    uint32_t fine_rflags = 0;
    uint32_t fine_rflags2 = 0;
    uint32_t stn_front_cfg = 0;
    uint32_t stn_back_cfg = 0;
    uint32_t stn_refs = 0;
    uint32_t stn_flags = 0;
    float min_db = 0.0f, max_db = 1.0f;
    uint32_t extra_v_base = 0, extra_t_base = 0;
    bool eff_dwrite = false;
    bool can_use_hiz = false;
    SmImage* dep_img = nullptr;
    SmImage* col_imgs[SM_MAX_MRT] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
    VkDescriptorSet bin_ds = VK_NULL_HANDLE;
    VkDescriptorSet fine_ds = VK_NULL_HANDLE;
    VkDescriptorSet fs_ds = VK_NULL_HANDLE;
    VkDescriptorSet dep_ds = VK_NULL_HANDLE;
    VkDescriptorSet hiz_ds = VK_NULL_HANDLE;
    // Captured FS app bindings (constant across all draws in a color batch)
    VkDescriptorSet fs_app_sets[8] = {VK_NULL_HANDLE};
    uint32_t fs_app_set_mask = 0;
    uint32_t fs_app_dyn_cnt[8] = {0};
    uint32_t fs_app_dyn_off[8][SmBatchedDraw::MAX_DYN] = {{0}};
    uint8_t fs_push_data[256] = {0};
    uint32_t fs_push_size = 0;
    uint64_t fs_state_hash = 0;
    uint32_t accum_verts = 0;
    uint32_t accum_tris = 0;
    std::vector<SmBatchedDraw> draws;
};

#include "smrast_seccmd.h"

struct SmClusterSegment {
    VkCommandBuffer pre_cb = VK_NULL_HANDLE;
    uint64_t cu_tris_ptr = 0;
    uint64_t cu_vis_ptr = 0;
    uint64_t cu_depth_ptr = 0;
    uint64_t cu_hiz_ptr = 0;
    uint32_t total_tris = 0;
    uint32_t W = 0, H = 0, tx = 0, ty = 0;
    uint32_t fine_flags = 0, fine_flags2 = 0;
    float min_db = 0.0f, max_db = 1.0f;
};

struct SmDagSeg {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    uint32_t lane = 0; // 0 = caller queue, 1..N = dev->dag_async_queues[lane-1]
    uint32_t pred_cnt = 0;
    uint32_t preds[8] = {0};
};

struct SmWaveMatRec {
    SmPipeline*     fs_owner_pipe = nullptr;
    VkDescriptorSet fs_ds = VK_NULL_HANDLE;
    uint32_t        fs_app_set_mask = 0u;
    VkDescriptorSet fs_app_sets[8] = {};
    uint32_t        fs_app_dyn_cnt[8] = {};
    uint32_t        fs_app_dyn_off[8][SmBatchedDraw::MAX_DYN] = {};
    uint32_t        fs_push_size = 0u;
    uint8_t         fs_push_data[256] = {};
    uint32_t        lay_slots[6] = {};
};

struct SmWaveRtJob {
    bool            is_nanite = false;
    bool            is_indirect = false;
    bool            is_discard = false;
    bool            is_blend_peel = false;
    bool            use_mega_idx_reuse = false;
    bool            can_fuse_dep = false;
    bool            do_hiz = false;
    bool            eff_dwrite = false;
    bool            can_use_hiz = false;
    bool            has_fs = false;
    bool            fs_reads_any_buf = false;
    bool            dpx_bin_ok = false;
    bool            uber_ok = false;
    bool            m5_split_tiles = false;
    bool            mode5_atest = false;
    bool            mode5_vis = false;
    bool            mode4_single = false;
    uint32_t        m4_var_mask = 0u;
    uint32_t        slot_id = 0u;
    uint32_t        meta_base = 0u;
    uint32_t        K = 0u;
    uint32_t        M = 0u;
    uint32_t        total_tris = 0u;
    uint32_t        vert_stride_vec4 = 0u;
    uint32_t        W = 0u, H = 0u, tx = 0u, ty = 0u, cap_tiles = 0u;
    uint32_t        extra_v_base = 0u, extra_t_base = 0u;
    uint32_t        b_fl = 0u, b_fl2 = 0u;
    uint32_t        fine_rflags = 0u, fine_rflags2 = 0u, fuse_bits = 0u;
    uint32_t        fine_pm = 0u, kDP = 1u, num_lay_passes = 1u;
    float           min_db = 0.0f, max_db = 1.0f;
    VkViewport      vp0{};
    int32_t         sc_x0 = 0, sc_y0 = 0, sc_x1 = 0, sc_y1 = 0;
    float           dbias_const = 0.0f, dbias_slope = 0.0f, dbias_clamp = 0.0f, line_width = 1.0f;
    float           d0_min_db = 0.0f, d0_max_db = 1.0f;
    VkDescriptorSet bin_ds = VK_NULL_HANDLE;
    VkDescriptorSet fine_ds = VK_NULL_HANDLE;
    VkDescriptorSet dep_ds = VK_NULL_HANDLE;
    VkDescriptorSet hiz_ds = VK_NULL_HANDLE;
    SmImage*        dep_img = nullptr;
    SmImage*        col_imgs[SM_MAX_MRT] = {};
    int16_t         tx0 = 0, ty0 = 0, tx1 = 0, ty1 = 0;
    std::vector<SmWaveMatRec> mats;
    struct SmWaveBufRange { VkBuffer buf; VkDeviceSize off; VkDeviceSize end; bool is_texel_slab = false; };
    std::vector<SmWaveBufRange> fs_read_bufs;
    bool            war_xfer_synced = false; // true iff an explicit FRAGMENT_SHADER->TRANSFER execution barrier occurred since queued
};

struct SmMeshWaveDraw {
    SmPipeline*     pipe = nullptr;
    uint32_t        rslot = 0u;
    uint32_t        slot = 0u;
    uint32_t        W = 0u, H = 0u, tx = 0u, ty = 0u, cap_tiles = 0u, s_max_tpt = 0u;
    uint32_t        gs_verts_per_prim = 3u;
    uint32_t        bin_topo_code = 0u;
    uint32_t        extra_v_base = 0u;
    uint32_t        gs_max_out_prims = 0u;
    bool            mesh_is_indirect = false;
    uint32_t        mesh_gx = 0u, mesh_gy = 0u, mesh_gz = 0u;
    struct {
        uint64_t task_buf_bda, disp_cmds_bda, tile_cnt_bda, ind_buf_bda, cnt_buf_bda;
        uint32_t meta_idx, draw_idx, ind_stride, gx, gy, gz, flags;
    } mpc{};
    uint32_t        bpc_words[32] = {};
    VkPipeline      bin_pipe = VK_NULL_HANDLE;
    VkPipeline      m4_pipe = VK_NULL_HANDLE;
    VkPipelineLayout single_fs_pl = VK_NULL_HANDLE;
    bool            use_fs_nobind = false;
    bool            bind_fs_bl_ds = false;
    VkDescriptorSet cur_gs_ds = VK_NULL_HANDLE;
    VkDescriptorSet cur_gs_fin_ds = VK_NULL_HANDLE;
    VkDescriptorSet cur_bin_ds = VK_NULL_HANDLE;
    VkDescriptorSet cur_fs_ds = VK_NULL_HANDLE;
    uint32_t        gfx_set_mask = 0u;
    VkDescriptorSet gfx_sets[16] = {};
    uint32_t        gfx_dyn_counts[16] = {};
    uint32_t        gfx_dyn_offs[16][8] = {};
    SmPushDescSet   gfx_push_descs[16];
    uint32_t        push_size = 0u;
    uint8_t         push_data[256] = {};
};

struct SmCommandBuffer {
    VK_LOADER_DATA loader_data;
    SmDevice* dev = nullptr;
    VkCommandBuffer real_cb = VK_NULL_HANDLE;
    VkCommandPool owner_real_pool = VK_NULL_HANDLE;
    std::vector<SmClusterSegment> cluster_segs;
    std::vector<SmDagSeg> dag_segs;
    uint32_t dag_cur_pred_cnt = 0;
    uint32_t dag_cur_preds[8] = {0};
    // v2.0/v5 Pillar A: Cross-RP Batch Coalescing (linear_aliased & OPTIMAL RPs across catch-all/UAV barriers)
    bool     rp_buckets_deferred = false;
    bool     deferred_rp_has_opt_sync = false;
    bool     deferred_rp_dep_sync = false;
    bool     deferred_rp_dep_wrote = false;
    uint32_t deferred_rp_w = 0u, deferred_rp_h = 0u;
    SmImage* deferred_rp_dep = nullptr;
    uint32_t deferred_rp_dep_mip = 0u, deferred_rp_dep_lay = 0u;
    uint32_t deferred_rp_col_cnt = 0u;
    SmImage* deferred_rp_cols[SM_MAX_MRT] = {};
    uint32_t deferred_rp_col_mips[SM_MAX_MRT] = {};
    uint32_t deferred_rp_col_lays[SM_MAX_MRT] = {};
    bool     deferred_rp_col_sync[SM_MAX_MRT] = {};
    bool     deferred_rp_col_wrote[SM_MAX_MRT] = {};
    // v2.0 Pillar B: Single-Queue Barrierless Hopper CWD Multi-Slot Wave Engine
    std::vector<SmWaveRtJob> wave_rt_jobs;
    std::vector<SmMeshWaveDraw> mesh_wave;
    std::vector<smrast::icd::PendingBdaCopy> pending_bda_copies;
    std::vector<SmWaveRtJob::SmWaveBufRange> wave_ring_writes; // disjoint 64KB-aligned ring-slab copies since last flush
    uint32_t wave_busy_slot_mask = 0u;
    uint32_t wave_next_slot = 1u;
    uint32_t wave_rp_slot_op = 0u;
    uint32_t wave_rp_slot_op2 = 0u;
    uint32_t wave_rp_slot_disc = 0u;
    uint32_t wave_rp_mdi_slot_mask = 0u;
    bool     force_new_mdi_bucket = false;
    uint32_t wave_rp_op_dep_draws = 0u;
    uint32_t wave_rp_op_col_mats = 0u;
    uint32_t wave_rp_disc_draws = 0u;
    uint32_t wave_rp_disc_mats = 0u;
    uint32_t split_base_inst_delta = 0u; // Non-zero during instance-split draws so gl_BaseInstance stays at original firstInstance!
    bool     wave_gfx_sets_clean = false;
    bool     wave_in_flush = false;
    std::vector<VkCommandBuffer> extra_real_cbs;
    bool is_secondary = false;
    bool is_recording = false;
    bool one_time_submit = false;
    bool has_gfx_rp = false;
    // v1.6/v26/v28 Provably-sound consumer-scoped barrier coalescer state (eliminates redundant inter-pass/EndRP/linear-alias/xfer barriers)
    smrast::icd::BarrierTracker barriers;
    bool ran_bindless_comp = false;
    uint32_t cur_rast_slot = 0;
    std::vector<SmSecCmd> sec_cmds;

    bool in_render_pass = false;
    bool in_dyn_rendering = false;
    SmRenderPass* cur_rp = nullptr;
    SmFramebuffer* cur_fb = nullptr;
    VkRect2D cur_rp_area{};
    uint32_t tap_rp_idx = 0;
    uint32_t tap_cur_draw_id = 0xFFFFFFFFu;
    bool tap_in_gbuf_rp = false;
    bool calllog_mirror = false;
    uint32_t cur_subpass = 0;
    uint32_t cur_view_mask = 0;
    uint32_t cur_view_index = 0;
    uint32_t cur_layer_count = 1;
    uint32_t cur_target_layer = 0;
    bool     layer_filter_active = false;
    bool     did_layered_sync = false;
    uint32_t layered_clear_mask = 0;
    bool     deferred_clear_col0 = false;
    SmImage* deferred_clear_img0 = nullptr;
    uint32_t deferred_clear_w = 0;
    uint32_t deferred_clear_h = 0;
    uint32_t deferred_clear_words0[4] = {};
    uint32_t layered_clear_words[SM_MAX_MRT][4] = {{0}};
    float    layered_clear_depth = 1.0f;
    uint32_t layered_clear_stencil = 0;
    uint64_t layered_touched_mask = 0ULL;
    bool     layered_stack_active = false;
    bool     layered_stack_in_draw = false;
    uint32_t layered_stack_w = 0;
    uint32_t layered_stack_h = 0;
    uint32_t layered_stack_lc = 0;
    uint32_t layered_stack_nc = 0;
    SmImage* layered_stack_imgs[SM_MAX_MRT] = {};
    uint32_t layered_stack_mips[SM_MAX_MRT] = {};
    uint32_t layered_stack_lbases[SM_MAX_MRT] = {};
    VkBuffer layered_stack_orig_buf[SM_MAX_MRT] = {};
    uint64_t layered_stack_orig_bda[SM_MAX_MRT] = {};
    VkAttachmentLoadOp layered_col_load_op[SM_MAX_MRT] = {};
    VkAttachmentLoadOp layered_dep_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    VkAttachmentLoadOp layered_stn_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    SmImage* dyn_col_imgs[SM_MAX_MRT] = {nullptr};
    SmImageView* dyn_col_views[SM_MAX_MRT] = {nullptr};
    SmImage* dyn_res_imgs[SM_MAX_MRT] = {nullptr};
    bool dyn_col_store[SM_MAX_MRT] = {true,true,true,true,true,true,true,true};
    VkImageLayout dyn_col_layout[SM_MAX_MRT] = {};
    uint32_t dyn_col_mip[SM_MAX_MRT] = {};
    uint32_t dyn_col_lay[SM_MAX_MRT] = {};
    bool deferred_i2a_col[SM_MAX_MRT] = {};
    bool col_attach_authoritative[SM_MAX_MRT] = {};
    bool pass_wrote_direct_img[SM_MAX_MRT] = {};
    bool dyn_dep_store = true;
    bool dyn_stn_store = true;
    bool dyn_suspending = false;
    bool pass_wrote_col[SM_MAX_MRT] = {false,false,false,false,false,false,false,false};
    bool pass_wrote_dep = false;
    bool pass_wrote_stn = false;
    uint32_t dyn_col_count = 0;
    SmImage* dyn_dep_img = nullptr;
    SmImageView* dyn_dep_view = nullptr;
    uint32_t dyn_w = 0, dyn_h = 0;
    SmPipeline* cur_gfx_pipe = nullptr;
    SmPipeline* cur_comp_pipe = nullptr;
    SmPipeline* cur_rt_pipe = nullptr;
    SmPipeline* last_draw_pipe = nullptr;
    uint64_t last_draw_state_hash = 0;

    VkViewport cur_vp{0, 0, 1920, 1080, 0.0f, 1.0f};
    VkRect2D cur_scissor{{0, 0}, {1920, 1080}};
    VkViewport cur_vps[16] = {};
    VkRect2D cur_scissors[16] = {};
    uint32_t cur_vp_count = 1;
    uint32_t cur_sc_count = 1;
    bool has_vp = false;
    bool has_scissor = false;

    bool has_dyn_cull = false;        VkCullModeFlags dyn_cull = VK_CULL_MODE_NONE;
    bool has_dyn_front_face = false;  VkFrontFace dyn_front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    bool has_dyn_topo = false;        VkPrimitiveTopology dyn_topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool has_dyn_depth_test = false;  bool dyn_depth_test = false;
    bool has_dyn_depth_write = false; bool dyn_depth_write = false;
    bool has_dyn_depth_op = false;    VkCompareOp dyn_depth_op = VK_COMPARE_OP_LESS;
    bool has_dyn_depth_bounds_en = false; bool dyn_depth_bounds_en = false;
    bool has_dyn_depth_bounds = false;    float dyn_min_depth_bounds = 0.0f, dyn_max_depth_bounds = 1.0f;
    bool has_dyn_depth_bias = false;  float dyn_depth_bias_const = 0.f, dyn_depth_bias_clamp = 0.f, dyn_depth_bias_slope = 0.f;
    bool has_dyn_depth_bias_repr = false; VkDepthBiasRepresentationEXT dyn_depth_bias_repr = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT; bool dyn_depth_bias_exact = false;
    bool has_dyn_depth_bias_en = false; bool dyn_depth_bias_en = false;
    bool has_dyn_cwe = false; uint32_t dyn_cwe_cnt = 0; bool dyn_cwe[SM_MAX_MRT] = {true,true,true,true,true,true,true,true};
    bool has_dyn_drect = false; uint32_t dyn_drect_mask = 0; VkRect2D dyn_drects[8] = {};
    bool has_dyn_drect_en = false; bool dyn_drect_en = false;
    bool has_dyn_drect_mode = false; VkDiscardRectangleModeEXT dyn_drect_mode = VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
    bool has_dyn_vtx_input = false; SmVertexInputState dyn_vtx_input; uint64_t dyn_vtx_input_hash = 0;
    uint32_t dyn_vtx_input_strides[SM_MAX_VTX_BINDINGS] = {16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16};
    uint32_t dyn_vtx_input_inst_mask = 0; uint32_t dyn_vtx_input_vb_mask = 0;
    bool has_dyn_rast_discard = false;  bool dyn_rast_discard = false;
    bool has_dyn_prim_restart = false;  bool dyn_prim_restart = false;
    bool has_dyn_line_width = false;    float dyn_line_width = 1.0f;
    bool has_dyn_line_stipple = false;  uint32_t dyn_line_stipple_factor = 1u; uint16_t dyn_line_stipple_pattern = 0xFFFFu;
    bool has_dyn_blend_const = false; float dyn_blend_const[4] = {0.f, 0.f, 0.f, 0.f};

    // Wave A2 Dynamic State: Sample Locations, Fragment Shading Rate, Dynamic Rendering Local Read
    bool has_dyn_sample_locs = false; uint32_t dyn_sample_locs_cnt = 1u; float dyn_sample_locs[4][2] = {};
    bool has_dyn_sample_locs_en = false; bool dyn_sample_locs_en = false;
    bool has_dyn_vrs = false; uint32_t dyn_vrs_w = 1u, dyn_vrs_h = 1u;
    VkFragmentShadingRateCombinerOpKHR dyn_vrs_comb[2] = {
        VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR};
    SmImage* dyn_vrs_img = nullptr; SmImageView* dyn_vrs_view = nullptr;
    uint32_t dyn_vrs_texel_w = 16u, dyn_vrs_texel_h = 16u;
    bool has_dyn_att_locs = false; uint32_t dyn_att_locs[SM_MAX_MRT] = {0,1,2,3,4,5,6,7};
    bool has_dyn_in_att_idxs = false; uint32_t dyn_in_att_idxs[SM_MAX_MRT] = {0,1,2,3,4,5,6,7};

    bool has_dyn_stencil_test = false;       bool dyn_stencil_test = false;
    bool has_dyn_stencil_op[2] = {false, false};
    VkStencilOp dyn_stencil_fail[2] = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP};
    VkStencilOp dyn_stencil_pass[2] = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP};
    VkStencilOp dyn_stencil_dfail[2] = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP};
    VkCompareOp dyn_stencil_cmp[2] = {VK_COMPARE_OP_ALWAYS, VK_COMPARE_OP_ALWAYS};
    bool has_dyn_stencil_ref[2] = {false, false};  uint32_t dyn_stencil_ref[2] = {0, 0};
    bool has_dyn_stencil_cmask[2] = {false, false}; uint32_t dyn_stencil_cmask[2] = {0xFF, 0xFF};
    bool has_dyn_stencil_wmask[2] = {false, false}; uint32_t dyn_stencil_wmask[2] = {0xFF, 0xFF};

    // v1.2/Wave A1 Active Occlusion, PipelineStatistics, PrimitivesGenerated, XFB & Conditional Rendering state
    SmQueryPool* active_occ_qp = nullptr;
    uint32_t active_occ_idx = 0;
    SmQueryPool* active_xfb_qp = nullptr;
    uint32_t active_xfb_idx = 0;
    SmQueryPool* active_pstats_qp = nullptr;
    uint32_t active_pstats_idx = 0;
    SmQueryPool* active_pgen_qp = nullptr;
    uint32_t active_pgen_idx = 0;
    uint32_t active_pgen_stream = 0;
    SmQueryPool* active_mesh_pgen_qp = nullptr;
    uint32_t active_mesh_pgen_idx = 0;
    bool cond_render_active = false;
    SmBuffer* cond_render_buf = nullptr;
    VkDeviceSize cond_render_off = 0;
    bool cond_render_inverted = false;
    bool xfb_active = false;
    SmBuffer* xfb_bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    VkDeviceSize xfb_offs[4] = {0, 0, 0, 0};
    VkDeviceSize xfb_sizes[4] = {0, 0, 0, 0};

    // v1.2/v2.0/v10 Lock-free per-CB 64-entry Direct-Mapped Descriptor Set Caches (eliminates per-draw dev->mtx contention!)
    uint64_t mru_gen = 0;
    uint64_t mru_key[8][64] = {{0}}; // 0=vs, 1=gs, 2=fs, 3=bin, 4=fine, 5=dep, 6=hiz, 7=ind
    VkDescriptorSet mru_ds[8][64] = {{VK_NULL_HANDLE}};
    uint64_t vs_ds_mru_key[128] = {0};
    VkDescriptorSet vs_ds_mru_val[128] = {VK_NULL_HANDLE};
    uint64_t ind_ds_mru_key[64] = {0};
    VkDescriptorSet ind_ds_mru_val[64] = {VK_NULL_HANDLE};
    // v2.0 Step 4.2: 1-entry zero-hash VS & IndPrep DS fast caches
    VkDescriptorSet last_vs_ds = VK_NULL_HANDLE;
    uint32_t last_vs_rslot = 0xFFFFFFFFu;
    uint32_t last_vs_vb_mask = 0u;
    VkBuffer last_vs_clip_buf = VK_NULL_HANDLE;
    VkBuffer last_vs_tri_buf = VK_NULL_HANDLE;
    VkBuffer last_vs_idx_buf = VK_NULL_HANDLE;
    VkBuffer last_vs_dyn_buf = VK_NULL_HANDLE;
    VkBuffer last_vs_vbs[SM_MAX_VTX_BINDINGS] = {VK_NULL_HANDLE};
    VkDescriptorSet last_ind_ds = VK_NULL_HANDLE;
    uint32_t last_ind_rslot = 0xFFFFFFFFu;
    VkBuffer last_ind_tc_buf = VK_NULL_HANDLE;
    VkBuffer last_ind_buf = VK_NULL_HANDLE;
    VkBuffer last_ind_cnt_buf = VK_NULL_HANDLE;
    VkBuffer last_ind_cond_buf = VK_NULL_HANDLE;
    // v2.0 Step 4.3: 64-slot CB-local draw_cursor slab (64x fewer global atomic cacheline bounces!)
    smrast::icd::CbRingSlab draw_slab;

    // v2.0 Lock-free per-CB 64-entry Dynamic-Offset-Aware Bindless Material Cache
    // Keyed by (pipe, set_mask, sets[0..3]) ignoring gfx_dyn_offs so per-draw dynamic UBO offset
    // changes hit 99%+ in L1 with ZERO dev->mtx locks and ZERO ds_res_bindings hash probes!
    struct SmMatCacheDynSlot {
        uint64_t bda_addr;
        uint64_t base_off;
        uint64_t buf_size;
        uint64_t range;
        uint32_t min_bytes;
        uint8_t  set;
        uint8_t  dyn_slot;
        uint8_t  slot_idx;
        uint8_t  is_vs;
    };
    struct SmMatCacheEntry {
        uint64_t destroy_gen = 0;
        const SmPipeline* pipe = nullptr;
        uint32_t set_mask = 0;
        uint32_t push_mask = 0;
        VkDescriptorSet sets[8] = {};
        SmDevice::SmDsMeta* set_metas[8] = {};
        uint64_t set_gens[8] = {};
        uint32_t push_gens[8] = {};
        bool ok = false;
        bool has_vs_bl = false;
        uint8_t dyn_count = 0;
        SmMatCacheDynSlot dyn[16];
        SmBindlessMatEntry base_entry{};
    };
    static constexpr uint32_t MAT_CACHE_SIZE = 512u; // Opt 25.2/26.3: 512-entry lock-free 8-set+push-desc material cache
    uint64_t mat_mru_gen = 0;
    std::unique_ptr<SmMatCacheEntry[]> mat_cache;

    // v2.0 Strike 5.9: Hot Indirect Draw Fast-Path Cache (eliminates 500ns/draw overhead on consecutive indirect draws!)
    struct SmFastIndCache {
        bool valid = false;
        bool vtx_off_dirty = false;
        bool idx_off_dirty = false;
        bool indexed = false;
        bool inc_dep = false;
        bool is_no_fs_pipe = false;
        const SmPipeline* pipe = nullptr;
        SmBuffer* ind_buf = nullptr;
        SmBuffer* cnt_buf = nullptr;
        uint32_t bk_idx = 0;
        uint32_t max_k = 0;
        uint32_t idx_esz = 4;
        uint64_t ds_gen = 0;
        uint64_t res_gen = 0;
        uint64_t dyn_gen = 0;
        SmVsParamsUBO vs_tmp{};
        SmBatchedDraw bd_tmpl{};
    };
    SmFastIndCache fast_ind;

    // Per-CB non-atomic profiling accumulators (flushed once in sm_EndCommandBuffer -> eliminates ~85K atomics/frame!)
    uint32_t prof_draws_total = 0;
    uint32_t prof_draws_small = 0;
    uint32_t prof_draws_ind = 0;
    uint32_t prof_draws_dep = 0;
    uint32_t prof_draws_batch = 0;
    uint32_t prof_disp_opt = 0;

    // v2.0 Lock-free per-CB 2-entry Dynamic UBO MRU Cache (0=FS, 1=VS)
    uint64_t dyn_ubo_mru_gen = 0;
    uint64_t dyn_ubo_mru_key[2] = {0, 0};
    VkBuffer dyn_ubo_mru_buf[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize dyn_ubo_mru_off[2] = {0, 0};

    static constexpr uint32_t MAX_DYN_OFFS_PER_SET = 32;
    VkDescriptorSet gfx_sets[16] = {VK_NULL_HANDLE};
    uint32_t gfx_set_mask = 0;
    uint32_t gfx_dyn_counts[16] = {0};
    uint32_t gfx_dyn_offs[16][MAX_DYN_OFFS_PER_SET] = {{0}};
    SmPushDescSet gfx_push_descs[16];
    uint32_t gfx_push_gen[16] = {}; // Opt 26.3: bumped on vkCmdPushDescriptorSetKHR(GRAPHICS) for lock-free mat_cache!
    uint8_t push_data[256] = {0};
    uint32_t push_size = 0;

    // App Compute state mirror (restored before vkCmdDispatch if internal rasterizer passes clobbered COMPUTE bind point!)
    VkDescriptorSet comp_sets[16] = {VK_NULL_HANDLE};
    uint32_t comp_set_mask = 0;
    uint32_t comp_dyn_counts[16] = {0};
    uint32_t comp_dyn_offs[16][MAX_DYN_OFFS_PER_SET] = {{0}};
    SmPushDescSet comp_push_descs[16];
    uint8_t comp_push_data[256] = {0};
    uint32_t comp_push_size = 0;
    bool comp_state_dirty = false;
#ifdef VK_EXT_descriptor_buffer
    static constexpr uint32_t SM_MAX_DESC_BUFS = 16u;
    uint32_t db_bound_count = 0u;
    VkDescriptorBufferBindingInfoEXT db_bound[SM_MAX_DESC_BUFS] = {};
    uint32_t gfx_db_set_mask = 0u;
    uint32_t gfx_db_embedded_mask = 0u;
    uint32_t gfx_db_buf_idx[16] = {};
    VkDeviceSize gfx_db_offsets[16] = {};
    uint32_t comp_db_set_mask = 0u;
    uint32_t comp_db_embedded_mask = 0u;
    uint32_t comp_db_buf_idx[16] = {};
    VkDeviceSize comp_db_offsets[16] = {};
    VkPipelineLayout comp_db_layout = VK_NULL_HANDLE;
#endif

    // Wave A3 App Ray Tracing state mirror (used by sm_CmdTraceRays*KHR)
    VkDescriptorSet rt_sets[16] = {VK_NULL_HANDLE};
    uint32_t rt_set_mask = 0;
    uint32_t rt_dyn_counts[16] = {0};
    uint32_t rt_dyn_offs[16][MAX_DYN_OFFS_PER_SET] = {{0}};
    uint8_t rt_push_data[256] = {0};
    uint32_t rt_push_size = 0;

    SmBuffer* vtx_bufs[SM_MAX_VTX_BINDINGS] = {nullptr};
    VkDeviceSize vtx_offsets[SM_MAX_VTX_BINDINGS] = {0};
    uint32_t dyn_vtx_strides[SM_MAX_VTX_BINDINGS] = {0};
    bool has_dyn_vtx_stride[SM_MAX_VTX_BINDINGS] = {false};
    SmBuffer* idx_buf = nullptr;
    VkDeviceSize idx_offset = 0;
    VkIndexType idx_type = VK_INDEX_TYPE_UINT32;

    // v0.7 Multi-Draw Uber-Batcher & Per-CB Lazy Sync queue (thread-safe across parallel DX12 CB recording!)
    struct SmPendingSync {
        SmImage* img = nullptr;
        uint32_t mip = 0;
        uint32_t layer = 0;
        VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        bool color = false;
        bool stencil = false;
    };
    SmDrawBatch batch;
    SmDrawBatch occ_batch; // Opt 15.2: Multi-Query Direct Occlusion-Count Batcher (peel_mode==7)
    // v1.4 Render-Pass Multi-Bucket Opaque-First / Discard-Second Reordering Pool (eliminates K=1 fragmentation!)
    std::vector<SmDrawBatch> rp_buckets;
    std::vector<SmDrawBatch> rp_bucket_pool; // v2.0 Step 4.2: preserve draws capacity across flushes (0 mmap/munmap page faults!)
    uint64_t rp_bucket_hash[256] = {0};
    uint32_t rp_bucket_slot[256] = {0};
    uint32_t rp_last_bk = 0u;
    uint64_t rp_pool_key = 0;
    bool     rp_pool_reorderable = false;
    uint32_t rp_pool_draws = 0;
    // v1.4d Strict-Order Multi-FS BlendPeel Pool (coalesces heterogeneous blended decals/UI in exact API draw order!)
    std::vector<SmDrawBatch> blend_mats;
    std::vector<SmDrawBatch> blend_mat_pool;
    std::vector<std::pair<uint16_t, uint16_t>> blend_order;
    uint64_t blend_pool_key = 0;
    uint32_t blend_accum_verts = 0;
    uint32_t blend_accum_tris = 0;
    uint32_t blend_run_count = 0;
    bool     blend_any_ind = false;
    bool     blend_all_attachless_atomic = true;

    // v2.0 Strike 5.8: Out-of-line per-CB batch pools (shrinks SmBatchedDraw ~1,152B -> ~576B, 0 touch on depth-only draws!)
    std::vector<SmBindlessMatEntry> batch_mat_pool;
    std::vector<uint8_t>            batch_push_pool;
    // v1.9/v2.0 Multi-FS Coalesced Deferred Lighting Pool (up to 8 commutative-additive FS groups in 1 Fine pass!)
    static constexpr uint32_t SM_LIGHT_MAX_MATS = 8u;
    struct SmLightPair {
        SmBatchedDraw mark;
        SmBatchedDraw shade;
        uint8_t mat_id = 0;
    };
    struct SmLightFsMat {
        const SmPipeline* fs_owner_pipe = nullptr;
        VkPipeline fs_pipe = VK_NULL_HANDLE;
        VkPipelineLayout fs_layout = VK_NULL_HANDLE;
        VkDescriptorSet fs_ds = VK_NULL_HANDLE;
        uint32_t fs_sm_set_index = 0;
        uint32_t fs_app_set_mask = 0;
        VkDescriptorSet fs_app_sets[8] = {VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE};
        uint32_t fs_app_dyn_cnt[8] = {0};
        uint32_t fs_app_dyn_off[8][SmBatchedDraw::MAX_DYN] = {{0}};
        uint32_t fs_push_size = 0;
        uint8_t  fs_push_data[256] = {0};
        uint32_t fs_slot = 0;
        float    shade_blend_const[4] = {0.f, 0.f, 0.f, 0.f};
        SmFsParamsUBO fs_ubo_cpu{};
    };
    struct SmLightBatch {
        bool active = false;
        bool has_pending_mark = false;
        SmBatchedDraw pending_mark{};
        uint32_t W = 0, H = 0, tx = 0, ty = 0;
        uint32_t slot_id = 0;
        uint32_t extra_v_base = 0, extra_t_base = 0;
        SmImage* col_imgs[SM_MAX_MRT] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
        SmImage* dep_img = nullptr;
        uint32_t col_count = 0;
        uint32_t mark_dop = 0;
        bool     mark_dtest = false;
        bool     mark_comm_mode = false;
        uint32_t mark_stn_front_cfg = 0;
        uint32_t mark_stn_back_cfg = 0;
        uint32_t mark_stn_refs = 0;
        uint32_t mark_vert_stride = 2;
        uint32_t shade_dop = 0;
        bool     shade_dtest = false;
        uint64_t shade_dtest_mask = 0ULL;
        uint32_t shade_stn_front_cfg = 0;
        uint32_t shade_stn_back_cfg = 0;
        uint32_t shade_stn_refs = 0;
        uint32_t shade_vert_stride = 2;
        std::vector<SmLightFsMat> fs_mats;
        std::vector<SmLightPair> pairs;
        uint32_t accum_verts = 0;
        uint32_t accum_tris = 0;
        uint32_t accum_hits = 0;
        void reset() {
            active = false; has_pending_mark = false;
            fs_mats.clear(); pairs.clear();
            accum_verts = 0u; accum_tris = 0u; accum_hits = 0u;
        }
    };
    SmLightBatch light_batch;
    std::vector<SmPendingSync> pending_syncs;

    // Reset all per-recording transient state (shared by BeginCommandBuffer and ResetCommandBuffer).
    // Preserves identity/lifecycle fields (loader_data, dev, pool, real_cb, is_secondary, is_recording, has_gfx_rp).
    void reset_recording_state();
};

uint32_t sm_find_mem_type(SmPhysicalDevice* pd, uint32_t bits, VkMemoryPropertyFlags req);
uint32_t sm_find_mem_type_prefer(SmPhysicalDevice* pd, uint32_t bits, VkMemoryPropertyFlags prefer, VkMemoryPropertyFlags req);
bool sm_ensure_image_attach_buf(SmDevice* dev, SmImage* img);
VkBuffer sm_ensure_blit_scratch(SmDevice* dev, VkDeviceSize min_sz);
bool sm_ensure_image_stencil_buf(SmDevice* dev, SmImage* img);
bool sm_ensure_geom_capacity(SmDevice* dev, uint32_t need_verts, uint32_t need_tris, uint32_t slot_idx = 0u);
bool sm_ensure_gs_capacity(SmDevice* dev, uint32_t need_verts);
bool sm_ensure_tess_patch_capacity(SmDevice* dev, uint32_t need_vec4);
bool sm_ensure_mesh_task_capacity(SmDevice* dev, uint32_t need_tasks);
bool sm_init_raster_engine(SmDevice* dev);
void sm_destroy_raster_engine(SmDevice* dev);
bool sm_ensure_vis_size(SmDevice* dev, uint32_t w, uint32_t h, uint32_t slot_idx = 0u, bool need_vis = true);

