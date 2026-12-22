// draw_local.h — Shared state context for sm_execute_draw_core stages
#pragma once

#include "smrast_cmdbuf_internal.h"

static inline uint32_t sm_pack_stencil_cfg(const VkStencilOpState& st) {
    return ((uint32_t)st.compareOp & 7u) |
           (((uint32_t)st.failOp & 7u) << 3u) |
           (((uint32_t)st.passOp & 7u) << 6u) |
           (((uint32_t)st.depthFailOp & 7u) << 9u) |
           ((st.compareMask & 0xFFu) << 16u) |
           ((st.writeMask & 0xFFu) << 24u);
}

static inline bool stn_can_write(const VkStencilOpState& s) {
    return (s.writeMask & 0xFFu) != 0u &&
           (s.failOp != VK_STENCIL_OP_KEEP || s.passOp != VK_STENCIL_OP_KEEP || s.depthFailOp != VK_STENCIL_OP_KEEP);
}


bool sm_stn_ro_depth_ok(bool eff_stest, uint32_t front_cfg, uint32_t back_cfg);
bool sm_mode5_enabled();

namespace smrast::icd {

struct DrawCoreCtx {
    // Caller parameters & fast-path outputs (lines 23..496)
    SmCommandBuffer*      scb = nullptr;
    uint32_t              vert_or_idx_count = 0u;
    uint32_t              instance_count = 0u;
    uint32_t              first_vert_or_idx = 0u;
    int32_t               vertex_offset = 0;
    uint32_t              first_instance = 0u;
    bool                  indexed = false;
    SmBuffer*             indirect_buf = nullptr;
    VkDeviceSize          indirect_offset = 0u;
    SmBuffer*             count_buf = nullptr;
    VkDeviceSize          count_offset = 0u;
    uint32_t              draw_idx = 0u;
    const SmMeshDrawArgs* mesh_args = nullptr;
    SmDevice*             dev = nullptr;
    SmPipeline*           pipe = nullptr;
    bool                  is_mesh_draw = false;
    bool                  is_indirect = false;
    VkBuffer              ind_real_buf = VK_NULL_HANDLE;
    VkBuffer              cnt_real_buf = VK_NULL_HANDLE;
    uint32_t              eff_count_w_off = 0xFFFFFFFFu;

    // Cross-stage state
    uint32_t dmask{};
    bool eff_rast_discard = false;
    bool do_xfb = false;
    bool pstats_active = false;
    bool pstats_fs_active = false;
    bool pgen_active = false;
    bool mesh_pgen_active = false;
    VkBuffer cond_real_buf{};
    uint32_t eff_cond_w_off{};
    SmImage* col_imgs[SM_MAX_MRT] = {nullptr};
    SmImageView* col_views[SM_MAX_MRT] = {nullptr};
    uint32_t loc_to_att[SM_MAX_MRT] = {0,1,2,3,4,5,6,7};
    bool dyn_lr_remapped = false;
    SmImage* dep_img = nullptr;
    SmImage* eff_vrs_img = nullptr;
    uint32_t eff_vrs_tw{};
    uint32_t eff_vrs_th{};
    uint32_t eff_vrs_mip{};
    uint32_t eff_vrs_lay{};
    uint32_t W{};
    uint32_t H{};
    uint32_t num_col{};
    uint32_t topo_code{};
    uint32_t tris_per_inst{};
    uint32_t verts_per_inst{};
    uint32_t total_verts{};
    uint32_t total_tris{};
    uint32_t pass_msaa{};
    bool pass_msaa_2x = false;
    VkViewport vp;
    VkRect2D sc;
    bool use_tess = false;
    bool use_gs = false;
    bool use_mesh = false;
    bool gs_bypass_layer = false;
    uint32_t eff_vstride{};
    bool use_emit = false;
    uint32_t rslot{};
    uint32_t tx{};
    uint32_t ty{};
    VkBuffer dep_buf{};
    VkBuffer stn_buf{};
    int sc_x0{};
    int sc_y0{};
    int sc_x1{};
    int sc_y1{};
    VkCullModeFlags eff_cull{};
    VkFrontFace eff_ff{};
    bool eff_dtest = false;
    bool eff_dwrite = false;
    VkCompareOp eff_dop{};
    bool eff_db_en = false;
    float eff_min_db{};
    float eff_max_db{};
    bool eff_stest = false;
    float eff_dbias_const{};
    float eff_dbias_clamp{};
    float eff_dbias_slope{};
    VkDepthBiasRepresentationEXT eff_dbias_repr{};
    bool eff_dbias_active = false;
    bool eff_dbias_float = false;
    uint32_t eff_cwm[SM_MAX_MRT];
    uint32_t eff_cons_mode{};
    float eff_cons_extra{};
    bool eff_sample_locs_en = false;
    float eff_sample_locs[4][2];
    uint32_t eff_vrs_w{};
    uint32_t eff_vrs_h{};
    VkFragmentShadingRateCombinerOpKHR eff_vrs_comb0{};
    VkFragmentShadingRateCombinerOpKHR eff_vrs_comb1{};
    bool eff_vrs_active = false;
    bool wave_a2_m4 = false;
    uint32_t cons_pad{};
    bool eff_drect_en = false;
    bool eff_drect_excl = false;
    uint32_t eff_drect_cnt{};
    VkRect2D eff_drects[8] = {};
    const SmPipeline::SmDynVsEntry* dyn_vs = nullptr;
    uint32_t eff_used_vb_mask{};
    uint32_t eff_vtx_inst_mask{};
    const uint32_t* eff_vtx_base_strides = nullptr;
    bool wave_a1_no_fast = false;
    bool eff_prim_restart = false;
    float eff_line_width{};
    bool use_late_z = false;
    bool occ_active = false;
    uint32_t bin_topo_code{};
    bool poly_non_fill = false;
    bool use_prim_bin = false;
    int bin_sc_y0{};
    int bin_sc_y1{};
    bool is_line_draw = false;
    uint32_t eff_line_mode{};
    bool eff_line_stipple_en = false;
    uint32_t eff_line_stipple_cfg{};
    bool can_use_hiz = false;
    bool any_blend = false;
    bool dyn_off_fit = false;
    VkStencilOpState eff_sf{};
    VkStencilOpState eff_sb{};
    bool needs_stencil_dfail = false;
    bool use_prebin_hiz = false;
    bool stencil_batch_ok = false;
    bool depth_ordered_op = false;
    bool equal_prepass_op = false;
    bool any_col_rt = false;
    bool eff_no_fs = false;
    bool direct_2d = false;
    bool fq_ro_dtest = false;
    bool fq_1tri_depth = false;
    bool fq_2tri_depth = false;
    SmDispatchDecision disp{};
    bool can_batch = false;
    bool fused_quad = false;
    VkPipeline vsfs_pipe{};
    uint64_t vsfs_vb_bda[2] = {0ULL, 0ULL};
    uint32_t vsfs_vb_stride[2] = {0u, 0u};
    uint32_t vsfs_vb_sub[2] = {0u, 0u};
    uint32_t vsfs_inst_mask{};
    uint64_t vsfs_ib_bda{};
    uint32_t vsfs_ib_tc{};
    uint32_t vsfs_ib_sub{};
    bool vsfs_quad_fused = false;
    bool batchable_blend = false;
    bool small_tri_coop = false;
    bool ref_mode_forced = false;
    bool stn_comm = false;
    bool stn_ow_last = false;
    bool stencil_only_fine = false;
    bool early_stn = false;
    bool use_mode4 = false;
    bool mesh_wave_elig = false;
    bool can_compact_stn = false;
    uint32_t stn_fc_packed{};
    uint32_t stn_bc_packed{};
    uint32_t stn_rf_packed{};
    bool occ_direct_ok = false;
    uint64_t l_vis_cap_px{};
    uint32_t l_max_pairs{};
    uint32_t l_cur_hits{};
    bool is_light_mark = false;
    bool is_light_shade_cand = false;
    SmBindlessMatEntry cur_mat_entry{};
    bool has_cur_mat_entry = false;
    bool need_cur_mat = false;
    bool use_fs_nobind = false;
    bool use_vs_nobind = false;
    bool use_mode5_single = false;
    VkPipeline s_m5_pipe{};
    uint64_t pkey_pre{};
    bool wave_on = false;
    SmRasterSlot* S_ptr = nullptr;
    uint32_t cap_tiles{};
    VkBuffer hiz_buf{};
    uint32_t extra_v_base{};
    uint32_t extra_t_base{};
    uint32_t slot{};
    uint32_t fs_dyn_ubo_byte_off{};
    uint32_t vs_dyn_ubo_byte_off{};
    VkBuffer fs_dyn_ubo_real_buf{};
    VkBuffer vs_dyn_ubo_real_buf{};
    uint32_t single_bp_slot{};
    SmVsParamsUBO* vs_ubo = nullptr;
    SmVsParamsUBO vs_tmp;
    bool use_tess_gs = false;
    uint32_t gs_verts_per_prim{};
    uint32_t gs_extra_v_base{};
    uint32_t tes_vpp{};
    uint32_t tes_max_out_prims{};
    uint32_t gs_max_out_prims{};
    VkImageView direct_rt0_view{};
    bool can_direct_img_quad = false;
    bool absorb_dclr = false;
    bool s_depth64_ok = false;
    bool use_painter64 = false;
    bool pers_mega = false;
    bool pers_fs = false;
    bool single_compact_stn = false;
    bool small_pers_fine = false;
    bool m4_yslice_ok = false;
    VkPipeline s_fs_p1{};
    bool small_pers_fs = false;
    uint32_t q_tx0{};
    uint32_t q_ty0{};
    uint32_t q_tnx{};
    uint32_t q_tny{};
    uint32_t q_tile_org{};
    SmFsParamsUBO s_slot_fs_cpu;
    uint32_t s_slot_extra_cfg{};
    VkDescriptorSet cur_vs_ds{};
    VkDescriptorSet cur_gs_ds{};
    VkDescriptorSet cur_tess_ds{};
    VkDescriptorSet cur_gs_fin_ds{};
    bool use_gs_vbuf = false;
    VkBuffer active_vert_buf{};
    VkDescriptorSet cur_fs_ds{};
    VkBuffer db_vbufs[18] = {};
    VkBuffer db_tbufs[5] = {};
    VkBuffer db_gbufs[5] = {};
    VkBuffer db_fbufs[20] = {};
    VkImageView db_fs_sview = VK_NULL_HANDLE;
    VkDescriptorSet cur_bin_ds{};
    VkDescriptorSet cur_fine_ds{};
    VkDescriptorSet cur_dep_ds{};
    VkDescriptorSet cur_hiz_ds{};
    VkDescriptorSet cur_ind_ds{};
    uint32_t rflags{};
    uint32_t rflags2{};
    uint32_t fine_rflags2{};

    // Stage methods (return true if draw was handled/discarded and should return early)
    bool stn_ops_commute() const;
    bool setup_state();
    bool prepare_ubos();
    uint32_t write_fs_ubo_to_slot(uint32_t dst_slot, uint32_t p_in, uint32_t p_out, uint32_t p_hdr, bool keep_vis = false, uint32_t ws_cur_packed = 0u, uint32_t sp_peel_bits = 0u, SmFsParamsUBO* out_cpu = nullptr);
    bool resolve_ds_and_try_batch();
    void execute_single_draw();
};

} // namespace smrast::icd
