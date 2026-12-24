// ubo_structs.h — Host/device aligned UBO layouts for compute raster stages
#pragma once

#include <cstddef>
#include <cstdint>
struct alignas(256) SmVsParamsUBO {
    uint32_t vertex_count;
    uint32_t first_vertex;
    uint32_t instance_idx;
    uint32_t indexed;            // 0=non-indexed, 1=uint16, 2=uint32
    uint32_t first_index;
    int32_t  vertex_offset;
    uint32_t vert_stride_vec4;
    uint32_t idx_buf_offset;
    uint32_t vtx_offsets[4];     // VB 0..3
    uint32_t vtx_strides[4];     // VB 0..3
    uint32_t verts_per_instance; // word 16 (patched by smrast_indirect_prep.comp!)
    uint32_t vtx_inst_rate_mask; // bits 0..15 = instanced VB 0..15
    uint32_t prim_restart_en;    // 1 = emit restart sentinel (0x7FC0DEADu) for 0xFF/0xFFFF/0xFFFFFFFF
    uint32_t clip_vert_base;     // v0.7: base vertex slot in ClipVertBuf for Multi-Draw Uber-Batching!
    uint32_t vtx_offsets_hi[4];  // VB 4..7
    uint32_t vtx_strides_hi[4];  // VB 4..7
    uint32_t view_index;         // gl_ViewIndex (VK_KHR_multiview)
    uint32_t draw_id;            // gl_DrawID
    uint32_t vs_pad[2];
    uint32_t vs_dyn_ubo_off;     // word 32: per-draw dynamic UBO byte offset for Persistent Mega-VS!
    uint32_t vs_pad2[15];        // words 33..47 ([0]=slot, [1]=base_inst_delta, [2..14]=pad)
    uint32_t vtx_offsets_ext[8]; // words 48..55: VB 8..15 (offset 192)
    uint32_t vtx_strides_ext[8]; // words 56..63: VB 8..15 (offset 224)
};
static_assert(sizeof(SmVsParamsUBO) == 256, "SmVsParamsUBO must be 256B");
static_assert(offsetof(SmVsParamsUBO, indexed)            == 12,  "SmVsParamsUBO::indexed offset");
static_assert(offsetof(SmVsParamsUBO, first_index)        == 16,  "SmVsParamsUBO::first_index offset");
static_assert(offsetof(SmVsParamsUBO, vtx_offsets)        == 32,  "SmVsParamsUBO::vtx_offsets offset");
static_assert(offsetof(SmVsParamsUBO, vtx_strides)        == 48,  "SmVsParamsUBO::vtx_strides offset");
static_assert(offsetof(SmVsParamsUBO, verts_per_instance) == 64,  "SmVsParamsUBO::verts_per_instance offset");
static_assert(offsetof(SmVsParamsUBO, clip_vert_base)     == 76,  "SmVsParamsUBO::clip_vert_base offset");
static_assert(offsetof(SmVsParamsUBO, vtx_offsets_hi)     == 80,  "SmVsParamsUBO::vtx_offsets_hi offset");
static_assert(offsetof(SmVsParamsUBO, view_index)         == 112, "SmVsParamsUBO::view_index offset");
static_assert(offsetof(SmVsParamsUBO, draw_id)            == 116, "SmVsParamsUBO::draw_id offset");
static_assert(offsetof(SmVsParamsUBO, vs_dyn_ubo_off)     == 128, "SmVsParamsUBO::vs_dyn_ubo_off offset");
static_assert(offsetof(SmVsParamsUBO, vtx_offsets_ext)    == 192, "SmVsParamsUBO::vtx_offsets_ext offset");
static_assert(offsetof(SmVsParamsUBO, vtx_strides_ext)    == 224, "SmVsParamsUBO::vtx_strides_ext offset");

struct alignas(256) SmGsParamsUBO {
    uint32_t prim_count;         // 0xFFFFFFFFu = read from tile_counts[meta_idx + 2]
    uint32_t prims_per_inst;
    uint32_t verts_per_inst;
    uint32_t topo_code;          // 0=TRI_LIST, 1=TRI_STRIP, 2=TRI_FAN, 3=LINE_LIST, 4=LINE_STRIP, 5=POINT_LIST, 6=LINE_LIST_ADJ, 7=LINE_STRIP_ADJ, 8=TRI_LIST_ADJ, 9=TRI_STRIP_ADJ
    uint32_t vs_stride_vec4;
    uint32_t gs_stride_vec4;
    uint32_t max_out_prims;
    uint32_t invocations;
    uint32_t meta_idx;
    uint32_t clip_vert_base;
    uint32_t last_pv;            // 1 = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
    uint32_t flags;              // bit0 = prim_restart_en; Mesh: bit0=has_task, bit1=pstats_en, bit2=pgen_en, bit3=mesh_pgen_en
    // Wave A3 Task/Mesh BDA extensions (fits well inside alignas(256)!)
    uint32_t task_pay_bda_lo;
    uint32_t task_pay_bda_hi;
    uint32_t pstats_bda_lo;
    uint32_t pstats_bda_hi;
    uint32_t pgen_bda_lo;
    uint32_t pgen_bda_hi;
    uint32_t mesh_pgen_bda_lo;
    uint32_t mesh_pgen_bda_hi;
    uint32_t draw_id;
    uint32_t view_index;
    uint32_t max_tasks;
    uint32_t pad_mesh;
};
static_assert(sizeof(SmGsParamsUBO) == 256, "SmGsParamsUBO must be 256B");
static_assert(offsetof(SmGsParamsUBO, topo_code)       == 12, "SmGsParamsUBO::topo_code offset");
static_assert(offsetof(SmGsParamsUBO, meta_idx)        == 32, "SmGsParamsUBO::meta_idx offset");
static_assert(offsetof(SmGsParamsUBO, clip_vert_base)  == 36, "SmGsParamsUBO::clip_vert_base offset");
static_assert(offsetof(SmGsParamsUBO, flags)           == 44, "SmGsParamsUBO::flags offset");
static_assert(offsetof(SmGsParamsUBO, task_pay_bda_lo) == 48, "SmGsParamsUBO::task_pay_bda_lo offset");
static_assert(offsetof(SmGsParamsUBO, draw_id)         == 80, "SmGsParamsUBO::draw_id offset");

struct alignas(256) SmTessParamsUBO {
    uint32_t num_patches;        // number of input patches (total_verts / in_cp)
    uint32_t in_cp;              // input patch control points (1..32)
    uint32_t out_cp;             // TCS output control points (1..32; equals in_cp when no TCS)
    uint32_t vs_stride_vec4;     // VS output stride in clip_vert_buf
    uint32_t tcs_vert_stride_vec4;
    uint32_t tcs_patch_stride_vec4;
    uint32_t tes_out_stride_vec4;
    uint32_t max_out_prims;
    uint32_t clip_vert_base;
    uint32_t domain;             // 0=triangles, 1=quads, 2=isolines
    uint32_t spacing;            // 0=equal, 1=frac_even, 2=frac_odd
    uint32_t flags;              // bit0=ccw, bit1=point_mode, bit2=has_tcs, bit3=count_only, bit4=det_base, bit5=prefix_scan
    uint32_t view_index;
    uint32_t max_patch_slots;    // max patches that fit in tess_patch_buf
    uint32_t pad0, pad1;
};
static_assert(sizeof(SmTessParamsUBO) == 256, "SmTessParamsUBO must be 256B");
static_assert(offsetof(SmTessParamsUBO, clip_vert_base)  == 32, "SmTessParamsUBO::clip_vert_base offset");
static_assert(offsetof(SmTessParamsUBO, domain)          == 36, "SmTessParamsUBO::domain offset");
static_assert(offsetof(SmTessParamsUBO, flags)           == 44, "SmTessParamsUBO::flags offset");
static_assert(offsetof(SmTessParamsUBO, max_patch_slots) == 52, "SmTessParamsUBO::max_patch_slots offset");

struct alignas(256) SmFsParamsUBO {
    uint32_t width;
    uint32_t height;
    uint32_t vert_stride_vec4;
    uint32_t depth_write;
    uint32_t rt_active_mask;     // bits 0..7 = RT0..7 attached
    uint32_t stencil_enable;     // bit0=stencil_test, bit1=has_stencil_buf
    uint32_t stencil_front_cfg;  // [0..2]=cmpOp, [3..5]=failOp, [6..8]=passOp, [9..11]=depthFailOp, [16..23]=cmpMask, [24..31]=writeMask
    uint32_t stencil_back_cfg;   // same layout for back faces
    uint32_t stencil_refs;       // [0..7]=frontRef, [8..15]=backRef
    uint32_t tiles_x;            // screen tile columns for Active-Tile Indirect Dispatch!
    uint32_t direct_2d;          // 1 = coherent 2D grid (gl_WorkGroupID.xy), 0 = active_tiles[gl_WorkGroupID.x], 2=fused_quad, 3=fused_quad_inline
    uint32_t batch_push_base;    // v0.8: base slot in batch_push_buf & batch_dyn_off_buf (+ sm_draw_id)
    float    blend_const[4];     // vec4 blend_const
    uint32_t rt_fmt[8];          // uvec4 rt_fmt[2]
    uint32_t rt_blend_en[8];     // uvec4 rt_blend_en[2]
    uint32_t rt_src_blend[8];    // uvec4 rt_src_blend[2]
    uint32_t rt_dst_blend[8];    // uvec4 rt_dst_blend[2]
    uint32_t rt_blend_op[8];     // uvec4 rt_blend_op[2]
    uint32_t rt_src_alpha[8];    // uvec4 rt_src_alpha[2]
    uint32_t rt_dst_alpha[8];    // uvec4 rt_dst_alpha[2]
    uint32_t rt_alpha_op[8];     // uvec4 rt_alpha_op[2]
    uint32_t rt_write_mask[8];   // uvec4 rt_write_mask[2]
    uint32_t rt_stride_px[8];    // uvec4 rt_stride[2] (v0.8: rowPitch/bpp for zero-copy linear-aliased RTs!)
    // v0.9 Zero-Bin Inline-Setup Fused Quad FS params
    float    quad_vp[4];         // vp.x, vp.y, vp.width, vp.height
    int32_t  quad_sc[4];         // sc_x0, sc_y0, sc_x1, sc_y1
    float    quad_z[2];          // vp.minDepth, vp.maxDepth
    uint32_t quad_meta;          // bits 0..3=total_tris, 4..6=topo, 8=cull_back, 9=cull_front, 10=front_cw, 11=no_depth_clip, 12=last_pv
    uint32_t peel_in_base;       // v1.2: active_tiles[] slice offset to read tile_id from (0, num_tiles, or 2*num_tiles)
    // v1.2: GPU Depth-Peeling + LogicOp + Late-Z + DepthBounds + OcclusionQuery + Multiview (480B <= 512B!)
    uint32_t peel_out_base;      // active_tiles[] slice offset for discarded tiles (0 = no peel output)
    uint32_t peel_out_hdr;       // word offset in disp_cmds[] for atomicAdd (4112 or 4116, 0 = disabled)
    uint32_t extra_cfg;          // bit0=logic_op_en, bits1..4=logic_op(0..15), bit5=late_z_dtest, bits6..8=depth_op, bit9=depth_bounds_en, bit10=occ_query_en
    uint32_t occ_query_idx;      // occlusion query slot index
    float    depth_bounds[2];    // minDepthBounds, maxDepthBounds
    uint32_t view_index;         // gl_ViewIndex
    uint32_t ws_cursor_idx;      // v1.3: word offset in disp_cmds[] for persistent work-stealing cursor (0 = legacy 1-WG/tile)
    uint32_t mat_filter_id;      // v2.0: bit31=enable Nanite Multi-FS filter, bits 0..6=material ID (0..127)
    uint32_t line_stipple_cfg;   // [0..15]=pattern, [16..24]=factor(1..256), bit25=stipple_en, bit26=smooth_line_en
    // v1.8 1-Dispatch Fused VS+FS Quad vertex-fetch params (bytes 472..511)
    uint32_t qv_vb0_lo;
    uint32_t qv_vb0_hi;
    uint32_t qv_vb1_lo;
    uint32_t qv_vb1_hi;
    uint32_t qv_vb0_stride;
    uint32_t qv_vb1_stride;
    uint32_t qv_vcount;          // [0..7]=total_verts(1..6), [8..9]=inst_rate_mask_2b, [16..17]=vb0_sub, [18..19]=vb1_sub
    uint32_t qv_fvert;           // first_vertex
    uint32_t qv_finst;           // first_instance
    uint32_t qv_draw_id;         // gl_DrawID
    // Bucket A Extension Block (bytes 512..767 = 256B, 16-byte std430 aligned)
    uint32_t extra_cfg2;         // b0=front_cw, b1=alpha_to_one, b2=drect_en, b3=drect_excl, b4..7=drect_cnt, b8=pstats_fs_en, b9=interlock, b10=post_dep_cov, b11=sample_locs, b12..13=cons_mode, b14=vrs_en, b15=bary_ur, b16=m4_direct_tiles, b17=absorb_dclr, b18..19=depth_quant(0=F32,1=UNORM24,2=UNORM16)
    uint32_t pstats_query_slot;  // uint64 slot index into pstats BDA buffer (query_idx*16 + 7)
    uint32_t pstats_bda_lo;
    uint32_t pstats_bda_hi;
    int32_t  discard_rects[8][4]; // ivec4[8]: {x0, y0, x1, y1} (bytes 528..655)
    float    sample_locs[4][2];   // vec2[4]: custom sample offsets in [0,1] (bytes 656..687)
    float    cons_over_extra;     // conservative rasterization overestimation extra size (bytes 688..691)
    uint32_t vrs_comb_ops;        // shading rate combiner ops (bytes 692..695)
    uint32_t vrs_img_bda_lo;      // shading rate attachment BDA lo (bytes 696..699)
    uint32_t vrs_img_bda_hi;      // shading rate attachment BDA hi (bytes 700..703)
    uint32_t vrs_texel_w;         // bytes 704..707
    uint32_t vrs_texel_h;         // bytes 708..711
    uint32_t vrs_stride;          // bytes 712..715
    uint32_t adv_blend_cfg;       // bytes 716..719
    uint32_t dyn_rt_loc_map[8];   // uvec4[2]: dynamic rendering local read color location map (bytes 720..751)
    uint32_t fs_ext_pad[4];       // pad to exact 768B (bytes 752..767)
};
static_assert(sizeof(SmFsParamsUBO) == 768, "SmFsParamsUBO must be 768B");
static_assert(offsetof(SmFsParamsUBO, rt_active_mask) == 16,  "SmFsParamsUBO::rt_active_mask offset");
static_assert(offsetof(SmFsParamsUBO, blend_const)    == 48,  "SmFsParamsUBO::blend_const offset");
static_assert(offsetof(SmFsParamsUBO, rt_fmt)         == 64,  "SmFsParamsUBO::rt_fmt offset");
static_assert(offsetof(SmFsParamsUBO, rt_stride_px)   == 352, "SmFsParamsUBO::rt_stride_px offset");
static_assert(offsetof(SmFsParamsUBO, quad_vp)        == 384, "SmFsParamsUBO::quad_vp offset");
static_assert(offsetof(SmFsParamsUBO, quad_meta)      == 424, "SmFsParamsUBO::quad_meta offset");
static_assert(offsetof(SmFsParamsUBO, extra_cfg)      == 440, "SmFsParamsUBO::extra_cfg offset");
static_assert(offsetof(SmFsParamsUBO, ws_cursor_idx)  == 460, "SmFsParamsUBO::ws_cursor_idx offset");
static_assert(offsetof(SmFsParamsUBO, mat_filter_id)  == 464, "SmFsParamsUBO::mat_filter_id offset");
static_assert(offsetof(SmFsParamsUBO, qv_vb0_lo)      == 472, "SmFsParamsUBO::qv_vb0_lo offset");
static_assert(offsetof(SmFsParamsUBO, extra_cfg2)     == 512, "SmFsParamsUBO::extra_cfg2 offset");
static_assert(offsetof(SmFsParamsUBO, discard_rects)  == 528, "SmFsParamsUBO::discard_rects offset");
static_assert(offsetof(SmFsParamsUBO, sample_locs)    == 656, "SmFsParamsUBO::sample_locs offset");
static_assert(offsetof(SmFsParamsUBO, vrs_img_bda_lo) == 696, "SmFsParamsUBO::vrs_img_bda_lo offset");
static_assert(offsetof(SmFsParamsUBO, dyn_rt_loc_map) == 720, "SmFsParamsUBO::dyn_rt_loc_map offset");

struct alignas(256) SmClearUBO {
    uint32_t width;
    uint32_t height;
    uint32_t clear_mask;         // bits 0..7=RT0..7, bit8=depth, bit9=vis, bit10=stencil
    float    clear_depth;
    uint32_t clear_stencil;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t hiz_en;
    uint32_t rt_bpp_code[8];     // uvec4[2]: 0=4B, 1=8B, 2=16B, 3=1B, 4=2B
    uint32_t rt_clear[8][4];     // uvec4[8]
    uint32_t rt_stride_px[8];    // uvec4[2] (v0.8: rowPitch/bpp for zero-copy linear-aliased RTs!)
    uint32_t clear_rect[4];      // v1.2: x0, y0, x1, y1 (if x1 > x0, partial-rect vkCmdClearAttachments!)
};
static_assert(sizeof(SmClearUBO) == 256, "SmClearUBO must be 256B");
static_assert(offsetof(SmClearUBO, clear_mask)   == 8,   "SmClearUBO::clear_mask offset");
static_assert(offsetof(SmClearUBO, rt_bpp_code)  == 32,  "SmClearUBO::rt_bpp_code offset");
static_assert(offsetof(SmClearUBO, rt_clear)     == 64,  "SmClearUBO::rt_clear offset");
static_assert(offsetof(SmClearUBO, rt_stride_px) == 192, "SmClearUBO::rt_stride_px offset");
static_assert(offsetof(SmClearUBO, clear_rect)   == 224, "SmClearUBO::clear_rect offset");

