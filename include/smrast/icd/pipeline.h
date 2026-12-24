// pipeline.h — Bindless metadata, compile hints, pipelines, layouts, and WSI swapchain
#pragma once

#include "smrast/icd/handles.h"
#include "smrast_spirv_ir.h"
#include "smrast_dispatch.h"
#include <xcb/shm.h>
#include <X11/Xlib.h>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_set>
enum SmBindlessResKind : uint8_t {
    SM_BL_COMBINED_2D = 1,
    SM_BL_IMG_2D      = 2,
    SM_BL_SAMPLER     = 3,
    SM_BL_UBO_BDA     = 4,
    SM_BL_TBUF_F      = 5,
    SM_BL_TBUF_U      = 6,
    SM_BL_TBUF_I      = 7,
    SM_BL_IMG_3D      = 8,
    SM_BL_IMG_CUBE    = 9,
    SM_BL_IMG_CUBEARR = 10,
    SM_BL_UIMG_3D     = 11,
    SM_BL_UIMG_2D     = 12,
    SM_BL_IMG_2DARR   = 13,
    SM_BL_SSBO_BDA    = 14,
};

struct SmBindlessSlot {
    SmBindlessResKind kind = SM_BL_COMBINED_2D;
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t dyn_slot = 0xFFFFFFFFu; // if UNIFORM_BUFFER_DYNAMIC
    uint32_t slot_idx = 0;           // index into res_idx[0..15] or ubo_bda[0..7]
    uint32_t min_bytes = 0;          // 0 = bounds-checked vec4 array; >0 = fixed struct byte size
};

struct alignas(64) SmBindlessMatEntry {
    uint32_t res_idx[16];     // words 0..15: bindless tex2d/img2d/sampler indices
    uint32_t ubo_lo[8];       // words 16..23: FS BDA low 32 bits for up to 8 UBOs
    uint32_t ubo_hi[8];       // words 24..31: FS BDA high 32 bits for up to 8 UBOs
    uint32_t ubo_cnt[8];      // words 32..39: FS valid 16B (vec4) element count for robustBufferAccess2 BDA!
    uint32_t vs_ubo_lo[8];    // words 40..47: VS BDA low 32 bits for up to 8 UBOs (v1.9)
    uint32_t vs_ubo_hi[8];    // words 48..55: VS BDA high 32 bits for up to 8 UBOs (v1.9)
    uint32_t vs_ubo_cnt[8];   // words 56..63: VS valid 16B (vec4) element count for robustBufferAccess2 BDA!
};
static_assert(sizeof(SmBindlessMatEntry) == 256, "SmBindlessMatEntry must be 256B");
static_assert(alignof(SmBindlessMatEntry) == 64, "SmBindlessMatEntry must be 64B aligned");
static_assert(offsetof(SmBindlessMatEntry, res_idx)    == 0,   "res_idx offset");
static_assert(offsetof(SmBindlessMatEntry, ubo_lo)     == 64,  "ubo_lo offset");
static_assert(offsetof(SmBindlessMatEntry, ubo_hi)     == 96,  "ubo_hi offset");
static_assert(offsetof(SmBindlessMatEntry, ubo_cnt)    == 128, "ubo_cnt offset");
static_assert(offsetof(SmBindlessMatEntry, vs_ubo_lo)  == 160, "vs_ubo_lo offset");
static_assert(offsetof(SmBindlessMatEntry, vs_ubo_hi)  == 192, "vs_ubo_hi offset");
static_assert(offsetof(SmBindlessMatEntry, vs_ubo_cnt) == 224, "vs_ubo_cnt offset");

struct alignas(128) SmMegaDrawMeta {
    uint32_t ind_w_off;       // word 0
    uint32_t count_w_off;     // word 1
    uint32_t draw_idx;        // word 2
    uint32_t vs_ubo_slot;     // word 3
    uint32_t indexed;         // word 4
    uint32_t topo_code;       // word 5
    uint32_t bin_rflags;      // word 6
    uint32_t bin_rflags2;     // word 7
    float    vp_x, vp_y, vp_w, vp_h;        // words 8..11
    float    vp_min_d, vp_max_d;            // words 12..13
    int32_t  sc_x0, sc_y0, sc_x1, sc_y1;    // words 14..17
    float    dbias_const, dbias_slope, dbias_clamp, min_db, max_db; // words 18..22
    uint32_t total_verts;     // word 23
    uint32_t total_tris;      // word 24
    uint32_t tris_per_inst;   // word 25
    uint32_t verts_per_inst;  // word 26
    uint32_t clip_vert_base;  // word 27
    uint32_t tri_setup_base;  // word 28
    uint32_t tri_prefix_end;  // word 29 (exclusive end for O(log K) binary search!)
    uint32_t vert_prefix_end; // word 30 (exclusive end for O(log K) binary search!)
    uint32_t mat_meta_slot;   // word 31 (global slot into batch_push/dyn_off/bindless_mat)
};
static_assert(sizeof(SmMegaDrawMeta) == 128, "SmMegaDrawMeta must be 128B");
static_assert(alignof(SmMegaDrawMeta) == 128, "SmMegaDrawMeta must be 128B aligned");
static_assert(offsetof(SmMegaDrawMeta, ind_w_off)       == 0,   "ind_w_off offset");
static_assert(offsetof(SmMegaDrawMeta, bin_rflags)      == 24,  "bin_rflags offset");
static_assert(offsetof(SmMegaDrawMeta, bin_rflags2)     == 28,  "bin_rflags2 offset");
static_assert(offsetof(SmMegaDrawMeta, vp_x)            == 32,  "vp_x offset");
static_assert(offsetof(SmMegaDrawMeta, sc_x0)           == 56,  "sc_x0 offset");
static_assert(offsetof(SmMegaDrawMeta, total_verts)     == 92,  "total_verts offset");
static_assert(offsetof(SmMegaDrawMeta, total_tris)      == 96,  "total_tris offset");
static_assert(offsetof(SmMegaDrawMeta, clip_vert_base)  == 108, "clip_vert_base offset");
static_assert(offsetof(SmMegaDrawMeta, tri_setup_base)  == 112, "tri_setup_base offset");
static_assert(offsetof(SmMegaDrawMeta, tri_prefix_end)  == 116, "tri_prefix_end offset");
static_assert(offsetof(SmMegaDrawMeta, vert_prefix_end) == 120, "vert_prefix_end offset");
static_assert(offsetof(SmMegaDrawMeta, mat_meta_slot)   == 124, "mat_meta_slot offset");

struct alignas(32) SmMegaIdxMeta {
    uint32_t idx_bda_lo;   // word 0: 4B-aligned index buffer base BDA low 32
    uint32_t idx_bda_hi;   // word 1: 4B-aligned index buffer base BDA high 32
    uint32_t idx_byte_off; // word 2: vkCmdBindIndexBuffer byte offset
    uint32_t first_index;  // word 3: element offset (copied from vs_ubo[4] by idx_scan for indirect!)
    uint32_t flags;        // word 4: [0..1]=idx_type(1=u16,2=u32,3=u8), [2]=prim_restart, [3]=eligible, [4]=reuse_active
    uint32_t min_idx;      // word 5: written by smrast_idx_scan
    uint32_t span;         // word 6: written by smrast_idx_scan (max_idx - min_idx + 1)
    uint32_t max_elem;     // word 7: valid index element count from idx_byte_off (bounds guard)
};
static_assert(sizeof(SmMegaIdxMeta) == 32, "SmMegaIdxMeta must be 32B");
static_assert(alignof(SmMegaIdxMeta) == 32, "SmMegaIdxMeta must be 32B aligned");
static_assert(offsetof(SmMegaIdxMeta, idx_bda_lo)   == 0,  "idx_bda_lo offset");
static_assert(offsetof(SmMegaIdxMeta, idx_byte_off) == 8,  "idx_byte_off offset");
static_assert(offsetof(SmMegaIdxMeta, first_index)  == 12, "first_index offset");
static_assert(offsetof(SmMegaIdxMeta, flags)        == 16, "flags offset");
static_assert(offsetof(SmMegaIdxMeta, min_idx)      == 20, "min_idx offset");
static_assert(offsetof(SmMegaIdxMeta, span)         == 24, "span offset");
static_assert(offsetof(SmMegaIdxMeta, max_elem)     == 28, "max_elem offset");

struct SmDsResourceRec {
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    VkImageView real_view = VK_NULL_HANDLE;
    VkSampler   real_samp = VK_NULL_HANDLE;
    VkImageLayout layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkBuffer    real_buf  = VK_NULL_HANDLE;
    uint64_t    bda_addr  = 0;
    VkDeviceSize base_off = 0;
    VkDeviceSize range    = VK_WHOLE_SIZE;
    VkDeviceSize buf_size = 0;
    uint32_t    bl_tex_idx  = 0;
    uint32_t    bl_img_idx  = 0;
    uint32_t    bl_img3d_idx = 0;
    uint32_t    bl_cube_idx = 0;
    uint32_t    bl_cubearr_idx = 0;
    uint32_t    bl_uimg3d_idx = 0;
    uint32_t    bl_uimg2d_idx = 0;
    uint32_t    bl_img2darr_idx = 0;
    uint32_t    bl_samp_idx = 0;
    VkBufferView real_bview = VK_NULL_HANDLE;
    uint32_t    bl_tbuf_idx = 0;
    uint8_t     bl_tbuf_kind = 0; // 0=float/norm, 1=uint, 2=sint
    uint64_t    res_id = 0;       // v2.0: monotonic resource generation ID for O(1) destroy validation
};

struct SmFsCompileHints {
    int      rt_fmt[SM_MAX_MRT]     = {-1,-1,-1,-1,-1,-1,-1,-1};
    bool     blend_en[SM_MAX_MRT]   = {true,true,true,true,true,true,true,true};
    uint32_t write_mask[SM_MAX_MRT] = {0xFu,0xFu,0xFu,0xFu,0xFu,0xFu,0xFu,0xFu};
    int8_t   src_blend[SM_MAX_MRT]  = {-1,-1,-1,-1,-1,-1,-1,-1};
    int8_t   dst_blend[SM_MAX_MRT]  = {-1,-1,-1,-1,-1,-1,-1,-1};
    int8_t   blend_op[SM_MAX_MRT]   = {-1,-1,-1,-1,-1,-1,-1,-1};
    int8_t   src_alpha[SM_MAX_MRT]  = {-1,-1,-1,-1,-1,-1,-1,-1};
    int8_t   dst_alpha[SM_MAX_MRT]  = {-1,-1,-1,-1,-1,-1,-1,-1};
    int8_t   alpha_op[SM_MAX_MRT]   = {-1,-1,-1,-1,-1,-1,-1,-1};
    bool     stencil_en             = false;
    bool     logic_op_en            = false;
    uint32_t logic_op               = 3u; // VK_LOGIC_OP_COPY
    bool     line_stipple           = false;
    bool     line_smooth            = false;
    bool     depth_test_en          = true;
    bool     depth_write_en         = true;
    bool     depth_bounds_en        = true;
    bool     enable_tbuf            = false;
    bool     enable_fused_blend     = false;
    uint32_t subgroup_size          = 32u;
    bool     enable_direct_storage  = false;
    bool     alpha_to_one           = false;
    bool     has_discard_rects      = false;
    bool     enable_pstats_bda      = false;
    bool     has_adv_blend          = false;
    bool     has_wave_a2_m4         = false;
    bool     has_vrs                = false;
};

struct SmSpecCopy {
    bool valid = false;
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint8_t> data;
    VkSpecializationInfo vk_info{};
    void assign(const VkSpecializationInfo* s) {
        if (!s || (s->mapEntryCount == 0 && s->dataSize == 0)) { valid = false; return; }
        valid = true;
        if (s->mapEntryCount > 0 && s->pMapEntries)
            entries.assign(s->pMapEntries, s->pMapEntries + s->mapEntryCount);
        if (s->dataSize > 0 && s->pData) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(s->pData);
            data.assign(p, p + s->dataSize);
        }
    }
    const VkSpecializationInfo* ptr() {
        if (!valid) return nullptr;
        vk_info.mapEntryCount = (uint32_t)entries.size();
        vk_info.pMapEntries   = entries.empty() ? nullptr : entries.data();
        vk_info.dataSize      = data.size();
        vk_info.pData         = data.empty() ? nullptr : data.data();
        return &vk_info;
    }
};

struct SmPendingGfxCompile {
    std::vector<uint32_t> vs_spv, tcs_spv, tes_spv, gs_spv, task_spv, mesh_spv, fs_spv;
    SmSpecCopy vs_spec, tcs_spec, tes_spec, gs_spec, task_spec, mesh_spec, fs_spec;
    SmFsCompileHints fs_hints;
    bool has_dyn_stencil = false;
    std::vector<SmDynUboDesc> pipe_dyn_ubos;
};

struct SmDynBindSlot {
    uint32_t binding = 0;
    uint32_t dslot   = 0;
    uint32_t count   = 0;
};

struct SmImmutSampSlot { uint32_t binding; VkSampler samp; };
struct SmPipelineLayout {
    std::atomic<uint32_t> ref_cnt{1};
    VkPipelineLayout real_layout = VK_NULL_HANDLE;
    std::vector<VkDescriptorSetLayout> app_dsls;
    std::vector<uint32_t> app_dsl_dyn_counts;
    std::vector<std::vector<SmDynBindSlot>> app_dsl_dyn_slots;
    std::vector<std::vector<SmDynUboDesc>> app_dsl_dyn_ubos;
    std::vector<std::vector<SmImmutSampSlot>> app_dsl_immut_samps;
    std::vector<VkPushConstantRange> push_ranges;
    VkPipelineLayout sm_vs_layout = VK_NULL_HANDLE;
    VkPipelineLayout sm_gs_layout = VK_NULL_HANDLE;
    VkPipelineLayout sm_fs_layout = VK_NULL_HANDLE;
    uint32_t sm_set_index = 0;
    bool uses_desc_buf = false;
};

struct SmVertexInputState {
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputAttributeDescription> attrs;
    uint32_t divisors[SM_MAX_VTX_BINDINGS] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
};

// SmXfbAttr is defined in smrast_spirv_ir.h
struct alignas(256) SmXfbDrawMeta {
    uint32_t vert_count;
    uint32_t vert_stride_v4;
    uint32_t attr_cnt;
    uint32_t verts_per_prim;
    uint32_t dst_byte_offs[4];
    uint32_t dst_max_bytes[4];
    uint32_t strides[4];
    uint32_t meta_idx;
    uint32_t query_idx;
    uint32_t pad0, pad1;
    uint32_t attrs[32][4];
};
static_assert(sizeof(SmXfbDrawMeta) == 768, "SmXfbDrawMeta must be 768B (256B aligned)");
static_assert(offsetof(SmXfbDrawMeta, dst_byte_offs) == 16, "SmXfbDrawMeta::dst_byte_offs offset");
static_assert(offsetof(SmXfbDrawMeta, strides)       == 48, "SmXfbDrawMeta::strides offset");
static_assert(offsetof(SmXfbDrawMeta, meta_idx)      == 64, "SmXfbDrawMeta::meta_idx offset");
static_assert(offsetof(SmXfbDrawMeta, attrs)         == 80, "SmXfbDrawMeta::attrs offset");

struct SmPipeline {
    bool is_compute = false;
    bool uses_desc_buf = false;
    bool is_rt_pipe = false;
    uint32_t rt_group_count = 0;
    VkPipelineLayout rt_comp_layout = VK_NULL_HANDLE;
    uint32_t rt_set_index = 0;
    uint32_t seq_id = 0;
    uint64_t vs_spv_hash = 0;
    uint64_t fs_spv_hash = 0;
    VkPipeline real_compute_pipe = VK_NULL_HANDLE;

    SmPipelineLayout* layout = nullptr;
    VkPipelineLayout vs_canon_layout = VK_NULL_HANDLE; // v1.6 canonical VS layout (unused FS sets -> empty_dsl)
    VkPipeline vs_comp_pipe = VK_NULL_HANDLE;
    bool vs_pipe_cached = false;                       // owned by SmDevice::vs_pipe_cache if true
    SmSpecCopy vs_spec_copy;
    VkPipeline tcs_comp_pipe = VK_NULL_HANDLE;
    VkPipeline tes_comp_pipe = VK_NULL_HANDLE;
    VkPipeline gs_comp_pipe = VK_NULL_HANDLE;
    VkPipeline task_comp_pipe = VK_NULL_HANDLE;
    VkPipeline mesh_comp_pipe = VK_NULL_HANDLE;
    VkPipelineLayout fs_canon_layout = VK_NULL_HANDLE; // v2.0 canonical FS layout (unused/bindless app sets -> empty_dsl)
    VkPipeline fs_comp_pipe = VK_NULL_HANDLE;      // SM_FS_MODE = 0 (Non-persistent Tile/VisBuf FS)
    bool fs_pipe_cached = false;                   // owned by SmDevice::fs_pipe_cache if true
    VkPipeline fs_pers_pipe = VK_NULL_HANDLE;      // SM_FS_MODE = 1 (Lazy Persistent Work-Stealing FS)
    VkPipeline fs_quad_pipe = VK_NULL_HANDLE;      // SM_FS_MODE = 2 (Lazy Dedicated Fused-Quad FS)
    VkShaderModule fs_m4_mod = VK_NULL_HANDLE;       // Wave 3E-2: Retained dedicated Mode-4 module for zero-relower SpecConst variants
    VkPipeline fs_m4_vars[64] = {}; // [bit0=stest, bit1=dwrite, bit2=dtest, bits4:3=msaa(0=none,1=4x,2=2x,3=dyn), bit5=pstats]
    VkShaderModule fs_m4_nobind_mod = VK_NULL_HANDLE; // Lazy direct-descriptor Mode-4 fallback when force_nobind is active
    VkPipeline fs_m4_nobind_vars[64] = {};
    VkShaderModule fs_m4_a2_mod = VK_NULL_HANDLE;     // Lazy Wave-A2 Mode-4 fallback when dynamic VRS/sample_locs activates at draw time
    VkPipeline fs_m4_a2_vars[64] = {};
    VkShaderModule fs_m4_a2_nobind_mod = VK_NULL_HANDLE;
    VkPipeline fs_m4_a2_nobind_vars[64] = {};
    VkPipeline fs_mode5_atest_pipe = VK_NULL_HANDLE; // SM_FS_MODE = 5 (Lazy Tile-SRAM Commutative Inline Alpha-Test for Shadows & G-Buffer)
    VkPipeline fs_nobind_pipe = VK_NULL_HANDLE;      // Fail-closed lazy direct-descriptor FS fallback (when bindless heap full / view-type mismatch)
    VkPipeline vs_nobind_pipe = VK_NULL_HANDLE;      // Fail-closed lazy direct-descriptor VS fallback
    bool       nobind_fallback_tried = false;
    std::vector<SmDynUboDesc> pipe_dyn_ubos_copy;    // retained for lazy direct-descriptor fallback when bindless_ok
    VkPipeline vsfs_quad_pipe = VK_NULL_HANDLE;    // v1.8 Lazy 1-Dispatch Fused VS+FS Quad Pipeline ((VkPipeline)1 = unfusible)
    uint8_t    vsfs_vb_count = 0;                  // 0..2 distinct vertex bindings used by vsfs_quad_pipe
    uint8_t    vsfs_vb_binds[2] = {0, 0};          // Vulkan VB binding indices (0..7)
    uint32_t   vsfs_vb_min_elem_bytes[2] = {0, 0}; // exact per-slot byte extent for OOB-safe BDA fetch
    uint32_t   vsfs_stride_vec4 = 2;               // compile-time SMEM vertex stride
    std::vector<uint32_t> vs_orig_spv;             // retained only until lazy vsfs_quad_pipe build/reject, then freed
    std::vector<uint32_t> fs_orig_spv;
    SmFsCompileHints fs_hints_copy;
    VkShaderModule fs_comp_mod = VK_NULL_HANDLE;   // Retained for zero-recompile SpecConst specialization
    SmSpecCopy fs_spec_copy;
    bool fs_uses_flat_or_primid = false;
    bool fs_fused_blend_ok = false;
    bool fs_fused_depth_ok = false;
    bool fs_mode5_atest_ok = false;
    SmVertexInputState vtx_input;
    uint32_t vtx_binding_strides[SM_MAX_VTX_BINDINGS] = {16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16};
    uint32_t vtx_inst_rate_mask = 0;
    uint32_t used_vb_mask = 0;

    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPolygonMode polygon_mode = VK_POLYGON_MODE_FILL;
    bool prim_restart = false;
    bool last_provoking_vertex = false;
    bool vs_writes_point_size = false;
    bool vs_writes_clip_dist = false;
    bool vs_writes_cull_dist = false;
    uint32_t vs_clip_count = 0;
    uint32_t vs_cull_count = 0;
    uint32_t vs_stage_clip_count = 0;
    uint32_t tcs_clip_count = 0;
    bool tes_writes_clip_dist = false;
    uint32_t tes_clip_count = 0;
    bool has_tess = false;
    bool has_tcs = false;
    uint32_t patch_control_points = 3;
    uint32_t tcs_out_cp = 3;
    uint32_t tcs_vert_stride_vec4 = 2;
    uint32_t tcs_patch_stride_vec4 = 4;
    uint32_t tes_domain = 0;      // 0=triangles, 1=quads, 2=isolines
    uint32_t tes_spacing = 0;     // 0=equal, 1=frac_even, 2=frac_odd
    uint32_t tes_ccw = 1;
    bool tes_domain_lower_left = false; // Vulkan default: VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT
    uint32_t tes_point_mode = 0;
    uint32_t tes_out_topo = 0;    // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t tes_out_stride_vec4 = 2;
    bool has_gs = false;
    bool gs_writes_prim_id = false;
    bool gs_writes_layer = false;
    bool gs_passthrough_layer = false;
    uint8_t gs_layer_in_loc = 0u;
    uint8_t gs_layer_in_comp = 0u;
    uint32_t gs_in_verts = 3;       // 1=points, 2=lines, 3=tris, 4=lines_adj, 6=tris_adj
    uint32_t gs_out_topo = 0;       // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t gs_invocations = 1;
    uint32_t gs_max_verts = 3;
    bool has_mesh = false;
    bool has_task = false;
    bool mesh_writes_prim_id = false;
    bool mesh_writes_layer = false;
    bool mesh_writes_vrs = false;
    uint32_t mesh_out_topo = 0;     // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t mesh_max_verts = 3;
    uint32_t mesh_max_prims = 1;
    uint32_t task_local_size[3] = {1, 1, 1};
    uint32_t mesh_local_size[3] = {1, 1, 1};
    uint32_t vs_out_stride_vec4 = SM_VERT_STRIDE_VEC4;
    uint32_t vert_stride_vec4 = SM_VERT_STRIDE_VEC4; // stride consumed by Bin & FS (GS out if has_gs, else VS out)
    bool has_xfb = false;
    uint32_t xfb_strides[4] = {0, 0, 0, 0};
    std::vector<SmXfbAttr> xfb_attrs;
    bool fs_uses_push_constants = true;
    bool fs_batched_push_ok = false;
    bool fs_batched_dyn_ubo_ok = false;
    uint32_t fs_dyn_ubo_set = 0;
    uint32_t fs_dyn_ubo_binding = 0;
    uint32_t fs_dyn_ubo_slot = 0;
    bool fs_bindless_ok = false;
    uint32_t fs_used_set_mask = 0xFFFFFFFFu;
    uint32_t fs_bindless_set_mask = 0u;
    std::vector<uint64_t> fs_used_bindings; // sorted ((set << 32) | binding) actually declared by FS SPIR-V
    bool fs_has_used_bindings = false;
    std::vector<SmBindlessSlot> fs_bindless_slots;
    bool vs_uses_push_constants = true;
    bool vs_batched_push_ok = false;
    bool vs_batched_dyn_ubo_ok = false;
    uint32_t vs_dyn_ubo_set = 0;
    uint32_t vs_dyn_ubo_binding = 0;
    uint32_t vs_dyn_ubo_slot = 0;
    uint32_t vs_used_set_mask = 0xFFFFFFFFu;
    bool vs_bindless_ok = false;
    bool vs_uses_bindless_heap = false;
    bool vs_reads_img = false;
    bool vs_has_side_effects = false;
    uint32_t vs_bindless_set_mask = 0u;      // bitmask of sets referenced by vs_bindless_slots (for MRU cache)
    uint32_t all_bindless_set_mask = 0u;     // precomputed union of fs/vs bindless slot sets (eliminates per-draw loop)
    std::vector<SmBindlessSlot> vs_bindless_slots;
    bool fs_has_discard = false;
    bool sample_shading = false; // VK sampleShadingEnable or SPIR-V SampleRateShading/Sample decoration
    bool fs_writes_depth = false;
    bool fs_has_discard_or_depth = false;
    SmShaderSemantics fs_sem{};
    bool is_null_fs_stencil = false;
    float line_width = 1.0f;
    VkLineRasterizationModeEXT line_rast_mode = VK_LINE_RASTERIZATION_MODE_DEFAULT_EXT;
    bool line_stipple_enable = false;
    uint32_t line_stipple_factor = 1u;
    uint16_t line_stipple_pattern = 0xFFFFu;
    VkCullModeFlags cull_mode = VK_CULL_MODE_NONE;
    VkFrontFace front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    bool depth_clamp = false;
    bool depth_clip  = true;
    bool rasterizer_discard = false;
    bool depth_bias_enable = false;
    float depth_bias_const = 0.0f;
    float depth_bias_clamp = 0.0f;
    float depth_bias_slope = 0.0f;
    bool depth_test = false;
    bool depth_write = false;
    VkCompareOp depth_op = VK_COMPARE_OP_LESS;
    bool depth_bounds_test = false;
    float min_depth_bounds = 0.0f;
    float max_depth_bounds = 1.0f;
    bool stencil_test = false;
    VkStencilOpState stencil_front{};
    VkStencilOpState stencil_back{};
    bool logic_op_enable = false;
    VkLogicOp logic_op = VK_LOGIC_OP_COPY;

    // Per-MRT blending & write-mask state (up to 8 independent RTs!)
    bool blend_enable[SM_MAX_MRT] = {false,false,false,false,false,false,false,false};
    VkBlendFactor src_color_blend[SM_MAX_MRT] = {
        VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA,
        VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA};
    VkBlendFactor dst_color_blend[SM_MAX_MRT] = {
        VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA};
    VkBlendOp color_blend_op[SM_MAX_MRT] = {
        VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD,
        VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD};
    VkBlendFactor src_alpha_blend[SM_MAX_MRT] = {
        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE,
        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE};
    VkBlendFactor dst_alpha_blend[SM_MAX_MRT] = {
        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO,
        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO};
    VkBlendOp alpha_blend_op[SM_MAX_MRT] = {
        VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD,
        VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD};
    uint32_t color_write_mask[SM_MAX_MRT] = {0xFu,0xFu,0xFu,0xFu,0xFu,0xFu,0xFu,0xFu};
    float blend_constants[4] = {0.f, 0.f, 0.f, 0.f};
    bool has_static_vp = false;
    VkViewport static_vp{};
    bool has_static_scissor = false;
    VkRect2D static_scissor{};
    uint32_t dyn_state_mask = 0; // bitmask of VkDynamicState entries declared by this pipeline
    uint32_t dyn_state_mask2 = 0; // extended dynamic states: b0=CWE, b1=DRECT, b2=DRECT_EN, b3=DRECT_MODE, b4=VTX_IN, b5=SAMPLE_LOCS, b6=VRS

    // Wave A1: Compute workgroup size + Core/EXT Raster & Dynamic Vertex Input state
    uint32_t comp_local_size[3] = {1u, 1u, 1u};
    VkSampleCountFlagBits rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
    bool alpha_to_one = false;
    VkDepthBiasRepresentationEXT depth_bias_repr = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    bool depth_bias_exact = false;
    bool color_write_enable[SM_MAX_MRT] = {true,true,true,true,true,true,true,true};
    bool discard_rect_enable = false;
    VkDiscardRectangleModeEXT discard_rect_mode = VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
    uint32_t discard_rect_count = 0;
    VkRect2D discard_rects[8] = {};
    bool has_dyn_vtx_input = false;
    std::vector<uint32_t> vs_dyn_orig_spv;
    struct SmDynVsEntry {
        VkPipeline pipe = VK_NULL_HANDLE;
        uint32_t used_vb_mask = 0;
        uint32_t inst_mask = 0;
        uint32_t strides[SM_MAX_VTX_BINDINGS] = {16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16};
    };
    std::unordered_map<uint64_t, SmDynVsEntry> dyn_vs_cache;

    // Wave A2: Conservative Raster, Sample Locations, VRS, Advanced Blend, Dynamic Rendering Local Read
    uint32_t cons_rast_mode = 0u; // 0=DISABLED, 1=OVERESTIMATE, 2=UNDERESTIMATE
    float    cons_over_extra = 0.0f;
    bool     sample_locs_en = false;
    VkSampleCountFlagBits sample_locs_per_px = VK_SAMPLE_COUNT_1_BIT;
    float    sample_locs[4][2] = {{0.5f,0.5f},{0.5f,0.5f},{0.5f,0.5f},{0.5f,0.5f}};
    bool     has_vrs_state = false;
    uint32_t vrs_w = 1u, vrs_h = 1u;
    VkFragmentShadingRateCombinerOpKHR vrs_comb[2] = {
        VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR};
    bool     vs_writes_prim_vrs = false;
    bool     has_adv_blend = false;
    bool     adv_src_premul = true;
    bool     adv_dst_premul = true;
    VkBlendOverlapEXT adv_overlap = VK_BLEND_OVERLAP_UNCORRELATED_EXT;
    bool     has_rend_att_locs = false;
    uint32_t rend_att_locs[SM_MAX_MRT] = {0,1,2,3,4,5,6,7};
    bool     has_rend_in_att_idxs = false;
    uint32_t rend_in_att_idxs[SM_MAX_MRT] = {0,1,2,3,4,5,6,7};

    // v1.2/v2.0 Thread-safe lazy & async background graphics pipeline compilation
    std::atomic<uint32_t> ref_cnt{1};
    std::atomic<bool> destroyed{false};
    std::atomic<uint8_t> async_enq_mask{0};
    std::atomic<bool> gfx_compiled{true};
    uint8_t bda_write_mode = 0; // 0=no BDA write, 1=push-constant-only BDA write, 2=general BDA write
    bool writes_storage_img = true; // Opt 26.2: static SPIR-V OpImageWrite / OpImageTexelPointer analysis
    std::mutex compile_mtx;
    std::unique_ptr<SmPendingGfxCompile> pending;
};

struct SmSurface {
    bool is_xcb = false;
    xcb_connection_t* xcb_conn = nullptr;
    xcb_window_t xcb_win = 0;
    Display* xlib_dpy = nullptr;
    Window xlib_win = 0;
};

struct SmSwapchain {
    SmDevice* dev = nullptr;
    SmSurface* surface = nullptr;
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D extent{800, 600};
    std::vector<SmImage*> images;
    uint32_t next_image = 0;
    VkCommandPool present_pools[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandBuffer present_cmds[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence present_fences[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    SmImage* pending_present_img[2] = {nullptr, nullptr};
    uint32_t present_ring_idx = 0;
    uint64_t present_frames = 0;
    // Zero-Copy Double-Buffered MIT-SHM XCB & Xlib presentation state (ping-pong hides Xvfb blit behind GPU!)
    bool shm_checked = false;
    bool use_shm = false;
    int shm_ids[2] = {-1, -1};
    xcb_shm_seg_t shm_segs[2] = {0, 0};
    uint8_t* shm_ptrs[2] = {nullptr, nullptr};
    size_t shm_bytes = 0;
    uint32_t shm_idx = 0;
    bool shm_in_flight = false;
    xcb_gcontext_t xcb_gc = 0;
    void* xlib_gc = nullptr;
    void* xlib_shm_imgs[2] = {nullptr, nullptr};
    void* xlib_shminfos[2] = {nullptr, nullptr};
    // Wave 2B-3F: Async WSI X11/XCB swizzle + MIT-SHM presenter thread (hides 1.8ms XShmPutImage off critical path!)
    std::thread             wsi_thread;
    std::mutex              wsi_mtx;
    std::condition_variable wsi_cv;
    bool                    wsi_thread_started = false;
    bool                    wsi_async_failed = false;
    bool                    wsi_stop = false;
    bool                    wsi_has_job = false;
    SmImage*                wsi_job_img = nullptr;
    SmImage*                wsi_busy_img = nullptr;
    uint32_t                wsi_job_w = 0;
    uint32_t                wsi_job_h = 0;
    bool                    wsi_job_swap = false;
};

