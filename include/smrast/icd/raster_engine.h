// raster_engine.h — SmRasterSlot and SmRasterEngine device-local raster resources
#pragma once

#include "smrast/icd/pipeline.h"
#include "smrast/icd/ubo_structs.h"
#include "smrast/icd/ring_allocator.h"
#include <shared_mutex>
#include <utility>
#include <vector>
static constexpr uint32_t SM_MAX_RASTER_SLOTS = 28u;

struct SmRasterSlot {
    VkBuffer clip_vert_buf = VK_NULL_HANDLE;   VkDeviceMemory clip_vert_mem = VK_NULL_HANDLE;   uint64_t clip_vert_bda = 0;
    VkBuffer tri_setup_buf = VK_NULL_HANDLE;   VkDeviceMemory tri_setup_mem = VK_NULL_HANDLE;   uint64_t tri_setup_bda = 0;
    uint64_t tri_setup_cu_ptr = 0; void* tri_setup_cu_ext = nullptr; VkDeviceSize tri_setup_mem_sz = 0;
    uint32_t cap_verts = 0;
    uint32_t cap_tris  = 0;

    VkBuffer tile_count_buf = VK_NULL_HANDLE;  VkDeviceMemory tile_count_mem = VK_NULL_HANDLE;  uint64_t tile_count_bda = 0;
    VkBuffer tile_bins_buf = VK_NULL_HANDLE;   VkDeviceMemory tile_bins_mem = VK_NULL_HANDLE;   uint64_t tile_bins_bda = 0;
    VkBuffer active_tiles_buf = VK_NULL_HANDLE; VkDeviceMemory active_tiles_mem = VK_NULL_HANDLE; uint64_t active_tiles_bda = 0;
    VkBuffer vis_buf = VK_NULL_HANDLE;         VkDeviceMemory vis_mem = VK_NULL_HANDLE;         uint64_t vis_bda = 0;
    uint64_t vis_cu_ptr = 0; void* vis_cu_ext = nullptr; VkDeviceSize vis_mem_sz = 0;
    uint64_t vis_cap_px = 0;
    VkBuffer ind_disp_buf = VK_NULL_HANDLE;    VkDeviceMemory ind_disp_mem = VK_NULL_HANDLE;    uint64_t ind_disp_bda = 0;
    uint64_t sync_bda = 0; // = ind_disp_bda + 64512ULL * 4ULL (per-slot isolated GPU sync area!)

    VkDescriptorSet direct_reset_ds = VK_NULL_HANDLE;
    VkDescriptorSet idx_scan_ds = VK_NULL_HANDLE;
    bool idx_scan_inited = false;
    bool vis_inited = false;

    uint32_t cur_w = 0, cur_h = 0;
    uint32_t tiles_x = 0, tiles_y = 0;
    uint32_t cap_active_tiles = 0;
    uint64_t cap_tile_bins = 0;
};

static inline uint32_t sm_slot_max_tris_per_tile(const SmRasterSlot& S, uint32_t tx, uint32_t ty) {
    uint64_t nt = (uint64_t)tx * (uint64_t)ty;
    if (nt == 0ULL || S.cap_tile_bins == 0ULL) return SM_MAX_TRIS_PER_TILE;
    uint64_t per_t = S.cap_tile_bins / nt;
    if (per_t < 1ULL) return 1u;
    if (per_t > 16384ULL) per_t = 16384ULL;
    return (uint32_t)per_t;
}

struct SmRasterEngine {
    VkDescriptorSetLayout clear_dsl = VK_NULL_HANDLE;
    VkPipelineLayout clear_pl = VK_NULL_HANDLE;
    VkPipeline clear_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout bin_dsl = VK_NULL_HANDLE;
    VkPipelineLayout bin_pl = VK_NULL_HANDLE;
    VkPipeline bin_pipe = VK_NULL_HANDLE;          // alias of bin_pipes[0] (legacy)
    VkPipeline bin_bda_pipe = VK_NULL_HANDLE;      // alias of bin_bda_pipes[0] (legacy BDA)
    VkPipeline bin_pipes[4] = {};                  // SM_BIN_MODE: 0=legacy, 1=mega_uni, 2=mega_het, 3=fused_quad
    VkPipeline bin_bda_pipes[4] = {};
    VkPipeline bin_st_pipes[3] = {};               // SMRAST_BIN_STRIPED: 0=legacy, 1=mega_uni, 2=mega_het
    VkPipeline bin_bda_st_pipes[3] = {};           // SMRAST_USE_BDA|SMRAST_BIN_STRIPED: 0=legacy, 1=mega_uni, 2=mega_het
    VkPipeline prim_bin_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout idx_scan_dsl = VK_NULL_HANDLE;
    VkPipelineLayout idx_scan_pl = VK_NULL_HANDLE;
    VkPipeline idx_scan_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout fine_dsl = VK_NULL_HANDLE;
    VkPipelineLayout fine_pl = VK_NULL_HANDLE;
    VkPipeline fine_pipe = VK_NULL_HANDLE;
    VkPipeline occ_fine_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout ind_prep_dsl = VK_NULL_HANDLE;
    VkPipelineLayout ind_prep_pl = VK_NULL_HANDLE;
    VkPipeline ind_prep_pipe = VK_NULL_HANDLE;
    VkPipelineLayout mdi_compact_pl = VK_NULL_HANDLE;
    VkPipeline mdi_compact_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout depth_only_dsl = VK_NULL_HANDLE;
    VkPipelineLayout depth_only_pl = VK_NULL_HANDLE;
    VkPipeline depth_only_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout blit_dsl = VK_NULL_HANDLE;
    VkPipelineLayout blit_pl = VK_NULL_HANDLE;
    VkPipeline blit_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout img_sync_dsl = VK_NULL_HANDLE;
    VkPipelineLayout img_sync_pl = VK_NULL_HANDLE;
    VkPipeline img_sync_2d_pipe = VK_NULL_HANDLE;
    VkPipeline img_sync_3d_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout hiz_update_dsl = VK_NULL_HANDLE;
    VkPipelineLayout hiz_update_pl = VK_NULL_HANDLE;
    VkPipeline hiz_update_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout xfb_dsl = VK_NULL_HANDLE;
    VkPipelineLayout xfb_pl = VK_NULL_HANDLE;
    VkPipeline xfb_pipe = VK_NULL_HANDLE;

    VkPipelineLayout null_fs_occ_pl = VK_NULL_HANDLE;
    VkPipeline null_fs_occ_pipe = VK_NULL_HANDLE;

    VkPipelineLayout qadd_pl = VK_NULL_HANDLE;
    VkPipeline qadd_pipe = VK_NULL_HANDLE;
    VkPipelineLayout mesh_prep_pl = VK_NULL_HANDLE;
    VkPipeline mesh_prep_pipe = VK_NULL_HANDLE;
    VkPipelineLayout clear_bda_pl = VK_NULL_HANDLE;
    VkPipeline clear_bda_pipe = VK_NULL_HANDLE;
    VkPipelineLayout bda_copy_pl = VK_NULL_HANDLE;
    VkPipeline bda_copy_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout vs_int_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout vs_int_db_dsl = VK_NULL_HANDLE, gs_int_db_dsl = VK_NULL_HANDLE, fs_int_db_dsl = VK_NULL_HANDLE;
    VkDeviceSize vs_int_db_size = 0, gs_int_db_size = 0, fs_int_db_size = 0;
    VkDeviceSize vs_int_db_offs[18] = {};
    VkDeviceSize gs_int_db_offs[5] = {};
    VkDeviceSize fs_int_db_offs[21] = {};
    VkBuffer db_ring_buf = VK_NULL_HANDLE;
    VkDeviceMemory db_ring_mem = VK_NULL_HANDLE;
    uint8_t* db_ring_map = nullptr;
    uint64_t db_ring_bda = 0;
    VkDeviceSize db_ring_size = 0;
    std::atomic<uint64_t> db_ring_cursor{0};
    VkDescriptorSetLayout gs_int_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout fs_int_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_dsl = VK_NULL_HANDLE;
    VkDescriptorPool      bindless_pool = VK_NULL_HANDLE;
    VkDescriptorSet       bindless_ds = VK_NULL_HANDLE;
    bool                  has_bindless = false;
    bool                  has_bindless_tbuf = false;
    uint32_t              bl_max_tbuf = SM_BINDLESS_MAX_TBUF;
    VkImage               dummy_tex_img = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_tex_mem = VK_NULL_HANDLE;
    VkImageView           dummy_tex_view = VK_NULL_HANDLE;
    VkImage               dummy_storage_img = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_storage_mem = VK_NULL_HANDLE;
    VkImageView           dummy_storage_view = VK_NULL_HANDLE;
    VkImage               dummy_img3d = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_img3d_mem = VK_NULL_HANDLE;
    VkImageView           dummy_img3d_view = VK_NULL_HANDLE;
    VkImage               dummy_cube = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_cube_mem = VK_NULL_HANDLE;
    VkImageView           dummy_cube_view = VK_NULL_HANDLE;
    VkImageView           dummy_cubearr_view = VK_NULL_HANDLE;
    VkImageView           dummy_img2darr_view = VK_NULL_HANDLE;
    VkImage               dummy_uimg2d = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_uimg2d_mem = VK_NULL_HANDLE;
    VkImageView           dummy_uimg2d_view = VK_NULL_HANDLE;
    VkImage               dummy_uimg3d = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_uimg3d_mem = VK_NULL_HANDLE;
    VkImageView           dummy_uimg3d_view = VK_NULL_HANDLE;
    VkSampler             dummy_sampler = VK_NULL_HANDLE;
    VkBufferView          dummy_tbuf[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    uint64_t              dummy_buf_bda = 0;
    VkBuffer              bindless_mat_buf = VK_NULL_HANDLE;
    uint64_t              bindless_mat_bda = 0;
    VkDeviceMemory        bindless_mat_mem = VK_NULL_HANDLE;
    SmBindlessMatEntry*   bindless_mat_ptr = nullptr;
    VkBuffer              mega_meta_buf = VK_NULL_HANDLE;
    VkDeviceMemory        mega_meta_mem = VK_NULL_HANDLE;
    SmMegaDrawMeta*       mega_meta_ptr = nullptr;
    uint64_t              mega_meta_bda = 0;
    VkBuffer              mega_idx_buf = VK_NULL_HANDLE;
    VkDeviceMemory        mega_idx_mem = VK_NULL_HANDLE;
    SmMegaIdxMeta*        mega_idx_ptr = nullptr;
    uint64_t              mega_idx_bda = 0;
    VkBuffer              mega_ind_bda_buf = VK_NULL_HANDLE;
    VkDeviceMemory        mega_ind_bda_mem = VK_NULL_HANDLE;
    uint64_t*             mega_ind_bda_ptr = nullptr; // 2x u64/draw: {ind_buf_bda, cnt_buf_bda}
    uint64_t              mega_ind_bda_bda = 0;
    smrast::icd::MonotonicRing mega_meta_ring;
    std::atomic<uint32_t> mdi_gen_cursor{1};
    std::unordered_map<uint64_t, uint32_t> bl_tex_map;  // hash(view, samp, lay) -> slot 1..SM_BINDLESS_MAX_TEX-1
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_tex_view_keys;
    std::unordered_map<VkSampler, std::vector<uint64_t>>   bl_tex_samp_keys;
    std::unordered_map<uint64_t, uint32_t> bl_img_map;  // hash(view, lay) -> slot 1..SM_BINDLESS_MAX_IMG-1
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_img_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_img3d_map; // hash(view, lay) -> slot 1..SM_BINDLESS_MAX_IMG3D-1
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_img3d_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_cube_map;  // hash(view, lay) -> slot 1..SM_BINDLESS_MAX_CUBE-1
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_cube_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_cubearr_map; // hash(view, lay) -> slot 1..SM_BINDLESS_MAX_CUBEARR-1
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_cubearr_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_uimg3d_map;
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_uimg3d_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_uimg2d_map;
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_uimg2d_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_img2darr_map;
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_img2darr_view_keys;
    std::unordered_map<VkSampler, uint32_t>   bl_samp_map;
    std::unordered_map<VkBufferView, uint32_t> bl_tbuf_map[3]; // [0=float,1=uint,2=sint] -> slot 1..SM_BINDLESS_MAX_TBUF-1
    uint32_t bl_tex_next = 1, bl_img_next = 1, bl_img3d_next = 1, bl_cube_next = 1, bl_cubearr_next = 1, bl_samp_next = 1;
    uint32_t bl_uimg3d_next = 1, bl_uimg2d_next = 1, bl_img2darr_next = 1;
    uint32_t bl_tbuf_next[3] = {1, 1, 1};
    // FIFO quarantine freelists for destroyed bindless slots (prevents permanent heap exhaustion on transient views!)
    std::deque<uint32_t> bl_tex_free, bl_img_free, bl_img3d_free, bl_cube_free, bl_cubearr_free, bl_samp_free;
    std::deque<uint32_t> bl_uimg3d_free, bl_uimg2d_free, bl_img2darr_free;
    std::deque<uint32_t> bl_tbuf_free[3];

    // v2.0 Indirect-First Self-Contained Multi-Slot Scratch Ring (enables cross-cascade / cross-pass concurrency!)
    SmRasterSlot slots[SM_MAX_RASTER_SLOTS];
    uint32_t num_slots = 1u;
    std::atomic<uint32_t> slot_cursor{0};
    inline SmRasterSlot& slot(uint32_t idx) { return slots[(idx < num_slots) ? idx : 0u]; }
    inline const SmRasterSlot& slot(uint32_t idx) const { return slots[(idx < num_slots) ? idx : 0u]; }

    VkBuffer gs_vert_buf = VK_NULL_HANDLE;     VkDeviceMemory gs_vert_mem = VK_NULL_HANDLE;     uint64_t gs_vert_bda = 0;
    VkBuffer tess_patch_buf = VK_NULL_HANDLE;  VkDeviceMemory tess_patch_mem = VK_NULL_HANDLE;
    VkBuffer mesh_task_buf = VK_NULL_HANDLE;   VkDeviceMemory mesh_task_mem = VK_NULL_HANDLE;   uint64_t mesh_task_bda = 0;
    uint32_t cap_gs_verts = 0;
    uint32_t cap_tess_patch_vec4 = 0;
    uint32_t cap_mesh_tasks = 0;

    VkBuffer idx_cache_buf = VK_NULL_HANDLE;   VkDeviceMemory idx_cache_mem = VK_NULL_HANDLE;   uint64_t idx_cache_bda = 0;
    static constexpr uint32_t IDX_SNAP_SLOTS = 16384u; // 16384 * 64 * 4B = 4 MB immutable per-buffer chunk-gen snapshots
    VkBuffer idx_snap_buf = VK_NULL_HANDLE;    VkDeviceMemory idx_snap_mem = VK_NULL_HANDLE;    uint32_t* idx_snap_ptr = nullptr; uint64_t idx_snap_bda = 0;
    std::atomic<uint32_t> idx_snap_cursor{1};
    static constexpr uint32_t MAX_COPY_DESCS = 262144u; // 262144 * 24B = 6 MB ring of VkBufferCopy descriptors for batched BDA copy
    VkBuffer copy_desc_buf = VK_NULL_HANDLE;   VkDeviceMemory copy_desc_mem = VK_NULL_HANDLE;   VkBufferCopy* copy_desc_ptr = nullptr; uint64_t copy_desc_bda = 0;
    smrast::icd::MonotonicRing copy_desc_ring;
    VkBuffer dummy_buf = VK_NULL_HANDLE;       VkDeviceMemory dummy_mem = VK_NULL_HANDLE;
    VkBuffer cubemap_face_buf[6] = {};         VkDeviceMemory cubemap_face_mem[6] = {};         uint64_t cubemap_face_bda[6] = {};
    VkBuffer layered_stack_buf[SM_MAX_MRT] = {}; VkDeviceMemory layered_stack_mem[SM_MAX_MRT] = {};
    uint64_t layered_stack_bda[SM_MAX_MRT] = {}; VkDeviceSize layered_stack_cap[SM_MAX_MRT] = {};

    static constexpr uint32_t MAX_DRAWS_IN_FLIGHT = 262144;
    static constexpr uint32_t MAX_DS_RING         = 32768;
    static constexpr uint32_t MAX_IND_SLOTS       = 32768;
    static constexpr uint32_t MAX_AUX_SLOTS       = 8192;
    VkBuffer vs_ubo_buf = VK_NULL_HANDLE;      VkDeviceMemory vs_ubo_mem = VK_NULL_HANDLE; void* vs_ubo_ptr = nullptr; uint64_t vs_ubo_bda = 0;
    VkBuffer gs_ubo_buf = VK_NULL_HANDLE;      VkDeviceMemory gs_ubo_mem = VK_NULL_HANDLE; void* gs_ubo_ptr = nullptr;
    VkBuffer tess_ubo_buf = VK_NULL_HANDLE;    VkDeviceMemory tess_ubo_mem = VK_NULL_HANDLE; void* tess_ubo_ptr = nullptr;
    VkBuffer fs_ubo_buf = VK_NULL_HANDLE;      VkDeviceMemory fs_ubo_mem = VK_NULL_HANDLE; void* fs_ubo_ptr = nullptr;
    VkBuffer clr_ubo_buf = VK_NULL_HANDLE;     VkDeviceMemory clr_ubo_mem = VK_NULL_HANDLE; void* clr_ubo_ptr = nullptr;
    VkBuffer batch_push_buf = VK_NULL_HANDLE;  VkDeviceMemory batch_push_mem = VK_NULL_HANDLE; void* batch_push_ptr = nullptr; uint64_t batch_push_bda = 0;
    VkBuffer batch_dyn_off_buf = VK_NULL_HANDLE; VkDeviceMemory batch_dyn_off_mem = VK_NULL_HANDLE; uint32_t* batch_dyn_off_ptr = nullptr; uint64_t batch_dyn_off_bda = 0;
    VkBuffer xfb_state_buf = VK_NULL_HANDLE;   VkDeviceMemory xfb_state_mem = VK_NULL_HANDLE;
    VkBuffer xfb_meta_buf = VK_NULL_HANDLE;    VkDeviceMemory xfb_meta_mem = VK_NULL_HANDLE; void* xfb_meta_ptr = nullptr;
    smrast::icd::MonotonicRing batch_meta_ring;
    smrast::icd::MonotonicRing xfb_meta_ring;

    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> clear_ds;
    std::vector<VkDescriptorSet> bin_ds;
    std::vector<VkDescriptorSet> fine_ds;
    std::vector<VkDescriptorSet> ind_prep_ds;
    std::vector<VkDescriptorSet> depth_only_ds;
    std::vector<VkDescriptorSet> blit_ds;
    std::vector<VkDescriptorSet> img_sync_ds;
    std::vector<VkDescriptorSet> hiz_update_ds;
    std::vector<VkDescriptorSet> xfb_ds;
    std::vector<VkDescriptorSet> vs_int_ds;
    std::vector<VkDescriptorSet> gs_int_ds;
    std::vector<VkDescriptorSet> fs_int_ds;
    smrast::icd::MonotonicRing draw_ring;
    smrast::icd::RingRetirementTracker ring_retire;
    uint32_t ind_cursor = 0;
    uint32_t clear_cursor = 0;
    uint32_t blit_cursor = 0;
    uint32_t img_sync_cursor = 0;
    uint32_t xfb_ds_cursor = 0;
    uint32_t vs_ds_cursor = 0, gs_ds_cursor = 0, fs_ds_cursor = 0, bin_ds_cursor = 0, fine_ds_cursor = 0, dep_ds_cursor = 0, hiz_ds_cursor = 0;
    std::atomic<uint64_t> ds_cache_gen{1};
    std::shared_mutex ds_pool_mtx;
    std::unordered_map<uint64_t, VkDescriptorSet> vs_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> gs_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> fs_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> bin_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> fine_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> dep_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> hiz_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> ind_prep_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> img_sync_ds_cache;

    VkBuffer blit_scratch_buf = VK_NULL_HANDLE;
    VkDeviceMemory blit_scratch_mem = VK_NULL_HANDLE;
    VkDeviceSize blit_scratch_sz = 0;

    std::vector<std::pair<VkBuffer, VkDeviceMemory>> retired_bufs;
};


inline uint32_t sm_bin_stripe_y(const SmRasterEngine& R, const SmRasterSlot& S, bool use_bda,
                                uint32_t total_tris, uint32_t tx, uint32_t ty,
                                uint32_t flags, uint32_t flags2, uint32_t extra_v_base, uint32_t extra_t_base) {
    if (total_tris == 0u || total_tris > 512u) return 1u;
    if ((flags & (65536u | 131072u)) != 0u) return 1u;           // exclude small_coop / fused_quad
    if ((flags2 & (8u | 33554432u)) != 0u) return 1u;            // exclude user clip_dist / cluster
    const uint32_t mode = (flags2 & 32768u) ? ((flags2 & 65536u) ? 1u : 2u) : 0u;
    if (mode >= 3u) return 1u;
    const VkPipeline stp = use_bda ? R.bin_bda_st_pipes[mode] : R.bin_st_pipes[mode];
    if (stp == VK_NULL_HANDLE) return 1u;
    if ((uint64_t)extra_v_base + (uint64_t)total_tris * 32u > (uint64_t)S.cap_verts) return 1u;
    if ((uint64_t)extra_t_base + (uint64_t)total_tris * 16u > (uint64_t)S.cap_tris) return 1u;
    if ((flags2 & 8192u) != 0u && (uint64_t)extra_t_base + (uint64_t)total_tris * 16u > 0x00FFFFFFu) return 1u;
    const uint64_t ntiles = (uint64_t)tx * (uint64_t)ty;
    if (ntiles < 1024u) return 1u;
    const uint32_t sy = (uint32_t)((ntiles + 255u) / 256u);
    return sy > 32u ? 32u : sy;
}

// GPU-driven indirect striped Mega-Bin eligibility & capacity packing:
// Returns 0xFFFFFFFFu if ineligible; otherwise ((max_t << 8) | stripe_y) where stripe_y in [2..32]
// and max_t in [1..min(max_tris_cap, 4096)] fits safely within slot extra vert/tri capacities.
inline uint32_t sm_bin_ind_stripe_cfg(const SmRasterEngine& R, const SmRasterSlot& S, bool use_bda,
                                      uint32_t tx, uint32_t ty,
                                      uint32_t flags, uint32_t flags2,
                                      uint32_t extra_v_base, uint32_t extra_t_base,
                                      uint32_t max_tris_cap = 512u) {
    if ((flags & (65536u | 131072u)) != 0u) return 0xFFFFFFFFu;       // exclude small_coop / fused_quad
    if ((flags2 & (8u | 33554432u)) != 0u) return 0xFFFFFFFFu;        // exclude user clip_dist / cluster
    const uint32_t mode = (flags2 & 32768u) ? ((flags2 & 65536u) ? 1u : 2u) : 0u;
    if (mode >= 3u) return 0xFFFFFFFFu;
    const VkPipeline stp = use_bda ? R.bin_bda_st_pipes[mode] : R.bin_st_pipes[mode];
    if (stp == VK_NULL_HANDLE) return 0xFFFFFFFFu;
    const uint64_t ntiles = (uint64_t)tx * (uint64_t)ty;
    if (ntiles < 1024u) return 0xFFFFFFFFu;
    uint32_t sy = (uint32_t)((ntiles + 255u) / 256u);
    if (sy > 32u) sy = 32u;
    if (sy <= 1u) return 0xFFFFFFFFu;
    if ((uint64_t)extra_v_base >= (uint64_t)S.cap_verts) return 0xFFFFFFFFu;
    if ((uint64_t)extra_t_base >= (uint64_t)S.cap_tris) return 0xFFFFFFFFu;
    uint64_t max_t_v = ((uint64_t)S.cap_verts - (uint64_t)extra_v_base) / 32ULL;
    uint64_t max_t_t = ((uint64_t)S.cap_tris  - (uint64_t)extra_t_base) / 16ULL;
    uint64_t max_t = (max_t_v < max_t_t) ? max_t_v : max_t_t;
    if ((flags2 & 8192u) != 0u) {
        if ((uint64_t)extra_t_base >= 0x00FFFFFFULL) return 0xFFFFFFFFu;
        uint64_t max_t_mp = (0x00FFFFFFULL - (uint64_t)extra_t_base) / 16ULL;
        if (max_t_mp < max_t) max_t = max_t_mp;
    }
    const uint64_t hard_cap = (max_tris_cap < 4096u) ? (uint64_t)max_tris_cap : 4096ULL;
    if (max_t > hard_cap) max_t = hard_cap;
    if (max_t == 0ULL) return 0xFFFFFFFFu;
    return (((uint32_t)max_t) << 8u) | (sy & 0xFFu);
}

inline VkPipeline sm_select_bin_pipe(const SmRasterEngine& R, bool use_bda, uint32_t flags, uint32_t flags2, bool striped = false) {
    const uint32_t mode = (flags2 & 32768u) ? ((flags2 & 65536u) ? 1u : 2u) : ((flags & 131072u) ? 3u : 0u);
    if (striped && mode < 3u) {
        VkPipeline sp = use_bda ? R.bin_bda_st_pipes[mode] : R.bin_st_pipes[mode];
        if (sp != VK_NULL_HANDLE) return sp;
    }
    VkPipeline p = (use_bda && R.bin_bda_pipes[mode]) ? R.bin_bda_pipes[mode] : R.bin_pipes[mode];
    return p ? p : (use_bda && R.bin_bda_pipe ? R.bin_bda_pipe : R.bin_pipe);
}
