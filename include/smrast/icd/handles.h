// handles.h — Core ICD object wrapper structs (instance, device, buffers, images, renderpass)
#pragma once

#include "smrast/icd/backend_fns.h"
#include "smrast_caps.h"
#include "smrast_hopper_ptx.h"
#include <atomic>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
struct SmInstance {
    VK_LOADER_DATA loader_data;
    void* backend_dl = nullptr;
    BackendInstFns fn;
    VkInstance real_inst = VK_NULL_HANDLE;
    std::vector<SmPhysicalDevice*> phys_devs;
};

struct SmPhysicalDevice {
    VK_LOADER_DATA loader_data;
    SmInstance* inst = nullptr;
    VkPhysicalDevice real_pd = VK_NULL_HANDLE;
    uint32_t backend_compute_qf = 2;
    uint32_t backend_compute_qcount = 1;
    bool backend_has_sparse = false;
    SmDeviceCapabilities caps{};
    SmBackendProfile profile{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
};

struct SmShaderModule {
    VkShaderModule real_mod = VK_NULL_HANDLE;
    std::vector<uint32_t> spirv;
    uint8_t bda_write_mode = 0; // 0=no BDA write, 1=push-constant-only BDA write, 2=general BDA write
    bool writes_storage_img = true; // Opt 26.2: static SPIR-V OpImageWrite / OpImageTexelPointer analysis
};

struct SmDescriptorUpdateTemplate {
    VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
    std::vector<VkDescriptorUpdateTemplateEntry> entries;
};

struct SmBuffer {
    VkBuffer real_buf = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkBufferUsageFlags usage = 0;
    uint64_t bda_addr = 0;
    VkBufferUsageFlags app_usage = 0;
    uint64_t res_id = 0;
    VkDeviceMemory bound_mem = VK_NULL_HANDLE;
    VkDeviceSize bound_off = 0;
    std::vector<VkBufferView> live_bviews; // protected by dev->mtx; O(1) cleanup on DestroyBuffer
    std::atomic<uint32_t> idx_cache_gen{0};
    std::atomic<bool> idx_cache_eligible{false};
    std::atomic<bool> app_bda_queried{false};
    // Wave 3B-4 / 3H-1: 64-chunk range-based invalidation + immutable GPU snapshot ring for indirect draws
    uint32_t idx_chunk_shift = 12u;
    std::atomic<uint64_t> idx_chunk_disabled_mask{0ULL};
    std::atomic<uint32_t> idx_chunk_gen[64] = {};
    std::atomic<uint32_t> idx_snap_slot{0};
    std::atomic_flag idx_snap_lock = ATOMIC_FLAG_INIT;
};

struct SmImage {
    VkImage real_img = VK_NULL_HANDLE;
    VkImageType image_type = VK_IMAGE_TYPE_2D;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent3D extent{1, 1, 1};
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    VkImageUsageFlags usage = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t msaa_scale = 1; // 2 for 2x/4x MSAA spatially packed as (2W x 2H)
    bool is_swapchain = false;
    bool is_depth = false;
    bool has_stencil = false;
    bool orig_pref_ded = false;
    bool orig_req_ded = false;
    VkMemoryRequirements orig_mr{};
    bool a8_emulated = false;
    bool attach_dirty = false;
    int32_t attach_mip = -1;
    int32_t attach_layer = -1;
    bool stencil_dirty = false;
    int32_t stencil_mip = -1;
    int32_t stencil_layer = -1;
    // v1.3 Zero-copy dedicated linear-aliased color G-Buffer & transient residency tracking
    bool linear_aliased = false;
    bool stencil_linear_aliased = false;
    bool stencil_layout_inited = false;
    bool direct_storage_ok = false;
    bool compute_sync_ok = false;
    bool is_aliased = false;
    bool has_mem_alias_overlap = false; // true ONLY when another live image overlaps [bound_off, bound_off+bound_size) on bound_mem
    VkDeviceMemory bound_mem = VK_NULL_HANDLE;
    VkDeviceSize bound_off = 0;
    VkDeviceSize bound_size = 0;
    bool ever_bound_in_ds = false;
    bool real_layout_inited = false;
    bool real_img_dirty_external = true;
    uint32_t row_stride_px = 0;
    VkDeviceSize row_pitch_bytes = 0;
    std::unordered_map<uint64_t, VkImageView> direct_img_views; // key=(fmt<<32)|(mip<<16)|layer -> cached 2D storage view
    VkBuffer attach_buf = VK_NULL_HANDLE;
    VkDeviceMemory attach_mem = VK_NULL_HANDLE;
    uint64_t attach_bda = 0;
    uint64_t attach_cu_ptr = 0;
    void*    attach_cu_ext = nullptr;
    VkBuffer hiz_buf = VK_NULL_HANDLE;
    VkDeviceMemory hiz_mem = VK_NULL_HANDLE;
    uint64_t hiz_bda = 0;
    uint64_t hiz_cu_ptr = 0;
    void*    hiz_cu_ext = nullptr;
    bool hiz_valid = false;
    bool hiz_has_occluders = false;
    uint32_t hiz_tx = 0, hiz_ty = 0;
    VkBuffer stencil_buf = VK_NULL_HANDLE;
    VkDeviceMemory stencil_mem = VK_NULL_HANDLE;
    uint64_t stencil_bda = 0;
    VkImage real_stencil_img = VK_NULL_HANDLE;
    VkDeviceMemory real_stencil_mem = VK_NULL_HANDLE;
    VkDeviceMemory real_img_mem = VK_NULL_HANDLE; // owned memory for swapchain/linear-aliased real_img
    uint64_t alias_priv_tracked_sz = 0; // non-zero when accounted in dev->alias_priv_bytes
    VkBuffer host_buf = VK_NULL_HANDLE;
    VkDeviceMemory host_mem = VK_NULL_HANDLE;
    void* host_ptr = nullptr;
    std::unordered_set<void*> ref_ds_metas; // reverse index of SmDevice::SmDsMeta* referencing this image (guarded by dev->mtx)
};

struct SmImageView {
    VkImageView real_view = VK_NULL_HANDLE;
    SmImage* image = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t base_mip = 0;
    uint32_t level_count = 1;
    uint32_t base_layer = 0;
    uint32_t layer_count = 1;
    bool is_stencil_view = false;
    uint32_t slice_offset = 0;
    uint32_t slice_count = 1;
    VkComponentMapping components{};
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    uint64_t res_id = 0;
    // v2.0 Step 4.2: Lock-free bindless 2D SAMPLED_IMAGE slot cache (eliminates per-descriptor dev->mtx locks in UpdateDescriptorSets!)
    std::atomic<uint32_t> bl_img_slot{0};
    std::atomic<uint32_t> bl_img_lay{0xFFFFFFFFu};
    std::atomic<uint32_t> bl_tex_slot{0};
    std::atomic<uint32_t> bl_tex_lay{0xFFFFFFFFu};
    std::atomic<uint64_t> bl_tex_samp{0};
    std::atomic<uint32_t> bl_tex_sgen{0};
};

struct SmSubpassDesc {
    int color_attach_idxs[SM_MAX_MRT] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int resolve_attach_idxs[SM_MAX_MRT] = {-1,-1,-1,-1,-1,-1,-1,-1};
    uint32_t color_attach_count = 0;
    int depth_attach_idx = -1;
    std::vector<int> input_attach_idxs;
    uint32_t view_mask = 0;
    int vrs_attach_idx = -1;
    uint32_t vrs_texel_w = 16u;
    uint32_t vrs_texel_h = 16u;
};

struct SmRenderPass {
    std::vector<VkAttachmentDescription> attachments;
    std::vector<SmSubpassDesc> subpasses;
    int color_attach_idxs[SM_MAX_MRT] = {-1,-1,-1,-1,-1,-1,-1,-1};
    uint32_t color_attach_count = 0;
    int depth_attach_idx = -1;
};

struct SmFramebuffer {
    SmRenderPass* rp = nullptr;
    std::vector<SmImageView*> attachments;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layers = 1;
};

struct SmDynUboDesc {
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t dyn_slot = 0;
};

// v1.3 Cross-Material Bindless Resource Slot (promoted from per-material DescriptorSets / PushDescriptors!)
static constexpr uint32_t SM_BINDLESS_MAX_TEX    = 65536;
static constexpr uint32_t SM_BINDLESS_MAX_IMG    = 65536;
static constexpr uint32_t SM_BINDLESS_MAX_SAMP   = 4096;
static constexpr uint32_t SM_BINDLESS_MAX_IMG3D    = 2048;
static constexpr uint32_t SM_BINDLESS_MAX_CUBE     = 2048;
static constexpr uint32_t SM_BINDLESS_MAX_CUBEARR  = 1024;
static constexpr uint32_t SM_BINDLESS_MAX_UIMG3D   = 1024;
static constexpr uint32_t SM_BINDLESS_MAX_UIMG2D   = 2048;
static constexpr uint32_t SM_BINDLESS_MAX_IMG2DARR = 2048;
static constexpr uint32_t SM_BINDLESS_MAX_TBUF   = 131072; // dynamically clamped to device maxPerStageDescriptorUpdateAfterBindSampledImages!
static constexpr uint32_t SM_BINDLESS_MAX_RES    = 16;   // up to 16 texture/sampler slots per FS
static constexpr uint32_t SM_BINDLESS_MAX_UBOS   = 8;    // up to 8 BDA UBO pointers per FS (fits exact 128B!)
static constexpr uint32_t SM_MEGA_MAX_DRAWS      = 2048; // 12-bit draw_id (0..4095)
static constexpr uint32_t SM_PERSISTENT_WGS      = 156;  // 78 H20 SMs x 2 resident 256-thread WGs/SM (preemption-friendly!)

// Fixed word indices in ind_disp_buf (256 KB = 65536 uint32 words)
static constexpr uint32_t SM_DC_OVF_FS_HDR_BASE  = 4184u; // 4 surviving-hit FS headers (ovf round 1..4): 4184, 4188, 4192, 4196
static constexpr uint32_t SM_DC_PEEL_HDR_BASE    = 4200u; // 5 peel headers (iter 1..5): 4200, 4204, 4208, 4212, 4216
static constexpr uint32_t SM_DC_WS_BASE          = 4224u; // 32-word block zeroed per batch
static constexpr uint32_t SM_DC_WS_FINE_0        = 4224u;
static constexpr uint32_t SM_DC_WS_FS_0          = 4225u;
static constexpr uint32_t SM_DC_WS_HIZ           = 4226u;
static constexpr uint32_t SM_DC_WS_MEGA_BIN      = 4227u;
static constexpr uint32_t SM_DC_WS_MEGA_VS       = 4228u;
static constexpr uint32_t SM_DC_MEGA_TOTAL_TRIS  = 4229u;
static constexpr uint32_t SM_DC_MEGA_TOTAL_VERTS = 4230u;
static constexpr uint32_t SM_DC_WS_PEEL_CLEAN    = 4231u;
static constexpr uint32_t SM_DC_WS_PEEL_FINE     = 4232u; // +0..5
static constexpr uint32_t SM_DC_WS_PEEL_FS       = 4238u; // +0..5
static constexpr uint32_t SM_DC_MEGA_BIN_IND     = 4244u; // 4 words (capped persistent Mega-Bin indirect!)
static constexpr uint32_t SM_DC_MEGA_VS_IND      = 4248u; // 4 words (capped persistent Mega-VS indirect!)
static constexpr uint32_t SM_DC_PERS_TILE_IND    = 4252u; // 4 words (min(active_tiles, 156) capped persistent tile indirect!)
static constexpr uint32_t SM_DC_WS_MEGA_VS_BASE  = 4256u; // up to 512 independent VS run cursors (4256..4767)
static constexpr uint32_t SM_DC_WS_MEGA_VS_MAX   = 512u;
static constexpr uint32_t SM_DC_MEGA_BIN_STR_IND = 4768u; // 4 words (4768..4771): GPU-driven striped Mega-Bin indirect!
// v1.5 GPU-Driven Indexed VS Vertex Reuse scratch & indirect words (4800..4831)
static constexpr uint32_t SM_DC_IDX_MIN          = 4800u; // init 0xFFFFFFFFu once; self-reset by last WG
static constexpr uint32_t SM_DC_IDX_MAX          = 4801u; // init 0; self-reset by last WG
static constexpr uint32_t SM_DC_IDX_DONE         = 4802u; // init 0; self-reset by last WG
static constexpr uint32_t SM_DC_IDX_ACTIVE       = 4803u; // 1 = single-draw indexed VS reuse active
static constexpr uint32_t SM_DC_IDX_VS_IND       = 4804u; // 4 words (4804..4807): single-draw indirect VS dispatch
static constexpr uint32_t SM_DC_IDX_LO           = 4808u; // single-draw min_idx
static constexpr uint32_t SM_DC_IDX_SPAN         = 4809u; // single-draw span (= new verts_per_instance)
static constexpr uint32_t SM_DC_IDX_FIRST        = 4810u; // single-draw first_index
static constexpr uint32_t SM_DC_IDX_TYPE         = 4811u; // single-draw [0..1]=idx_type, [8]=prim_restart
static constexpr uint32_t SM_DC_IDX_BDA_LO       = 4812u; // single-draw base index buffer BDA lo
static constexpr uint32_t SM_DC_IDX_BDA_HI       = 4813u; // single-draw base index buffer BDA hi
static constexpr uint32_t SM_DC_MEGA_IDX_BDA_LO  = 4814u; // fixed BDA lo of R.mega_idx_buf (init once)
static constexpr uint32_t SM_DC_MEGA_IDX_BDA_HI  = 4815u; // fixed BDA hi of R.mega_idx_buf (init once)
static constexpr uint32_t SM_DC_IDX_MEGA_DONE    = 4816u; // init 0; self-reset by Mode 1 last WG
static constexpr uint32_t SM_DC_IDX_BYTE_OFF     = 4817u; // single-draw idx_buf_offset
static constexpr uint32_t SM_DC_OVF_FS_HDR_EXT   = 4832u; // 4 extra surviving-hit FS headers (ovf round 5..8): 4832, 4836, 4840, 4844
static constexpr uint32_t SM_DC_PEEL_HDR_EXT     = 4848u; // 4 extra peel headers (ovf round 5..8): 4848, 4852, 4856, 4860
static constexpr uint32_t SM_DC_M4_YSLICE_DONE   = 4864u; // 32 atomic self-clearing tile completion counters for Mode 4 Y-slice depth-only draws (4864..4895)
static constexpr uint32_t SM_DC_MDI_SCAN         = 4896u; // 8 CTAs x 4 words (4896..4927) generation-tagged decoupled lookback for multi-CTA smrast_mdi_compact.comp
// v1.5 / v2.0 Per-Layer Nanite Multi-FS indirect dispatch headers (128 materials!)
//   Layer 0: 5120..5631 (128 * 4 words), d2m: 5632..6143 (512 words = 2048 draws * 1B),
//   Layers 1..5: 6144..8703 (5 * 512 words) — well inside 65536-word ind_disp_buf.
static constexpr uint32_t SM_NANITE_MAX_MATS     = 128u;
static constexpr uint32_t SM_DC_NANITE_LAY_BASE  = 6144u;
static constexpr uint32_t SM_DC_NANITE_LAY_STRIDE = 512u;
static constexpr uint32_t SM_DC_NANITE_OVF_BASE  = 8704u; // up to 8 ovf rounds x 6 layers x 128 mats x 4 words = 24576 words (8704..33279)
static constexpr uint32_t SM_DC_NANITE_OVF_RSTRIDE = 3072u; // 6 * 512 words per overflow round
static constexpr uint32_t SM_DC_LAYER_MAP_BASE     = 40960u; // 16384 words (40960..57343): per-prim gl_Layer for 1-pass layered stack
static constexpr uint32_t SM_DC_LAYER_MAP_CAP      = 16384u;

