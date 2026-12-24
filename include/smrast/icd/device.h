// device.h — SmQueue, SmQueryPool, pipeline cache keys, and SmDevice
#pragma once

#include "smrast/icd/pipeline.h"
#include "smrast/icd/raster_engine.h"
#include "smrast_dispatch.h"
#include "smrast_rt.h"
#include <deque>
#include "smrast/common/cache_key.h"
#include <shared_mutex>
#include <thread>
struct SmQueue {
    VK_LOADER_DATA loader_data;
    SmDevice* dev = nullptr;
    VkQueue real_q = VK_NULL_HANDLE;
    uint32_t q_idx = 0;
    std::mutex mtx;
};

struct SmQueryPool {
    VkQueryPool real_qp = VK_NULL_HANDLE;
    VkQueryType orig_type = VK_QUERY_TYPE_TIMESTAMP;
    uint32_t query_count = 0;
    VkQueryPipelineStatisticFlags pstats_flags = 0;
    // v1.2 Real GPU Occlusion / XFB / PipelineStatistics / PrimitivesGenerated counter buffer (host-visible + coherent + BDA)
    VkBuffer occ_buf = VK_NULL_HANDLE;
    VkDeviceMemory occ_mem = VK_NULL_HANDLE;
    uint32_t* occ_ptr = nullptr;
    uint64_t occ_bda = 0;
    uint32_t query_stride_u32 = 1u;
};

struct SmDsBufBinding {
    VkBuffer real_buf = VK_NULL_HANDLE;
    VkDeviceSize base_offset = 0;
    uint64_t res_id = 0;
};

struct SmVsLayoutKey {
    uint32_t sm_set_index = 0;
    uint32_t push_off = 0;
    uint32_t push_size = 0;
    bool uses_bindless_heap = false;
    std::vector<uint64_t> dsl_ids; // 0 for sets unused by VS (-> empty_dsl), else monotonic dsl_id
    bool operator==(const SmVsLayoutKey& o) const {
        return sm_set_index == o.sm_set_index && push_off == o.push_off &&
               push_size == o.push_size && uses_bindless_heap == o.uses_bindless_heap && dsl_ids == o.dsl_ids;
    }
};
struct SmVsLayoutKeyHash {
    size_t operator()(const SmVsLayoutKey& k) const {
        uint64_t h = 0xcbf29ce484222325ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 0x100000001b3ULL; };
        mix(k.sm_set_index); mix(k.push_off); mix(k.push_size); mix(k.uses_bindless_heap ? 1ULL : 0ULL);
        for (uint64_t d : k.dsl_ids) mix(d);
        return (size_t)h;
    }
};
struct SmVsPipeKey {
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<uint32_t> spv;
    std::vector<uint8_t>  spec_blob;
    bool operator==(const SmVsPipeKey& o) const {
        return layout == o.layout && spv == o.spv && spec_blob == o.spec_blob;
    }
};
struct SmVsPipeKeyHash {
    size_t operator()(const SmVsPipeKey& k) const {
        uint64_t h = 0xcbf29ce484222325ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 0x100000001b3ULL; };
        mix((uint64_t)(uintptr_t)k.layout);
        mix((uint64_t)k.spv.size());
        for (uint32_t w : k.spv) mix(w);
        mix((uint64_t)k.spec_blob.size());
        for (uint8_t b : k.spec_blob) mix(b);
        return (size_t)h;
    }
};

struct SmDevice {
    VK_LOADER_DATA loader_data;
    SmPhysicalDevice* pd = nullptr;
    BackendDevFns fn;
    BackendDevFns raw_fn;
    VkDevice real_dev = VK_NULL_HANDLE;
    std::atomic<bool> device_lost{false};
    SmQueue* main_queue = nullptr;
    std::vector<SmQueue*> queues;
    std::vector<SmQueue*> qf_queues[3];
    // v1.9 Multi-Queue Async Compute DAG (dedicated internal H20 qf[2] queues + per-lane Timeline Semaphores)
    VkSemaphore dag_lane_sem[8] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                   VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::atomic<uint64_t> dag_lane_seq[8];
    std::vector<SmQueue*> dag_async_queues;
    std::mutex dag_submit_mtx;
    SmRasterEngine rast;
    VkDescriptorSetLayout empty_dsl = VK_NULL_HANDLE; // v1.6 zero-binding placeholder for FS-only sets in canonical VS layouts
    uint64_t dsl_id_seq = 1;
    std::unordered_map<VkDescriptorSetLayout, uint64_t> dsl_id_map;
    std::unordered_map<SmVsLayoutKey, VkPipelineLayout, SmVsLayoutKeyHash> vs_layout_cache;
    std::unordered_map<SmVsPipeKey, VkPipeline, SmVsPipeKeyHash> vs_pipe_cache;
    uint32_t vs_pipe_cache_hits = 0;
    struct SmFsCachedPipe {
        std::mutex compile_mtx;
        VkShaderModule mod = VK_NULL_HANDLE;
        VkShaderModule m4_mod = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipe[6] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
        VkPipeline m4_vars[64] = {};
    };
    std::unordered_map<SmVsLayoutKey, VkPipelineLayout, SmVsLayoutKeyHash> fs_layout_cache;
    std::unordered_map<SmVsPipeKey, SmFsCachedPipe*, SmVsPipeKeyHash> fs_pipe_cache;
    std::unordered_map<VkPipeline, SmFsCachedPipe*> fs_cached_by_pipe;
    uint32_t fs_pipe_cache_hits = 0;
    SmHopperBackend hopper;
    SmRtEngine rt;
    std::unordered_map<VkDescriptorSetLayout, uint32_t> dsl_dyn_counts;
    std::unordered_map<VkDescriptorSetLayout, std::vector<SmDynUboDesc>> dsl_dyn_ubos;
    std::unordered_map<VkDescriptorSetLayout, std::vector<SmDynBindSlot>> dsl_dyn_slots;
    std::unordered_map<VkDescriptorSetLayout, std::vector<SmImmutSampSlot>> dsl_immut_samps;
    std::unordered_map<VkDescriptorSetLayout, std::vector<uint32_t>> ubo_arr_dsl_bindings;
    std::unordered_set<VkDescriptorSetLayout> bindless_heap_dsls;
    std::unordered_map<VkDescriptorSet, std::vector<uint32_t>> ubo_arr_set_bindings;
    std::unordered_map<VkDescriptorPool, std::vector<VkDescriptorSet>> pool_ubo_arr_sets;
    std::atomic<bool> has_ubo_arr_sets{false};
    std::atomic<uint32_t> samp_destroy_gen{1};
    std::atomic<uint64_t> next_res_id{1};
    std::unordered_map<VkDescriptorPool, std::unordered_set<VkDescriptorSet>> pool_alloc_sets;
    std::unordered_map<VkBuffer, uint64_t>     live_buf_id;
    std::unordered_map<VkImageView, uint64_t>  live_iview_id;
    std::unordered_map<VkSampler, uint64_t>    live_samp_id;
    struct SmBufViewMeta {
        SmBuffer*    buf = nullptr;
        VkDeviceSize off = 0;
        VkDeviceSize end = UINT64_MAX;
        uint64_t     res_id = 0;
        uint32_t     bl_slot[3] = {0, 0, 0}; // per-kind bindless slot (0=float, 1=uint, 2=sint)
        uint8_t      kind = 0; // native VkFormat kind: 0=float/norm, 1=uint, 2=sint
    };
    std::unordered_map<VkBufferView, SmBufViewMeta> buf_view_meta;
    std::atomic<uint64_t> ds_dyn_ubo_gen{1};                          // v2.0: invalidates per-CB lock-free dyn UBO MRU
    std::atomic<uint64_t> ds_res_gen{1};                              // v1.3f: invalidates fast_ind & legacy checks
    std::atomic<uint64_t> ds_destroy_gen{1};                          // Opt 25.2: bumped ONLY on resource destruction (lock-free per-DS mat_cache!)
    struct SmDsBufRange {
        VkBuffer     buf = VK_NULL_HANDLE;
        VkDeviceSize off = 0;
        VkDeviceSize end = UINT64_MAX;
        uint32_t     binding = 0;
        uint8_t      writable = 0;
        uint8_t      is_dyn = 0;
        uint8_t      is_ubo = 0;
        uint8_t      is_array = 0;
    };
    struct SmDsResEntry { uint32_t binding; SmDsResourceRec rec; };
    struct SmDsDynEntry { uint32_t binding; SmDsBufBinding  rec; };
    // v2.0 Step 4.3B: Consolidated per-DS metadata with recycled free-list (1 hash lookup per vkUpdateDescriptorSets, 0 malloc/free!)
    struct SmDsMeta {
        std::vector<SmDsResEntry> res;
        std::vector<SmDsDynEntry> dyn;
        std::vector<SmImage*>     imgs;
        std::vector<SmDsBufRange> bufs;
        uint64_t res_bmask = 0ULL;
        uint64_t buf_bmask = 0ULL;
        bool has_storage_img = false;
        bool imgs_overflow = false;
        bool bufs_overflow = false;
        bool mat_cached = false;
        bool dyn_cached = false;
        uint8_t fast_flags = 0u; // bit0=imgs_ovf, bit1=bufs_ovf, bit2=has_stor_img, bit5=has_any_img, bit6=has_any_buf
        std::atomic<uint64_t> res_gen{1ULL}; // Opt 25.2: per-DS lock-free mat_cache invalidation generation
        void clear() { res.clear(); dyn.clear(); imgs.clear(); bufs.clear(); res_bmask = 0ULL; buf_bmask = 0ULL; has_storage_img = false; imgs_overflow = false; bufs_overflow = false; mat_cached = false; dyn_cached = false; fast_flags = 0u; res_gen.fetch_add(1ULL, std::memory_order_release); }
    };
    // DX12 Opt Pack v7.1: Lock-free O(1) open-addressed seqlock cache for hot bindless/heap VkDescriptorSets
    // (eliminates global dev->mtx contention across 16k+ vkd3d-proton vkUpdateDescriptorSets / vkCopyDescriptorSets / frame!)
    static constexpr uint32_t DS_FAST_CAP = 512u; // power of 2
    struct SmDsFastEntry {
        std::atomic<uint64_t> ds{0ULL};
        std::atomic<uint64_t> promo_bmask{0ULL};
        std::atomic<uint32_t> flags{0u}; // bit0=imgs_ovf, bit1=bufs_ovf, bit2=has_stor_img, bit3=has_promo_ubo, bit4=promo_bmask_hi, bit5=has_any_img, bit6=has_any_buf
        std::atomic<uint32_t> pad{0u};
    };
    std::atomic<uint64_t> ds_fast_seq{0ULL}; // even=stable, odd=writer under dev->mtx
    std::atomic<uint32_t> ds_fast_cnt{0u};
    std::atomic<bool>     ds_fast_ubo_exact{true};
    std::atomic<bool>     ds_fast_meta_exact{true}; // true iff EVERY live DS with (has_any_img|has_any_buf|has_stor_img) is in ds_fast[]
    SmDsFastEntry         ds_fast[DS_FAST_CAP];
    struct SmSampBlCache { VkSampler samp = VK_NULL_HANDLE; uint32_t slot = 0; uint64_t res_id = 0; };
    SmSampBlCache samp_bl_cache[64];
    struct SmTbufBlCache { VkBufferView bv = VK_NULL_HANDLE; uint32_t slot = 0; uint8_t kind = 0; uint64_t res_id = 0; };
    SmTbufBlCache tbuf_bl_cache[64];
    struct SmDsMetaCache { VkDescriptorSet ds = VK_NULL_HANDLE; SmDsMeta* meta = nullptr; };
    SmDsMetaCache ds_meta_cache[64];
    std::unordered_map<VkDescriptorSet, SmDsMeta*> ds_meta_map;
    std::vector<SmDsMeta*> ds_meta_free;
    std::unordered_map<uint32_t, VkFormatFeatureFlags> linear_fmt_feats;
    std::unordered_map<uint32_t, VkFormatFeatureFlags> optimal_fmt_feats;
    std::unordered_map<VkDeviceMemory, VkMemoryPropertyFlags> mem_props_map;
    std::unordered_map<VkDeviceMemory, std::pair<void*, VkDeviceSize>> mem_mapped_map;
    struct SmMemRange { VkDeviceMemory mem; VkDeviceSize start, end; };
    std::vector<SmBuffer*> idx_cache_bufs;
    std::vector<SmMemRange> bda_queried_ranges; // protected by dev->mtx; exact memory-alias tracking for BDA hazard
    std::atomic<bool> idx_cache_any_bda_queried{false};
    std::atomic<bool> any_ds_imgs_overflow{false};
    std::atomic<bool> any_ds_bufs_overflow{false};
    std::atomic<bool> any_app_cs_uses_bda{false};
    std::atomic<uint32_t> idx_cache_epoch{1};
    std::atomic<uint32_t> bda_write_epoch{1};
    std::vector<SmImage*> storage_images;
    std::vector<SmImage*> aliased_images; // protected by dev->mtx; exact memory-range overlap tracking for DX12 Placed Resources
    bool has_bda = false;
    bool has_descriptor_buffer = false;
#ifdef VK_EXT_descriptor_buffer
    VkPhysicalDeviceDescriptorBufferPropertiesEXT db_props{};
#endif
    std::unordered_set<VkDescriptorSetLayout> dsl_is_desc_buf;
    std::unordered_set<VkPipelineLayout> db_pipeline_layouts;
    std::unordered_map<VkBuffer, std::pair<uint64_t, VkDeviceSize>> real_buf_addr_size;
    bool has_bda_cr = false;
    bool has_device_fault = false;
    bool has_nv_checkpoints = false;
    struct SmFaultBdaRec { uint64_t addr = 0; uint64_t size = 0; uint32_t seq = 0; char tag[48] = {0}; };
    std::mutex fault_bda_mtx;
    std::unordered_map<uint64_t, SmFaultBdaRec> fault_bda_live;
    std::vector<SmFaultBdaRec> fault_bda_freed;
    uint32_t fault_bda_seq = 0;
    std::atomic<uint32_t> device_fault_dump_cnt{0};
    bool has_tbuf_bindless = false;
    bool has_bl_update_unused_while_pending = false;
    bool has_dyn_rend_local_read = false;
    uint32_t max_uab_sampled_images = 1048576u;
    bool has_storage_write_no_fmt = false;
    bool has_storage_read_no_fmt = false;
    bool linear_storage_image_coherent = false;
    std::atomic<int32_t> recording_cbs{0};
    std::atomic<int32_t> recording_gfx_cbs{0};
    std::atomic<uint64_t> alias_priv_bytes{0}; // total live private linear-alias VRAM bytes for ALIAS_BIT Placed RTs
    uint32_t compiled_gfx_pipes = 0;
    uint32_t failed_gfx_pipes = 0;
    VkPipelineCache internal_pipe_cache = VK_NULL_HANDLE;
    std::atomic<uint32_t> pcache_dirty_cnt{0};
    std::atomic<uint32_t> pcache_saved_cnt{0};
    std::atomic<uint64_t> pcache_last_save_ns{0};
    std::atomic<size_t> pcache_last_saved_sz{0};
    smrast::common::PcacheFileState pcache_state{};
    std::mutex pcache_save_mtx;
    // Vulkan §10.6: vkMergePipelineCaches(dstCache) requires external sync against concurrent
    // vkCreateComputePipelines / vkGetPipelineCacheData on internal_pipe_cache.
    std::shared_mutex internal_pcache_rw_mtx;
    struct SmAsyncCompileJob {
        SmPipeline* sp = nullptr;
        uint8_t kind = 0; // 0=base+pers+m4, 1/2/4=fs_mode, 6=vsfs_quad, 7=mode5
    };
    std::mutex async_mtx;
    std::condition_variable async_cv;
    std::deque<SmAsyncCompileJob> async_q;
    std::vector<std::thread> async_workers;
    bool async_stop = false;
    bool async_drain_on_stop = false;
    std::atomic<uint64_t> stat_dropped_draws{0};
    std::atomic<uint64_t> stat_tcs_fail{0};
    uint32_t a4_lower_mask = 0u;
    std::mutex mtx;
    std::recursive_mutex res_mtx;
};

