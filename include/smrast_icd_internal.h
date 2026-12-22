#pragma once
// smrast_icd_internal.h — Shared internal declarations across the SMRast-VK ICD translation units:
//   - src/smrast_icd.cpp         (Core instance/device/queue/memory/image/WSI/dispatch)
//   - src/smrast_descriptors.cpp (Bindless tables, shaders, descriptor layouts/pools/updates)
//   - src/smrast_pipelines.cpp   (Pipeline layouts, render passes, framebuffers, shader lowering & async compile)
//   - src/smrast_batch.cpp       (Wave scheduler, bindless mat packing, batch/nanite/light flush)
//   - src/smrast_cmdbuf.cpp      (Command buffers, barriers, clears/blits, draw recording & execution)

#include "smrast_internal.h"
#include "smrast_tap.h"
#include "smrast_calllog.h"

#include <dlfcn.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <new>

inline uint64_t sm_prof_now_us() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}
inline uint64_t sm_prof_now_ns() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

extern const bool g_sm_cpu_prof_env;
struct SmCpuProf {
    std::atomic<uint64_t> draw_ns{0}, draw_n{0}, draw_fast_n{0};
    std::atomic<uint64_t> flush_ns{0}, flush_n{0};
    std::atomic<uint64_t> wave_fl_ns{0}, wave_fl_n{0};
    std::atomic<uint64_t> upd_ds_ns{0}, upd_ds_real_ns{0}, upd_ds_n{0}, upd_ds_slow_n{0};
    std::atomic<uint64_t> upd_ds_cp_fast_n{0}, upd_ds_w16_fast_n{0}, upd_ds_flk_n{0}, upd_ds_fnlk_n{0};
    std::atomic<uint64_t> bind_ds_ns{0}, bind_ds_n{0};
    std::atomic<uint64_t> bar_ns{0}, bar_n{0};
    std::atomic<uint64_t> rp_ns{0}, rp_n{0};
    std::atomic<uint64_t> endcb_ns{0}, endcb_n{0};
    std::atomic<uint64_t> draw_ds_ns{0}, draw_mat_ns{0}, draw_ubo_ns{0};
    std::atomic<uint64_t> mat_hit_n{0}, mat_miss_n{0}, mat_nomru_n{0};
    std::atomic<uint64_t> frames{0};
};
extern SmCpuProf g_sm_cpu_prof;

struct SmCpuScope {
    std::atomic<uint64_t>* ns;
    std::atomic<uint64_t>* cnt;
    uint64_t t0;
    inline SmCpuScope(std::atomic<uint64_t>& a, std::atomic<uint64_t>* c = nullptr)
        : ns(g_sm_cpu_prof_env ? &a : nullptr), cnt(c), t0(g_sm_cpu_prof_env ? sm_prof_now_ns() : 0) {}
    inline ~SmCpuScope() {
        if (ns) {
            ns->fetch_add(sm_prof_now_ns() - t0, std::memory_order_relaxed);
            if (cnt) cnt->fetch_add(1, std::memory_order_relaxed);
        }
    }
};

extern std::atomic<uint32_t> g_sm_trace_cnt;
extern std::atomic<int> g_sm_xray_frames;
extern bool g_sm_xray_env;
extern bool g_sm_xray_quiet;
extern const bool g_sm_fault_trace_en;
extern const bool g_sm_dev_fault_en;
extern std::atomic<uint32_t> g_sm_comp_pipe_seq;
extern std::atomic<uint32_t> g_wave_diag_cnt;
extern std::atomic<bool> g_sm_process_exiting;
extern std::mutex g_sm_live_devs_mtx;
extern std::vector<SmDevice*> g_sm_live_devs;

struct SmXrayGpuEvt {
    uint32_t q0 = 0, q1 = 0;
    uint8_t  cat = 0;
    char     desc[112] = {0};
};
struct SmXrayGpuState {
    std::mutex mtx;
    VkQueryPool qp = VK_NULL_HANDLE;
    VkDevice qp_dev = VK_NULL_HANDLE;
    PFN_vkCreateQueryPool       pfnCreateQP = nullptr;
    PFN_vkCmdResetQueryPool     pfnResetQP = nullptr;
    PFN_vkCmdWriteTimestamp     pfnWriteTS = nullptr;
    PFN_vkGetQueryPoolResults   pfnGetQPR = nullptr;
    uint32_t next_q = 0;
    size_t   dump_start_evt = 0;
    static constexpr uint32_t MAX_Q = 16384;
    std::vector<SmXrayGpuEvt> evts;
    VkBuffer bc_buf = VK_NULL_HANDLE;
    VkDeviceMemory bc_mem = VK_NULL_HANDLE;
    VkDevice bc_dev = VK_NULL_HANDLE;
    volatile uint32_t* bc_ptr = nullptr;
    uint32_t bc_seq = 0;
    static constexpr uint32_t BC_RING = 16384;
    char bc_desc[BC_RING][112] = {{0}};
    void* bc_cb[BC_RING] = {nullptr};
};
extern SmXrayGpuState g_xray_gpu;

void sm_fault_bc_ensure(SmDevice* dev);
void sm_fault_bc_dump(const char* where, VkResult r);
void sm_dump_device_fault(SmDevice* dev, SmQueue* q, const char* where, VkResult r);
void sm_fault_bda_track(SmDevice* dev, VkBuffer real_buf, uint64_t addr, uint64_t size, const char* tag);
void sm_fault_bda_free(SmDevice* dev, VkBuffer real_buf);
void sm_xray_gpu_ensure(SmDevice* dev);
void sm_xray_gpu_dump(SmDevice* dev, bool final_frame = true);

struct SmXrayGpuScope {
    SmCommandBuffer* scb = nullptr;
    uint32_t q1 = UINT32_MAX;
    uint32_t bc_id = 0;
    uint32_t cp_id = 0;
    SmXrayGpuScope() = default;
    SmXrayGpuScope(SmCommandBuffer* cb, uint8_t cat, const char* fmt, ...) {
        if (!cb || (!g_sm_fault_trace_en && !g_sm_dev_fault_en && g_sm_xray_frames.load(std::memory_order_relaxed) <= 0)) return;
        va_list ap; va_start(ap, fmt);
        begin_va(cb, cat, fmt, ap);
        va_end(ap);
    }
    void begin(SmCommandBuffer* cb, uint8_t cat, const char* fmt, ...) {
        end();
        if (!cb || (!g_sm_fault_trace_en && !g_sm_dev_fault_en && g_sm_xray_frames.load(std::memory_order_relaxed) <= 0)) return;
        va_list ap; va_start(ap, fmt);
        begin_va(cb, cat, fmt, ap);
        va_end(ap);
    }
    void begin_va(SmCommandBuffer* cb, uint8_t cat, const char* fmt, va_list ap) {
        std::lock_guard<std::mutex> lk(g_xray_gpu.mtx);
        char tmp_desc[112];
        vsnprintf(tmp_desc, sizeof(tmp_desc), fmt, ap);
        if (g_sm_fault_trace_en) {
            sm_fault_bc_ensure(cb->dev);
            if (g_xray_gpu.bc_buf) {
                uint32_t id = ++g_xray_gpu.bc_seq;
                memcpy(g_xray_gpu.bc_desc[id % SmXrayGpuState::BC_RING], tmp_desc, sizeof(tmp_desc));
                g_xray_gpu.bc_cb[id % SmXrayGpuState::BC_RING] = (void*)cb;
                cb->dev->fn.CmdFillBuffer(cb->real_cb, g_xray_gpu.bc_buf, 0, 4, id);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                cb->dev->fn.CmdPipelineBarrier(cb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                scb = cb;
                bc_id = id;
            }
        }
        if (g_sm_dev_fault_en) {
            uint32_t id = (bc_id != 0u) ? bc_id : ++g_xray_gpu.bc_seq;
            if (bc_id == 0u) {
                memcpy(g_xray_gpu.bc_desc[id % SmXrayGpuState::BC_RING], tmp_desc, sizeof(tmp_desc));
                g_xray_gpu.bc_cb[id % SmXrayGpuState::BC_RING] = (void*)cb;
            }
            scb = cb;
            cp_id = id;
#ifdef VK_NV_device_diagnostic_checkpoints
            if (cb->dev->fn.CmdSetCheckpointNV && cb->real_cb) {
                cb->dev->fn.CmdSetCheckpointNV(cb->real_cb, (const void*)((uintptr_t)id << 1));
            }
#endif
        }
        if (g_sm_xray_frames.load(std::memory_order_relaxed) > 0) {
            sm_xray_gpu_ensure(cb->dev);
            if (!g_xray_gpu.qp || g_xray_gpu.next_q + 2 > SmXrayGpuState::MAX_Q) return;
            uint32_t q0 = g_xray_gpu.next_q;
            g_xray_gpu.next_q += 2;
            SmXrayGpuEvt ev{}; ev.q0 = q0; ev.q1 = q0 + 1; ev.cat = cat;
            memcpy(ev.desc, tmp_desc, sizeof(ev.desc));
            g_xray_gpu.evts.push_back(ev);
            g_xray_gpu.pfnResetQP(cb->real_cb, g_xray_gpu.qp, q0, 2);
            g_xray_gpu.pfnWriteTS(cb->real_cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_xray_gpu.qp, q0);
            scb = cb; q1 = q0 + 1;
        }
    }
    void end() {
        if (scb && q1 != UINT32_MAX && g_xray_gpu.pfnWriteTS && g_xray_gpu.qp) {
            g_xray_gpu.pfnWriteTS(scb->real_cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_xray_gpu.qp, q1);
        }
        if (scb && bc_id != 0 && g_xray_gpu.bc_buf) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
            scb->dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            scb->dev->fn.CmdFillBuffer(scb->real_cb, g_xray_gpu.bc_buf, 4, 4, bc_id);
        }
#ifdef VK_NV_device_diagnostic_checkpoints
        if (scb && cp_id != 0u && scb->dev->fn.CmdSetCheckpointNV && scb->real_cb) {
            scb->dev->fn.CmdSetCheckpointNV(scb->real_cb, (const void*)(((uintptr_t)cp_id << 1) | 1u));
        }
#endif
        scb = nullptr; q1 = UINT32_MAX; bc_id = 0; cp_id = 0;
    }
    ~SmXrayGpuScope() { end(); }
};


inline bool sm_trace_on() {
    static int en = -1;
    if (en < 0) en = sm_config().trace ? 1 : 0;
    return en != 0 && g_sm_trace_cnt.load(std::memory_order_relaxed) < 600;
}
#define SM_TRACE(fmt, ...) do { if (sm_trace_on()) { uint32_t _i = g_sm_trace_cnt.fetch_add(1); fprintf(stderr, "[SmTrace#%03u] " fmt "\n", _i, ##__VA_ARGS__); fflush(stderr); } } while (0)
inline bool sm_trace_sync_on() {
    static int en = -1;
    if (en < 0) en = sm_config().trace_sync ? 1 : 0;
    return en != 0;
}
#define SM_TRACE_SYNC(fmt, ...) do { if (__builtin_expect(sm_trace_sync_on(), 0)) { fprintf(stderr, "[SmSync] " fmt "\n", ##__VA_ARGS__); fflush(stderr); } } while (0)
#define SM_XRAY(fmt, ...) do { if (!g_sm_xray_quiet && g_sm_xray_frames.load(std::memory_order_relaxed) > 0) { fprintf(stderr, "[SmXRay] " fmt "\n", ##__VA_ARGS__); } } while (0)
inline bool sm_graph_dump_active() {
    static const bool kEn = (sm_config().dump_graph);
    return kEn && g_sm_xray_frames.load(std::memory_order_relaxed) == 1;
}
#define SM_GRAPH(fmt, ...) do { if (sm_graph_dump_active()) { fprintf(stderr, "[SmGraph] " fmt "\n", ##__VA_ARGS__); } } while (0)

extern const bool g_sm_tldiag_env;
extern std::atomic<int> g_sm_tldiag_frames;
extern uint64_t g_sm_tldiag_t0_us;
struct SmTlEvt {
    uint64_t t_us;
    uint32_t dur_us;
    uint32_t tid;
    uint64_t a, b, c;
    const char* tag;
};
extern std::mutex g_sm_tldiag_mtx;
extern std::vector<SmTlEvt> g_sm_tldiag_evts;
inline void sm_tldiag_rec(const char* tag, uint64_t t_start_us, uint64_t dur_us, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) {
    if (!g_sm_tldiag_env || g_sm_tldiag_frames.load(std::memory_order_relaxed) <= 0) return;
    std::lock_guard<std::mutex> lk(g_sm_tldiag_mtx);
    if (g_sm_tldiag_evts.size() < 4096u) {
        if (g_sm_tldiag_t0_us == 0 || t_start_us < g_sm_tldiag_t0_us) g_sm_tldiag_t0_us = t_start_us;
        uint32_t tid_low = (uint32_t)syscall(SYS_gettid);
        g_sm_tldiag_evts.push_back({t_start_us - g_sm_tldiag_t0_us, (uint32_t)dur_us, tid_low, a, b, c, tag});
    }
}
void sm_tldiag_dump_and_clear();

#define SM_EXPORT extern "C" __attribute__((visibility("default")))

template<typename T, typename H> inline T* from_h(H h) { return reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(h)); }
template<typename H, typename T> inline H to_h(T* p)   { return reinterpret_cast<H>(p); }

struct SmMeshDrawArgs {
    uint32_t     gx = 0u, gy = 0u, gz = 0u;
    bool         is_indirect = false;
    SmBuffer*    ind_buf = nullptr;
    VkDeviceSize ind_off = 0u;
    uint32_t     ind_stride = 12u;
    SmBuffer*    cnt_buf = nullptr;
    VkDeviceSize cnt_off = 0u;
    uint32_t     draw_idx = 0u;
};

struct SmBinPC {
    uint32_t tri_count, vstride, w, h, tx, ty, max_tpt, flags;
    float vp_x, vp_y, vp_w, vp_h, vp_min_d, vp_max_d;
    int32_t sx0, sy0, sx1, sy1;
    uint32_t tris_per_inst, verts_per_inst, extra_vert_base, extra_tri_base;
    float depth_bias_const, depth_bias_slope, depth_bias_clamp, line_width;
    uint32_t clip_vert_base, tri_setup_base;
    uint32_t flags2;
    float min_db, max_db;
    uint32_t clip_cull_slot;
};
static_assert(sizeof(SmBinPC) == 128, "SmBinPC must match 128B BinParams push constant block");

struct SmFinePC {
    uint32_t w, h, tx, max_tpt, flags, ty;
    uint32_t peel_mode, active_base;
    float min_db, max_db;
    uint32_t flags2, meta_idx;
    uint32_t stn_front_cfg = 0u, stn_back_cfg = 0u, stn_refs = 0u, stn_flags = 0u;
};
static_assert(sizeof(SmFinePC) == 64, "SmFinePC must match 64B FineParams push constant block");

struct SmIdxScanPC {
    uint32_t mode, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10;
};
static_assert(sizeof(SmIdxScanPC) == 48, "SmIdxScanPC must be 48B");


// Cross-TU ICD function declarations
uint32_t sanitize_stage_mask(VkPipelineStageFlags m);
VkPipelineStageFlags2 sanitize_stage_mask2(VkPipelineStageFlags2 m);
VkPipelineStageFlags sanitize_stage2_to_stage1(VkPipelineStageFlags2 m);
void ensure_stage_covers_access(VkPipelineStageFlags& st, VkAccessFlags ac);
VkAccessFlags sanitize_access_mask(VkAccessFlags m);
VkAccessFlags sanitize_access_mask2(VkAccessFlags2 m);
VkImageLayout sanitize_layout(VkImageLayout l);
bool sm_img_always_general(const SmImage* si);
void sm_ensure_always_general_inited(SmCommandBuffer* scb, SmImage* img);
uint32_t pack_clear_color(const VkClearColorValue& c, VkFormat fmt);
bool is_depth_format(VkFormat f);
bool sm_pd_supports_native_a8(SmPhysicalDevice* spd);
VkResult sm_dag_execute_submit2(SmQueue* q, uint32_t count, const VkSubmitInfo2* submits, VkFence fence);
void sm_xray_on_submit(SmQueue* q);
void sm_bump_idx_cache_gen_range(SmDevice* dev, SmBuffer* sb, VkDeviceSize off, VkDeviceSize rng);
void sm_bump_idx_cache_gen(SmDevice* dev, SmBuffer* sb, SmCommandBuffer* /*scb*/ = nullptr);
void sm_disable_idx_cache(SmDevice* dev, SmBuffer* sb, const char* why = nullptr, VkDeviceSize off = 0, VkDeviceSize rng = 0);
uint32_t sm_query_idx_cache_gen(SmDevice* dev, const SmCommandBuffer* scb, const SmPipeline* pipe, const SmBuffer* sb, VkDeviceSize off, VkDeviceSize rng);
uint32_t sm_query_idx_cache_gen_indirect(SmDevice* dev, const SmCommandBuffer* scb, const SmPipeline* pipe, const SmBuffer* sb, VkDeviceSize off, uint32_t& out_bda_epoch);
void sm_invalidate_ds_caches(SmDevice* dev);
uint64_t sm_hash_bufs(const VkBuffer* b, uint32_t n);
uint64_t sm_ds_bind_key(VkDescriptorSet ds, uint32_t binding);
VkFormatFeatureFlags sm_get_optimal_fmt_feats(SmDevice* dev, VkFormat fmt);
bool sm_dx12_barrier_sync_enabled();
bool sm_is_direct_storage_fmt(VkFormat fmt);
VkFormat sm_raw_uint_sync_fmt(VkFormat fmt);
VkImageView sm_get_direct_storage_view(SmDevice* dev, SmImage* img, VkFormat fmt, uint32_t mip, uint32_t layer);
VkImageView sm_get_compute_sync_view(SmDevice* dev, SmImage* img, VkFormat raw_fmt, uint32_t mip, uint32_t layer, bool is_3d);
bool sm_can_linear_alias(SmDevice* dev, const VkImageCreateInfo* ci);
VKAPI_ATTR void VKAPI_CALL sm_GetImageSubresourceLayout(VkDevice d, VkImage i, const VkImageSubresource* sr, VkSubresourceLayout* l);
VKAPI_ATTR void VKAPI_CALL sm_CmdNextSubpass(VkCommandBuffer cb, VkSubpassContents);
void sm_replay_cmds_vec(SmCommandBuffer* primary, const std::vector<SmSecCmd>& cmds, uint32_t depth = 0u);
void sm_replay_secondary_cb(SmCommandBuffer* primary, SmCommandBuffer* sec, uint32_t depth = 0u);
template<typename MapT, typename KeyT>
inline bool sm_bl_erase_and_free(MapT& mp, const KeyT& key, std::deque<uint32_t>& free_q) {
    auto it = mp.find(key);
    if (it == mp.end()) return false;
    if (it->second != 0u) free_q.push_back(it->second);
    mp.erase(it);
    return true;
}
uint32_t sm_bindless_reg_tex_locked(SmDevice* dev, VkImageView view, VkSampler samp, VkImageLayout lay);
uint32_t sm_bindless_reg_tex(SmDevice* dev, VkImageView view, VkSampler samp, VkImageLayout lay);
uint32_t sm_bindless_reg_img(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_img3d(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_cube(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_cubearr(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_uimg3d(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_uimg2d(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_img2darr(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_samp_locked(SmDevice* dev, VkSampler samp);
uint32_t sm_bindless_reg_samp(SmDevice* dev, VkSampler samp);
uint8_t sm_format_tbuf_kind(VkFormat f);
uint32_t sm_bindless_reg_tbuf_kind_locked(SmDevice* dev, VkBufferView bv, uint8_t target_kind, uint64_t* out_res_id = nullptr);
uint32_t sm_bindless_reg_tbuf(SmDevice* dev, VkBufferView bv, uint8_t& out_kind, uint64_t* out_res_id = nullptr);
uint8_t sm_spirv_bda_write_mode(const uint32_t* w, size_t byte_sz);
bool sm_spirv_writes_storage_image(const uint32_t* w, size_t byte_sz);
SmDevice::SmDsMeta* sm_get_or_alloc_ds_meta_locked(SmDevice* dev, VkDescriptorSet ds);
SmDevice::SmDsMeta* sm_find_ds_meta_locked(const SmDevice* dev, VkDescriptorSet ds);
int sm_ds_fast_lookup(const SmDevice* dev, VkDescriptorSet ds, uint32_t& out_flags, uint64_t& out_pmask, bool& out_ubo_exact, bool& out_meta_exact);
bool sm_res_rec_alive_locked(const SmDevice* dev, const SmDsResourceRec& r);
VKAPI_ATTR void VKAPI_CALL sm_UpdateDescriptorSets(VkDevice d, uint32_t wc, const VkWriteDescriptorSet* ws, uint32_t cc, const VkCopyDescriptorSet* cs);
const std::string& sm_get_compiler_abi_tag();
void sm_load_internal_pipe_cache(SmDevice* dev);
VkResult sm_create_compute_pipelines_cached(SmDevice* dev, VkPipelineCache cache, uint32_t count,
                                            const VkComputePipelineCreateInfo* cis, VkPipeline* out);
void sm_save_internal_pipe_cache(SmDevice* dev, bool try_lock_only = false);
void sm_note_pcache_dirty(SmDevice* dev);
void sm_write_icd_telemetry(const SmDevice* dev);
void sm_record_dropped_draw(SmDevice* dev, const char* reason);
void sm_record_tcs_fail(SmDevice* dev, const char* reason);
uint32_t sm_m4_var_mask(bool eff_stest, bool has_stn_buf, bool eff_dwrite, bool eff_dtest, bool eff_db, bool has_dep, uint32_t extra_cfg, bool pstats_en = false);
void sm_start_async_compiler(SmDevice* dev);
void sm_stop_async_compiler(SmDevice* dev);
VkPipeline sm_get_fs_m4_pipe(SmDevice* dev, SmPipeline* sp, uint32_t var_mask, bool allow_async_fallback = false, bool force_nobind = false, bool force_wave_a2 = false);
VkPipeline sm_get_fs_mode_pipe(SmDevice* dev, SmPipeline* sp, uint32_t mode, bool allow_async_fallback = false);
VkPipeline sm_get_vsfs_quad_pipe(SmDevice* dev, SmPipeline* sp, bool allow_async_fallback = true);
uint32_t sm_encode_blend_op(VkBlendOp op);
void sm_ensure_gfx_pipe_compiled(SmDevice* dev, SmPipeline* sp);
bool sm_ensure_nobind_pipes(SmDevice* dev, SmPipeline* sp);
const SmPipeline::SmDynVsEntry* sm_get_dyn_vs_pipe( SmDevice* dev, SmPipeline* sp, const SmVertexInputState& vin, uint64_t hash);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateCommandPool(VkDevice d, const VkCommandPoolCreateInfo* ci, const VkAllocationCallbacks* a, VkCommandPool* p);
VKAPI_ATTR void VKAPI_CALL sm_DestroyCommandPool(VkDevice d, VkCommandPool p, const VkAllocationCallbacks* a);
VKAPI_ATTR VkResult VKAPI_CALL sm_AllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo* ai, VkCommandBuffer* outs);
VKAPI_ATTR void VKAPI_CALL sm_FreeCommandBuffers(VkDevice d, VkCommandPool p, uint32_t n, const VkCommandBuffer* cbs);
VKAPI_ATTR VkResult VKAPI_CALL sm_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi);
bool sm_wave_cwd_enabled(const SmDevice* dev, const SmCommandBuffer* scb);
bool sm_wave_rects_overlap(int16_t ax0, int16_t ay0, int16_t ax1, int16_t ay1, int16_t bx0, int16_t by0, int16_t bx1, int16_t by1);
bool sm_wave_job_writes_img(const SmWaveRtJob& j, const SmImage* img);
bool sm_wave_jobs_conflict(const SmWaveRtJob& a, const SmWaveRtJob& b, bool allow_atomic_dep = false);
void sm_wave_add_fs_read_buf(SmWaveRtJob& j, VkBuffer buf, VkDeviceSize off, VkDeviceSize end, bool is_texel_slab = false);
bool sm_wave_diag_enabled();
void sm_wave_flush_if_rt_overlap(SmCommandBuffer* scb, SmImage* dep_img, SmImage* const col_imgs[SM_MAX_MRT], int16_t tx0, int16_t ty0, int16_t tx1, int16_t ty1, const char* tag = "rt_ovl");
void sm_advance_rast_slot(SmCommandBuffer* scb);
void sm_cb_mark_comp(SmCommandBuffer* scb);
void sm_cb_mark_xfer(SmCommandBuffer* scb);
VKAPI_ATTR VkResult VKAPI_CALL sm_EndCommandBuffer(VkCommandBuffer cb);
void sm_recycle_batch_vec(std::vector<SmDrawBatch>& active_vec, std::vector<SmDrawBatch>& pool_vec);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetSemaphoreCounterValue(VkDevice d, VkSemaphore s, uint64_t* v);
VKAPI_ATTR VkResult VKAPI_CALL sm_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo* wi, uint64_t t);
VKAPI_ATTR VkResult VKAPI_CALL sm_SignalSemaphore(VkDevice d, const VkSemaphoreSignalInfo* si);
VKAPI_ATTR void VKAPI_CALL sm_ResetQueryPool(VkDevice d, VkQueryPool qp, uint32_t f, uint32_t c);
VKAPI_ATTR VkDeviceAddress VKAPI_CALL sm_GetBufferDeviceAddress(VkDevice d, const VkBufferDeviceAddressInfo* info);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDescriptorUpdateTemplate(VkDevice, const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks*, VkDescriptorUpdateTemplate* out);
VKAPI_ATTR void VKAPI_CALL sm_DestroyDescriptorUpdateTemplate(VkDevice, VkDescriptorUpdateTemplate t, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL sm_UpdateDescriptorSetWithTemplate(VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tmpl, const void* data);
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, VkQueryControlFlags flags);
VKAPI_ATTR void VKAPI_CALL sm_CmdEndQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t query);
VKAPI_ATTR void VKAPI_CALL sm_CmdWriteTimestamp2(VkCommandBuffer cb, VkPipelineStageFlags2 stage, VkQueryPool qp, uint32_t query);
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBuffer2(VkCommandBuffer cb, const VkCopyBufferInfo2* ci);
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImage2(VkCommandBuffer cb, const VkCopyImageInfo2* ci);
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBufferToImage2(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* ci);
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImageToBuffer2(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* ci);
VKAPI_ATTR void VKAPI_CALL sm_CmdBlitImage2(VkCommandBuffer cb, const VkBlitImageInfo2* ci);
VKAPI_ATTR void VKAPI_CALL sm_CmdResolveImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageResolve* r);
VKAPI_ATTR void VKAPI_CALL sm_CmdResolveImage2(VkCommandBuffer cb, const VkResolveImageInfo2* ci);
VKAPI_ATTR void VKAPI_CALL sm_CmdClearAttachments(VkCommandBuffer cb, uint32_t attachmentCount, const VkClearAttachment* pAttachments, uint32_t rectCount, const VkClearRect* pRects);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirectCount(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkBuffer countBuf, VkDeviceSize countOff, uint32_t maxDrawCount, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexedIndirectCount(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkBuffer countBuf, VkDeviceSize countOff, uint32_t maxDrawCount, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetEvent2(VkCommandBuffer cb, VkEvent ev, const VkDependencyInfo* di);
VKAPI_ATTR void VKAPI_CALL sm_CmdResetEvent2(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags2);
VKAPI_ATTR void VKAPI_CALL sm_CmdWaitEvents2(VkCommandBuffer cb, uint32_t eventCount, const VkEvent*, const VkDependencyInfo* pDependencyInfos);
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, VkQueryControlFlags flags, uint32_t index);
VKAPI_ATTR void VKAPI_CALL sm_CmdEndQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, uint32_t index);
VKAPI_ATTR void VKAPI_CALL sm_GetImageSparseMemoryRequirements2(VkDevice d, const VkImageSparseMemoryRequirementsInfo2* info, uint32_t* c, VkSparseImageMemoryRequirements2* r);
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceBufferMemoryRequirements(VkDevice d, const VkDeviceBufferMemoryRequirements* info, VkMemoryRequirements2* mr);
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageMemoryRequirements(VkDevice d, const VkDeviceImageMemoryRequirements* info, VkMemoryRequirements2* mr);
void emit_compute_barrier(SmCommandBuffer* scb);
void emit_xfer_to_compute_barrier(SmCommandBuffer* scb, bool include_indirect = false);
void emit_pure_compute_barrier(SmCommandBuffer* scb);
void emit_bin_to_indirect_barrier(SmCommandBuffer* scb);
inline bool sm_has_compute_bda_copy(const SmDevice* dev) noexcept {
    return dev != nullptr &&
           ((dev->hopper.ready && dev->hopper.fn_bda_copy_buf != VK_NULL_HANDLE && dev->hopper.use_tma_copy) ||
            (dev->has_bda && dev->rast.bda_copy_pipe != VK_NULL_HANDLE));
}
void emit_compute_ready_barrier(SmCommandBuffer* scb);
void emit_draw_end_barrier(SmCommandBuffer* scb);
void sm_mark_pending_sync(SmCommandBuffer* scb, SmImage* img, bool color_or_depth, bool stencil, uint32_t mip, uint32_t lay, VkImageLayout target_layout, bool defer_barrier = false);
void sm_sync_subpass_inputs(SmCommandBuffer* scb);
void sm_resolve_subpass_attachments(SmCommandBuffer* scb);
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginRenderPass( VkCommandBuffer cb, const VkRenderPassBeginInfo* bi, VkSubpassContents);
VKAPI_ATTR void VKAPI_CALL sm_CmdEndRenderPass(VkCommandBuffer cb);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateRenderPass2( VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* a, VkRenderPass* out);
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginRenderPass2(VkCommandBuffer cb, const VkRenderPassBeginInfo* bi, const VkSubpassBeginInfo*);
VKAPI_ATTR void VKAPI_CALL sm_CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo*);
VKAPI_ATTR void VKAPI_CALL sm_CmdNextSubpass2(VkCommandBuffer cb, const VkSubpassBeginInfo*, const VkSubpassEndInfo*);
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo* ri);
VKAPI_ATTR void VKAPI_CALL sm_CmdEndRendering(VkCommandBuffer cb);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirect(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize offset, uint32_t drawCount, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize offset, uint32_t drawCount, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL sm_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p);
VKAPI_ATTR void VKAPI_CALL sm_CmdBindDescriptorSets( VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout, uint32_t firstSet, uint32_t count, const VkDescriptorSet* sets, uint32_t dynCount, const uint32_t* dynOffs);
VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSetKHR( VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout, uint32_t set, uint32_t writeCount, const VkWriteDescriptorSet* pWrites);
VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSetWithTemplateKHR( VkCommandBuffer cb, VkDescriptorUpdateTemplate tmpl, VkPipelineLayout layout, uint32_t set, const void* data);
VKAPI_ATTR void VKAPI_CALL sm_CmdPushConstants( VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void* values);
VKAPI_ATTR void VKAPI_CALL sm_CmdBindDescriptorSets2KHR(VkCommandBuffer cb, const VkBindDescriptorSetsInfoKHR* info);
VKAPI_ATTR void VKAPI_CALL sm_CmdPushConstants2KHR(VkCommandBuffer cb, const VkPushConstantsInfoKHR* info);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetViewport(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkViewport* vps);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetScissor(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkRect2D* scs);
VKAPI_ATTR void VKAPI_CALL sm_CmdBindVertexBuffers(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkBuffer* bufs, const VkDeviceSize* offs);
VKAPI_ATTR void VKAPI_CALL sm_CmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkIndexType type);
VKAPI_ATTR void VKAPI_CALL sm_CmdBindIndexBuffer2KHR(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkDeviceSize, VkIndexType type);
VKAPI_ATTR void VKAPI_CALL sm_GetRenderingAreaGranularityKHR(VkDevice, const VkRenderingAreaInfoKHR*, VkExtent2D* pGranularity);
VKAPI_ATTR void VKAPI_CALL sm_GetImageSubresourceLayout2KHR(VkDevice d, VkImage i, const VkImageSubresource2KHR* sr, VkSubresourceLayout2KHR* l);
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageSubresourceLayoutKHR(VkDevice, const VkDeviceImageSubresourceInfoKHR* info, VkSubresourceLayout2KHR* l);
VKAPI_ATTR void VKAPI_CALL sm_CmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexed(VkCommandBuffer cb, uint32_t idxc, uint32_t ic, uint32_t fidx, int32_t voff, uint32_t fi);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawMultiEXT( VkCommandBuffer cb, uint32_t drawCount, const VkMultiDrawInfoEXT* pVertexInfo, uint32_t instanceCount, uint32_t firstInstance, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawMultiIndexedEXT( VkCommandBuffer cb, uint32_t drawCount, const VkMultiDrawIndexedInfoEXT* pIndexInfo, uint32_t instanceCount, uint32_t firstInstance, uint32_t stride, const int32_t* pVertexOffset);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawMeshTasksEXT(VkCommandBuffer cb, uint32_t gx, uint32_t gy, uint32_t gz);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawMeshTasksIndirectEXT( VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawMeshTasksIndirectCountEXT( VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL sm_CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z);
VKAPI_ATTR void VKAPI_CALL sm_CmdDispatchIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o);
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBuffer(VkCommandBuffer cb, VkBuffer s, VkBuffer d, uint32_t n, const VkBufferCopy* r);
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageCopy* r);
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer s, VkImage d, VkImageLayout dl, uint32_t n, const VkBufferImageCopy* r);
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImageToBuffer(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkBuffer d, uint32_t n, const VkBufferImageCopy* r);
VKAPI_ATTR void VKAPI_CALL sm_CmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t v);
VKAPI_ATTR void VKAPI_CALL sm_CmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, const void* d);
VKAPI_ATTR void VKAPI_CALL sm_CmdClearColorImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue* c, uint32_t n, const VkImageSubresourceRange* r);
VKAPI_ATTR void VKAPI_CALL sm_CmdClearDepthStencilImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearDepthStencilValue* ds, uint32_t n, const VkImageSubresourceRange* r);
VKAPI_ATTR void VKAPI_CALL sm_CmdBlitImage( VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t regionCount, const VkImageBlit* regions, VkFilter filter);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetCullMode(VkCommandBuffer cb, VkCullModeFlags m);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetFrontFace(VkCommandBuffer cb, VkFrontFace f);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetPrimitiveTopology(VkCommandBuffer cb, VkPrimitiveTopology t);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetViewportWithCount(VkCommandBuffer cb, uint32_t count, const VkViewport* vps);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetScissorWithCount(VkCommandBuffer cb, uint32_t count, const VkRect2D* scs);
VKAPI_ATTR void VKAPI_CALL sm_CmdBindVertexBuffers2( VkCommandBuffer cb, uint32_t first, uint32_t count, const VkBuffer* bufs, const VkDeviceSize* offs, const VkDeviceSize* pSizes, const VkDeviceSize* pStrides);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthTestEnable(VkCommandBuffer cb, VkBool32 e);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthWriteEnable(VkCommandBuffer cb, VkBool32 e);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthCompareOp(VkCommandBuffer cb, VkCompareOp op);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBoundsTestEnable(VkCommandBuffer cb, VkBool32 e);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilTestEnable(VkCommandBuffer cb, VkBool32 e);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilOp(VkCommandBuffer cb, VkStencilFaceFlags mask, VkStencilOp failOp, VkStencilOp passOp, VkStencilOp depthFailOp, VkCompareOp cmpOp);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetRasterizerDiscardEnable(VkCommandBuffer cb, VkBool32 e);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBiasEnable(VkCommandBuffer cb, VkBool32 e);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetPrimitiveRestartEnable(VkCommandBuffer cb, VkBool32 e);
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginConditionalRenderingEXT(VkCommandBuffer cb, const VkConditionalRenderingBeginInfoEXT* info);
VKAPI_ATTR void VKAPI_CALL sm_CmdEndConditionalRenderingEXT(VkCommandBuffer cb);
VKAPI_ATTR void VKAPI_CALL sm_CmdBindTransformFeedbackBuffersEXT( VkCommandBuffer cb, uint32_t firstBinding, uint32_t bindingCount, const VkBuffer* pBuffers, const VkDeviceSize* pOffsets, const VkDeviceSize* pSizes);
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginTransformFeedbackEXT( VkCommandBuffer cb, uint32_t firstCounterBuffer, uint32_t counterBufferCount, const VkBuffer* pCounterBuffers, const VkDeviceSize* pCounterBufferOffsets);
VKAPI_ATTR void VKAPI_CALL sm_CmdEndTransformFeedbackEXT( VkCommandBuffer cb, uint32_t firstCounterBuffer, uint32_t counterBufferCount, const VkBuffer* pCounterBuffers, const VkDeviceSize* pCounterBufferOffsets);
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirectByteCountEXT( VkCommandBuffer cb, uint32_t instanceCount, uint32_t firstInstance, VkBuffer counterBuffer, VkDeviceSize counterBufferOffset, uint32_t counterOffset, uint32_t vertexStride);
VKAPI_ATTR void VKAPI_CALL sm_CmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo* di);
VKAPI_ATTR VkResult VKAPI_CALL sm_QueueSubmit2( VkQueue queue, uint32_t count, const VkSubmitInfo2* submits, VkFence fence);
VKAPI_ATTR void VKAPI_CALL sm_CmdPipelineBarrier( VkCommandBuffer cb, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS, VkDependencyFlags dep, uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs, uint32_t ibc, const VkImageMemoryBarrier* ibs);
bool sm_pack_bindless_mat_entry(SmDevice* dev, SmCommandBuffer* scb, const SmPipeline* pipe, SmBindlessMatEntry& out);
uint32_t sm_get_persistent_wgs(const SmDevice* dev = nullptr);
uint32_t sm_get_effective_sm_count(const SmDevice* dev);
uint32_t sm_get_pers_mask(const SmDevice* dev = nullptr);
bool sm_idx_reuse_enabled(const SmDevice* dev, uint32_t slot_idx = 0u);
void sm_bd_store_push(SmCommandBuffer* scb, SmBatchedDraw& d, const uint8_t* src, uint32_t sz);
uint64_t sm_compute_vs_run_key(const SmBatchedDraw& a, const uint8_t* push_base);
void sm_rings_try_reclaim(void* dev_ptr);
uint32_t sm_ring_alloc_range(SmDevice* dev, smrast::icd::MonotonicRing& ring, uint32_t count, bool contiguous = true);
uint32_t sm_ring_alloc_one(SmDevice* dev, smrast::icd::MonotonicRing& ring);
void sm_rings_record_submit(SmDevice* dev, SmQueue* q, VkFence fence, VkSemaphore tl_sem, uint64_t tl_val);
void sm_rings_on_fence_done(SmDevice* dev, VkFence fence);
void sm_rings_on_timeline_done(SmDevice* dev, VkSemaphore sem, uint64_t val);
void sm_rings_on_semaphore_destroy(SmDevice* dev, VkSemaphore sem);
void sm_rings_on_queue_idle(SmDevice* dev, SmQueue* q);
void sm_rings_on_device_idle(SmDevice* dev);
bool sm_rings_any_overflow(const SmDevice* dev);
void sm_rings_print_summary(const SmDevice* dev);
void sm_zero_peel_hdrs_buf(SmDevice* dev, VkCommandBuffer cb, VkBuffer ind_disp_buf);
void sm_wave_flush_one_wave(SmCommandBuffer* scb, uint32_t reason_code = 3u);
void sm_wave_flush_all(SmCommandBuffer* scb, uint32_t reason_code = 0u);
void sm_flush_one_batch(SmCommandBuffer* scb, SmDrawBatch& B);
void sm_flush_light_batch(SmCommandBuffer* scb);

// Restored internal cross-TU prototypes
void sm_release_pipeline_layout(SmDevice* dev, SmPipelineLayout* pl);
void sm_flush_draw_batch(SmCommandBuffer* scb, bool rotate_slot = true);
void sm_flush_mesh_wave(SmCommandBuffer* scb);
void sm_flush_pending_bda_copies(SmCommandBuffer* scb);
void sm_execute_draw_core(SmCommandBuffer* scb, uint32_t vert_or_idx_count, uint32_t instance_count,
                          uint32_t first_vert_or_idx, int32_t vertex_offset, uint32_t first_instance,
                          bool indexed, SmBuffer* indirect_buf, VkDeviceSize indirect_offset,
                          SmBuffer* count_buf = nullptr, VkDeviceSize count_offset = 0, uint32_t draw_idx = 0,
                          const SmMeshDrawArgs* mesh_args = nullptr);
void sm_execute_mdi_fast(SmCommandBuffer* scb, SmBuffer* sb, VkDeviceSize offset,
                         SmBuffer* ctb, VkDeviceSize countOff, uint32_t drawCount,
                         uint32_t stride, bool indexed);
void sm_flush_deferred_i2a(SmCommandBuffer* scb, uint32_t mask = 0xFFu);
void pack_clear_words(const VkClearColorValue& cv, VkFormat fmt, uint32_t out[4]);
void sm_sync_image_to_attach(SmCommandBuffer* scb, SmImage* img, VkImageLayout cur_layout, uint32_t mip = 0, uint32_t layer = 0);
void sm_cancel_pending_sync(SmCommandBuffer* scb, SmImage* img, bool color = true, bool stencil = false);
VKAPI_ATTR void VKAPI_CALL sm_DestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSampler(VkDevice d, const VkSamplerCreateInfo* ci, const VkAllocationCallbacks* a, VkSampler* s);
VKAPI_ATTR void VKAPI_CALL sm_DestroySampler(VkDevice d, VkSampler s, const VkAllocationCallbacks* a);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo* ci, const VkAllocationCallbacks*, VkShaderModule* out);
VKAPI_ATTR void VKAPI_CALL sm_DestroyShaderModule(VkDevice d, VkShaderModule m, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, const VkAllocationCallbacks*, VkDescriptorSetLayout* out);
VKAPI_ATTR void VKAPI_CALL sm_DestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout l, const VkAllocationCallbacks* a);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDescriptorPool(VkDevice d, const VkDescriptorPoolCreateInfo* ci, const VkAllocationCallbacks* a, VkDescriptorPool* p);
VKAPI_ATTR void VKAPI_CALL sm_DestroyDescriptorPool(VkDevice d, VkDescriptorPool p, const VkAllocationCallbacks* a);
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetDescriptorPool(VkDevice d, VkDescriptorPool p, VkDescriptorPoolResetFlags f);
VKAPI_ATTR VkResult VKAPI_CALL sm_AllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo* ai, VkDescriptorSet* s);
VKAPI_ATTR VkResult VKAPI_CALL sm_FreeDescriptorSets(VkDevice d, VkDescriptorPool p, uint32_t n, const VkDescriptorSet* s);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo* ci, const VkAllocationCallbacks*, VkPipelineLayout* out);
VKAPI_ATTR void VKAPI_CALL sm_DestroyPipelineLayout(VkDevice d, VkPipelineLayout l, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateRenderPass(VkDevice, const VkRenderPassCreateInfo* ci, const VkAllocationCallbacks*, VkRenderPass* out);
VKAPI_ATTR void VKAPI_CALL sm_DestroyRenderPass(VkDevice, VkRenderPass rp, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateFramebuffer(VkDevice, const VkFramebufferCreateInfo* ci, const VkAllocationCallbacks*, VkFramebuffer* out);
VKAPI_ATTR void VKAPI_CALL sm_DestroyFramebuffer(VkDevice, VkFramebuffer fb, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreatePipelineCache(VkDevice d, const VkPipelineCacheCreateInfo* ci, const VkAllocationCallbacks* a, VkPipelineCache* p);
VKAPI_ATTR void VKAPI_CALL sm_DestroyPipelineCache(VkDevice d, VkPipelineCache p, const VkAllocationCallbacks* a);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPipelineCacheData(VkDevice d, VkPipelineCache p, size_t* s, void* data);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateComputePipelines( VkDevice d, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo* cis, const VkAllocationCallbacks*, VkPipeline* outs);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateGraphicsPipelines( VkDevice d, VkPipelineCache, uint32_t count, const VkGraphicsPipelineCreateInfo* cis, const VkAllocationCallbacks*, VkPipeline* outs);
VKAPI_ATTR void VKAPI_CALL sm_DestroyPipeline(VkDevice d, VkPipeline p, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetCommandPool(VkDevice d, VkCommandPool p, VkCommandPoolResetFlags f);
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags f);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateFence(VkDevice d, const VkFenceCreateInfo* ci, const VkAllocationCallbacks* a, VkFence* f);
VKAPI_ATTR void VKAPI_CALL sm_DestroyFence(VkDevice d, VkFence f, const VkAllocationCallbacks* a);
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetFences(VkDevice d, uint32_t n, const VkFence* f);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetFenceStatus(VkDevice d, VkFence f);
VKAPI_ATTR VkResult VKAPI_CALL sm_WaitForFences(VkDevice d, uint32_t n, const VkFence* f, VkBool32 all, uint64_t t);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSemaphore(VkDevice d, const VkSemaphoreCreateInfo* ci, const VkAllocationCallbacks* a, VkSemaphore* s);
VKAPI_ATTR void VKAPI_CALL sm_DestroySemaphore(VkDevice d, VkSemaphore s, const VkAllocationCallbacks* a);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateEvent(VkDevice d, const VkEventCreateInfo* ci, const VkAllocationCallbacks* a, VkEvent* e);
VKAPI_ATTR void VKAPI_CALL sm_DestroyEvent(VkDevice d, VkEvent e, const VkAllocationCallbacks* a);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetEventStatus(VkDevice d, VkEvent e);
VKAPI_ATTR VkResult VKAPI_CALL sm_SetEvent(VkDevice d, VkEvent e);
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetEvent(VkDevice d, VkEvent e);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateQueryPool(VkDevice d, const VkQueryPoolCreateInfo* ci, const VkAllocationCallbacks* a, VkQueryPool* qp);
VKAPI_ATTR void VKAPI_CALL sm_DestroyQueryPool(VkDevice d, VkQueryPool qp, const VkAllocationCallbacks* a);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetQueryPoolResults(VkDevice d, VkQueryPool qp, uint32_t firstQuery, uint32_t count, size_t sz, void* data, VkDeviceSize stride, VkQueryResultFlags fl);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateBufferView(VkDevice d, const VkBufferViewCreateInfo* ci, const VkAllocationCallbacks* a, VkBufferView* bv);
VKAPI_ATTR void VKAPI_CALL sm_DestroyBufferView(VkDevice d, VkBufferView bv, const VkAllocationCallbacks* a);
VKAPI_ATTR void VKAPI_CALL sm_CmdResetQueryPool(VkCommandBuffer cb, VkQueryPool qp, uint32_t firstQuery, uint32_t queryCount);
VKAPI_ATTR void VKAPI_CALL sm_CmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits stage, VkQueryPool qp, uint32_t query);
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyQueryPoolResults( VkCommandBuffer cb, VkQueryPool qp, uint32_t firstQuery, uint32_t queryCount, VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize stride, VkQueryResultFlags flags);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetEvent(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags stage);
VKAPI_ATTR void VKAPI_CALL sm_CmdResetEvent(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags stage);
VKAPI_ATTR void VKAPI_CALL sm_CmdWaitEvents( VkCommandBuffer cb, uint32_t, const VkEvent*, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS, uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs, uint32_t ibc, const VkImageMemoryBarrier* ibs);
VKAPI_ATTR VkResult VKAPI_CALL sm_MergePipelineCaches(VkDevice, VkPipelineCache, uint32_t, const VkPipelineCache*);
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceMemoryCommitment(VkDevice, VkDeviceMemory, VkDeviceSize* pBytes);
VKAPI_ATTR void VKAPI_CALL sm_GetRenderAreaGranularity(VkDevice, VkRenderPass, VkExtent2D* g);
VKAPI_ATTR void VKAPI_CALL sm_GetImageSparseMemoryRequirements(VkDevice d, VkImage i, uint32_t* c, VkSparseImageMemoryRequirements* r);
VKAPI_ATTR VkResult VKAPI_CALL sm_QueueBindSparse(VkQueue q, uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo, VkFence fence);
VKAPI_ATTR VkResult VKAPI_CALL sm_SetDebugUtilsObjectNameEXT(VkDevice, const VkDebugUtilsObjectNameInfoEXT*);
VKAPI_ATTR VkResult VKAPI_CALL sm_SetDebugUtilsObjectTagEXT(VkDevice, const VkDebugUtilsObjectTagInfoEXT*);
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer, const VkDebugUtilsLabelEXT*);
VKAPI_ATTR void VKAPI_CALL sm_CmdEndDebugUtilsLabelEXT(VkCommandBuffer);
VKAPI_ATTR void VKAPI_CALL sm_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer, const VkDebugUtilsLabelEXT*);
VKAPI_ATTR void VKAPI_CALL sm_QueueBeginDebugUtilsLabelEXT(VkQueue, const VkDebugUtilsLabelEXT*);
VKAPI_ATTR void VKAPI_CALL sm_QueueEndDebugUtilsLabelEXT(VkQueue);
VKAPI_ATTR void VKAPI_CALL sm_QueueInsertDebugUtilsLabelEXT(VkQueue, const VkDebugUtilsLabelEXT*);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDebugUtilsMessengerEXT(VkInstance, const VkDebugUtilsMessengerCreateInfoEXT*, const VkAllocationCallbacks*, VkDebugUtilsMessengerEXT* m);
VKAPI_ATTR void VKAPI_CALL sm_DestroyDebugUtilsMessengerEXT(VkInstance, VkDebugUtilsMessengerEXT, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL sm_SubmitDebugUtilsMessageEXT(VkInstance, VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT*);
VKAPI_ATTR void VKAPI_CALL sm_CmdExecuteCommands(VkCommandBuffer cb, uint32_t count, const VkCommandBuffer* pSecondary);

// P2-4: VK_KHR_pipeline_executable_properties shader telemetry
void sm_dump_pipe_stats(SmDevice* dev, VkPipeline pipe, const char* tag, uint32_t seq_id, uint32_t mode, const char* name = nullptr);
void sm_print_shader_stats_summary();

#ifdef VK_EXT_descriptor_buffer
bool sm_init_desc_buf_engine(SmDevice* dev);
void sm_destroy_desc_buf_engine(SmDevice* dev);
bool sm_bind_gfx_db_stage(
    SmDevice* dev, SmCommandBuffer* scb, VkPipelineLayout layout, uint32_t sm_set_index,
    int stage_kind, const VkBuffer* bufs, uint32_t buf_count,
    int dyn_binding, uint32_t dyn_off, uint32_t dyn_range,
    VkImageView fs_sview, uint32_t eff_app_set_mask);
void sm_restore_comp_db_state(SmDevice* dev, SmCommandBuffer* scb);
#endif
