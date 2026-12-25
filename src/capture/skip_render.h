#pragma once
// skip_render.h — Tier-3 Pure-Simulation / Selective Log-Then-Drop Capture Mode
// (SMRAST_CALLLOG_SKIP_RENDER=1)
//
// During active capture recording (after optional warmup frames, NEVER during standby
// or SMSN01 snapshot export), drops non-side-effect GPU draw & raytracing execution
// AFTER logging the 100% bit-exact SmSecCmd into .smcl, while preserving:
//   - Fragment shaders with memory side effects (SSBO / BDA / StorageImage writes/atomics)
//   - Reusable / secondary command buffers (SIMULTANEOUS_USE or SECONDARY level)
//   - Active occlusion queries (either kept live when SPOOF_OCCLUSION=0, or dropped with
//     conservative non-zero visibility spoofing when SPOOF_OCCLUSION=1)
//   - All render passes, barriers, transfers, clears, AS builds, and compute dispatches.

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace smrast::capture {

enum class PipelineKeepReason : uint8_t {
    Drop = 0u,
    ShaderSideEffect = 1u,
    DepthPrepass = 2u,
};

struct SkipRenderConfig {
    bool enabled = false;          // SMRAST_CALLLOG_SKIP_RENDER (default 0)
    uint64_t warmup_frames = 0u;   // SMRAST_CALLLOG_SKIP_RENDER_WARMUP (default 0)
    bool spoof_occlusion = false;  // SMRAST_CALLLOG_SPOOF_OCCLUSION (default 1 when enabled)
    bool skip_raytrace = false;    // SMRAST_CALLLOG_SKIP_RAYTRACE (default 1 when enabled)
    bool keep_depth_only = false;  // SMRAST_CALLLOG_SKIP_RENDER_KEEP_DEPTH (default 1 when enabled)
    bool log_stats = false;        // SMRAST_CALLLOG_SKIP_RENDER_STATS (default 1 when enabled)
};

struct SkipRenderStats {
    uint64_t draws_logged = 0u;
    uint64_t draws_dropped = 0u;
    uint64_t draws_kept_fs_sidefx = 0u;
    uint64_t draws_kept_depth_prepass = 0u;
    uint64_t draws_kept_readback_rt = 0u;
    uint64_t draws_kept_occlusion = 0u;
    uint64_t draws_kept_reusable = 0u;
    uint64_t rt_logged = 0u;
    uint64_t rt_dropped = 0u;
    uint64_t occ_queries_spoofed = 0u;
};

// Detect Depth-Only Prepass graphics pipelines (writing depth with zero color writes) so
// UE4/UE5 HZB and FromSoft Hi-Z occlusion culling stay accurate under SMRAST_CALLLOG_SKIP_RENDER=1.
bool skip_render_pipeline_is_depth_only(const VkGraphicsPipelineCreateInfo* ci) noexcept;

// Parse SkipRenderConfig from process environment variables.
SkipRenderConfig parse_skip_render_config_from_env();

// Determine whether a command buffer is reusable across submits/frames and must NOT drop draws.
// A CB is reusable if SIMULTANEOUS_USE_BIT is set, or if it is a secondary CB without ONE_TIME_SUBMIT_BIT.
// Per-frame multi-threaded ONE_TIME_SUBMIT secondary CBs (without SIMULTANEOUS_USE_BIT) are droppable.
constexpr bool skip_render_cb_is_reusable(bool is_secondary, VkCommandBufferUsageFlags usage_flags) noexcept {
    if ((usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) != 0u) return true;
    if (is_secondary && (usage_flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) == 0u) return true;
    return false;
}

// Pure zero-dependency SPIR-V binary analyzer for ALL Graphics Shader stages (Vertex, TessControl,
// TessEval, Geometry, Fragment, TaskNV, MeshNV, TaskEXT, MeshEXT) memory/Xfb side effects.
// Returns true if any graphics entry point (or reachable callee) writes to StorageBuffer,
// PhysicalStorageBuffer, Uniform, StorageImage, CrossWorkgroup, Generic, or unknown pointers
// (via OpStore, OpCopyMemory*, mutating OpAtomic*, or OpImageWrite), or uses Transform Feedback
// (OpCapability TransformFeedback / OpExecutionMode Xfb).
// Fail-closed: returns true on null/malformed/truncated/unparseable SPIR-V.
bool spirv_module_has_gfx_side_effects(const uint32_t* code, size_t code_bytes);

// Back-compat alias for Fragment/Graphics side-effect check.
inline bool spirv_module_has_fs_side_effects(const uint32_t* code, size_t code_bytes) {
    return spirv_module_has_gfx_side_effects(code, code_bytes);
}

// Fill host buffer for vkGetQueryPoolResults on VK_QUERY_TYPE_OCCLUSION with conservative
// non-zero visibility (1) and optional availability (1).
bool skip_render_fill_spoofed_occlusion_results(
    uint32_t query_count, size_t data_size, void* pData,
    VkDeviceSize stride, VkQueryResultFlags flags);

// Emit conservative non-zero occlusion visibility (1 / avail=1) directly into dst_buffer
// via the underlying driver's vkCmdUpdateBuffer (not logged to .smcl).
// Returns true if handled via CmdUpdateBuffer; false if caller should fall back to driver copy.
bool skip_render_cmd_spoof_occlusion_copy(
    PFN_vkCmdUpdateBuffer fn_cmd_update_buffer,
    VkCommandBuffer cb, uint32_t query_count,
    VkBuffer dst_buffer, VkDeviceSize dst_offset,
    VkDeviceSize stride, VkQueryResultFlags flags);

class SkipRenderController {
public:
    struct SnapshotGuard {
        explicit SnapshotGuard(SkipRenderController& ctrl) : ctrl_(ctrl) {
            ctrl_.set_snapshot_in_progress(true);
        }
        ~SnapshotGuard() {
            ctrl_.set_snapshot_in_progress(false);
        }
        SnapshotGuard(const SnapshotGuard&) = delete;
        SnapshotGuard& operator=(const SnapshotGuard&) = delete;
    private:
        SkipRenderController& ctrl_;
    };

    void init_from_env();
    void configure(const SkipRenderConfig& cfg);

    SkipRenderConfig config() const;

    bool is_enabled() const noexcept {
        return enabled_.load(std::memory_order_relaxed);
    }

    // Fast lock-free check used on draw/raytrace hot paths.
    // True iff enabled && recording && !snapshot_in_progress && recorded_frames >= warmup_frames.
    bool is_active() const noexcept {
        return active_.load(std::memory_order_acquire);
    }

    bool spoof_occlusion_enabled() const noexcept {
        return spoof_occlusion_.load(std::memory_order_relaxed);
    }

    bool skip_raytrace_enabled() const noexcept {
        return skip_raytrace_.load(std::memory_order_relaxed);
    }

    bool keep_depth_only_enabled() const noexcept {
        return keep_depth_only_.load(std::memory_order_relaxed);
    }

    // Lifecycle transitions (driven by calllog_state / calllog_submit)
    void on_recording_start();
    void on_recording_stop(uint64_t frame_id);
    void on_frame_presented(uint64_t clip_frame_id);
    void set_snapshot_in_progress(bool in_progress);
    void on_destroy_device(VkDevice dev);

    // Shader module & graphics pipeline side-effect tracking
    void on_create_shader_module(VkDevice dev, VkShaderModule mod,
                                 const uint32_t* code, size_t code_bytes);
    void on_destroy_shader_module(VkDevice dev, VkShaderModule mod);
    bool module_has_gfx_side_effects(VkDevice dev, VkShaderModule mod) const;
    bool module_has_fs_side_effects(VkDevice dev, VkShaderModule mod) const {
        return module_has_gfx_side_effects(dev, mod);
    }

    void on_create_graphics_pipeline(VkDevice dev, VkPipeline pipe,
                                     const VkGraphicsPipelineCreateInfo* ci);
    void on_destroy_pipeline(VkDevice dev, VkPipeline pipe);
    bool pipeline_keep_live(VkDevice dev, VkPipeline pipe) const;
    PipelineKeepReason pipeline_keep_reason(VkDevice dev, VkPipeline pipe) const;

    // Occlusion query pool tracking
    void on_create_query_pool(VkDevice dev, VkQueryPool qp, VkQueryType query_type);
    void on_destroy_query_pool(VkDevice dev, VkQueryPool qp);
    bool is_occlusion_query_pool(VkDevice dev, VkQueryPool qp) const;
    void on_begin_occlusion_query(VkDevice dev, VkQueryPool qp);
    void on_reset_query_pool(VkDevice dev, VkQueryPool qp);
    bool should_spoof_occlusion_pool(VkDevice dev, VkQueryPool qp) const;

    // Causal Color-RT Readback tracker (preserves GPU->CPU readback RTs such as UE4 FHZBOcclusionTester)
    void on_allocate_memory(VkDevice dev, VkDeviceMemory mem, bool is_host_visible);
    void on_free_memory(VkDevice dev, VkDeviceMemory mem);
    void on_bind_buffer_memory(VkDevice dev, VkBuffer buf, VkDeviceMemory mem);
    void on_destroy_buffer(VkDevice dev, VkBuffer buf);
    void on_create_image_view(VkDevice dev, VkImageView view, VkImage img);
    void on_destroy_image_view(VkDevice dev, VkImageView view);
    void on_create_framebuffer(VkDevice dev, VkFramebuffer fb, const VkFramebufferCreateInfo* ci);
    void on_destroy_framebuffer(VkDevice dev, VkFramebuffer fb);
    void on_destroy_image(VkDevice dev, VkImage img);
    void mark_image_readback_rt(VkDevice dev, VkImage img);
    bool is_image_readback_rt(VkDevice dev, VkImage img) const;
    void on_copy_image_to_buffer(VkDevice dev, VkImage src_img, VkBuffer dst_buf);
    bool framebuffer_targets_readback_rt(VkDevice dev, VkFramebuffer fb) const;
    bool render_pass_targets_readback_rt(VkDevice dev, const VkRenderPassBeginInfo* rbi) const;
    bool rendering_targets_readback_rt(VkDevice dev, const VkRenderingInfo* ri) const;

    // Lock-free per-draw & per-raytrace drop decisions (updates stats atomically)
    bool should_drop_draw(bool is_reusable, PipelineKeepReason bound_gfx_keep_reason,
                          uint32_t active_occ_queries, bool rp_keep_live = false);
    bool should_drop_draw(bool is_reusable, bool bound_gfx_keep_live,
                          uint32_t active_occ_queries, bool rp_keep_live = false);
    bool should_drop_raytrace(bool is_reusable);
    void record_occ_spoofed(uint64_t count = 1u);

    SkipRenderStats stats() const;
    void reset_stats();
    void log_stats_summary(const char* tag, uint64_t frame_id) const;

private:
    struct DevObjKey {
        uint64_t dev = 0u;
        uint64_t obj = 0u;
        bool operator==(const DevObjKey& o) const noexcept {
            return dev == o.dev && obj == o.obj;
        }
    };
    struct DevObjKeyHash {
        size_t operator()(const DevObjKey& k) const noexcept {
            uint64_t h = k.obj * 0x9E3779B97F4A7C15ull;
            h ^= k.dev + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            return static_cast<size_t>(h);
        }
    };
    struct QueryPoolInfo {
        VkQueryType type = VK_QUERY_TYPE_OCCLUSION;
        bool touched_while_skipping = false;
    };

    static DevObjKey make_key(VkDevice dev, uint64_t obj) noexcept {
        return DevObjKey{reinterpret_cast<uint64_t>(dev), obj};
    }

    void recompute_active_locked();

    mutable std::shared_mutex state_mtx_;
    SkipRenderConfig cfg_{};
    bool recording_ = false;
    bool snapshot_in_progress_ = false;
    uint64_t recorded_frames_ = 0u;

    std::atomic<bool> enabled_{false};
    std::atomic<bool> active_{false};
    std::atomic<bool> spoof_occlusion_{false};
    std::atomic<bool> skip_raytrace_{false};
    std::atomic<bool> keep_depth_only_{false};
    std::atomic<bool> log_stats_{false};

    mutable std::shared_mutex obj_mtx_;
    std::unordered_map<DevObjKey, bool, DevObjKeyHash> module_gfx_side_effects_;
    std::unordered_map<DevObjKey, PipelineKeepReason, DevObjKeyHash> pipeline_keep_live_;

    mutable std::shared_mutex qp_mtx_;
    std::unordered_map<DevObjKey, QueryPoolInfo, DevObjKeyHash> query_pools_;

    mutable std::shared_mutex rt_mtx_;
    std::unordered_map<DevObjKey, bool, DevObjKeyHash> mem_host_visible_;
    std::unordered_map<DevObjKey, bool, DevObjKeyHash> buf_host_visible_;
    std::unordered_map<DevObjKey, VkImage, DevObjKeyHash> iview_to_img_;
    std::unordered_map<DevObjKey, std::vector<VkImage>, DevObjKeyHash> fb_images_;
    std::unordered_set<DevObjKey, DevObjKeyHash> readback_rt_imgs_;
    std::atomic<uint32_t> readback_rt_count_{0u};

    std::atomic<uint64_t> draws_logged_{0u};
    std::atomic<uint64_t> draws_dropped_{0u};
    std::atomic<uint64_t> draws_kept_fs_sidefx_{0u};
    std::atomic<uint64_t> draws_kept_depth_prepass_{0u};
    std::atomic<uint64_t> draws_kept_readback_rt_{0u};
    std::atomic<uint64_t> draws_kept_occlusion_{0u};
    std::atomic<uint64_t> draws_kept_reusable_{0u};
    std::atomic<uint64_t> rt_logged_{0u};
    std::atomic<uint64_t> rt_dropped_{0u};
    std::atomic<uint64_t> occ_queries_spoofed_{0u};
};

// Process-wide singleton used by VK_LAYER_SMRAST_calllog.
SkipRenderController& skip_render();

// Convenience predicate matching spec naming.
inline bool sm_calllog_skip_render_active() noexcept {
    return skip_render().is_active();
}

} // namespace smrast::capture
