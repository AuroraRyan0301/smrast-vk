#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>

namespace smrast {

// Pure per-command-buffer compute state deduplication and conservative consecutive
// pipeline-barrier coalescing filter for the SW ICD backend command stream.
struct BackendCbFilterState {
    static constexpr uint32_t MAX_DS_SETS = 8u;

    VkPipeline bound_pipe = VK_NULL_HANDLE;
    VkPipelineLayout bound_ds_layout = VK_NULL_HANDLE;
    VkDescriptorSet bound_ds[MAX_DS_SETS] = {};
    bool bound_ds_has_dyn[MAX_DS_SETS] = {};

    bool pend_bar_active = false;
    VkPipelineStageFlags pend_src_stage = 0u;
    VkPipelineStageFlags pend_dst_stage = 0u;
    VkAccessFlags pend_src_access = 0u;
    VkAccessFlags pend_dst_access = 0u;

    uint64_t pipe_total = 0ull;
    uint64_t pipe_elided = 0ull;
    uint64_t ds_total = 0ull;
    uint64_t ds_elided = 0ull;
    uint64_t bar_total = 0ull;
    uint64_t bar_elided = 0ull;

    void reset_state() noexcept {
        bound_pipe = VK_NULL_HANDLE;
        bound_ds_layout = VK_NULL_HANDLE;
        for (uint32_t i = 0; i < MAX_DS_SETS; ++i) {
            bound_ds[i] = VK_NULL_HANDLE;
            bound_ds_has_dyn[i] = false;
        }
        pend_bar_active = false;
        pend_src_stage = 0u;
        pend_dst_stage = 0u;
        pend_src_access = 0u;
        pend_dst_access = 0u;
    }

    void invalidate_ds() noexcept {
        bound_ds_layout = VK_NULL_HANDLE;
        for (uint32_t i = 0; i < MAX_DS_SETS; ++i) {
            bound_ds[i] = VK_NULL_HANDLE;
            bound_ds_has_dyn[i] = false;
        }
    }

    bool should_emit_bind_pipeline(VkPipelineBindPoint bp, VkPipeline pipe) noexcept {
        pipe_total++;
        if (bp != VK_PIPELINE_BIND_POINT_COMPUTE) return true;
        if (pipe != VK_NULL_HANDLE && pipe == bound_pipe) {
            pipe_elided++;
            return false;
        }
        bound_pipe = pipe;
        return true;
    }

    bool should_emit_bind_ds(VkPipelineBindPoint bp, VkPipelineLayout layout,
                             uint32_t firstSet, uint32_t dsCount,
                             const VkDescriptorSet* pDS, uint32_t dynOffCount) noexcept {
        ds_total++;
        if (bp != VK_PIPELINE_BIND_POINT_COMPUTE || dsCount == 0u || !pDS) {
            return true;
        }
        if (firstSet + dsCount > MAX_DS_SETS) {
            invalidate_ds();
            return true;
        }
        if (dynOffCount == 0u && layout != VK_NULL_HANDLE && layout == bound_ds_layout) {
            bool all_same = true;
            for (uint32_t i = 0; i < dsCount; ++i) {
                const uint32_t s = firstSet + i;
                if (bound_ds_has_dyn[s] || bound_ds[s] != pDS[i] || pDS[i] == VK_NULL_HANDLE) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                ds_elided++;
                return false;
            }
            for (uint32_t i = 0; i < dsCount; ++i) {
                const uint32_t s = firstSet + i;
                bound_ds[s] = pDS[i];
                bound_ds_has_dyn[s] = false;
            }
            return true;
        }
        // Layout changed or dynamic offsets present: conservatively clear other sets on layout change.
        if (layout != bound_ds_layout) {
            invalidate_ds();
            bound_ds_layout = layout;
        }
        for (uint32_t i = 0; i < dsCount; ++i) {
            const uint32_t s = firstSet + i;
            if (dynOffCount > 0u) {
                bound_ds[s] = VK_NULL_HANDLE;
                bound_ds_has_dyn[s] = true;
            } else {
                bound_ds[s] = pDS[i];
                bound_ds_has_dyn[s] = false;
            }
        }
        return true;
    }

    void on_push_constants(VkPipelineLayout layout) noexcept {
        // Per Vulkan spec §14.2.2, push constants with an incompatible layout disturb bound DS.
        if (bound_ds_layout != VK_NULL_HANDLE && layout != bound_ds_layout) {
            invalidate_ds();
        }
    }

    void on_push_descriptor_set(VkPipelineBindPoint bp, VkPipelineLayout layout, uint32_t set) noexcept {
        if (bp != VK_PIPELINE_BIND_POINT_COMPUTE) return;
        if (layout != bound_ds_layout) {
            invalidate_ds();
            bound_ds_layout = layout;
        }
        if (set < MAX_DS_SETS) {
            bound_ds[set] = VK_NULL_HANDLE;
            bound_ds_has_dyn[set] = false;
        }
    }

    void on_cu_launch() noexcept {
        // NVX CUDA kernel launch may disturb internal driver compute bindings.
        bound_pipe = VK_NULL_HANDLE;
        invalidate_ds();
    }

    template <typename EmitFn>
    void flush_barrier(EmitFn&& emit_fn) {
        if (!pend_bar_active) return;
        const VkPipelineStageFlags ss = pend_src_stage;
        const VkPipelineStageFlags ds = pend_dst_stage;
        const VkAccessFlags sa = pend_src_access;
        const VkAccessFlags da = pend_dst_access;
        pend_bar_active = false;
        pend_src_stage = 0u;
        pend_dst_stage = 0u;
        pend_src_access = 0u;
        pend_dst_access = 0u;
        if (sa != 0u || da != 0u) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sa, da};
            emit_fn(ss, ds, 0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
        } else {
            emit_fn(ss, ds, 0u, 0u, nullptr, 0u, nullptr, 0u, nullptr);
        }
    }

    template <typename EmitFn>
    void on_pipeline_barrier(VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
                             VkDependencyFlags dep,
                             uint32_t mbc, const VkMemoryBarrier* mbs,
                             uint32_t bbc, const VkBufferMemoryBarrier* bbs,
                             uint32_t ibc, const VkImageMemoryBarrier* ibs,
                             EmitFn&& emit_fn) {
        bar_total++;
        const bool simple_mem = (dep == 0u && bbc == 0u && ibc == 0u &&
                                 (mbc == 0u || (mbc == 1u && mbs != nullptr && mbs[0].pNext == nullptr)));
        if (simple_mem) {
            if (pend_bar_active) bar_elided++;
            pend_bar_active = true;
            pend_src_stage |= srcS;
            pend_dst_stage |= dstS;
            if (mbc == 1u) {
                pend_src_access |= mbs[0].srcAccessMask;
                pend_dst_access |= mbs[0].dstAccessMask;
            }
            return;
        }
        // Merge pending pure-memory barrier directly into an incoming buffer/image barrier when safe.
        if (pend_bar_active && dep == 0u && (mbc == 0u || (mbc == 1u && mbs != nullptr && mbs[0].pNext == nullptr))) {
            const VkPipelineStageFlags mss = pend_src_stage | srcS;
            const VkPipelineStageFlags mds = pend_dst_stage | dstS;
            const VkAccessFlags msa = pend_src_access | (mbc == 1u ? mbs[0].srcAccessMask : 0u);
            const VkAccessFlags mda = pend_dst_access | (mbc == 1u ? mbs[0].dstAccessMask : 0u);
            pend_bar_active = false;
            pend_src_stage = 0u;
            pend_dst_stage = 0u;
            pend_src_access = 0u;
            pend_dst_access = 0u;
            bar_elided++;
            if (msa != 0u || mda != 0u) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, msa, mda};
                emit_fn(mss, mds, 0u, 1u, &mb, bbc, bbs, ibc, ibs);
            } else {
                emit_fn(mss, mds, 0u, 0u, nullptr, bbc, bbs, ibc, ibs);
            }
            return;
        }
        flush_barrier(emit_fn);
        emit_fn(srcS, dstS, dep, mbc, mbs, bbc, bbs, ibc, ibs);
    }
};

} // namespace smrast
