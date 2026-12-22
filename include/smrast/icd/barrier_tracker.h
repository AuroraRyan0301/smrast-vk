#pragma once

// ============================================================================
// barrier_tracker.h — Explicit Per-Command-Buffer Barrier & Hazard Tracker
//
// Replaces 17 scattered boolean/array dirty fields on SmCommandBuffer and
// duplicated image/buffer overlap & post-barrier clearing logic across
// smrast_cmdbuf.cpp, smrast_cmdbuf_draw.cpp, and smrast_cmdbuf_sync.cpp.
//
// Zero Vulkan-header dependency so every RAW/WAW/WAR transition can be unit-
// tested directly under ASan/TSan/-Werror.
// ============================================================================

#include <cstdint>

namespace smrast::icd {

enum StageBit : uint8_t {
    kStageNone     = 0u,
    kStageCompute  = 1u << 0,
    kStageTransfer = 1u << 1,
    kStageIndirect = 1u << 2,
    kStageAllGpu   = kStageCompute | kStageTransfer | kStageIndirect,
};

struct PlannedBarrier {
    bool    emit = false;
    uint8_t src_stages = kStageNone; // subset of kStageCompute | kStageTransfer
    uint8_t dst_stages = kStageNone; // subset of kStageCompute | kStageTransfer | kStageIndirect
};

struct TrackedImgMem {
    uint64_t mem_key = 0ULL;
    uint64_t m0      = 0ULL;
    uint64_t m1      = 0ULL;

    bool overlaps(const TrackedImgMem& o) const noexcept {
        return mem_key != 0ULL && mem_key == o.mem_key && m0 < o.m1 && o.m0 < m1;
    }
};

struct TrackedImgSub {
    const void*   img = nullptr;
    uint16_t      mip = 0xFFFFu; // 0xFFFF = all mips
    uint16_t      lay = 0xFFFFu; // 0xFFFF = all layers
    TrackedImgMem mem{};

    bool overlaps(const void* other, uint32_t m0, uint32_t mc, uint32_t l0, uint32_t lc,
                  const TrackedImgMem* other_mem = nullptr) const noexcept {
        if (img == other) {
            if (mip != 0xFFFFu && (mip < m0 || mip >= m0 + mc)) return false;
            if (lay != 0xFFFFu && (lay < l0 || lay >= l0 + lc)) return false;
            return true;
        }
        return other_mem && mem.overlaps(*other_mem);
    }
};

struct TrackedRdImg {
    const void*   img = nullptr;
    TrackedImgMem mem{};

    bool conflicts(const void* other, const TrackedImgMem* other_mem = nullptr) const noexcept {
        if (img == other) return true;
        return other_mem && mem.overlaps(*other_mem);
    }
};

struct BarrierTracker {
    static constexpr uint32_t kMaxCompWrImgs = 32u;
    static constexpr uint32_t kMaxCompRdImgs = 64u;
    static constexpr uint32_t kMaxXferWrBufs = 8u;

    uint8_t comp_dirty   = kStageAllGpu; // consumers that haven't seen prior compute writes
    uint8_t xfer_dirty   = kStageAllGpu; // consumers that haven't seen prior transfer writes
    uint8_t deferred_dst = kStageNone;   // deferred TRANSFER | INDIRECT dst stages from ALL_COMMANDS barriers

    bool comp_emulated_xfer = false;     // Compute BDA copy emulated a TRANSFER write since last full comp sync
    bool bda_copy_need_bar  = true;      // pending COMPUTE->TRANSFER before next CopyBufBDA

    // Fine-grained transfer buffer tracking (for quad/clear barrier elision)
    uint64_t xfer_wr_bufs[kMaxXferWrBufs] = {};
    uint32_t xfer_wr_buf_cnt = 0u;
    bool     xfer_img_dirty = true;
    bool     xfer_buf_overflow = true;

    // Fine-grained compute image/SSBO tracking (for RG barrier elision)
    TrackedImgSub comp_wr_imgs[kMaxCompWrImgs] = {};
    uint32_t      comp_wr_cnt = 0u;
    TrackedRdImg  comp_rd_imgs[kMaxCompRdImgs] = {};
    uint32_t      comp_rd_cnt = 0u;
    bool          comp_img_unknown = true;
    bool          comp_ssbo_dirty = true;

    // Diagnostics
    uint64_t stat_emitted = 0ull;
    uint64_t stat_elided  = 0ull;

    void reset_dirty() noexcept;

    // Queries
    bool comp_for(uint8_t st) const noexcept { return (comp_dirty & st) != 0u; }
    bool xfer_for(uint8_t st) const noexcept { return (xfer_dirty & st) != 0u; }
    bool has_xfer_any() const noexcept { return xfer_dirty != kStageNone; }
    bool has_comp_any() const noexcept { return comp_dirty != kStageNone; }
    bool xfer_hits_buf(uint64_t buf_key) const noexcept;

    // Returns true if `img` subrange [m0..m0+mc, l0..l0+lc) conflicts (RAW/WAW,
    // and optionally WAR when `check_war` is true) with tracked compute accesses.
    // Returns true conservatively if `comp_img_unknown` is set.
    bool has_comp_img_conflict(const void* img, uint32_t m0, uint32_t mc,
                               uint32_t l0, uint32_t lc, bool check_war,
                               const TrackedImgMem* mem = nullptr) const noexcept;

    // Returns true if any write/read image in a clear/quad conflicts with tracked
    // compute accesses or SSBO/transfer hazards.
    bool has_quad_conflict(const void* const* wr_imgs, const uint16_t* wr_mips,
                           const uint16_t* wr_lays, uint32_t wr_cnt,
                           const void* const* rd_imgs, uint32_t rd_cnt,
                           bool reads_ssbo,
                           const TrackedImgMem* wr_mems = nullptr,
                           const TrackedImgMem* rd_mems = nullptr) const noexcept;

    // Recording mutations
    void mark_comp() noexcept;
    void mark_comp_tracked(const void* const* wr_imgs, const uint16_t* wr_mips,
                           const uint16_t* wr_lays, uint32_t wr_cnt,
                           const void* const* rd_imgs, uint32_t rd_cnt,
                           bool wrote_ssbo = false,
                           const TrackedImgMem* wr_mems = nullptr,
                           const TrackedImgMem* rd_mems = nullptr) noexcept;
    void mark_comp_emulated_xfer() noexcept { comp_emulated_xfer = true; mark_comp(); }
    void mark_xfer() noexcept;
    void mark_xfer_buf(uint64_t buf_key) noexcept;

    void clear_comp_img_track() noexcept;
    void clear_xfer_comp() noexcept;
    void clear_xfer_all_except_ind() noexcept;
    void clear_comp_for_xfer() noexcept {
        comp_dirty &= static_cast<uint8_t>(~kStageTransfer);
        prune_satisfied_deferred();
    }

    void defer_dst(uint8_t stages) noexcept {
        deferred_dst |= static_cast<uint8_t>(stages & (kStageTransfer | kStageIndirect));
        if ((stages & kStageTransfer) != 0u) bda_copy_need_bar = true;
    }

    // Barrier planning (updates internal dirty state atomically with the plan;
    // caller MUST emit the returned VkMemoryBarrier iff result.emit is true).
    PlannedBarrier plan_compute_barrier() noexcept;
    PlannedBarrier plan_xfer_to_compute(bool include_indirect = false) noexcept;
    PlannedBarrier plan_pure_compute() noexcept;
    PlannedBarrier plan_bin_to_indirect() noexcept;
    PlannedBarrier plan_compute_ready() noexcept;
    PlannedBarrier plan_draw_end() noexcept;
    PlannedBarrier plan_flush_deferred_xfer() noexcept;
    PlannedBarrier plan_flush_deferred_ind() noexcept;
    PlannedBarrier plan_flush_deferred_end_cb() noexcept;

    // Updates state after an external barrier (vkCmdPipelineBarrier / Barrier2
    // or inline layout transition) was already submitted to the backend CB.
    void on_external_barrier(bool s_comp, bool s_xfer,
                             bool d_comp_rw, bool d_xfer_rw, bool d_ind_r,
                             bool has_dst_transfer, bool has_memory_barrier) noexcept;

private:
    void prune_satisfied_deferred() noexcept {
        if (!comp_for(kStageTransfer) && !xfer_for(kStageTransfer))
            deferred_dst &= static_cast<uint8_t>(~kStageTransfer);
        if (!comp_for(kStageIndirect) && !xfer_for(kStageIndirect))
            deferred_dst &= static_cast<uint8_t>(~kStageIndirect);
        if (comp_dirty == kStageNone) comp_emulated_xfer = false;
    }
};

} // namespace smrast::icd
