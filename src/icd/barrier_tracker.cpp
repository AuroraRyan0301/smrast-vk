#include "smrast/icd/barrier_tracker.h"

namespace smrast::icd {

void BarrierTracker::reset_dirty() noexcept {
    comp_dirty = kStageAllGpu;
    xfer_dirty = kStageAllGpu;
    deferred_dst = kStageNone;
    comp_emulated_xfer = false;
    bda_copy_need_bar = true;
    xfer_wr_buf_cnt = 0u;
    xfer_img_dirty = true;
    xfer_buf_overflow = true;
    comp_wr_cnt = 0u;
    comp_rd_cnt = 0u;
    comp_img_unknown = true;
    comp_ssbo_dirty = true;
}

bool BarrierTracker::xfer_hits_buf(uint64_t buf_key) const noexcept {
    if (!xfer_for(kStageCompute)) return false;
    if (xfer_img_dirty || xfer_buf_overflow) return true;
    for (uint32_t i = 0u; i < xfer_wr_buf_cnt; ++i) {
        if (xfer_wr_bufs[i] == buf_key) return true;
    }
    return false;
}

bool BarrierTracker::has_comp_img_conflict(const void* img, uint32_t m0, uint32_t mc,
                                           uint32_t l0, uint32_t lc, bool check_war,
                                           const TrackedImgMem* mem) const noexcept {
    if (comp_img_unknown) return true;
    for (uint32_t i = 0u; i < comp_wr_cnt; ++i) {
        if (comp_wr_imgs[i].overlaps(img, m0, mc, l0, lc, mem)) return true;
    }
    if (check_war) {
        for (uint32_t i = 0u; i < comp_rd_cnt; ++i) {
            if (comp_rd_imgs[i].conflicts(img, mem)) return true;
        }
    }
    return false;
}

bool BarrierTracker::has_quad_conflict(const void* const* wr_imgs, const uint16_t* wr_mips,
                                       const uint16_t* wr_lays, uint32_t wr_cnt,
                                       const void* const* rd_imgs, uint32_t rd_cnt,
                                       bool reads_ssbo,
                                       const TrackedImgMem* wr_mems,
                                       const TrackedImgMem* rd_mems) const noexcept {
    if (comp_img_unknown || (comp_ssbo_dirty && reads_ssbo)) return true;
    if (!comp_for(kStageCompute)) return false;
    for (uint32_t i = 0u; i < comp_wr_cnt; ++i) {
        const auto& w = comp_wr_imgs[i];
        for (uint32_t wi = 0u; wi < wr_cnt; ++wi) {
            const uint32_t m0 = wr_mips ? wr_mips[wi] : 0u;
            const uint32_t l0 = wr_lays ? wr_lays[wi] : 0u;
            if (w.overlaps(wr_imgs[wi], m0, 1u, l0, 1u, wr_mems ? &wr_mems[wi] : nullptr)) return true;
        }
        for (uint32_t ri = 0u; ri < rd_cnt; ++ri) {
            if (w.img == rd_imgs[ri] || (rd_mems && w.mem.overlaps(rd_mems[ri]))) return true;
        }
    }
    for (uint32_t r = 0u; r < comp_rd_cnt; ++r) {
        for (uint32_t wi = 0u; wi < wr_cnt; ++wi) {
            if (comp_rd_imgs[r].conflicts(wr_imgs[wi], wr_mems ? &wr_mems[wi] : nullptr)) return true;
        }
    }
    return false;
}

void BarrierTracker::clear_comp_img_track() noexcept {
    comp_wr_cnt = 0u;
    comp_rd_cnt = 0u;
    comp_img_unknown = false;
    comp_ssbo_dirty = false;
}

void BarrierTracker::clear_xfer_comp() noexcept {
    xfer_dirty &= static_cast<uint8_t>(~kStageCompute);
    xfer_wr_buf_cnt = 0u;
    xfer_img_dirty = false;
    xfer_buf_overflow = false;
}

void BarrierTracker::clear_xfer_all_except_ind() noexcept {
    clear_xfer_comp();
    xfer_dirty &= static_cast<uint8_t>(~kStageTransfer);
}

void BarrierTracker::mark_comp() noexcept {
    comp_dirty |= kStageAllGpu;
    comp_img_unknown = true;
    comp_ssbo_dirty = true;
}

void BarrierTracker::mark_comp_tracked(const void* const* wr_imgs, const uint16_t* wr_mips,
                                       const uint16_t* wr_lays, uint32_t wr_cnt,
                                       const void* const* rd_imgs, uint32_t rd_cnt,
                                       bool wrote_ssbo,
                                       const TrackedImgMem* wr_mems,
                                       const TrackedImgMem* rd_mems) noexcept {
    comp_dirty |= kStageAllGpu;
    if (wrote_ssbo) comp_ssbo_dirty = true;
    if (comp_img_unknown) return;
    for (uint32_t i = 0u; i < wr_cnt; ++i) {
        const void* wi = wr_imgs[i];
        if (!wi) continue;
        const uint16_t wm = wr_mips ? wr_mips[i] : 0xFFFFu;
        const uint16_t wl = wr_lays ? wr_lays[i] : 0xFFFFu;
        const TrackedImgMem wmem = wr_mems ? wr_mems[i] : TrackedImgMem{};
        bool seen = false;
        for (uint32_t j = 0u; j < comp_wr_cnt; ++j) {
            if (comp_wr_imgs[j].img == wi && comp_wr_imgs[j].mip == wm && comp_wr_imgs[j].lay == wl) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            if (comp_wr_cnt < kMaxCompWrImgs) comp_wr_imgs[comp_wr_cnt++] = {wi, wm, wl, wmem};
            else { comp_img_unknown = true; return; }
        }
    }
    for (uint32_t i = 0u; i < rd_cnt; ++i) {
        const void* ri = rd_imgs[i];
        if (!ri) continue;
        const TrackedImgMem rmem = rd_mems ? rd_mems[i] : TrackedImgMem{};
        bool seen = false;
        for (uint32_t j = 0u; j < comp_rd_cnt; ++j) {
            if (comp_rd_imgs[j].img == ri) { seen = true; break; }
        }
        if (!seen) {
            if (comp_rd_cnt < kMaxCompRdImgs) comp_rd_imgs[comp_rd_cnt++] = {ri, rmem};
            else { comp_img_unknown = true; return; }
        }
    }
}

void BarrierTracker::mark_xfer() noexcept {
    xfer_dirty |= kStageAllGpu;
    bda_copy_need_bar = true;
    xfer_img_dirty = true;
    xfer_buf_overflow = true;
}

void BarrierTracker::mark_xfer_buf(uint64_t buf_key) noexcept {
    xfer_dirty |= kStageAllGpu;
    bda_copy_need_bar = true;
    if (buf_key == 0ull) { xfer_buf_overflow = true; return; }
    for (uint32_t i = 0u; i < xfer_wr_buf_cnt; ++i) {
        if (xfer_wr_bufs[i] == buf_key) return;
    }
    if (xfer_wr_buf_cnt < kMaxXferWrBufs) xfer_wr_bufs[xfer_wr_buf_cnt++] = buf_key;
    else xfer_buf_overflow = true;
}

PlannedBarrier BarrierTracker::plan_compute_barrier() noexcept {
    const bool c_dirty = comp_for(kStageCompute | kStageTransfer);
    const bool x_dirty = xfer_for(kStageCompute | kStageTransfer);
    if (!c_dirty && !x_dirty) {
        ++stat_elided;
        return {};
    }
    PlannedBarrier pb{};
    pb.emit = true;
    if (c_dirty) pb.src_stages |= kStageCompute;
    if (x_dirty) pb.src_stages |= kStageTransfer;
    pb.dst_stages = static_cast<uint8_t>(kStageCompute | kStageTransfer);
    comp_dirty &= static_cast<uint8_t>(~(kStageCompute | kStageTransfer));
    clear_xfer_all_except_ind();
    clear_comp_img_track();
    prune_satisfied_deferred();
    ++stat_emitted;
    return pb;
}

PlannedBarrier BarrierTracker::plan_xfer_to_compute(bool include_indirect) noexcept {
    const bool need_ind = include_indirect && xfer_for(kStageIndirect);
    if (!xfer_for(kStageCompute) && !need_ind) {
        ++stat_elided;
        return {};
    }
    const bool inc_c = comp_for(kStageCompute);
    PlannedBarrier pb{};
    pb.emit = true;
    pb.src_stages = static_cast<uint8_t>(kStageTransfer | (inc_c ? kStageCompute : kStageNone));
    pb.dst_stages = static_cast<uint8_t>(kStageCompute | (include_indirect ? kStageIndirect : kStageNone));
    clear_xfer_comp();
    if (include_indirect) xfer_dirty &= static_cast<uint8_t>(~kStageIndirect);
    if (inc_c) {
        comp_dirty &= static_cast<uint8_t>(~kStageCompute);
        clear_comp_img_track();
        if (include_indirect) comp_dirty &= static_cast<uint8_t>(~kStageIndirect);
    }
    prune_satisfied_deferred();
    ++stat_emitted;
    return pb;
}

PlannedBarrier BarrierTracker::plan_pure_compute() noexcept {
    PlannedBarrier pb{};
    pb.emit = true;
    pb.src_stages = kStageCompute;
    pb.dst_stages = kStageCompute;
    // Callers don't always call mark_comp() after intermediate compute dispatches,
    // so conservatively keep kStageTransfer dirty until a transfer-visible barrier runs.
    comp_dirty &= static_cast<uint8_t>(~kStageCompute);
    comp_dirty |= kStageTransfer;
    clear_comp_img_track();
    ++stat_emitted;
    return pb;
}

PlannedBarrier BarrierTracker::plan_bin_to_indirect() noexcept {
    PlannedBarrier pb{};
    pb.emit = true;
    pb.src_stages = kStageCompute;
    pb.dst_stages = static_cast<uint8_t>(kStageCompute | kStageIndirect);
    comp_dirty &= static_cast<uint8_t>(~(kStageCompute | kStageIndirect));
    comp_dirty |= kStageTransfer;
    clear_comp_img_track();
    prune_satisfied_deferred();
    ++stat_emitted;
    return pb;
}

PlannedBarrier BarrierTracker::plan_compute_ready() noexcept {
    if (xfer_for(kStageCompute)) return plan_xfer_to_compute(false);
    if (comp_for(kStageCompute)) return plan_pure_compute();
    ++stat_elided;
    return {};
}

PlannedBarrier BarrierTracker::plan_draw_end() noexcept {
    return plan_pure_compute();
}

PlannedBarrier BarrierTracker::plan_flush_deferred_xfer() noexcept {
    if ((deferred_dst & kStageTransfer) == 0u) return {};
    deferred_dst &= static_cast<uint8_t>(~kStageTransfer);
    if (comp_for(kStageTransfer) || xfer_for(kStageTransfer)) return plan_compute_barrier();
    ++stat_elided;
    return {};
}

PlannedBarrier BarrierTracker::plan_flush_deferred_ind() noexcept {
    if ((deferred_dst & kStageIndirect) == 0u) return {};
    deferred_dst &= static_cast<uint8_t>(~kStageIndirect);
    if (xfer_for(kStageIndirect)) {
        PlannedBarrier pb{};
        pb.emit = true;
        pb.src_stages = static_cast<uint8_t>(kStageCompute | kStageTransfer);
        pb.dst_stages = kStageAllGpu;
        comp_dirty = kStageNone;
        clear_xfer_all_except_ind();
        xfer_dirty = kStageNone;
        clear_comp_img_track();
        deferred_dst = kStageNone;
        comp_emulated_xfer = false;
        ++stat_emitted;
        return pb;
    }
    if (comp_for(kStageIndirect)) return plan_bin_to_indirect();
    ++stat_elided;
    return {};
}

PlannedBarrier BarrierTracker::plan_flush_deferred_end_cb() noexcept {
    const uint8_t d = deferred_dst;
    if (d == kStageNone) return {};
    deferred_dst = kStageNone;
    const bool nx = ((d & kStageTransfer) != 0u) && (comp_for(kStageTransfer) || xfer_for(kStageTransfer));
    const bool ni = ((d & kStageIndirect) != 0u) && (comp_for(kStageIndirect) || xfer_for(kStageIndirect));
    if (!nx && !ni) {
        ++stat_elided;
        return {};
    }
    const bool sx = (nx && xfer_for(kStageTransfer)) || (ni && xfer_for(kStageIndirect));
    PlannedBarrier pb{};
    pb.emit = true;
    pb.src_stages = static_cast<uint8_t>(kStageCompute | (sx ? kStageTransfer : kStageNone));
    pb.dst_stages = static_cast<uint8_t>(kStageCompute |
                                         (nx ? kStageTransfer : kStageNone) |
                                         (ni ? kStageIndirect : kStageNone));
    comp_dirty &= static_cast<uint8_t>(~kStageCompute);
    clear_comp_img_track();
    if (sx) clear_xfer_comp();
    if (nx) {
        comp_dirty &= static_cast<uint8_t>(~kStageTransfer);
        if (sx) xfer_dirty &= static_cast<uint8_t>(~kStageTransfer);
    }
    if (ni) {
        comp_dirty &= static_cast<uint8_t>(~kStageIndirect);
        if (sx) xfer_dirty &= static_cast<uint8_t>(~kStageIndirect);
    }
    prune_satisfied_deferred();
    ++stat_emitted;
    return pb;
}

void BarrierTracker::on_external_barrier(bool s_comp, bool s_xfer,
                                         bool d_comp_rw, bool d_xfer_rw, bool d_ind_r,
                                         bool has_dst_transfer, bool has_memory_barrier) noexcept {
    if (has_memory_barrier) {
        if (s_comp && d_comp_rw) {
            comp_dirty &= static_cast<uint8_t>(~kStageCompute);
            clear_comp_img_track();
        }
        if (s_comp && d_xfer_rw) comp_dirty &= static_cast<uint8_t>(~kStageTransfer);
        if (s_comp && d_ind_r)   comp_dirty &= static_cast<uint8_t>(~kStageIndirect);
        if (s_xfer && d_comp_rw) clear_xfer_comp();
        if (s_xfer && d_xfer_rw) xfer_dirty &= static_cast<uint8_t>(~kStageTransfer);
        if (s_xfer && d_ind_r)   xfer_dirty &= static_cast<uint8_t>(~kStageIndirect);
        if (has_dst_transfer && comp_for(kStageCompute)) bda_copy_need_bar = true;
        prune_satisfied_deferred();
    } else if (has_dst_transfer) {
        bda_copy_need_bar = true;
    }
}

} // namespace smrast::icd
