#include "smrast_batch_plan.h"

#include <algorithm>

uint32_t sm_ring_alloc_slots(uint32_t& cursor, uint32_t count, uint32_t capacity) {
    if (count == 0u || capacity == 0u || count > capacity) return UINT32_MAX;
    if (cursor > capacity || (capacity - cursor) < count) {
        cursor = 0u;
    }
    const uint32_t base = cursor;
    cursor += count;
    if (cursor >= capacity) cursor = 0u;
    return base;
}

uint64_t sm_ring_alloc_bytes(uint64_t& cursor, uint64_t size, uint64_t align, uint64_t capacity) {
    if (size == 0u || capacity == 0u || size > capacity) return UINT64_MAX;
    const uint64_t a = (align == 0u) ? 1u : align;
    // Align up without overflow
    const uint64_t rem = cursor % a;
    const uint64_t pad = (rem == 0u) ? 0u : (a - rem);
    uint64_t aligned = (pad > UINT64_MAX - cursor) ? capacity : (cursor + pad);
    if (aligned > capacity || (capacity - aligned) < size) {
        aligned = 0u;
    }
    cursor = aligned + size;
    if (cursor >= capacity) cursor = 0u;
    return aligned;
}

uint32_t sm_compute_sp_ovf_rounds(uint32_t sp_k, bool is_blend, const SmConfig& cfg) {
    const bool explicit_cfg = is_blend
        ? (cfg.sp_ovf_blend_rounds_explicit || cfg.no_sp_ovf)
        : (cfg.sp_ovf_rounds_explicit || cfg.no_sp_ovf || cfg.no_opt_v11);
    const uint32_t base = is_blend ? cfg.sp_ovf_blend_rounds : cfg.sp_ovf_rounds;
    if (base == 0u) return 0u;
    if (explicit_cfg || sp_k < 10u) return base;
    return std::min<uint32_t>(base, 2u);
}

uint32_t sm_clamp_kdp_to_vis_budget(uint32_t desired_k, uint32_t width, uint32_t height, uint64_t vis_cap_px) {
    const uint64_t frame_px = (uint64_t)width * (uint64_t)height;
    if (frame_px == 0u || vis_cap_px == 0u) return std::max(1u, desired_k);
    const uint64_t max_k = vis_cap_px / frame_px;
    if (max_k == 0u) return 1u;
    return (uint32_t)std::min<uint64_t>(std::max(1u, desired_k), max_k);
}

SmBatchPlanDecision sm_plan_one_batch(const SmBatchPlanInput& in, const SmConfig& cfg) {
    SmBatchPlanDecision out{};

    out.pers_mega = (in.pers_mask & 0x01u) != 0u;
    out.pers_fine = (in.pers_mask & 0x02u) != 0u;
    out.pers_fs   = (in.pers_mask & 0x04u) != 0u;
    out.pers_dh   = (in.pers_mask & 0x08u) != 0u;

    out.is_single_small = (!in.is_indirect && !in.fs_has_discard && !in.is_occ_direct &&
                           in.draw_count == 1u && in.first_draw_tris <= 24u);
    out.use_mega_pipe = out.pers_mega && !out.is_single_small;

    out.fine_dop = sm_rflag_depth_op(in.fine_rflags);

    out.direct_depth_only =
        (!cfg.no_direct_depth && !in.is_reference_path &&
         !out.is_single_small && !in.is_occ_direct &&
         (in.is_indirect || in.accum_tris >= 64u) &&
         !in.batch_has_fs && !in.is_blend_peel && !in.fs_has_discard &&
         !in.eff_stest && in.eff_dwrite && in.has_depth_img &&
         in.depth_img_stride_ok &&
         sm_rflag_has_depth_test(in.fine_rflags) &&
         (in.fine_rflags2 & SM_FINE_F2_DIRECT_DEPTH_WRITE) == 0u &&
         sm_dop_is_ordered(out.fine_dop) &&
         (uint64_t)in.width * (uint64_t)in.height <= 16384ULL);

    out.should_sort_vs =
        (!cfg.no_vs_sort && out.use_mega_pipe && !in.is_blend_peel &&
         in.draw_count >= 4u &&
         (!in.batch_has_fs || sm_dop_is_strict(out.fine_dop)));

    out.batch_early_stn = ((in.stn_flags & 1u) != 0u) && !out.direct_depth_only && in.batch_has_fs;
    out.batch_compact_stn = out.batch_early_stn && ((in.stn_flags & 2u) != 0u) && !in.fs_has_discard &&
                            ((uint64_t)2u * (uint64_t)in.tx * (uint64_t)in.ty <= (uint64_t)in.cap_active_tiles);

    out.equal_disc_1lay = (!cfg.no_equal_kdp1 && !in.eff_dwrite &&
                           sm_rflag_has_depth_test(in.fine_rflags) &&
                           sm_dop_is_equal(out.fine_dop));

    out.m5_dop_ok = sm_rflag_has_depth_test(in.fine_rflags) && sm_dop_is_ordered(out.fine_dop);

    const uint64_t vis_cap = in.vis_cap_px ? in.vis_cap_px : ((uint64_t)in.width * (uint64_t)in.height);
    if (in.is_blend_peel) {
        out.kdp_layers = sm_clamp_kdp_to_vis_budget(cfg.blend_peels, in.width, in.height, vis_cap);
        out.use_sp_peel = !cfg.no_sp_peel && out.kdp_layers <= 10u &&
                          ((uint64_t)out.kdp_layers * (uint64_t)in.width * (uint64_t)in.height <= vis_cap);
        out.ovf_rounds = sm_compute_sp_ovf_rounds(out.kdp_layers, true, cfg);
    } else if (in.fs_has_discard) {
        out.kdp_layers = out.equal_disc_1lay
            ? 1u
            : sm_clamp_kdp_to_vis_budget(cfg.discard_peels, in.width, in.height, vis_cap);
        out.use_sp_peel = out.equal_disc_1lay ||
                          (!cfg.no_sp_peel && out.kdp_layers <= 10u &&
                           ((uint64_t)out.kdp_layers * (uint64_t)in.width * (uint64_t)in.height <= vis_cap));
        out.ovf_rounds = out.equal_disc_1lay ? 0u : sm_compute_sp_ovf_rounds(out.kdp_layers, false, cfg);
    } else {
        out.kdp_layers = 1u;
        out.use_sp_peel = false;
        out.ovf_rounds = 0u;
    }

    out.fuse_bits = sm_fine_fuse_depth_bits(in.can_fuse_dep, in.can_use_hiz);
    return out;
}
