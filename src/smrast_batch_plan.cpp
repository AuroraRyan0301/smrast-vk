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

    // Blended and discard batches require tile_bins populated by bin.comp for Mode 4 / Mode 5.
    out.is_single_small = (!in.is_indirect && !in.is_blend_peel && !in.fs_has_discard && !in.is_occ_direct &&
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
    out.use_mode4_ordered = in.is_blend_peel || (in.fs_has_discard && in.batch_has_fs && !out.equal_disc_1lay);

    out.fuse_bits = sm_fine_fuse_depth_bits(in.can_fuse_dep, in.can_use_hiz);
    return out;
}

SmDrawFlagOutput sm_build_draw_flags(const SmDrawFlagInput& in) {
    SmDrawFlagOutput out{};

    uint32_t rflags = 0u;
    if (in.cull_back)  rflags |= SM_RFLAG_CULL_BACK;
    if (in.cull_front) rflags |= SM_RFLAG_CULL_FRONT;
    if (in.front_cw)   rflags |= SM_RFLAG_FRONT_CW;
    if (in.depth_test && !in.needs_stencil_dfail && in.has_depth_img) rflags |= SM_RFLAG_DEPTH_TEST;
    rflags |= sm_rflag_encode_depth_op(in.depth_op);
    rflags |= sm_rflag_encode_topo(in.bin_topo_code);
    if (!in.depth_clip) rflags |= SM_RFLAG_NO_DEPTH_CLIP;
    if (in.depth_bias_active) {
        rflags |= SM_RFLAG_DEPTH_BIAS;
        if (in.dbias_repr == SmDepthBiasReprKind::FLOAT) {
            rflags |= SM_RFLAG_DBIAS_REP_FLOAT;
        } else if (in.dbias_repr == SmDepthBiasReprKind::FORCE_UNORM) {
            if (in.depth_fmt == SmDepthFormatKind::UNORM16)
                rflags |= SM_RFLAG_DBIAS_D16_UNORM;
        } else {
            if (in.depth_fmt == SmDepthFormatKind::FLOAT32)
                rflags |= SM_RFLAG_DBIAS_D32_FLOAT;
            else if (in.depth_fmt == SmDepthFormatKind::UNORM16)
                rflags |= SM_RFLAG_DBIAS_D16_UNORM;
        }
    }
    if (in.use_prebin_hiz)       rflags |= SM_RFLAG_USE_PREBIN_HIZ;
    if (in.vs_writes_point_size) rflags |= SM_RFLAG_HAS_POINT_SIZE;
    if (in.direct_2d)            rflags |= SM_RFLAG_DIRECT_2D;
    if (in.depth_bounds_en)      rflags |= SM_RFLAG_DEPTH_BOUNDS_EN;
    if (in.pass_msaa > 1u)       rflags |= SM_RFLAG_MSAA_PACKED | (in.pass_msaa_2x ? SM_RFLAG_MSAA_2X : 0u);

    uint32_t rflags2 = 0u;
    if (in.last_provoking_vertex) rflags2 |= SM_BIN_F2_LAST_PV;
    if (in.indexed && in.prim_restart) rflags2 |= SM_BIN_F2_PRIM_RESTART;
    if (in.vs_writes_clip_dist && in.vs_clip_count > 0u)
        rflags2 |= SM_BIN_F2_HAS_CLIP_DIST | (((in.vs_clip_count - 1u) & 7u) << SM_BIN_F2_CLIP_CNT_SHIFT);
    if (in.vs_writes_cull_dist && in.vs_cull_count > 0u)
        rflags2 |= SM_BIN_F2_HAS_CULL_DIST | (((in.vs_cull_count - 1u) & 7u) << SM_BIN_F2_CULL_CNT_SHIFT);
    if (in.depth_bounds_en) rflags2 |= SM_BIN_F2_DEPTH_BOUNDS_EN;
    if (in.use_late_z)      rflags2 |= SM_BIN_F2_LATE_Z;
    if (in.use_mode4)       rflags2 |= SM_BIN_F2_NO_CURAST_BYPASS;
    if (in.poly_non_fill) {
        rflags2 |= in.poly_is_line ? SM_BIN_F2_POLY_LINE : SM_BIN_F2_POLY_POINT;
    }
    if (in.gs_or_mesh_prim_id)          rflags2 |= SM_BIN_F2_GS_PRIM_ID;
    if ((in.bin_topo_code & 8u) != 0u)  rflags2 |= SM_BIN_F2_TOPO_BIT3;
    if (in.is_line_draw) {
        rflags2 |= ((in.line_mode & 3u) << SM_BIN_F2_LINE_MODE_SHIFT) |
                   (in.line_stipple_en ? SM_BIN_F2_LINE_STIPPLE_EN : 0u);
    }
    if (in.cons_pad > 0u) rflags2 |= ((in.cons_pad & 3u) << SM_BIN_F2_CONS_PAD_SHIFT);

    uint32_t fine_f2 = in.use_late_z ? SM_FINE_F2_LATE_Z : 0u;
    if (in.has_depth_img && in.depth_fmt != SmDepthFormatKind::FLOAT32) {
        const uint32_t dq = (in.depth_fmt == SmDepthFormatKind::UNORM16) ? 2u : 1u;
        rflags2 |= (dq << SM_BIN_F2_DEPTH_FMT_SHIFT);
        fine_f2 |= (dq << SM_FINE_F2_DEPTH_FMT_SHIFT);
    }
    out.rflags       = rflags;
    out.rflags2      = rflags2;
    out.fine_rflags2 = fine_f2;
    return out;
}
