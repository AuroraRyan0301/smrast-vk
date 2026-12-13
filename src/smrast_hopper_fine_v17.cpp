// smrast_hopper_fine_v17.cpp — Native NVIDIA Hopper (sm_90a) PTX 8.2 Upgraded Fine Rasterizers (v1.7)
//   [1] hopper_dpx_fine_v17 (peel_mode == 0):
//       - 256-thread/CTA (8 warps = 8x4 2D sub-tiles), <=64 regs, 0 B .local, ~5 KB SMEM (4 CTAs/SM)
//       - BATCH=64 cooperative loader with 8x4 sub-tile bitmask s_sub[8][2] & 1-load packed s_mb[64]
//       - 2x faster inter-batch live Hi-Z tightening + s_tkey[64] pre-edge per-tri depth-key early-reject
//       - Full Hi-Z loader cull (LESS/LEQUAL/GREATER/GEQUAL + 16-ULP EQUAL) & 1-cycle redux.sync tightening
//       - Early-Stencil tile/pixel reject + Surviving-Tile Compaction (1-cycle redux.sync.or.b32)
//       - Small-Tri-Direct (zero-bin <=64-tri volumes), Fused DepthOnly+HiZ, & Inline 64-Mat Nanite Classifier
//   [2] hopper_dpx_fine_bpeel (peel_mode == 5, sp_blend k=2..6):
//       - Register-packed 32-bit ascending-tid Top-K (t0..t5 = 6 regs instead of 12, 1-cycle 32-bit compares!)
//       - 2x32-bit packed material IDs (m_lo/m_hi), BATCH=64, 8x4 s_sub[8][2], s_mb[64], ~4.8 KB SMEM, 0 B .local
//       - Full Early-Stencil + Compact-Stencil + Small-Tri-Direct + 6-Layer Per-Layer Nanite Classification

#include "smrast_internal.h"
#include "smrast_hopper_ptx.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace {

// ============================================================================
// PTX MODULE 1: hopper_dpx_fine_v17 (peel_mode == 0, <=64 regs, 0 B .local)
// ============================================================================
static const char* kPtxDpxFineV17 = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_dpx_fine_v17(
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
    .param .u64 p_vis,
    .param .u64 p_depth,
    .param .u64 p_active_tiles,
    .param .u64 p_tile_hiz,
    .param .u64 p_disp_cmds,
    .param .u64 p_stencil,
    .param .u32 p_width,
    .param .u32 p_height,
    .param .u32 p_tiles_x,
    .param .u32 p_max_tris,
    .param .u32 p_flags,
    .param .u32 p_tiles_y,
    .param .f32 p_min_db,
    .param .f32 p_max_db,
    .param .u32 p_flags2,
    .param .u32 p_meta_idx,
    .param .u32 p_stn_f,
    .param .u32 p_stn_b,
    .param .u32 p_stn_refs,
    .param .u32 p_stn_flags
)
.maxntid 256, 1, 1
.minnctapersm 4
{
    .shared .align 16 .b8 s_e0[4096];     // Opt 25.1: 256 * 16B (full-CTA 8-warp cooperative loader!)
    .shared .align 16 .b8 s_e1[4096];     // 256 * 16B
    .shared .align 16 .b8 s_e2[4096];     // 256 * 16B
    .shared .align 16 .b8 s_zinv[4096];   // 256 * 16B
    .shared .align 4  .u32 s_tid_tl[256]; // 1024B
    .shared .align 4  .u32 s_mb[256];     // 1024B: cx0|(cx1<<4)|(cy0<<8)|(cy1<<12)|(mat_id<<16)
    .shared .align 4  .u32 s_tkey[256];   // 1024B: tri_best_key for pre-edge early-Z reject
    .shared .align 4  .u32 s_sub[64];     // 256B: 8 sub-tiles x 8 uint32 words (256 tris)
    .shared .align 4  .u32 s_valid_cnt;
    .shared .align 4  .u32 s_work_idx;
    .shared .align 4  .u32 s_tile_zmin;
    .shared .align 4  .u32 s_tile_zmax;
    .shared .align 4  .u32 s_wzmin[8];
    .shared .align 4  .u32 s_wzmax[8];
    .shared .align 4  .u32 s_any;
    .shared .align 4  .u32 s_mmask[4];

    .reg .u64 %rd<19>;
    .reg .u32 %r<92>;
    .reg .s32 %rs<6>;
    .reg .f32 %f<48>;
    .reg .pred %p<32>;
    /*L2_INIT*/

    // Keep ONLY 3 core BDA pointers persistent across TRI_LOOP; load all others on demand (0 B .local spill!)
    ld.param.u64 %rd1, [p_tris];
    ld.param.u64 %rd2, [p_tile_counts];
    ld.param.u64 %rd3, [p_tile_bins];

    ld.param.u32 %r1, [p_width];
    ld.param.u32 %r2, [p_height];
    ld.param.u32 %r3, [p_tiles_x];
    ld.param.u32 %r4, [p_max_tris];
    ld.param.u32 %r5, [p_flags];
    ld.param.u32 %r6, [p_tiles_y];
    ld.param.u32 %r7, [p_flags2];

    // 8x4 Warp-Coherent 2D Sub-Tile Thread Mapping (sub = lid >> 5 = exact Warp32 ID!)
    mov.u32 %r9, %tid.x;          // lid (0..255)
    shr.u32 %r10, %r9, 5;         // sub (0..7)
    and.b32 %r11, %r9, 31;        // lane (0..31)
    and.b32 %r12, %r11, 7;
    and.b32 %r31, %r10, 1; shl.b32 %r31, %r31, 3; or.b32 %r12, %r12, %r31; // lx (0..15)
    shr.u32 %r13, %r11, 3;
    shr.u32 %r31, %r10, 1; shl.b32 %r31, %r31, 2; or.b32 %r13, %r13, %r31; // ly (0..15)

    mul.lo.u32 %r14, %r3, %r6;    // num_tiles = tx * ty
    shr.u32 %r16, %r5, 4; and.b32 %r16, %r16, 7;  // dop (0..7)

    // Uniform CTA predicates (%p10..%p25)
    and.b32 %r31, %r5, 32768;  setp.ne.u32 %p10, %r31, 0; // direct_2d
    and.b32 %r31, %r7, 4;      setp.ne.u32 %p11, %r31, 0; // persistent_ws
    and.b32 %r31, %r5, 65536;  setp.ne.u32 %p12, %r31, 0; // small_tri_direct
    and.b32 %r31, %r5, 8;      setp.ne.u32 %p13, %r31, 0; // dtest_raw
    and.b32 %r31, %r7, 1;      setp.eq.u32 %p1,  %r31, 0;
    and.pred %p13, %p13, %p1;                             // dtest = (flags&8) && !late_z
    and.b32 %r31, %r7, 65536;  setp.ne.u32 %p14, %r31, 0;
    not.pred %p1, %p12; and.pred %p14, %p14, %p1;         // nanite_cls = (f2&65536) && !small_tri_direct
    and.b32 %r31, %r7, 2048;   setp.ne.u32 %p15, %r31, 0;
    and.pred %p15, %p15, %p1;                             // direct_dep_w
    setp.eq.u32 %p16, %r16, 1; setp.eq.u32 %p1, %r16, 3; or.pred %p16, %p16, %p1;
    and.pred %p16, %p16, %p13;                            // hiz_less
    setp.eq.u32 %p17, %r16, 4; setp.eq.u32 %p1, %r16, 6; or.pred %p17, %p17, %p1; // greater_wins (also hiz_greater if dtest!)
    and.pred %p18, %p17, %p13;                            // hiz_greater
    setp.eq.u32 %p19, %r16, 2; and.pred %p19, %p19, %p13; // hiz_equal
    ld.param.u32 %r31, [p_stn_flags];
    and.b32 %r32, %r31, 1; setp.ne.u32 %p22, %r32, 0;     // early_stn
    and.b32 %r32, %r31, 2; setp.ne.u32 %p23, %r32, 0;
    and.pred %p23, %p23, %p22;                            // compact_stn
    and.b32 %r31, %r7, 4096; setp.ne.u32 %p24, %r31, 0;
    and.pred %p24, %p24, %p15;                            // direct_hiz_w
    and.b32 %r31, %r5, 8192; setp.ne.u32 %p25, %r31, 0;
    and.pred %p25, %p25, %p13;                            // use_prebin_hiz (note !late_z already in %p13)
    and.b32 %r31, %r7, 0x04000000; setp.ne.u32 %p28, %r31, 0;
    and.pred %p28, %p28, %p14;                            // ro_painter: read-only depth test + highest-tid wins (strict API order!)
    and.b32 %r31, %r7, 0x08000000; setp.ne.u32 %p30, %r31, 0;
    and.pred %p30, %p30, %p15;                            // zero_vis_depth: CuRast wrote depth_buf directly -> skip ALL vis_buf reads/clears!
    and.b32 %r31, %r7, 0x02000000; setp.ne.u32 %p31, %r31, 0;
    and.pred %p31, %p31, %p15;                            // atomic_dep_write: multi-slot concurrent monotonic red.global.min/max.u32!

    @!%p11 bra NON_PERS_TILE;
    // Persistent Work-Stealing setup (hdr_sel == 0 -> disp_cmds[8])
    @%p10 mov.u32 %r18, %r14;
    @!%p10 ld.param.u64 %rd13, [p_disp_cmds];
    @!%p10 ld.global.u32 %r18, [%rd13+32]; // disp_cmds[8]
    min.u32 %r18, %r18, %r14;              // n_active
    setp.eq.u32 %p1, %r18, 0;
    @%p1 bra EXIT;

WS_LOOP:
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra WS_WAIT;
        ld.param.u64 %rd13, [p_disp_cmds];
        ld.param.u32 %r31, [p_flags2];
        shr.u32 %r31, %r31, 3; and.b32 %r31, %r31, 31; add.u32 %r31, %r31, 4224;
        mul.wide.u32 %rd14, %r31, 4; add.u64 %rd13, %rd13, %rd14;
        atom.global.add.u32 %r31, [%rd13], 1;
        st.shared.u32 [s_work_idx], %r31;
WS_WAIT:
    bar.sync 0;
    ld.shared.u32 %r31, [s_work_idx];
    setp.ge.u32 %p1, %r31, %r18;
    @%p1 bra EXIT;
    @%p10 mov.u32 %r19, %r31;
    @!%p10 ld.param.u64 %rd13, [p_active_tiles];
    @!%p10 mul.wide.u32 %rd14, %r31, 4;
    @!%p10 add.u64 %rd13, %rd13, %rd14;
    @!%p10 ld.global.nc.u32 %r19, [%rd13]; // tile_id
    setp.ge.u32 %p1, %r19, %r14;
    @%p1 bra NEXT_TILE;
    div.u32 %r21, %r19, %r3;      // tile_y
    mul.lo.u32 %r20, %r21, %r3;
    sub.u32 %r20, %r19, %r20;     // tile_x
    bra RUN_TILE;

NON_PERS_TILE:
    @%p10 mov.u32 %r20, %ctaid.x;
    @%p10 mov.u32 %r21, %ctaid.y;
    @%p10 mad.lo.u32 %r19, %r21, %r3, %r20;
    @!%p10 mov.u32 %r31, %ctaid.x;
    @!%p10 ld.param.u64 %rd13, [p_active_tiles];
    @!%p10 mul.wide.u32 %rd14, %r31, 4;
    @!%p10 add.u64 %rd13, %rd13, %rd14;
    @!%p10 ld.global.nc.u32 %r19, [%rd13];
    @!%p10 div.u32 %r21, %r19, %r3;
    @!%p10 mul.lo.u32 %r20, %r21, %r3;
    @!%p10 sub.u32 %r20, %r19, %r20;

RUN_TILE:
    shl.b32 %r23, %r20, 4;        // tx0_i = tile_x * 16
    shl.b32 %r24, %r21, 4;        // ty0_i = tile_y * 16
    add.u32 %r31, %r23, %r12;     // px
    add.u32 %r32, %r24, %r13;     // py
    setp.lt.u32 %p20, %r31, %r1;
    setp.lt.u32 %p1,  %r32, %r2;
    and.pred %p20, %p20, %p1;     // in_bounds
    mad.lo.u32 %r25, %r32, %r1, %r31;
    selp.u32 %r25, %r25, 0, %p20; // pidx

    cvt.rn.f32.u32 %f6, %r31; add.f32 %f6, %f6, 0f3F000000; // fx = px + 0.5
    cvt.rn.f32.u32 %f7, %r32; add.f32 %f7, %f7, 0f3F000000; // fy = py + 0.5

    // total = small_tri_direct ? min(tile_counts[meta_idx+5], 64) : min(tile_counts[tile_id], max_tris)
    @!%p12 bra LD_TILE_CNT;
        ld.param.u32 %r31, [p_meta_idx];
        add.u32 %r31, %r31, 5; mul.wide.u32 %rd14, %r31, 4; add.u64 %rd14, %rd2, %rd14;
        ld.global.nc.u32 %r22, [%rd14];
        min.u32 %r22, %r22, 64;
        setp.eq.u32 %p1, %r22, 0;
        @%p1 bra NEXT_TILE;
        bra CHK_EARLY_STN;

LD_TILE_CNT:
    mul.wide.u32 %rd14, %r19, 4;
    add.u64 %rd14, %rd2, %rd14;   // &tile_counts[tile_id]
    ld.global.u32 %r22, [%rd14];
    min.u32 %r22, %r22, %r4;      // total
    setp.ne.u32 %p1, %r22, 0;
    @%p1 bra CHK_EARLY_STN;

    // --- total == 0 fast path (CuRast-only tile flush / active-flag clear) ---
    @%p10 bra ZERO_NO_FLG;
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra ZERO_NO_FLG;
        ld.param.u32 %r31, [p_meta_idx];
        add.u32 %r31, %r31, 8; add.u32 %r31, %r31, %r19;
        mul.wide.u32 %rd14, %r31, 4; add.u64 %rd14, %rd2, %rd14;
        st.global.u32 [%rd14], 0;
ZERO_NO_FLG:
    @!%p14 bra ZERO_CHK_DEP;
        // nanite_cls on CuRast-only tile!
        mov.u64 %rd10, 0xFFFFFFFFFFFFFFFF;
        mov.u32 %r30, 255; // bm = 255 (force tris[best] lookup in NANITE_EMIT)
        @!%p20 bra NANITE_EMIT;
        ld.param.u64 %rd13, [p_vis];
        mul.wide.u32 %rd14, %r25, 8; add.u64 %rd14, %rd13, %rd14;
        ld.global.u64 %rd10, [%rd14];
        bra NANITE_EMIT;

ZERO_CHK_DEP:
    @!%p15 bra NEXT_TILE;
    // Fused DepthOnly+HiZ fast flush for CuRast-only micro-tri tile
    @!%p30 bra ZERO_DEP_VIS;
        @!%p24 bra NEXT_TILE;
        mov.f32 %f3, 0f00000000;
        @!%p20 bra WRITE_HIZ_F3;
        ld.param.u64 %rd13, [p_depth];
        mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd13, %rd14;
        ld.global.nc.f32 %f3, [%rd14];
        bra WRITE_HIZ_F3;
ZERO_DEP_VIS:
    mov.f32 %f3, 0f00000000;
    @!%p20 bra ZERO_HIZ;
        ld.param.u64 %rd13, [p_depth];
        mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd13, %rd14;
        ld.global.f32 %f3, [%rd14];
        ld.param.u64 %rd13, [p_vis];
        mul.wide.u32 %rd15, %r25, 8; add.u64 %rd15, %rd13, %rd15;
        ld.global.u64 %rd16, [%rd15];
        setp.eq.u64 %p1, %rd16, 0xFFFFFFFFFFFFFFFF;
        @%p1 bra ZERO_HIZ;
            mov.u64 %rd17, 0xFFFFFFFFFFFFFFFF;
            st.global.u64 [%rd15], %rd17;
            mov.b64 {%r31, %r32}, %rd16;
            setp.gt.u32 %p1, %r32, 0x3F800000;
            @%p1 bra ZERO_HIZ;
                sub.u32 %r33, 0x3F800000, %r32;
                selp.u32 %r32, %r33, %r32, %p17;
                mov.b32 %f3, %r32;
                @!%p31 st.global.f32 [%rd14], %f3;
                @!%p31 bra ZERO_HIZ;
                @%p17  red.global.max.u32 [%rd14], %r32;
                @!%p17 red.global.min.u32 [%rd14], %r32;
ZERO_HIZ:
    @!%p24 bra NEXT_TILE;
    bra WRITE_HIZ_F3;

    // ------------------------------------------------------------------------
    // EARLY-STENCIL TILE + PIXEL REJECTION (before small_tri_direct & tris[]!)
    // ------------------------------------------------------------------------
CHK_EARLY_STN:
    mov.pred %p21, %p20;          // pixel_active = in_bounds (refined by early_stn & db_ok)
    @!%p22 bra CHK_SMALL_DIRECT;
    mov.u32 %r33, 0;
    @!%p20 bra ESTN_REDUCE;
        ld.param.u64 %rd14, [p_stencil];
        mul.wide.u32 %rd15, %r25, 4; add.u64 %rd14, %rd14, %rd15;
        ld.global.nc.u32 %r34, [%rd14]; and.b32 %r34, %r34, 255; // s_val
        ld.param.u32 %r35, [p_stn_f];
        ld.param.u32 %r36, [p_stn_b];
        ld.param.u32 %r37, [p_stn_refs];
        // Front stencil compare
        shr.u32 %r38, %r35, 16; and.b32 %r38, %r38, 255; // fcm
        and.b32 %r39, %r37, 255; and.b32 %r39, %r39, %r38; // fref_m
        and.b32 %r40, %r34, %r38;                           // fold_m
        and.b32 %r41, %r35, 7;                              // fop
        setp.eq.u32 %p1, %r41, 7; selp.u32 %r33, 1, 0, %p1;
        setp.eq.u32 %p1, %r41, 1; setp.lt.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 2; setp.eq.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 3; setp.le.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 4; setp.gt.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 5; setp.ne.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 6; setp.ge.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        // Back stencil compare
        shr.u32 %r38, %r36, 16; and.b32 %r38, %r38, 255; // bcm
        shr.u32 %r39, %r37, 8;  and.b32 %r39, %r39, 255; and.b32 %r39, %r39, %r38; // bref_m
        and.b32 %r40, %r34, %r38;                           // bold_m
        and.b32 %r41, %r36, 7;                              // bop
        setp.eq.u32 %p1, %r41, 7; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 1; setp.lt.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 2; setp.eq.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 3; setp.le.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 4; setp.gt.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 5; setp.ne.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 6; setp.ge.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
ESTN_REDUCE:
    setp.ne.u32 %p21, %r33, 0;
    setp.eq.u32 %p1, %r9, 0;
    @%p1 st.shared.u32 [s_any], 0;
    bar.sync 0;
    redux.sync.or.b32 %r34, %r33, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r34, 0;
    and.pred %p1, %p1, %p2;
    @%p1 atom.shared.or.b32 %r35, [s_any], 1;
    bar.sync 0;
    ld.shared.u32 %r34, [s_any];
    setp.ne.u32 %p1, %r34, 0;
    @%p1 bra CHK_SMALL_DIRECT;
        @%p12 bra NEXT_TILE;
        setp.ne.u32 %p1, %r9, 0;
        @%p1 bra NEXT_TILE;
            mul.wide.u32 %rd14, %r19, 4; add.u64 %rd14, %rd2, %rd14;
            st.global.u32 [%rd14], 0;
            @%p10 bra NEXT_TILE;
            ld.param.u32 %r31, [p_meta_idx];
            add.u32 %r31, %r31, 8; add.u32 %r31, %r31, %r19;
            mul.wide.u32 %rd14, %r31, 4; add.u64 %rd14, %rd2, %rd14;
            st.global.u32 [%rd14], 0;
            bra NEXT_TILE;

    // ------------------------------------------------------------------------
    // SMALL_TRI_DIRECT COOPERATIVE LOAD (exits BEFORE depth_px/vis_px if 0 overlap!)
    // ------------------------------------------------------------------------
CHK_SMALL_DIRECT:
    @!%p12 bra LOAD_PIXEL_STATE;
    setp.eq.u32 %p1, %r9, 0;
    @%p1 st.shared.u32 [s_valid_cnt], 0;
    setp.lt.u32 %p1, %r9, 64;
    @!%p1 bra STD_CLR_BAR;
        shl.b32 %r31, %r9, 2; mov.u32 %r32, s_sub; add.u32 %r32, %r32, %r31; st.shared.u32 [%r32], 0;
STD_CLR_BAR:
    bar.sync 0;
    setp.ge.u32 %p1, %r9, %r22;
    @%p1 bra STD_LOAD_BAR;
        mul.wide.u32 %rd14, %r9, 4; add.u64 %rd14, %rd3, %rd14;
        ld.global.nc.u32 %r44, [%rd14]; // tid
        mul.wide.u32 %rd15, %r44, 80; add.u64 %rd15, %rd1, %rd15;
        ld.global.nc.v4.f32 {%f11, %f12, %f13, %f14}, [%rd15+0];
        ld.global.nc.v4.f32 {%f15, %f16, %f17, %f18}, [%rd15+16];
        ld.global.nc.v4.f32 {%f19, %f20, %f21, %f22}, [%rd15+32];
        ld.global.nc.v4.f32 {%f25, %f26, %f27, %f28}, [%rd15+48];
        ld.global.nc.u32    %r48,                     [%rd15+76];
        and.b32 %r49, %r48, 0xFFFF;
        cvt.rzi.s32.f32 %rs1, %f26; mov.b32 %rs5, %r23; sub.s32 %rs1, %rs1, %rs5;
        cvt.rzi.s32.f32 %rs2, %f28; sub.s32 %rs2, %rs2, %rs5;
        cvt.rzi.s32.f32 %rs3, %f27; mov.b32 %rs5, %r24; sub.s32 %rs3, %rs3, %rs5;
        mov.b32 %rs4, %r49; sub.s32 %rs4, %rs4, %rs5;
        setp.le.s32 %p1, %rs1, 15; setp.ge.s32 %p2, %rs2, 0; and.pred %p1, %p1, %p2;
        setp.le.s32 %p2, %rs3, 15; and.pred %p1, %p1, %p2;
        setp.ge.s32 %p2, %rs4, 0;  and.pred %p1, %p1, %p2;
        @!%p1 bra STD_LOAD_BAR;
        max.s32 %rs1, %rs1, 0; min.s32 %rs2, %rs2, 15;
        max.s32 %rs3, %rs3, 0; min.s32 %rs4, %rs4, 15;
        mov.b32 %r50, %rs1; mov.b32 %r51, %rs2; mov.b32 %r52, %rs3; mov.b32 %r53, %rs4;
        mov.u32 %r47, 0; // s_tkey = 0 (not used on small_tri_direct)
        mov.u32 %r54, 255;
        shl.b32 %r55, %r51, 4;  or.b32 %r55, %r55, %r50;
        shl.b32 %r56, %r52, 8;  or.b32 %r55, %r55, %r56;
        shl.b32 %r56, %r53, 12; or.b32 %r55, %r55, %r56;
        shl.b32 %r56, %r54, 16; or.b32 %r55, %r55, %r56;
        sub.f32 %f29, %f19, %f15; sub.f32 %f30, %f20, %f16;
        sub.f32 %f31, %f11, %f19; sub.f32 %f32, %f12, %f20;
        sub.f32 %f33, %f15, %f11; sub.f32 %f34, %f16, %f12;
        setp.lt.f32 %p1, %f30, 0f00000000; setp.eq.f32 %p2, %f30, 0f00000000; setp.gt.f32 %p3, %f29, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        selp.u32 %r56, 0x20000000, 0, %p1;
        setp.lt.f32 %p1, %f32, 0f00000000; setp.eq.f32 %p2, %f32, 0f00000000; setp.gt.f32 %p3, %f31, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        selp.u32 %r57, 0x40000000, 0, %p1; or.b32 %r56, %r56, %r57;
        setp.lt.f32 %p1, %f34, 0f00000000; setp.eq.f32 %p2, %f34, 0f00000000; setp.gt.f32 %p3, %f33, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        selp.u32 %r57, 0x80000000, 0, %p1; or.b32 %r56, %r56, %r57;
        and.b32 %r57, %r44, 0x0FFFFFFF; or.b32 %r56, %r56, %r57;
        atom.shared.add.u32 %r58, [s_valid_cnt], 1;
        shl.b32 %r59, %r58, 4;
        setp.lt.f32 %p1, %f16, %f20; setp.eq.f32 %p2, %f16, %f20; setp.lt.f32 %p3, %f15, %f19; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        sub.f32 %f35, %f15, %f19; neg.f32 %f35, %f35; sub.f32 %f36, %f16, %f20; neg.f32 %f36, %f36;
        selp.f32 %f37, %f15, %f19, %p1; selp.f32 %f38, %f16, %f20, %p1;
        selp.f32 %f39, %f29, %f35, %p1; selp.f32 %f40, %f30, %f36, %p1; neg.f32 %f40, %f40;
        mov.u32 %r60, s_e0; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};
        setp.lt.f32 %p1, %f20, %f12; setp.eq.f32 %p2, %f20, %f12; setp.lt.f32 %p3, %f19, %f11; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        sub.f32 %f35, %f19, %f11; neg.f32 %f35, %f35; sub.f32 %f36, %f20, %f12; neg.f32 %f36, %f36;
        selp.f32 %f37, %f19, %f11, %p1; selp.f32 %f38, %f20, %f12, %p1;
        selp.f32 %f39, %f31, %f35, %p1; selp.f32 %f40, %f32, %f36, %p1; neg.f32 %f40, %f40;
        mov.u32 %r60, s_e1; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};
        setp.lt.f32 %p1, %f12, %f16; setp.eq.f32 %p2, %f12, %f16; setp.lt.f32 %p3, %f11, %f15; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        sub.f32 %f35, %f11, %f15; neg.f32 %f35, %f35; sub.f32 %f36, %f12, %f16; neg.f32 %f36, %f36;
        selp.f32 %f37, %f11, %f15, %p1; selp.f32 %f38, %f12, %f16, %p1;
        selp.f32 %f39, %f33, %f35, %p1; selp.f32 %f40, %f34, %f36, %p1; neg.f32 %f40, %f40;
        mov.u32 %r60, s_e2; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};
        sub.rn.f32 %f17, %f17, %f13; sub.rn.f32 %f21, %f21, %f13;
        mov.u32 %r60, s_zinv; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f13, %f17, %f21, %f25};
        shl.b32 %r59, %r58, 2;
        mov.u32 %r60, s_tid_tl; add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r56;
        mov.u32 %r60, s_mb;     add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r55;
        mov.u32 %r60, s_tkey;   add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r47;
        shr.u32 %r50, %r50, 3; shr.u32 %r51, %r51, 3; shr.u32 %r52, %r52, 2; shr.u32 %r53, %r53, 2;
        shr.u32 %r61, %r58, 5; and.b32 %r62, %r58, 31; mov.u32 %r63, 1; shl.b32 %r62, %r63, %r62;
        setp.eq.u32 %p2, %r50, 0; setp.eq.u32 %p3, %r51, 1;
        mov.u32 %r64, %r52;
STD_RY:
        setp.gt.u32 %p1, %r64, %r53; @%p1 bra STD_LOAD_BAR;
        shl.b32 %r65, %r64, 4; add.u32 %r65, %r65, %r61; shl.b32 %r65, %r65, 2;
        mov.u32 %r66, s_sub; add.u32 %r66, %r66, %r65;
        @%p2 atom.shared.or.b32 %r67, [%r66+0],  %r62;
        @%p3 atom.shared.or.b32 %r67, [%r66+32], %r62;
        add.u32 %r64, %r64, 1;
        bra STD_RY;
STD_LOAD_BAR:
    bar.sync 0;
    ld.shared.u32 %r68, [s_valid_cnt];
    setp.eq.u32 %p1, %r68, 0;
    @%p1 bra NEXT_TILE;

    // ------------------------------------------------------------------------
    // LOAD PIXEL DEPTH / ORIG_VIS + INITIALIZE BEST_D & TILE HI-Z
    // ------------------------------------------------------------------------
LOAD_PIXEL_STATE:
    selp.f32 %f3, 0f3F800000, 0f00000000, %p17; // default ref_d
    mov.u64 %rd10, 0xFFFFFFFFFFFFFFFF;          // best = orig_vis
    @!%p20 bra AFTER_PX_LD;
        ld.param.u64 %rd13, [p_depth];
        mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd13, %rd14;
        ld.global.nc/*L2P*/.f32 %f3, [%rd14]/*EL*/;
        @%p30 bra AFTER_PX_LD;
        ld.param.u64 %rd13, [p_vis];
        mul.wide.u32 %rd14, %r25, 8; add.u64 %rd14, %rd13, %rd14;
        ld.global/*L2P*/.u64 %rd10, [%rd14]/*EL*/;
AFTER_PX_LD:
    setp.ne.u64 %p27, %rd10, 0xFFFFFFFFFFFFFFFF; // orig_vis_valid (1-bit pred replaces 64-bit %rd11!)
    mov.u32 %r30, 255;            // bm = 255 (unresolved until hit in SMEM)
    mov.b32 %r26, %f3; and.b32 %r26, %r26, 0x7FFFFFFF; // ref_u

    // Depth bounds check
    and.b32 %r31, %r5, 262144;
    setp.eq.u32 %p1, %r31, 0;
    @%p1 bra EFF_REF_D;
    @!%p21 bra EFF_REF_D;
        ld.param.f32 %f1, [p_min_db];
        ld.param.f32 %f2, [p_max_db];
        setp.ge.f32 %p1, %f3, %f1;
        setp.le.f32 %p2, %f3, %f2;
        and.pred %p1, %p1, %p2;
        and.pred %p21, %p21, %p1;

EFF_REF_D:
    // Exact IEEE-754 Vulkan depth semantics (0 ULP relaxation)
    mov.f32 %f4, %f3;
SET_BEST_D:
    mov.f32 %f5, %f4;             // best_d = ref_d
    or.pred %p26, %p16, %p18;     // hiz_ord = hiz_less || hiz_greater
    @%p28 bra INIT_BKEY;
    and.pred %p1, %p27, %p20;     // orig_vis_valid && in_bounds
    @!%p1 bra INIT_BKEY;
        mov.b64 {%r31, %r32}, %rd10;
        setp.gt.u32 %p2, %r32, 0x3F800000;
        @%p2 bra INIT_BKEY;
            sub.u32 %r33, 0x3F800000, %r32;
            selp.u32 %r32, %r33, %r32, %p17;
            mov.b32 %f10, %r32;   // vis_d
            @!%p13 bra SET_BEST_D_UPD;
            // Re-validate pre-existing vis_px hit (SB_OVERFLOW / CuRast) against current ref_d
            setp.eq.u32 %p2, %r16, 7;
            setp.eq.u32 %p3, %r16, 1; setp.lt.f32 %p4, %f10, %f4; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
            setp.eq.u32 %p3, %r16, 2; setp.eq.f32 %p4, %f10, %f4; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
            setp.eq.u32 %p3, %r16, 3; setp.le.f32 %p4, %f10, %f4; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
            setp.eq.u32 %p3, %r16, 4; setp.gt.f32 %p4, %f10, %f4; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
            setp.eq.u32 %p3, %r16, 5; setp.ne.f32 %p4, %f10, %f4; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
            setp.eq.u32 %p3, %r16, 6; setp.ge.f32 %p4, %f10, %f4; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
            @%p2 bra SET_BEST_D_UPD;
                mov.u64 %rd10, 0xFFFFFFFFFFFFFFFF;
                bra INIT_BKEY;
SET_BEST_D_UPD:
            @!%p26 bra INIT_BKEY;
            min.f32 %f11, %f4, %f10;
            max.f32 %f12, %f4, %f10;
            selp.f32 %f5, %f11, %f12, %p16;

INIT_BKEY:
    mov.u32 %r88, 0xFFFFFFFF;
    @%p28 bra INIT_HIZ;
    @!%p26 bra INIT_HIZ;
        max.f32 %f10, %f5, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
        mov.b32 %r88, %f10; and.b32 %r88, %r88, 0x7FFFFFFF;
        sub.u32 %r31, 0x3F800000, %r88;
        selp.u32 %r88, %r31, %r88, %p17;
        add.u32 %r88, %r88, 4;

INIT_HIZ:
    mov.f32 %f8, 0f00000000;      // tile_zmin
    mov.f32 %f9, 0f3F800000;      // tile_zmax
    mov.u32 %r28, 0;              // hmin_u
    mov.u32 %r29, 0x3F800000;     // hmax_u
    @%p12 bra HIZ_DONE;
    or.pred %p1, %p26, %p19;      // hiz_less || hiz_greater || hiz_equal
    @!%p1 bra HIZ_DONE;
    @!%p25 bra COMPUTE_HIZ_REDUX;
        ld.param.u64 %rd14, [p_tile_hiz];
        mul.wide.u32 %rd15, %r19, 8; add.u64 %rd14, %rd14, %rd15;
        ld.global.nc.v2.f32 {%f8, %f9}, [%rd14];
        max.f32 %f10, %f8, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
        mov.b32 %r28, %f10; and.b32 %r28, %r28, 0x7FFFFFFF;
        max.f32 %f10, %f9, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
        mov.b32 %r29, %f10; and.b32 %r29, %r29, 0x7FFFFFFF;
        bra HIZ_DONE;

COMPUTE_HIZ_REDUX:
    max.f32 %f10, %f5, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
    mov.b32 %r31, %f10; and.b32 %r31, %r31, 0x7FFFFFFF;
    selp.u32 %r32, %r31, 0x3F800000, %p20;
    selp.u32 %r33, %r31, 0,          %p20;
    redux.sync.min.u32 %r34, %r32, 0xffffffff;
    redux.sync.max.u32 %r35, %r33, 0xffffffff;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra HIZ_BAR1;
        shl.b32 %r36, %r10, 2;
        mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r34;
        mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r35;
HIZ_BAR1:
    bar.sync 0;
    setp.ge.u32 %p1, %r9, 8;
    @%p1 bra HIZ_BAR2;
        shl.b32 %r36, %r9, 2;
        mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; ld.shared.u32 %r34, [%r37];
        mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; ld.shared.u32 %r35, [%r37];
        redux.sync.min.u32 %r34, %r34, 0x000000ff;
        redux.sync.max.u32 %r35, %r35, 0x000000ff;
        setp.eq.u32 %p2, %r9, 0;
        @%p2 st.shared.u32 [s_tile_zmin], %r34;
        @%p2 st.shared.u32 [s_tile_zmax], %r35;
HIZ_BAR2:
    bar.sync 0;
    ld.shared.u32 %r28, [s_tile_zmin];
    ld.shared.u32 %r29, [s_tile_zmax];
    mov.b32 %f8, %r28;
    mov.b32 %f9, %r29;

HIZ_DONE:
    mul.lo.u32 %r38, %r19, %r4;   // bin_base = tile_id * max_tris
    add.u32 %r27, %r22, 255; shr.u32 %r27, %r27, 8; // Opt 25.1: n_batches (BATCH=256)
    @%p12 mov.u32 %r27, 1;
    mov.u32 %r39, 0;              // bi = 0
    mov.u32 %r15, 0;              // tightened = 0

    // =========================================================================
    // BATCH LOOP (Opt 25.1: BATCH = 256, 8-warp full-CTA ballot compaction, ~19.8 KB SMEM = 4 CTAs/SM!)
    // =========================================================================
BATCH_LOOP:
    setp.ge.u32 %p1, %r39, %r27;
    @%p1 bra OUTPUT_PHASE;
    @%p12 bra START_PIXELS;

    shl.b32 %r40, %r39, 8;        // base = bi * 256
    sub.u32 %r41, %r22, %r40;
    min.u32 %r41, %r41, 256;      // count = min(256, total - base)

    setp.eq.u32 %p1, %r9, 0;
    @%p1 st.shared.u32 [s_valid_cnt], 0;
    setp.lt.u32 %p1, %r9, 64;
    @!%p1 bra CLR_SUB_BAR;
        shl.b32 %r42, %r9, 2; mov.u32 %r43, s_sub; add.u32 %r43, %r43, %r42; st.shared.u32 [%r43], 0;
CLR_SUB_BAR:
    bar.sync 0;

    // Opt 25.1: All 8 warps (lid 0..255) cooperatively load/cull/setup 256 tris/batch!
    setp.lt.u32 %p29, %r9, %r41;
    @!%p29 bra BALLOT_COMPACT;

    add.u32 %r42, %r38, %r40; add.u32 %r42, %r42, %r9;
    mul.wide.u32 %rd14, %r42, 4; add.u64 %rd14, %rd3, %rd14;
    ld.global.nc/*L2P_256*/.u32 %r44, [%rd14]/*EF*/; // tid

    mul.wide.u32 %rd15, %r44, 80; add.u64 %rd15, %rd1, %rd15;
    ld.global.nc/*L2P_256*/.v4.f32 {%f11, %f12, %f13, %f14}, [%rd15+0]/*EF*/;
    ld.global.nc/*L2P*/.v4.f32 {%f15, %f16, %f17, %f18}, [%rd15+16]/*EF*/;
    ld.global.nc/*L2P*/.v4.f32 {%f19, %f20, %f21, %f22}, [%rd15+32]/*EF*/;

    mov.u32 %r47, 0; // default s_tkey = 0
    @!%p16 bra HIZ_CHK_GT;
        min.f32 %f23, %f13, %f17; min.f32 %f23, %f23, %f21;
        max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000;
        mov.b32 %r47, %f23; and.b32 %r47, %r47, 0x7FFFFFFF;
        setp.ne.u32 %p1, %r15, 0;
        @%p1 bra HIZ_LT_TIGHT;
        setp.eq.u32 %p1, %r16, 1;
        @!%p1 bra HIZ_LT_TIGHT;
            setp.ge.f32 %p1, %f23, %f9; @%p1 bra REJECT_TRI; bra HIZ_PASSED;
HIZ_LT_TIGHT:
        setp.gt.f32 %p1, %f23, %f9; @%p1 bra REJECT_TRI; bra HIZ_PASSED;

HIZ_CHK_GT:
    @!%p18 bra HIZ_CHK_EQ;
        max.f32 %f23, %f13, %f17; max.f32 %f23, %f23, %f21;
        max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000;
        mov.b32 %r45, %f23; and.b32 %r45, %r45, 0x7FFFFFFF;
        sub.u32 %r47, 0x3F800000, %r45;
        setp.ne.u32 %p1, %r15, 0;
        @%p1 bra HIZ_GT_TIGHT;
        setp.eq.u32 %p1, %r16, 4;
        @!%p1 bra HIZ_GT_TIGHT;
            setp.le.f32 %p1, %f23, %f8; @%p1 bra REJECT_TRI; bra HIZ_PASSED;
HIZ_GT_TIGHT:
        setp.lt.f32 %p1, %f23, %f8; @%p1 bra REJECT_TRI; bra HIZ_PASSED;

HIZ_CHK_EQ:
    @!%p19 bra HIZ_PASSED;
        min.f32 %f23, %f13, %f17; min.f32 %f23, %f23, %f21;
        max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000;
        max.f32 %f24, %f13, %f17; max.f32 %f24, %f24, %f21;
        max.f32 %f24, %f24, 0f00000000; min.f32 %f24, %f24, 0f3F800000;
        setp.lt.f32 %p1, %f24, %f8;
        setp.gt.f32 %p2, %f23, %f9;
        or.pred %p1, %p1, %p2;
        @%p1 bra REJECT_TRI;

HIZ_PASSED:
    ld.global.nc/*L2P*/.v4.f32 {%f25, %f26, %f27, %f28}, [%rd15+48]/*EF*/; // inv_area, minx, miny, maxx
    ld.global.nc/*L2P*/.u32    %r48,                     [%rd15+76]/*EF*/; // idx.w
    and.b32 %r49, %r48, 0xFFFF;

    cvt.rzi.s32.f32 %rs1, %f26; mov.b32 %rs5, %r23; sub.s32 %rs1, %rs1, %rs5;
    cvt.rzi.s32.f32 %rs2, %f28; sub.s32 %rs2, %rs2, %rs5;
    cvt.rzi.s32.f32 %rs3, %f27; mov.b32 %rs5, %r24; sub.s32 %rs3, %rs3, %rs5;
    mov.b32 %rs4, %r49; sub.s32 %rs4, %rs4, %rs5;
    setp.le.s32 %p1, %rs1, 15; setp.ge.s32 %p2, %rs2, 0; and.pred %p1, %p1, %p2;
    setp.le.s32 %p2, %rs3, 15; and.pred %p1, %p1, %p2;
    setp.ge.s32 %p2, %rs4, 0;  and.pred %p1, %p1, %p2;
    @!%p1 bra REJECT_TRI;

    max.s32 %rs1, %rs1, 0; min.s32 %rs2, %rs2, 15;
    max.s32 %rs3, %rs3, 0; min.s32 %rs4, %rs4, 15;
    mov.b32 %r50, %rs1; mov.b32 %r51, %rs2; mov.b32 %r52, %rs3; mov.b32 %r53, %rs4;
    bra BALLOT_COMPACT;

REJECT_TRI:
    setp.ne.u32 %p29, %r9, %r9; // keep = false
BALLOT_COMPACT:
    // 4-warp hardware ballot compaction: max 4 shared atomics instead of 128!
    vote.sync.ballot.b32 %r57, %p29, 0xffffffff;
    setp.eq.u32 %p1, %r57, 0;
    @%p1 bra LOAD_BAR;
    mov.u32 %r58, 1; shl.b32 %r58, %r58, %r11; sub.u32 %r58, %r58, 1;
    and.b32 %r58, %r57, %r58;
    popc.b32 %r58, %r58; // lane_rank (0..31)
    popc.b32 %r59, %r57; // warp_cnt (1..32)
    mov.u32 %r60, 0;
    setp.eq.u32 %p1, %r11, 0;
    @%p1 atom.shared.add.u32 %r60, [s_valid_cnt], %r59;
    shfl.sync.idx.b32 %r60, %r60, 0, 0x1f, 0xffffffff;
    @!%p29 bra LOAD_BAR;
    add.u32 %r58, %r60, %r58; // compact slot (0..127)

    mov.u32 %r54, 255;
    @!%p14 bra PACK_MB;
        ld.param.u64 %rd17, [p_disp_cmds];
        shr.u32 %r55, %r48, 16; and.b32 %r55, %r55, 0xFFF;
        shr.u32 %r56, %r55, 2; add.u32 %r56, %r56, 5632;
        mul.wide.u32 %rd16, %r56, 4; add.u64 %rd16, %rd17, %rd16;
        ld.global.nc.u32 %r57, [%rd16];
        and.b32 %r59, %r55, 3; shl.b32 %r59, %r59, 3;
        shr.u32 %r54, %r57, %r59; and.b32 %r54, %r54, 127;

PACK_MB:
    shl.b32 %r55, %r51, 4;  or.b32 %r55, %r55, %r50;
    shl.b32 %r56, %r52, 8;  or.b32 %r55, %r55, %r56;
    shl.b32 %r56, %r53, 12; or.b32 %r55, %r55, %r56;
    shl.b32 %r56, %r54, 16; or.b32 %r55, %r55, %r56;

    sub.f32 %f29, %f19, %f15; sub.f32 %f30, %f20, %f16;
    sub.f32 %f31, %f11, %f19; sub.f32 %f32, %f12, %f20;
    sub.f32 %f33, %f15, %f11; sub.f32 %f34, %f16, %f12;

    setp.lt.f32 %p1, %f30, 0f00000000; setp.eq.f32 %p2, %f30, 0f00000000; setp.gt.f32 %p3, %f29, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.u32 %r56, 0x20000000, 0, %p1;
    setp.lt.f32 %p1, %f32, 0f00000000; setp.eq.f32 %p2, %f32, 0f00000000; setp.gt.f32 %p3, %f31, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.u32 %r57, 0x40000000, 0, %p1; or.b32 %r56, %r56, %r57;
    setp.lt.f32 %p1, %f34, 0f00000000; setp.eq.f32 %p2, %f34, 0f00000000; setp.gt.f32 %p3, %f33, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.u32 %r57, 0x80000000, 0, %p1; or.b32 %r56, %r56, %r57;
    and.b32 %r57, %r44, 0x0FFFFFFF; or.b32 %r56, %r56, %r57;

    shl.b32 %r59, %r58, 4;

    setp.lt.f32 %p1, %f16, %f20; setp.eq.f32 %p2, %f16, %f20; setp.lt.f32 %p3, %f15, %f19; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f35, %f15, %f19; neg.f32 %f35, %f35; sub.f32 %f36, %f16, %f20; neg.f32 %f36, %f36;
    selp.f32 %f37, %f15, %f19, %p1; selp.f32 %f38, %f16, %f20, %p1;
    selp.f32 %f39, %f29, %f35, %p1; selp.f32 %f40, %f30, %f36, %p1; neg.f32 %f40, %f40;
    mov.u32 %r60, s_e0; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};

    setp.lt.f32 %p1, %f20, %f12; setp.eq.f32 %p2, %f20, %f12; setp.lt.f32 %p3, %f19, %f11; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f35, %f19, %f11; neg.f32 %f35, %f35; sub.f32 %f36, %f20, %f12; neg.f32 %f36, %f36;
    selp.f32 %f37, %f19, %f11, %p1; selp.f32 %f38, %f20, %f12, %p1;
    selp.f32 %f39, %f31, %f35, %p1; selp.f32 %f40, %f32, %f36, %p1; neg.f32 %f40, %f40;
    mov.u32 %r60, s_e1; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};

    setp.lt.f32 %p1, %f12, %f16; setp.eq.f32 %p2, %f12, %f16; setp.lt.f32 %p3, %f11, %f15; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f35, %f11, %f15; neg.f32 %f35, %f35; sub.f32 %f36, %f12, %f16; neg.f32 %f36, %f36;
    selp.f32 %f37, %f11, %f15, %p1; selp.f32 %f38, %f12, %f16, %p1;
    selp.f32 %f39, %f33, %f35, %p1; selp.f32 %f40, %f34, %f36, %p1; neg.f32 %f40, %f40;
    mov.u32 %r60, s_e2; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};

    sub.rn.f32 %f17, %f17, %f13; sub.rn.f32 %f21, %f21, %f13;
    mov.u32 %r60, s_zinv; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f13, %f17, %f21, %f25};
    shl.b32 %r59, %r58, 2;
    mov.u32 %r60, s_tid_tl; add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r56;
    mov.u32 %r60, s_mb;     add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r55;
    mov.u32 %r60, s_tkey;   add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r47;

    shr.u32 %r50, %r50, 3; shr.u32 %r51, %r51, 3; shr.u32 %r52, %r52, 2; shr.u32 %r53, %r53, 2;
    shr.u32 %r61, %r58, 5; and.b32 %r62, %r58, 31; mov.u32 %r63, 1; shl.b32 %r62, %r63, %r62;
    setp.eq.u32 %p2, %r50, 0; setp.eq.u32 %p3, %r51, 1;
    mov.u32 %r64, %r52;
SUB_RY:
    setp.gt.u32 %p1, %r64, %r53; @%p1 bra LOAD_BAR;
    shl.b32 %r65, %r64, 4; add.u32 %r65, %r65, %r61; shl.b32 %r65, %r65, 2;
    mov.u32 %r66, s_sub; add.u32 %r66, %r66, %r65;
    @%p2 atom.shared.or.b32 %r67, [%r66+0],  %r62;
    @%p3 atom.shared.or.b32 %r67, [%r66+32], %r62;
    add.u32 %r64, %r64, 1;
    bra SUB_RY;

LOAD_BAR:
    bar.sync 0;
    ld.shared.u32 %r68, [s_valid_cnt];
    setp.eq.u32 %p1, %r68, 0;
    @%p1 bra NEXT_BATCH_NOBAR;

START_PIXELS:
    @!%p21 bra AFTER_PIXELS;
    shl.b32 %r69, %r10, 5;
    mov.u32 %r70, s_sub; add.u32 %r70, %r70, %r69;
    mov.u32 %r71, 0;
PH_LOOP:
    setp.ge.u32 %p1, %r71, 8; @%p1 bra AFTER_PIXELS;
    shl.b32 %r72, %r71, 2; add.u32 %r73, %r70, %r72;
    ld.shared.u32 %r74, [%r73];
    shl.b32 %r75, %r71, 5;

TRI_LOOP:
    setp.eq.u32 %p1, %r74, 0; @%p1 bra NEXT_PH;
    brev.b32 %r76, %r74; clz.b32 %r77, %r76;
    add.u32  %r77, %r77, %r75;
    sub.u32  %r76, %r74, 1; and.b32 %r74, %r74, %r76;

    // 1-load packed integer AABB test
    shl.b32 %r78, %r77, 2;
    mov.u32 %r79, s_mb; add.u32 %r79, %r79, %r78; ld.shared.u32 %r80, [%r79];
    and.b32 %r81, %r80, 15;    setp.lt.u32 %p1, %r12, %r81;
    bfe.u32 %r81, %r80, 4, 4;  setp.gt.u32 %p2, %r12, %r81; or.pred %p1, %p1, %p2;
    bfe.u32 %r81, %r80, 8, 4;  setp.lt.u32 %p2, %r13, %r81; or.pred %p1, %p1, %p2;
    bfe.u32 %r81, %r80, 12, 4; setp.gt.u32 %p2, %r13, %r81; or.pred %p1, %p1, %p2;
    @%p1 bra TRI_LOOP;

    // Pre-edge depth key early-reject (skips s_e0/s_e1/s_e2 on occluded tris!)
    mov.u32 %r79, s_tkey; add.u32 %r79, %r79, %r78; ld.shared.u32 %r81, [%r79];
    setp.gt.u32 %p1, %r81, %r88;
    @%p1 bra TRI_LOOP;

    mov.u32 %r79, s_tid_tl; add.u32 %r79, %r79, %r78; ld.shared.u32 %r82, [%r79];
    shl.b32 %r83, %r77, 4;

    // Edge 0 (-dy pre-negated in s_e0.w, exact Kahan 2-FMA + 3-insn predicated top-left!)
    mov.u32 %r79, s_e0; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f41, %f38, %f40; neg.f32 %f42, %f41; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f41, %f37, %f39, %f41; add.rn.f32 %f41, %f41, %f42;
    and.b32 %r84, %r82, 0x20000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f41, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f41, 0f00000000;
    @%p2  bra TRI_LOOP;

    // Edge 1
    mov.u32 %r79, s_e1; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f43, %f38, %f40; neg.f32 %f42, %f43; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f43, %f37, %f39, %f43; add.rn.f32 %f43, %f43, %f42;
    and.b32 %r84, %r82, 0x40000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f43, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f43, 0f00000000;
    @%p2  bra TRI_LOOP;

    // Edge 2
    mov.u32 %r79, s_e2; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f44, %f38, %f40; neg.f32 %f42, %f44; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f44, %f37, %f39, %f44; add.rn.f32 %f44, %f44, %f42;
    and.b32 %r84, %r82, 0x80000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f44, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f44, 0f00000000;
    @%p2  bra TRI_LOOP;

    // Canonical barycentric depth z0 + dz1*l1 + dz2*l2 & NaN guard (strict .rn prevents ptxas FMA contraction vs GLSL precise!)
    mov.u32 %r79, s_zinv; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    mul.rn.f32 %f39, %f41, %f38;
    mul.rn.f32 %f40, %f43, %f38;
    sub.rn.f32 %f42, 0f3F800000, %f39; sub.rn.f32 %f42, %f42, %f40;
    fma.rn.f32 %f45, %f40, %f36, %f35;
    fma.rn.f32 %f45, %f42, %f37, %f45;
    max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000;
    setp.ge.f32 %p1, %f45, 0f00000000; setp.le.f32 %p2, %f45, 0f3F800000;
    and.pred %p1, %p1, %p2; @!%p1 bra TRI_LOOP;

    // Depth Test & Intra-Tile Early-Z
    @!%p16 bra DT_GT;
        setp.gt.f32 %p1, %f45, %f5;
        setp.eq.u32 %p2, %r16, 1; setp.ge.f32 %p3, %f45, %f3; and.pred %p2, %p2, %p3;
        or.pred %p1, %p1, %p2; @%p1 bra TRI_LOOP;
        bra BUILD_CAND;
DT_GT:
    @!%p18 bra DT_OTHER;
        setp.lt.f32 %p1, %f45, %f5;
        setp.eq.u32 %p2, %r16, 4; setp.le.f32 %p3, %f45, %f3; and.pred %p2, %p2, %p3;
        or.pred %p1, %p1, %p2; @%p1 bra TRI_LOOP;
        bra BUILD_CAND;
DT_OTHER:
    @!%p13 bra BUILD_CAND;
    setp.eq.u32 %p1, %r16, 0; @%p1 bra TRI_LOOP;
    setp.eq.u32 %p1, %r16, 7; @%p1 bra BUILD_CAND;
    setp.eq.u32 %p1, %r16, 5;
    @!%p1 bra DT_EQ;
        setp.eq.f32 %p2, %f45, %f3; @%p2 bra TRI_LOOP;
        bra BUILD_CAND;
DT_EQ:
    setp.ne.f32 %p1, %f45, %f3; @%p1 bra TRI_LOOP;

BUILD_CAND:
    and.b32 %r85, %r82, 0x0FFFFFFF; // tid
    setp.eq.u32 %p1, %r16, 7; not.pred %p2, %p13; or.pred %p1, %p1, %p2; or.pred %p1, %p1, %p28;
    @!%p1 bra PACK_Z;
        not.b32 %r84, %r85;
        bra PACK_DO;
PACK_Z:
    mov.b32 %r84, %f45; and.b32 %r84, %r84, 0x7FFFFFFF;
    sub.u32 %r86, 0x3F800000, %r84;
    selp.u32 %r84, %r86, %r84, %p17;
    // Vulkan equal-depth tie-break: LESS(1)/GREATER(4) keep min(tid); LEQUAL/GEQUAL/EQUAL/NOT_EQUAL keep max(tid) via ~tid (bit31=1).
    setp.eq.u32 %p1, %r16, 1; setp.eq.u32 %p2, %r16, 4; or.pred %p1, %p1, %p2;
    not.b32 %r86, %r85;
    selp.u32 %r85, %r85, %r86, %p1;
PACK_DO:
    mov.b64 %rd17, {%r85, %r84};
    setp.lt.u64 %p1, %rd17, %rd10;
    @!%p1 bra TRI_LOOP;
        mov.u64 %rd10, %rd17;
        @!%p28 mov.f32 %f5, %f45;
        shr.u32 %r30, %r80, 16; and.b32 %r30, %r30, 255; // bm = mat_id
        not.pred %p2, %p28; and.pred %p2, %p2, %p26;
        @%p2 add.u32 %r88, %r84, 4; // tighten my_bkey_p4!
        bra TRI_LOOP;

NEXT_PH:
    add.u32 %r71, %r71, 1;
    bra PH_LOOP;

AFTER_PIXELS:
    @%p12 bra OUTPUT_PHASE;
    @%p28 bra SYNC_NEXT_BATCH;
    add.u32 %r42, %r39, 1;
    setp.lt.u32 %p1, %r42, %r27;
    and.pred %p1, %p1, %p26;
    // Opt 25.1: Tighten Hi-Z every 2nd 256-tri batch (512-tri cadence, 2x fewer Hi-Z redux barriers!)
    and.b32 %r43, %r42, 1;
    setp.eq.u32 %p2, %r43, 1;
    and.pred %p1, %p1, %p2;
    @!%p1 bra SYNC_NEXT_BATCH;

    // 1-Cycle Hopper Hardware redux.sync Inter-Batch Live Hi-Z Tightening!
    @!%p16 bra TIGHTEN_GT;
        max.f32 %f10, %f5, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
        mov.b32 %r31, %f10; and.b32 %r31, %r31, 0x7FFFFFFF;
        selp.u32 %r32, %r31, 0, %p20;
        redux.sync.max.u32 %r34, %r32, 0xffffffff;
        setp.eq.u32 %p2, %r11, 0;
        @!%p2 bra TLT_B1;
            shl.b32 %r36, %r10, 2; mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r34;
TLT_B1:
        bar.sync 0;
        setp.lt.u32 %p2, %r9, 8;
        @!%p2 bra TLT_B2;
            shl.b32 %r36, %r9, 2; mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; ld.shared.u32 %r34, [%r37];
            redux.sync.max.u32 %r34, %r34, 0x000000ff;
            min.u32 %r34, %r29, %r34;
            setp.eq.u32 %p3, %r9, 0; @%p3 st.shared.u32 [s_tile_zmax], %r34;
TLT_B2:
        bar.sync 0;
        ld.shared.u32 %r29, [s_tile_zmax];
        mov.b32 %f9, %r29;
        mov.u32 %r15, 1;
        bra NEXT_BATCH_NOBAR;

TIGHTEN_GT:
    max.f32 %f10, %f5, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
    mov.b32 %r31, %f10; and.b32 %r31, %r31, 0x7FFFFFFF;
    selp.u32 %r32, %r31, 0x3F800000, %p20;
    redux.sync.min.u32 %r34, %r32, 0xffffffff;
    setp.eq.u32 %p2, %r11, 0;
    @!%p2 bra TGT_B1;
        shl.b32 %r36, %r10, 2; mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r34;
TGT_B1:
    bar.sync 0;
    setp.lt.u32 %p2, %r9, 8;
    @!%p2 bra TGT_B2;
        shl.b32 %r36, %r9, 2; mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; ld.shared.u32 %r34, [%r37];
        redux.sync.min.u32 %r34, %r34, 0x000000ff;
        max.u32 %r34, %r28, %r34;
        setp.eq.u32 %p3, %r9, 0; @%p3 st.shared.u32 [s_tile_zmin], %r34;
TGT_B2:
    bar.sync 0;
    ld.shared.u32 %r28, [s_tile_zmin];
    mov.b32 %f8, %r28;
    mov.u32 %r15, 1;
    bra NEXT_BATCH_NOBAR;

SYNC_NEXT_BATCH:
    bar.sync 0;
NEXT_BATCH_NOBAR:
    add.u32 %r39, %r39, 1;
    bra BATCH_LOOP;

    // =========================================================================
    // OUTPUT PHASE: Self-clear + Fused DepthOnly+HiZ / VisBuf + Nanite + CompactStn
    // =========================================================================
OUTPUT_PHASE:
    @%p12 bra OUT_DISPATCH;
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra OUT_DISPATCH;
        mul.wide.u32 %rd14, %r19, 4; add.u64 %rd14, %rd2, %rd14;
        st.global.u32 [%rd14], 0;
        @%p10 bra OUT_DISPATCH;
        ld.param.u32 %r31, [p_meta_idx];
        add.u32 %r31, %r31, 8; add.u32 %r31, %r31, %r19;
        mul.wide.u32 %rd14, %r31, 4; add.u64 %rd14, %rd2, %rd14;
        st.global.u32 [%rd14], 0;

OUT_DISPATCH:
    @!%p15 bra OUT_NORMAL_VIS;
    // Fused Single-Pass DepthOnly + HiZ
    @!%p20 bra OUT_FUSED_HIZ;
        @!%p27 bra OUT_FUSED_DEP;
            ld.param.u64 %rd13, [p_vis];
            mul.wide.u32 %rd14, %r25, 8; add.u64 %rd14, %rd13, %rd14;
            mov.u64 %rd15, 0xFFFFFFFFFFFFFFFF;
            st.global.u64 [%rd14], %rd15;
OUT_FUSED_DEP:
        setp.eq.u64 %p1, %rd10, 0xFFFFFFFFFFFFFFFF;
        @%p1 bra OUT_FUSED_HIZ;
        mov.b64 {%r31, %r32}, %rd10;
        setp.gt.u32 %p1, %r32, 0x3F800000;
        @%p1 bra OUT_FUSED_HIZ;
            sub.u32 %r33, 0x3F800000, %r32;
            selp.u32 %r32, %r33, %r32, %p17;
            mov.b32 %f3, %r32;
            ld.param.u64 %rd13, [p_depth];
            mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd13, %rd14;
            @!%p31 st.global/*L2P*/.f32 [%rd14], %f3/*EL*/;
            @!%p31 bra OUT_FUSED_HIZ;
            @%p17  red.global.max.u32 [%rd14], %r32;
            @!%p17 red.global.min.u32 [%rd14], %r32;
OUT_FUSED_HIZ:
    @!%p24 bra CHK_COMPACT_STN;

WRITE_HIZ_F3:
    max.f32 %f10, %f3, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
    mov.b32 %r31, %f10; and.b32 %r31, %r31, 0x7FFFFFFF;
    selp.u32 %r32, %r31, 0x7F7FFFFF, %p20;
    selp.u32 %r33, %r31, 0,          %p20;
    redux.sync.min.u32 %r34, %r32, 0xffffffff;
    redux.sync.max.u32 %r35, %r33, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    @!%p1 bra WHIZ_B1;
        shl.b32 %r36, %r10, 2;
        mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r34;
        mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r35;
WHIZ_B1:
    bar.sync 0;
    setp.lt.u32 %p1, %r9, 8;
    @!%p1 bra CHK_COMPACT_STN;
        shl.b32 %r36, %r9, 2;
        mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; ld.shared.u32 %r34, [%r37];
        mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; ld.shared.u32 %r35, [%r37];
        redux.sync.min.u32 %r34, %r34, 0x000000ff;
        redux.sync.max.u32 %r35, %r35, 0x000000ff;
        setp.eq.u32 %p2, %r9, 0;
        @!%p2 bra CHK_COMPACT_STN;
            ld.param.u64 %rd14, [p_tile_hiz];
            mul.wide.u32 %rd15, %r19, 8; add.u64 %rd14, %rd14, %rd15;
            @!%p31 st.global.v2.u32 [%rd14], {%r34, %r35};
            @!%p31 bra CHK_COMPACT_STN;
            @%p17  red.global.max.u32 [%rd14+0], %r34;
            @%p17  red.global.max.u32 [%rd14+4], %r35;
            @!%p17 red.global.min.u32 [%rd14+0], %r34;
            @!%p17 red.global.min.u32 [%rd14+4], %r35;
    bra CHK_COMPACT_STN;

OUT_NORMAL_VIS:
    @!%p20 bra OUT_CHK_NANITE;
    setp.ne.u64 %p1, %rd10, 0xFFFFFFFFFFFFFFFF;
    or.pred %p1, %p1, %p27;
    @!%p1 bra OUT_CHK_NANITE;
        ld.param.u64 %rd13, [p_vis];
        mul.wide.u32 %rd14, %r25, 8; add.u64 %rd14, %rd13, %rd14;
        st.global/*L2P*/.u64 [%rd14], %rd10/*EL*/;

OUT_CHK_NANITE:
    @!%p14 bra CHK_COMPACT_STN;

NANITE_EMIT:
    setp.lt.u32 %p1, %r9, 4;
    @!%p1 bra NAN_B0;
        shl.b32 %r41, %r9, 2;
        mov.u32 %r42, s_mmask; add.u32 %r42, %r42, %r41; st.shared.u32 [%r42], 0;
NAN_B0:
    bar.sync 0;
    mov.u32 %r40, 255;
    setp.ne.u64 %p1, %rd10, 0xFFFFFFFFFFFFFFFF;
    and.pred %p1, %p1, %p20;
    @!%p1 bra NAN_BITS;
        setp.lt.u32 %p2, %r30, 128;
        @%p2 mov.u32 %r40, %r30;
        @%p2 bra NAN_BITS;
            // Fallback for pre-existing CuRast micro-tri hit in vis_px (decode bit31-inverted later-wins tid!)
            mov.b64 {%r41, %r42}, %rd10;
            and.b32 %r43, %r41, 0x80000000; setp.ne.u32 %p2, %r43, 0;
            not.b32 %r43, %r41; selp.u32 %r41, %r43, %r41, %p2;
            mul.wide.u32 %rd14, %r41, 80; add.u64 %rd14, %rd1, %rd14;
            ld.global.nc.u32 %r43, [%rd14+76];
            shr.u32 %r43, %r43, 16; and.b32 %r43, %r43, 0xFFF;
            shr.u32 %r44, %r43, 2; add.u32 %r44, %r44, 5632;
            ld.param.u64 %rd15, [p_disp_cmds];
            mul.wide.u32 %rd14, %r44, 4; add.u64 %rd14, %rd15, %rd14;
            ld.global.nc.u32 %r45, [%rd14];
            and.b32 %r46, %r43, 3; shl.b32 %r46, %r46, 3;
            shr.u32 %r40, %r45, %r46; and.b32 %r40, %r40, 127;
NAN_BITS:
    mov.u32 %r47, 1;
    and.b32 %r48, %r40, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r40, 5;
    setp.eq.u32 %p1, %r49, 0; selp.u32 %r43, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 1; selp.u32 %r44, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 2; selp.u32 %r45, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 3; selp.u32 %r46, %r48, 0, %p1;
    redux.sync.or.b32 %r43, %r43, 0xffffffff;
    redux.sync.or.b32 %r44, %r44, 0xffffffff;
    redux.sync.or.b32 %r45, %r45, 0xffffffff;
    redux.sync.or.b32 %r46, %r46, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    @!%p1 bra NAN_B1;
        setp.ne.u32 %p2, %r43, 0; @%p2 atom.shared.or.b32 %r48, [s_mmask+0],  %r43;
        setp.ne.u32 %p2, %r44, 0; @%p2 atom.shared.or.b32 %r48, [s_mmask+4],  %r44;
        setp.ne.u32 %p2, %r45, 0; @%p2 atom.shared.or.b32 %r48, [s_mmask+8],  %r45;
        setp.ne.u32 %p2, %r46, 0; @%p2 atom.shared.or.b32 %r48, [s_mmask+12], %r46;
NAN_B1:
    bar.sync 0;
    setp.ge.u32 %p1, %r9, 4;
    @%p1 bra CHK_COMPACT_STN;
    ld.param.u64 %rd13, [p_active_tiles];
    ld.param.u64 %rd15, [p_disp_cmds];
    shl.b32 %r50, %r9, 5;
    shl.b32 %r51, %r9, 2;
    mov.u32 %r52, s_mmask; add.u32 %r52, %r52, %r51; ld.shared.u32 %r49, [%r52];
NAN_ELP:
    setp.eq.u32 %p1, %r49, 0; @%p1 bra CHK_COMPACT_STN;
    brev.b32 %r52, %r49; clz.b32 %r53, %r52;
    sub.u32 %r52, %r49, 1; and.b32 %r49, %r49, %r52;
    add.u32 %r53, %r53, %r50;
    shl.b32 %r54, %r53, 2; add.u32 %r54, %r54, 5120;
    mul.wide.u32 %rd14, %r54, 4; add.u64 %rd14, %rd15, %rd14;
    atom.global.add.u32 %r55, [%rd14], 1;
    add.u32 %r56, %r53, 1; mad.lo.u32 %r56, %r56, %r14, %r55;
    mul.wide.u32 %rd14, %r56, 4; add.u64 %rd14, %rd13, %rd14;
    st.global.u32 [%rd14], %r19;
    bra NAN_ELP;

CHK_COMPACT_STN:
    @!%p23 bra NEXT_TILE;
    setp.eq.u32 %p1, %r9, 0;
    @%p1 st.shared.u32 [s_any], 0;
    bar.sync 0;
    setp.ne.u64 %p1, %rd10, 0xFFFFFFFFFFFFFFFF;
    and.pred %p1, %p1, %p20;
    selp.u32 %r31, 1, 0, %p1;
    redux.sync.or.b32 %r31, %r31, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0; setp.ne.u32 %p2, %r31, 0; and.pred %p1, %p1, %p2;
    @%p1 atom.shared.or.b32 %r32, [s_any], 1;
    bar.sync 0;
    setp.ne.u32 %p1, %r9, 0; @%p1 bra NEXT_TILE;
    ld.shared.u32 %r31, [s_any];
    setp.eq.u32 %p1, %r31, 0; @%p1 bra NEXT_TILE;
        ld.param.u64 %rd15, [p_disp_cmds];
        add.u64 %rd14, %rd15, 16800; // &disp_cmds[4200]
        atom.global.add.u32 %r32, [%rd14], 1;
        add.u32 %r32, %r14, %r32;   // num_tiles + slot
        ld.param.u64 %rd13, [p_active_tiles];
        mul.wide.u32 %rd14, %r32, 4; add.u64 %rd14, %rd13, %rd14;
        st.global.u32 [%rd14], %r19;

NEXT_TILE:
    @!%p11 bra EXIT;
    bar.sync 0;
    bra WS_LOOP;

EXIT:
    ret;
}
)PTX";

// ============================================================================
// PTX MODULE 2: hopper_dpx_fine_bpeel (peel_mode == 5, sp_blend k=2..6, <=64 regs, 0 B .local)
//   Register-packed 32-bit ascending-tid Top-K (t0..t5 = 6 regs instead of 12!)
// ============================================================================
static const char* kPtxDpxFineBpeel = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_dpx_fine_bpeel(
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
    .param .u64 p_vis,
    .param .u64 p_depth,
    .param .u64 p_active_tiles,
    .param .u64 p_disp_cmds,
    .param .u64 p_stencil,
    .param .u32 p_width,
    .param .u32 p_height,
    .param .u32 p_tiles_x,
    .param .u32 p_max_tris,
    .param .u32 p_flags,
    .param .u32 p_tiles_y,
    .param .f32 p_min_db,
    .param .f32 p_max_db,
    .param .u32 p_flags2,
    .param .u32 p_meta_idx,
    .param .u32 p_stn_f,
    .param .u32 p_stn_b,
    .param .u32 p_stn_refs,
    .param .u32 p_stn_flags,
    .param .u32 p_active_base,
    .param .u32 p_in_hdr_idx
)
.maxntid 256, 1, 1
.minnctapersm 4
{
    .shared .align 16 .b8 s_e0[4096];     // Opt 23.1: 256 * 16B (all 8 warps load cooperatively, 4x fewer barriers!)
    .shared .align 16 .b8 s_e1[4096];     // 256 * 16B
    .shared .align 16 .b8 s_e2[4096];     // 256 * 16B
    .shared .align 16 .b8 s_zinv[4096];   // 256 * 16B
    .shared .align 4  .u32 s_tid_tl[256]; // 1024B
    .shared .align 4  .u32 s_mb[256];     // 1024B: cx0|(cx1<<4)|(cy0<<8)|(cy1<<12)|(mat_id<<16)
    .shared .align 4  .u32 s_tkey[256];   // Opt 24.1a: 1024B pre-edge per-pixel ref_d depth key!
    .shared .align 4  .u32 s_sub[64];     // 256B: 8 sub-tiles x 8 uint32 words (256 bits/sub-tile)
    .shared .align 4  .u32 s_valid_cnt;
    .shared .align 4  .u32 s_work_idx;
    .shared .align 4  .u32 s_tile_zmin;
    .shared .align 4  .u32 s_tile_zmax;
    .shared .align 4  .u32 s_act_mask;    // Opt 21.1b: (act_row_mask<<16) | act_col_or for sp_cont_round
    .shared .align 4  .u32 s_min_cut;     // Opt 21.1b: min prev_cut_tid across active pixels (pre-load tri reject!)
    .shared .align 4  .u32 s_max_cut;     // Opt 24.1b: max t_last across active pixels when all have has_more==true!
    .shared .align 4  .u32 s_min_wcut;    // Opt 27.1a: min of per-sub-tile s_wzmax[0..7] (triggers pre-load bbox/sub-tile cull!)
    .shared .align 4  .u32 s_wlo[8];      // Opt 28.2: per-8x4 sub-tile inclusive lower tid bound (0 in r0, pcut+1 in cont, 0xFFFFFFFF if inactive)
    .shared .align 4  .u32 s_sub_kref[8]; // Opt 28.2: per-8x4 sub-tile static Hi-Z key bound (pass iff tri_best_key < s_sub_kref[sub])
    .shared .align 4  .u32 s_wzmin[8];
    .shared .align 4  .u32 s_wzmax[8];
    .shared .align 4  .u32 s_any;
    .shared .align 4  .u32 s_mmask[24];

    .reg .u64 %rd<16>;
    .reg .u32 %r<96>;
    .reg .u32 %r_pcut, %r_rkey, %r_tcut, %r_b6, %r_b7, %r_b8, %r_b9;
    .reg .s32 %rs<6>;
    .reg .f32 %f<46>;
    .reg .pred %p<30>;
    .reg .pred %p_cont, %p_chit, %p_ktc, %p_bbd, %p_shiz;
    /*L2_INIT*/

    // Keep ONLY 3 core BDA pointers persistent across BP_TRI_LOOP; load all others on demand (0 B .local spill!)
    ld.param.u64 %rd1, [p_tris];
    ld.param.u64 %rd2, [p_tile_counts];
    ld.param.u64 %rd3, [p_tile_bins];

    ld.param.u32 %r1, [p_width];
    ld.param.u32 %r2, [p_height];
    ld.param.u32 %r3, [p_tiles_x];
    ld.param.u32 %r4, [p_max_tris];
    ld.param.u32 %r5, [p_flags];
    ld.param.u32 %r6, [p_tiles_y];
    ld.param.u32 %r7, [p_flags2];

    mov.u32 %r9, %tid.x;          // lid (0..255)
    shr.u32 %r10, %r9, 5;         // sub (0..7)
    and.b32 %r11, %r9, 31;        // lane (0..31)
    and.b32 %r12, %r11, 7;
    and.b32 %r31, %r10, 1; shl.b32 %r31, %r31, 3; or.b32 %r12, %r12, %r31; // lx
    shr.u32 %r13, %r11, 3;
    shr.u32 %r31, %r10, 1; shl.b32 %r31, %r31, 2; or.b32 %r13, %r13, %r31; // ly

    mul.lo.u32 %r14, %r3, %r6;    // num_tiles
    shr.u32 %r16, %r5, 4;  and.b32 %r16, %r16, 7; // dop (0..7)
    shr.u32 %r17, %r7, 13; and.b32 %r17, %r17, 7;
    shr.u32 %r31, %r7, 25; and.b32 %r31, %r31, 8;
    or.b32  %r17, %r17, %r31; // sp_k (2..10)

    and.b32 %r31, %r5, 32768;  setp.ne.u32 %p10, %r31, 0; // direct_2d
    and.b32 %r31, %r7, 4;      setp.ne.u32 %p11, %r31, 0; // persistent_ws
    and.b32 %r31, %r5, 65536;  setp.ne.u32 %p12, %r31, 0; // small_tri_direct
    and.b32 %r31, %r5, 8;      setp.ne.u32 %p13, %r31, 0;
    and.b32 %r31, %r7, 1;      setp.eq.u32 %p1,  %r31, 0;
    and.pred %p13, %p13, %p1;                             // dtest
    and.b32 %r31, %r7, 65536;  setp.ne.u32 %p14, %r31, 0;
    not.pred %p1, %p12; and.pred %p14, %p14, %p1;         // nanite_cls
    and.b32 %r31, %r7, 131072; setp.ne.u32 %p15, %r31, 0;
    and.pred %p15, %p15, %p14;                            // per_layer_nanite
    and.b32 %r31, %r5, 262144; setp.ne.u32 %p16, %r31, 0; // db_en
    ld.param.u32 %r31, [p_stn_flags];
    and.b32 %r32, %r31, 1; setp.ne.u32 %p17, %r32, 0;     // early_stn
    and.b32 %r32, %r31, 2; setp.ne.u32 %p18, %r32, 0;
    and.pred %p18, %p18, %p17;                            // compact_stn
    setp.eq.u32 %p22, %r16, 1; setp.eq.u32 %p1, %r16, 3; or.pred %p22, %p22, %p1;
    and.pred %p22, %p22, %p13;                            // bp_hiz_less (LESS/LEQUAL && dtest)
    setp.eq.u32 %p23, %r16, 4; setp.eq.u32 %p1, %r16, 6; or.pred %p23, %p23, %p1;
    and.pred %p23, %p23, %p13;                            // bp_hiz_greater (GREATER/GEQUAL && dtest)
    setp.eq.u32 %p24, %r16, 2; and.pred %p24, %p24, %p13; // bp_hiz_equal (EQUAL && dtest)
    and.b32 %r31, %r7, 0x00080000; setp.ne.u32 %p_cont, %r31, 0; // Opt 21.1b: sp_cont_round

    @!%p11 bra BP_NON_PERS;
    @%p10 mov.u32 %r18, %r14;
    @%p10 bra BP_HAVE_NACT;
        ld.param.u64 %rd10, [p_disp_cmds];
        ld.param.u32 %r31, [p_in_hdr_idx];
        mul.wide.u32 %rd11, %r31, 4; add.u64 %rd10, %rd10, %rd11;
        ld.global.u32 %r18, [%rd10];
BP_HAVE_NACT:
    min.u32 %r18, %r18, %r14;
    setp.eq.u32 %p1, %r18, 0; @%p1 bra BP_EXIT;

BP_WS_LOOP:
    setp.ne.u32 %p1, %r9, 0; @%p1 bra BP_WS_WAIT;
        ld.param.u64 %rd10, [p_disp_cmds];
        ld.param.u32 %r31, [p_flags2];
        shr.u32 %r31, %r31, 3; and.b32 %r31, %r31, 31; add.u32 %r31, %r31, 4224;
        mul.wide.u32 %rd11, %r31, 4; add.u64 %rd10, %rd10, %rd11;
        atom.global.add.u32 %r31, [%rd10], 1;
        st.shared.u32 [s_work_idx], %r31;
BP_WS_WAIT:
    bar.sync 0;
    ld.shared.u32 %r31, [s_work_idx];
    setp.ge.u32 %p1, %r31, %r18; @%p1 bra BP_EXIT;
    @%p10 mov.u32 %r19, %r31;
    @%p10 bra BP_WS_GOT_TID;
        ld.param.u32 %r32, [p_active_base];
        add.u32 %r31, %r31, %r32;
        ld.param.u64 %rd10, [p_active_tiles];
        mul.wide.u32 %rd11, %r31, 4; add.u64 %rd10, %rd10, %rd11;
        ld.global.nc.u32 %r19, [%rd10];
BP_WS_GOT_TID:
    setp.ge.u32 %p1, %r19, %r14; @%p1 bra BP_NEXT_TILE;
    div.u32 %r21, %r19, %r3; mul.lo.u32 %r20, %r21, %r3; sub.u32 %r20, %r19, %r20;
    bra BP_RUN_TILE;

BP_NON_PERS:
    @%p10 mov.u32 %r20, %ctaid.x;
    @%p10 mov.u32 %r21, %ctaid.y;
    @%p10 mad.lo.u32 %r19, %r21, %r3, %r20;
    @%p10 bra BP_RUN_TILE;
        mov.u32 %r31, %ctaid.x;
        ld.param.u32 %r32, [p_active_base];
        add.u32 %r31, %r31, %r32;
        ld.param.u64 %rd10, [p_active_tiles];
        mul.wide.u32 %rd11, %r31, 4; add.u64 %rd10, %rd10, %rd11;
        ld.global.nc.u32 %r19, [%rd10];
        div.u32 %r21, %r19, %r3;
        mul.lo.u32 %r20, %r21, %r3;
        sub.u32 %r20, %r19, %r20;

BP_RUN_TILE:
    shl.b32 %r23, %r20, 4; shl.b32 %r24, %r21, 4;
    add.u32 %r31, %r23, %r12; add.u32 %r32, %r24, %r13;
    setp.lt.u32 %p20, %r31, %r1; setp.lt.u32 %p1, %r32, %r2; and.pred %p20, %p20, %p1;
    mad.lo.u32 %r25, %r32, %r1, %r31; selp.u32 %r25, %r25, 0, %p20;
    cvt.rn.f32.u32 %f6, %r31; add.f32 %f6, %f6, 0f3F000000;
    cvt.rn.f32.u32 %f7, %r32; add.f32 %f7, %f7, 0f3F000000;

    @!%p12 bra BP_LD_CNT;
        ld.param.u32 %r31, [p_meta_idx];
        add.u32 %r31, %r31, 5; mul.wide.u32 %rd10, %r31, 4; add.u64 %rd10, %rd2, %rd10;
        ld.global.nc.u32 %r22, [%rd10]; min.u32 %r22, %r22, 64;
        setp.eq.u32 %p1, %r22, 0; @%p1 bra BP_NEXT_TILE;
        bra BP_EARLY_STN;

BP_LD_CNT:
    mul.wide.u32 %rd10, %r19, 4; add.u64 %rd10, %rd2, %rd10;
    ld.global.u32 %r22, [%rd10]; min.u32 %r22, %r22, %r4;
    setp.ne.u32 %p1, %r22, 0; @%p1 bra BP_EARLY_STN;
        @%p10 bra BP_NEXT_TILE;
        @%p_cont bra BP_NEXT_TILE;
        setp.ne.u32 %p1, %r9, 0; @%p1 bra BP_NEXT_TILE;
        ld.param.u32 %r31, [p_meta_idx];
        add.u32 %r31, %r31, 8; add.u32 %r31, %r31, %r19;
        mul.wide.u32 %rd10, %r31, 4; add.u64 %rd10, %rd2, %rd10;
        st.global.u32 [%rd10], 0;
        bra BP_NEXT_TILE;

BP_EARLY_STN:
    mov.pred %p21, %p20;
    @!%p17 bra BP_CHK_STD;
    mov.u32 %r33, 0;
    @!%p20 bra BP_ESTN_RED;
        ld.param.u64 %rd10, [p_stencil];
        mul.wide.u32 %rd11, %r25, 4; add.u64 %rd10, %rd10, %rd11;
        ld.global.nc.u32 %r34, [%rd10]; and.b32 %r34, %r34, 255;
        ld.param.u32 %r35, [p_stn_f]; ld.param.u32 %r36, [p_stn_b]; ld.param.u32 %r37, [p_stn_refs];
        shr.u32 %r38, %r35, 16; and.b32 %r38, %r38, 255;
        and.b32 %r39, %r37, 255; and.b32 %r39, %r39, %r38;
        and.b32 %r40, %r34, %r38; and.b32 %r41, %r35, 7;
        setp.eq.u32 %p1, %r41, 7; selp.u32 %r33, 1, 0, %p1;
        setp.eq.u32 %p1, %r41, 1; setp.lt.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 2; setp.eq.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 3; setp.le.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 4; setp.gt.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 5; setp.ne.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 6; setp.ge.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        shr.u32 %r38, %r36, 16; and.b32 %r38, %r38, 255;
        shr.u32 %r39, %r37, 8; and.b32 %r39, %r39, 255; and.b32 %r39, %r39, %r38;
        and.b32 %r40, %r34, %r38; and.b32 %r41, %r36, 7;
        setp.eq.u32 %p1, %r41, 7; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 1; setp.lt.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 2; setp.eq.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 3; setp.le.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 4; setp.gt.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 5; setp.ne.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
        setp.eq.u32 %p1, %r41, 6; setp.ge.u32 %p2, %r39, %r40; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r33, 1;
BP_ESTN_RED:
    setp.ne.u32 %p21, %r33, 0;
    setp.eq.u32 %p1, %r9, 0; @%p1 st.shared.u32 [s_any], 0;
    bar.sync 0;
    redux.sync.or.b32 %r34, %r33, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0; setp.ne.u32 %p2, %r34, 0; and.pred %p1, %p1, %p2;
    @%p1 atom.shared.or.b32 %r35, [s_any], 1;
    bar.sync 0;
    ld.shared.u32 %r34, [s_any];
    setp.ne.u32 %p1, %r34, 0; @%p1 bra BP_CHK_STD;
        @%p12 bra BP_NEXT_TILE;
        setp.ne.u32 %p1, %r9, 0; @%p1 bra BP_NEXT_TILE;
        mul.wide.u32 %rd10, %r19, 4; add.u64 %rd10, %rd2, %rd10;
        st.global.u32 [%rd10], 0;
        @%p10 bra BP_NEXT_TILE;
        ld.param.u32 %r31, [p_meta_idx];
        add.u32 %r31, %r31, 8; add.u32 %r31, %r31, %r19;
        mul.wide.u32 %rd10, %r31, 4; add.u64 %rd10, %rd2, %rd10;
        st.global.u32 [%rd10], 0;
        bra BP_NEXT_TILE;

BP_CHK_STD:
    @!%p12 bra BP_INIT_STATE;
    setp.eq.u32 %p1, %r9, 0; @%p1 st.shared.u32 [s_valid_cnt], 0;
    setp.lt.u32 %p1, %r9, 64;
    @!%p1 bra BP_STD_BAR0;
        shl.b32 %r31, %r9, 2; mov.u32 %r32, s_sub; add.u32 %r32, %r32, %r31; st.shared.u32 [%r32], 0;
BP_STD_BAR0:
    bar.sync 0;
    setp.ge.u32 %p1, %r9, %r22; @%p1 bra BP_STD_BAR1;
        mul.wide.u32 %rd10, %r9, 4; add.u64 %rd10, %rd3, %rd10;
        ld.global.nc.u32 %r44, [%rd10];
        mul.wide.u32 %rd11, %r44, 80; add.u64 %rd11, %rd1, %rd11;
        ld.global.nc.v4.f32 {%f11, %f12, %f13, %f14}, [%rd11+0];
        ld.global.nc.v4.f32 {%f15, %f16, %f17, %f18}, [%rd11+16];
        ld.global.nc.v4.f32 {%f19, %f20, %f21, %f22}, [%rd11+32];
        ld.global.nc.v4.f32 {%f25, %f26, %f27, %f28}, [%rd11+48];
        ld.global.nc.u32    %r48,                     [%rd11+76];
        and.b32 %r49, %r48, 0xFFFF;
        cvt.rzi.s32.f32 %rs1, %f26; mov.b32 %rs5, %r23; sub.s32 %rs1, %rs1, %rs5;
        cvt.rzi.s32.f32 %rs2, %f28; sub.s32 %rs2, %rs2, %rs5;
        cvt.rzi.s32.f32 %rs3, %f27; mov.b32 %rs5, %r24; sub.s32 %rs3, %rs3, %rs5;
        mov.b32 %rs4, %r49; sub.s32 %rs4, %rs4, %rs5;
        setp.le.s32 %p1, %rs1, 15; setp.ge.s32 %p2, %rs2, 0; and.pred %p1, %p1, %p2;
        setp.le.s32 %p2, %rs3, 15; and.pred %p1, %p1, %p2;
        setp.ge.s32 %p2, %rs4, 0;  and.pred %p1, %p1, %p2;
        @!%p1 bra BP_STD_BAR1;
        max.s32 %rs1, %rs1, 0; min.s32 %rs2, %rs2, 15;
        max.s32 %rs3, %rs3, 0; min.s32 %rs4, %rs4, 15;
        mov.b32 %r50, %rs1; mov.b32 %r51, %rs2; mov.b32 %r52, %rs3; mov.b32 %r53, %rs4;
        mov.u32 %r54, 255;
        shl.b32 %r55, %r51, 4; or.b32 %r55, %r55, %r50; shl.b32 %r56, %r52, 8; or.b32 %r55, %r55, %r56;
        shl.b32 %r56, %r53, 12; or.b32 %r55, %r55, %r56; shl.b32 %r56, %r54, 16; or.b32 %r55, %r55, %r56;
        sub.f32 %f29, %f19, %f15; sub.f32 %f30, %f20, %f16;
        sub.f32 %f31, %f11, %f19; sub.f32 %f32, %f12, %f20;
        sub.f32 %f33, %f15, %f11; sub.f32 %f34, %f16, %f12;
        setp.lt.f32 %p1, %f30, 0f00000000; setp.eq.f32 %p2, %f30, 0f00000000; setp.gt.f32 %p3, %f29, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        selp.u32 %r56, 0x20000000, 0, %p1;
        setp.lt.f32 %p1, %f32, 0f00000000; setp.eq.f32 %p2, %f32, 0f00000000; setp.gt.f32 %p3, %f31, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        selp.u32 %r57, 0x40000000, 0, %p1; or.b32 %r56, %r56, %r57;
        setp.lt.f32 %p1, %f34, 0f00000000; setp.eq.f32 %p2, %f34, 0f00000000; setp.gt.f32 %p3, %f33, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        selp.u32 %r57, 0x80000000, 0, %p1; or.b32 %r56, %r56, %r57;
        and.b32 %r57, %r44, 0x0FFFFFFF; or.b32 %r56, %r56, %r57;
        atom.shared.add.u32 %r58, [s_valid_cnt], 1;
        shl.b32 %r59, %r58, 4;
        setp.lt.f32 %p1, %f16, %f20; setp.eq.f32 %p2, %f16, %f20; setp.lt.f32 %p3, %f15, %f19; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        sub.f32 %f35, %f15, %f19; neg.f32 %f35, %f35; sub.f32 %f36, %f16, %f20; neg.f32 %f36, %f36;
        selp.f32 %f37, %f15, %f19, %p1; selp.f32 %f38, %f16, %f20, %p1; selp.f32 %f39, %f29, %f35, %p1; selp.f32 %f40, %f30, %f36, %p1; neg.f32 %f40, %f40;
        mov.u32 %r60, s_e0; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};
        setp.lt.f32 %p1, %f20, %f12; setp.eq.f32 %p2, %f20, %f12; setp.lt.f32 %p3, %f19, %f11; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        sub.f32 %f35, %f19, %f11; neg.f32 %f35, %f35; sub.f32 %f36, %f20, %f12; neg.f32 %f36, %f36;
        selp.f32 %f37, %f19, %f11, %p1; selp.f32 %f38, %f20, %f12, %p1; selp.f32 %f39, %f31, %f35, %p1; selp.f32 %f40, %f32, %f36, %p1; neg.f32 %f40, %f40;
        mov.u32 %r60, s_e1; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};
        setp.lt.f32 %p1, %f12, %f16; setp.eq.f32 %p2, %f12, %f16; setp.lt.f32 %p3, %f11, %f15; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
        sub.f32 %f35, %f11, %f15; neg.f32 %f35, %f35; sub.f32 %f36, %f12, %f16; neg.f32 %f36, %f36;
        selp.f32 %f37, %f11, %f15, %p1; selp.f32 %f38, %f12, %f16, %p1; selp.f32 %f39, %f33, %f35, %p1; selp.f32 %f40, %f34, %f36, %p1; neg.f32 %f40, %f40;
        mov.u32 %r60, s_e2; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};
        sub.rn.f32 %f17, %f17, %f13; sub.rn.f32 %f21, %f21, %f13;
        mov.u32 %r60, s_zinv; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f13, %f17, %f21, %f25};
        shl.b32 %r59, %r58, 2;
        mov.u32 %r60, s_tid_tl; add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r56;
        mov.u32 %r60, s_mb;     add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r55;
        shr.u32 %r50, %r50, 3; shr.u32 %r51, %r51, 3; shr.u32 %r52, %r52, 2; shr.u32 %r53, %r53, 2;
        shr.u32 %r61, %r58, 5; and.b32 %r62, %r58, 31; mov.u32 %r63, 1; shl.b32 %r62, %r63, %r62;
        setp.eq.u32 %p2, %r50, 0; setp.eq.u32 %p3, %r51, 1;
        mov.u32 %r64, %r52;
BP_STD_RY:
        setp.gt.u32 %p1, %r64, %r53; @%p1 bra BP_STD_BAR1;
        shl.b32 %r65, %r64, 4; add.u32 %r65, %r65, %r61; shl.b32 %r65, %r65, 2;
        mov.u32 %r66, s_sub; add.u32 %r66, %r66, %r65;
        @%p2 atom.shared.or.b32 %r67, [%r66+0], %r62;
        @%p3 atom.shared.or.b32 %r67, [%r66+32], %r62;
        add.u32 %r64, %r64, 1;
        bra BP_STD_RY;
BP_STD_BAR1:
    bar.sync 0;
    ld.shared.u32 %r68, [s_valid_cnt];
    setp.eq.u32 %p1, %r68, 0; @%p1 bra BP_NEXT_TILE;

BP_INIT_STATE:
    mov.f32 %f3, 0f00000000;
    mov.u32 %r26, 0; // ref_u
    or.pred %p1, %p13, %p16;
    and.pred %p1, %p1, %p21;
    @!%p1 bra BP_INIT_TOPK;
        ld.param.u64 %rd10, [p_depth];
        mul.wide.u32 %rd11, %r25, 4; add.u64 %rd10, %rd10, %rd11;
        ld.global.nc.f32 %f3, [%rd10];
        mov.b32 %r26, %f3; and.b32 %r26, %r26, 0x7FFFFFFF;
        @!%p16 bra BP_INIT_TOPK;
            ld.param.f32 %f1, [p_min_db]; ld.param.f32 %f2, [p_max_db];
            setp.ge.f32 %p2, %f3, %f1; setp.le.f32 %p3, %f3, %f2;
            and.pred %p2, %p2, %p3; and.pred %p21, %p21, %p2;

BP_INIT_TOPK:
    // Opt 21.1b: Exact sp_cont_round prev_cut_tid + s_min_cut + s_act_mask + zero-active early clear!
    mov.u32 %r_pcut, 0xFFFFFFFF;
    @!%p_cont bra BP_CONT_DONE;
        @!%p21 bra BP_CONT_REDUX;
            ld.param.u64 %rd10, [p_vis];
            mul.lo.u32 %r31, %r1, %r2;
            sub.u32 %r32, %r17, 1;
            mad.lo.u32 %r32, %r32, %r31, %r25;
            mul.wide.u32 %rd11, %r32, 8; add.u64 %rd10, %rd10, %rd11;
            ld.global/*L2P*/.u32 %r_pcut, [%rd10]/*EL*/;
            setp.ne.u32 %p1, %r_pcut, 0xFFFFFFFF;
            and.pred %p21, %p21, %p1;
BP_CONT_REDUX:
        setp.eq.u32 %p1, %r9, 0;
        @%p1 st.shared.u32 [s_any], 0;
        @%p1 st.shared.u32 [s_act_mask], 0;
        @%p1 st.shared.u32 [s_min_cut], 0xFFFFFFFF;
        bar.sync 0;
        mov.u32 %r31, 1;
        shl.b32 %r32, %r31, %r12; selp.u32 %r32, %r32, 0, %p21;
        shl.b32 %r33, %r31, %r13; selp.u32 %r33, %r33, 0, %p21;
        redux.sync.or.b32 %r34, %r32, 0xffffffff;
        redux.sync.or.b32 %r35, %r33, 0xffffffff;
        shl.b32 %r35, %r35, 16; or.b32 %r34, %r34, %r35;
        selp.u32 %r32, %r_pcut, 0xFFFFFFFF, %p21;
        redux.sync.min.u32 %r35, %r32, 0xffffffff;
        // Opt 28.2: Store per-8x4 sub-tile inclusive lower tid bound s_wlo[sub] (0xFFFFFFFF if sub-tile inactive)
        setp.eq.u32 %p2, %r11, 0;
        @!%p2 bra BP_CONT_WLO_SKIP;
            setp.eq.u32 %p3, %r35, 0xFFFFFFFF;
            add.u32 %r36, %r35, 1;
            selp.u32 %r36, 0xFFFFFFFF, %r36, %p3;
            shl.b32 %r37, %r10, 2;
            mov.u32 %r38, s_wlo; add.u32 %r38, %r38, %r37;
            st.shared.u32 [%r38], %r36;
BP_CONT_WLO_SKIP:
        setp.ne.u32 %p1, %r34, 0;
        and.pred %p1, %p1, %p2;
        @%p1 atom.shared.or.b32 %r31, [s_act_mask], %r34;
        @%p1 atom.shared.min.u32 %r31, [s_min_cut], %r35;
        @%p1 st.shared.u32 [s_any], 1;
        bar.sync 0;
        ld.shared.u32 %r31, [s_any];
        setp.ne.u32 %p1, %r31, 0;
        @%p1 bra BP_CONT_DONE;
            @!%p20 bra BP_NEXT_TILE;
            ld.param.u64 %rd10, [p_vis];
            mul.wide.u32 %rd11, %r25, 8; add.u64 %rd10, %rd10, %rd11;
            mul.lo.u32 %r31, %r1, %r2; mul.wide.u32 %rd11, %r31, 8;
            mov.u64 %rd12, 0xFFFFFFFFFFFFFFFF;
            mov.u32 %r32, 0;
BP_CONT_ZCLR:
            setp.ge.u32 %p1, %r32, %r17; @%p1 bra BP_NEXT_TILE;
            st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
            add.u64 %rd10, %rd10, %rd11;
            add.u32 %r32, %r32, 1;
            bra BP_CONT_ZCLR;
BP_CONT_DONE:
    // Exact Tile Hi-Z + Opt 28.2 Per-8x4 Sub-Tile Static Hi-Z s_sub_kref[8] on dense tiles (total >= 16)
    mov.f32 %f8, 0f00000000;      // tile_zmin
    mov.f32 %f9, 0f3F800000;      // tile_zmax
    setp.ne.u32 %p_shiz, %r9, %r9; // false
    @%p12 bra BP_HIZ_DONE;
    setp.lt.u32 %p1, %r22, 16;
    @%p1 bra BP_HIZ_DONE;
    or.pred %p1, %p22, %p23; or.pred %p1, %p1, %p24;
    @!%p1 bra BP_HIZ_DONE;
        max.f32 %f10, %f3, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
        mov.b32 %r31, %f10; and.b32 %r31, %r31, 0x7FFFFFFF;
        selp.u32 %r32, %r31, 0x3F800000, %p21;
        selp.u32 %r33, %r31, 0,          %p21;
        redux.sync.min.u32 %r34, %r32, 0xffffffff;
        redux.sync.max.u32 %r35, %r33, 0xffffffff;
        vote.sync.any.pred %p3, %p21, 0xffffffff;
        or.pred %p_shiz, %p22, %p23;
        setp.ne.u32 %p1, %r11, 0;
        @%p1 bra BP_HIZ_BAR1;
            shl.b32 %r36, %r10, 2;
            mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r34;
            mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r35;
            @!%p_shiz bra BP_HIZ_BAR1;
                sub.u32 %r38, 0x3F800000, %r34;
                selp.u32 %r38, %r38, %r35, %p23; // base key bound (LT/LE: wzmax, GT/GE: 0x3F800000 - wzmin)
                setp.eq.u32 %p1, %r16, 3; setp.eq.u32 %p2, %r16, 6; or.pred %p1, %p1, %p2; // LEQUAL or GEQUAL
                add.u32 %r37, %r38, 1;
                selp.u32 %r38, %r37, %r38, %p1;
                selp.u32 %r38, %r38, 0, %p3; // inactive sub-tile -> 0 (never passes tri_best_key < 0)
                mov.u32 %r37, s_sub_kref; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r38;
BP_HIZ_BAR1:
        bar.sync 0;
        setp.ge.u32 %p1, %r9, 8;
        @%p1 bra BP_HIZ_BAR2;
            shl.b32 %r36, %r9, 2;
            mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; ld.shared.u32 %r34, [%r37];
            mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; ld.shared.u32 %r35, [%r37];
            redux.sync.min.u32 %r34, %r34, 0x000000ff;
            redux.sync.max.u32 %r35, %r35, 0x000000ff;
            setp.eq.u32 %p2, %r9, 0;
            @%p2 st.shared.u32 [s_tile_zmin], %r34;
            @%p2 st.shared.u32 [s_tile_zmax], %r35;
BP_HIZ_BAR2:
        bar.sync 0;
        ld.shared.u32 %r28, [s_tile_zmin];
        ld.shared.u32 %r29, [s_tile_zmax];
        mov.b32 %f8, %r28;
        mov.b32 %f9, %r29;
BP_HIZ_DONE:
    // Opt 24.1a: Precompute per-pixel ref_d key + 4 ULP margin for 2-cycle pre-edge occlusion reject!
    mov.u32 %r_rkey, 0xFFFFFFFF;
    @%p12 bra BP_RKEY_DONE;
    or.pred %p1, %p22, %p23;
    @!%p1 bra BP_RKEY_DONE;
        max.f32 %f10, %f3, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
        mov.b32 %r31, %f10; and.b32 %r31, %r31, 0x7FFFFFFF;
        sub.u32 %r32, 0x3F800000, %r31;
        selp.u32 %r_rkey, %r32, %r31, %p23;
        add.u32 %r_rkey, %r_rkey, 4;
BP_RKEY_DONE:
    // 6x 32-bit ascending-tid registers (%r88..%r93) + 2x packed 8-bit mat_ids (%r94, %r95)
    mov.u32 %r88, 0xFFFFFFFF; // t0
    mov.u32 %r89, 0xFFFFFFFF; // t1
    mov.u32 %r90, 0xFFFFFFFF; // t2
    mov.u32 %r91, 0xFFFFFFFF; // t3
    mov.u32 %r92, 0xFFFFFFFF; // t4
    mov.u32 %r93, 0xFFFFFFFF; // t5
    mov.u32 %r_b6, 0xFFFFFFFF; // t6
    mov.u32 %r_b7, 0xFFFFFFFF; // t7
    mov.u32 %r_b8, 0xFFFFFFFF; // t8
    mov.u32 %r_b9, 0xFFFFFFFF; // t9
    mov.u32 %r94, 0x00FFFFFF; // m0 | (m1<<8) | (m2<<16)
    mov.u32 %r95, 0x00FFFFFF; // m3 | (m4<<8) | (m5<<16)
    mov.u32 %r_tcut, 0xFFFFFFFF; // Opt 27.1b: hoisted per-pixel cutoff (t_last once has_more==true)
    setp.eq.u32 %p25, %r1, 0; // exact has_more = false (zero false-positive overflow!)

    mul.lo.u32 %r38, %r19, %r4;
    add.u32 %r27, %r22, 255; shr.u32 %r27, %r27, 8;
    @%p12 mov.u32 %r27, 1;
    mov.u32 %r39, 0;

BP_BATCH_LOOP:
    setp.ge.u32 %p1, %r39, %r27; @%p1 bra BP_OUTPUT;
    @%p12 bra BP_PIXELS;

    shl.b32 %r40, %r39, 8; sub.u32 %r41, %r22, %r40; min.u32 %r41, %r41, 256;
    setp.eq.u32 %p1, %r9, 0; @%p1 st.shared.u32 [s_valid_cnt], 0;
    setp.eq.u32 %p2, %r39, 0; and.pred %p2, %p1, %p2;
    @%p2 st.shared.u32 [s_max_cut], 0xFFFFFFFF;
    @%p2 st.shared.u32 [s_min_wcut], 0xFFFFFFFF;
    setp.lt.u32 %p1, %r9, 8; setp.eq.u32 %p2, %r39, 0; and.pred %p1, %p1, %p2;
    @!%p1 bra BP_CLR_SUB;
        shl.b32 %r42, %r9, 2;
        mov.u32 %r43, s_wzmax; add.u32 %r43, %r43, %r42; st.shared.u32 [%r43], 0xFFFFFFFF;
        @!%p_cont mov.u32 %r43, s_wlo;
        @!%p_cont add.u32 %r43, %r43, %r42;
        @!%p_cont st.shared.u32 [%r43], 0;
        @!%p_shiz mov.u32 %r43, s_sub_kref;
        @!%p_shiz add.u32 %r43, %r43, %r42;
        @!%p_shiz st.shared.u32 [%r43], 0xFFFFFFFF;
BP_CLR_SUB:
    setp.lt.u32 %p1, %r9, 64;
    @!%p1 bra BP_CLR_BAR;
        shl.b32 %r42, %r9, 2; mov.u32 %r43, s_sub; add.u32 %r43, %r43, %r42; st.shared.u32 [%r43], 0;
BP_CLR_BAR:
    bar.sync 0;

    // Opt 23.1: All 8 warps (256 threads) cooperatively load/cull/setup 256 tris/batch!
    setp.lt.u32 %p29, %r9, %r41;
    @!%p29 bra BP_BALLOT_COMPACT;

    add.u32 %r42, %r38, %r40; add.u32 %r42, %r42, %r9;
    mul.wide.u32 %rd10, %r42, 4; add.u64 %rd10, %rd3, %rd10;
    ld.global.nc/*L2P_256*/.u32 %r44, [%rd10]/*EF*/;
    // Opt 24.1b: Exact s_max_cut pre-load reject (skips 80B tris[] once all active pixels have sp_k + has_more!)
    ld.shared.u32 %r45, [s_max_cut];
    setp.ge.u32 %p1, %r44, %r45;
    @%p1 bra BP_REJECT_TRI;
    @!%p_cont bra BP_CHK_EARLY_BB;
        ld.shared.u32 %r45, [s_min_cut];
        setp.le.u32 %p1, %r44, %r45;
        @%p1 bra BP_REJECT_TRI;
BP_CHK_EARLY_BB:
    // Opt 24.1c + Opt 27.1a: On sp_cont_round OR when tid >= s_min_wcut (at least 1 sub-tile saturated),
    // load ONLY 20B bbox FIRST and check s_act_mask + per-sub-tile s_wzmax[sub] BEFORE 48B s0/s1/s2!
    ld.shared.u32 %r45, [s_min_wcut];
    setp.ge.u32 %p_bbd, %r44, %r45;
    or.pred %p_bbd, %p_bbd, %p_cont;
    @!%p_bbd bra BP_LD_TRI;
        mul.wide.u32 %rd11, %r44, 80; add.u64 %rd11, %rd1, %rd11;
        ld.global.nc/*L2P*/.v4.f32 {%f25, %f26, %f27, %f28}, [%rd11+48]/*EF*/;
        ld.global.nc/*L2P*/.u32    %r48,                     [%rd11+76]/*EF*/;
        and.b32 %r49, %r48, 0xFFFF;
        cvt.rzi.s32.f32 %rs1, %f26; mov.b32 %rs5, %r23; sub.s32 %rs1, %rs1, %rs5;
        cvt.rzi.s32.f32 %rs2, %f28; sub.s32 %rs2, %rs2, %rs5;
        cvt.rzi.s32.f32 %rs3, %f27; mov.b32 %rs5, %r24; sub.s32 %rs3, %rs3, %rs5;
        mov.b32 %rs4, %r49; sub.s32 %rs4, %rs4, %rs5;
        setp.le.s32 %p1, %rs1, 15; setp.ge.s32 %p2, %rs2, 0; and.pred %p1, %p1, %p2;
        setp.le.s32 %p2, %rs3, 15; and.pred %p1, %p1, %p2;
        setp.ge.s32 %p2, %rs4, 0;  and.pred %p1, %p1, %p2;
        @!%p1 bra BP_REJECT_TRI;
        max.s32 %rs1, %rs1, 0; min.s32 %rs2, %rs2, 15;
        max.s32 %rs3, %rs3, 0; min.s32 %rs4, %rs4, 15;
        setp.gt.s32 %p1, %rs1, %rs2; @%p1 bra BP_REJECT_TRI;
        setp.gt.s32 %p1, %rs3, %rs4; @%p1 bra BP_REJECT_TRI;
        mov.b32 %r50, %rs1; mov.b32 %r51, %rs2; mov.b32 %r52, %rs3; mov.b32 %r53, %rs4;
        @!%p_cont bra BP_WPRE_CHK;
            ld.shared.u32 %r54, [s_act_mask];
            mov.u32 %r55, 2; shl.b32 %r55, %r55, %r51;
            mov.u32 %r56, 1; shl.b32 %r56, %r56, %r50;
            sub.u32 %r55, %r55, %r56;
            and.b32 %r55, %r55, %r54;
            setp.eq.u32 %p1, %r55, 0; @%p1 bra BP_REJECT_TRI;
            shr.u32 %r54, %r54, 16;
            mov.u32 %r55, 2; shl.b32 %r55, %r55, %r53;
            mov.u32 %r56, 1; shl.b32 %r56, %r56, %r52;
            sub.u32 %r55, %r55, %r56;
            and.b32 %r55, %r55, %r54;
            setp.eq.u32 %p1, %r55, 0; @%p1 bra BP_REJECT_TRI;
BP_WPRE_CHK:
        // Opt 28.2: Compute exact 8-bit live sub-tile mask (%r49) checking s_wlo[sub] <= tid < s_wzmax[sub]
        // Rejects inactive sub-tiles, already-shaded sub-tiles (r>=1), AND saturated sub-tiles BEFORE 48B s0/s1/s2!
        shr.u32 %r54, %r50, 3; shr.u32 %r55, %r51, 3;
        shr.u32 %r56, %r52, 2; shr.u32 %r57, %r53, 2;
        setp.eq.u32 %p2, %r54, 0; setp.eq.u32 %p3, %r55, 1;
        mov.u32 %r49, 0;
BP_WPRE_LP:
        setp.gt.u32 %p1, %r56, %r57; @%p1 bra BP_WPRE_END;
        shl.b32 %r59, %r56, 3;
        mov.u32 %r60, s_wzmax; add.u32 %r60, %r60, %r59;
        mov.u32 %r62, s_wlo;   add.u32 %r62, %r62, %r59;
        shl.b32 %r63, %r56, 1;
        mov.u32 %r58, 1; shl.b32 %r58, %r58, %r63;
        @!%p2 bra BP_WPRE_R;
            ld.shared.u32 %r61, [%r60+0]; setp.lt.u32 %p1, %r44, %r61;
            ld.shared.u32 %r61, [%r62+0]; setp.ge.u32 %p4, %r44, %r61;
            and.pred %p1, %p1, %p4;
            @%p1 or.b32 %r49, %r49, %r58;
BP_WPRE_R:
        @!%p3 bra BP_WPRE_N;
            shl.b32 %r58, %r58, 1;
            ld.shared.u32 %r61, [%r60+4]; setp.lt.u32 %p1, %r44, %r61;
            ld.shared.u32 %r61, [%r62+4]; setp.ge.u32 %p4, %r44, %r61;
            and.pred %p1, %p1, %p4;
            @%p1 or.b32 %r49, %r49, %r58;
BP_WPRE_N:
        add.u32 %r56, %r56, 1;
        bra BP_WPRE_LP;
BP_WPRE_END:
        setp.eq.u32 %p1, %r49, 0; @%p1 bra BP_REJECT_TRI;
        bra BP_LD_S012;
BP_LD_TRI:
    mul.wide.u32 %rd11, %r44, 80; add.u64 %rd11, %rd1, %rd11;
BP_LD_S012:
    ld.global.nc/*L2P_256*/.v4.f32 {%f11, %f12, %f13, %f14}, [%rd11+0]/*EF*/;
    ld.global.nc/*L2P*/.v4.f32 {%f15, %f16, %f17, %f18}, [%rd11+16]/*EF*/;
    ld.global.nc/*L2P*/.v4.f32 {%f19, %f20, %f21, %f22}, [%rd11+32]/*EF*/;

    // Exact Loader Tile Hi-Z Cull + Opt 24.1a tri_best_key (%r47) for 2-cycle per-pixel pre-edge occlusion reject!
    mov.u32 %r47, 0;
    @!%p22 bra BP_HIZ_GT;
        min.f32 %f23, %f13, %f17; min.f32 %f23, %f23, %f21;
        max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000;
        mov.b32 %r47, %f23; and.b32 %r47, %r47, 0x7FFFFFFF;
        setp.eq.u32 %p1, %r16, 1;
        @!%p1 bra BP_HIZ_LE;
            setp.ge.f32 %p1, %f23, %f9; @%p1 bra BP_REJECT_TRI; bra BP_HIZ_OK;
BP_HIZ_LE:
        setp.gt.f32 %p1, %f23, %f9; @%p1 bra BP_REJECT_TRI; bra BP_HIZ_OK;
BP_HIZ_GT:
    @!%p23 bra BP_HIZ_EQ;
        max.f32 %f23, %f13, %f17; max.f32 %f23, %f23, %f21;
        max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000;
        mov.b32 %r45, %f23; and.b32 %r45, %r45, 0x7FFFFFFF;
        sub.u32 %r47, 0x3F800000, %r45;
        setp.eq.u32 %p1, %r16, 4;
        @!%p1 bra BP_HIZ_GE;
            setp.le.f32 %p1, %f23, %f8; @%p1 bra BP_REJECT_TRI; bra BP_HIZ_OK;
BP_HIZ_GE:
        setp.lt.f32 %p1, %f23, %f8; @%p1 bra BP_REJECT_TRI; bra BP_HIZ_OK;
BP_HIZ_EQ:
    @!%p24 bra BP_HIZ_OK;
        min.f32 %f23, %f13, %f17; min.f32 %f23, %f23, %f21;
        max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000;
        max.f32 %f24, %f13, %f17; max.f32 %f24, %f24, %f21;
        max.f32 %f24, %f24, 0f00000000; min.f32 %f24, %f24, 0f3F800000;
        setp.lt.f32 %p1, %f24, %f8; setp.gt.f32 %p2, %f23, %f9; or.pred %p1, %p1, %p2;
        @%p1 bra BP_REJECT_TRI;

BP_HIZ_OK:
    @%p_bbd bra BP_SUBMASK_SHIZ; // Opt 24.1c/27.1a/28.2: bbox + s_wlo + s_wzmax already built %r49 before s0/s1/s2!
    ld.global.nc/*L2P*/.v4.f32 {%f25, %f26, %f27, %f28}, [%rd11+48]/*EF*/;
    ld.global.nc/*L2P*/.u32    %r48,                     [%rd11+76]/*EF*/;
    and.b32 %r49, %r48, 0xFFFF;

    cvt.rzi.s32.f32 %rs1, %f26; mov.b32 %rs5, %r23; sub.s32 %rs1, %rs1, %rs5;
    cvt.rzi.s32.f32 %rs2, %f28; sub.s32 %rs2, %rs2, %rs5;
    cvt.rzi.s32.f32 %rs3, %f27; mov.b32 %rs5, %r24; sub.s32 %rs3, %rs3, %rs5;
    mov.b32 %rs4, %r49; sub.s32 %rs4, %rs4, %rs5;
    setp.le.s32 %p1, %rs1, 15; setp.ge.s32 %p2, %rs2, 0; and.pred %p1, %p1, %p2;
    setp.le.s32 %p2, %rs3, 15; and.pred %p1, %p1, %p2;
    setp.ge.s32 %p2, %rs4, 0;  and.pred %p1, %p1, %p2;
    @!%p1 bra BP_REJECT_TRI;

    max.s32 %rs1, %rs1, 0; min.s32 %rs2, %rs2, 15;
    max.s32 %rs3, %rs3, 0; min.s32 %rs4, %rs4, 15;
    mov.b32 %r50, %rs1; mov.b32 %r51, %rs2; mov.b32 %r52, %rs3; mov.b32 %r53, %rs4;
    // Build exact 8-bit live sub-tile mask (%r49) for !%p_bbd (checks s_wzmax + s_sub_kref)
    shr.u32 %r54, %r50, 3; shr.u32 %r55, %r51, 3;
    shr.u32 %r56, %r52, 2; shr.u32 %r57, %r53, 2;
    setp.eq.u32 %p2, %r54, 0; setp.eq.u32 %p3, %r55, 1;
    mov.u32 %r49, 0;
BP_SM_LP:
    setp.gt.u32 %p1, %r56, %r57; @%p1 bra BP_SM_END;
    shl.b32 %r59, %r56, 3;
    mov.u32 %r60, s_sub_kref; add.u32 %r60, %r60, %r59;
    shl.b32 %r63, %r56, 1;
    mov.u32 %r58, 1; shl.b32 %r58, %r58, %r63;
    @!%p2 bra BP_SM_R;
        ld.shared.u32 %r61, [%r60+0]; setp.lt.u32 %p1, %r47, %r61;
        @%p1 or.b32 %r49, %r49, %r58;
BP_SM_R:
    @!%p3 bra BP_SM_N;
        shl.b32 %r58, %r58, 1;
        ld.shared.u32 %r61, [%r60+4]; setp.lt.u32 %p1, %r47, %r61;
        @%p1 or.b32 %r49, %r49, %r58;
BP_SM_N:
    add.u32 %r56, %r56, 1;
    bra BP_SM_LP;
BP_SM_END:
    setp.eq.u32 %p1, %r49, 0; @%p1 bra BP_REJECT_TRI;
    bra BP_BALLOT_COMPACT;

BP_SUBMASK_SHIZ:
    // Filter %p_bbd's %r49 against per-sub-tile static Hi-Z s_sub_kref[8] (rejects occluded sub-tiles before ballot/edges!)
    @!%p_shiz bra BP_BALLOT_COMPACT;
    mov.u32 %r54, %r49;
    mov.u32 %r49, 0;
BP_SHIZ_F_LP:
    setp.eq.u32 %p1, %r54, 0; @%p1 bra BP_SHIZ_F_END;
    brev.b32 %r55, %r54; clz.b32 %r55, %r55;
    sub.u32 %r56, %r54, 1; and.b32 %r54, %r54, %r56;
    shl.b32 %r57, %r55, 2; mov.u32 %r58, s_sub_kref; add.u32 %r58, %r58, %r57;
    ld.shared.u32 %r59, [%r58];
    setp.lt.u32 %p1, %r47, %r59;
    mov.u32 %r60, 1; shl.b32 %r60, %r60, %r55;
    @%p1 or.b32 %r49, %r49, %r60;
    bra BP_SHIZ_F_LP;
BP_SHIZ_F_END:
    setp.eq.u32 %p1, %r49, 0; @%p1 bra BP_REJECT_TRI;
    bra BP_BALLOT_COMPACT;

BP_REJECT_TRI:
    setp.ne.u32 %p29, %r9, %r9; // keep = false
BP_BALLOT_COMPACT:
    vote.sync.ballot.b32 %r57, %p29, 0xffffffff;
    setp.eq.u32 %p1, %r57, 0; @%p1 bra BP_LOAD_BAR;
    mov.u32 %r58, 1; shl.b32 %r58, %r58, %r11; sub.u32 %r58, %r58, 1;
    and.b32 %r58, %r57, %r58;
    popc.b32 %r58, %r58; // lane_rank
    popc.b32 %r59, %r57; // warp_cnt
    mov.u32 %r60, 0;
    setp.eq.u32 %p1, %r11, 0;
    @%p1 atom.shared.add.u32 %r60, [s_valid_cnt], %r59;
    shfl.sync.idx.b32 %r60, %r60, 0, 0x1f, 0xffffffff;
    @!%p29 bra BP_LOAD_BAR;
    add.u32 %r58, %r60, %r58; // compact slot (0..127)

    mov.u32 %r54, 255;
    @!%p14 bra BP_PACK_MB;
        ld.param.u64 %rd13, [p_disp_cmds];
        shr.u32 %r55, %r48, 16; and.b32 %r55, %r55, 0xFFF;
        shr.u32 %r56, %r55, 2; add.u32 %r56, %r56, 5632;
        mul.wide.u32 %rd12, %r56, 4; add.u64 %rd12, %rd13, %rd12;
        ld.global.nc.u32 %r57, [%rd12];
        and.b32 %r59, %r55, 3; shl.b32 %r59, %r59, 3;
        shr.u32 %r54, %r57, %r59; and.b32 %r54, %r54, 127;

BP_PACK_MB:
    shl.b32 %r55, %r51, 4; or.b32 %r55, %r55, %r50; shl.b32 %r56, %r52, 8; or.b32 %r55, %r55, %r56;
    shl.b32 %r56, %r53, 12; or.b32 %r55, %r55, %r56; shl.b32 %r56, %r54, 16; or.b32 %r55, %r55, %r56;

    sub.f32 %f29, %f19, %f15; sub.f32 %f30, %f20, %f16;
    sub.f32 %f31, %f11, %f19; sub.f32 %f32, %f12, %f20;
    sub.f32 %f33, %f15, %f11; sub.f32 %f34, %f16, %f12;
    setp.lt.f32 %p1, %f30, 0f00000000; setp.eq.f32 %p2, %f30, 0f00000000; setp.gt.f32 %p3, %f29, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.u32 %r56, 0x20000000, 0, %p1;
    setp.lt.f32 %p1, %f32, 0f00000000; setp.eq.f32 %p2, %f32, 0f00000000; setp.gt.f32 %p3, %f31, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.u32 %r57, 0x40000000, 0, %p1; or.b32 %r56, %r56, %r57;
    setp.lt.f32 %p1, %f34, 0f00000000; setp.eq.f32 %p2, %f34, 0f00000000; setp.gt.f32 %p3, %f33, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.u32 %r57, 0x80000000, 0, %p1; or.b32 %r56, %r56, %r57;
    and.b32 %r57, %r44, 0x0FFFFFFF; or.b32 %r56, %r56, %r57;

    shl.b32 %r59, %r58, 4;
    setp.lt.f32 %p1, %f16, %f20; setp.eq.f32 %p2, %f16, %f20; setp.lt.f32 %p3, %f15, %f19; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f35, %f15, %f19; neg.f32 %f35, %f35; sub.f32 %f36, %f16, %f20; neg.f32 %f36, %f36;
    selp.f32 %f37, %f15, %f19, %p1; selp.f32 %f38, %f16, %f20, %p1; selp.f32 %f39, %f29, %f35, %p1; selp.f32 %f40, %f30, %f36, %p1; neg.f32 %f40, %f40;
    mov.u32 %r60, s_e0; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};
    setp.lt.f32 %p1, %f20, %f12; setp.eq.f32 %p2, %f20, %f12; setp.lt.f32 %p3, %f19, %f11; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f35, %f19, %f11; neg.f32 %f35, %f35; sub.f32 %f36, %f20, %f12; neg.f32 %f36, %f36;
    selp.f32 %f37, %f19, %f11, %p1; selp.f32 %f38, %f20, %f12, %p1; selp.f32 %f39, %f31, %f35, %p1; selp.f32 %f40, %f32, %f36, %p1; neg.f32 %f40, %f40;
    mov.u32 %r60, s_e1; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};
    setp.lt.f32 %p1, %f12, %f16; setp.eq.f32 %p2, %f12, %f16; setp.lt.f32 %p3, %f11, %f15; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f35, %f11, %f15; neg.f32 %f35, %f35; sub.f32 %f36, %f12, %f16; neg.f32 %f36, %f36;
    selp.f32 %f37, %f11, %f15, %p1; selp.f32 %f38, %f12, %f16, %p1; selp.f32 %f39, %f33, %f35, %p1; selp.f32 %f40, %f34, %f36, %p1; neg.f32 %f40, %f40;
    mov.u32 %r60, s_e2; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};
    sub.rn.f32 %f17, %f17, %f13; sub.rn.f32 %f21, %f21, %f13;
    mov.u32 %r60, s_zinv; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f13, %f17, %f21, %f25};
    shl.b32 %r59, %r58, 2;
    mov.u32 %r60, s_tid_tl; add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r56;
    mov.u32 %r60, s_mb;     add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r55;
    mov.u32 %r60, s_tkey;   add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r47;
    // Opt 28.2: Scatter s_sub bits strictly for live sub-tiles in %r49 (0 SMEM reads!)
    shr.u32 %r61, %r58, 5; shl.b32 %r61, %r61, 2;
    and.b32 %r62, %r58, 31; mov.u32 %r63, 1; shl.b32 %r62, %r63, %r62;
    mov.u32 %r64, s_sub; add.u32 %r64, %r64, %r61;
BP_SUB_LP:
    setp.eq.u32 %p1, %r49, 0; @%p1 bra BP_LOAD_BAR;
    brev.b32 %r65, %r49; clz.b32 %r65, %r65;
    sub.u32 %r66, %r49, 1; and.b32 %r49, %r49, %r66;
    shl.b32 %r65, %r65, 5; add.u32 %r65, %r64, %r65;
    atom.shared.or.b32 %r67, [%r65], %r62;
    bra BP_SUB_LP;

BP_LOAD_BAR:
    bar.sync 0;
    ld.shared.u32 %r68, [s_valid_cnt];
    setp.eq.u32 %p1, %r68, 0; @%p1 bra BP_NEXT_NOBAR;

BP_PIXELS:
    @!%p21 bra BP_AFTER_PX;
    shl.b32 %r69, %r10, 5;
    mov.u32 %r70, s_sub; add.u32 %r70, %r70, %r69;
    mov.u32 %r71, 0;
BP_PH_LOOP:
    setp.ge.u32 %p1, %r71, 8; @%p1 bra BP_AFTER_PX;
    shl.b32 %r72, %r71, 2; add.u32 %r73, %r70, %r72;
    ld.shared.u32 %r74, [%r73];
    shl.b32 %r75, %r71, 5;

BP_TRI_LOOP:
    setp.eq.u32 %p1, %r74, 0; @%p1 bra BP_NEXT_PH;
    brev.b32 %r76, %r74; clz.b32 %r77, %r76;
    add.u32  %r77, %r77, %r75;
    sub.u32  %r76, %r74, 1; and.b32 %r74, %r74, %r76;

    shl.b32 %r78, %r77, 2;
    // Opt 27.1b: Check hoisted 1-reg %r_tcut & sp_cont %r_pcut FIRST (3 cycles -> skips s_mb/4x bfe/s_tkey/3x Kahan!)
    mov.u32 %r79, s_tid_tl; add.u32 %r79, %r79, %r78; ld.shared.u32 %r82, [%r79];
    and.b32 %r85, %r82, 0x0FFFFFFF; // v = tid
    setp.ge.u32 %p1, %r85, %r_tcut;
    @%p1 bra BP_TRI_LOOP;
    setp.le.u32 %p1, %r85, %r_pcut;
    and.pred %p1, %p1, %p_cont;
    @%p1 bra BP_TRI_LOOP;

    mov.u32 %r79, s_mb; add.u32 %r79, %r79, %r78; ld.shared.u32 %r80, [%r79];
    and.b32 %r81, %r80, 15;    setp.lt.u32 %p1, %r12, %r81;
    bfe.u32 %r81, %r80, 4, 4;  setp.gt.u32 %p2, %r12, %r81; or.pred %p1, %p1, %p2;
    bfe.u32 %r81, %r80, 8, 4;  setp.lt.u32 %p2, %r13, %r81; or.pred %p1, %p1, %p2;
    bfe.u32 %r81, %r80, 12, 4; setp.gt.u32 %p2, %r13, %r81; or.pred %p1, %p1, %p2;
    @%p1 bra BP_TRI_LOOP;

    // Opt 24.1a: Exact 2-cycle pre-edge per-pixel ref_d occlusion reject (skips 3x Kahan edges on occluded quads/hair!)
    mov.u32 %r79, s_tkey; add.u32 %r79, %r79, %r78; ld.shared.u32 %r81, [%r79];
    setp.gt.u32 %p1, %r81, %r_rkey;
    @%p1 bra BP_TRI_LOOP;

    shl.b32 %r83, %r77, 4;
    mov.u32 %r79, s_e0; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f41, %f38, %f40; neg.f32 %f42, %f41; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f41, %f37, %f39, %f41; add.rn.f32 %f41, %f41, %f42;
    and.b32 %r84, %r82, 0x20000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f41, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f41, 0f00000000;
    @%p2  bra BP_TRI_LOOP;

    mov.u32 %r79, s_e1; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f43, %f38, %f40; neg.f32 %f42, %f43; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f43, %f37, %f39, %f43; add.rn.f32 %f43, %f43, %f42;
    and.b32 %r84, %r82, 0x40000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f43, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f43, 0f00000000;
    @%p2  bra BP_TRI_LOOP;

    mov.u32 %r79, s_e2; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f44, %f38, %f40; neg.f32 %f42, %f44; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f44, %f37, %f39, %f44; add.rn.f32 %f44, %f44, %f42;
    and.b32 %r84, %r82, 0x80000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f44, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f44, 0f00000000;
    @%p2  bra BP_TRI_LOOP;

    mov.u32 %r79, s_zinv; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    mul.rn.f32 %f39, %f41, %f38; mul.rn.f32 %f40, %f43, %f38;
    sub.rn.f32 %f42, 0f3F800000, %f39; sub.rn.f32 %f42, %f42, %f40;
    fma.rn.f32 %f45, %f40, %f36, %f35; fma.rn.f32 %f45, %f42, %f37, %f45;
    max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000;
    setp.ge.f32 %p1, %f45, 0f00000000; setp.le.f32 %p2, %f45, 0f3F800000;
    and.pred %p1, %p1, %p2; @!%p1 bra BP_TRI_LOOP;

    // Exact IEEE-754 depth test against ref_d (if dtest)
    @!%p13 bra BP_INSERT;
    setp.eq.u32 %p1, %r16, 0; @%p1 bra BP_TRI_LOOP;
    setp.eq.u32 %p1, %r16, 7; @%p1 bra BP_INSERT;
    setp.eq.u32 %p1, %r16, 1; @!%p1 bra BPD_N1; setp.lt.f32 %p2, %f45, %f3; @!%p2 bra BP_TRI_LOOP; bra BP_INSERT;
BPD_N1:
    setp.eq.u32 %p1, %r16, 4; @!%p1 bra BPD_N4; setp.gt.f32 %p2, %f45, %f3; @!%p2 bra BP_TRI_LOOP; bra BP_INSERT;
BPD_N4:
    setp.eq.u32 %p1, %r16, 5; @!%p1 bra BPD_N5; setp.neu.f32 %p2, %f45, %f3; @!%p2 bra BP_TRI_LOOP; bra BP_INSERT;
BPD_N5:
    setp.eq.u32 %p1, %r16, 2; @!%p1 bra BPD_N2; setp.eq.f32 %p2, %f45, %f3; @!%p2 bra BP_TRI_LOOP; bra BP_INSERT;
BPD_N2:
    setp.eq.u32 %p1, %r16, 3; @!%p1 bra BPD_N3; setp.le.f32 %p2, %f45, %f3; @!%p2 bra BP_TRI_LOOP; bra BP_INSERT;
BPD_N3:
    setp.ge.f32 %p2, %f45, %f3; @!%p2 bra BP_TRI_LOOP;

BP_INSERT:
    // 32-bit insertion sort of %r85 (v = tid) and %r86 (mv = mat_id) into (t0..t5, m_lo/m_hi)
    shr.u32 %r86, %r80, 16; and.b32 %r86, %r86, 255; // mv
    // Slot 0
    setp.lt.u32 %p1, %r85, %r88;
    @!%p1 bra BPI_1;
        mov.u32 %r81, %r88; mov.u32 %r88, %r85; mov.u32 %r85, %r81;
        @!%p14 bra BPI_1;
            and.b32 %r81, %r94, 0xFF;
            and.b32 %r84, %r94, 0xFFFFFF00; or.b32 %r94, %r84, %r86;
            mov.u32 %r86, %r81;
BPI_1:
    setp.lt.u32 %p1, %r85, %r89;
    @!%p1 bra BPI_2;
        mov.u32 %r81, %r89; mov.u32 %r89, %r85; mov.u32 %r85, %r81;
        @!%p14 bra BPI_2;
            bfe.u32 %r81, %r94, 8, 8;
            and.b32 %r84, %r94, 0xFFFF00FF; shl.b32 %r87, %r86, 8; or.b32 %r94, %r84, %r87;
            mov.u32 %r86, %r81;
BPI_2:
    setp.lt.u32 %p2, %r17, 3; @%p2 bra BP_CHK_MORE;
    setp.lt.u32 %p1, %r85, %r90;
    @!%p1 bra BPI_3;
        mov.u32 %r81, %r90; mov.u32 %r90, %r85; mov.u32 %r85, %r81;
        @!%p14 bra BPI_3;
            bfe.u32 %r81, %r94, 16, 8;
            and.b32 %r84, %r94, 0xFF00FFFF; shl.b32 %r87, %r86, 16; or.b32 %r94, %r84, %r87;
            mov.u32 %r86, %r81;
BPI_3:
    setp.lt.u32 %p2, %r17, 4; @%p2 bra BP_CHK_MORE;
    setp.lt.u32 %p1, %r85, %r91;
    @!%p1 bra BPI_4;
        mov.u32 %r81, %r91; mov.u32 %r91, %r85; mov.u32 %r85, %r81;
        @!%p14 bra BPI_4;
            and.b32 %r81, %r95, 0xFF;
            and.b32 %r84, %r95, 0xFFFFFF00; or.b32 %r95, %r84, %r86;
            mov.u32 %r86, %r81;
BPI_4:
    setp.lt.u32 %p2, %r17, 5; @%p2 bra BP_CHK_MORE;
    setp.lt.u32 %p1, %r85, %r92;
    @!%p1 bra BPI_5;
        mov.u32 %r81, %r92; mov.u32 %r92, %r85; mov.u32 %r85, %r81;
        @!%p14 bra BPI_5;
            bfe.u32 %r81, %r95, 8, 8;
            and.b32 %r84, %r95, 0xFFFF00FF; shl.b32 %r87, %r86, 8; or.b32 %r95, %r84, %r87;
            mov.u32 %r86, %r81;
BPI_5:
    setp.lt.u32 %p2, %r17, 6; @%p2 bra BP_CHK_MORE;
    setp.lt.u32 %p1, %r85, %r93;
    @!%p1 bra BPI_6;
        mov.u32 %r81, %r93; mov.u32 %r93, %r85; mov.u32 %r85, %r81;
        @!%p14 bra BPI_6;
            and.b32 %r84, %r95, 0xFF00FFFF; shl.b32 %r87, %r86, 16; or.b32 %r95, %r84, %r87;
BPI_6:
    setp.lt.u32 %p2, %r17, 7; @%p2 bra BP_CHK_MORE;
    setp.lt.u32 %p1, %r85, %r_b6;
    @!%p1 bra BPI_7;
        mov.u32 %r81, %r_b6; mov.u32 %r_b6, %r85; mov.u32 %r85, %r81;
BPI_7:
    setp.lt.u32 %p2, %r17, 8; @%p2 bra BP_CHK_MORE;
    setp.lt.u32 %p1, %r85, %r_b7;
    @!%p1 bra BPI_8;
        mov.u32 %r81, %r_b7; mov.u32 %r_b7, %r85; mov.u32 %r85, %r81;
BPI_8:
    setp.lt.u32 %p2, %r17, 9; @%p2 bra BP_CHK_MORE;
    setp.lt.u32 %p1, %r85, %r_b8;
    @!%p1 bra BPI_9;
        mov.u32 %r81, %r_b8; mov.u32 %r_b8, %r85; mov.u32 %r85, %r81;
BPI_9:
    setp.lt.u32 %p2, %r17, 10; @%p2 bra BP_CHK_MORE;
    setp.lt.u32 %p1, %r85, %r_b9;
    @!%p1 bra BP_CHK_MORE;
        mov.u32 %r81, %r_b9; mov.u32 %r_b9, %r85; mov.u32 %r85, %r81;
BP_CHK_MORE:
    setp.ne.u32 %p1, %r85, 0xFFFFFFFF;
    or.pred %p25, %p25, %p1;
    @!%p25 bra BP_TRI_LOOP;
        setp.eq.u32 %p1, %r17, 2; selp.u32 %r_tcut, %r89, %r_b9, %p1;
        setp.eq.u32 %p1, %r17, 3; @%p1 mov.u32 %r_tcut, %r90;
        setp.eq.u32 %p1, %r17, 4; @%p1 mov.u32 %r_tcut, %r91;
        setp.eq.u32 %p1, %r17, 5; @%p1 mov.u32 %r_tcut, %r92;
        setp.eq.u32 %p1, %r17, 6; @%p1 mov.u32 %r_tcut, %r93;
        setp.eq.u32 %p1, %r17, 7; @%p1 mov.u32 %r_tcut, %r_b6;
        setp.eq.u32 %p1, %r17, 8; @%p1 mov.u32 %r_tcut, %r_b7;
        setp.eq.u32 %p1, %r17, 9; @%p1 mov.u32 %r_tcut, %r_b8;
    bra BP_TRI_LOOP;

BP_NEXT_PH:
    add.u32 %r71, %r71, 1;
    bra BP_PH_LOOP;

BP_AFTER_PX:
    @%p12 bra BP_OUTPUT;
    add.u32 %r39, %r39, 1;
    setp.ge.u32 %p1, %r39, %r27;
    @%p1 bra BP_OUTPUT;
    // Opt 24.1b + Opt 27.1a: Zero-extra-barrier per-sub-tile s_wzmax[0..7] + s_max_cut + s_min_wcut!
    selp.u32 %r81, %r_tcut, 0, %p21;
    redux.sync.max.u32 %r34, %r81, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    @!%p1 bra BP_MCUT_BAR;
        shl.b32 %r36, %r10, 2;
        mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r34;
BP_MCUT_BAR:
    bar.sync 0;
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra BP_BATCH_LOOP;
        ld.shared.u32 %r34, [s_wzmax+0]; mov.u32 %r36, %r34;
        ld.shared.u32 %r35, [s_wzmax+4];  max.u32 %r34, %r34, %r35; min.u32 %r36, %r36, %r35;
        ld.shared.u32 %r35, [s_wzmax+8];  max.u32 %r34, %r34, %r35; min.u32 %r36, %r36, %r35;
        ld.shared.u32 %r35, [s_wzmax+12]; max.u32 %r34, %r34, %r35; min.u32 %r36, %r36, %r35;
        ld.shared.u32 %r35, [s_wzmax+16]; max.u32 %r34, %r34, %r35; min.u32 %r36, %r36, %r35;
        ld.shared.u32 %r35, [s_wzmax+20]; max.u32 %r34, %r34, %r35; min.u32 %r36, %r36, %r35;
        ld.shared.u32 %r35, [s_wzmax+24]; max.u32 %r34, %r34, %r35; min.u32 %r36, %r36, %r35;
        ld.shared.u32 %r35, [s_wzmax+28]; max.u32 %r34, %r34, %r35; min.u32 %r36, %r36, %r35;
        st.shared.u32 [s_max_cut], %r34;
        st.shared.u32 [s_min_wcut], %r36;
    bra BP_BATCH_LOOP;
BP_NEXT_NOBAR:
    add.u32 %r39, %r39, 1;
    bra BP_BATCH_LOOP;

    // =========================================================================
    // OUTPUT PHASE: Self-clear + Sparse Layer VisBuf Writes + Nanite + CompactStn
    // =========================================================================
BP_OUTPUT:
    setp.eq.u32 %p_ktc, %r1, 0;  // sp_keep_tc = false
    setp.ne.u32 %p_chit, %r1, 0; // sp_cont_any_hit = true
    @%p12 bra BP_WRITE_VIS;
    and.b32 %r31, %r7, 0x00040000; // sp_ovf_emit
    setp.ne.u32 %p1, %r31, 0;
    @!%p1 bra BP_CONT_FS;
        setp.eq.u32 %p2, %r9, 0;
        @%p2 st.shared.u32 [s_any], 0;
        bar.sync 0;
        and.pred %p2, %p25, %p20;
        vote.sync.any.pred %p3, %p2, 0xffffffff;
        // Also check non-Nanite Round-0 tail_filled (slot[sp_k - 1] != 0xFFFFFFFF) so cleanup(4216) always clears preserved cutoff slot!
        mov.u32 %r81, %r88;
        setp.eq.u32 %p1, %r17, 2; selp.u32 %r81, %r89, %r81, %p1;
        setp.eq.u32 %p1, %r17, 3; selp.u32 %r81, %r90, %r81, %p1;
        setp.eq.u32 %p1, %r17, 4; selp.u32 %r81, %r91, %r81, %p1;
        setp.eq.u32 %p1, %r17, 5; selp.u32 %r81, %r92, %r81, %p1;
        setp.eq.u32 %p1, %r17, 6; selp.u32 %r81, %r93, %r81, %p1;
        setp.eq.u32 %p1, %r17, 7; selp.u32 %r81, %r_b6, %r81, %p1;
        setp.eq.u32 %p1, %r17, 8; selp.u32 %r81, %r_b7, %r81, %p1;
        setp.eq.u32 %p1, %r17, 9; selp.u32 %r81, %r_b8, %r81, %p1;
        setp.eq.u32 %p1, %r17, 10; selp.u32 %r81, %r_b9, %r81, %p1;
        setp.ne.u32 %p2, %r81, 0xFFFFFFFF;
        not.pred %p4, %p14;
        not.pred %p1, %p_cont;
        and.pred %p4, %p4, %p1;
        and.pred %p2, %p2, %p20;
        and.pred %p2, %p2, %p4;
        vote.sync.any.pred %p4, %p2, 0xffffffff;
        selp.u32 %r31, 1, 0, %p3;
        selp.u32 %r32, 2, 0, %p4;
        or.b32 %r31, %r31, %r32;
        setp.eq.u32 %p2, %r11, 0;
        setp.ne.u32 %p3, %r31, 0;
        and.pred %p2, %p2, %p3;
        @%p2 atom.shared.or.b32 %r32, [s_any], %r31;
        bar.sync 0;
        ld.shared.u32 %r33, [s_any];
        setp.eq.u32 %p1, %r33, 0;
        @%p1 bra BP_CONT_FS;
            and.b32 %r32, %r33, 1;
            setp.ne.u32 %p4, %r32, 0; // need_round1
            @%p4 mov.pred %p_ktc, %p4;
            setp.ne.u32 %p2, %r9, 0;
            @%p2 bra BP_CONT_FS;
                shr.u32 %r34, %r7, 20; and.b32 %r34, %r34, 7;
                and.b32 %r35, %r7, 0x01000000; setp.ne.u32 %p2, %r35, 0;
                @%p2 or.b32 %r34, %r34, 8;
                setp.eq.u32 %p2, %r34, 0; @%p2 mov.u32 %r34, 1; // sp_ovf_out_sel (1..9)
                setp.le.u32 %p2, %r34, 4;
                sub.u32 %r35, %r34, 1; shl.b32 %r35, %r35, 2; add.u32 %r35, %r35, 4200;
                sub.u32 %r36, %r34, 5; shl.b32 %r36, %r36, 2; add.u32 %r36, %r36, 4848;
                selp.u32 %r35, %r35, %r36, %p2; // out_hdr
                ld.param.u64 %rd10, [p_active_tiles];
                ld.param.u64 %rd13, [p_disp_cmds];
                @%p_cont bra BP_OVF_CONT_BASE;
                    selp.u32 %r31, %r17, 1, %p15;
                    shl.b32  %r31, %r31, 7;
                    add.u32  %r31, %r31, 1;
                    selp.u32 %r31, %r31, 2, %p14;
                    mul.lo.u32 %r31, %r31, %r14;      // clean_base
                    add.u64 %rd11, %rd13, 16864;      // 4216 * 4
                    atom.global.add.u32 %r32, [%rd11], 1;
                    add.u32 %r32, %r31, %r32;
                    mul.wide.u32 %rd11, %r32, 4; add.u64 %rd11, %rd10, %rd11;
                    st.global.u32 [%rd11], %r19;
                    add.u32 %r31, %r31, %r14;         // out_base = clean_base + num_tiles
                    bra BP_OVF_DO_EMIT;
BP_OVF_CONT_BASE:
                    ld.param.u32 %r36, [p_active_base];
                    and.b32 %r37, %r34, 1; setp.eq.u32 %p2, %r37, 0;
                    add.u32 %r31, %r36, %r14;
                    sub.u32 %r37, %r36, %r14;
                    selp.u32 %r31, %r31, %r37, %p2;   // ping-pong out_base
BP_OVF_DO_EMIT:
                @!%p4 bra BP_CONT_FS;
                    mul.wide.u32 %rd11, %r35, 4; add.u64 %rd11, %rd13, %rd11;
                    atom.global.add.u32 %r32, [%rd11], 1;
                    add.u32 %r32, %r31, %r32;
                    mul.wide.u32 %rd11, %r32, 4; add.u64 %rd11, %rd10, %rd11;
                    st.global.u32 [%rd11], %r19;

BP_CONT_FS:
    @!%p_cont bra BP_OUT_CLR_TC;
        setp.eq.u32 %p1, %r9, 0; @%p1 st.shared.u32 [s_any], 0;
        bar.sync 0;
        setp.ne.u32 %p1, %r88, 0xFFFFFFFF; and.pred %p1, %p1, %p20;
        vote.sync.any.pred %p2, %p1, 0xffffffff;
        setp.eq.u32 %p3, %r11, 0; and.pred %p2, %p2, %p3;
        @%p2 st.shared.u32 [s_any], 1;
        bar.sync 0;
        ld.shared.u32 %r31, [s_any];
        setp.ne.u32 %p_chit, %r31, 0;
        @!%p_chit bra BP_OUT_CLR_TC;
        @%p14 bra BP_OUT_CLR_TC;
        setp.ne.u32 %p1, %r9, 0; @%p1 bra BP_OUT_CLR_TC;
            shr.u32 %r34, %r7, 20; and.b32 %r34, %r34, 7;
            and.b32 %r35, %r7, 0x01000000; setp.ne.u32 %p2, %r35, 0;
            @%p2 or.b32 %r34, %r34, 8;
            and.b32 %r35, %r7, 0x00040000; setp.ne.u32 %p2, %r35, 0;
            sub.u32 %r36, %r34, 1;
            selp.u32 %r34, %r36, %r34, %p2; // sp_cont_r (1..8)
            setp.lt.u32 %p1, %r34, 1; setp.gt.u32 %p2, %r34, 8; or.pred %p1, %p1, %p2;
            @%p1 bra BP_OUT_CLR_TC;
            sub.u32 %r35, %r34, 1; and.b32 %r36, %r35, 1; // pp = (r - 1) & 1
            sub.u32 %r36, 2, %r36;                         // 2 - pp
            ld.param.u32 %r37, [p_active_base];
            mad.lo.u32 %r31, %r36, %r14, %r37;             // fs_hit_base
            setp.le.u32 %p2, %r34, 4;
            shl.b32 %r36, %r35, 2; add.u32 %r36, %r36, 4184;
            sub.u32 %r37, %r34, 5; shl.b32 %r37, %r37, 2; add.u32 %r37, %r37, 4832;
            selp.u32 %r35, %r36, %r37, %p2;                // fs_hdr
            ld.param.u64 %rd13, [p_disp_cmds];
            mul.wide.u32 %rd11, %r35, 4; add.u64 %rd11, %rd13, %rd11;
            atom.global.add.u32 %r32, [%rd11], 1;
            add.u32 %r32, %r31, %r32;
            ld.param.u64 %rd10, [p_active_tiles];
            mul.wide.u32 %rd11, %r32, 4; add.u64 %rd11, %rd10, %rd11;
            st.global.u32 [%rd11], %r19;

BP_OUT_CLR_TC:
    @%p_cont bra BP_WRITE_VIS;
    @%p_ktc bra BP_WRITE_VIS;
    setp.ne.u32 %p1, %r9, 0; @%p1 bra BP_WRITE_VIS;
        mul.wide.u32 %rd10, %r19, 4; add.u64 %rd10, %rd2, %rd10;
        st.global.u32 [%rd10], 0;
        @%p10 bra BP_WRITE_VIS;
        ld.param.u32 %r31, [p_meta_idx];
        add.u32 %r31, %r31, 8; add.u32 %r31, %r31, %r19;
        mul.wide.u32 %rd10, %r31, 4; add.u64 %rd10, %rd2, %rd10;
        st.global.u32 [%rd10], 0;

BP_WRITE_VIS:
    @!%p20 bra BP_NANITE;
    @%p_cont bra BP_WVIS_CONT;
    setp.eq.u32 %p1, %r88, 0xFFFFFFFF; @%p1 bra BP_NANITE;
        ld.param.u64 %rd13, [p_vis];
        mul.wide.u32 %rd10, %r25, 8; add.u64 %rd10, %rd13, %rd10;
        mul.lo.u32 %r31, %r1, %r2;
        mul.wide.u32 %rd11, %r31, 8; // layer_stride * 8
        mov.b64 %rd12, {%r88, %r88}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 2; setp.eq.u32 %p2, %r89, 0xFFFFFFFF; or.pred %p1, %p1, %p2; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r89, %r89}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 3; setp.eq.u32 %p2, %r90, 0xFFFFFFFF; or.pred %p1, %p1, %p2; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r90, %r90}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 4; setp.eq.u32 %p2, %r91, 0xFFFFFFFF; or.pred %p1, %p1, %p2; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r91, %r91}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 5; setp.eq.u32 %p2, %r92, 0xFFFFFFFF; or.pred %p1, %p1, %p2; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r92, %r92}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 6; setp.eq.u32 %p2, %r93, 0xFFFFFFFF; or.pred %p1, %p1, %p2; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r93, %r93}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 7; setp.eq.u32 %p2, %r_b6, 0xFFFFFFFF; or.pred %p1, %p1, %p2; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r_b6, %r_b6}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 8; setp.eq.u32 %p2, %r_b7, 0xFFFFFFFF; or.pred %p1, %p1, %p2; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r_b7, %r_b7}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 9; setp.eq.u32 %p2, %r_b8, 0xFFFFFFFF; or.pred %p1, %p1, %p2; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r_b8, %r_b8}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 10; setp.eq.u32 %p2, %r_b9, 0xFFFFFFFF; or.pred %p1, %p1, %p2; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r_b9, %r_b9}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        bra BP_NANITE;
BP_WVIS_CONT:
    @!%p_chit bra BP_NANITE;
        ld.param.u64 %rd13, [p_vis];
        mul.wide.u32 %rd10, %r25, 8; add.u64 %rd10, %rd13, %rd10;
        mul.lo.u32 %r31, %r1, %r2;
        mul.wide.u32 %rd11, %r31, 8;
        mov.b64 %rd12, {%r88, %r88}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 2; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r89, %r89}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 3; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r90, %r90}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 4; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r91, %r91}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 5; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r92, %r92}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 6; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r93, %r93}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 7; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r_b6, %r_b6}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 8; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r_b7, %r_b7}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 9; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r_b8, %r_b8}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;
        setp.lt.u32 %p1, %r17, 10; @%p1 bra BP_NANITE;
            add.u64 %rd10, %rd10, %rd11; mov.b64 %rd12, {%r_b9, %r_b9}; st.global/*L2P*/.u64 [%rd10], %rd12/*EL*/;

BP_NANITE:
    @!%p14 bra BP_COMPACT_STN;
    setp.lt.u32 %p1, %r9, 24;
    @!%p1 bra BPN_CLR_BAR;
        shl.b32 %r31, %r9, 2;
        mov.u32 %r32, s_mmask; add.u32 %r32, %r32, %r31; st.shared.u32 [%r32], 0;
BPN_CLR_BAR:
    bar.sync 0;

    // Extract rm0..rm5 (0..127 or 255)
    setp.ne.u32 %p1, %r88, 0xFFFFFFFF; and.pred %p1, %p1, %p20;
    and.b32 %r40, %r94, 255; selp.u32 %r40, %r40, 255, %p1;

    setp.ge.u32 %p2, %r17, 2; setp.ne.u32 %p3, %r89, 0xFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
    bfe.u32 %r41, %r94, 8, 8; selp.u32 %r41, %r41, 255, %p2;

    setp.ge.u32 %p2, %r17, 3; setp.ne.u32 %p3, %r90, 0xFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
    bfe.u32 %r42, %r94, 16, 8; selp.u32 %r42, %r42, 255, %p2;

    setp.ge.u32 %p2, %r17, 4; setp.ne.u32 %p3, %r91, 0xFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
    and.b32 %r43, %r95, 255; selp.u32 %r43, %r43, 255, %p2;

    setp.ge.u32 %p2, %r17, 5; setp.ne.u32 %p3, %r92, 0xFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
    bfe.u32 %r44, %r95, 8, 8; selp.u32 %r44, %r44, 255, %p2;

    setp.ge.u32 %p2, %r17, 6; setp.ne.u32 %p3, %r93, 0xFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
    bfe.u32 %r45, %r95, 16, 8; selp.u32 %r45, %r45, 255, %p2;

    mov.u32 %r50, 1;
    @%p15 bra BPN_PER_LAYER;

    // Flat 128-mat Nanite classification across all 6 layers
    mov.u32 %r46, 0; mov.u32 %r47, 0; mov.u32 %r48, 0; mov.u32 %r49, 0;
    and.b32 %r51, %r40, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r40, 5;
    setp.eq.u32 %p1, %r52, 0; @%p1 or.b32 %r46, %r46, %r51;
    setp.eq.u32 %p1, %r52, 1; @%p1 or.b32 %r47, %r47, %r51;
    setp.eq.u32 %p1, %r52, 2; @%p1 or.b32 %r48, %r48, %r51;
    setp.eq.u32 %p1, %r52, 3; @%p1 or.b32 %r49, %r49, %r51;
    and.b32 %r51, %r41, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r41, 5;
    setp.eq.u32 %p1, %r52, 0; @%p1 or.b32 %r46, %r46, %r51;
    setp.eq.u32 %p1, %r52, 1; @%p1 or.b32 %r47, %r47, %r51;
    setp.eq.u32 %p1, %r52, 2; @%p1 or.b32 %r48, %r48, %r51;
    setp.eq.u32 %p1, %r52, 3; @%p1 or.b32 %r49, %r49, %r51;
    and.b32 %r51, %r42, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r42, 5;
    setp.eq.u32 %p1, %r52, 0; @%p1 or.b32 %r46, %r46, %r51;
    setp.eq.u32 %p1, %r52, 1; @%p1 or.b32 %r47, %r47, %r51;
    setp.eq.u32 %p1, %r52, 2; @%p1 or.b32 %r48, %r48, %r51;
    setp.eq.u32 %p1, %r52, 3; @%p1 or.b32 %r49, %r49, %r51;
    and.b32 %r51, %r43, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r43, 5;
    setp.eq.u32 %p1, %r52, 0; @%p1 or.b32 %r46, %r46, %r51;
    setp.eq.u32 %p1, %r52, 1; @%p1 or.b32 %r47, %r47, %r51;
    setp.eq.u32 %p1, %r52, 2; @%p1 or.b32 %r48, %r48, %r51;
    setp.eq.u32 %p1, %r52, 3; @%p1 or.b32 %r49, %r49, %r51;
    and.b32 %r51, %r44, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r44, 5;
    setp.eq.u32 %p1, %r52, 0; @%p1 or.b32 %r46, %r46, %r51;
    setp.eq.u32 %p1, %r52, 1; @%p1 or.b32 %r47, %r47, %r51;
    setp.eq.u32 %p1, %r52, 2; @%p1 or.b32 %r48, %r48, %r51;
    setp.eq.u32 %p1, %r52, 3; @%p1 or.b32 %r49, %r49, %r51;
    and.b32 %r51, %r45, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r45, 5;
    setp.eq.u32 %p1, %r52, 0; @%p1 or.b32 %r46, %r46, %r51;
    setp.eq.u32 %p1, %r52, 1; @%p1 or.b32 %r47, %r47, %r51;
    setp.eq.u32 %p1, %r52, 2; @%p1 or.b32 %r48, %r48, %r51;
    setp.eq.u32 %p1, %r52, 3; @%p1 or.b32 %r49, %r49, %r51;
    redux.sync.or.b32 %r46, %r46, 0xffffffff;
    redux.sync.or.b32 %r47, %r47, 0xffffffff;
    redux.sync.or.b32 %r48, %r48, 0xffffffff;
    redux.sync.or.b32 %r49, %r49, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    @!%p1 bra BPN_FLAT_BAR;
        setp.ne.u32 %p2, %r46, 0; @%p2 atom.shared.or.b32 %r51, [s_mmask+0],  %r46;
        setp.ne.u32 %p2, %r47, 0; @%p2 atom.shared.or.b32 %r51, [s_mmask+4],  %r47;
        setp.ne.u32 %p2, %r48, 0; @%p2 atom.shared.or.b32 %r51, [s_mmask+8],  %r48;
        setp.ne.u32 %p2, %r49, 0; @%p2 atom.shared.or.b32 %r51, [s_mmask+12], %r49;
BPN_FLAT_BAR:
    bar.sync 0;
    setp.ge.u32 %p1, %r9, 4; @%p1 bra BP_COMPACT_STN;
    mov.u32 %r48, 5120; mov.u32 %r49, 1;
    shl.b32 %r50, %r9, 5;
    shl.b32 %r51, %r9, 2;
    mov.u32 %r54, s_mmask; add.u32 %r54, %r54, %r51; ld.shared.u32 %r52, [%r54];
    bra BPN_EMIT_START;

BPN_PER_LAYER:
    // Layer 0
    and.b32 %r51, %r40, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r40, 5;
    setp.eq.u32 %p1, %r52, 0; selp.u32 %r46, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 1; selp.u32 %r47, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 2; selp.u32 %r48, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 3; selp.u32 %r49, %r51, 0, %p1;
    redux.sync.or.b32 %r46, %r46, 0xffffffff; redux.sync.or.b32 %r47, %r47, 0xffffffff;
    redux.sync.or.b32 %r48, %r48, 0xffffffff; redux.sync.or.b32 %r49, %r49, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+0],  %r46;
    setp.ne.u32 %p2, %r47, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+4],  %r47;
    setp.ne.u32 %p2, %r48, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+8],  %r48;
    setp.ne.u32 %p2, %r49, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+12], %r49;
    // Layer 1
    setp.lt.u32 %p3, %r17, 2; @%p3 bra BPN_PL_BAR;
    and.b32 %r51, %r41, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r41, 5;
    setp.eq.u32 %p1, %r52, 0; selp.u32 %r46, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 1; selp.u32 %r47, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 2; selp.u32 %r48, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 3; selp.u32 %r49, %r51, 0, %p1;
    redux.sync.or.b32 %r46, %r46, 0xffffffff; redux.sync.or.b32 %r47, %r47, 0xffffffff;
    redux.sync.or.b32 %r48, %r48, 0xffffffff; redux.sync.or.b32 %r49, %r49, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+16], %r46;
    setp.ne.u32 %p2, %r47, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+20], %r47;
    setp.ne.u32 %p2, %r48, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+24], %r48;
    setp.ne.u32 %p2, %r49, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+28], %r49;
    // Layer 2
    setp.lt.u32 %p3, %r17, 3; @%p3 bra BPN_PL_BAR;
    and.b32 %r51, %r42, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r42, 5;
    setp.eq.u32 %p1, %r52, 0; selp.u32 %r46, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 1; selp.u32 %r47, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 2; selp.u32 %r48, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 3; selp.u32 %r49, %r51, 0, %p1;
    redux.sync.or.b32 %r46, %r46, 0xffffffff; redux.sync.or.b32 %r47, %r47, 0xffffffff;
    redux.sync.or.b32 %r48, %r48, 0xffffffff; redux.sync.or.b32 %r49, %r49, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+32], %r46;
    setp.ne.u32 %p2, %r47, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+36], %r47;
    setp.ne.u32 %p2, %r48, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+40], %r48;
    setp.ne.u32 %p2, %r49, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+44], %r49;
    // Layer 3
    setp.lt.u32 %p3, %r17, 4; @%p3 bra BPN_PL_BAR;
    and.b32 %r51, %r43, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r43, 5;
    setp.eq.u32 %p1, %r52, 0; selp.u32 %r46, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 1; selp.u32 %r47, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 2; selp.u32 %r48, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 3; selp.u32 %r49, %r51, 0, %p1;
    redux.sync.or.b32 %r46, %r46, 0xffffffff; redux.sync.or.b32 %r47, %r47, 0xffffffff;
    redux.sync.or.b32 %r48, %r48, 0xffffffff; redux.sync.or.b32 %r49, %r49, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+48], %r46;
    setp.ne.u32 %p2, %r47, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+52], %r47;
    setp.ne.u32 %p2, %r48, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+56], %r48;
    setp.ne.u32 %p2, %r49, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+60], %r49;
    // Layer 4
    setp.lt.u32 %p3, %r17, 5; @%p3 bra BPN_PL_BAR;
    and.b32 %r51, %r44, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r44, 5;
    setp.eq.u32 %p1, %r52, 0; selp.u32 %r46, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 1; selp.u32 %r47, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 2; selp.u32 %r48, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 3; selp.u32 %r49, %r51, 0, %p1;
    redux.sync.or.b32 %r46, %r46, 0xffffffff; redux.sync.or.b32 %r47, %r47, 0xffffffff;
    redux.sync.or.b32 %r48, %r48, 0xffffffff; redux.sync.or.b32 %r49, %r49, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+64], %r46;
    setp.ne.u32 %p2, %r47, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+68], %r47;
    setp.ne.u32 %p2, %r48, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+72], %r48;
    setp.ne.u32 %p2, %r49, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+76], %r49;
    // Layer 5
    setp.lt.u32 %p3, %r17, 6; @%p3 bra BPN_PL_BAR;
    and.b32 %r51, %r45, 31; shl.b32 %r51, %r50, %r51; shr.u32 %r52, %r45, 5;
    setp.eq.u32 %p1, %r52, 0; selp.u32 %r46, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 1; selp.u32 %r47, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 2; selp.u32 %r48, %r51, 0, %p1;
    setp.eq.u32 %p1, %r52, 3; selp.u32 %r49, %r51, 0, %p1;
    redux.sync.or.b32 %r46, %r46, 0xffffffff; redux.sync.or.b32 %r47, %r47, 0xffffffff;
    redux.sync.or.b32 %r48, %r48, 0xffffffff; redux.sync.or.b32 %r49, %r49, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+80], %r46;
    setp.ne.u32 %p2, %r47, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+84], %r47;
    setp.ne.u32 %p2, %r48, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+88], %r48;
    setp.ne.u32 %p2, %r49, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r51, [s_mmask+92], %r49;

BPN_PL_BAR:
    bar.sync 0;
    shl.b32 %r51, %r17, 2;
    setp.ge.u32 %p1, %r9, %r51; @%p1 bra BP_COMPACT_STN;
    shr.u32 %r47, %r9, 2;
    and.b32 %r51, %r9, 3; shl.b32 %r50, %r51, 5;
    setp.eq.u32 %p2, %r47, 0;
    sub.u32 %r51, %r47, 1; shl.b32 %r51, %r51, 9; add.u32 %r51, %r51, 6144;
    selp.u32 %r48, 5120, %r51, %p2;
    shl.b32 %r49, %r47, 7; add.u32 %r49, %r49, 1;
    shl.b32 %r51, %r9, 2;
    mov.u32 %r54, s_mmask; add.u32 %r54, %r54, %r51; ld.shared.u32 %r52, [%r54];

BPN_EMIT_START:
    ld.param.u64 %rd10, [p_active_tiles];
    ld.param.u64 %rd13, [p_disp_cmds];
BPN_ELP:
    setp.eq.u32 %p1, %r52, 0; @%p1 bra BP_COMPACT_STN;
    brev.b32 %r54, %r52; clz.b32 %r55, %r54;
    sub.u32 %r54, %r52, 1; and.b32 %r52, %r52, %r54;
    add.u32 %r55, %r55, %r50;
    shl.b32 %r56, %r55, 2; add.u32 %r56, %r48, %r56;
    mul.wide.u32 %rd11, %r56, 4; add.u64 %rd11, %rd13, %rd11;
    atom.global.add.u32 %r57, [%rd11], 1;
    add.u32 %r58, %r49, %r55; mad.lo.u32 %r58, %r58, %r14, %r57;
    mul.wide.u32 %rd11, %r58, 4; add.u64 %rd11, %rd10, %rd11;
    st.global.u32 [%rd11], %r19;
    bra BPN_ELP;

BP_COMPACT_STN:
    @!%p18 bra BP_NEXT_TILE;
    setp.eq.u32 %p1, %r9, 0; @%p1 st.shared.u32 [s_any], 0;
    bar.sync 0;
    setp.ne.u32 %p1, %r88, 0xFFFFFFFF; and.pred %p1, %p1, %p20;
    selp.u32 %r31, 1, 0, %p1;
    redux.sync.or.b32 %r31, %r31, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0; setp.ne.u32 %p2, %r31, 0; and.pred %p1, %p1, %p2;
    @%p1 atom.shared.or.b32 %r32, [s_any], 1;
    bar.sync 0;
    setp.ne.u32 %p1, %r9, 0; @%p1 bra BP_NEXT_TILE;
    ld.shared.u32 %r31, [s_any];
    setp.eq.u32 %p1, %r31, 0; @%p1 bra BP_NEXT_TILE;
        ld.param.u64 %rd13, [p_disp_cmds];
        add.u64 %rd11, %rd13, 16800; // &disp_cmds[4200]
        atom.global.add.u32 %r32, [%rd11], 1;
        add.u32 %r32, %r14, %r32;
        ld.param.u64 %rd10, [p_active_tiles];
        mul.wide.u32 %rd11, %r32, 4; add.u64 %rd11, %rd10, %rd11;
        st.global.u32 [%rd11], %r19;

BP_NEXT_TILE:
    @!%p11 bra BP_EXIT;
    bar.sync 0;
    bra BP_WS_LOOP;

BP_EXIT:
    ret;
}
)PTX";

static bool compile_fine_v17_module(SmDevice* dev, const char* name, const char* ptx, VkCuModuleNVX* out_mod) {
    VkCuModuleCreateInfoNVX mci{VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX, nullptr, strlen(ptx) + 1, ptx};
    VkResult r = dev->fn.CreateCuModuleNVX(dev->real_dev, &mci, nullptr, out_mod);
    if (r != VK_SUCCESS || *out_mod == VK_NULL_HANDLE) {
        fprintf(stderr, "[SmRast-Hopper] CreateCuModuleNVX(%s) failed: %d\n", name, (int)r);
        if (dev->hopper.libcuda_dl) {
            typedef int (*PfnMod)(void**, const void*, unsigned int, int*, void**);
            auto pMod = (PfnMod)dlsym(dev->hopper.libcuda_dl, "cuModuleLoadDataEx");
            if (pMod) {
                char ebuf[4096] = {};
                int opts[2] = {5, 6};
                void* vals[2] = {ebuf, (void*)(uintptr_t)sizeof(ebuf)};
                void* m = nullptr;
                pMod(&m, ptx, 2, opts, vals);
                if (ebuf[0]) fprintf(stderr, "[SmRast-Hopper] ptxas(%s): %s\n", name, ebuf);
            }
        }
        *out_mod = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

// PTX MODULE 3: hopper_clear_active_tiles (Wave 3G Fast 256-tiles/WG Mode 8 Clear)
// ============================================================================
static const char* kPtxClearActiveTiles = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_clear_active_tiles(
    .param .u64 p_tile_counts,
    .param .u64 p_active_tiles,
    .param .u64 p_disp_cmds,
    .param .u32 p_meta_idx,
    .param .u32 p_direct_2d,
    .param .u32 p_num_tiles
)
.maxntid 256, 1, 1
{
    .reg .u64 %rd<8>;
    .reg .u32 %r<12>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_tile_counts];
    ld.param.u64 %rd2, [p_active_tiles];
    ld.param.u64 %rd3, [p_disp_cmds];
    ld.param.u32 %r1,  [p_meta_idx];
    ld.param.u32 %r2,  [p_direct_2d];
    ld.param.u32 %r3,  [p_num_tiles];

    setp.ne.u32 %p1, %r2, 0;
    @%p1 mov.u32 %r4, %r3;
    @!%p1 ld.global.u32 %r4, [%rd3 + 32];
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra CLR_EXIT;

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r5, %r5, 256, %r6;
    mov.u32 %r7, %nctaid.x;
    shl.b32 %r7, %r7, 8;
    add.u32 %r8, %r1, 8;

CLR_LOOP:
    setp.ge.u32 %p3, %r5, %r4;
    @%p3 bra CLR_EXIT;
    @%p1 mov.u32 %r9, %r5;
    @!%p1 mul.wide.u32 %rd4, %r5, 4;
    @!%p1 add.u64 %rd4, %rd2, %rd4;
    @!%p1 ld.global.u32 %r9, [%rd4];

    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd5, %rd1, %rd5;
    st.global.u32 [%rd5], 0;

    @!%p1 add.u32 %r10, %r8, %r9;
    @!%p1 mul.wide.u32 %rd6, %r10, 4;
    @!%p1 add.u64 %rd6, %rd1, %rd6;
    @!%p1 st.global.u32 [%rd6], 0;

    add.u32 %r5, %r5, %r7;
    bra CLR_LOOP;

CLR_EXIT:
    ret;
}
)PTX";

// ============================================================================
// PTX MODULE 4: hopper_m5_bin_cls (Wave 3G Native sm_90a Mode 7 Material/Z-Bucket Classifier)
//   - Persistent work-stealing (or grid-strided when p_ws_cursor==0)
//   - 1-cycle redux.sync.or/min/max, popc.b32 compact rank, 0 B .local, <=48 regs, >=3 CTAs/SM
//   - Exact 1:1 bit-exact parity with shaders/smrast_fine.comp Mode 7
// ============================================================================
static const char* kPtxM5BinCls = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_m5_bin_cls(
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
    .param .u64 p_active_tiles,
    .param .u64 p_disp_cmds,
    .param .u32 p_tx,
    .param .u32 p_ty,
    .param .u32 p_max_tris,
    .param .u32 p_flags,
    .param .u32 p_flags2,
    .param .u32 p_ws_cursor
)
.maxntid 256, 1, 1
.minnctapersm 3
{
    .shared .align 4 .u32 s_mat_mask[4];
    .shared .align 4 .u32 s_m7_cnt[256];
    .shared .align 4 .u32 s_m7_wsum[8];
    .shared .align 4 .u32 s_m7_tmp[4096];
    .shared .align 4 .u32 s_wmin[8];
    .shared .align 4 .u32 s_wmax[8];
    .shared .align 4 .u32 s_work_idx;
    .shared .align 4 .u32 s_tzmin;
    .shared .align 4 .u32 s_tzmax;
    .shared .align 4 .u32 s_valid_cnt;

    .reg .u64 %rd<14>;
    .reg .u32 %r<72>;
    .reg .f32 %f<10>;
    .reg .pred %p<24>;

    ld.param.u64 %rd1, [p_tris];
    ld.param.u64 %rd2, [p_tile_counts];
    ld.param.u64 %rd3, [p_tile_bins];
    ld.param.u64 %rd4, [p_active_tiles];
    ld.param.u64 %rd5, [p_disp_cmds];

    ld.param.u32 %r1, [p_tx];
    ld.param.u32 %r2, [p_ty];
    ld.param.u32 %r3, [p_max_tris];
    ld.param.u32 %r4, [p_flags];
    ld.param.u32 %r5, [p_flags2];
    ld.param.u32 %r6, [p_ws_cursor];

    mul.lo.u32 %r7, %r1, %r2;           // num_tiles
    and.b32 %r8, %r4, 32768;
    setp.ne.u32 %p1, %r8, 0;            // p1 = direct_2d
    @%p1 mov.u32 %r9, %r7;
    @!%p1 ld.global.u32 %r9, [%rd5 + 32]; // r9 = n_act
    setp.eq.u32 %p2, %r9, 0;
    @%p2 bra M7_EXIT;

    mov.u32 %r10, %tid.x;               // lid (0..255)
    shr.u32 %r11, %r10, 5;              // warp (0..7)
    and.b32 %r12, %r10, 31;             // lane (0..31)

    // Precompute m5_split = ((flags2 & 2048) != 0) && ((flags2 & 4096) != 0)
    and.b32 %r13, %r5, 6144;
    setp.eq.u32 %p3, %r13, 6144;        // p3 = m5_split
    // Wave 3H-5B: m7_full_sort = (flags2 & 8192) != 0 -> exact ascending (mat_id<<24)|tid bitonic sort up to 16,384!
    and.b32 %r13, %r5, 8192;
    setp.ne.u32 %p17, %r13, 0;          // p17 = m7_full_sort
    // Precompute dop = (flags >> 4) & 7, zsort_en = (flags2 & 2048)!=0 && dop in {1,3,4,6}
    shr.u32 %r14, %r4, 4;
    and.b32 %r14, %r14, 7;              // r14 = dop
    and.b32 %r15, %r5, 2048;
    setp.ne.u32 %p4, %r15, 0;           // has_zsort_bit
    setp.eq.u32 %p5, %r14, 1;
    setp.eq.u32 %p6, %r14, 3;
    or.pred %p5, %p5, %p6;
    setp.eq.u32 %p6, %r14, 4;
    setp.eq.u32 %p7, %r14, 6;
    or.pred %p6, %p6, %p7;              // p6 = gw (dop==4 || dop==6)
    or.pred %p5, %p5, %p6;
    and.pred %p4, %p4, %p5;             // p4 = can_zsort_pass

    setp.ne.u32 %p8, %r6, 0;            // p8 = use_ws
    mov.u32 %r16, %ctaid.x;             // grid-strided idx
    mov.u32 %r17, %nctaid.x;

M7_TILE_LOOP:
    @!%p8 bra M7_GRID_IDX;
    setp.eq.u32 %p9, %r10, 0;
    @!%p9 bra M7_WS_WAIT;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd6, %rd5, %rd6;
    atom.global.add.u32 %r18, [%rd6], 1;
    st.shared.u32 [s_work_idx], %r18;
M7_WS_WAIT:
    bar.sync 0;
    ld.shared.u32 %r18, [s_work_idx];
    bra M7_HAVE_IDX;

M7_GRID_IDX:
    mov.u32 %r18, %r16;
    add.u32 %r16, %r16, %r17;

M7_HAVE_IDX:
    setp.ge.u32 %p9, %r18, %r9;
    @%p9 bra M7_EXIT;

    // tile_id = direct_2d ? idx : active_tiles[idx]
    @%p1 mov.u32 %r19, %r18;
    @!%p1 mul.wide.u32 %rd6, %r18, 4;
    @!%p1 add.u64 %rd6, %rd4, %rd6;
    @!%p1 ld.global.u32 %r19, [%rd6];  // r19 = tile_id

    // total = min(tile_counts[tile_id], max_tris)
    mul.wide.u32 %rd6, %r19, 4;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.u32 %r20, [%rd6];
    min.u32 %r20, %r20, %r3;            // r20 = total
    setp.eq.u32 %p9, %r20, 0;
    @%p9 bra M7_TILE_NEXT;

    // do_sort = (total > 1 && total <= 4096)
    setp.gt.u32 %p10, %r20, 1;
    setp.le.u32 %p11, %r20, 4096;
    and.pred %p10, %p10, %p11;          // p10 = do_sort
    // eff_split = m5_split && (total > 64)
    setp.gt.u32 %p11, %r20, 64;
    and.pred %p11, %p3, %p11;           // p11 = eff_split

    setp.lt.u32 %p9, %r10, 4;
    @%p9 mov.u32 %r21, s_mat_mask;
    @%p9 mad.lo.u32 %r21, %r10, 4, %r21;
    @%p9 st.shared.u32 [%r21], 0;
    @%p11 mov.u32 %r21, s_m7_cnt;
    @%p11 mad.lo.u32 %r21, %r10, 4, %r21;
    @%p11 st.shared.u32 [%r21], 0;
    bar.sync 0;

    // bin_base_ptr = tile_bins + (uint64_t)(tile_id * max_tris) * 4
    mul.wide.u32 %rd7, %r19, %r3;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd3, %rd7;           // rd7 = &tile_bins[tile_id * max_tris]

    mov.u32 %r22, 0; // w0
    mov.u32 %r23, 0; // w1
    mov.u32 %r24, 0; // w2
    mov.u32 %r25, 0; // w3
    mov.u32 %r26, %r10; // i = lid

M7_SCAN_LOOP:
    setp.ge.u32 %p9, %r26, %r20;
    @%p9 bra M7_SCAN_DONE;
    mul.wide.u32 %rd8, %r26, 4;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u32 %r27, [%rd8];
    shr.u32 %r28, %r27, 24;             // mv
    setp.ge.u32 %p12, %r28, 128;
    @%p12 bra M7_SCAN_CONT;
    shr.u32 %r29, %r28, 5;              // wi (0..3)
    and.b32 %r30, %r28, 31;
    shl.b32 %r31, 1, %r30;              // bm
    setp.eq.u32 %p12, %r29, 0; @%p12 or.b32 %r22, %r22, %r31;
    setp.eq.u32 %p12, %r29, 1; @%p12 or.b32 %r23, %r23, %r31;
    setp.eq.u32 %p12, %r29, 2; @%p12 or.b32 %r24, %r24, %r31;
    setp.eq.u32 %p12, %r29, 3; @%p12 or.b32 %r25, %r25, %r31;
    @!%p11 bra M7_SCAN_CONT;
    mov.u32 %r32, s_m7_cnt;
    mad.lo.u32 %r32, %r28, 4, %r32;
    atom.shared.add.u32 %r33, [%r32], 1;
M7_SCAN_CONT:
    add.u32 %r26, %r26, 256;
    bra M7_SCAN_LOOP;

M7_SCAN_DONE:
    redux.sync.or.b32 %r22, %r22, 0xffffffff;
    redux.sync.or.b32 %r23, %r23, 0xffffffff;
    redux.sync.or.b32 %r24, %r24, 0xffffffff;
    redux.sync.or.b32 %r25, %r25, 0xffffffff;
    setp.eq.u32 %p9, %r12, 0;
    @!%p9 bra M7_MASK_SYNC;
    setp.ne.u32 %p12, %r22, 0; @%p12 atom.shared.or.b32 %r33, [s_mat_mask + 0],  %r22;
    setp.ne.u32 %p12, %r23, 0; @%p12 atom.shared.or.b32 %r33, [s_mat_mask + 4],  %r23;
    setp.ne.u32 %p12, %r24, 0; @%p12 atom.shared.or.b32 %r33, [s_mat_mask + 8],  %r24;
    setp.ne.u32 %p12, %r25, 0; @%p12 atom.shared.or.b32 %r33, [s_mat_mask + 12], %r25;
M7_MASK_SYNC:
    bar.sync 0;

    // Emit per-material active tiles (threads 0..3)
    setp.ge.u32 %p9, %r10, 4;
    @%p9 bra M7_EMIT_DONE;
    mov.u32 %r26, s_mat_mask;
    mad.lo.u32 %r26, %r10, 4, %r26;
    ld.shared.u32 %r27, [%r26];         // msk
    shl.b32 %r28, %r10, 5;              // moff

M7_EMIT_LOOP:
    setp.eq.u32 %p12, %r27, 0;
    @%p12 bra M7_EMIT_DONE;
    brev.b32 %r29, %r27;
    clz.b32 %r29, %r29;                 // bit = findLSB(msk)
    sub.u32 %r30, %r27, 1;
    and.b32 %r27, %r27, %r30;
    add.u32 %r31, %r28, %r29;           // mid = moff + bit

    @!%p3 bra M7_EMIT_NOSPLIT;
    mov.u32 %r32, 1;                    // slices = 1
    @!%p11 bra M7_EMIT_DO_SPLIT;
    mov.u32 %r33, s_m7_cnt;
    mad.lo.u32 %r33, %r31, 4, %r33;
    ld.shared.u32 %r34, [%r33];         // mcnt
    @!%p10 bra M7_EMIT_NOSORT_SL;
    setp.gt.u32 %p12, %r34, 64;
    @!%p12 bra M7_EMIT_CHK_EXTRA;
    add.u32 %r32, %r34, 63;
    shr.u32 %r32, %r32, 6;
    min.u32 %r32, %r32, 16;
    bra M7_EMIT_CHK_EXTRA;
M7_EMIT_NOSORT_SL:
    setp.gt.u32 %p12, %r20, 256;
    @!%p12 bra M7_EMIT_CHK_EXTRA;
    add.u32 %r32, %r20, 255;
    shr.u32 %r32, %r32, 8;
    min.u32 %r32, %r32, 16;
M7_EMIT_CHK_EXTRA:
    setp.le.u32 %p12, %r32, 1;
    @%p12 bra M7_EMIT_DO_SPLIT;
    sub.u32 %r35, %r32, 1;              // extra
    mad.lo.u32 %r36, %r31, 4, 5123;     // 5120 + mid*4 + 3
    mul.wide.u32 %rd8, %r36, 4;
    add.u64 %rd8, %rd5, %rd8;
    atom.global.add.u32 %r37, [%rd8], %r35;
    add.u32 %r37, %r37, %r35;
    setp.gt.u32 %p12, %r37, %r7;
    @%p12 mov.u32 %r32, 1;
M7_EMIT_DO_SPLIT:
    mad.lo.u32 %r36, %r31, 4, 5120;
    mul.wide.u32 %rd8, %r36, 4;
    add.u64 %rd8, %rd5, %rd8;
    atom.global.add.u32 %r37, [%rd8], %r32; // slot
    // abase = num_tiles + mid * (num_tiles * 2)
    shl.b32 %r38, %r7, 1;
    mad.lo.u32 %r38, %r31, %r38, %r7;
    add.u32 %r38, %r38, %r37;           // abase + slot
    sub.u32 %r39, %r32, 1;
    shl.b32 %r39, %r39, 26;
    or.b32 %r39, %r39, %r19;            // tile_id | ((slices-1)<<26)
    mov.u32 %r40, 0;
M7_SL_LOOP:
    setp.ge.u32 %p12, %r40, %r32;
    @%p12 bra M7_EMIT_LOOP;
    shl.b32 %r41, %r40, 22;
    or.b32 %r41, %r41, %r39;
    add.u32 %r42, %r38, %r40;
    mul.wide.u32 %rd9, %r42, 4;
    add.u64 %rd9, %rd4, %rd9;
    st.global.u32 [%rd9], %r41;
    add.u32 %r40, %r40, 1;
    bra M7_SL_LOOP;

M7_EMIT_NOSPLIT:
    mad.lo.u32 %r36, %r31, 4, 5120;
    mul.wide.u32 %rd8, %r36, 4;
    add.u64 %rd8, %rd5, %rd8;
    atom.global.add.u32 %r37, [%rd8], 1; // slot
    add.u32 %r38, %r31, 1;
    mad.lo.u32 %r38, %r38, %r7, %r37;
    mul.wide.u32 %rd9, %r38, 4;
    add.u64 %rd9, %rd4, %rd9;
    st.global.u32 [%rd9], %r19;
    bra M7_EMIT_LOOP;

M7_EMIT_DONE:
    @!%p17 bra M7_NO_FULLSORT;
    setp.le.u32 %p9, %r20, 1;
    @%p9 bra M7_TILE_NEXT;
    // Compute smallest power-of-2 >= total (up to min(max_tris, 16384))
    mov.u32 %r33, 2;
M7_FS_P2:
    setp.ge.u32 %p9, %r33, %r20;
    @%p9 bra M7_FS_P2_D;
    shl.b32 %r33, %r33, 1;
    bra M7_FS_P2;
M7_FS_P2_D:
    setp.le.u32 %p9, %r33, %r3;
    setp.le.u32 %p12, %r33, 16384;
    and.pred %p9, %p9, %p12;
    @%p9 bra M7_FULL_SORT;

M7_NO_FULLSORT:
    @!%p10 bra M7_TILE_NEXT;

    // Load sm0..sm3 and compute n_mats
    ld.shared.u32 %r22, [s_mat_mask + 0];
    ld.shared.u32 %r23, [s_mat_mask + 4];
    ld.shared.u32 %r24, [s_mat_mask + 8];
    ld.shared.u32 %r25, [s_mat_mask + 12];
    popc.b32 %r26, %r22;                // c0
    popc.b32 %r27, %r23;                // c1
    popc.b32 %r28, %r24;                // c2
    popc.b32 %r29, %r25;                // c3
    add.u32 %r30, %r26, %r27;           // c01
    add.u32 %r31, %r30, %r28;           // c012
    add.u32 %r32, %r31, %r29;           // r32 = n_mats

    // use_zsort = can_zsort_pass && (total > 64)
    setp.gt.u32 %p12, %r20, 64;
    and.pred %p12, %p4, %p12;           // p12 = use_zsort
    setp.lt.u32 %p13, %r32, 2;          // p13 = (n_mats < 2)
    @%p12 bra M7_ZSORT;
    @%p13 bra M7_TILE_NEXT;
    bra M7_MSORT;

// ---- Z-BUCKET + COMPACT MATERIAL RANK SORT (total > 64, dop in {1,3,4,6}) ----
M7_ZSORT:
    mov.u32 %r33, 0x7F7FFFFF;           // lzmin_u
    mov.u32 %r34, 0;                    // lzmax_u
    mov.u32 %r35, %r10;                 // i = lid
M7_Z1_LOOP:
    setp.ge.u32 %p9, %r35, %r20;
    @%p9 bra M7_Z1_DONE;
    mul.wide.u32 %rd8, %r35, 4;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u32 %r36, [%rd8];
    and.b32 %r36, %r36, 0x00FFFFFF;     // t_id
    mul.wide.u32 %rd9, %r36, 80;
    add.u64 %rd9, %rd1, %rd9;
    ld.global.f32 %f1, [%rd9 + 8];
    ld.global.f32 %f2, [%rd9 + 24];
    ld.global.f32 %f3, [%rd9 + 40];
    @%p6  max.f32 %f4, %f1, %f2;
    @%p6  max.f32 %f4, %f4, %f3;
    @!%p6 min.f32 %f4, %f1, %f2;
    @!%p6 min.f32 %f4, %f4, %f3;
    max.f32 %f4, %f4, 0f00000000;
    min.f32 %f4, %f4, 0f3F800000;       // clamp(zf, 0.0, 1.0)
    mov.b32 %r37, %f4;
    and.b32 %r37, %r37, 0x7FFFFFFF;     // zu
    mov.u32 %r38, s_m7_tmp;
    mad.lo.u32 %r38, %r35, 4, %r38;
    st.shared.u32 [%r38], %r37;
    min.u32 %r33, %r33, %r37;
    max.u32 %r34, %r34, %r37;
    add.u32 %r35, %r35, 256;
    bra M7_Z1_LOOP;

M7_Z1_DONE:
    redux.sync.min.u32 %r33, %r33, 0xffffffff;
    redux.sync.max.u32 %r34, %r34, 0xffffffff;
    setp.eq.u32 %p9, %r12, 0;
    @%p9 mov.u32 %r38, s_wmin;
    @%p9 mad.lo.u32 %r38, %r11, 4, %r38;
    @%p9 st.shared.u32 [%r38], %r33;
    @%p9 mov.u32 %r38, s_wmax;
    @%p9 mad.lo.u32 %r38, %r11, 4, %r38;
    @%p9 st.shared.u32 [%r38], %r34;
    bar.sync 0;

    // Clear s_m7_cnt AFTER bar.sync (guarantees threads 0..3 finished reading s_m7_cnt!)
    mov.u32 %r38, s_m7_cnt;
    mad.lo.u32 %r38, %r10, 4, %r38;
    st.shared.u32 [%r38], 0;

    setp.lt.u32 %p9, %r10, 8;
    @!%p9 bra M7_ZMM_SYNC;
    mov.u32 %r38, s_wmin; mad.lo.u32 %r38, %r10, 4, %r38; ld.shared.u32 %r39, [%r38];
    mov.u32 %r38, s_wmax; mad.lo.u32 %r38, %r10, 4, %r38; ld.shared.u32 %r40, [%r38];
    redux.sync.min.u32 %r39, %r39, 0x000000ff;
    redux.sync.max.u32 %r40, %r40, 0x000000ff;
    setp.eq.u32 %p9, %r10, 0;
    @%p9 st.shared.u32 [s_tzmin], %r39;
    @%p9 st.shared.u32 [s_tzmax], %r40;
M7_ZMM_SYNC:
    bar.sync 0;

    ld.shared.u32 %r33, [s_tzmin];      // uzmin
    ld.shared.u32 %r34, [s_tzmax];      // uzmax
    sub.u32 %r35, %r34, %r33;
    max.u32 %r35, %r35, 1;              // uspan

    // zshift from n_mats (r32)
    mov.u32 %r36, 1;
    setp.le.u32 %p9, %r32, 64; @%p9 mov.u32 %r36, 2;
    setp.le.u32 %p9, %r32, 32; @%p9 mov.u32 %r36, 3;
    setp.le.u32 %p9, %r32, 16; @%p9 mov.u32 %r36, 4;
    setp.le.u32 %p9, %r32, 8;  @%p9 mov.u32 %r36, 5;
    setp.le.u32 %p9, %r32, 4;  @%p9 mov.u32 %r36, 6;
    setp.le.u32 %p9, %r32, 2;  @%p9 mov.u32 %r36, 7;
    setp.le.u32 %p9, %r32, 1;  @%p9 mov.u32 %r36, 8;
    shl.b32 %r37, 1, %r36;              // n_zb
    sub.u32 %r38, %r37, 1;              // n_zb - 1
    cvt.rn.f32.u32 %f5, %r37;
    cvt.rn.f32.u32 %f6, %r35;
    div.rn.f32 %f5, %f5, %f6;           // f5 = zscale

    mov.u32 %r41, 0; // bkt0
    mov.u32 %r42, 0; // bkt1
    mov.u32 %r43, 0; // bkt2
    mov.u32 %r44, 0; // bkt3
    mov.u32 %r45, %r10; // i = lid
    mov.u32 %r46, 0;    // k = 0
    setp.le.u32 %p15, %r32, 1;          // p15 = (n_mats <= 1)

M7_Z2_LOOP:
    setp.ge.u32 %p9, %r45, %r20;
    @%p9 bra M7_Z2_DONE;
    mul.wide.u32 %rd8, %r45, 4;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u32 %r47, [%rd8];
    shr.u32 %r47, %r47, 24;             // mv
    mov.u32 %r48, s_m7_tmp;
    mad.lo.u32 %r48, %r45, 4, %r48;
    ld.shared.u32 %r49, [%r48];         // zu

    @!%p6 bra M7_ZN_LE;
    setp.ge.u32 %p9, %r34, %r49;
    sub.u32 %r50, %r34, %r49;
    selp.u32 %r50, %r50, 0, %p9;
    bra M7_ZN_OK;
M7_ZN_LE:
    setp.ge.u32 %p9, %r49, %r33;
    sub.u32 %r50, %r49, %r33;
    selp.u32 %r50, %r50, 0, %p9;
M7_ZN_OK:
    cvt.rn.f32.u32 %f7, %r50;
    mul.rn.f32 %f7, %f7, %f5;
    cvt.rzi.u32.f32 %r51, %f7;
    min.u32 %r51, %r51, %r38;           // zb

    mov.u32 %r52, 0;                    // rk
    @%p15 bra M7_RK_OK;
    shr.u32 %r53, %r47, 5;              // wi
    and.b32 %r54, %r47, 31;
    shl.b32 %r55, 1, %r54;
    sub.u32 %r55, %r55, 1;              // low_mask
    setp.eq.u32 %p9, %r53, 0;
    @%p9 mov.u32 %r56, %r22;
    @%p9 mov.u32 %r52, 0;
    setp.eq.u32 %p9, %r53, 1;
    @%p9 mov.u32 %r56, %r23;
    @%p9 mov.u32 %r52, %r26;
    setp.eq.u32 %p9, %r53, 2;
    @%p9 mov.u32 %r56, %r24;
    @%p9 mov.u32 %r52, %r30;
    setp.eq.u32 %p9, %r53, 3;
    @%p9 mov.u32 %r56, %r25;
    @%p9 mov.u32 %r52, %r31;
    and.b32 %r56, %r56, %r55;
    popc.b32 %r56, %r56;
    add.u32 %r52, %r52, %r56;
M7_RK_OK:
    shl.b32 %r57, %r52, %r36;
    or.b32 %r57, %r57, %r51;            // bkt

    and.b32 %r58, %r57, 255;
    and.b32 %r59, %r46, 3;
    shl.b32 %r59, %r59, 3;
    shl.b32 %r58, %r58, %r59;
    shr.u32 %r60, %r46, 2;
    setp.eq.u32 %p9, %r60, 0; @%p9 or.b32 %r41, %r41, %r58;
    setp.eq.u32 %p9, %r60, 1; @%p9 or.b32 %r42, %r42, %r58;
    setp.eq.u32 %p9, %r60, 2; @%p9 or.b32 %r43, %r43, %r58;
    setp.eq.u32 %p9, %r60, 3; @%p9 or.b32 %r44, %r44, %r58;

    setp.lt.u32 %p9, %r47, 128;
    setp.lt.u32 %p16, %r57, 256;
    and.pred %p9, %p9, %p16;
    @!%p9 bra M7_Z2_CONT;
    mov.u32 %r61, s_m7_cnt;
    mad.lo.u32 %r61, %r57, 4, %r61;
    atom.shared.add.u32 %r62, [%r61], 1;
M7_Z2_CONT:
    add.u32 %r45, %r45, 256;
    add.u32 %r46, %r46, 1;
    bra M7_Z2_LOOP;

M7_Z2_DONE:
    bar.sync 0;
    // Shared 256-element exclusive prefix sum on s_m7_cnt
    mov.u32 %r50, s_m7_cnt;
    mad.lo.u32 %r50, %r10, 4, %r50;
    ld.shared.u32 %r51, [%r50];         // bc
    mov.u32 %r52, %r51;                 // inc
    shfl.sync.up.b32 %r53|%p9, %r52, 1,  0, 0xffffffff; @%p9 add.u32 %r52, %r52, %r53;
    shfl.sync.up.b32 %r53|%p9, %r52, 2,  0, 0xffffffff; @%p9 add.u32 %r52, %r52, %r53;
    shfl.sync.up.b32 %r53|%p9, %r52, 4,  0, 0xffffffff; @%p9 add.u32 %r52, %r52, %r53;
    shfl.sync.up.b32 %r53|%p9, %r52, 8,  0, 0xffffffff; @%p9 add.u32 %r52, %r52, %r53;
    shfl.sync.up.b32 %r53|%p9, %r52, 16, 0, 0xffffffff; @%p9 add.u32 %r52, %r52, %r53;
    sub.u32 %r54, %r52, %r51;           // w_ex
    setp.eq.u32 %p9, %r12, 31;
    @%p9 mov.u32 %r55, s_m7_wsum;
    @%p9 mad.lo.u32 %r55, %r11, 4, %r55;
    @%p9 st.shared.u32 [%r55], %r52;
    bar.sync 0;

    setp.ne.u32 %p9, %r10, 0;
    @%p9 bra M7_ZSCAN_SYNC;
    mov.u32 %r56, 0;
    mov.u32 %r57, 0;
M7_ZWS_L:
    setp.ge.u32 %p16, %r57, 8;
    @%p16 bra M7_ZWS_D;
    mov.u32 %r58, s_m7_wsum; mad.lo.u32 %r58, %r57, 4, %r58;
    ld.shared.u32 %r59, [%r58];
    st.shared.u32 [%r58], %r56;
    add.u32 %r56, %r56, %r59;
    add.u32 %r57, %r57, 1;
    bra M7_ZWS_L;
M7_ZWS_D:
    setp.eq.u32 %p16, %r56, %r20;
    selp.u32 %r56, 1, 0, %p16;
    st.shared.u32 [s_valid_cnt], %r56;
M7_ZSCAN_SYNC:
    bar.sync 0;
    mov.u32 %r55, s_m7_wsum;
    mad.lo.u32 %r55, %r11, 4, %r55;
    ld.shared.u32 %r56, [%r55];
    add.u32 %r56, %r56, %r54;
    st.shared.u32 [%r50], %r56;
    bar.sync 0;

    ld.shared.u32 %r56, [s_valid_cnt];
    setp.eq.u32 %p9, %r56, 0;
    @%p9 bra M7_TILE_NEXT;

    mov.u32 %r45, %r10;
    mov.u32 %r46, 0;
M7_Z3_LOOP:
    setp.ge.u32 %p9, %r45, %r20;
    @%p9 bra M7_Z3_DONE;
    shr.u32 %r60, %r46, 2;
    setp.eq.u32 %p9, %r60, 0; @%p9 mov.u32 %r58, %r41;
    setp.eq.u32 %p9, %r60, 1; @%p9 mov.u32 %r58, %r42;
    setp.eq.u32 %p9, %r60, 2; @%p9 mov.u32 %r58, %r43;
    setp.eq.u32 %p9, %r60, 3; @%p9 mov.u32 %r58, %r44;
    and.b32 %r59, %r46, 3;
    shl.b32 %r59, %r59, 3;
    shr.u32 %r57, %r58, %r59;
    and.b32 %r57, %r57, 255;            // bkt
    mov.u32 %r61, s_m7_cnt;
    mad.lo.u32 %r61, %r57, 4, %r61;
    atom.shared.add.u32 %r62, [%r61], 1; // dst
    mul.wide.u32 %rd8, %r45, 4;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u32 %r63, [%rd8];
    mov.u32 %r64, s_m7_tmp;
    mad.lo.u32 %r64, %r62, 4, %r64;
    st.shared.u32 [%r64], %r63;
    add.u32 %r45, %r45, 256;
    add.u32 %r46, %r46, 1;
    bra M7_Z3_LOOP;

M7_Z3_DONE:
    bar.sync 0;
    mov.u32 %r45, %r10;
M7_ZWB_LOOP:
    setp.ge.u32 %p9, %r45, %r20;
    @%p9 bra M7_TILE_NEXT;
    mov.u32 %r64, s_m7_tmp;
    mad.lo.u32 %r64, %r45, 4, %r64;
    ld.shared.u32 %r63, [%r64];
    mul.wide.u32 %rd8, %r45, 4;
    add.u64 %rd8, %rd7, %rd8;
    st.global.u32 [%rd8], %r63;
    add.u32 %r45, %r45, 256;
    bra M7_ZWB_LOOP;

// ---- MATERIAL-ONLY BUCKET SORT (n_mats >= 2, !use_zsort) ----
M7_MSORT:
    @%p11 bra M7_MS_HAVE_CNT;
    mov.u32 %r50, s_m7_cnt;
    mad.lo.u32 %r50, %r10, 4, %r50;
    st.shared.u32 [%r50], 0;
    bar.sync 0;
    mov.u32 %r45, %r10;
M7_M1_LOOP:
    setp.ge.u32 %p9, %r45, %r20;
    @%p9 bra M7_MS_HAVE_CNT;
    mul.wide.u32 %rd8, %r45, 4;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u32 %r47, [%rd8];
    shr.u32 %r47, %r47, 24;
    setp.ge.u32 %p9, %r47, 128;
    @%p9 bra M7_M1_CONT;
    mov.u32 %r61, s_m7_cnt;
    mad.lo.u32 %r61, %r47, 4, %r61;
    atom.shared.add.u32 %r62, [%r61], 1;
M7_M1_CONT:
    add.u32 %r45, %r45, 256;
    bra M7_M1_LOOP;

M7_MS_HAVE_CNT:
    bar.sync 0;
    mov.u32 %r50, s_m7_cnt;
    mad.lo.u32 %r50, %r10, 4, %r50;
    ld.shared.u32 %r51, [%r50];
    mov.u32 %r52, %r51;
    shfl.sync.up.b32 %r53|%p9, %r52, 1,  0, 0xffffffff; @%p9 add.u32 %r52, %r52, %r53;
    shfl.sync.up.b32 %r53|%p9, %r52, 2,  0, 0xffffffff; @%p9 add.u32 %r52, %r52, %r53;
    shfl.sync.up.b32 %r53|%p9, %r52, 4,  0, 0xffffffff; @%p9 add.u32 %r52, %r52, %r53;
    shfl.sync.up.b32 %r53|%p9, %r52, 8,  0, 0xffffffff; @%p9 add.u32 %r52, %r52, %r53;
    shfl.sync.up.b32 %r53|%p9, %r52, 16, 0, 0xffffffff; @%p9 add.u32 %r52, %r52, %r53;
    sub.u32 %r54, %r52, %r51;
    setp.eq.u32 %p9, %r12, 31;
    @%p9 mov.u32 %r55, s_m7_wsum;
    @%p9 mad.lo.u32 %r55, %r11, 4, %r55;
    @%p9 st.shared.u32 [%r55], %r52;
    bar.sync 0;

    setp.ne.u32 %p9, %r10, 0;
    @%p9 bra M7_MSCAN_SYNC;
    mov.u32 %r56, 0;
    mov.u32 %r57, 0;
M7_MWS_L:
    setp.ge.u32 %p16, %r57, 8;
    @%p16 bra M7_MWS_D;
    mov.u32 %r58, s_m7_wsum; mad.lo.u32 %r58, %r57, 4, %r58;
    ld.shared.u32 %r59, [%r58];
    st.shared.u32 [%r58], %r56;
    add.u32 %r56, %r56, %r59;
    add.u32 %r57, %r57, 1;
    bra M7_MWS_L;
M7_MWS_D:
    setp.eq.u32 %p16, %r56, %r20;
    selp.u32 %r56, 1, 0, %p16;
    st.shared.u32 [s_valid_cnt], %r56;
M7_MSCAN_SYNC:
    bar.sync 0;
    mov.u32 %r55, s_m7_wsum;
    mad.lo.u32 %r55, %r11, 4, %r55;
    ld.shared.u32 %r56, [%r55];
    add.u32 %r56, %r56, %r54;
    st.shared.u32 [%r50], %r56;
    bar.sync 0;

    ld.shared.u32 %r56, [s_valid_cnt];
    setp.eq.u32 %p9, %r56, 0;
    @%p9 bra M7_TILE_NEXT;

    mov.u32 %r45, %r10;
M7_M2_LOOP:
    setp.ge.u32 %p9, %r45, %r20;
    @%p9 bra M7_Z3_DONE;
    mul.wide.u32 %rd8, %r45, 4;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.u32 %r63, [%rd8];
    shr.u32 %r47, %r63, 24;
    mov.u32 %r61, s_m7_cnt;
    mad.lo.u32 %r61, %r47, 4, %r61;
    atom.shared.add.u32 %r62, [%r61], 1;
    mov.u32 %r64, s_m7_tmp;
    mad.lo.u32 %r64, %r62, 4, %r64;
    st.shared.u32 [%r64], %r63;
    add.u32 %r45, %r45, 256;
    bra M7_M2_LOOP;

// ---- WAVE 3H-5B: FULL ASCENDING (mat_id<<24)|tid BITONIC SORT (n_pow2 <= 16384) ----
// Eliminates FS_M4 bitonic sort AND 48-scan fb_multi_win (Vortex p=#45 14.8ms -> ~3ms)!
M7_FULL_SORT:
    // r33 = n_pow2 (2..16384), r20 = total, rd7 = &tile_bins[tile_id * max_tris]
    setp.gt.u32 %p18, %r33, 4096;        // p18 = large_tile (8192 or 16384)
    @%p18 bra M7_FS_LARGE;

    // Case 1 (n_pow2 <= 4096): Load into s_m7_tmp[0..n_pow2), sort in SMEM, write back [0..total)
    mov.u32 %r34, %r10;
M7_FS_LD:
    setp.ge.u32 %p9, %r34, %r33; @%p9 bra M7_FS_LD_D;
    setp.lt.u32 %p12, %r34, %r20;
    mov.u32 %r35, 0xFFFFFFFF;
    @%p12 mul.wide.u32 %rd8, %r34, 4;
    @%p12 add.u64 %rd8, %rd7, %rd8;
    @%p12 ld.global.u32 %r35, [%rd8];
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r34, 4, %r36;
    st.shared.u32 [%r36], %r35;
    add.u32 %r34, %r34, 256;
    bra M7_FS_LD;
M7_FS_LD_D:
    bar.sync 0;

    // Fast already-sorted check (0 extra passes if tile_bins was already monotonic!)
    setp.eq.u32 %p9, %r10, 0;
    @%p9 st.shared.u32 [s_valid_cnt], 0;
    bar.sync 0;
    mov.u32 %r34, %r10;
    sub.u32 %r37, %r20, 1;
    mov.u32 %r38, 0;
M7_FS_CHK:
    setp.ge.u32 %p9, %r34, %r37; @%p9 bra M7_FS_CHK_D;
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r34, 4, %r36;
    ld.shared.u32 %r35, [%r36];
    ld.shared.u32 %r39, [%r36+4];
    setp.gt.u32 %p12, %r35, %r39;
    @%p12 mov.u32 %r38, 1;
    add.u32 %r34, %r34, 256;
    bra M7_FS_CHK;
M7_FS_CHK_D:
    redux.sync.or.b32 %r38, %r38, 0xffffffff;
    setp.eq.u32 %p9, %r12, 0; setp.ne.u32 %p12, %r38, 0; and.pred %p9, %p9, %p12;
    @%p9 atom.shared.or.b32 %r39, [s_valid_cnt], 1;
    bar.sync 0;
    ld.shared.u32 %r38, [s_valid_cnt];
    setp.eq.u32 %p9, %r38, 0;
    @%p9 bra M7_TILE_NEXT;

    // Step 1A: Warp32 shfl.sync.bfly bitonic sort of each 32-element block (sk = 2..min(n_pow2, 32))
    min.u32 %r40, %r33, 32;              // sk_max
    shl.b32 %r34, %r11, 5;               // wb = warp * 32
M7_FS_W1:
    setp.ge.u32 %p9, %r34, %r33; @%p9 bra M7_FS_W1_D;
    add.u32 %r35, %r34, %r12;            // gi = wb + lane
    setp.lt.u32 %p12, %r35, %r33;
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r35, 4, %r36;
    mov.u32 %r41, 0xFFFFFFFF;
    @%p12 ld.shared.u32 %r41, [%r36];
    mov.u32 %r42, 2;                     // sk
M7_FS_W1_K:
    setp.gt.u32 %p9, %r42, %r40; @%p9 bra M7_FS_W1_ST;
    and.b32 %r43, %r35, %r42; setp.eq.u32 %p19, %r43, 0; // asc
    shr.u32 %r44, %r42, 1;               // sj
M7_FS_W1_J:
    setp.eq.u32 %p9, %r44, 0; @%p9 bra M7_FS_W1_KN;
    shfl.sync.bfly.b32 %r45, %r41, %r44, 0x1f, 0xffffffff;
    and.b32 %r46, %r12, %r44; setp.eq.u32 %p20, %r46, 0;
    xor.pred %p20, %p20, %p19;           // p20 = !want_min
    min.u32 %r47, %r41, %r45; max.u32 %r48, %r41, %r45;
    selp.u32 %r41, %r48, %r47, %p20;
    shr.u32 %r44, %r44, 1;
    bra M7_FS_W1_J;
M7_FS_W1_KN:
    shl.b32 %r42, %r42, 1;
    bra M7_FS_W1_K;
M7_FS_W1_ST:
    @%p12 st.shared.u32 [%r36], %r41;
    add.u32 %r34, %r34, 256;
    bra M7_FS_W1;
M7_FS_W1_D:
    bar.sync 0;

    // Step 1B: Outer merges sk = 64..n_pow2
    shr.u32 %r49, %r33, 1;               // half_n
    mov.u32 %r42, 64;                    // sk
M7_FS_SK:
    setp.gt.u32 %p9, %r42, %r33; @%p9 bra M7_Z3_DONE;
    shr.u32 %r44, %r42, 1;               // sj
M7_FS_SJ:
    setp.lt.u32 %p9, %r44, 32; @%p9 bra M7_FS_WTAIL;
    sub.u32 %r50, %r44, 1;               // sj - 1
    mov.u32 %r51, %r10;                  // sp = lid
M7_FS_SP:
    setp.ge.u32 %p9, %r51, %r49; @%p9 bra M7_FS_SJ_N;
    and.b32 %r52, %r51, %r50;            // lo
    sub.u32 %r53, %r51, %r52; shl.b32 %r53, %r53, 1; or.b32 %r53, %r53, %r52; // si
    or.b32  %r54, %r53, %r44;            // sx
    mov.u32 %r55, s_m7_tmp; mad.lo.u32 %r56, %r53, 4, %r55; mad.lo.u32 %r57, %r54, 4, %r55;
    ld.shared.u32 %r58, [%r56]; ld.shared.u32 %r59, [%r57];
    and.b32 %r43, %r53, %r42; setp.eq.u32 %p19, %r43, 0;
    setp.gt.u32 %p20, %r58, %r59; setp.lt.u32 %p21, %r58, %r59;
    selp.u32 %r60, 1, 0, %p20; selp.u32 %r61, 1, 0, %p21;
    selp.u32 %r60, %r60, %r61, %p19;
    setp.ne.u32 %p22, %r60, 0;
    @%p22 st.shared.u32 [%r56], %r59;
    @%p22 st.shared.u32 [%r57], %r58;
    add.u32 %r51, %r51, 256;
    bra M7_FS_SP;
M7_FS_SJ_N:
    bar.sync 0;
    shr.u32 %r44, %r44, 1;
    bra M7_FS_SJ;

M7_FS_WTAIL:
    shl.b32 %r34, %r11, 5;               // wb = warp * 32
M7_FS_WT_L:
    setp.ge.u32 %p9, %r34, %r33; @%p9 bra M7_FS_SK_N;
    add.u32 %r35, %r34, %r12;
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r35, 4, %r36;
    ld.shared.u32 %r41, [%r36];
    and.b32 %r43, %r35, %r42; setp.eq.u32 %p19, %r43, 0; // asc
    mov.u32 %r44, 16;
M7_FS_WT_J:
    setp.eq.u32 %p9, %r44, 0; @%p9 bra M7_FS_WT_ST;
    shfl.sync.bfly.b32 %r45, %r41, %r44, 0x1f, 0xffffffff;
    and.b32 %r46, %r12, %r44; setp.eq.u32 %p20, %r46, 0;
    xor.pred %p20, %p20, %p19;
    min.u32 %r47, %r41, %r45; max.u32 %r48, %r41, %r45;
    selp.u32 %r41, %r48, %r47, %p20;
    shr.u32 %r44, %r44, 1;
    bra M7_FS_WT_J;
M7_FS_WT_ST:
    st.shared.u32 [%r36], %r41;
    add.u32 %r34, %r34, 256;
    bra M7_FS_WT_L;
M7_FS_SK_N:
    bar.sync 0;
    shl.b32 %r42, %r42, 1;
    bra M7_FS_SK;

    // Case 2 (n_pow2 == 8192 or 16384): 4096-chunk SMEM bitonic + L2-resident outer merges!
M7_FS_LARGE:
    // Pad [total..n_pow2) in L2 with 0xFFFFFFFF
    add.u32 %r34, %r20, %r10;
M7_FSL_PAD:
    setp.ge.u32 %p9, %r34, %r33; @%p9 bra M7_FSL_PAD_D;
    mul.wide.u32 %rd8, %r34, 4; add.u64 %rd8, %rd7, %rd8;
    st.global.u32 [%rd8], 0xFFFFFFFF;
    add.u32 %r34, %r34, 256;
    bra M7_FSL_PAD;
M7_FSL_PAD_D:
    bar.sync 0;

    // Step 2A: Sort each 4096-element chunk cb = 0, 4096, ..., n_pow2-4096 in s_m7_tmp
    //   Chunk cb gets ASC if (cb & 4096) == 0, DESC if (cb & 4096) != 0!
    mov.u32 %r65, 0;                     // cb
M7_FSL_C1:
    setp.ge.u32 %p9, %r65, %r33; @%p9 bra M7_FSL_MERGES;
    mul.wide.u32 %rd10, %r65, 4; add.u64 %rd10, %rd7, %rd10; // &tile_bins[cb]
    mov.u32 %r34, %r10;
M7_FSL_C1_LD:
    setp.ge.u32 %p9, %r34, 4096; @%p9 bra M7_FSL_C1_LDD;
    mul.wide.u32 %rd8, %r34, 4; add.u64 %rd8, %rd10, %rd8;
    ld.global.u32 %r35, [%rd8];
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r34, 4, %r36;
    st.shared.u32 [%r36], %r35;
    add.u32 %r34, %r34, 256;
    bra M7_FSL_C1_LD;
M7_FSL_C1_LDD:
    bar.sync 0;

    // Warp32 sort sk = 2..32 inside 4096 chunk
    shl.b32 %r34, %r11, 5;
M7_FSL_W1:
    setp.ge.u32 %p9, %r34, 4096; @%p9 bra M7_FSL_W1_D;
    add.u32 %r35, %r34, %r12;
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r35, 4, %r36;
    ld.shared.u32 %r41, [%r36];
    mov.u32 %r42, 2;
M7_FSL_W1_K:
    setp.gt.u32 %p9, %r42, 32; @%p9 bra M7_FSL_W1_ST;
    and.b32 %r43, %r35, %r42; setp.eq.u32 %p19, %r43, 0;
    shr.u32 %r44, %r42, 1;
M7_FSL_W1_J:
    setp.eq.u32 %p9, %r44, 0; @%p9 bra M7_FSL_W1_KN;
    shfl.sync.bfly.b32 %r45, %r41, %r44, 0x1f, 0xffffffff;
    and.b32 %r46, %r12, %r44; setp.eq.u32 %p20, %r46, 0;
    xor.pred %p20, %p20, %p19;
    min.u32 %r47, %r41, %r45; max.u32 %r48, %r41, %r45;
    selp.u32 %r41, %r48, %r47, %p20;
    shr.u32 %r44, %r44, 1;
    bra M7_FSL_W1_J;
M7_FSL_W1_KN:
    shl.b32 %r42, %r42, 1;
    bra M7_FSL_W1_K;
M7_FSL_W1_ST:
    st.shared.u32 [%r36], %r41;
    add.u32 %r34, %r34, 256;
    bra M7_FSL_W1;
M7_FSL_W1_D:
    bar.sync 0;

    // Outer merges inside chunk: sk = 64..4096 (global index gi = cb + si -> asc = ((gi & sk) == 0))
    mov.u32 %r42, 64;
M7_FSL_C1_SK:
    setp.gt.u32 %p9, %r42, 4096; @%p9 bra M7_FSL_C1_ST;
    shr.u32 %r44, %r42, 1;
M7_FSL_C1_SJ:
    setp.lt.u32 %p9, %r44, 32; @%p9 bra M7_FSL_C1_WT;
    sub.u32 %r50, %r44, 1;
    mov.u32 %r51, %r10;
M7_FSL_C1_SP:
    setp.ge.u32 %p9, %r51, 2048; @%p9 bra M7_FSL_C1_SJN;
    and.b32 %r52, %r51, %r50;
    sub.u32 %r53, %r51, %r52; shl.b32 %r53, %r53, 1; or.b32 %r53, %r53, %r52;
    or.b32  %r54, %r53, %r44;
    mov.u32 %r55, s_m7_tmp; mad.lo.u32 %r56, %r53, 4, %r55; mad.lo.u32 %r57, %r54, 4, %r55;
    ld.shared.u32 %r58, [%r56]; ld.shared.u32 %r59, [%r57];
    add.u32 %r43, %r65, %r53; and.b32 %r43, %r43, %r42; setp.eq.u32 %p19, %r43, 0;
    setp.gt.u32 %p20, %r58, %r59; setp.lt.u32 %p21, %r58, %r59;
    selp.u32 %r60, 1, 0, %p20; selp.u32 %r61, 1, 0, %p21;
    selp.u32 %r60, %r60, %r61, %p19;
    setp.ne.u32 %p22, %r60, 0;
    @%p22 st.shared.u32 [%r56], %r59;
    @%p22 st.shared.u32 [%r57], %r58;
    add.u32 %r51, %r51, 256;
    bra M7_FSL_C1_SP;
M7_FSL_C1_SJN:
    bar.sync 0;
    shr.u32 %r44, %r44, 1;
    bra M7_FSL_C1_SJ;

M7_FSL_C1_WT:
    shl.b32 %r34, %r11, 5;
M7_FSL_C1_WTL:
    setp.ge.u32 %p9, %r34, 4096; @%p9 bra M7_FSL_C1_SKN;
    add.u32 %r35, %r34, %r12;
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r35, 4, %r36;
    ld.shared.u32 %r41, [%r36];
    add.u32 %r43, %r65, %r35; and.b32 %r43, %r43, %r42; setp.eq.u32 %p19, %r43, 0;
    mov.u32 %r44, 16;
M7_FSL_C1_WTJ:
    setp.eq.u32 %p9, %r44, 0; @%p9 bra M7_FSL_C1_WTST;
    shfl.sync.bfly.b32 %r45, %r41, %r44, 0x1f, 0xffffffff;
    and.b32 %r46, %r12, %r44; setp.eq.u32 %p20, %r46, 0;
    xor.pred %p20, %p20, %p19;
    min.u32 %r47, %r41, %r45; max.u32 %r48, %r41, %r45;
    selp.u32 %r41, %r48, %r47, %p20;
    shr.u32 %r44, %r44, 1;
    bra M7_FSL_C1_WTJ;
M7_FSL_C1_WTST:
    st.shared.u32 [%r36], %r41;
    add.u32 %r34, %r34, 256;
    bra M7_FSL_C1_WTL;
M7_FSL_C1_SKN:
    bar.sync 0;
    shl.b32 %r42, %r42, 1;
    bra M7_FSL_C1_SK;

M7_FSL_C1_ST:
    mov.u32 %r34, %r10;
M7_FSL_C1_STL:
    setp.ge.u32 %p9, %r34, 4096; @%p9 bra M7_FSL_C1_N;
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r34, 4, %r36;
    ld.shared.u32 %r35, [%r36];
    mul.wide.u32 %rd8, %r34, 4; add.u64 %rd8, %rd10, %rd8;
    st.global.u32 [%rd8], %r35;
    add.u32 %r34, %r34, 256;
    bra M7_FSL_C1_STL;
M7_FSL_C1_N:
    bar.sync 0;
    add.u32 %r65, %r65, 4096;
    bra M7_FSL_C1;

    // Step 2B: Global L2 merges sk = 8192 (and 16384 if n_pow2==16384)
M7_FSL_MERGES:
    shr.u32 %r49, %r33, 1;               // half_n
    mov.u32 %r66, 8192;                  // g_sk
M7_FSL_GSK:
    setp.gt.u32 %p9, %r66, %r33; @%p9 bra M7_TILE_NEXT;
    shr.u32 %r44, %r66, 1;               // g_sj = 4096 or 8192
M7_FSL_GSJ:
    setp.lt.u32 %p9, %r44, 4096; @%p9 bra M7_FSL_INNER;
    sub.u32 %r50, %r44, 1;
    mov.u32 %r51, %r10;
M7_FSL_GSP:
    setp.ge.u32 %p9, %r51, %r49; @%p9 bra M7_FSL_GSJN;
    and.b32 %r52, %r51, %r50;
    sub.u32 %r53, %r51, %r52; shl.b32 %r53, %r53, 1; or.b32 %r53, %r53, %r52;
    or.b32  %r54, %r53, %r44;
    mul.wide.u32 %rd8, %r53, 4; add.u64 %rd8, %rd7, %rd8;
    mul.wide.u32 %rd9, %r54, 4; add.u64 %rd9, %rd7, %rd9;
    ld.global.u32 %r58, [%rd8]; ld.global.u32 %r59, [%rd9];
    and.b32 %r43, %r53, %r66; setp.eq.u32 %p19, %r43, 0;
    setp.gt.u32 %p20, %r58, %r59; setp.lt.u32 %p21, %r58, %r59;
    selp.u32 %r60, 1, 0, %p20; selp.u32 %r61, 1, 0, %p21;
    selp.u32 %r60, %r60, %r61, %p19;
    setp.ne.u32 %p22, %r60, 0;
    @%p22 st.global.u32 [%rd8], %r59;
    @%p22 st.global.u32 [%rd9], %r58;
    add.u32 %r51, %r51, 256;
    bra M7_FSL_GSP;
M7_FSL_GSJN:
    bar.sync 0;
    shr.u32 %r44, %r44, 1;
    bra M7_FSL_GSJ;

    // Inner sj = 2048..1 in SMEM for each 4096 chunk (uniform direction chunk_asc = ((cb & g_sk) == 0))
M7_FSL_INNER:
    mov.u32 %r65, 0;                     // cb
M7_FSL_IC:
    setp.ge.u32 %p9, %r65, %r33; @%p9 bra M7_FSL_GSKN;
    and.b32 %r43, %r65, %r66; setp.eq.u32 %p19, %r43, 0; // chunk_asc
    mul.wide.u32 %rd10, %r65, 4; add.u64 %rd10, %rd7, %rd10;
    mov.u32 %r34, %r10;
M7_FSL_IC_LD:
    setp.ge.u32 %p9, %r34, 4096; @%p9 bra M7_FSL_IC_LDD;
    mul.wide.u32 %rd8, %r34, 4; add.u64 %rd8, %rd10, %rd8;
    ld.global.u32 %r35, [%rd8];
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r34, 4, %r36;
    st.shared.u32 [%r36], %r35;
    add.u32 %r34, %r34, 256;
    bra M7_FSL_IC_LD;
M7_FSL_IC_LDD:
    bar.sync 0;
    mov.u32 %r44, 2048;
M7_FSL_IC_SJ:
    setp.lt.u32 %p9, %r44, 32; @%p9 bra M7_FSL_IC_WT;
    sub.u32 %r50, %r44, 1;
    mov.u32 %r51, %r10;
M7_FSL_IC_SP:
    setp.ge.u32 %p9, %r51, 2048; @%p9 bra M7_FSL_IC_SJN;
    and.b32 %r52, %r51, %r50;
    sub.u32 %r53, %r51, %r52; shl.b32 %r53, %r53, 1; or.b32 %r53, %r53, %r52;
    or.b32  %r54, %r53, %r44;
    mov.u32 %r55, s_m7_tmp; mad.lo.u32 %r56, %r53, 4, %r55; mad.lo.u32 %r57, %r54, 4, %r55;
    ld.shared.u32 %r58, [%r56]; ld.shared.u32 %r59, [%r57];
    setp.gt.u32 %p20, %r58, %r59; setp.lt.u32 %p21, %r58, %r59;
    selp.u32 %r60, 1, 0, %p20; selp.u32 %r61, 1, 0, %p21;
    selp.u32 %r60, %r60, %r61, %p19;
    setp.ne.u32 %p22, %r60, 0;
    @%p22 st.shared.u32 [%r56], %r59;
    @%p22 st.shared.u32 [%r57], %r58;
    add.u32 %r51, %r51, 256;
    bra M7_FSL_IC_SP;
M7_FSL_IC_SJN:
    bar.sync 0;
    shr.u32 %r44, %r44, 1;
    bra M7_FSL_IC_SJ;
M7_FSL_IC_WT:
    shl.b32 %r34, %r11, 5;
M7_FSL_IC_WTL:
    setp.ge.u32 %p9, %r34, 4096; @%p9 bra M7_FSL_IC_ST;
    add.u32 %r35, %r34, %r12;
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r35, 4, %r36;
    ld.shared.u32 %r41, [%r36];
    mov.u32 %r44, 16;
M7_FSL_IC_WTJ:
    setp.eq.u32 %p9, %r44, 0; @%p9 bra M7_FSL_IC_WTST;
    shfl.sync.bfly.b32 %r45, %r41, %r44, 0x1f, 0xffffffff;
    and.b32 %r46, %r12, %r44; setp.eq.u32 %p20, %r46, 0;
    xor.pred %p20, %p20, %p19;
    min.u32 %r47, %r41, %r45; max.u32 %r48, %r41, %r45;
    selp.u32 %r41, %r48, %r47, %p20;
    shr.u32 %r44, %r44, 1;
    bra M7_FSL_IC_WTJ;
M7_FSL_IC_WTST:
    st.shared.u32 [%r36], %r41;
    add.u32 %r34, %r34, 256;
    bra M7_FSL_IC_WTL;
M7_FSL_IC_ST:
    bar.sync 0;
    mov.u32 %r34, %r10;
M7_FSL_IC_STL:
    setp.ge.u32 %p9, %r34, 4096; @%p9 bra M7_FSL_IC_N;
    mov.u32 %r36, s_m7_tmp; mad.lo.u32 %r36, %r34, 4, %r36;
    ld.shared.u32 %r35, [%r36];
    mul.wide.u32 %rd8, %r34, 4; add.u64 %rd8, %rd10, %rd8;
    st.global.u32 [%rd8], %r35;
    add.u32 %r34, %r34, 256;
    bra M7_FSL_IC_STL;
M7_FSL_IC_N:
    bar.sync 0;
    add.u32 %r65, %r65, 4096;
    bra M7_FSL_IC;
M7_FSL_GSKN:
    shl.b32 %r66, %r66, 1;
    bra M7_FSL_GSK;

M7_TILE_NEXT:
    bar.sync 0;
    bra M7_TILE_LOOP;

M7_EXIT:
    ret;
}
)PTX";


} // namespace

bool sm_hopper_init_fine_v17(SmDevice* dev) {
    auto& H = dev->hopper;
    if (!dev->fn.CreateCuModuleNVX || !dev->fn.CreateCuFunctionNVX || !dev->fn.CmdCuLaunchKernelNVX) return false;
    bool ok1 = false, ok2 = false;
    if (sm_hopper_compile_ptx_module(dev, "dpx_fine_v17", kPtxDpxFineV17, &H.mod_dpx_fine_v17)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_dpx_fine_v17, "hopper_dpx_fine_v17"};
        ok1 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_dpx_fine_v17) == VK_SUCCESS);
    }
    if (sm_hopper_compile_ptx_module(dev, "dpx_fine_bpeel", kPtxDpxFineBpeel, &H.mod_dpx_fine_bpeel)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_dpx_fine_bpeel, "hopper_dpx_fine_bpeel"};
        ok2 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_dpx_fine_bpeel) == VK_SUCCESS);
    }
    if (sm_hopper_compile_ptx_module(dev, "m5_bin_cls", kPtxM5BinCls, &H.mod_m5_bin_cls)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_m5_bin_cls, "hopper_m5_bin_cls"};
        dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_m5_bin_cls);
    }
    if (sm_hopper_compile_ptx_module(dev, "clear_act", kPtxClearActiveTiles, &H.mod_clear_act)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_clear_act, "hopper_clear_active_tiles"};
        dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_clear_act);
    }
    return ok1 || ok2;
}

void sm_hopper_destroy_fine_v17(SmDevice* dev) {
    auto& H = dev->hopper;
    auto dfn = [&](VkCuFunctionNVX& f) {
        if (f && dev->fn.DestroyCuFunctionNVX) { dev->fn.DestroyCuFunctionNVX(dev->real_dev, f, nullptr); f = VK_NULL_HANDLE; }
    };
    auto dmod = [&](VkCuModuleNVX& m) {
        if (m && dev->fn.DestroyCuModuleNVX) { dev->fn.DestroyCuModuleNVX(dev->real_dev, m, nullptr); m = VK_NULL_HANDLE; }
    };
    dfn(H.fn_dpx_fine_v17);   dmod(H.mod_dpx_fine_v17);
    dfn(H.fn_dpx_fine_bpeel); dmod(H.mod_dpx_fine_bpeel);
    dfn(H.fn_m5_bin_cls);     dmod(H.mod_m5_bin_cls);
    dfn(H.fn_clear_act);      dmod(H.mod_clear_act);
}

bool sm_hopper_try_fine_v17(SmCommandBuffer* scb,
                            uint64_t tris_bda,
                            uint64_t tile_counts_bda,
                            uint64_t tile_bins_bda,
                            uint64_t vis_bda,
                            uint64_t depth_bda,
                            uint64_t active_tiles_bda,
                            uint64_t tile_hiz_bda,
                            uint64_t disp_cmds_bda,
                            uint64_t stencil_bda,
                            uint32_t W, uint32_t H_px,
                            uint32_t tx, uint32_t ty,
                            uint32_t max_tris_per_tile,
                            uint32_t flags,
                            uint32_t flags2,
                            float min_db, float max_db,
                            uint32_t meta_idx,
                            uint32_t stn_front_cfg,
                            uint32_t stn_back_cfg,
                            uint32_t stn_refs,
                            uint32_t stn_flags,
                            uint32_t launch_wgs) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    const bool kNoFineV17 = sm_config().hopper_no_fine_v17;
    static const bool kForceFineV17 = (std::getenv("SMRAST_HOPPER_FORCE_FINE_V17") != nullptr &&
                                       std::atoi(std::getenv("SMRAST_HOPPER_FORCE_FINE_V17")) != 0);
    // N16: hopper_dpx_fine_v17 targets Hopper sm_90a persistent work-stealing; on Blackwell+ (cc >= 10)
    // indirect draws with empty/sparse tiles can hang inside the sm_90a fine_v17 loop, so route
    // non-Hopper GPUs to sm_hopper_try_fine / portable Vulkan compute fine unless explicitly forced.
    if (kNoFineV17 || (!kForceFineV17 && H.cc_major != 9u) || !H.ready || !H.fn_dpx_fine_v17 || !H.use_dpx_fine) return false;
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    if ((flags2 & 2u) != 0u) return false; // blend_order uses bpeel or Vulkan peel
    if (((flags2 >> 8u) & 7u) != 0u) return false; // hdr_sel != 0
    if (((flags2 & ~0x0E000000u) >> 16u) != 0u && (flags2 & 65536u) == 0u) return false; // peel_out_hdr (non-nanite)
    bool direct_2d = (flags & 32768u) != 0u;
    bool pers_ws   = (flags2 & 4u) != 0u;
    if (!pers_ws && !direct_2d) return false;
    if ((stn_flags & 1u) != 0u && stencil_bda == 0) return false;
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 || vis_bda == 0 ||
        depth_bda == 0 || disp_cmds_bda == 0) return false;
    if (!direct_2d && active_tiles_bda == 0) return false;
    if (((flags2 & 65536u) != 0u || (stn_flags & 2u) != 0u) && active_tiles_bda == 0) return false;
    if (((flags & 8192u) != 0u || (flags2 & 4096u) != 0u) && tile_hiz_bda == 0) return false;
    if (tx == 0u || ty == 0u) return false;

    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda,
        &active_tiles_bda, &tile_hiz_bda, &disp_cmds_bda, &stencil_bda,
        &W, &H_px, &tx, &max_tris_per_tile, &flags, &ty, &min_db, &max_db,
        &flags2, &meta_idx, &stn_front_cfg, &stn_back_cfg, &stn_refs, &stn_flags
    };
    const int kFineMultEnv17 = sm_config().hopper_fine_cta_mult;
    const int kOvfMultEnv17 = (sm_config().hopper_ovf_cta_mult >= 1) ? sm_config().hopper_ovf_cta_mult : 1;
    const bool is_ovf_cont = (flags2 & 0x00080000u) != 0u;
    uint32_t mult = (kFineMultEnv17 >= 0) ? (uint32_t)kFineMultEnv17 : ((H.cc_major == 9u) ? 4u : 0u);
    uint32_t cap = is_ovf_cont
        ? std::max(1u, H.sm_count * (uint32_t)kOvfMultEnv17)
        : ((mult > 0u) ? std::max(launch_wgs, H.sm_count * mult) : std::max(1u, launch_wgs));
    uint32_t gx = pers_ws ? std::min<uint32_t>(cap, std::max<uint32_t>(1u, tx * ty)) : tx;
    uint32_t gy = pers_ws ? 1u : ty;
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_dpx_fine_v17,
                         gx, gy, 1, 256, 1, 1, 0, 23, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.dpx_fine_v17.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_fine_bpeel(SmCommandBuffer* scb,
                              uint64_t tris_bda,
                              uint64_t tile_counts_bda,
                              uint64_t tile_bins_bda,
                              uint64_t vis_bda,
                              uint64_t depth_bda,
                              uint64_t active_tiles_bda,
                              uint64_t disp_cmds_bda,
                              uint64_t stencil_bda,
                              uint32_t W, uint32_t H_px,
                              uint32_t tx, uint32_t ty,
                              uint32_t max_tris_per_tile,
                              uint32_t flags,
                              uint32_t flags2,
                              float min_db, float max_db,
                              uint32_t meta_idx,
                              uint32_t stn_front_cfg,
                              uint32_t stn_back_cfg,
                              uint32_t stn_refs,
                              uint32_t stn_flags,
                              uint32_t launch_wgs,
                              uint32_t active_base,
                              uint32_t in_hdr_idx) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    const bool kNoFineBpeel = sm_config().hopper_no_fine_bpeel;
    const bool kNoFineBpeelCont = sm_config().hopper_no_fine_bpeel_cont;
    if (kNoFineBpeel || !H.ready || !H.fn_dpx_fine_bpeel || !H.use_dpx_fine) return false;
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    uint32_t sp_k = ((flags2 >> 13u) & 7u) | (((flags2 >> 28u) & 1u) << 3u);
    if (sp_k < 2u || sp_k > 10u) return false;
    if (sp_k > 6u && (flags2 & 65536u) != 0u) return false;
    if ((flags2 & 0x00080000u) != 0u && (kNoFineBpeelCont || (flags2 & 65536u) != 0u)) return false; // Opt 21.1b: Hopper PTX cont rounds for non-Nanite bpeel!
    if (((flags2 >> 8u) & 7u) != 0u) return false; // hdr_sel != 0
    bool direct_2d = (flags & 32768u) != 0u;
    bool pers_ws   = (flags2 & 4u) != 0u;
    if (!pers_ws && !direct_2d) return false;
    if ((stn_flags & 1u) != 0u && stencil_bda == 0) return false;
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 || vis_bda == 0 || disp_cmds_bda == 0) return false;
    if (((flags & 8u) != 0u || (flags & 262144u) != 0u) && depth_bda == 0) return false;
    if (!direct_2d && active_tiles_bda == 0) return false;
    if (((flags2 & 65536u) != 0u || (stn_flags & 2u) != 0u) && active_tiles_bda == 0) return false;
    if (tx == 0u || ty == 0u) return false;

    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda,
        &active_tiles_bda, &disp_cmds_bda, &stencil_bda,
        &W, &H_px, &tx, &max_tris_per_tile, &flags, &ty, &min_db, &max_db,
        &flags2, &meta_idx, &stn_front_cfg, &stn_back_cfg, &stn_refs, &stn_flags,
        &active_base, &in_hdr_idx
    };
    const int kFineMultEnv17 = sm_config().hopper_fine_cta_mult;
    const int kOvfMultEnv17 = (sm_config().hopper_ovf_cta_mult >= 1) ? sm_config().hopper_ovf_cta_mult : 1;
    const bool is_ovf_cont = (flags2 & 0x00080000u) != 0u;
    uint32_t mult = (kFineMultEnv17 >= 0) ? (uint32_t)kFineMultEnv17 : ((H.cc_major == 9u) ? 4u : 0u);
    uint32_t cap = is_ovf_cont
        ? std::max(1u, H.sm_count * (uint32_t)kOvfMultEnv17)
        : ((mult > 0u) ? std::max(launch_wgs, H.sm_count * mult) : std::max(1u, launch_wgs));
    uint32_t gx = pers_ws ? std::min<uint32_t>(cap, std::max<uint32_t>(1u, tx * ty)) : tx;
    uint32_t gy = pers_ws ? 1u : ty;
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_dpx_fine_bpeel,
                         gx, gy, 1, 256, 1, 1, 0, 24, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.dpx_fine_bpeel.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_m5_bin_cls(SmCommandBuffer* scb,
                              uint64_t tris_bda,
                              uint64_t tile_counts_bda,
                              uint64_t tile_bins_bda,
                              uint64_t active_tiles_bda,
                              uint64_t disp_cmds_bda,
                              uint32_t tx, uint32_t ty,
                              uint32_t max_tris_per_tile,
                              uint32_t flags,
                              uint32_t flags2,
                              uint32_t ws_cursor,
                              uint32_t launch_wgs) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    const bool kNoM5ClsPtx = sm_config().hopper_no_m5_cls;
    if (kNoM5ClsPtx || !H.ready || !H.fn_m5_bin_cls || !H.use_dpx_fine) return false;
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 || active_tiles_bda == 0 || disp_cmds_bda == 0) return false;
    if (tx == 0u || ty == 0u) return false;
    const uint32_t gx = std::max(1u, std::min<uint32_t>(launch_wgs, tx * ty));
    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &active_tiles_bda, &disp_cmds_bda,
        &tx, &ty, &max_tris_per_tile, &flags, &flags2, &ws_cursor
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_m5_bin_cls,
                         gx, 1, 1, 256, 1, 1, 0, 11, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.m5_bin_cls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_clear_active_tiles(SmCommandBuffer* scb,
                                      uint64_t tile_counts_bda,
                                      uint64_t active_tiles_bda,
                                      uint64_t disp_cmds_bda,
                                      uint32_t meta_idx,
                                      uint32_t direct_2d,
                                      uint32_t num_tiles) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (!H.ready || !H.fn_clear_act || !H.use_dpx_fine) return false;
    if (tile_counts_bda == 0 || active_tiles_bda == 0 || disp_cmds_bda == 0 || num_tiles == 0u) return false;
    const uint32_t gx = std::max(1u, std::min<uint32_t>(H.sm_count * 4u, (num_tiles + 255u) / 256u));
    const void* params[] = {
        &tile_counts_bda, &active_tiles_bda, &disp_cmds_bda, &meta_idx, &direct_2d, &num_tiles
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_clear_act,
                         gx, 1, 1, 256, 1, 1, 0, 6, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.clear_act_tiles.fetch_add(1, std::memory_order_relaxed);
    return true;
}
