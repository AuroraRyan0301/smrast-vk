// smrast_hopper_stencil.cpp — Native NVIDIA Hopper (sm_90a) PTX 8.2 Stencil-Only Accelerators (v1.7)
//
// 1. hopper_small_stencil_only:
//    Single-Launch Zero-Bin / Zero-Barrier Small-Tri (<= 12 tris) Inline Stencil-Only Rasterizer
//    (eliminates Bin dispatch + Bin->Fine barrier + tile_bins/active_tiles HBM3 traffic for deferred light volumes,
//     with exact 7-plane Guard-Band Sutherland-Hodgman clipping in SMEM for camera-inside-volume w<=0 triangles,
//     8x4 warp-coherent 64-bit sub-tile bitmask s_sub[8][2] skipping HBM3 depth/stencil reads on empty sub-tiles,
//     and 0 bytes of .local stack!)
//
// 2. hopper_dpx_fine_stencil:
//    Dedicated sm_90a Mode-6 Stencil-Only Fine Rasterizer (BATCH=128, 8x4 s_sub[8][4], <= 48 regs, 0 B .local,
//    up to 4 CTAs/SM = 312 CTAs on H20) accelerating multi-triangle light-volume spheres & arbitrary stencil passes.

#include "smrast_internal.h"
#include "smrast_hopper_ptx.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace {

// ============================================================================
// PTX MODULE 1: hopper_small_stencil_only (sm_90a, PTX 8.2, 0 B .local)
// ============================================================================
static const char* kPtxSmallStencilOnly = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_small_stencil_only(
    .param .u64 p_clip_verts,
    .param .u64 p_depth,
    .param .u64 p_stencil,
    .param .u32 p_tri_count,
    .param .u32 p_vert_stride,
    .param .u32 p_width,
    .param .u32 p_height,
    .param .u32 p_tiles_x,
    .param .u32 p_tiles_y,
    .param .u32 p_flags,
    .param .u32 p_flags2,
    .param .f32 p_vp_x,
    .param .f32 p_vp_y,
    .param .f32 p_vp_w,
    .param .f32 p_vp_h,
    .param .f32 p_vp_mind,
    .param .f32 p_vp_maxd,
    .param .s32 p_sc_x0,
    .param .s32 p_sc_y0,
    .param .s32 p_sc_x1,
    .param .s32 p_sc_y1,
    .param .f32 p_min_db,
    .param .f32 p_max_db,
    .param .u32 p_stn_front_cfg,
    .param .u32 p_stn_back_cfg,
    .param .u32 p_stn_refs,
    .param .u32 p_stn_flags
)
{
    .shared .align 16 .b8 s_e0[1024];     // 64 * 16B: (ax, ay, dx, dy)
    .shared .align 16 .b8 s_e1[1024];     // 64 * 16B
    .shared .align 16 .b8 s_e2[1024];     // 64 * 16B
    .shared .align 16 .b8 s_zinv[1024];   // 64 * 16B: (z0, z1, z2, inv_area)
    .shared .align 16 .b8 s_bbox[1024];   // 64 * 16B: (minx, miny, maxx+1, maxy+1)
    .shared .align 4  .u32 s_tl_f[64];    // tl[0..2] | is_front[3] | (tk << 4)
    .shared .align 4  .u32 s_clip_q[16];  // tk of triangles requiring 7-plane clip
    .shared .align 4  .u32 s_clip_vi[48]; // i0,i1,i2 for clipped triangles
    .shared .align 16 .b8 s_poly_a[256];  // 16 * 16B Sutherland-Hodgman ping-pong A
    .shared .align 16 .b8 s_poly_b[256];  // 16 * 16B Sutherland-Hodgman ping-pong B
    .shared .align 4  .f32 s_dists[16];
    .shared .align 4  .u32 s_sub[16];     // 8 sub-tiles * 2 words (64-bit mask per warp!)
    .shared .align 4  .u32 s_out_cnt;
    .shared .align 4  .u32 s_clip_n;
    .shared .align 4  .u32 s_utx0;
    .shared .align 4  .u32 s_uty0;
    .shared .align 4  .u32 s_utx1;
    .shared .align 4  .u32 s_uty1;

    .reg .u64 %rd<16>;
    .reg .u32 %r<96>;
    .reg .s32 %rs<16>;
    .reg .f32 %f<80>;
    .reg .pred %p<28>;

    ld.param.u64 %rd1, [p_clip_verts];
    ld.param.u64 %rd2, [p_depth];
    ld.param.u64 %rd3, [p_stencil];
    ld.param.u32 %r1, [p_tri_count];
    ld.param.u32 %r2, [p_vert_stride];
    ld.param.u32 %r3, [p_width];
    ld.param.u32 %r4, [p_height];
    ld.param.u32 %r5, [p_tiles_x];
    ld.param.u32 %r6, [p_tiles_y];
    ld.param.u32 %r7, [p_flags];
    ld.param.u32 %r8, [p_flags2];

    ld.param.f32 %f1, [p_vp_x];
    ld.param.f32 %f2, [p_vp_y];
    ld.param.f32 %f3, [p_vp_w];
    ld.param.f32 %f4, [p_vp_h];
    ld.param.f32 %f5, [p_vp_mind];
    ld.param.f32 %f6, [p_vp_maxd];

    ld.param.s32 %rs1, [p_sc_x0];
    ld.param.s32 %rs2, [p_sc_y0];
    ld.param.s32 %rs3, [p_sc_x1];
    ld.param.s32 %rs4, [p_sc_y1];
    // Clamp scissor to [0..W, 0..H]
    max.s32 %rs1, %rs1, 0;
    max.s32 %rs2, %rs2, 0;
    mov.b32 %rs13, %r3; min.s32 %rs3, %rs3, %rs13;
    mov.b32 %rs14, %r4; min.s32 %rs4, %rs4, %rs14;
    setp.ge.s32 %p1, %rs1, %rs3;
    setp.ge.s32 %p2, %rs2, %rs4;
    or.pred %p1, %p1, %p2;
    @%p1 bra EXIT;
    sub.s32 %rs5, %rs3, 1; // scx1 - 1
    sub.s32 %rs6, %rs4, 1; // scy1 - 1

    mov.u32 %r10, %tid.x; // 0..255
    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra INIT_BAR;
        st.shared.u32 [s_out_cnt], 0;
        st.shared.u32 [s_clip_n], 0;
        st.shared.u32 [s_utx0], %r5;
        st.shared.u32 [s_uty0], %r6;
        st.shared.u32 [s_utx1], 0;
        st.shared.u32 [s_uty1], 0;
INIT_BAR:
    bar.sync 0;

    // Phase 1A: First tri_count threads assemble & fast-path setup triangles in parallel
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra PHASE1_CLIP_BAR;

    // Decode topology (bits 8..10 of flags), last_pv (flags2 bit0), prim_restart (flags2 bit1)
    bfe.u32 %r11, %r7, 8, 3;       // topo
    and.b32 %r12, %r8, 1;          // last_pv
    and.b32 %r13, %r8, 2;          // prim_restart
    setp.ne.u32 %p2, %r12, 0;      // is last_pv

    setp.eq.u32 %p3, %r11, 0;
    @!%p3 bra TOPO_NOT_LIST;
        mul.lo.u32 %r14, %r10, 3;
        add.u32 %r15, %r14, 1;
        add.u32 %r16, %r14, 2;
        selp.u32 %r20, %r16, %r14, %p2; // i0
        selp.u32 %r21, %r14, %r15, %p2; // i1
        selp.u32 %r22, %r15, %r16, %p2; // i2
        bra TOPO_DONE;

TOPO_NOT_LIST:
    setp.eq.u32 %p3, %r11, 1;
    @!%p3 bra TOPO_FAN;
        and.b32 %r17, %r10, 1; // parity
        setp.eq.u32 %p4, %r13, 0;
        setp.eq.u32 %p5, %r10, 0;
        or.pred %p4, %p4, %p5;
        @%p4 bra STRIP_PAR_OK;
            mov.u32 %r18, 0; // strip_start
            mov.u32 %r19, 1; // bk
STRIP_BK_LOOP:
            setp.gt.u32 %p4, %r19, %r10;
            @%p4 bra STRIP_BK_DONE;
            sub.u32 %r23, %r10, %r19;
            mul.lo.u32 %r24, %r23, %r2;
            mul.wide.u32 %rd4, %r24, 16;
            add.u64 %rd4, %rd1, %rd4;
            ld.global.nc.u32 %r25, [%rd4+12];
            setp.eq.u32 %p5, %r25, 0x7FC0DEAD;
            @%p5 add.u32 %r18, %r23, 1;
            @%p5 bra STRIP_BK_DONE;
            add.u32 %r19, %r19, 1;
            bra STRIP_BK_LOOP;
STRIP_BK_DONE:
            sub.u32 %r17, %r10, %r18;
            and.b32 %r17, %r17, 1;
STRIP_PAR_OK:
        add.u32 %r15, %r10, 1;
        add.u32 %r16, %r10, 2;
        setp.eq.u32 %p4, %r17, 0;
        @!%p4 bra STRIP_ODD;
            selp.u32 %r20, %r16, %r10, %p2;
            selp.u32 %r21, %r10, %r15, %p2;
            selp.u32 %r22, %r15, %r16, %p2;
            bra TOPO_DONE;
STRIP_ODD:
            selp.u32 %r20, %r16, %r10, %p2;
            selp.u32 %r21, %r15, %r16, %p2;
            selp.u32 %r22, %r10, %r15, %p2;
            bra TOPO_DONE;

TOPO_FAN:
    add.u32 %r15, %r10, 1;
    add.u32 %r16, %r10, 2;
    selp.u32 %r20, %r16, %r15, %p2;
    selp.u32 %r21, 0,    %r16, %p2;
    selp.u32 %r22, %r15, 0,    %p2;

TOPO_DONE:
    // Load clip positions c0, c1, c2 (v4.f32)
    mul.lo.u32 %r24, %r20, %r2; mul.wide.u32 %rd4, %r24, 16; add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd4];
    mul.lo.u32 %r24, %r21, %r2; mul.wide.u32 %rd5, %r24, 16; add.u64 %rd5, %rd1, %rd5;
    ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd5];
    mul.lo.u32 %r24, %r22, %r2; mul.wide.u32 %rd6, %r24, 16; add.u64 %rd6, %rd1, %rd6;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd6];

    // Check prim_restart sentinel 0x7FC0DEAD
    mov.b32 %r25, %f13; setp.eq.u32 %p3, %r25, 0x7FC0DEAD;
    mov.b32 %r26, %f17; setp.eq.u32 %p4, %r26, 0x7FC0DEAD; or.pred %p3, %p3, %p4;
    mov.b32 %r27, %f21; setp.eq.u32 %p4, %r27, 0x7FC0DEAD; or.pred %p3, %p3, %p4;
    @%p3 bra PHASE1_CLIP_BAR;

    // Reject NaN/Inf on any coord: (bits & 0x7F800000) == 0x7F800000
    mov.b32 %r28, %f10; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p3, %r28, 0x7F800000;
    mov.b32 %r28, %f11; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    mov.b32 %r28, %f12; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    mov.b32 %r28, %f13; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    mov.b32 %r28, %f14; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    mov.b32 %r28, %f15; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    mov.b32 %r28, %f16; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    mov.b32 %r28, %f17; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    mov.b32 %r28, %f18; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    mov.b32 %r28, %f19; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    mov.b32 %r28, %f20; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    mov.b32 %r28, %f21; and.b32 %r28, %r28, 0x7F800000; setp.eq.u32 %p4, %r28, 0x7F800000; or.pred %p3, %p3, %p4;
    @%p3 bra PHASE1_CLIP_BAR;

    // Homogeneous 4D frustum trivial-reject
    setp.le.f32 %p3, %f13, 0f3727C5AC; // <= 1e-5
    setp.le.f32 %p4, %f17, 0f3727C5AC; and.pred %p3, %p3, %p4;
    setp.le.f32 %p4, %f21, 0f3727C5AC; and.pred %p3, %p3, %p4;
    @%p3 bra PHASE1_CLIP_BAR;

    add.f32 %f22, %f10, %f13; add.f32 %f23, %f14, %f17; add.f32 %f24, %f18, %f21;
    setp.lt.f32 %p3, %f22, 0.0; setp.lt.f32 %p4, %f23, 0.0; and.pred %p3, %p3, %p4; setp.lt.f32 %p4, %f24, 0.0; and.pred %p3, %p3, %p4;
    @%p3 bra PHASE1_CLIP_BAR;
    sub.f32 %f22, %f13, %f10; sub.f32 %f23, %f17, %f14; sub.f32 %f24, %f21, %f18;
    setp.lt.f32 %p3, %f22, 0.0; setp.lt.f32 %p4, %f23, 0.0; and.pred %p3, %p3, %p4; setp.lt.f32 %p4, %f24, 0.0; and.pred %p3, %p3, %p4;
    @%p3 bra PHASE1_CLIP_BAR;
    add.f32 %f22, %f11, %f13; add.f32 %f23, %f15, %f17; add.f32 %f24, %f19, %f21;
    setp.lt.f32 %p3, %f22, 0.0; setp.lt.f32 %p4, %f23, 0.0; and.pred %p3, %p3, %p4; setp.lt.f32 %p4, %f24, 0.0; and.pred %p3, %p3, %p4;
    @%p3 bra PHASE1_CLIP_BAR;
    sub.f32 %f22, %f13, %f11; sub.f32 %f23, %f17, %f15; sub.f32 %f24, %f21, %f19;
    setp.lt.f32 %p3, %f22, 0.0; setp.lt.f32 %p4, %f23, 0.0; and.pred %p3, %p3, %p4; setp.lt.f32 %p4, %f24, 0.0; and.pred %p3, %p3, %p4;
    @%p3 bra PHASE1_CLIP_BAR;

    and.b32 %r29, %r7, 2048; // no_depth_clip
    setp.ne.u32 %p6, %r29, 0;
    @%p6 bra SKIP_Z_TRIV;
        setp.lt.f32 %p3, %f12, 0.0; setp.lt.f32 %p4, %f16, 0.0; and.pred %p3, %p3, %p4; setp.lt.f32 %p4, %f20, 0.0; and.pred %p3, %p3, %p4;
        @%p3 bra PHASE1_CLIP_BAR;
        setp.gt.f32 %p3, %f12, %f13; setp.gt.f32 %p4, %f16, %f17; and.pred %p3, %p3, %p4; setp.gt.f32 %p4, %f20, %f21; and.pred %p3, %p3, %p4;
        @%p3 bra PHASE1_CLIP_BAR;
SKIP_Z_TRIV:

    // Guard-band trivial-accept check: w > 1e-4, |x| <= 4w, |y| <= 4w, and (no_depth_clip || 0 <= z <= w)
    mul.f32 %f25, %f13, 4.0; abs.f32 %f26, %f10; abs.f32 %f27, %f11;
    setp.gt.f32 %p3, %f13, 0f38D1B717; // > 1e-4
    setp.le.f32 %p4, %f26, %f25; and.pred %p3, %p3, %p4;
    setp.le.f32 %p4, %f27, %f25; and.pred %p3, %p3, %p4;
    @!%p6 setp.ge.f32 %p4, %f12, 0.0;  @!%p6 and.pred %p3, %p3, %p4;
    @!%p6 setp.le.f32 %p4, %f12, %f13; @!%p6 and.pred %p3, %p3, %p4;

    mul.f32 %f25, %f17, 4.0; abs.f32 %f26, %f14; abs.f32 %f27, %f15;
    setp.gt.f32 %p4, %f17, 0f38D1B717; and.pred %p3, %p3, %p4;
    setp.le.f32 %p4, %f26, %f25; and.pred %p3, %p3, %p4;
    setp.le.f32 %p4, %f27, %f25; and.pred %p3, %p3, %p4;
    @!%p6 setp.ge.f32 %p4, %f16, 0.0;  @!%p6 and.pred %p3, %p3, %p4;
    @!%p6 setp.le.f32 %p4, %f16, %f17; @!%p6 and.pred %p3, %p3, %p4;

    mul.f32 %f25, %f21, 4.0; abs.f32 %f26, %f18; abs.f32 %f27, %f19;
    setp.gt.f32 %p4, %f21, 0f38D1B717; and.pred %p3, %p3, %p4;
    setp.le.f32 %p4, %f26, %f25; and.pred %p3, %p3, %p4;
    setp.le.f32 %p4, %f27, %f25; and.pred %p3, %p3, %p4;
    @!%p6 setp.ge.f32 %p4, %f20, 0.0;  @!%p6 and.pred %p3, %p3, %p4;
    @!%p6 setp.le.f32 %p4, %f20, %f21; @!%p6 and.pred %p3, %p3, %p4;

    @%p3 bra EMIT_FAST_TRI;
        // Enqueue into s_clip_q for exact 7-plane SMEM Sutherland-Hodgman clip!
        atom.shared.add.u32 %r30, [s_clip_n], 1;
        setp.ge.u32 %p4, %r30, 16;
        @%p4 bra PHASE1_CLIP_BAR;
        shl.b32 %r31, %r30, 2;
        mov.u32 %r32, s_clip_q; add.u32 %r32, %r32, %r31;
        st.shared.u32 [%r32], %r10;
        mul.lo.u32 %r33, %r30, 12;
        mov.u32 %r32, s_clip_vi; add.u32 %r32, %r32, %r33;
        st.shared.u32 [%r32+0], %r20;
        st.shared.u32 [%r32+4], %r21;
        st.shared.u32 [%r32+8], %r22;
        bra PHASE1_CLIP_BAR;

EMIT_FAST_TRI:
    // Setup single unclipped triangle (tk = %r10, c0 = f10..13, c1 = f14..17, c2 = f18..21)
    mov.u32 %r35, %r10; // tk_emit
    mov.u32 %r36, 0;    // return flag: 0 = go to PHASE1_CLIP_BAR, 1 = go to CLIP_FAN_CONT

DO_EMIT_TRI:
    // Check c.w > 1e-6
    setp.gt.f32 %p3, %f13, 0f358637BD;
    setp.gt.f32 %p4, %f17, 0f358637BD; and.pred %p3, %p3, %p4;
    setp.gt.f32 %p4, %f21, 0f358637BD; and.pred %p3, %p3, %p4;
    @!%p3 bra EMIT_DONE;

    // Project to 1/256-pixel snapped screen coords
    rcp.rn.f32 %f30, %f13; rcp.rn.f32 %f31, %f17; rcp.rn.f32 %f32, %f21;
    mul.f32 %f33, %f10, %f30; fma.rn.f32 %f33, %f33, 0.5, 0.5; fma.rn.f32 %f33, %f33, %f3, %f1; mul.f32 %f33, %f33, 256.0; cvt.rni.f32.f32 %f33, %f33; mul.f32 %f33, %f33, 0.00390625; // s0.x
    mul.f32 %f34, %f11, %f30; fma.rn.f32 %f34, %f34, 0.5, 0.5; fma.rn.f32 %f34, %f34, %f4, %f2; mul.f32 %f34, %f34, 256.0; cvt.rni.f32.f32 %f34, %f34; mul.f32 %f34, %f34, 0.00390625; // s0.y
    mul.f32 %f35, %f14, %f31; fma.rn.f32 %f35, %f35, 0.5, 0.5; fma.rn.f32 %f35, %f35, %f3, %f1; mul.f32 %f35, %f35, 256.0; cvt.rni.f32.f32 %f35, %f35; mul.f32 %f35, %f35, 0.00390625; // s1.x
    mul.f32 %f36, %f15, %f31; fma.rn.f32 %f36, %f36, 0.5, 0.5; fma.rn.f32 %f36, %f36, %f4, %f2; mul.f32 %f36, %f36, 256.0; cvt.rni.f32.f32 %f36, %f36; mul.f32 %f36, %f36, 0.00390625; // s1.y
    mul.f32 %f37, %f18, %f32; fma.rn.f32 %f37, %f37, 0.5, 0.5; fma.rn.f32 %f37, %f37, %f3, %f1; mul.f32 %f37, %f37, 256.0; cvt.rni.f32.f32 %f37, %f37; mul.f32 %f37, %f37, 0.00390625; // s2.x
    mul.f32 %f38, %f19, %f32; fma.rn.f32 %f38, %f38, 0.5, 0.5; fma.rn.f32 %f38, %f38, %f4, %f2; mul.f32 %f38, %f38, 256.0; cvt.rni.f32.f32 %f38, %f38; mul.f32 %f38, %f38, 0.00390625; // s2.y

    sub.f32 %f39, %f35, %f33; sub.f32 %f40, %f38, %f34;
    sub.f32 %f41, %f36, %f34; sub.f32 %f42, %f37, %f33;
    mul.rn.f32 %f43, %f41, %f42;
    neg.f32 %f45, %f43; fma.rn.f32 %f45, %f41, %f42, %f45;
    neg.f32 %f43, %f43;
    fma.rn.f32 %f44, %f39, %f40, %f43; sub.rn.f32 %f44, %f44, %f45; // exact Kahan 2-FMA area
    abs.f32 %f45, %f44;
    setp.ge.f32 %p3, %f45, 0f358637BD; // abs(area) >= 1e-6
    @!%p3 bra EMIT_DONE;

    and.b32 %r37, %r7, 4; // front_cw
    setp.ne.u32 %p4, %r37, 0;
    setp.gt.f32 %p5, %f44, 0.0;
    setp.lt.f32 %p7, %f44, 0.0;
    selp.u32 %r38, 1, 0, %p5;
    selp.u32 %r39, 1, 0, %p7;
    selp.u32 %r40, %r38, %r39, %p4; // is_front (0 or 1)

    and.b32 %r41, %r7, 1; // cull_back
    and.b32 %r42, %r7, 2; // cull_front
    setp.ne.u32 %p4, %r41, 0; setp.eq.u32 %p5, %r40, 0; and.pred %p4, %p4, %p5;
    setp.ne.u32 %p5, %r42, 0; setp.ne.u32 %p7, %r40, 0; and.pred %p5, %p5, %p7;
    or.pred %p4, %p4, %p5;
    @%p4 bra EMIT_DONE;

    sub.f32 %f46, %f6, %f5; // maxd - mind
    mul.f32 %f47, %f12, %f30; fma.rn.f32 %f47, %f47, %f46, %f5; // z0
    mul.f32 %f48, %f16, %f31; fma.rn.f32 %f48, %f48, %f46, %f5; // z1
    mul.f32 %f49, %f20, %f32; fma.rn.f32 %f49, %f49, %f46, %f5; // z2

    setp.lt.f32 %p4, %f44, 0.0;
    @!%p4 bra NO_SWAP_S12;
        mov.f32 %f50, %f35; mov.f32 %f35, %f37; mov.f32 %f37, %f50;
        mov.f32 %f50, %f36; mov.f32 %f36, %f38; mov.f32 %f38, %f50;
        mov.f32 %f50, %f48; mov.f32 %f48, %f49; mov.f32 %f49, %f50;
        neg.f32 %f44, %f44;
NO_SWAP_S12:

    // Screen bbox clamped to scissor
    min.f32 %f50, %f33, %f35; min.f32 %f50, %f50, %f37; max.f32 %f50, %f50, 0fC9742400; min.f32 %f50, %f50, 0f49742400;
    cvt.rmi.s32.f32 %rs7, %f50; max.s32 %rs7, %rs7, %rs1; // minx
    min.f32 %f50, %f34, %f36; min.f32 %f50, %f50, %f38; max.f32 %f50, %f50, 0fC9742400; min.f32 %f50, %f50, 0f49742400;
    cvt.rmi.s32.f32 %rs8, %f50; max.s32 %rs8, %rs8, %rs2; // miny
    max.f32 %f50, %f33, %f35; max.f32 %f50, %f50, %f37; max.f32 %f50, %f50, 0fC9742400; min.f32 %f50, %f50, 0f49742400;
    cvt.rpi.s32.f32 %rs9, %f50; min.s32 %rs9, %rs9, %rs5; // maxx
    max.f32 %f50, %f34, %f36; max.f32 %f50, %f50, %f38; max.f32 %f50, %f50, 0fC9742400; min.f32 %f50, %f50, 0f49742400;
    cvt.rpi.s32.f32 %rs10, %f50; min.s32 %rs10, %rs10, %rs6; // maxy
    setp.gt.s32 %p4, %rs7, %rs9;
    setp.gt.s32 %p5, %rs8, %rs10;
    or.pred %p4, %p4, %p5;
    @%p4 bra EMIT_DONE;

    // Reserve SMEM slot (< 64)
    atom.shared.add.u32 %r43, [s_out_cnt], 1;
    setp.ge.u32 %p4, %r43, 64;
    @%p4 bra EMIT_DONE;

    // Update union tile AABB
    mov.b32 %r44, %rs7;  shr.u32 %r44, %r44, 4; // tx0
    mov.b32 %r45, %rs8;  shr.u32 %r45, %r45, 4; // ty0
    mov.b32 %r46, %rs9;  shr.u32 %r46, %r46, 4; // tx1
    mov.b32 %r47, %rs10; shr.u32 %r47, %r47, 4; // ty1
    sub.u32 %r48, %r5, 1; min.u32 %r46, %r46, %r48;
    sub.u32 %r48, %r6, 1; min.u32 %r47, %r47, %r48;
    atom.shared.min.u32 %r48, [s_utx0], %r44;
    atom.shared.min.u32 %r48, [s_uty0], %r45;
    atom.shared.max.u32 %r48, [s_utx1], %r46;
    atom.shared.max.u32 %r48, [s_uty1], %r47;

    shl.b32 %r49, %r43, 4; // slot * 16

    // Canonical edge e0 = make_edge(s1, s2)
    setp.lt.f32 %p4, %f36, %f38;
    setp.eq.f32 %p5, %f36, %f38; setp.lt.f32 %p7, %f35, %f37; and.pred %p5, %p5, %p7; or.pred %p4, %p4, %p5;
    sub.f32 %f51, %f37, %f35; sub.f32 %f52, %f38, %f36; // s2 - s1
    sub.f32 %f53, %f35, %f37; sub.f32 %f54, %f36, %f38; // s1 - s2
    neg.f32 %f55, %f53; neg.f32 %f56, %f54;
    selp.f32 %f57, %f35, %f37, %p4;
    selp.f32 %f58, %f36, %f38, %p4;
    selp.f32 %f59, %f51, %f55, %p4;
    selp.f32 %f60, %f52, %f56, %p4;
    mov.u32 %r50, s_e0; add.u32 %r50, %r50, %r49;
    st.shared.v4.f32 [%r50], {%f57, %f58, %f59, %f60};
    // tl0 = is_top_left(s2 - s1)
    setp.lt.f32 %p4, %f52, 0.0; setp.eq.f32 %p5, %f52, 0.0; setp.gt.f32 %p7, %f51, 0.0; and.pred %p5, %p5, %p7; or.pred %p4, %p4, %p5;
    selp.u32 %r51, 1, 0, %p4;

    // Canonical edge e1 = make_edge(s2, s0)
    setp.lt.f32 %p4, %f38, %f34;
    setp.eq.f32 %p5, %f38, %f34; setp.lt.f32 %p7, %f37, %f33; and.pred %p5, %p5, %p7; or.pred %p4, %p4, %p5;
    sub.f32 %f51, %f33, %f37; sub.f32 %f52, %f34, %f38; // s0 - s2
    sub.f32 %f53, %f37, %f33; sub.f32 %f54, %f38, %f34; // s2 - s0
    neg.f32 %f55, %f53; neg.f32 %f56, %f54;
    selp.f32 %f57, %f37, %f33, %p4;
    selp.f32 %f58, %f38, %f34, %p4;
    selp.f32 %f59, %f51, %f55, %p4;
    selp.f32 %f60, %f52, %f56, %p4;
    mov.u32 %r50, s_e1; add.u32 %r50, %r50, %r49;
    st.shared.v4.f32 [%r50], {%f57, %f58, %f59, %f60};
    setp.lt.f32 %p4, %f52, 0.0; setp.eq.f32 %p5, %f52, 0.0; setp.gt.f32 %p7, %f51, 0.0; and.pred %p5, %p5, %p7; or.pred %p4, %p4, %p5;
    @%p4 or.b32 %r51, %r51, 2;

    // Canonical edge e2 = make_edge(s0, s1)
    setp.lt.f32 %p4, %f34, %f36;
    setp.eq.f32 %p5, %f34, %f36; setp.lt.f32 %p7, %f33, %f35; and.pred %p5, %p5, %p7; or.pred %p4, %p4, %p5;
    sub.f32 %f51, %f35, %f33; sub.f32 %f52, %f36, %f34; // s1 - s0
    sub.f32 %f53, %f33, %f35; sub.f32 %f54, %f34, %f36; // s0 - s1
    neg.f32 %f55, %f53; neg.f32 %f56, %f54;
    selp.f32 %f57, %f33, %f35, %p4;
    selp.f32 %f58, %f34, %f36, %p4;
    selp.f32 %f59, %f51, %f55, %p4;
    selp.f32 %f60, %f52, %f56, %p4;
    mov.u32 %r50, s_e2; add.u32 %r50, %r50, %r49;
    st.shared.v4.f32 [%r50], {%f57, %f58, %f59, %f60};
    setp.lt.f32 %p4, %f52, 0.0; setp.eq.f32 %p5, %f52, 0.0; setp.gt.f32 %p7, %f51, 0.0; and.pred %p5, %p5, %p7; or.pred %p4, %p4, %p5;
    @%p4 or.b32 %r51, %r51, 4;

    // s_zinv = (z0, z1, z2, inv_area)
    rcp.rn.f32 %f61, %f44;
    mov.u32 %r50, s_zinv; add.u32 %r50, %r50, %r49;
    st.shared.v4.f32 [%r50], {%f47, %f48, %f49, %f61};

    // s_bbox = (float(minx), float(miny), float(maxx+1), float(maxy+1))
    cvt.rn.f32.s32 %f57, %rs7;
    cvt.rn.f32.s32 %f58, %rs8;
    add.s32 %rs11, %rs9, 1;  cvt.rn.f32.s32 %f59, %rs11;
    add.s32 %rs12, %rs10, 1; cvt.rn.f32.s32 %f60, %rs12;
    mov.u32 %r50, s_bbox; add.u32 %r50, %r50, %r49;
    st.shared.v4.f32 [%r50], {%f57, %f58, %f59, %f60};

    // s_tl_f[slot] = tl_mask | (is_front << 3) | (tk << 4)
    shl.b32 %r52, %r40, 3; or.b32 %r51, %r51, %r52;
    shl.b32 %r52, %r35, 4; or.b32 %r51, %r51, %r52;
    shl.b32 %r53, %r43, 2;
    mov.u32 %r50, s_tl_f; add.u32 %r50, %r50, %r53;
    st.shared.u32 [%r50], %r51;

EMIT_DONE:
    setp.ne.u32 %p4, %r36, 0;
    @%p4 bra CLIP_FAN_CONT;

PHASE1_CLIP_BAR:
    bar.sync 0;

    // Phase 1B: Thread 0 runs exact 7-plane Guard-Band Sutherland-Hodgman clipper for any queued w<=0 / off-GB tris
    ld.shared.u32 %r60, [s_clip_n];
    setp.eq.u32 %p1, %r60, 0;
    @%p1 bra PHASE2_PREP;
    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra PHASE1B_END;

    min.u32 %r60, %r60, 16;
    mov.u32 %r61, 0; // ci = 0..clip_n-1
    and.b32 %r29, %r7, 2048;
    setp.ne.u32 %p6, %r29, 0; // no_depth_clip

CLIP_TRI_LOOP:
    setp.ge.u32 %p1, %r61, %r60;
    @%p1 bra PHASE1B_END;
    shl.b32 %r62, %r61, 2;
    mov.u32 %r63, s_clip_q; add.u32 %r63, %r63, %r62; ld.shared.u32 %r35, [%r63]; // tk_emit
    mul.lo.u32 %r62, %r61, 12;
    mov.u32 %r63, s_clip_vi; add.u32 %r63, %r63, %r62;
    ld.shared.u32 %r20, [%r63+0];
    ld.shared.u32 %r21, [%r63+4];
    ld.shared.u32 %r22, [%r63+8];

    // Load 3 verts into s_poly_a[0..2]
    mul.lo.u32 %r24, %r20, %r2; mul.wide.u32 %rd4, %r24, 16; add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd4];
    st.shared.v4.f32 [s_poly_a+0], {%f10, %f11, %f12, %f13};
    mul.lo.u32 %r24, %r21, %r2; mul.wide.u32 %rd4, %r24, 16; add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd4];
    st.shared.v4.f32 [s_poly_a+16], {%f10, %f11, %f12, %f13};
    mul.lo.u32 %r24, %r22, %r2; mul.wide.u32 %rd4, %r24, 16; add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd4];
    st.shared.v4.f32 [s_poly_a+32], {%f10, %f11, %f12, %f13};

    mov.u32 %r64, 3; // n_poly
    mov.u32 %r65, 0; // pl = 0..6
CLIP_PLANE_LOOP:
    setp.ge.u32 %p1, %r65, 7;
    setp.lt.u32 %p2, %r64, 3;
    or.pred %p1, %p1, %p2;
    @%p1 bra CLIP_PLANES_DONE;

    // Skip z planes (pl==1 || pl==2) when no_depth_clip
    @!%p6 bra CLIP_DO_PL;
    setp.eq.u32 %p1, %r65, 1;
    setp.eq.u32 %p2, %r65, 2;
    or.pred %p1, %p1, %p2;
    @%p1 bra CLIP_NEXT_PL;

CLIP_DO_PL:
    mov.u32 %r66, 1; // all_in
    mov.u32 %r67, 0; // any_in
    mov.u32 %r68, 0; // e = 0..n_poly-1
CLIP_DIST_LOOP:
    setp.ge.u32 %p1, %r68, %r64;
    @%p1 bra CLIP_DIST_DONE;
    shl.b32 %r69, %r68, 4;
    mov.u32 %r70, s_poly_a; add.u32 %r70, %r70, %r69;
    ld.shared.v4.f32 {%f62, %f63, %f64, %f65}, [%r70];
    setp.eq.u32 %p1, %r65, 0; @!%p1 bra CP_NOT0; sub.f32 %f66, %f65, 0f38D1B717; bra CP_D_OK;
CP_NOT0:
    setp.eq.u32 %p1, %r65, 1; @!%p1 bra CP_NOT1; mov.f32 %f66, %f64; bra CP_D_OK;
CP_NOT1:
    setp.eq.u32 %p1, %r65, 2; @!%p1 bra CP_NOT2; sub.f32 %f66, %f65, %f64; bra CP_D_OK;
CP_NOT2:
    setp.eq.u32 %p1, %r65, 3; @!%p1 bra CP_NOT3; fma.rn.f32 %f66, %f65, 4.0, %f62; bra CP_D_OK;
CP_NOT3:
    setp.eq.u32 %p1, %r65, 4; @!%p1 bra CP_NOT4; mul.f32 %f67, %f65, 4.0; sub.f32 %f66, %f67, %f62; bra CP_D_OK;
CP_NOT4:
    setp.eq.u32 %p1, %r65, 5; @!%p1 bra CP_NOT5; fma.rn.f32 %f66, %f65, 4.0, %f63; bra CP_D_OK;
CP_NOT5:
    mul.f32 %f67, %f65, 4.0; sub.f32 %f66, %f67, %f63;
CP_D_OK:
    shl.b32 %r69, %r68, 2;
    mov.u32 %r70, s_dists; add.u32 %r70, %r70, %r69;
    st.shared.f32 [%r70], %f66;
    setp.lt.f32 %p1, %f66, 0.0;
    @%p1  mov.u32 %r66, 0;
    @!%p1 mov.u32 %r67, 1;
    add.u32 %r68, %r68, 1;
    bra CLIP_DIST_LOOP;

CLIP_DIST_DONE:
    setp.ne.u32 %p1, %r66, 0; @%p1 bra CLIP_NEXT_PL;
    setp.eq.u32 %p1, %r67, 0; @%p1 mov.u32 %r64, 0; @%p1 bra CLIP_PLANES_DONE;

    mov.u32 %r71, 0; // n_out
    mov.u32 %r68, 0; // e
CLIP_EDGE_LOOP:
    setp.ge.u32 %p1, %r68, %r64;
    @%p1 bra CLIP_EDGE_DONE;
    add.u32 %r72, %r68, 1;
    setp.eq.u32 %p1, %r72, %r64; @%p1 mov.u32 %r72, 0; // ne

    shl.b32 %r69, %r68, 2; mov.u32 %r70, s_dists; add.u32 %r70, %r70, %r69; ld.shared.f32 %f66, [%r70]; // da
    shl.b32 %r69, %r72, 2; mov.u32 %r70, s_dists; add.u32 %r70, %r70, %r69; ld.shared.f32 %f67, [%r70]; // db
    setp.ge.f32 %p1, %f66, 0.0; // a_in
    setp.ge.f32 %p2, %f67, 0.0; // b_in

    shl.b32 %r69, %r68, 4; mov.u32 %r70, s_poly_a; add.u32 %r70, %r70, %r69;
    ld.shared.v4.f32 {%f62, %f63, %f64, %f65}, [%r70]; // pa

    @!%p1 bra CE_NOT_AIN;
    setp.ge.u32 %p3, %r71, 16; @%p3 bra CE_NOT_AIN;
        shl.b32 %r69, %r71, 4; mov.u32 %r70, s_poly_b; add.u32 %r70, %r70, %r69;
        st.shared.v4.f32 [%r70], {%f62, %f63, %f64, %f65};
        add.u32 %r71, %r71, 1;
CE_NOT_AIN:
    xor.pred %p3, %p1, %p2;
    @!%p3 bra CE_NEXT;
    setp.ge.u32 %p3, %r71, 16; @%p3 bra CE_NEXT;
        sub.f32 %f68, %f66, %f67; // denom = da - db
        abs.f32 %f69, %f68;
        setp.gt.f32 %p3, %f69, 0f2B8CBCCC; // > 1e-12
        div.rn.f32 %f70, %f66, %f68;
        max.f32 %f70, %f70, 0.0; min.f32 %f70, %f70, 1.0;
        selp.f32 %f70, %f70, 0.5, %p3; // t
        shl.b32 %r69, %r72, 4; mov.u32 %r70, s_poly_a; add.u32 %r70, %r70, %r69;
        ld.shared.v4.f32 {%f71, %f72, %f73, %f74}, [%r70]; // pb
        sub.f32 %f71, %f71, %f62; fma.rn.f32 %f71, %f71, %f70, %f62;
        sub.f32 %f72, %f72, %f63; fma.rn.f32 %f72, %f72, %f70, %f63;
        sub.f32 %f73, %f73, %f64; fma.rn.f32 %f73, %f73, %f70, %f64;
        sub.f32 %f74, %f74, %f65; fma.rn.f32 %f74, %f74, %f70, %f65;
        setp.eq.u32 %p3, %r65, 0; @%p3 max.f32 %f74, %f74, 0f38D1B717;
        setp.eq.u32 %p3, %r65, 1; @%p3 max.f32 %f73, %f73, 0.0;
        setp.eq.u32 %p3, %r65, 2; @%p3 max.f32 %f74, %f74, 0f38D1B717;
        setp.eq.u32 %p3, %r65, 2; @%p3 min.f32 %f73, %f73, %f74;
        shl.b32 %r69, %r71, 4; mov.u32 %r70, s_poly_b; add.u32 %r70, %r70, %r69;
        st.shared.v4.f32 [%r70], {%f71, %f72, %f73, %f74};
        add.u32 %r71, %r71, 1;
CE_NEXT:
    add.u32 %r68, %r68, 1;
    bra CLIP_EDGE_LOOP;

CLIP_EDGE_DONE:
    mov.u32 %r68, 0;
CLIP_COPY_LOOP:
    setp.ge.u32 %p1, %r68, %r71; @%p1 bra CLIP_COPY_DONE;
    shl.b32 %r69, %r68, 4;
    mov.u32 %r70, s_poly_b; add.u32 %r70, %r70, %r69; ld.shared.v4.f32 {%f62, %f63, %f64, %f65}, [%r70];
    mov.u32 %r70, s_poly_a; add.u32 %r70, %r70, %r69; st.shared.v4.f32 [%r70], {%f62, %f63, %f64, %f65};
    add.u32 %r68, %r68, 1;
    bra CLIP_COPY_LOOP;
CLIP_COPY_DONE:
    mov.u32 %r64, %r71;

CLIP_NEXT_PL:
    add.u32 %r65, %r65, 1;
    bra CLIP_PLANE_LOOP;

CLIP_PLANES_DONE:
    setp.lt.u32 %p1, %r64, 3;
    @%p1 bra CLIP_TRI_NEXT;
    mov.u32 %r73, 2; // fan k = 2..n_poly-1
CLIP_FAN_LOOP:
    setp.ge.u32 %p1, %r73, %r64;
    @%p1 bra CLIP_TRI_NEXT;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [s_poly_a+0];
    sub.u32 %r74, %r73, 1; shl.b32 %r74, %r74, 4; mov.u32 %r70, s_poly_a; add.u32 %r70, %r70, %r74;
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r70];
    shl.b32 %r74, %r73, 4; mov.u32 %r70, s_poly_a; add.u32 %r70, %r70, %r74;
    ld.shared.v4.f32 {%f18, %f19, %f20, %f21}, [%r70];
    mov.u32 %r36, 1;
    bra DO_EMIT_TRI;
CLIP_FAN_CONT:
    add.u32 %r73, %r73, 1;
    bra CLIP_FAN_LOOP;

CLIP_TRI_NEXT:
    add.u32 %r61, %r61, 1;
    bra CLIP_TRI_LOOP;

PHASE1B_END:
    bar.sync 0;

    // =========================================================================
    // PHASE 2: Grid-Stride Tile Rasterization across union AABB [utx0..utx1, uty0..uty1]
    //          with 8x4 Warp-Coherent 64-bit Sub-Tile Bitmask (0 HBM3 on empty sub-tiles!)
    // =========================================================================
PHASE2_PREP:
    ld.shared.u32 %r1, [s_out_cnt];
    min.u32 %r1, %r1, 64;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra EXIT;

    ld.shared.u32 %r11, [s_utx0];
    ld.shared.u32 %r12, [s_uty0];
    ld.shared.u32 %r13, [s_utx1];
    ld.shared.u32 %r14, [s_uty1];
    setp.gt.u32 %p1, %r11, %r13;
    setp.gt.u32 %p2, %r12, %r14;
    or.pred %p1, %p1, %p2;
    @%p1 bra EXIT;

    sub.u32 %r15, %r13, %r11; add.u32 %r15, %r15, 1; // bw
    sub.u32 %r16, %r14, %r12; add.u32 %r16, %r16, 1; // bh
    mul.lo.u32 %r17, %r15, %r16;                     // ntiles

    // Load stencil & depth params into registers once
    ld.param.f32 %f7, [p_min_db];
    ld.param.f32 %f8, [p_max_db];
    ld.param.u32 %r18, [p_stn_front_cfg];
    ld.param.u32 %r19, [p_stn_back_cfg];
    ld.param.u32 %r20, [p_stn_refs];
    ld.param.u32 %r21, [p_stn_flags];

    and.b32 %r22, %r7, 8;       setp.ne.u32 %p20, %r22, 0; // dtest
    bfe.u32 %r23, %r7, 4, 3;                               // dop
    and.b32 %r24, %r7, 262144;  setp.ne.u32 %p21, %r24, 0; // db_en
    and.b32 %r25, %r21, 4;      setp.ne.u32 %p22, %r25, 0; // stn_ow_last

    // 8x4 Warp-coherent sub-tile pixel mapping
    shr.u32 %r26, %r10, 5;      // sub (0..7)
    and.b32 %r27, %r10, 31;     // lane (0..31)
    and.b32 %r28, %r27, 7;
    and.b32 %r29, %r26, 1; shl.b32 %r29, %r29, 3; or.b32 %r28, %r28, %r29; // lx (0..15)
    shr.u32 %r29, %r27, 3;
    shr.u32 %r30, %r26, 1; shl.b32 %r30, %r30, 2; or.b32 %r29, %r29, %r30; // ly (0..15)

    mov.u32 %r31, %ctaid.x;     // tile work idx
    mov.u32 %r32, %nctaid.x;    // grid stride

TILE_LOOP:
    setp.ge.u32 %p1, %r31, %r17;
    @%p1 bra EXIT;

    div.u32 %r33, %r31, %r15;        // ty_off
    mul.lo.u32 %r34, %r33, %r15;
    sub.u32 %r34, %r31, %r34;        // tx_off
    add.u32 %r34, %r11, %r34;        // tile_x
    add.u32 %r33, %r12, %r33;        // tile_y
    shl.b32 %r35, %r34, 4;           // tx0_i
    shl.b32 %r36, %r33, 4;           // ty0_i

    // Clear 16 words of s_sub[8][2]
    setp.lt.u32 %p1, %r10, 16;
    @!%p1 bra SUB_CLR_BAR;
        shl.b32 %r37, %r10, 2;
        mov.u32 %r38, s_sub; add.u32 %r38, %r38, %r37;
        st.shared.u32 [%r38], 0;
SUB_CLR_BAR:
    bar.sync 0;

    // Build 8x4 sub-tile 64-bit bitmask in parallel (first out_cnt threads)
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra SUB_BLD_BAR;
        shl.b32 %r37, %r10, 4;
        mov.u32 %r38, s_bbox; add.u32 %r38, %r38, %r37;
        ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r38]; // minx, miny, maxx+1, maxy+1
        mov.b32 %rs13, %r35;
        mov.b32 %rs14, %r36;
        cvt.rzi.s32.f32 %rs7, %f10; sub.s32 %rs7, %rs7, %rs13; // ix0
        cvt.rzi.s32.f32 %rs9, %f12; sub.s32 %rs9, %rs9, 1; sub.s32 %rs9, %rs9, %rs13; // ix1
        cvt.rzi.s32.f32 %rs8, %f11; sub.s32 %rs8, %rs8, %rs14; // iy0
        cvt.rzi.s32.f32 %rs10, %f13; sub.s32 %rs10, %rs10, 1; sub.s32 %rs10, %rs10, %rs14; // iy1
        setp.gt.s32 %p2, %rs7, 15; setp.lt.s32 %p3, %rs9, 0; or.pred %p2, %p2, %p3;
        setp.gt.s32 %p3, %rs8, 15; or.pred %p2, %p2, %p3;
        setp.lt.s32 %p3, %rs10, 0; or.pred %p2, %p2, %p3;
        @%p2 bra SUB_BLD_BAR;
        max.s32 %rs7, %rs7, 0;   min.s32 %rs9, %rs9, 15;
        max.s32 %rs8, %rs8, 0;   min.s32 %rs10, %rs10, 15;
        mov.b32 %r40, %rs7;  shr.u32 %r40, %r40, 3;
        mov.b32 %r41, %rs9;  shr.u32 %r41, %r41, 3;  // rx0..rx1
        mov.b32 %r42, %rs8;  shr.u32 %r42, %r42, 2;
        mov.b32 %r43, %rs10; shr.u32 %r43, %r43, 2;  // ry0..ry1
        shr.u32 %r44, %r10, 5;                           // w_idx (0 or 1)
        and.b32 %r45, %r10, 31; mov.u32 %r46, 1; shl.b32 %r46, %r46, %r45; // bit
        mov.u32 %r47, %r42;
SUB_RY:
        setp.gt.u32 %p2, %r47, %r43; @%p2 bra SUB_BLD_BAR;
        mov.u32 %r48, %r40;
SUB_RX:
        setp.gt.u32 %p2, %r48, %r41; @%p2 bra SUB_RY_NEXT;
        shl.b32 %r49, %r47, 1; or.b32 %r49, %r49, %r48; // sub_id 0..7
        shl.b32 %r49, %r49, 1; or.b32 %r49, %r49, %r44; // *2 + w_idx
        shl.b32 %r49, %r49, 2;
        mov.u32 %r50, s_sub; add.u32 %r50, %r50, %r49;
        atom.shared.or.b32 %r51, [%r50], %r46;
        add.u32 %r48, %r48, 1;
        bra SUB_RX;
SUB_RY_NEXT:
        add.u32 %r47, %r47, 1;
        bra SUB_RY;
SUB_BLD_BAR:
    bar.sync 0;

    // Fetch warp's 64-bit mask (m0, m1) - skip ALL HBM3 reads if empty!
    shl.b32 %r37, %r26, 3; // sub * 8 bytes
    mov.u32 %r38, s_sub; add.u32 %r38, %r38, %r37;
    ld.shared.u32 %r40, [%r38+0];
    ld.shared.u32 %r41, [%r38+4];
    or.b32 %r42, %r40, %r41;
    setp.eq.u32 %p1, %r42, 0;
    @%p1 bra TILE_NEXT;

    // Pixel coords & bounds check
    add.u32 %r43, %r35, %r28; // px
    add.u32 %r44, %r36, %r29; // py
    setp.lt.u32 %p2, %r43, %r3;
    setp.lt.u32 %p3, %r44, %r4;
    and.pred %p2, %p2, %p3;
    @!%p2 bra TILE_NEXT;

    mul.lo.u32 %r45, %r44, %r3; add.u32 %r45, %r45, %r43; // pidx
    mul.wide.u32 %rd4, %r45, 4;

    // Depth & depth-bounds read (only when dtest || db_en)
    mov.f32 %f14, 0.0;
    or.pred %p3, %p20, %p21;
    @!%p3 bra SKIP_DEP_RD;
        add.u64 %rd5, %rd2, %rd4;
        ld.global.nc.f32 %f14, [%rd5]; // ref_d
        @!%p21 bra SKIP_DEP_RD;
        setp.lt.f32 %p4, %f14, %f7;
        setp.gt.f32 %p5, %f14, %f8;
        or.pred %p4, %p4, %p5;
        @%p4 bra TILE_NEXT;
SKIP_DEP_RD:

    add.u64 %rd6, %rd3, %rd4;
    ld.global.u32 %r46, [%rd6];
    and.b32 %r46, %r46, 0xFF; // orig_s
    mov.u32 %r47, %r46;       // cur_s

    mov.u32 %r48, 0;          // stn_has_hit
    mov.u32 %r49, 0;          // stn_best_tk
    mov.f32 %f15, 0.0;        // stn_best_d
    mov.u32 %r50, 1;          // stn_best_f

    cvt.rn.f32.u32 %f16, %r43; add.f32 %f16, %f16, 0.5; // fx
    cvt.rn.f32.u32 %f17, %r44; add.f32 %f17, %f17, 0.5; // fy

    mov.u32 %r51, 0; // ph = 0 or 1
PH_LOOP:
    setp.ge.u32 %p1, %r51, 2;
    @%p1 bra PH_DONE;
    setp.eq.u32 %p1, %r51, 0;
    selp.u32 %r52, %r40, %r41, %p1; // mask
    shl.b32 %r53, %r51, 5;          // k_base (0 or 32)

MASK_LOOP:
    setp.eq.u32 %p1, %r52, 0;
    @%p1 bra PH_NEXT;
    brev.b32 %r54, %r52;
    clz.b32 %r54, %r54;        // lsb
    sub.u32 %r55, %r52, 1;
    and.b32 %r52, %r52, %r55;  // mask &= mask - 1
    add.u32 %r56, %r53, %r54;  // k

    shl.b32 %r57, %r56, 4;
    mov.u32 %r58, s_bbox; add.u32 %r58, %r58, %r57;
    ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%r58];
    setp.lt.f32 %p1, %f16, %f20; setp.gt.f32 %p2, %f16, %f22; or.pred %p1, %p1, %p2;
    setp.lt.f32 %p2, %f17, %f21; or.pred %p1, %p1, %p2;
    setp.gt.f32 %p2, %f17, %f23; or.pred %p1, %p1, %p2;
    @%p1 bra MASK_LOOP;

    shl.b32 %r59, %r56, 2;
    mov.u32 %r58, s_tl_f; add.u32 %r58, %r58, %r59;
    ld.shared.u32 %r60, [%r58];

    // Edge 0 (exact Kahan 2-FMA)
    mov.u32 %r58, s_e0; add.u32 %r58, %r58, %r57;
    ld.shared.v4.f32 {%f24, %f25, %f26, %f27}, [%r58];
    sub.f32 %f28, %f17, %f25; sub.f32 %f29, %f16, %f24;
    mul.rn.f32 %f30, %f27, %f29; neg.f32 %f38, %f30; fma.rn.f32 %f38, %f27, %f29, %f38;
    neg.f32 %f30, %f30; fma.rn.f32 %f31, %f26, %f28, %f30; sub.rn.f32 %f31, %f31, %f38; // e0
    and.b32 %r61, %r60, 1;
    setp.ne.u32 %p1, %r61, 0;
    setp.lt.f32 %p2, %f31, 0.0;
    setp.le.f32 %p3, %f31, 0.0;
    selp.u32 %r62, 1, 0, %p2; selp.u32 %r63, 1, 0, %p3; selp.u32 %r62, %r62, %r63, %p1;
    setp.ne.u32 %p1, %r62, 0; @%p1 bra MASK_LOOP;

    // Edge 1 (exact Kahan 2-FMA)
    mov.u32 %r58, s_e1; add.u32 %r58, %r58, %r57;
    ld.shared.v4.f32 {%f24, %f25, %f26, %f27}, [%r58];
    sub.f32 %f28, %f17, %f25; sub.f32 %f29, %f16, %f24;
    mul.rn.f32 %f30, %f27, %f29; neg.f32 %f38, %f30; fma.rn.f32 %f38, %f27, %f29, %f38;
    neg.f32 %f30, %f30; fma.rn.f32 %f32, %f26, %f28, %f30; sub.rn.f32 %f32, %f32, %f38; // e1
    and.b32 %r61, %r60, 2;
    setp.ne.u32 %p1, %r61, 0;
    setp.lt.f32 %p2, %f32, 0.0;
    setp.le.f32 %p3, %f32, 0.0;
    selp.u32 %r62, 1, 0, %p2; selp.u32 %r63, 1, 0, %p3; selp.u32 %r62, %r62, %r63, %p1;
    setp.ne.u32 %p1, %r62, 0; @%p1 bra MASK_LOOP;

    // Edge 2 (exact Kahan 2-FMA)
    mov.u32 %r58, s_e2; add.u32 %r58, %r58, %r57;
    ld.shared.v4.f32 {%f24, %f25, %f26, %f27}, [%r58];
    sub.f32 %f28, %f17, %f25; sub.f32 %f29, %f16, %f24;
    mul.rn.f32 %f30, %f27, %f29; neg.f32 %f38, %f30; fma.rn.f32 %f38, %f27, %f29, %f38;
    neg.f32 %f30, %f30; fma.rn.f32 %f33, %f26, %f28, %f30; sub.rn.f32 %f33, %f33, %f38; // e2
    and.b32 %r61, %r60, 4;
    setp.ne.u32 %p1, %r61, 0;
    setp.lt.f32 %p2, %f33, 0.0;
    setp.le.f32 %p3, %f33, 0.0;
    selp.u32 %r62, 1, 0, %p2; selp.u32 %r63, 1, 0, %p3; selp.u32 %r62, %r62, %r63, %p1;
    setp.ne.u32 %p1, %r62, 0; @%p1 bra MASK_LOOP;

    // Canonical depth d = clamp(z0 + (z1-z0)*l1 + (z2-z0)*l2, 0.0, 1.0)
    mov.u32 %r58, s_zinv; add.u32 %r58, %r58, %r57;
    ld.shared.v4.f32 {%f24, %f25, %f26, %f27}, [%r58];
    mul.f32 %f34, %f31, %f27; // l0
    mul.f32 %f35, %f32, %f27; // l1
    sub.f32 %f36, 1.0, %f34; sub.f32 %f36, %f36, %f35; // l2
    sub.f32 %f25, %f25, %f24;
    sub.f32 %f26, %f26, %f24;
    fma.rn.f32 %f37, %f35, %f25, %f24;
    fma.rn.f32 %f37, %f36, %f26, %f37;
    max.f32 %f37, %f37, 0.0; min.f32 %f37, %f37, 1.0; // d
    setp.ge.f32 %p1, %f37, 0.0; setp.le.f32 %p2, %f37, 1.0; and.pred %p1, %p1, %p2;
    @!%p1 bra MASK_LOOP;

    and.b32 %r64, %r60, 8; // is_front (0 or 8)
    @!%p22 bra STN_COMM_APPLY;
        // stn_ow_last: keep highest tk
        shr.u32 %r65, %r60, 4; // tk
        setp.eq.u32 %p1, %r48, 0;
        setp.gt.u32 %p2, %r65, %r49;
        or.pred %p1, %p1, %p2;
        @!%p1 bra MASK_LOOP;
        mov.u32 %r48, 1;
        mov.u32 %r49, %r65;
        mov.f32 %f15, %f37;
        setp.ne.u32 %p1, %r64, 0; selp.u32 %r50, 1, 0, %p1;
        bra MASK_LOOP;

STN_COMM_APPLY:
    setp.ne.u32 %p1, %r64, 0;
    selp.u32 %r66, %r18, %r19, %p1; // scfg
    and.b32 %r67, %r20, 0xFF;
    bfe.u32 %r68, %r20, 8, 8;
    selp.u32 %r67, %r67, %r68, %p1; // sref
    bfe.u32 %r69, %r66, 16, 8;      // cmask
    bfe.u32 %r70, %r66, 24, 8;      // wmask
    and.b32 %r71, %r66, 7;          // sop_cmp
    and.b32 %r72, %r67, %r69;       // ref_m
    and.b32 %r73, %r47, %r69;       // old_m

    // sm_stn_cmp(sop_cmp, ref_m, old_m)
    mov.u32 %r74, 1;
    setp.eq.u32 %p1, %r71, 0; @%p1 mov.u32 %r74, 0;
    setp.eq.u32 %p1, %r71, 1; @!%p1 bra SC_N1; setp.lt.u32 %p2, %r72, %r73; selp.u32 %r74, 1, 0, %p2;
SC_N1:
    setp.eq.u32 %p1, %r71, 2; @!%p1 bra SC_N2; setp.eq.u32 %p2, %r72, %r73; selp.u32 %r74, 1, 0, %p2;
SC_N2:
    setp.eq.u32 %p1, %r71, 3; @!%p1 bra SC_N3; setp.le.u32 %p2, %r72, %r73; selp.u32 %r74, 1, 0, %p2;
SC_N3:
    setp.eq.u32 %p1, %r71, 4; @!%p1 bra SC_N4; setp.gt.u32 %p2, %r72, %r73; selp.u32 %r74, 1, 0, %p2;
SC_N4:
    setp.eq.u32 %p1, %r71, 5; @!%p1 bra SC_N5; setp.ne.u32 %p2, %r72, %r73; selp.u32 %r74, 1, 0, %p2;
SC_N5:
    setp.eq.u32 %p1, %r71, 6; @!%p1 bra SC_DONE; setp.ge.u32 %p2, %r72, %r73; selp.u32 %r74, 1, 0, %p2;
SC_DONE:

    // dpass = !dtest || depth_pass(d, ref_d, dop)
    mov.u32 %r75, 1;
    @!%p20 bra DP_DONE;
    setp.eq.u32 %p1, %r23, 0; @%p1 mov.u32 %r75, 0;
    setp.eq.u32 %p1, %r23, 1; @!%p1 bra DP_N1; setp.lt.f32 %p2, %f37, %f14; selp.u32 %r75, 1, 0, %p2; bra DP_DONE;
DP_N1:
    setp.eq.u32 %p1, %r23, 4; @!%p1 bra DP_N4; setp.gt.f32 %p2, %f37, %f14; selp.u32 %r75, 1, 0, %p2; bra DP_DONE;
DP_N4:
    setp.eq.u32 %p1, %r23, 5; @!%p1 bra DP_N5; setp.neu.f32 %p2, %f37, %f14; selp.u32 %r75, 1, 0, %p2; bra DP_DONE;
DP_N5:
    setp.eq.u32 %p1, %r23, 7; @%p1 bra DP_DONE;
    setp.eq.u32 %p1, %r23, 2; @!%p1 bra DP_N2; setp.eq.f32 %p2, %f37, %f14; selp.u32 %r75, 1, 0, %p2; bra DP_DONE;
DP_N2:
    setp.eq.u32 %p1, %r23, 3; @!%p1 bra DP_N3; setp.le.f32 %p2, %f37, %f14; selp.u32 %r75, 1, 0, %p2; bra DP_DONE;
DP_N3:
    setp.ge.f32 %p2, %f37, %f14; selp.u32 %r75, 1, 0, %p2;
DP_DONE:

    // Select sop: !spass -> fail[3..5], dpass -> pass[6..8], else -> dfail[9..11]
    setp.eq.u32 %p1, %r74, 0;
    setp.ne.u32 %p2, %r75, 0;
    bfe.u32 %r76, %r66, 3, 3;
    bfe.u32 %r77, %r66, 6, 3;
    bfe.u32 %r78, %r66, 9, 3;
    selp.u32 %r77, %r77, %r78, %p2;
    selp.u32 %r79, %r76, %r77, %p1; // sop

    setp.eq.u32 %p1, %r70, 0;
    setp.eq.u32 %p2, %r79, 0;
    or.pred %p1, %p1, %p2;
    @%p1 bra MASK_LOOP;

    // sm_stn_apply(sop, cur_s, sref)
    mov.u32 %r80, %r47;
    setp.eq.u32 %p1, %r79, 1; @%p1 mov.u32 %r80, 0;
    setp.eq.u32 %p1, %r79, 2; @%p1 mov.u32 %r80, %r67;
    setp.eq.u32 %p1, %r79, 3; @!%p1 bra SA_N3; add.u32 %r80, %r47, 1; min.u32 %r80, %r80, 255;
SA_N3:
    setp.eq.u32 %p1, %r79, 4; @!%p1 bra SA_N4; setp.gt.u32 %p2, %r47, 0; sub.u32 %r81, %r47, 1; selp.u32 %r80, %r81, 0, %p2;
SA_N4:
    setp.eq.u32 %p1, %r79, 5; @!%p1 bra SA_N5; not.b32 %r80, %r47; and.b32 %r80, %r80, 0xFF;
SA_N5:
    setp.eq.u32 %p1, %r79, 6; @!%p1 bra SA_N6; add.u32 %r80, %r47, 1; and.b32 %r80, %r80, 0xFF;
SA_N6:
    setp.eq.u32 %p1, %r79, 7; @!%p1 bra SA_DONE; sub.u32 %r80, %r47, 1; and.b32 %r80, %r80, 0xFF;
SA_DONE:
    not.b32 %r81, %r70; and.b32 %r81, %r81, 0xFF;
    and.b32 %r47, %r47, %r81;
    and.b32 %r80, %r80, %r70;
    or.b32 %r47, %r47, %r80;
    bra MASK_LOOP;

PH_NEXT:
    add.u32 %r51, %r51, 1;
    bra PH_LOOP;

PH_DONE:
    @!%p22 bra WRITE_STN;
    setp.eq.u32 %p1, %r48, 0;
    @%p1 bra WRITE_STN;
        setp.ne.u32 %p1, %r50, 0;
        selp.u32 %r66, %r18, %r19, %p1; // scfg
        and.b32 %r67, %r20, 0xFF;
        bfe.u32 %r68, %r20, 8, 8;
        selp.u32 %r67, %r67, %r68, %p1; // sref
        bfe.u32 %r70, %r66, 24, 8;      // wmask
        mov.u32 %r75, 1;
        @!%p20 bra OWD_DONE;
        setp.eq.u32 %p1, %r23, 0; @%p1 mov.u32 %r75, 0;
        setp.eq.u32 %p1, %r23, 1; @!%p1 bra OWD_N1; setp.lt.f32 %p2, %f15, %f14; selp.u32 %r75, 1, 0, %p2; bra OWD_DONE;
OWD_N1:
        setp.eq.u32 %p1, %r23, 4; @!%p1 bra OWD_N4; setp.gt.f32 %p2, %f15, %f14; selp.u32 %r75, 1, 0, %p2; bra OWD_DONE;
OWD_N4:
        setp.eq.u32 %p1, %r23, 5; @!%p1 bra OWD_N5; setp.neu.f32 %p2, %f15, %f14; selp.u32 %r75, 1, 0, %p2; bra OWD_DONE;
OWD_N5:
        setp.eq.u32 %p1, %r23, 7; @%p1 bra OWD_DONE;
        setp.eq.u32 %p1, %r23, 2; @!%p1 bra OWD_N2; setp.eq.f32 %p2, %f15, %f14; selp.u32 %r75, 1, 0, %p2; bra OWD_DONE;
OWD_N2:
        setp.eq.u32 %p1, %r23, 3; @!%p1 bra OWD_N3; setp.le.f32 %p2, %f15, %f14; selp.u32 %r75, 1, 0, %p2; bra OWD_DONE;
OWD_N3:
        setp.ge.f32 %p2, %f15, %f14; selp.u32 %r75, 1, 0, %p2;
OWD_DONE:
        setp.ne.u32 %p2, %r75, 0;
        bfe.u32 %r77, %r66, 6, 3;
        bfe.u32 %r78, %r66, 9, 3;
        selp.u32 %r79, %r77, %r78, %p2;
        setp.eq.u32 %p1, %r70, 0; setp.eq.u32 %p2, %r79, 0; or.pred %p1, %p1, %p2;
        @%p1 bra WRITE_STN;
        mov.u32 %r80, %r47;
        setp.eq.u32 %p1, %r79, 1; @%p1 mov.u32 %r80, 0;
        setp.eq.u32 %p1, %r79, 2; @%p1 mov.u32 %r80, %r67;
        setp.eq.u32 %p1, %r79, 3; @!%p1 bra OWSA_N3; add.u32 %r80, %r47, 1; min.u32 %r80, %r80, 255;
OWSA_N3:
        setp.eq.u32 %p1, %r79, 4; @!%p1 bra OWSA_N4; setp.gt.u32 %p2, %r47, 0; sub.u32 %r81, %r47, 1; selp.u32 %r80, %r81, 0, %p2;
OWSA_N4:
        setp.eq.u32 %p1, %r79, 5; @!%p1 bra OWSA_N5; not.b32 %r80, %r47; and.b32 %r80, %r80, 0xFF;
OWSA_N5:
        setp.eq.u32 %p1, %r79, 6; @!%p1 bra OWSA_N6; add.u32 %r80, %r47, 1; and.b32 %r80, %r80, 0xFF;
OWSA_N6:
        setp.eq.u32 %p1, %r79, 7; @!%p1 bra OWSA_DONE; sub.u32 %r80, %r47, 1; and.b32 %r80, %r80, 0xFF;
OWSA_DONE:
        not.b32 %r81, %r70; and.b32 %r81, %r81, 0xFF;
        and.b32 %r47, %r47, %r81;
        and.b32 %r80, %r80, %r70;
        or.b32 %r47, %r47, %r80;

WRITE_STN:
    setp.eq.u32 %p1, %r47, %r46;
    @%p1 bra TILE_NEXT;
    st.global.u32 [%rd6], %r47;

TILE_NEXT:
    bar.sync 0;
    add.u32 %r31, %r31, %r32;
    bra TILE_LOOP;

EXIT:
    ret;
}
)PTX";

// ============================================================================
// PTX MODULE 2: hopper_dpx_fine_stencil (sm_90a, PTX 8.2, 0 B .local)
//   Dedicated Mode-6 Stencil-Only Fine Rasterizer (BATCH=128, 8x4 s_sub[8][4],
//   <= 48 regs, 4 CTAs/SM = 312 CTAs on H20, zero VisBuf/HiZ/Nanite overhead!)
// ============================================================================
static const char* kPtxDpxFineStencil = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_dpx_fine_stencil(
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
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
    .param .u32 p_stn_front_cfg,
    .param .u32 p_stn_back_cfg,
    .param .u32 p_stn_refs,
    .param .u32 p_stn_flags
)
{
    .shared .align 16 .b8 s_e0[2048];     // 128 * 16B
    .shared .align 16 .b8 s_e1[2048];     // 128 * 16B
    .shared .align 16 .b8 s_e2[2048];     // 128 * 16B
    .shared .align 16 .b8 s_zinv[2048];   // 128 * 16B
    .shared .align 4  .u32 s_tid_tl[128]; // tid[0..27] | is_front[28] | tl_mask[29..31]
    .shared .align 4  .u32 s_mb[128];     // cx0:4 | cx1:4 | cy0:4 | cy1:4 (local tile bbox!)
    .shared .align 4  .u32 s_sub[32];     // 8 sub-tiles * 4 words (128-bit mask per warp!)
    .shared .align 4  .u32 s_valid_cnt;
    .shared .align 4  .u32 s_work_idx;

    .reg .u64 %rd<16>;
    .reg .u32 %r<88>;
    .reg .s32 %rs<12>;
    .reg .f32 %f<48>;
    .reg .pred %p<24>;

    ld.param.u64 %rd1, [p_tris];
    ld.param.u64 %rd2, [p_tile_counts];
    ld.param.u64 %rd3, [p_tile_bins];
    ld.param.u64 %rd4, [p_depth];
    ld.param.u64 %rd5, [p_active_tiles];
    ld.param.u64 %rd6, [p_disp_cmds];
    ld.param.u64 %rd7, [p_stencil];

    ld.param.u32 %r1, [p_width];
    ld.param.u32 %r2, [p_height];
    ld.param.u32 %r3, [p_tiles_x];
    ld.param.u32 %r4, [p_max_tris];
    ld.param.u32 %r5, [p_flags];
    ld.param.u32 %r6, [p_tiles_y];
    ld.param.f32 %f1, [p_min_db];
    ld.param.f32 %f2, [p_max_db];
    ld.param.u32 %r7, [p_flags2];
    ld.param.u32 %r8, [p_meta_idx];
    ld.param.u32 %r9, [p_stn_front_cfg];
    ld.param.u32 %r10, [p_stn_back_cfg];
    ld.param.u32 %r11, [p_stn_refs];
    ld.param.u32 %r12, [p_stn_flags];

    mov.u32 %r13, %tid.x;             // lid (0..255)
    shr.u32 %r14, %r13, 5;            // sub (0..7)
    and.b32 %r15, %r13, 31;           // lane (0..31)
    and.b32 %r16, %r15, 7;
    and.b32 %r17, %r14, 1; shl.b32 %r17, %r17, 3; or.b32 %r16, %r16, %r17; // lx (0..15)
    shr.u32 %r17, %r15, 3;
    shr.u32 %r18, %r14, 1; shl.b32 %r18, %r18, 2; or.b32 %r17, %r17, %r18; // ly (0..15)

    and.b32 %r19, %r5, 8;       setp.ne.u32 %p15, %r19, 0; // dtest
    bfe.u32 %r20, %r5, 4, 3;                               // dop
    and.b32 %r19, %r5, 32768;   setp.ne.u32 %p16, %r19, 0; // direct_2d
    and.b32 %r19, %r5, 65536;   setp.ne.u32 %p17, %r19, 0; // small_tri_direct
    and.b32 %r19, %r5, 262144;  setp.ne.u32 %p18, %r19, 0; // db_en
    and.b32 %r19, %r7, 4;       setp.ne.u32 %p19, %r19, 0; // persistent_ws
    and.b32 %r19, %r12, 4;      setp.ne.u32 %p20, %r19, 0; // stn_ow_last

    // Resolve work-stealing cursor offset if persistent_ws
    bfe.u32 %r21, %r7, 3, 5;
    add.u32 %r21, %r21, 4224; // SM_DC_WS_BASE + off
    mul.wide.u32 %rd8, %r21, 4;
    add.u64 %rd8, %rd6, %rd8; // &disp_cmds[ws_cur]

    // Active tile count (disp_cmds[8])
    ld.global.nc.u32 %r22, [%rd6+32]; // n_act
    mul.lo.u32 %r23, %r3, %r6;        // num_tiles
    min.u32 %r22, %r22, %r23;
    @%p16 mov.u32 %r22, %r23;

    @%p19 bra WS_LOOP;
        // Non-persistent: 1 tile per CTA
        @!%p16 bra NP_ACT;
            mov.u32 %r24, %ctaid.x; // tile_x
            mov.u32 %r25, %ctaid.y; // tile_y
            mul.lo.u32 %r26, %r25, %r3; add.u32 %r26, %r26, %r24; // tile_id
            bra RUN_ONE_TILE;
NP_ACT:
        mov.u32 %r27, %ctaid.x;
        setp.ge.u32 %p1, %r27, %r22; @%p1 bra EXIT;
        mul.wide.u32 %rd9, %r27, 4; add.u64 %rd9, %rd5, %rd9;
        ld.global.nc.u32 %r26, [%rd9];
        div.u32 %r25, %r26, %r3;
        mul.lo.u32 %r24, %r25, %r3; sub.u32 %r24, %r26, %r24;
        bra RUN_ONE_TILE;

WS_LOOP:
    setp.eq.u32 %p1, %r22, 0;
    @%p1 bra EXIT;
    setp.ne.u32 %p1, %r13, 0;
    @%p1 bra WS_BAR;
        atom.global.add.u32 %r27, [%rd8], 1;
        st.shared.u32 [s_work_idx], %r27;
WS_BAR:
    bar.sync 0;
    ld.shared.u32 %r27, [s_work_idx];
    setp.ge.u32 %p1, %r27, %r22;
    @%p1 bra EXIT;
    mul.wide.u32 %rd9, %r27, 4; add.u64 %rd9, %rd5, %rd9;
    @!%p16 ld.global.nc.u32 %r26, [%rd9]; // tile_id
    @%p16  mov.u32 %r26, %r27;
    setp.ge.u32 %p1, %r26, %r23;
    @%p1 bra TILE_END;
    div.u32 %r25, %r26, %r3;       // tile_y
    mul.lo.u32 %r24, %r25, %r3; sub.u32 %r24, %r26, %r24; // tile_x

RUN_ONE_TILE:
    // flag_idx = meta_idx + 8 + tile_id
    add.u32 %r28, %r8, 8; add.u32 %r28, %r28, %r26;

    // Fetch total tris for this tile
    @!%p17 bra LOAD_BIN_CNT;
        add.u32 %r29, %r8, 5; mul.wide.u32 %rd9, %r29, 4; add.u64 %rd9, %rd2, %rd9;
        ld.global.nc.u32 %r30, [%rd9];
        min.u32 %r30, %r30, 128;
        bra GOT_TOTAL;
LOAD_BIN_CNT:
        mul.wide.u32 %rd9, %r26, 4; add.u64 %rd9, %rd2, %rd9;
        ld.global.u32 %r30, [%rd9];
        min.u32 %r30, %r30, %r4;
GOT_TOTAL:
    setp.ne.u32 %p1, %r30, 0;
    @%p1 bra HAS_TRIS;
        @%p17 bra TILE_END;
        @%p16 bra TILE_END;
        setp.ne.u32 %p1, %r13, 0; @%p1 bra TILE_END;
        mul.wide.u32 %rd9, %r28, 4; add.u64 %rd9, %rd2, %rd9;
        st.global.u32 [%rd9], 0;
        bra TILE_END;

HAS_TRIS:
    shl.b32 %r31, %r24, 4; // tx0_i
    shl.b32 %r32, %r25, 4; // ty0_i
    add.u32 %r33, %r31, %r16; // px
    add.u32 %r34, %r32, %r17; // py
    setp.lt.u32 %p1, %r33, %r1;
    setp.lt.u32 %p2, %r34, %r2;
    and.pred %p21, %p1, %p2; // in_bounds
    mul.lo.u32 %r35, %r34, %r1; add.u32 %r35, %r35, %r33; // pidx
    @!%p21 mov.u32 %r35, 0;
    mul.wide.u32 %rd10, %r35, 4;

    mov.f32 %f3, 0.0; // ref_d
    setp.ne.u32 %p22, %r30, 0; // px_active (initialized true, narrowed below)
    and.pred %p22, %p22, %p21;
    or.pred %p1, %p15, %p18;
    and.pred %p1, %p1, %p21;
    @!%p1 bra SKIP_DLOAD;
        add.u64 %rd11, %rd4, %rd10;
        ld.global.nc.f32 %f3, [%rd11];
        @!%p18 bra SKIP_DLOAD;
        setp.ge.f32 %p2, %f3, %f1; setp.le.f32 %p3, %f3, %f2;
        and.pred %p2, %p2, %p3;
        and.pred %p22, %p22, %p2;
SKIP_DLOAD:

    mov.u32 %r36, 0; // orig_s
    @!%p22 bra SKIP_SLOAD;
        add.u64 %rd11, %rd7, %rd10;
        ld.global.u32 %r36, [%rd11];
        and.b32 %r36, %r36, 0xFF;
SKIP_SLOAD:
    mov.u32 %r37, %r36; // cur_s
    mov.u32 %r38, 0;    // stn_has_hit
    mov.u32 %r39, 0;    // stn_best_tid
    mov.f32 %f4, 0.0;   // stn_best_d
    mov.u32 %r40, 1;    // stn_best_f

    cvt.rn.f32.u32 %f5, %r33; add.f32 %f5, %f5, 0.5; // fx
    cvt.rn.f32.u32 %f6, %r34; add.f32 %f6, %f6, 0.5; // fy

    // tile_bins base for this tile (0 for small_tri_direct, tile_id * max_tris otherwise)
    mul.wide.u32 %rd12, %r26, %r4;
    shl.b64 %rd12, %rd12, 2;
    @%p17 mov.u64 %rd12, 0;
    add.u64 %rd12, %rd3, %rd12;

    // Batch loop: 128 tris per batch
    add.u32 %r41, %r30, 127; shr.u32 %r41, %r41, 7; // n_batches
    mov.u32 %r42, 0; // bi = 0..n_batches-1

BATCH_LOOP:
    setp.ge.u32 %p1, %r42, %r41;
    @%p1 bra BATCHES_DONE;

    // Clear s_valid_cnt and 32 words of s_sub[8][4]
    setp.eq.u32 %p1, %r13, 0;
    @%p1 st.shared.u32 [s_valid_cnt], 0;
    setp.lt.u32 %p1, %r13, 32;
    @!%p1 bra CLR_SUB_BAR;
        shl.b32 %r43, %r13, 2;
        mov.u32 %r44, s_sub; add.u32 %r44, %r44, %r43;
        st.shared.u32 [%r44], 0;
CLR_SUB_BAR:
    bar.sync 0;

    // Cooperative load up to 128 triangles (first 128 threads)
    shl.b32 %r43, %r42, 7; // b_start
    add.u32 %r44, %r43, %r13;
    setp.lt.u32 %p1, %r13, 128;
    setp.lt.u32 %p2, %r44, %r30;
    and.pred %p1, %p1, %p2;
    @!%p1 bra LOAD_BAR;

    mul.wide.u32 %rd13, %r44, 4; add.u64 %rd13, %rd12, %rd13;
    ld.global.nc.u32 %r45, [%rd13]; // tid

    // Load TriSetup (80 bytes = 5 x 16B)
    mul.wide.u32 %rd14, %r45, 80; add.u64 %rd14, %rd1, %rd14;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd14+0];  // v0 (s0x, s0y, z0, iw0)
    ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd14+16]; // v1 (s1x, s1y, z1, iw1)
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd14+32]; // v2 (s2x, s2y, z2, iw2)
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd14+48]; // area (inv_a, minx, miny, maxx)
    ld.global.nc.u32 %r46, [%rd14+76];                        // idx.w (maxy | ... | is_front[31])

    and.b32 %r47, %r46, 0xFFFF; // maxy_u
    mov.b32 %rs5, %r31;
    mov.b32 %rs6, %r32;
    mov.b32 %rs7, %r47;
    cvt.rzi.s32.f32 %rs1, %f23; sub.s32 %rs1, %rs1, %rs5; // ix0
    cvt.rzi.s32.f32 %rs2, %f25; sub.s32 %rs2, %rs2, %rs5; // ix1
    cvt.rzi.s32.f32 %rs3, %f24; sub.s32 %rs3, %rs3, %rs6; // iy0
    sub.s32 %rs4, %rs7, %rs6;                             // iy1

    setp.gt.s32 %p2, %rs1, 15; setp.lt.s32 %p3, %rs2, 0; or.pred %p2, %p2, %p3;
    setp.gt.s32 %p3, %rs3, 15; or.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %rs4, 0;  or.pred %p2, %p2, %p3;
    @%p2 bra LOAD_BAR;

    atom.shared.add.u32 %r48, [s_valid_cnt], 1; // slot
    shl.b32 %r49, %r48, 4;                      // slot * 16

    // Canonical edge e0 = make_edge(s1, s2)
    setp.lt.f32 %p2, %f15, %f19;
    setp.eq.f32 %p3, %f15, %f19; setp.lt.f32 %p4, %f14, %f18; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    sub.f32 %f26, %f18, %f14; sub.f32 %f27, %f19, %f15; // s2 - s1
    sub.f32 %f28, %f14, %f18; sub.f32 %f29, %f15, %f19; // s1 - s2
    neg.f32 %f30, %f28; neg.f32 %f31, %f29;
    selp.f32 %f32, %f14, %f18, %p2; selp.f32 %f33, %f15, %f19, %p2;
    selp.f32 %f34, %f26, %f30, %p2; selp.f32 %f35, %f27, %f31, %p2;
    mov.u32 %r50, s_e0; add.u32 %r50, %r50, %r49;
    st.shared.v4.f32 [%r50], {%f32, %f33, %f34, %f35};
    setp.lt.f32 %p2, %f27, 0.0; setp.eq.f32 %p3, %f27, 0.0; setp.gt.f32 %p4, %f26, 0.0; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.u32 %r51, 1, 0, %p2;

    // Canonical edge e1 = make_edge(s2, s0)
    setp.lt.f32 %p2, %f19, %f11;
    setp.eq.f32 %p3, %f19, %f11; setp.lt.f32 %p4, %f18, %f10; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    sub.f32 %f26, %f10, %f18; sub.f32 %f27, %f11, %f19; // s0 - s2
    sub.f32 %f28, %f18, %f10; sub.f32 %f29, %f19, %f11; // s2 - s0
    neg.f32 %f30, %f28; neg.f32 %f31, %f29;
    selp.f32 %f32, %f18, %f10, %p2; selp.f32 %f33, %f19, %f11, %p2;
    selp.f32 %f34, %f26, %f30, %p2; selp.f32 %f35, %f27, %f31, %p2;
    mov.u32 %r50, s_e1; add.u32 %r50, %r50, %r49;
    st.shared.v4.f32 [%r50], {%f32, %f33, %f34, %f35};
    setp.lt.f32 %p2, %f27, 0.0; setp.eq.f32 %p3, %f27, 0.0; setp.gt.f32 %p4, %f26, 0.0; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    @%p2 or.b32 %r51, %r51, 2;

    // Canonical edge e2 = make_edge(s0, s1)
    setp.lt.f32 %p2, %f11, %f15;
    setp.eq.f32 %p3, %f11, %f15; setp.lt.f32 %p4, %f10, %f14; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    sub.f32 %f26, %f14, %f10; sub.f32 %f27, %f15, %f11; // s1 - s0
    sub.f32 %f28, %f10, %f14; sub.f32 %f29, %f11, %f15; // s0 - s1
    neg.f32 %f30, %f28; neg.f32 %f31, %f29;
    selp.f32 %f32, %f10, %f14, %p2; selp.f32 %f33, %f11, %f15, %p2;
    selp.f32 %f34, %f26, %f30, %p2; selp.f32 %f35, %f27, %f31, %p2;
    mov.u32 %r50, s_e2; add.u32 %r50, %r50, %r49;
    st.shared.v4.f32 [%r50], {%f32, %f33, %f34, %f35};
    setp.lt.f32 %p2, %f27, 0.0; setp.eq.f32 %p3, %f27, 0.0; setp.gt.f32 %p4, %f26, 0.0; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    @%p2 or.b32 %r51, %r51, 4;

    mov.u32 %r50, s_zinv; add.u32 %r50, %r50, %r49;
    st.shared.v4.f32 [%r50], {%f12, %f16, %f20, %f22};

    and.b32 %r52, %r45, 0x0FFFFFFF;
    and.b32 %r53, %r46, 0x80000000; shr.u32 %r53, %r53, 3; or.b32 %r52, %r52, %r53;
    shl.b32 %r51, %r51, 29; or.b32 %r52, %r52, %r51;
    shl.b32 %r54, %r48, 2;
    mov.u32 %r50, s_tid_tl; add.u32 %r50, %r50, %r54;
    st.shared.u32 [%r50], %r52;

    // Clamped local tile bbox cx0..cx1, cy0..cy1 -> s_mb[slot] & s_sub[8][4]
    max.s32 %rs1, %rs1, 0; min.s32 %rs2, %rs2, 15;
    max.s32 %rs3, %rs3, 0; min.s32 %rs4, %rs4, 15;
    mov.b32 %r55, %rs1;
    mov.b32 %r56, %rs2; shl.b32 %r57, %r56, 4;  or.b32 %r55, %r55, %r57;
    mov.b32 %r58, %rs3; shl.b32 %r57, %r58, 8;  or.b32 %r55, %r55, %r57;
    mov.b32 %r59, %rs4; shl.b32 %r57, %r59, 12; or.b32 %r55, %r55, %r57;
    mov.u32 %r50, s_mb; add.u32 %r50, %r50, %r54;
    st.shared.u32 [%r50], %r55;

    mov.b32 %r56, %rs1; shr.u32 %r56, %r56, 3;
    mov.b32 %r57, %rs2; shr.u32 %r57, %r57, 3; // rx0..rx1
    mov.b32 %r58, %rs3; shr.u32 %r58, %r58, 2;
    mov.b32 %r59, %rs4; shr.u32 %r59, %r59, 2; // ry0..ry1
    shr.u32 %r60, %r48, 5;                        // w_idx (0..3)
    and.b32 %r61, %r48, 31; mov.u32 %r62, 1; shl.b32 %r62, %r62, %r61;
    mov.u32 %r63, %r58;
F_RY:
    setp.gt.u32 %p2, %r63, %r59; @%p2 bra LOAD_BAR;
    mov.u32 %r64, %r56;
F_RX:
    setp.gt.u32 %p2, %r64, %r57; @%p2 bra F_RY_N;
    shl.b32 %r65, %r63, 1; or.b32 %r65, %r65, %r64; // sub_id 0..7
    shl.b32 %r65, %r65, 2; or.b32 %r65, %r65, %r60; // *4 + w_idx
    shl.b32 %r65, %r65, 2;
    mov.u32 %r50, s_sub; add.u32 %r50, %r50, %r65;
    atom.shared.or.b32 %r66, [%r50], %r62;
    add.u32 %r64, %r64, 1;
    bra F_RX;
F_RY_N:
    add.u32 %r63, %r63, 1;
    bra F_RY;

LOAD_BAR:
    bar.sync 0;
    ld.shared.u32 %r43, [s_valid_cnt];
    setp.eq.u32 %p1, %r43, 0;
    @%p1 bra BATCH_NEXT;
    @!%p22 bra BATCH_END_BAR;

    // Warp-coherent 8x4 sub-tile scan over 4 x 32-bit bitmask words
    mov.u32 %r44, 0; // ph = 0..3
F_PH_LOOP:
    setp.ge.u32 %p1, %r44, 4;
    @%p1 bra BATCH_END_BAR;
    shl.b32 %r45, %r14, 2; add.u32 %r45, %r45, %r44; shl.b32 %r45, %r45, 2;
    mov.u32 %r46, s_sub; add.u32 %r46, %r46, %r45;
    ld.shared.u32 %r47, [%r46]; // mask
    shl.b32 %r48, %r44, 5;      // k_base

F_MASK_LOOP:
    setp.eq.u32 %p1, %r47, 0;
    @%p1 bra F_PH_NEXT;
    brev.b32 %r49, %r47;
    clz.b32 %r49, %r49;
    sub.u32 %r50, %r47, 1; and.b32 %r47, %r47, %r50;
    add.u32 %r51, %r48, %r49; // k

    // Fast packed integer bbox check on lx, ly
    shl.b32 %r52, %r51, 2;
    mov.u32 %r53, s_mb; add.u32 %r53, %r53, %r52;
    ld.shared.u32 %r54, [%r53];
    and.b32 %r55, %r54, 15;     setp.lt.u32 %p1, %r16, %r55;
    bfe.u32 %r55, %r54, 4, 4;   setp.gt.u32 %p2, %r16, %r55; or.pred %p1, %p1, %p2;
    bfe.u32 %r55, %r54, 8, 4;   setp.lt.u32 %p2, %r17, %r55; or.pred %p1, %p1, %p2;
    bfe.u32 %r55, %r54, 12, 4;  setp.gt.u32 %p2, %r17, %r55; or.pred %p1, %p1, %p2;
    @%p1 bra F_MASK_LOOP;

    mov.u32 %r53, s_tid_tl; add.u32 %r53, %r53, %r52;
    ld.shared.u32 %r56, [%r53]; // tt
    shl.b32 %r57, %r51, 4;      // k * 16

    // Edge 0 (exact Kahan 2-FMA)
    mov.u32 %r53, s_e0; add.u32 %r53, %r53, %r57;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r53];
    sub.f32 %f14, %f6, %f11; sub.f32 %f15, %f5, %f10;
    mul.rn.f32 %f16, %f13, %f15; neg.f32 %f24, %f16; fma.rn.f32 %f24, %f13, %f15, %f24;
    neg.f32 %f16, %f16; fma.rn.f32 %f17, %f12, %f14, %f16; sub.rn.f32 %f17, %f17, %f24; // e0
    and.b32 %r58, %r56, 0x20000000;
    setp.ne.u32 %p1, %r58, 0;
    setp.lt.f32 %p2, %f17, 0.0; setp.le.f32 %p3, %f17, 0.0;
    selp.u32 %r59, 1, 0, %p2; selp.u32 %r60, 1, 0, %p3; selp.u32 %r59, %r59, %r60, %p1;
    setp.ne.u32 %p1, %r59, 0; @%p1 bra F_MASK_LOOP;

    // Edge 1 (exact Kahan 2-FMA)
    mov.u32 %r53, s_e1; add.u32 %r53, %r53, %r57;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r53];
    sub.f32 %f14, %f6, %f11; sub.f32 %f15, %f5, %f10;
    mul.rn.f32 %f16, %f13, %f15; neg.f32 %f24, %f16; fma.rn.f32 %f24, %f13, %f15, %f24;
    neg.f32 %f16, %f16; fma.rn.f32 %f18, %f12, %f14, %f16; sub.rn.f32 %f18, %f18, %f24; // e1
    and.b32 %r58, %r56, 0x40000000;
    setp.ne.u32 %p1, %r58, 0;
    setp.lt.f32 %p2, %f18, 0.0; setp.le.f32 %p3, %f18, 0.0;
    selp.u32 %r59, 1, 0, %p2; selp.u32 %r60, 1, 0, %p3; selp.u32 %r59, %r59, %r60, %p1;
    setp.ne.u32 %p1, %r59, 0; @%p1 bra F_MASK_LOOP;

    // Edge 2 (exact Kahan 2-FMA)
    mov.u32 %r53, s_e2; add.u32 %r53, %r53, %r57;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r53];
    sub.f32 %f14, %f6, %f11; sub.f32 %f15, %f5, %f10;
    mul.rn.f32 %f16, %f13, %f15; neg.f32 %f24, %f16; fma.rn.f32 %f24, %f13, %f15, %f24;
    neg.f32 %f16, %f16; fma.rn.f32 %f19, %f12, %f14, %f16; sub.rn.f32 %f19, %f19, %f24; // e2
    and.b32 %r58, %r56, 0x80000000;
    setp.ne.u32 %p1, %r58, 0;
    setp.lt.f32 %p2, %f19, 0.0; setp.le.f32 %p3, %f19, 0.0;
    selp.u32 %r59, 1, 0, %p2; selp.u32 %r60, 1, 0, %p3; selp.u32 %r59, %r59, %r60, %p1;
    setp.ne.u32 %p1, %r59, 0; @%p1 bra F_MASK_LOOP;

    // Canonical depth interpolation z0 + (z1-z0)*l1 + (z2-z0)*l2
    mov.u32 %r53, s_zinv; add.u32 %r53, %r53, %r57;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r53];
    mul.f32 %f20, %f17, %f13;
    mul.f32 %f21, %f18, %f13;
    sub.f32 %f22, 1.0, %f20; sub.f32 %f22, %f22, %f21;
    sub.f32 %f11, %f11, %f10;
    sub.f32 %f12, %f12, %f10;
    fma.rn.f32 %f23, %f21, %f11, %f10;
    fma.rn.f32 %f23, %f22, %f12, %f23;
    max.f32 %f23, %f23, 0.0; min.f32 %f23, %f23, 1.0; // d
    setp.ge.f32 %p1, %f23, 0.0; setp.le.f32 %p2, %f23, 1.0; and.pred %p1, %p1, %p2;
    @!%p1 bra F_MASK_LOOP;

    and.b32 %r61, %r56, 0x10000000; // is_front
    @!%p20 bra F_STN_COMM;
        and.b32 %r62, %r56, 0x0FFFFFFF; // tid
        setp.eq.u32 %p1, %r38, 0;
        setp.gt.u32 %p2, %r62, %r39;
        or.pred %p1, %p1, %p2;
        @!%p1 bra F_MASK_LOOP;
        mov.u32 %r38, 1;
        mov.u32 %r39, %r62;
        mov.f32 %f4, %f23;
        setp.ne.u32 %p1, %r61, 0; selp.u32 %r40, 1, 0, %p1;
        bra F_MASK_LOOP;

F_STN_COMM:
    setp.ne.u32 %p1, %r61, 0;
    selp.u32 %r63, %r9, %r10, %p1; // scfg
    and.b32 %r64, %r11, 0xFF;
    bfe.u32 %r65, %r11, 8, 8;
    selp.u32 %r64, %r64, %r65, %p1; // sref
    bfe.u32 %r66, %r63, 16, 8;      // cmask
    bfe.u32 %r67, %r63, 24, 8;      // wmask
    and.b32 %r68, %r63, 7;          // cmp_op
    and.b32 %r69, %r64, %r66;       // ref_m
    and.b32 %r70, %r37, %r66;       // old_m

    mov.u32 %r71, 1;
    setp.eq.u32 %p1, %r68, 0; @%p1 mov.u32 %r71, 0;
    setp.eq.u32 %p1, %r68, 1; @!%p1 bra FSC1; setp.lt.u32 %p2, %r69, %r70; selp.u32 %r71, 1, 0, %p2;
FSC1:
    setp.eq.u32 %p1, %r68, 2; @!%p1 bra FSC2; setp.eq.u32 %p2, %r69, %r70; selp.u32 %r71, 1, 0, %p2;
FSC2:
    setp.eq.u32 %p1, %r68, 3; @!%p1 bra FSC3; setp.le.u32 %p2, %r69, %r70; selp.u32 %r71, 1, 0, %p2;
FSC3:
    setp.eq.u32 %p1, %r68, 4; @!%p1 bra FSC4; setp.gt.u32 %p2, %r69, %r70; selp.u32 %r71, 1, 0, %p2;
FSC4:
    setp.eq.u32 %p1, %r68, 5; @!%p1 bra FSC5; setp.ne.u32 %p2, %r69, %r70; selp.u32 %r71, 1, 0, %p2;
FSC5:
    setp.eq.u32 %p1, %r68, 6; @!%p1 bra FSC_D; setp.ge.u32 %p2, %r69, %r70; selp.u32 %r71, 1, 0, %p2;
FSC_D:

    mov.u32 %r72, 1;
    @!%p15 bra FDP_D;
    setp.eq.u32 %p1, %r20, 0; @%p1 mov.u32 %r72, 0;
    setp.eq.u32 %p1, %r20, 1; @!%p1 bra FDP1; setp.lt.f32 %p2, %f23, %f3; selp.u32 %r72, 1, 0, %p2; bra FDP_D;
FDP1:
    setp.eq.u32 %p1, %r20, 4; @!%p1 bra FDP4; setp.gt.f32 %p2, %f23, %f3; selp.u32 %r72, 1, 0, %p2; bra FDP_D;
FDP4:
    setp.eq.u32 %p1, %r20, 5; @!%p1 bra FDP5; setp.neu.f32 %p2, %f23, %f3; selp.u32 %r72, 1, 0, %p2; bra FDP_D;
FDP5:
    setp.eq.u32 %p1, %r20, 7; @%p1 bra FDP_D;
    setp.eq.u32 %p1, %r20, 2; @!%p1 bra FDP2; setp.eq.f32 %p2, %f23, %f3; selp.u32 %r72, 1, 0, %p2; bra FDP_D;
FDP2:
    setp.eq.u32 %p1, %r20, 3; @!%p1 bra FDP3; setp.le.f32 %p2, %f23, %f3; selp.u32 %r72, 1, 0, %p2; bra FDP_D;
FDP3:
    setp.ge.f32 %p2, %f23, %f3; selp.u32 %r72, 1, 0, %p2;
FDP_D:

    setp.eq.u32 %p1, %r71, 0;
    setp.ne.u32 %p2, %r72, 0;
    bfe.u32 %r73, %r63, 3, 3;
    bfe.u32 %r74, %r63, 6, 3;
    bfe.u32 %r75, %r63, 9, 3;
    selp.u32 %r74, %r74, %r75, %p2;
    selp.u32 %r76, %r73, %r74, %p1; // sop
    setp.eq.u32 %p1, %r67, 0; setp.eq.u32 %p2, %r76, 0; or.pred %p1, %p1, %p2;
    @%p1 bra F_MASK_LOOP;

    mov.u32 %r77, %r37;
    setp.eq.u32 %p1, %r76, 1; @%p1 mov.u32 %r77, 0;
    setp.eq.u32 %p1, %r76, 2; @%p1 mov.u32 %r77, %r64;
    setp.eq.u32 %p1, %r76, 3; @!%p1 bra FSA3; add.u32 %r77, %r37, 1; min.u32 %r77, %r77, 255;
FSA3:
    setp.eq.u32 %p1, %r76, 4; @!%p1 bra FSA4; setp.gt.u32 %p2, %r37, 0; sub.u32 %r78, %r37, 1; selp.u32 %r77, %r78, 0, %p2;
FSA4:
    setp.eq.u32 %p1, %r76, 5; @!%p1 bra FSA5; not.b32 %r77, %r37; and.b32 %r77, %r77, 0xFF;
FSA5:
    setp.eq.u32 %p1, %r76, 6; @!%p1 bra FSA6; add.u32 %r77, %r37, 1; and.b32 %r77, %r77, 0xFF;
FSA6:
    setp.eq.u32 %p1, %r76, 7; @!%p1 bra FSA_D; sub.u32 %r77, %r37, 1; and.b32 %r77, %r77, 0xFF;
FSA_D:
    not.b32 %r78, %r67; and.b32 %r78, %r78, 0xFF;
    and.b32 %r37, %r37, %r78;
    and.b32 %r77, %r77, %r67;
    or.b32 %r37, %r37, %r77;
    bra F_MASK_LOOP;

F_PH_NEXT:
    add.u32 %r44, %r44, 1;
    bra F_PH_LOOP;

BATCH_END_BAR:
    bar.sync 0;
BATCH_NEXT:
    add.u32 %r42, %r42, 1;
    bra BATCH_LOOP;

BATCHES_DONE:
    // Self-clear tile_counts[tile_id] and active flag
    @%p17 bra SKIP_SELF_CLR;
    setp.ne.u32 %p1, %r13, 0; @%p1 bra SKIP_SELF_CLR;
        mul.wide.u32 %rd13, %r26, 4; add.u64 %rd13, %rd2, %rd13;
        st.global.u32 [%rd13], 0;
        @%p16 bra SKIP_SELF_CLR;
        mul.wide.u32 %rd13, %r28, 4; add.u64 %rd13, %rd2, %rd13;
        st.global.u32 [%rd13], 0;
SKIP_SELF_CLR:

    @!%p22 bra TILE_END;
    @!%p20 bra F_WRITE_STN;
    setp.eq.u32 %p1, %r38, 0;
    @%p1 bra F_WRITE_STN;
        setp.ne.u32 %p1, %r40, 0;
        selp.u32 %r63, %r9, %r10, %p1;
        and.b32 %r64, %r11, 0xFF; bfe.u32 %r65, %r11, 8, 8; selp.u32 %r64, %r64, %r65, %p1;
        bfe.u32 %r67, %r63, 24, 8;
        mov.u32 %r72, 1;
        @!%p15 bra FOWD_D;
        setp.eq.u32 %p1, %r20, 0; @%p1 mov.u32 %r72, 0;
        setp.eq.u32 %p1, %r20, 1; @!%p1 bra FOWD1; setp.lt.f32 %p2, %f4, %f3; selp.u32 %r72, 1, 0, %p2; bra FOWD_D;
FOWD1:
        setp.eq.u32 %p1, %r20, 4; @!%p1 bra FOWD4; setp.gt.f32 %p2, %f4, %f3; selp.u32 %r72, 1, 0, %p2; bra FOWD_D;
FOWD4:
        setp.eq.u32 %p1, %r20, 5; @!%p1 bra FOWD5; setp.neu.f32 %p2, %f4, %f3; selp.u32 %r72, 1, 0, %p2; bra FOWD_D;
FOWD5:
        setp.eq.u32 %p1, %r20, 7; @%p1 bra FOWD_D;
        setp.eq.u32 %p1, %r20, 2; @!%p1 bra FOWD2; setp.eq.f32 %p2, %f4, %f3; selp.u32 %r72, 1, 0, %p2; bra FOWD_D;
FOWD2:
        setp.eq.u32 %p1, %r20, 3; @!%p1 bra FOWD3; setp.le.f32 %p2, %f4, %f3; selp.u32 %r72, 1, 0, %p2; bra FOWD_D;
FOWD3:
        setp.ge.f32 %p2, %f4, %f3; selp.u32 %r72, 1, 0, %p2;
FOWD_D:
        setp.ne.u32 %p2, %r72, 0;
        bfe.u32 %r74, %r63, 6, 3; bfe.u32 %r75, %r63, 9, 3;
        selp.u32 %r76, %r74, %r75, %p2;
        setp.eq.u32 %p1, %r67, 0; setp.eq.u32 %p2, %r76, 0; or.pred %p1, %p1, %p2;
        @%p1 bra F_WRITE_STN;
        mov.u32 %r77, %r37;
        setp.eq.u32 %p1, %r76, 1; @%p1 mov.u32 %r77, 0;
        setp.eq.u32 %p1, %r76, 2; @%p1 mov.u32 %r77, %r64;
        setp.eq.u32 %p1, %r76, 3; @!%p1 bra FOWSA3; add.u32 %r77, %r37, 1; min.u32 %r77, %r77, 255;
FOWSA3:
        setp.eq.u32 %p1, %r76, 4; @!%p1 bra FOWSA4; setp.gt.u32 %p2, %r37, 0; sub.u32 %r78, %r37, 1; selp.u32 %r77, %r78, 0, %p2;
FOWSA4:
        setp.eq.u32 %p1, %r76, 5; @!%p1 bra FOWSA5; not.b32 %r77, %r37; and.b32 %r77, %r77, 0xFF;
FOWSA5:
        setp.eq.u32 %p1, %r76, 6; @!%p1 bra FOWSA6; add.u32 %r77, %r37, 1; and.b32 %r77, %r77, 0xFF;
FOWSA6:
        setp.eq.u32 %p1, %r76, 7; @!%p1 bra FOWSA_D; sub.u32 %r77, %r37, 1; and.b32 %r77, %r77, 0xFF;
FOWSA_D:
        not.b32 %r78, %r67; and.b32 %r78, %r78, 0xFF;
        and.b32 %r37, %r37, %r78;
        and.b32 %r77, %r77, %r67;
        or.b32 %r37, %r37, %r77;

F_WRITE_STN:
    setp.eq.u32 %p1, %r37, %r36;
    @%p1 bra TILE_END;
    add.u64 %rd11, %rd7, %rd10;
    st.global.u32 [%rd11], %r37;

TILE_END:
    @%p19 bar.sync 0;
    @%p19 bra WS_LOOP;

EXIT:
    ret;
}
)PTX";

// ============================================================================
// PTX MODULE 3: hopper_deferred_light_fine (sm_90a, PTX 8.2, 0 B .local)
//   Coalesces N consecutive (Stencil Mark A_p, Additive Light Shade B_p) pairs
//   into 1 single Fine rasterization pass:
//     - Loads depth & stencil ONCE per active 16x16 tile into registers
//     - O(total) parallel SMEM linked-list bucketing by draw_id (0..2N-1)
//     - Loops ONLY over active pairs p touching this tile in exact API order
//     - Simulates A_p (Mark) in-register with exact max-tid ordering
//     - Tile-wide early-stencil skip before loading B_p (Shade) triangles
//     - Emits passing B_p layers to vis_buf[0..K_MAX-1] + writes final stencil ONCE
//     - Compacts surviving shade tiles to active_tiles[num_tiles..] / disp_cmds[4200]
// ============================================================================
static const char* kPtxDeferredLightFine = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_deferred_light_fine(
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
    .param .u64 p_vis,
    .param .u64 p_depth,
    .param .u64 p_stencil,
    .param .u64 p_active_tiles,
    .param .u64 p_disp_cmds,
    .param .u32 p_width,
    .param .u32 p_height,
    .param .u32 p_tiles_x,
    .param .u32 p_tiles_y,
    .param .u32 p_max_tris,
    .param .u32 p_meta_idx,
    .param .u32 p_num_pairs,
    .param .u32 p_max_layers,
    .param .u32 p_dop_packed,
    .param .u32 p_mark_stn_f,
    .param .u32 p_mark_stn_b,
    .param .u32 p_mark_stn_refs,
    .param .u32 p_shade_stn_f,
    .param .u32 p_shade_stn_b,
    .param .u32 p_shade_stn_refs,
    .param .u64 p_shade_dtest_mask
)
.reqntid 256, 1, 1
.minnctapersm 4
{
    .shared .align 4  .u32 s_head[128];     // 512 B
    .shared .align 4  .u32 s_tids[2048];    // 8192 B
    .shared .align 4  .u32 s_next[2048];    // 8192 B
    .shared .align 16 .b8  s_e0[1024];      // 1024 B (BATCH=64 -> 21.8 KB SMEM, 0 spill, 4 CTAs/SM!)
    .shared .align 16 .b8  s_e1[1024];      // 1024 B
    .shared .align 16 .b8  s_e2[1024];      // 1024 B
    .shared .align 16 .b8  s_zinv[1024];    // 1024 B
    .shared .align 4  .u32 s_mb[64];        // 256 B
    .shared .align 4  .u32 s_tid_tl[64];    // 256 B
    .shared .align 4  .u32 s_list_tids[64]; // 256 B
    .shared .align 4  .u32 s_sub[16];       // 64 B (8 sub-tiles x 2 uint32 words)
    .shared .align 4  .u32 s_work_idx;
    .shared .align 4  .u32 s_plo;
    .shared .align 4  .u32 s_phi;
    .shared .align 4  .u32 s_cur_node;
    .shared .align 4  .u32 s_batch_cnt;
    .shared .align 4  .u32 s_valid_cnt;
    .shared .align 4  .u32 s_any_pass;
    .shared .align 4  .u32 s_any_shade;
    .shared .align 4  .u32 s_tzmin;
    .shared .align 4  .u32 s_tzmax;

    .reg .u64 %rd<16>;
    .reg .u32 %r<96>;
    .reg .s32 %rs<6>;
    .reg .f32 %f<48>;
    .reg .pred %p<20>;

    ld.param.u64 %rd1, [p_tris];
    ld.param.u64 %rd2, [p_tile_counts];
    ld.param.u64 %rd3, [p_tile_bins];
    ld.param.u64 %rd4, [p_vis];
    ld.param.u64 %rd5, [p_depth];
    ld.param.u64 %rd6, [p_stencil];
    ld.param.u64 %rd7, [p_active_tiles];
    ld.param.u64 %rd8, [p_disp_cmds];

    ld.param.u32 %r1,  [p_width];
    ld.param.u32 %r2,  [p_height];
    ld.param.u32 %r3,  [p_tiles_x];
    ld.param.u32 %r4,  [p_tiles_y];
    ld.param.u32 %r6,  [p_max_tris];
    ld.param.u32 %r7,  [p_num_pairs];
    ld.param.u32 %r8,  [p_max_layers];
    ld.param.u32 %r15, [p_dop_packed];

    mul.lo.u32 %r5,  %r3, %r4;    // num_tiles = tx * ty
    mul.lo.u32 %r16, %r1, %r2;    // layer_stride = W * H
    min.u32    %r6,  %r6, 2048;   // cap tile_bins to SMEM capacity

    // 8x4 Warp-Coherent 2D Sub-Tile Thread Mapping
    mov.u32 %r9,  %tid.x;         // lid (0..255)
    shr.u32 %r10, %r9, 5;         // sub (0..7)
    and.b32 %r11, %r9, 31;        // lane (0..31)
    and.b32 %r12, %r11, 7;
    and.b32 %r36, %r10, 1; shl.b32 %r36, %r36, 3; or.b32 %r12, %r12, %r36; // lx (0..15)
    shr.u32 %r13, %r11, 3;
    shr.u32 %r36, %r10, 1; shl.b32 %r36, %r36, 2; or.b32 %r13, %r13, %r36; // ly (0..15)

    and.b32 %r32, %r15, 7;                         // mark_dop
    shr.u32 %r33, %r15, 4; and.b32 %r33, %r33, 7;  // shade_dop
    and.b32 %r36, %r15, 1024; setp.ne.u32 %p10, %r36, 0; // direct_2d
    and.b32 %r36, %r15, 256;  setp.ne.u32 %p11, %r36, 0; // mark_dtest
    and.b32 %r36, %r15, 512;  setp.ne.u32 %p12, %r36, 0; // shade_dtest
    and.b32 %r36, %r15, 2048; setp.ne.u32 %p15, %r36, 0; // mark_comm_mode (1=apply-all commutative, 0=max-tid overwrite)
    // Wave 3H-4: Precompute lossless Tile-Z Hi-Z eligibility for DL_A (%p18) and DL_B (%p19)!
    //   DL_A may only Hi-Z cull when mark_dtest && mark_dop in {1,3,4,6} && BOTH front/back dfailOp == KEEP (0)!
    setp.eq.u32 %p1, %r32, 1; setp.eq.u32 %p2, %r32, 3; or.pred %p18, %p1, %p2;
    setp.eq.u32 %p1, %r32, 4; setp.eq.u32 %p2, %r32, 6; or.pred %p1, %p1, %p2;
    or.pred %p18, %p18, %p1; and.pred %p18, %p18, %p11;
    ld.param.u32 %r36, [p_mark_stn_f]; shr.u32 %r36, %r36, 9; and.b32 %r36, %r36, 7;
    ld.param.u32 %r37, [p_mark_stn_b]; shr.u32 %r37, %r37, 9; and.b32 %r37, %r37, 7;
    or.b32 %r36, %r36, %r37; setp.eq.u32 %p1, %r36, 0; and.pred %p18, %p18, %p1;
    //   DL_B never modifies stencil, so Hi-Z cull is always exact when shade_dtest(%p17) && shade_dop in {1,3,4,6}!
    setp.eq.u32 %p1, %r33, 1; setp.eq.u32 %p2, %r33, 3; or.pred %p19, %p1, %p2;
    setp.eq.u32 %p1, %r33, 4; setp.eq.u32 %p2, %r33, 6; or.pred %p1, %p1, %p2;
    or.pred %p19, %p19, %p1;

    // Persistent Work-Stealing over active tiles (disp_cmds[8] or num_tiles if direct_2d)
    @%p10  mov.u32 %r14, %r5;
    @!%p10 ld.global.u32 %r14, [%rd8+32];
    min.u32 %r14, %r14, %r5;
    setp.eq.u32 %p1, %r14, 0;
    @%p1 bra DL_EXIT;

DL_WS_LOOP:
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra DL_WS_WAIT;
        // SM_DC_WS_FINE_0 = 4224 -> offset 16896
        atom.global.add.u32 %r36, [%rd8+16896], 1;
        st.shared.u32 [s_work_idx], %r36;
DL_WS_WAIT:
    bar.sync 0;
    ld.shared.u32 %r36, [s_work_idx];
    setp.ge.u32 %p1, %r36, %r14;
    @%p1 bra DL_EXIT;

    @%p10 mov.u32 %r17, %r36;
    @!%p10 mul.wide.u32 %rd9, %r36, 4;
    @!%p10 add.u64 %rd9, %rd7, %rd9;
    @!%p10 ld.global.nc.u32 %r17, [%rd9]; // tile_id
    setp.ge.u32 %p1, %r17, %r5;
    @%p1 bra DL_NEXT_TILE;

    mul.wide.u32 %rd9, %r17, 4;
    add.u64 %rd9, %rd2, %rd9;
    ld.global.u32 %r21, [%rd9];
    min.u32 %r21, %r21, %r6;      // total tris in this tile (capped <= 2048)
    setp.ne.u32 %p1, %r21, 0;
    @%p1 bra DL_TILE_START;
        @%p10 bra DL_NEXT_TILE;
        setp.ne.u32 %p1, %r9, 0; @%p1 bra DL_NEXT_TILE;
        ld.param.u32 %r36, [p_meta_idx];
        add.u32 %r36, %r36, 8; add.u32 %r36, %r36, %r17;
        mul.wide.u32 %rd9, %r36, 4; add.u64 %rd9, %rd2, %rd9;
        st.global.u32 [%rd9], 0;
        bra DL_NEXT_TILE;

DL_TILE_START:
    div.u32 %r37, %r17, %r3;      // tile_y
    mul.lo.u32 %r36, %r37, %r3;
    sub.u32 %r36, %r17, %r36;     // tile_x
    shl.b32 %r18, %r36, 4;        // tx0_i
    shl.b32 %r19, %r37, 4;        // ty0_i
    add.u32 %r38, %r18, %r12;     // px
    add.u32 %r39, %r19, %r13;     // py
    setp.lt.u32 %p13, %r38, %r1;
    setp.lt.u32 %p1,  %r39, %r2;
    and.pred %p13, %p13, %p1;     // in_bounds
    mad.lo.u32 %r20, %r39, %r1, %r38;
    selp.u32 %r20, %r20, 0, %p13; // pidx
    cvt.rn.f32.u32 %f6, %r38; add.f32 %f6, %f6, 0f3F000000; // fx
    cvt.rn.f32.u32 %f7, %r39; add.f32 %f7, %f7, 0f3F000000; // fy

    // Load depth & stencil ONCE per tile into registers!
    mov.f32 %f3, 0f00000000;
    mov.u32 %r22, 0;
    @!%p13 bra DL_INIT_BUCKETS;
        mul.wide.u32 %rd9, %r20, 4;
        add.u64 %rd10, %rd6, %rd9;
        ld.global.u32 %r22, [%rd10];
        and.b32 %r22, %r22, 255;  // orig_stn
        or.pred %p1, %p11, %p12;
        @!%p1 bra DL_INIT_BUCKETS;
            add.u64 %rd10, %rd5, %rd9;
            ld.global.nc.f32 %f3, [%rd10];

DL_INIT_BUCKETS:
    mov.u32 %r23, %r22;           // stn_reg = orig_stn
    mov.u32 %r24, 0;              // layer_cnt = 0

    // Init s_head[0..2N-1] = 0xFFFFFFFF & pair bitmasks = 0
    shl.b32 %r36, %r7, 1;         // 2 * N
    setp.lt.u32 %p1, %r9, %r36;
    @!%p1 bra DL_INIT_B0;
        shl.b32 %r37, %r9, 2;
        mov.u32 %r38, s_head; add.u32 %r38, %r38, %r37;
        st.shared.u32 [%r38], 0xFFFFFFFF;
DL_INIT_B0:
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra DL_BUCKET_BAR0;
        st.shared.u32 [s_plo], 0;
        st.shared.u32 [s_phi], 0;
        st.shared.u32 [s_any_shade], 0;
        st.shared.u32 [s_tzmin], 0x3F800000;
        st.shared.u32 [s_tzmax], 0;
DL_BUCKET_BAR0:
    bar.sync 0;

    // Wave 3H-4: Zero-extra-barrier Tile-Z Hi-Z min/max reduction via 1-cycle Hopper redux.sync!
    or.pred %p1, %p18, %p19;
    @!%p1 bra DL_HIZ_SKIP;
        mov.b32 %r37, %f3;
        setp.ge.f32 %p2, %f3, 0f00000000;
        setp.le.f32 %p3, %f3, 0f3F800000;
        and.pred %p2, %p2, %p3;
        and.pred %p2, %p2, %p13;
        selp.u32 %r38, %r37, 0x3F800000, %p2;
        selp.u32 %r39, %r37, 0,          %p2;
        // Guard against out-of-[0,1]/NaN depth by conservatively widening [0, 1]
        not.pred %p3, %p2; and.pred %p3, %p3, %p13;
        @%p3 mov.u32 %r38, 0;
        @%p3 mov.u32 %r39, 0x3F800000;
        redux.sync.min.u32 %r38, %r38, 0xffffffff;
        redux.sync.max.u32 %r39, %r39, 0xffffffff;
        setp.eq.u32 %p2, %r11, 0;
        @%p2 atom.shared.min.u32 %r37, [s_tzmin], %r38;
        @%p2 atom.shared.max.u32 %r37, [s_tzmax], %r39;
DL_HIZ_SKIP:

    // Parallel O(total) linked-list bucketing of tile_bins by draw_id (0..2N-1)
    ld.param.u32 %r37, [p_max_tris];
    mul.lo.u32 %r38, %r17, %r37;  // bin_base = tile_id * orig_max_tris
    mov.u32 %r39, %r9;            // i = lid
DL_BUCKET_LOOP:
    setp.ge.u32 %p1, %r39, %r21;
    @%p1 bra DL_BUCKET_BAR1;
    add.u32 %r40, %r38, %r39;
    mul.wide.u32 %rd9, %r40, 4; add.u64 %rd9, %rd3, %rd9;
    ld.global.nc.u32 %r41, [%rd9]; // tid
    mul.wide.u32 %rd9, %r41, 80; add.u64 %rd9, %rd1, %rd9;
    ld.global.nc.u32 %r42, [%rd9+76];
    shr.u32 %r42, %r42, 16; and.b32 %r42, %r42, 0xFFF; // did
    setp.ge.u32 %p2, %r42, %r36;  // did >= 2*N?
    @%p2 bra DL_BUCKET_NEXT;
        shl.b32 %r43, %r39, 2;
        mov.u32 %r44, s_tids; add.u32 %r44, %r44, %r43; st.shared.u32 [%r44], %r41;
        shl.b32 %r45, %r42, 2;
        mov.u32 %r46, s_head; add.u32 %r46, %r46, %r45;
        atom.shared.exch.b32 %r47, [%r46], %r39;
        mov.u32 %r44, s_next; add.u32 %r44, %r44, %r43; st.shared.u32 [%r44], %r47;
        setp.lt.u32 %p3, %r42, %r7;
        sub.u32 %r48, %r42, %r7;
        selp.u32 %r48, %r42, %r48, %p3; // pair p (0..N-1)
        setp.lt.u32 %p3, %r48, 32;
        @!%p3 bra DL_SET_PHI;
            mov.u32 %r49, 1; shl.b32 %r49, %r49, %r48;
            atom.shared.or.b32 %r50, [s_plo], %r49;
            bra DL_BUCKET_NEXT;
DL_SET_PHI:
            sub.u32 %r48, %r48, 32;
            mov.u32 %r49, 1; shl.b32 %r49, %r49, %r48;
            atom.shared.or.b32 %r50, [s_phi], %r49;
DL_BUCKET_NEXT:
    add.u32 %r39, %r39, 256;
    bra DL_BUCKET_LOOP;

DL_BUCKET_BAR1:
    bar.sync 0;
    ld.shared.u32 %r25, [s_plo];
    ld.shared.u32 %r26, [s_phi];
    ld.shared.f32 %f4,  [s_tzmin];
    ld.shared.f32 %f5,  [s_tzmax];

    // --- ACTIVE PAIR LOOP (strict ascending API order p = 0..N-1, skipping empty pairs!) ---
DL_PAIR_LOOP:
    setp.ne.u32 %p1, %r25, 0;
    @!%p1 bra DL_TRY_PHI;
        brev.b32 %r36, %r25;
        clz.b32  %r27, %r36;      // cur_p (0..31)
        sub.u32  %r36, %r25, 1;
        and.b32  %r25, %r25, %r36;
        bra DL_RUN_PAIR;
DL_TRY_PHI:
    setp.eq.u32 %p1, %r26, 0;
    @%p1 bra DL_TILE_EPILOGUE;
        brev.b32 %r36, %r26;
        clz.b32  %r27, %r36;
        add.u32  %r27, %r27, 32;  // cur_p (32..63)
        sub.u32  %r36, %r26, 1;
        and.b32  %r26, %r26, %r36;

DL_RUN_PAIR:
    // =========================================================================
    // PHASE A: Mark Draw A_p (did = cur_p) -> In-Register Stencil Update!
    // =========================================================================
    shl.b32 %r36, %r27, 2;
    mov.u32 %r37, s_head; add.u32 %r37, %r37, %r36;
    ld.shared.u32 %r38, [%r37];
    setp.eq.u32 %p1, %r38, 0xFFFFFFFF;
    @%p1 bra DL_PHASE_B;

    setp.eq.u32 %p1, %r9, 0;
    @%p1 st.shared.u32 [s_cur_node], %r38;
    mov.u32 %r28, 0;              // has_a_hit = 0
    mov.u32 %r29, 0;              // best_a_tid = 0
    mov.u32 %r30, 0;              // best_a_dpass = 0
    mov.u32 %r31, 0;              // best_a_front = 0
    // Pre-evaluate Mark front/back stencil compare against stn_reg (%r23) (invariant when ALWAYS/NEVER/(wm&cm)==0!)
    mov.u32 %r34, 0;              // a_front_ok
    mov.u32 %r35, 0;              // a_back_ok
    @!%p13 bra DL_A_PREBAR;
        ld.param.u32 %r39, [p_mark_stn_f];
        ld.param.u32 %r40, [p_mark_stn_b];
        ld.param.u32 %r41, [p_mark_stn_refs];
        shr.u32 %r42, %r39, 16; and.b32 %r42, %r42, 255;
        and.b32 %r43, %r41, 255; and.b32 %r43, %r43, %r42;
        and.b32 %r44, %r23, %r42;
        and.b32 %r45, %r39, 7;
        setp.eq.u32 %p1, %r45, 7; selp.u32 %r34, 1, 0, %p1;
        setp.eq.u32 %p1, %r45, 1; setp.lt.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r34, 1;
        setp.eq.u32 %p1, %r45, 2; setp.eq.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r34, 1;
        setp.eq.u32 %p1, %r45, 3; setp.le.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r34, 1;
        setp.eq.u32 %p1, %r45, 4; setp.gt.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r34, 1;
        setp.eq.u32 %p1, %r45, 5; setp.ne.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r34, 1;
        setp.eq.u32 %p1, %r45, 6; setp.ge.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r34, 1;
        shr.u32 %r42, %r40, 16; and.b32 %r42, %r42, 255;
        shr.u32 %r43, %r41, 8;  and.b32 %r43, %r43, 255; and.b32 %r43, %r43, %r42;
        and.b32 %r44, %r23, %r42;
        and.b32 %r45, %r40, 7;
        setp.eq.u32 %p1, %r45, 7; selp.u32 %r35, 1, 0, %p1;
        setp.eq.u32 %p1, %r45, 1; setp.lt.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r35, 1;
        setp.eq.u32 %p1, %r45, 2; setp.eq.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r35, 1;
        setp.eq.u32 %p1, %r45, 3; setp.le.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r35, 1;
        setp.eq.u32 %p1, %r45, 4; setp.gt.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r35, 1;
        setp.eq.u32 %p1, %r45, 5; setp.ne.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r35, 1;
        setp.eq.u32 %p1, %r45, 6; setp.ge.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r35, 1;
DL_A_PREBAR:
    // Wave 3H-4: Removed redundant bar.sync 0 (only Thread 0 writes/reads s_cur_node before DL_A_BAR0!)

DL_A_CHUNK:
    setp.ne.u32 %p1, %r9, 0; @%p1 bra DL_A_CLRSUB;
        mov.u32 %r40, 0;
        ld.shared.u32 %r41, [s_cur_node];
DL_A_POP:
        setp.eq.u32 %p2, %r41, 0xFFFFFFFF;
        setp.ge.u32 %p3, %r40, 64; or.pred %p2, %p2, %p3;
        @%p2 bra DL_A_POP_DONE;
        shl.b32 %r42, %r41, 2;
        mov.u32 %r43, s_tids; add.u32 %r43, %r43, %r42; ld.shared.u32 %r44, [%r43];
        shl.b32 %r45, %r40, 2;
        mov.u32 %r46, s_list_tids; add.u32 %r46, %r46, %r45; st.shared.u32 [%r46], %r44;
        mov.u32 %r43, s_next; add.u32 %r43, %r43, %r42; ld.shared.u32 %r41, [%r43];
        add.u32 %r40, %r40, 1;
        bra DL_A_POP;
DL_A_POP_DONE:
        st.shared.u32 [s_cur_node], %r41;
        st.shared.u32 [s_batch_cnt], %r40;
        st.shared.u32 [s_valid_cnt], 0;
DL_A_CLRSUB:
    setp.lt.u32 %p1, %r9, 16; @!%p1 bra DL_A_BAR0;
        shl.b32 %r42, %r9, 2; mov.u32 %r43, s_sub; add.u32 %r43, %r43, %r42; st.shared.u32 [%r43], 0;
DL_A_BAR0:
    bar.sync 0;
    ld.shared.u32 %r40, [s_batch_cnt];
    ld.shared.u32 %r41, [s_cur_node];
    setp.eq.u32 %p16, %r41, 0xFFFFFFFF; // last chunk of A_p (skip redundant 2nd barrier+pop!)
    setp.eq.u32 %p1, %r40, 0;
    @%p1 bra DL_A_COMMIT;

    // Cooperative triangle loader (<= 64 tris, zero spill, 4 CTAs/SM)
    setp.ge.u32 %p1, %r9, %r40; @%p1 bra DL_A_BAR1;
        shl.b32 %r42, %r9, 2; mov.u32 %r43, s_list_tids; add.u32 %r43, %r43, %r42;
        ld.shared.u32 %r44, [%r43]; // tid
        mul.wide.u32 %rd9, %r44, 80; add.u64 %rd9, %rd1, %rd9;
        ld.global.nc.v4.f32 {%f11, %f12, %f13, %f14}, [%rd9+0];
        ld.global.nc.v4.f32 {%f15, %f16, %f17, %f18}, [%rd9+16];
        ld.global.nc.v4.f32 {%f19, %f20, %f21, %f22}, [%rd9+32];
        ld.global.nc.v4.f32 {%f25, %f26, %f27, %f28}, [%rd9+48];
        ld.global.nc.u32    %r48,                     [%rd9+76];
        and.b32 %r49, %r48, 0xFFFF;
        cvt.rzi.s32.f32 %rs1, %f26; mov.b32 %rs5, %r18; sub.s32 %rs1, %rs1, %rs5;
        cvt.rzi.s32.f32 %rs2, %f28; sub.s32 %rs2, %rs2, %rs5;
        cvt.rzi.s32.f32 %rs3, %f27; mov.b32 %rs5, %r19; sub.s32 %rs3, %rs3, %rs5;
        mov.b32 %rs4, %r49; sub.s32 %rs4, %rs4, %rs5;
        setp.le.s32 %p1, %rs1, 15; setp.ge.s32 %p2, %rs2, 0; and.pred %p1, %p1, %p2;
        setp.le.s32 %p2, %rs3, 15; and.pred %p1, %p1, %p2;
        setp.ge.s32 %p2, %rs4, 0;  and.pred %p1, %p1, %p2;
        @!%p1 bra DL_A_BAR1;
        @!%p18 bra DL_A_HIZ_OK;
            min.f32 %f29, %f13, %f17; min.f32 %f29, %f29, %f21; max.f32 %f29, %f29, 0f00000000; min.f32 %f29, %f29, 0f3F800000;
            max.f32 %f30, %f13, %f17; max.f32 %f30, %f30, %f21; max.f32 %f30, %f30, 0f00000000; min.f32 %f30, %f30, 0f3F800000;
            setp.eq.u32 %p2, %r32, 1; setp.ge.f32 %p3, %f29, %f5; and.pred %p2, %p2, %p3; @%p2 bra DL_A_BAR1;
            setp.eq.u32 %p2, %r32, 3; setp.gt.f32 %p3, %f29, %f5; and.pred %p2, %p2, %p3; @%p2 bra DL_A_BAR1;
            setp.eq.u32 %p2, %r32, 4; setp.le.f32 %p3, %f30, %f4; and.pred %p2, %p2, %p3; @%p2 bra DL_A_BAR1;
            setp.eq.u32 %p2, %r32, 6; setp.lt.f32 %p3, %f30, %f4; and.pred %p2, %p2, %p3; @%p2 bra DL_A_BAR1;
DL_A_HIZ_OK:
        max.s32 %rs1, %rs1, 0; min.s32 %rs2, %rs2, 15;
        max.s32 %rs3, %rs3, 0; min.s32 %rs4, %rs4, 15;
        mov.b32 %r50, %rs1; mov.b32 %r51, %rs2; mov.b32 %r52, %rs3; mov.b32 %r53, %rs4;
        shr.u32 %r54, %r48, 31; // is_front (0/1)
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
        and.b32 %r57, %r44, 0x1FFFFFFF; or.b32 %r56, %r56, %r57;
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
        sub.f32 %f17, %f17, %f13; sub.f32 %f21, %f21, %f13;
        mov.u32 %r60, s_zinv; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f13, %f17, %f21, %f25};
        shl.b32 %r59, %r58, 2;
        mov.u32 %r60, s_tid_tl; add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r56;
        mov.u32 %r60, s_mb;     add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r55;
        shr.u32 %r50, %r50, 3; shr.u32 %r51, %r51, 3; shr.u32 %r52, %r52, 2; shr.u32 %r53, %r53, 2;
        shr.u32 %r61, %r58, 5; and.b32 %r62, %r58, 31; mov.u32 %r63, 1; shl.b32 %r62, %r63, %r62;
        setp.eq.u32 %p2, %r50, 0; setp.eq.u32 %p3, %r51, 1;
        mov.u32 %r64, %r52;
DL_A_SUB_RY:
        setp.gt.u32 %p1, %r64, %r53; @%p1 bra DL_A_BAR1;
        shl.b32 %r65, %r64, 2; add.u32 %r65, %r65, %r61; shl.b32 %r65, %r65, 2;
        mov.u32 %r66, s_sub; add.u32 %r66, %r66, %r65;
        @%p2 atom.shared.or.b32 %r67, [%r66+0], %r62;
        @%p3 atom.shared.or.b32 %r67, [%r66+8], %r62;
        add.u32 %r64, %r64, 1;
        bra DL_A_SUB_RY;

DL_A_BAR1:
    bar.sync 0;
    ld.shared.u32 %r68, [s_valid_cnt];
    setp.eq.u32 %p1, %r68, 0; @%p1 bra DL_A_NEXT_CHUNK;
    @!%p13 bra DL_A_NEXT_CHUNK;

    shl.b32 %r69, %r10, 3; mov.u32 %r70, s_sub; add.u32 %r70, %r70, %r69;
    mov.u32 %r71, 0;
DL_A_PH:
    setp.ge.u32 %p1, %r71, 2; @%p1 bra DL_A_NEXT_CHUNK;
    shl.b32 %r72, %r71, 2; add.u32 %r73, %r70, %r72; ld.shared.u32 %r74, [%r73];
    shl.b32 %r75, %r71, 5;
DL_A_TRI:
    setp.eq.u32 %p1, %r74, 0; @%p1 bra DL_A_NEXT_PH;
    brev.b32 %r76, %r74; clz.b32 %r77, %r76; add.u32 %r77, %r77, %r75;
    sub.u32 %r76, %r74, 1; and.b32 %r74, %r74, %r76;

    shl.b32 %r78, %r77, 2;
    mov.u32 %r79, s_mb; add.u32 %r79, %r79, %r78; ld.shared.u32 %r80, [%r79];
    and.b32 %r81, %r80, 15;    setp.lt.u32 %p1, %r12, %r81;
    bfe.u32 %r81, %r80, 4, 4;  setp.gt.u32 %p2, %r12, %r81; or.pred %p1, %p1, %p2;
    bfe.u32 %r81, %r80, 8, 4;  setp.lt.u32 %p2, %r13, %r81; or.pred %p1, %p1, %p2;
    bfe.u32 %r81, %r80, 12, 4; setp.gt.u32 %p2, %r13, %r81; or.pred %p1, %p1, %p2;
    @%p1 bra DL_A_TRI;

    mov.u32 %r79, s_tid_tl; add.u32 %r79, %r79, %r78; ld.shared.u32 %r82, [%r79];
    and.b32 %r87, %r82, 0x1FFFFFFF; // tid
    // Skip early only in overwrite-max-tid mode (!%p15) when already covered by a later-API-order tri of A_p!
    @%p15 bra DL_A_NO_TID_SKIP;
    setp.ne.u32 %p1, %r28, 0;
    setp.le.u32 %p2, %r87, %r29;
    and.pred %p1, %p1, %p2;
    @%p1 bra DL_A_TRI;
DL_A_NO_TID_SKIP:

    shl.b32 %r83, %r77, 4;
    mov.u32 %r79, s_e0; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f41, %f38, %f40; neg.f32 %f42, %f41; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f41, %f37, %f39, %f41; add.rn.f32 %f41, %f41, %f42;
    and.b32 %r84, %r82, 0x20000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f41, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f41, 0f00000000;
    @%p2  bra DL_A_TRI;

    mov.u32 %r79, s_e1; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f43, %f38, %f40; neg.f32 %f42, %f43; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f43, %f37, %f39, %f43; add.rn.f32 %f43, %f43, %f42;
    and.b32 %r84, %r82, 0x40000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f43, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f43, 0f00000000;
    @%p2  bra DL_A_TRI;

    mov.u32 %r79, s_e2; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f44, %f38, %f40; neg.f32 %f42, %f44; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f44, %f37, %f39, %f44; add.rn.f32 %f44, %f44, %f42;
    and.b32 %r84, %r82, 0x80000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f44, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f44, 0f00000000;
    @%p2  bra DL_A_TRI;

    // Canonical depth interpolation + NaN check
    mov.u32 %r79, s_zinv; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    mul.rn.f32 %f39, %f41, %f38; mul.rn.f32 %f40, %f43, %f38;
    sub.rn.f32 %f42, 0f3F800000, %f39; sub.rn.f32 %f42, %f42, %f40;
    fma.rn.f32 %f45, %f40, %f36, %f35; fma.rn.f32 %f45, %f42, %f37, %f45;
    max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000;
    setp.ge.f32 %p1, %f45, 0f00000000; setp.le.f32 %p2, %f45, 0f3F800000; and.pred %p1, %p1, %p2;
    @!%p1 bra DL_A_TRI;

    mov.u32 %r88, 1; // dpass
    @!%p11 bra DL_A_UPD;
        setp.eq.u32 %p1, %r32, 7; selp.u32 %r88, 1, 0, %p1;
        setp.eq.u32 %p1, %r32, 1; setp.lt.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r32, 2; setp.eq.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r32, 3; setp.le.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r32, 4; setp.gt.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r32, 5; setp.ne.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r32, 6; setp.ge.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
DL_A_UPD:
    @%p15 bra DL_A_COMM_APPLY;
    mov.u32 %r28, 1;
    mov.u32 %r29, %r87;
    mov.u32 %r30, %r88;
    shr.u32 %r31, %r80, 16; and.b32 %r31, %r31, 1;
    bra DL_A_TRI;

DL_A_COMM_APPLY:
    // Commutative apply-all (KEEP/ZERO/REPLACE/INVERT/INCR_WRAP/DECR_WRAP) directly into stn_reg (%r23)!
    shr.u32 %r89, %r80, 16; and.b32 %r89, %r89, 1; // is_front
    setp.ne.u32 %p2, %r89, 0;
    ld.param.u32 %r90, [p_mark_stn_f];
    ld.param.u32 %r91, [p_mark_stn_b];
    ld.param.u32 %r92, [p_mark_stn_refs];
    selp.u32 %r90, %r90, %r91, %p2;                 // cfg
    and.b32  %r91, %r92, 255;
    shr.u32  %r92, %r92, 8; and.b32 %r92, %r92, 255;
    selp.u32 %r91, %r91, %r92, %p2;                 // ref
    selp.u32 %r92, %r34, %r35, %p2;                 // st_pass
    shr.u32  %r93, %r90, 3; and.b32 %r93, %r93, 7;  // failOp
    shr.u32  %r94, %r90, 6; and.b32 %r94, %r94, 7;  // passOp
    shr.u32  %r95, %r90, 9; and.b32 %r95, %r95, 7;  // dfailOp
    setp.ne.u32 %p3, %r88, 0;
    selp.u32 %r94, %r94, %r95, %p3;                 // dpass ? passOp : dfailOp
    setp.ne.u32 %p3, %r92, 0;
    selp.u32 %r93, %r94, %r93, %p3;                 // op
    setp.eq.u32 %p3, %r93, 0; @%p3 bra DL_A_TRI;    // KEEP -> no-op
    shr.u32  %r94, %r90, 24; and.b32 %r94, %r94, 255; // wm
    mov.u32  %r95, %r23;
    setp.eq.u32 %p3, %r93, 1; @%p3 mov.u32 %r95, 0;
    setp.eq.u32 %p3, %r93, 2; @%p3 mov.u32 %r95, %r91;
    setp.eq.u32 %p3, %r93, 5; @%p3 not.b32 %r95, %r23;
    setp.eq.u32 %p3, %r93, 6; @%p3 add.u32 %r95, %r23, 1;
    setp.eq.u32 %p3, %r93, 7; @%p3 sub.u32 %r95, %r23, 1;
    and.b32 %r95, %r95, 255;
    not.b32 %r92, %r94; and.b32 %r92, %r92, 255;
    and.b32 %r23, %r23, %r92;
    and.b32 %r95, %r95, %r94;
    or.b32  %r23, %r23, %r95;
    bra DL_A_TRI;

DL_A_NEXT_PH:
    add.u32 %r71, %r71, 1;
    bra DL_A_PH;

DL_A_NEXT_CHUNK:
    @%p16 bra DL_A_COMMIT;
    bar.sync 0;
    bra DL_A_CHUNK;

DL_A_COMMIT:
    setp.eq.u32 %p1, %r28, 0;
    @%p1 bra DL_PHASE_B;
        ld.param.u32 %r36, [p_mark_stn_f];
        ld.param.u32 %r37, [p_mark_stn_b];
        ld.param.u32 %r38, [p_mark_stn_refs];
        setp.ne.u32 %p2, %r31, 0; // best_a_front
        selp.u32 %r39, %r36, %r37, %p2; // cfg
        and.b32 %r40, %r38, 255;
        shr.u32 %r41, %r38, 8; and.b32 %r41, %r41, 255;
        selp.u32 %r40, %r40, %r41, %p2; // ref
        selp.u32 %r45, %r34, %r35, %p2; // st_pass
        shr.u32 %r46, %r39, 3; and.b32 %r46, %r46, 7; // failOp
        shr.u32 %r41, %r39, 6; and.b32 %r41, %r41, 7; // passOp
        shr.u32 %r42, %r39, 9; and.b32 %r42, %r42, 7; // dfailOp
        setp.ne.u32 %p3, %r30, 0;
        selp.u32 %r41, %r41, %r42, %p3; // dpass ? passOp : dfailOp
        setp.ne.u32 %p3, %r45, 0;
        selp.u32 %r41, %r41, %r46, %p3; // op
        shr.u32 %r42, %r39, 24; and.b32 %r42, %r42, 255; // wm
        mov.u32 %r43, %r23; // nv = old
        setp.eq.u32 %p3, %r41, 1; @%p3 mov.u32 %r43, 0;     // ZERO
        setp.eq.u32 %p3, %r41, 2; @%p3 mov.u32 %r43, %r40;  // REPLACE
        not.b32 %r44, %r42; and.b32 %r44, %r44, 255;
        and.b32 %r23, %r23, %r44;
        and.b32 %r43, %r43, %r42;
        or.b32  %r23, %r23, %r43; // updated stn_reg!

    // =========================================================================
    // PHASE B: Shade Draw B_p (did = N + cur_p) -> Early-Stencil + Depth + Emit!
    // =========================================================================
DL_PHASE_B:
    add.u32 %r36, %r7, %r27;      // did_b = N + cur_p
    shl.b32 %r36, %r36, 2;
    mov.u32 %r37, s_head; add.u32 %r37, %r37, %r36;
    ld.shared.u32 %r38, [%r37];
    setp.eq.u32 %p1, %r38, 0xFFFFFFFF;
    @%p1 bra DL_PAIR_LOOP;

    // Evaluate Shade front/back stencil test against in-register stn_reg (%r23)!
    mov.u32 %r28, 0;              // b_front_ok
    mov.u32 %r29, 0;              // b_back_ok
    @!%p13 bra DL_B_STN_RED;
        ld.param.u32 %r39, [p_shade_stn_f];
        ld.param.u32 %r40, [p_shade_stn_b];
        ld.param.u32 %r41, [p_shade_stn_refs];
        // Front test
        shr.u32 %r42, %r39, 16; and.b32 %r42, %r42, 255; // fcm
        and.b32 %r43, %r41, 255; and.b32 %r43, %r43, %r42; // fref_m
        and.b32 %r44, %r23, %r42;                           // fold_m
        and.b32 %r45, %r39, 7;                              // fop
        setp.eq.u32 %p1, %r45, 7; selp.u32 %r28, 1, 0, %p1;
        setp.eq.u32 %p1, %r45, 1; setp.lt.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r28, 1;
        setp.eq.u32 %p1, %r45, 2; setp.eq.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r28, 1;
        setp.eq.u32 %p1, %r45, 3; setp.le.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r28, 1;
        setp.eq.u32 %p1, %r45, 4; setp.gt.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r28, 1;
        setp.eq.u32 %p1, %r45, 5; setp.ne.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r28, 1;
        setp.eq.u32 %p1, %r45, 6; setp.ge.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r28, 1;
        // Back test
        shr.u32 %r42, %r40, 16; and.b32 %r42, %r42, 255;
        shr.u32 %r43, %r41, 8;  and.b32 %r43, %r43, 255; and.b32 %r43, %r43, %r42;
        and.b32 %r44, %r23, %r42;
        and.b32 %r45, %r40, 7;
        setp.eq.u32 %p1, %r45, 7; selp.u32 %r29, 1, 0, %p1;
        setp.eq.u32 %p1, %r45, 1; setp.lt.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r29, 1;
        setp.eq.u32 %p1, %r45, 2; setp.eq.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r29, 1;
        setp.eq.u32 %p1, %r45, 3; setp.le.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r29, 1;
        setp.eq.u32 %p1, %r45, 4; setp.gt.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r29, 1;
        setp.eq.u32 %p1, %r45, 5; setp.ne.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r29, 1;
        setp.eq.u32 %p1, %r45, 6; setp.ge.u32 %p2, %r43, %r44; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r29, 1;

DL_B_STN_RED:
    or.b32 %r42, %r28, %r29;
    setp.ne.u32 %p14, %r42, 0;    // px_b_ok
    // Per-pair shade depth test enable bit (cur_p in %r27) -> %p17
    ld.param.u64 %rd12, [p_shade_dtest_mask];
    shr.b64 %rd12, %rd12, %r27;
    and.b64 %rd12, %rd12, 1;
    setp.ne.u64 %p17, %rd12, 0;
    setp.eq.u32 %p1, %r9, 0;
    @%p1 st.shared.u32 [s_any_pass], 0;
    @%p1 st.shared.u32 [s_cur_node], %r38;
    bar.sync 0;
    redux.sync.or.b32 %r43, %r42, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0; setp.ne.u32 %p2, %r43, 0; and.pred %p1, %p1, %p2;
    @%p1 atom.shared.or.b32 %r44, [s_any_pass], 1;
    bar.sync 0;
    ld.shared.u32 %r43, [s_any_pass];
    setp.eq.u32 %p1, %r43, 0;
    @%p1 bra DL_PAIR_LOOP;        // Tile-wide Early-Stencil Skip!

DL_B_CHUNK:
    setp.ne.u32 %p1, %r9, 0; @%p1 bra DL_B_CLRSUB;
        mov.u32 %r40, 0;
        ld.shared.u32 %r41, [s_cur_node];
DL_B_POP:
        setp.eq.u32 %p2, %r41, 0xFFFFFFFF;
        setp.ge.u32 %p3, %r40, 64; or.pred %p2, %p2, %p3;
        @%p2 bra DL_B_POP_DONE;
        shl.b32 %r42, %r41, 2;
        mov.u32 %r43, s_tids; add.u32 %r43, %r43, %r42; ld.shared.u32 %r44, [%r43];
        shl.b32 %r45, %r40, 2;
        mov.u32 %r46, s_list_tids; add.u32 %r46, %r46, %r45; st.shared.u32 [%r46], %r44;
        mov.u32 %r43, s_next; add.u32 %r43, %r43, %r42; ld.shared.u32 %r41, [%r43];
        add.u32 %r40, %r40, 1;
        bra DL_B_POP;
DL_B_POP_DONE:
        st.shared.u32 [s_cur_node], %r41;
        st.shared.u32 [s_batch_cnt], %r40;
        st.shared.u32 [s_valid_cnt], 0;
DL_B_CLRSUB:
    setp.lt.u32 %p1, %r9, 16; @!%p1 bra DL_B_BAR0;
        shl.b32 %r42, %r9, 2; mov.u32 %r43, s_sub; add.u32 %r43, %r43, %r42; st.shared.u32 [%r43], 0;
DL_B_BAR0:
    bar.sync 0;
    ld.shared.u32 %r40, [s_batch_cnt];
    ld.shared.u32 %r41, [s_cur_node];
    setp.eq.u32 %p16, %r41, 0xFFFFFFFF; // last chunk of B_p (skip redundant 2nd barrier+pop!)
    setp.eq.u32 %p1, %r40, 0;
    @%p1 bra DL_PAIR_LOOP;

    setp.ge.u32 %p1, %r9, %r40; @%p1 bra DL_B_BAR1;
        shl.b32 %r42, %r9, 2; mov.u32 %r43, s_list_tids; add.u32 %r43, %r43, %r42;
        ld.shared.u32 %r44, [%r43]; // tid
        mul.wide.u32 %rd9, %r44, 80; add.u64 %rd9, %rd1, %rd9;
        ld.global.nc.v4.f32 {%f11, %f12, %f13, %f14}, [%rd9+0];
        ld.global.nc.v4.f32 {%f15, %f16, %f17, %f18}, [%rd9+16];
        ld.global.nc.v4.f32 {%f19, %f20, %f21, %f22}, [%rd9+32];
        ld.global.nc.v4.f32 {%f25, %f26, %f27, %f28}, [%rd9+48];
        ld.global.nc.u32    %r48,                     [%rd9+76];
        and.b32 %r49, %r48, 0xFFFF;
        cvt.rzi.s32.f32 %rs1, %f26; mov.b32 %rs5, %r18; sub.s32 %rs1, %rs1, %rs5;
        cvt.rzi.s32.f32 %rs2, %f28; sub.s32 %rs2, %rs2, %rs5;
        cvt.rzi.s32.f32 %rs3, %f27; mov.b32 %rs5, %r19; sub.s32 %rs3, %rs3, %rs5;
        mov.b32 %rs4, %r49; sub.s32 %rs4, %rs4, %rs5;
        setp.le.s32 %p1, %rs1, 15; setp.ge.s32 %p2, %rs2, 0; and.pred %p1, %p1, %p2;
        setp.le.s32 %p2, %rs3, 15; and.pred %p1, %p1, %p2;
        setp.ge.s32 %p2, %rs4, 0;  and.pred %p1, %p1, %p2;
        @!%p1 bra DL_B_BAR1;
        and.pred %p2, %p17, %p19;
        @!%p2 bra DL_B_HIZ_OK;
            min.f32 %f29, %f13, %f17; min.f32 %f29, %f29, %f21; max.f32 %f29, %f29, 0f00000000; min.f32 %f29, %f29, 0f3F800000;
            max.f32 %f30, %f13, %f17; max.f32 %f30, %f30, %f21; max.f32 %f30, %f30, 0f00000000; min.f32 %f30, %f30, 0f3F800000;
            setp.eq.u32 %p2, %r33, 1; setp.ge.f32 %p3, %f29, %f5; and.pred %p2, %p2, %p3; @%p2 bra DL_B_BAR1;
            setp.eq.u32 %p2, %r33, 3; setp.gt.f32 %p3, %f29, %f5; and.pred %p2, %p2, %p3; @%p2 bra DL_B_BAR1;
            setp.eq.u32 %p2, %r33, 4; setp.le.f32 %p3, %f30, %f4; and.pred %p2, %p2, %p3; @%p2 bra DL_B_BAR1;
            setp.eq.u32 %p2, %r33, 6; setp.lt.f32 %p3, %f30, %f4; and.pred %p2, %p2, %p3; @%p2 bra DL_B_BAR1;
DL_B_HIZ_OK:
        max.s32 %rs1, %rs1, 0; min.s32 %rs2, %rs2, 15;
        max.s32 %rs3, %rs3, 0; min.s32 %rs4, %rs4, 15;
        mov.b32 %r50, %rs1; mov.b32 %r51, %rs2; mov.b32 %r52, %rs3; mov.b32 %r53, %rs4;
        shr.u32 %r54, %r48, 31; // is_front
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
        and.b32 %r57, %r44, 0x1FFFFFFF; or.b32 %r56, %r56, %r57;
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
        sub.f32 %f17, %f17, %f13; sub.f32 %f21, %f21, %f13;
        mov.u32 %r60, s_zinv; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f13, %f17, %f21, %f25};
        shl.b32 %r59, %r58, 2;
        mov.u32 %r60, s_tid_tl; add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r56;
        mov.u32 %r60, s_mb;     add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r55;
        shr.u32 %r50, %r50, 3; shr.u32 %r51, %r51, 3; shr.u32 %r52, %r52, 2; shr.u32 %r53, %r53, 2;
        shr.u32 %r61, %r58, 5; and.b32 %r62, %r58, 31; mov.u32 %r63, 1; shl.b32 %r62, %r63, %r62;
        setp.eq.u32 %p2, %r50, 0; setp.eq.u32 %p3, %r51, 1;
        mov.u32 %r64, %r52;
DL_B_SUB_RY:
        setp.gt.u32 %p1, %r64, %r53; @%p1 bra DL_B_BAR1;
        shl.b32 %r65, %r64, 2; add.u32 %r65, %r65, %r61; shl.b32 %r65, %r65, 2;
        mov.u32 %r66, s_sub; add.u32 %r66, %r66, %r65;
        @%p2 atom.shared.or.b32 %r67, [%r66+0], %r62;
        @%p3 atom.shared.or.b32 %r67, [%r66+8], %r62;
        add.u32 %r64, %r64, 1;
        bra DL_B_SUB_RY;

DL_B_BAR1:
    bar.sync 0;
    ld.shared.u32 %r68, [s_valid_cnt];
    setp.eq.u32 %p1, %r68, 0; @%p1 bra DL_B_NEXT_CHUNK;
    @!%p14 bra DL_B_NEXT_CHUNK;

    shl.b32 %r69, %r10, 3; mov.u32 %r70, s_sub; add.u32 %r70, %r70, %r69;
    mov.u32 %r71, 0;
DL_B_PH:
    setp.ge.u32 %p1, %r71, 2; @%p1 bra DL_B_NEXT_CHUNK;
    shl.b32 %r72, %r71, 2; add.u32 %r73, %r70, %r72; ld.shared.u32 %r74, [%r73];
    shl.b32 %r75, %r71, 5;
DL_B_TRI:
    setp.eq.u32 %p1, %r74, 0; @%p1 bra DL_B_NEXT_PH;
    brev.b32 %r76, %r74; clz.b32 %r77, %r76; add.u32 %r77, %r77, %r75;
    sub.u32 %r76, %r74, 1; and.b32 %r74, %r74, %r76;

    shl.b32 %r78, %r77, 2;
    mov.u32 %r79, s_mb; add.u32 %r79, %r79, %r78; ld.shared.u32 %r80, [%r79];
    and.b32 %r81, %r80, 15;    setp.lt.u32 %p1, %r12, %r81;
    bfe.u32 %r81, %r80, 4, 4;  setp.gt.u32 %p2, %r12, %r81; or.pred %p1, %p1, %p2;
    bfe.u32 %r81, %r80, 8, 4;  setp.lt.u32 %p2, %r13, %r81; or.pred %p1, %p1, %p2;
    bfe.u32 %r81, %r80, 12, 4; setp.gt.u32 %p2, %r13, %r81; or.pred %p1, %p1, %p2;
    @%p1 bra DL_B_TRI;

    // Face-specific stencil check!
    and.b32 %r81, %r80, 65536;
    setp.ne.u32 %p1, %r81, 0;
    selp.u32 %r81, %r28, %r29, %p1;
    setp.eq.u32 %p1, %r81, 0;
    @%p1 bra DL_B_TRI;

    mov.u32 %r79, s_tid_tl; add.u32 %r79, %r79, %r78; ld.shared.u32 %r82, [%r79];
    shl.b32 %r83, %r77, 4;

    mov.u32 %r79, s_e0; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f41, %f38, %f40; neg.f32 %f42, %f41; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f41, %f37, %f39, %f41; add.rn.f32 %f41, %f41, %f42;
    and.b32 %r84, %r82, 0x20000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f41, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f41, 0f00000000;
    @%p2  bra DL_B_TRI;

    mov.u32 %r79, s_e1; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f43, %f38, %f40; neg.f32 %f42, %f43; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f43, %f37, %f39, %f43; add.rn.f32 %f43, %f43, %f42;
    and.b32 %r84, %r82, 0x40000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f43, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f43, 0f00000000;
    @%p2  bra DL_B_TRI;

    mov.u32 %r79, s_e2; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    sub.f32 %f39, %f7, %f36; sub.f32 %f40, %f6, %f35;
    mul.rn.f32 %f44, %f38, %f40; neg.f32 %f42, %f44; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f44, %f37, %f39, %f44; add.rn.f32 %f44, %f44, %f42;
    and.b32 %r84, %r82, 0x80000000; setp.ne.u32 %p1, %r84, 0;
    @%p1  setp.lt.f32 %p2, %f44, 0f00000000;
    @!%p1 setp.le.f32 %p2, %f44, 0f00000000;
    @%p2  bra DL_B_TRI;

    mov.u32 %r79, s_zinv; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    mul.rn.f32 %f39, %f41, %f38; mul.rn.f32 %f40, %f43, %f38;
    sub.rn.f32 %f42, 0f3F800000, %f39; sub.rn.f32 %f42, %f42, %f40;
    fma.rn.f32 %f45, %f40, %f36, %f35; fma.rn.f32 %f45, %f42, %f37, %f45;
    max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000;
    setp.ge.f32 %p1, %f45, 0f00000000; setp.le.f32 %p2, %f45, 0f3F800000; and.pred %p1, %p1, %p2;
    @!%p1 bra DL_B_TRI;

    @!%p17 bra DL_B_EMIT;
        setp.eq.u32 %p1, %r33, 7; selp.u32 %r88, 1, 0, %p1;
        setp.eq.u32 %p1, %r33, 1; setp.lt.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r33, 2; setp.eq.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r33, 3; setp.le.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r33, 4; setp.gt.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r33, 5; setp.ne.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r33, 6; setp.ge.f32 %p2, %f45, %f3; and.pred %p1, %p1, %p2; @%p1 mov.u32 %r88, 1;
        setp.eq.u32 %p1, %r88, 0;
        @%p1 bra DL_B_TRI;

DL_B_EMIT:
    setp.ge.u32 %p1, %r24, %r8;
    @%p1 bra DL_B_TRI;
        and.b32 %r87, %r82, 0x1FFFFFFF; // tid
        mov.u32 %r88, 0;
        mov.b64 %rd9, {%r87, %r88};
        mul.wide.u32 %rd10, %r24, %r16;
        cvt.u64.u32  %rd11, %r20;
        add.u64 %rd10, %rd10, %rd11;
        shl.b64 %rd10, %rd10, 3;
        add.u64 %rd10, %rd4, %rd10;
        st.global.u64 [%rd10], %rd9;
        add.u32 %r24, %r24, 1;
        bra DL_B_TRI;

DL_B_NEXT_PH:
    add.u32 %r71, %r71, 1;
    bra DL_B_PH;

DL_B_NEXT_CHUNK:
    @%p16 bra DL_PAIR_LOOP;
    bar.sync 0;
    bra DL_B_CHUNK;

    // =========================================================================
    // TILE EPILOGUE: Single stencil writeback + tile cleanup + shade compaction
    // =========================================================================
DL_TILE_EPILOGUE:
    setp.ne.u32 %p1, %r23, %r22;
    and.pred %p1, %p1, %p13;
    @!%p1 bra DL_SHADE_RED;
        mul.wide.u32 %rd9, %r20, 4;
        add.u64 %rd9, %rd6, %rd9;
        st.global.u32 [%rd9], %r23;

DL_SHADE_RED:
    setp.ne.u32 %p1, %r24, 0;
    and.pred %p1, %p1, %p13;
    selp.u32 %r36, 1, 0, %p1;
    redux.sync.or.b32 %r37, %r36, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0; setp.ne.u32 %p2, %r37, 0; and.pred %p1, %p1, %p2;
    @%p1 atom.shared.or.b32 %r38, [s_any_shade], 1;
    bar.sync 0;

    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra DL_NEXT_TILE;
        // Self-clean tile_counts[tile_id] and active flag
        mul.wide.u32 %rd9, %r17, 4; add.u64 %rd9, %rd2, %rd9;
        st.global.u32 [%rd9], 0;
        @%p10 bra DL_EMIT_TILE;
        ld.param.u32 %r36, [p_meta_idx];
        add.u32 %r36, %r36, 8; add.u32 %r36, %r36, %r17;
        mul.wide.u32 %rd9, %r36, 4; add.u64 %rd9, %rd2, %rd9;
        st.global.u32 [%rd9], 0;
DL_EMIT_TILE:
        ld.shared.u32 %r37, [s_any_shade];
        setp.eq.u32 %p1, %r37, 0;
        @%p1 bra DL_NEXT_TILE;
        // Compact surviving shade tile into active_tiles[num_tiles + slot] & disp_cmds[4200]
        atom.global.add.u32 %r38, [%rd8+16800], 1;
        add.u32 %r39, %r5, %r38;
        mul.wide.u32 %rd9, %r39, 4; add.u64 %rd9, %rd7, %rd9;
        st.global.u32 [%rd9], %r17;

DL_NEXT_TILE:
    bar.sync 0;
    bra DL_WS_LOOP;

DL_EXIT:
    ret;
}
)PTX";

static bool compile_stn_module(SmDevice* dev, const char* name, const char* ptx, VkCuModuleNVX* out_mod) {
    return sm_hopper_compile_ptx_module(dev, name, ptx, out_mod);
}

} // namespace

bool sm_hopper_init_stencil(SmDevice* dev) {
    auto& H = dev->hopper;
    if (!dev->fn.CreateCuModuleNVX || !dev->fn.CreateCuFunctionNVX || !dev->fn.CmdCuLaunchKernelNVX) return false;
    bool ok1 = false, ok2 = false, ok3 = false;
    if (compile_stn_module(dev, "small_stencil_only", kPtxSmallStencilOnly, &H.mod_small_stn)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_small_stn, "hopper_small_stencil_only"};
        ok1 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_small_stn) == VK_SUCCESS);
    }
    if (compile_stn_module(dev, "dpx_fine_stencil", kPtxDpxFineStencil, &H.mod_fine_stn)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_fine_stn, "hopper_dpx_fine_stencil"};
        ok2 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_fine_stn) == VK_SUCCESS);
    }
    if (compile_stn_module(dev, "deferred_light_fine", kPtxDeferredLightFine, &H.mod_def_light)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_def_light, "hopper_deferred_light_fine"};
        ok3 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_def_light) == VK_SUCCESS);
    }
    return ok1 || ok2 || ok3;
}

void sm_hopper_destroy_stencil(SmDevice* dev) {
    auto& H = dev->hopper;
    auto dfn = [&](VkCuFunctionNVX& f) {
        if (f && dev->fn.DestroyCuFunctionNVX) { dev->fn.DestroyCuFunctionNVX(dev->real_dev, f, nullptr); f = VK_NULL_HANDLE; }
    };
    auto dmod = [&](VkCuModuleNVX& m) {
        if (m && dev->fn.DestroyCuModuleNVX) { dev->fn.DestroyCuModuleNVX(dev->real_dev, m, nullptr); m = VK_NULL_HANDLE; }
    };
    dfn(H.fn_small_stn);  dmod(H.mod_small_stn);
    dfn(H.fn_fine_stn);   dmod(H.mod_fine_stn);
    dfn(H.fn_def_light);  dmod(H.mod_def_light);
}

bool sm_hopper_try_small_stencil_only(SmCommandBuffer* scb,
                                      uint64_t clip_verts_bda,
                                      uint64_t depth_bda,
                                      uint64_t stencil_bda,
                                      uint32_t tri_count,
                                      uint32_t vert_stride_vec4,
                                      uint32_t W, uint32_t H_px,
                                      uint32_t tx, uint32_t ty,
                                      uint32_t flags,
                                      uint32_t flags2,
                                      float vp_x, float vp_y, float vp_w, float vp_h,
                                      float vp_min_d, float vp_max_d,
                                      int32_t sc_x0, int32_t sc_y0, int32_t sc_x1, int32_t sc_y1,
                                      float min_db, float max_db,
                                      uint32_t stn_front_cfg,
                                      uint32_t stn_back_cfg,
                                      uint32_t stn_refs,
                                      uint32_t stn_flags) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    static const bool kNoSmallStn = (getenv("SMRAST_HOPPER_NO_SMALL_STN") != nullptr);
    if (kNoSmallStn || !H.ready || !H.fn_small_stn) return false;
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    if (tri_count == 0u || tri_count > 12u) return false;
    if (clip_verts_bda == 0 || stencil_bda == 0) return false;
    if (((flags & (8u | 262144u)) != 0u) && depth_bda == 0) return false;
    if (tx == 0u || ty == 0u) return false;

    uint32_t grid_ctas = std::min<uint32_t>(std::max(1u, H.sm_count * 4u), tx * ty);
    const void* params[] = {
        &clip_verts_bda, &depth_bda, &stencil_bda,
        &tri_count, &vert_stride_vec4, &W, &H_px, &tx, &ty,
        &flags, &flags2,
        &vp_x, &vp_y, &vp_w, &vp_h, &vp_min_d, &vp_max_d,
        &sc_x0, &sc_y0, &sc_x1, &sc_y1,
        &min_db, &max_db,
        &stn_front_cfg, &stn_back_cfg, &stn_refs, &stn_flags
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_small_stn,
                         grid_ctas, 1, 1, 256, 1, 1, 0, 27, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.small_stencil_only.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_fine_stencil(SmCommandBuffer* scb,
                                uint64_t tris_bda,
                                uint64_t tile_counts_bda,
                                uint64_t tile_bins_bda,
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
                                uint32_t launch_wgs) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    static const bool kNoFineStn = (getenv("SMRAST_HOPPER_NO_FINE_STN") != nullptr);
    if (kNoFineStn || !H.ready || !H.fn_fine_stn || !H.use_dpx_fine) return false;
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    bool direct_2d = (flags & 32768u) != 0u;
    bool pers_ws   = (flags2 & 4u) != 0u;
    if (!pers_ws && !direct_2d) return false; // non-persistent indirect uses Vulkan fallback
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 ||
        active_tiles_bda == 0 || disp_cmds_bda == 0 || stencil_bda == 0) return false;
    if (((flags & (8u | 262144u)) != 0u) && depth_bda == 0) return false;
    if (tx == 0u || ty == 0u) return false;

    uint32_t gx = direct_2d ? tx : 1u;
    uint32_t gy = direct_2d ? ty : 1u;
    if (pers_ws) {
        uint32_t cap = std::max(launch_wgs, H.sm_count * 4u);
        gx = std::min<uint32_t>(cap, std::max<uint32_t>(1u, tx * ty));
        gy = 1u;
    }
    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &depth_bda,
        &active_tiles_bda, &disp_cmds_bda, &stencil_bda,
        &W, &H_px, &tx, &max_tris_per_tile, &flags, &ty,
        &min_db, &max_db, &flags2, &meta_idx,
        &stn_front_cfg, &stn_back_cfg, &stn_refs, &stn_flags
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_fine_stn,
                         gx, gy, 1, 256, 1, 1, 0, 21, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.dpx_fine_stencil.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_deferred_light_fine(SmCommandBuffer* scb,
                                       uint64_t tris_bda,
                                       uint64_t tile_counts_bda,
                                       uint64_t tile_bins_bda,
                                       uint64_t vis_bda,
                                       uint64_t depth_bda,
                                       uint64_t stencil_bda,
                                       uint64_t active_tiles_bda,
                                       uint64_t disp_cmds_bda,
                                       uint32_t W, uint32_t H_px,
                                       uint32_t tx, uint32_t ty,
                                       uint32_t max_tris_per_tile,
                                       uint32_t meta_idx,
                                       uint32_t num_pairs,
                                       uint32_t max_layers,
                                       uint32_t dop_packed,
                                       uint32_t mark_stn_f,
                                       uint32_t mark_stn_b,
                                       uint32_t mark_stn_refs,
                                       uint32_t shade_stn_f,
                                       uint32_t shade_stn_b,
                                       uint32_t shade_stn_refs,
                                       uint64_t shade_dtest_mask,
                                       uint32_t launch_wgs) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (!H.ready || !H.fn_def_light || !H.use_dpx_fine) return false;
    if (num_pairs == 0u || num_pairs > 64u || max_layers == 0u || max_layers > 63u) return false;
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 ||
        vis_bda == 0 || stencil_bda == 0 || active_tiles_bda == 0 || disp_cmds_bda == 0) return false;
    if ((((dop_packed & 768u) != 0u) || shade_dtest_mask != 0ULL) && depth_bda == 0) return false;
    if (tx == 0u || ty == 0u) return false;

    static const bool kPersEnvDL = (getenv("SMRAST_PERSISTENT_WGS") != nullptr);
    uint32_t cap = kPersEnvDL ? std::max(1u, launch_wgs) : std::max(launch_wgs, H.sm_count * 4u);
    uint32_t gx = std::min<uint32_t>(cap, std::max<uint32_t>(1u, tx * ty));
    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda,
        &stencil_bda, &active_tiles_bda, &disp_cmds_bda,
        &W, &H_px, &tx, &ty, &max_tris_per_tile, &meta_idx,
        &num_pairs, &max_layers, &dop_packed,
        &mark_stn_f, &mark_stn_b, &mark_stn_refs,
        &shade_stn_f, &shade_stn_b, &shade_stn_refs,
        &shade_dtest_mask
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_def_light,
                         gx, 1, 1, 256, 1, 1, 0, 24, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.def_light_fine.fetch_add(1, std::memory_order_relaxed);
    return true;
}
