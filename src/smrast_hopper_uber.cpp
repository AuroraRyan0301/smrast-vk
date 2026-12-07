// smrast_hopper_uber.cpp — Full Indirect Mega-Batch + BDA Index Reuse + Near/Far Clip +
// CuRast Micro-Tri + Sense-Reversing GPU Grid Barrier + Fine + Nanite 64-Mat Classifier / Fused Depth+HiZ
// Native NVIDIA Hopper sm_90a PTX 8.2 Single-Launch Co-Resident Persistent Uber-Kernel.

#include "smrast_internal.h"
#include "smrast_hopper_ptx.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <dlfcn.h>

static const char* kPtxUberMegaBinFine = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

// ============================================================================
// Device Helper 1: Raw BDA Index Read (u8 / u16 / u32)
// ============================================================================
.func (.reg .u32 r_val) sm_read_bda_idx(
    .reg .u64 base_ptr,
    .reg .u32 byte_off,
    .reg .u32 elem_idx,
    .reg .u32 idx_type
)
{
    .reg .u64 %rd<4>;
    .reg .u32 %r<6>;
    .reg .pred %p<4>;

    setp.eq.u32 %p1, idx_type, 1; // u16
    @!%p1 bra CHK_U8;
    shl.b32 %r1, elem_idx, 1;
    add.u32 %r1, %r1, byte_off;
    cvt.u64.u32 %rd1, %r1;
    add.u64 %rd1, base_ptr, %rd1;
    ld.global.nc.u16 r_val, [%rd1];
    ret;

CHK_U8:
    setp.eq.u32 %p2, idx_type, 3; // u8
    @!%p2 bra DO_U32;
    add.u32 %r1, elem_idx, byte_off;
    cvt.u64.u32 %rd1, %r1;
    add.u64 %rd1, base_ptr, %rd1;
    ld.global.nc.u8 r_val, [%rd1];
    ret;

DO_U32:
    shl.b32 %r1, elem_idx, 2;
    add.u32 %r1, %r1, byte_off;
    cvt.u64.u32 %rd1, %r1;
    add.u64 %rd1, base_ptr, %rd1;
    ld.global.nc.u32 r_val, [%rd1];
    ret;
}

// ============================================================================
// Device Helper 2: Interpolate All Vertex Attributes for Near-Plane Clipped Vertex
// ============================================================================
.func sm_emit_interp_vert(
    .reg .u64 clip_verts_ptr,
    .reg .u32 vert_stride_v4,
    .reg .u32 dst_v,
    .reg .u32 ia,
    .reg .u32 ib,
    .reg .f32 t
)
{
    .reg .u64 %rd<6>;
    .reg .u32 %r<8>;
    .reg .f32 %f<16>;
    .reg .pred %p<2>;

    shl.b32 %r1, vert_stride_v4, 4; // bytes per vertex
    mul.wide.u32 %rd1, dst_v, %r1; add.u64 %rd1, clip_verts_ptr, %rd1;
    mul.wide.u32 %rd2, ia,    %r1; add.u64 %rd2, clip_verts_ptr, %rd2;
    mul.wide.u32 %rd3, ib,    %r1; add.u64 %rd3, clip_verts_ptr, %rd3;
    mov.u32 %r2, 0;

IV_LOOP:
    setp.ge.u32 %p1, %r2, vert_stride_v4;
    @%p1 bra IV_DONE;
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd2];
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd3];
    mov.b32 %r3, %f1; mov.b32 %r4, %f5; setp.eq.u32 %p1, %r3, %r4;
    sub.f32 %f9,  %f5, %f1; fma.rn.f32 %f1, %f9,  t, %f1; mov.b32 %r5, %f1; selp.u32 %r3, %r3, %r5, %p1; mov.b32 %f1, %r3;
    mov.b32 %r3, %f2; mov.b32 %r4, %f6; setp.eq.u32 %p1, %r3, %r4;
    sub.f32 %f10, %f6, %f2; fma.rn.f32 %f2, %f10, t, %f2; mov.b32 %r5, %f2; selp.u32 %r3, %r3, %r5, %p1; mov.b32 %f2, %r3;
    mov.b32 %r3, %f3; mov.b32 %r4, %f7; setp.eq.u32 %p1, %r3, %r4;
    sub.f32 %f11, %f7, %f3; fma.rn.f32 %f3, %f11, t, %f3; mov.b32 %r5, %f3; selp.u32 %r3, %r3, %r5, %p1; mov.b32 %f3, %r3;
    mov.b32 %r3, %f4; mov.b32 %r4, %f8; setp.eq.u32 %p1, %r3, %r4;
    sub.f32 %f12, %f8, %f4; fma.rn.f32 %f4, %f12, t, %f4; mov.b32 %r5, %f4; selp.u32 %r3, %r3, %r5, %p1; mov.b32 %f4, %r3;
    st.global.v4.f32 [%rd1], {%f1, %f2, %f3, %f4};
    add.u64 %rd1, %rd1, 16;
    add.u64 %rd2, %rd2, 16;
    add.u64 %rd3, %rd3, 16;
    add.u32 %r2, %r2, 1;
    bra IV_LOOP;

IV_DONE:
    ret;
}

// ============================================================================
// Device Helper 3: Full Triangle Setup + DPX 3-way AABB + DepthBias +
//                  CuRast Micro-Tri L1/L2 Atomic + Hi-Z Pre-Cull + Coarse Binning
// ============================================================================
.func sm_process_tri(
    .reg .u64 tris_ptr,
    .reg .u64 tile_counts_ptr,
    .reg .u64 tile_bins_ptr,
    .reg .u64 vis_ptr,
    .reg .u64 depth_ptr,
    .reg .u64 active_tiles_ptr,
    .reg .u64 tile_hiz_ptr,
    .reg .u64 disp_cmds_ptr,
    .reg .u32 gtid,
    .reg .u32 prim_id,
    .reg .u32 draw_id12,
    .reg .u32 i0,
    .reg .u32 i1,
    .reg .u32 i2,
    .reg .f32 c0x, .reg .f32 c0y, .reg .f32 c0z, .reg .f32 c0w,
    .reg .f32 c1x, .reg .f32 c1y, .reg .f32 c1z, .reg .f32 c1w,
    .reg .f32 c2x, .reg .f32 c2y, .reg .f32 c2z, .reg .f32 c2w,
    .reg .u32 width,
    .reg .u32 tiles_x,
    .reg .u32 tiles_y,
    .reg .u32 max_tris_per_tile,
    .reg .u32 g_flags,
    .reg .u32 g_flags2,
    .reg .f32 vp_x, .reg .f32 vp_y, .reg .f32 vp_w, .reg .f32 vp_h,
    .reg .f32 vp_min_d, .reg .f32 vp_dz,
    .reg .s32 sc_x0, .reg .s32 sc_y0, .reg .s32 sc_x1m1, .reg .s32 sc_y1m1,
    .reg .f32 dbias_const, .reg .f32 dbias_slope, .reg .f32 dbias_clamp,
    .reg .f32 min_db, .reg .f32 max_db,
    .reg .u32 meta_idx,
    .reg .u32 sb_cnt, .reg .u32 sb_tb, .reg .u32 sb_e0, .reg .u32 sb_e1,
    .reg .u32 sb_e2, .reg .u32 sb_zh, .reg .u32 sb_tid
)
{
    .reg .u64 %rd<12>;
    .reg .u32 %r<44>;
    .reg .s32 %s<18>;
    .reg .f32 %f<58>;
    .reg .pred %p<18>;

    // w > 1e-6 check
    setp.gt.f32 %p1, c0w, 0f358637BD;
    setp.gt.f32 %p2, c1w, 0f358637BD; and.pred %p1, %p1, %p2;
    setp.gt.f32 %p2, c2w, 0f358637BD; and.pred %p1, %p1, %p2;
    @!%p1 bra PT_RET;

    // Frustum trivial rejection
    neg.f32 %f1, c0w; neg.f32 %f2, c1w; neg.f32 %f3, c2w;
    setp.lt.f32 %p1, c0x, %f1; setp.lt.f32 %p2, c1x, %f2; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, c2x, %f3; and.pred %p1, %p1, %p2; @%p1 bra PT_RET;
    setp.gt.f32 %p1, c0x, c0w; setp.gt.f32 %p2, c1x, c1w; and.pred %p1, %p1, %p2; setp.gt.f32 %p2, c2x, c2w; and.pred %p1, %p1, %p2; @%p1 bra PT_RET;
    setp.lt.f32 %p1, c0y, %f1; setp.lt.f32 %p2, c1y, %f2; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, c2y, %f3; and.pred %p1, %p1, %p2; @%p1 bra PT_RET;
    setp.gt.f32 %p1, c0y, c0w; setp.gt.f32 %p2, c1y, c1w; and.pred %p1, %p1, %p2; setp.gt.f32 %p2, c2y, c2w; and.pred %p1, %p1, %p2; @%p1 bra PT_RET;
    and.b32 %r1, g_flags, 2048; // depth_clamp
    setp.eq.u32 %p3, %r1, 0;
    @!%p3 bra PT_NO_ZREJ;
    setp.gt.f32 %p1, c0z, c0w; setp.gt.f32 %p2, c1z, c1w; and.pred %p1, %p1, %p2; setp.gt.f32 %p2, c2z, c2w; and.pred %p1, %p1, %p2; @%p1 bra PT_RET;
PT_NO_ZREJ:

    rcp.rn.f32 %f4, c0w; // invw0
    rcp.rn.f32 %f5, c1w; // invw1
    rcp.rn.f32 %f6, c2w; // invw2

    // Viewport + 8-bit subpixel snap
    mul.f32 %f7,  c0x, %f4; fma.rn.f32 %f7,  %f7,  0f3F000000, 0f3F000000; fma.rn.f32 %f7,  %f7,  vp_w, vp_x; mul.f32 %f7,  %f7,  0f43800000; cvt.rni.f32.f32 %f7,  %f7;  mul.f32 %f7,  %f7,  0f3B800000;
    mul.f32 %f8,  c0y, %f4; fma.rn.f32 %f8,  %f8,  0f3F000000, 0f3F000000; fma.rn.f32 %f8,  %f8,  vp_h, vp_y; mul.f32 %f8,  %f8,  0f43800000; cvt.rni.f32.f32 %f8,  %f8;  mul.f32 %f8,  %f8,  0f3B800000;
    mul.f32 %f9,  c1x, %f5; fma.rn.f32 %f9,  %f9,  0f3F000000, 0f3F000000; fma.rn.f32 %f9,  %f9,  vp_w, vp_x; mul.f32 %f9,  %f9,  0f43800000; cvt.rni.f32.f32 %f9,  %f9;  mul.f32 %f9,  %f9,  0f3B800000;
    mul.f32 %f10, c1y, %f5; fma.rn.f32 %f10, %f10, 0f3F000000, 0f3F000000; fma.rn.f32 %f10, %f10, vp_h, vp_y; mul.f32 %f10, %f10, 0f43800000; cvt.rni.f32.f32 %f10, %f10; mul.f32 %f10, %f10, 0f3B800000;
    mul.f32 %f11, c2x, %f6; fma.rn.f32 %f11, %f11, 0f3F000000, 0f3F000000; fma.rn.f32 %f11, %f11, vp_w, vp_x; mul.f32 %f11, %f11, 0f43800000; cvt.rni.f32.f32 %f11, %f11; mul.f32 %f11, %f11, 0f3B800000;
    mul.f32 %f12, c2y, %f6; fma.rn.f32 %f12, %f12, 0f3F000000, 0f3F000000; fma.rn.f32 %f12, %f12, vp_h, vp_y; mul.f32 %f12, %f12, 0f43800000; cvt.rni.f32.f32 %f12, %f12; mul.f32 %f12, %f12, 0f3B800000;

    mul.f32 %f13, c0z, %f4; fma.rn.f32 %f13, %f13, vp_dz, vp_min_d; // z0
    mul.f32 %f14, c1z, %f5; fma.rn.f32 %f14, %f14, vp_dz, vp_min_d; // z1
    mul.f32 %f15, c2z, %f6; fma.rn.f32 %f15, %f15, vp_dz, vp_min_d; // z2

    // Area = (s1.x - s0.x)*(s2.y - s0.y) - (s1.y - s0.y)*(s2.x - s0.x) (exact Kahan 2-FMA)
    sub.f32 %f16, %f9,  %f7;  sub.f32 %f17, %f12, %f8;
    sub.f32 %f18, %f10, %f8;  sub.f32 %f19, %f11, %f7;
    mul.rn.f32 %f20, %f18, %f19; neg.f32 %f56, %f20; fma.rn.f32 %f56, %f18, %f19, %f56;
    neg.f32 %f20, %f20; fma.rn.f32 %f21, %f16, %f17, %f20; sub.rn.f32 %f21, %f21, %f56; // area
    abs.f32 %f22, %f21;
    setp.lt.f32 %p1, %f22, 0f358637BD;
    @%p1 bra PT_RET;

    // Backface / frontface cull
    and.b32 %r2, g_flags, 4; // front_cw
    setp.gt.f32 %p1, %f21, 0f00000000;
    setp.lt.f32 %p2, %f21, 0f00000000;
    setp.ne.u32 %p3, %r2, 0;
    selp.u32 %r3, 1, 0, %p1;
    selp.u32 %r4, 1, 0, %p2;
    selp.u32 %r3, %r3, %r4, %p3; // is_front
    and.b32 %r5, g_flags, 1;
    and.b32 %r6, g_flags, 2;
    setp.ne.u32 %p1, %r5, 0; setp.eq.u32 %p2, %r3, 0; and.pred %p1, %p1, %p2; @%p1 bra PT_RET;
    setp.ne.u32 %p1, %r6, 0; setp.ne.u32 %p2, %r3, 0; and.pred %p1, %p1, %p2; @%p1 bra PT_RET;

    // Flip winding if area < 0
    setp.lt.f32 %p1, %f21, 0f00000000;
    @!%p1 bra PT_NO_FLIP;
    mov.f32 %f22, %f9;  mov.f32 %f9,  %f11; mov.f32 %f11, %f22;
    mov.f32 %f22, %f10; mov.f32 %f10, %f12; mov.f32 %f12, %f22;
    mov.f32 %f22, %f14; mov.f32 %f14, %f15; mov.f32 %f15, %f22;
    mov.f32 %f22, %f5;  mov.f32 %f5,  %f6;  mov.f32 %f6,  %f22;
    mov.u32 %r7, i1;    mov.u32 i1, i2;     mov.u32 i2, %r7;
    neg.f32 %f21, %f21;
PT_NO_FLIP:

    // HOPPER DPX 1-CYCLE 3-WAY AABB + SCISSOR CLAMP
    max.f32 %f23, %f7,  0fC9742400; min.f32 %f23, %f23, 0f49742400;
    max.f32 %f24, %f9,  0fC9742400; min.f32 %f24, %f24, 0f49742400;
    max.f32 %f25, %f11, 0fC9742400; min.f32 %f25, %f25, 0f49742400;
    cvt.rmi.s32.f32 %s1, %f23; cvt.rmi.s32.f32 %s2, %f24; cvt.rmi.s32.f32 %s3, %f25;
    vmin.s32.s32.s32.min %s4, %s1, %s2, %s3; max.s32 %s4, %s4, sc_x0; // minx
    cvt.rpi.s32.f32 %s1, %f23; cvt.rpi.s32.f32 %s2, %f24; cvt.rpi.s32.f32 %s3, %f25;
    vmax.s32.s32.s32.max %s5, %s1, %s2, %s3; min.s32 %s5, %s5, sc_x1m1; // maxx

    max.f32 %f23, %f8,  0fC9742400; min.f32 %f23, %f23, 0f49742400;
    max.f32 %f24, %f10, 0fC9742400; min.f32 %f24, %f24, 0f49742400;
    max.f32 %f25, %f12, 0fC9742400; min.f32 %f25, %f25, 0f49742400;
    cvt.rmi.s32.f32 %s1, %f23; cvt.rmi.s32.f32 %s2, %f24; cvt.rmi.s32.f32 %s3, %f25;
    vmin.s32.s32.s32.min %s6, %s1, %s2, %s3; max.s32 %s6, %s6, sc_y0; // miny
    cvt.rpi.s32.f32 %s1, %f23; cvt.rpi.s32.f32 %s2, %f24; cvt.rpi.s32.f32 %s3, %f25;
    vmax.s32.s32.s32.max %s7, %s1, %s2, %s3; min.s32 %s7, %s7, sc_y1m1; // maxy

    setp.gt.s32 %p1, %s4, %s5; @%p1 bra PT_RET;
    setp.gt.s32 %p1, %s6, %s7; @%p1 bra PT_RET;

    rcp.rn.f32 %f26, %f21; // inv_area

    // Optional Depth Bias (g_flags & 4096)
    and.b32 %r8, g_flags, 4096;
    setp.ne.u32 %p1, %r8, 0;
    @!%p1 bra PT_NO_DBIAS;
    sub.f32 %f27, %f12, %f10; mul.f32 %f27, %f27, %f13; neg.f32 %f27, %f27;
    sub.f32 %f28, %f8,  %f12; neg.f32 %f28, %f28; fma.rn.f32 %f27, %f28, %f14, %f27;
    sub.f32 %f28, %f10, %f8;  neg.f32 %f28, %f28; fma.rn.f32 %f27, %f28, %f15, %f27;
    mul.f32 %f27, %f27, %f26; abs.f32 %f27, %f27; // |dzdx|
    sub.f32 %f28, %f11, %f9;  mul.f32 %f28, %f28, %f13;
    sub.f32 %f29, %f7,  %f11; fma.rn.f32 %f28, %f29, %f14, %f28;
    sub.f32 %f29, %f9,  %f7;  fma.rn.f32 %f28, %f29, %f15, %f28;
    mul.f32 %f28, %f28, %f26; abs.f32 %f28, %f28; // |dzdy|
    max.f32 %f27, %f27, %f28;
    mov.f32 %f28, 0f33800000; // 2^-24 (D24_UNORM)
    and.b32 %r8, g_flags, 1048576; setp.ne.u32 %p2, %r8, 0;
    @%p2 mov.f32 %f28, 0f37800000; // 2^-16 (D16_UNORM)
    and.b32 %r8, g_flags, 524288;  setp.ne.u32 %p2, %r8, 0;
    @!%p2 bra PT_U_DB_GOT_R;
    abs.f32 %f28, %f13; abs.f32 %f29, %f14; max.f32 %f28, %f28, %f29;
    abs.f32 %f29, %f15; max.f32 %f28, %f28, %f29;
    mov.b32 %r8, %f28; bfe.u32 %r8, %r8, 23, 8;
    setp.gt.u32 %p1, %r8, 23;
    @%p1 sub.u32 %r8, %r8, 23;
    @%p1 shl.b32 %r8, %r8, 23;
    @!%p1 setp.ge.u32 %p2, %r8, 1;
    @!%p1 sub.u32 %r8, %r8, 1;
    @!%p1 shl.b32 %r8, 1, %r8;
    @!%p1 selp.u32 %r8, %r8, 1, %p2;
    mov.b32 %f28, %r8;
PT_U_DB_GOT_R:
    mul.f32 %f28, dbias_const, %f28;
    fma.rn.f32 %f28, dbias_slope, %f27, %f28;
    setp.gt.f32 %p2, dbias_clamp, 0f00000000;
    @!%p2 bra PT_DB_NEG;
    min.f32 %f28, %f28, dbias_clamp;
    bra PT_DB_ADD;
PT_DB_NEG:
    setp.lt.f32 %p2, dbias_clamp, 0f00000000;
    @%p2 max.f32 %f28, %f28, dbias_clamp;
PT_DB_ADD:
    add.f32 %f13, %f13, %f28;
    add.f32 %f14, %f14, %f28;
    add.f32 %f15, %f15, %f28;
PT_NO_DBIAS:

    // Tile bounds
    shr.u32 %r9,  %s4, 4; // tx0
    shr.u32 %r10, %s6, 4; // ty0
    shr.u32 %r11, %s5, 4; sub.u32 %r13, tiles_x, 1; min.u32 %r11, %r11, %r13; // tx1
    shr.u32 %r12, %s7, 4; sub.u32 %r13, tiles_y, 1; min.u32 %r12, %r12, %r13; // ty1
    setp.gt.u32 %p1, %r9,  %r11; @%p1 bra PT_RET;
    setp.gt.u32 %p1, %r10, %r12; @%p1 bra PT_RET;

    // tri_min_z, tri_max_z
    min.f32 %f30, %f13, %f14; min.f32 %f30, %f30, %f15; max.f32 %f30, %f30, 0f00000000; min.f32 %f30, %f30, 0f3F800000;
    max.f32 %f31, %f13, %f14; max.f32 %f31, %f31, %f15; max.f32 %f31, %f31, 0f00000000; min.f32 %f31, %f31, 0f3F800000;

    // Write 80B TriSetup
    mul.wide.u32 %rd1, gtid, 80; add.u64 %rd1, tris_ptr, %rd1;
    cvt.rn.f32.s32 %f32, %s4; cvt.rn.f32.s32 %f33, %s6; cvt.rn.f32.s32 %f34, %s5;
    st.global.v4.f32 [%rd1],    {%f7,  %f8,  %f13, %f4};
    st.global.v4.f32 [%rd1+16], {%f9,  %f10, %f14, %f5};
    st.global.v4.f32 [%rd1+32], {%f11, %f12, %f15, %f6};
    st.global.v4.f32 [%rd1+48], {%f26, %f32, %f33, %f34};
    and.b32 %r14, i0, 0x7FFFFF; and.b32 %r18, prim_id, 0x1FF; shl.b32 %r18, %r18, 23; or.b32 %r14, %r14, %r18;
    and.b32 %r15, i1, 0x7FFFFF; shr.u32 %r18, prim_id, 9;  and.b32 %r18, %r18, 0x1FF; shl.b32 %r18, %r18, 23; or.b32 %r15, %r15, %r18;
    and.b32 %r16, i2, 0x7FFFFF; shr.u32 %r18, prim_id, 18; and.b32 %r18, %r18, 0x1FF; shl.b32 %r18, %r18, 23; or.b32 %r16, %r16, %r18;
    and.b32 %r17, %s7, 0xFFFF;
    and.b32 %r18, draw_id12, 0xFFF; shl.b32 %r18, %r18, 16; or.b32 %r17, %r17, %r18;
    shl.b32 %r18, %r3, 31; or.b32 %r17, %r17, %r18;
    st.global.v4.u32 [%rd1+64], {%r14, %r15, %r16, %r17};

    // Decode depth/HiZ flags
    and.b32 %r19, g_flags2, 4096; // late_z
    and.b32 %r20, g_flags, 8;
    setp.ne.u32 %p4, %r20, 0; setp.eq.u32 %p5, %r19, 0; and.pred %p4, %p4, %p5; // %p4 = dtest
    shr.u32 %r21, g_flags, 4; and.b32 %r21, %r21, 7; // dop
    and.b32 %r22, g_flags, 8192;
    setp.ne.u32 %p5, %r22, 0; setp.eq.u32 %p6, %r19, 0; and.pred %p5, %p5, %p6; // %p5 = use_hiz
    and.b32 %r23, g_flags, 32768; // direct_2d
    and.b32 %r24, g_flags2, 4;    // peel_mode
    and.b32 %r25, g_flags2, 2048; // db_en

    // Canonical edges (e0: s1->s2, e1: s2->s0, e2: s0->s1) for both CuRast micro-tri & tile overlap test
    sub.f32 %f35, %f11, %f9;  sub.f32 %f36, %f12, %f10; // e0 dx, dy
    setp.lt.f32 %p6, %f10, %f12; setp.eq.f32 %p7, %f10, %f12; setp.lt.f32 %p8, %f9, %f11; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.f32 %f37, %f9,  %f11, %p6; selp.f32 %f38, %f10, %f12, %p6; // e0 ax, ay
    setp.lt.f32 %p6, %f36, 0f00000000; setp.eq.f32 %p7, %f36, 0f00000000; setp.gt.f32 %p8, %f35, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p10, %p6, %p7; // %p10 = tl0

    sub.f32 %f39, %f7,  %f11; sub.f32 %f40, %f8,  %f12; // e1 dx, dy
    setp.lt.f32 %p6, %f12, %f8; setp.eq.f32 %p7, %f12, %f8; setp.lt.f32 %p8, %f11, %f7; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.f32 %f41, %f11, %f7,  %p6; selp.f32 %f42, %f12, %f8,  %p6; // e1 ax, ay
    setp.lt.f32 %p6, %f40, 0f00000000; setp.eq.f32 %p7, %f40, 0f00000000; setp.gt.f32 %p8, %f39, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p11, %p6, %p7; // %p11 = tl1

    sub.f32 %f43, %f9,  %f7;  sub.f32 %f44, %f10, %f8;  // e2 dx, dy
    setp.lt.f32 %p6, %f8,  %f10; setp.eq.f32 %p7, %f8,  %f10; setp.lt.f32 %p8, %f7,  %f9;  and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.f32 %f45, %f7,  %f9,  %p6; selp.f32 %f46, %f8,  %f10, %p6; // e2 ax, ay
    setp.lt.f32 %p6, %f44, 0f00000000; setp.eq.f32 %p7, %f44, 0f00000000; setp.gt.f32 %p8, %f43, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p12, %p6, %p7; // %p12 = tl2

    // CuRast Micro-Triangle Fast-Path: !peel_mode && bw * bh <= 128 -> direct L1/L2 Read-Before-Atomic vis_px!
    sub.s32 %s8, %s5, %s4; add.s32 %s8, %s8, 1; // bw
    sub.s32 %s9, %s7, %s6; add.s32 %s9, %s9, 1; // bh
    mul.lo.s32 %s10, %s8, %s9;
    setp.eq.u32 %p6, %r24, 0;
    setp.le.s32 %p7, %s10, 128;
    and.pred %p6, %p6, %p7;
    @!%p6 bra PT_COARSE_BIN;

    // Micro-tri pixel rasterization directly into vis_px via atom.global.min.u64!
    setp.eq.u32 %p13, %r21, 4; setp.eq.u32 %p14, %r21, 6; or.pred %p13, %p13, %p14; // %p13 = greater_wins
    mov.u32 %r26, 0; // wrote_any
    mov.s32 %s11, %s6; // py
PT_MT_Y:
    setp.gt.s32 %p6, %s11, %s7; @%p6 bra PT_MT_DONE;
    cvt.rn.f32.s32 %f47, %s11; add.f32 %f47, %f47, 0f3F000000; // fy
    mov.s32 %s12, %s4; // px
PT_MT_X:
    setp.gt.s32 %p6, %s12, %s5; @%p6 bra PT_MT_YNEXT;
    cvt.rn.f32.s32 %f48, %s12; add.f32 %f48, %f48, 0f3F000000; // fx

    sub.f32 %f49, %f47, %f38; sub.f32 %f50, %f48, %f37; mul.rn.f32 %f51, %f36, %f50; neg.f32 %f56, %f51; fma.rn.f32 %f56, %f36, %f50, %f56; neg.f32 %f51, %f51; fma.rn.f32 %f52, %f35, %f49, %f51; sub.rn.f32 %f52, %f52, %f56;
    setp.lt.f32 %p6, %f52, 0f00000000; setp.le.f32 %p7, %f52, 0f00000000; selp.u32 %r27, 1, 0, %p6; selp.u32 %r28, 1, 0, %p7; selp.u32 %r27, %r27, %r28, %p10; setp.ne.u32 %p6, %r27, 0; @%p6 bra PT_MT_XNEXT;

    sub.f32 %f49, %f47, %f42; sub.f32 %f50, %f48, %f41; mul.rn.f32 %f51, %f40, %f50; neg.f32 %f56, %f51; fma.rn.f32 %f56, %f40, %f50, %f56; neg.f32 %f51, %f51; fma.rn.f32 %f53, %f39, %f49, %f51; sub.rn.f32 %f53, %f53, %f56;
    setp.lt.f32 %p6, %f53, 0f00000000; setp.le.f32 %p7, %f53, 0f00000000; selp.u32 %r27, 1, 0, %p6; selp.u32 %r28, 1, 0, %p7; selp.u32 %r27, %r27, %r28, %p11; setp.ne.u32 %p6, %r27, 0; @%p6 bra PT_MT_XNEXT;

    sub.f32 %f49, %f47, %f46; sub.f32 %f50, %f48, %f45; mul.rn.f32 %f51, %f44, %f50; neg.f32 %f56, %f51; fma.rn.f32 %f56, %f44, %f50, %f56; neg.f32 %f51, %f51; fma.rn.f32 %f54, %f43, %f49, %f51; sub.rn.f32 %f54, %f54, %f56;
    setp.lt.f32 %p6, %f54, 0f00000000; setp.le.f32 %p7, %f54, 0f00000000; selp.u32 %r27, 1, 0, %p6; selp.u32 %r28, 1, 0, %p7; selp.u32 %r27, %r27, %r28, %p12; setp.ne.u32 %p6, %r27, 0; @%p6 bra PT_MT_XNEXT;

    mul.f32 %f52, %f52, %f26; mul.f32 %f53, %f53, %f26;
    sub.f32 %f54, 0f3F800000, %f52; sub.f32 %f54, %f54, %f53;
    sub.f32 %f49, %f14, %f13; sub.f32 %f50, %f15, %f13;
    fma.rn.f32 %f55, %f53, %f49, %f13; fma.rn.f32 %f55, %f54, %f50, %f55;
    max.f32 %f55, %f55, 0f00000000; min.f32 %f55, %f55, 0f3F800000; // d

    mad.lo.u32 %r29, %s11, width, %s12; // pidx
    mul.wide.u32 %rd2, %r29, 4; add.u64 %rd2, depth_ptr, %rd2;
    ld.global.f32 %f49, [%rd2]; // cur_depth

    setp.ne.u32 %p6, %r25, 0;
    @!%p6 bra PT_MT_DBOK;
    setp.lt.f32 %p7, %f49, min_db; setp.gt.f32 %p8, %f49, max_db; or.pred %p7, %p7, %p8; @%p7 bra PT_MT_XNEXT;
PT_MT_DBOK:
    @!%p4 bra PT_MT_DOK;
    setp.eq.u32 %p6, %r21, 0; @%p6 bra PT_MT_XNEXT;
    setp.eq.u32 %p6, %r21, 7; @%p6 bra PT_MT_DOK;
    setp.eq.u32 %p6, %r21, 1; @!%p6 bra PT_MT_D4; setp.ge.f32 %p7, %f55, %f49; @%p7 bra PT_MT_XNEXT; bra PT_MT_DOK;
PT_MT_D4:
    setp.eq.u32 %p6, %r21, 4; @!%p6 bra PT_MT_D5; setp.le.f32 %p7, %f55, %f49; @%p7 bra PT_MT_XNEXT; bra PT_MT_DOK;
PT_MT_D5:
    setp.eq.u32 %p6, %r21, 5; @!%p6 bra PT_MT_DULP; setp.eq.f32 %p7, %f55, %f49; @%p7 bra PT_MT_XNEXT; bra PT_MT_DOK;
PT_MT_DULP:
    setp.eq.u32 %p6, %r21, 3; @!%p6 bra PT_MT_D6; setp.gt.f32 %p7, %f55, %f49; @%p7 bra PT_MT_XNEXT; bra PT_MT_DOK;
PT_MT_D6:
    setp.eq.u32 %p6, %r21, 6; @!%p6 bra PT_MT_D2; setp.lt.f32 %p7, %f55, %f49; @%p7 bra PT_MT_XNEXT; bra PT_MT_DOK;
PT_MT_D2:
    setp.ne.f32 %p7, %f55, %f49; @%p7 bra PT_MT_XNEXT;

PT_MT_DOK:
    mov.u32 %r31, gtid;
    setp.eq.u32 %p6, %r21, 7; not.pred %p7, %p4; or.pred %p6, %p6, %p7;
    @!%p6 bra PT_MT_DPACK;
    not.b32 %r30, gtid;
    bra PT_MT_ATOM;
PT_MT_DPACK:
    mov.b32 %r30, %f55; and.b32 %r30, %r30, 0x7FFFFFFF;
    sub.u32 %r31, 0x3F800000, %r30; selp.u32 %r30, %r31, %r30, %p13;
    setp.eq.u32 %p6, %r21, 1; setp.eq.u32 %p7, %r21, 4; or.pred %p6, %p6, %p7;
    not.b32 %r31, gtid; selp.u32 %r31, gtid, %r31, %p6;
PT_MT_ATOM:
    mov.b64 %rd3, {%r31, %r30};
    mul.wide.u32 %rd4, %r29, 8; add.u64 %rd4, vis_ptr, %rd4;
    // Read-Before-Atomic L1/L2 pre-reject (eliminates redundant atomic write traffic!)
    ld.global.u64 %rd5, [%rd4];
    setp.lt.u64 %p6, %rd3, %rd5;
    @!%p6 bra PT_MT_XNEXT;
    atom.global.min.u64 %rd6, [%rd4], %rd3;
    mov.u32 %r26, 1;

PT_MT_XNEXT:
    add.s32 %s12, %s12, 1; bra PT_MT_X;
PT_MT_YNEXT:
    add.s32 %s11, %s11, 1; bra PT_MT_Y;

PT_MT_DONE:
    // Mark touched tiles active if wrote_any && !direct_2d
    setp.ne.u32 %p6, %r26, 0; setp.eq.u32 %p7, %r23, 0; and.pred %p6, %p6, %p7;
    @!%p6 bra PT_RET;
    mov.u32 %r33, %r10;
PT_MT_MY:
    setp.gt.u32 %p6, %r33, %r12; @%p6 bra PT_RET;
    mov.u32 %r34, %r9;
PT_MT_MX:
    setp.gt.u32 %p6, %r34, %r11; @%p6 bra PT_MT_MYN;
    mad.lo.u32 %r35, %r33, tiles_x, %r34;
    add.u32 %r36, meta_idx, 8; add.u32 %r36, %r36, %r35;
    mul.wide.u32 %rd2, %r36, 4; add.u64 %rd2, tile_counts_ptr, %rd2;
    ld.global.u32 %r37, [%rd2];
    setp.eq.u32 %p7, %r37, 0; @!%p7 bra PT_MT_MXN;
    atom.global.exch.b32 %r37, [%rd2], 1;
    setp.eq.u32 %p7, %r37, 0; @!%p7 bra PT_MT_MXN;
    atom.global.add.u32 %r38, [disp_cmds_ptr+32], 1;
    mul.wide.u32 %rd3, %r38, 4; add.u64 %rd3, active_tiles_ptr, %rd3;
    st.global.u32 [%rd3], %r35;
    setp.lt.u32 %p8, %r38, 312; @!%p8 bra PT_MT_MXN;
    add.u32 %r39, %r38, 1; atom.global.max.u32 %r40, [disp_cmds_ptr+17008], %r39;
PT_MT_MXN:
    add.u32 %r34, %r34, 1; bra PT_MT_MX;
PT_MT_MYN:
    add.u32 %r33, %r33, 1; bra PT_MT_MY;

PT_COARSE_BIN:
    // 256-Thread Cooperative Big-Triangle Queue: if ntiles >= 16, defer to CTA SMEM queue (zero extra SMEM!)
    sub.u32 %r33, %r11, %r9;  add.u32 %r33, %r33, 1; // tw
    sub.u32 %r34, %r12, %r10; add.u32 %r34, %r34, 1; // th
    mul.lo.u32 %r35, %r33, %r34;                     // ntiles
    setp.ge.u32 %p6, %r35, 16;
    @!%p6 bra PT_CB_SERIAL;
    atom.shared.add.u32 %r36, [sb_cnt], 1;
    setp.lt.u32 %p6, %r36, 64;
    @!%p6 bra PT_CB_SERIAL;
    shl.b32 %r37, %r36, 4;
    add.u32 %r38, sb_tb, %r37; st.shared.v4.u32 [%r38], {%r9, %r10, %r11, %r12};
    add.u32 %r38, sb_e0, %r37; st.shared.v4.f32 [%r38], {%f37, %f38, %f35, %f36};
    add.u32 %r38, sb_e1, %r37; st.shared.v4.f32 [%r38], {%f41, %f42, %f39, %f40};
    add.u32 %r38, sb_e2, %r37; st.shared.v4.f32 [%r38], {%f45, %f46, %f43, %f44};
    selp.u32 %r39, 1, 0, %p5;         // bit0 = use_hiz
    shl.b32  %r40, %r21, 1; or.b32 %r39, %r39, %r40; // bits1..3 = dop
    setp.ne.u32 %p7, %r23, 0; selp.u32 %r40, 16, 0, %p7; or.b32 %r39, %r39, %r40; // bit4 = direct_2d
    mov.b32 %f47, %r39; mov.f32 %f48, 0f00000000;
    add.u32 %r38, sb_zh, %r37; st.shared.v4.f32 [%r38], {%f30, %f31, %f47, %f48};
    shl.b32 %r37, %r36, 2;
    add.u32 %r38, sb_tid, %r37; st.shared.u32 [%r38], gtid;
    bra PT_RET;

PT_CB_SERIAL:
    // Coarse tile binning with exact tile-edge overlap test & Hi-Z pre-cull
    mov.u32 %r33, %r10; // ty
PT_CB_Y:
    setp.gt.u32 %p6, %r33, %r12; @%p6 bra PT_RET;
    shl.b32 %r35, %r33, 4; cvt.rn.f32.u32 %f47, %r35; add.f32 %f48, %f47, 0f41800000; // y0, y1
    mov.u32 %r34, %r9; // tx
PT_CB_X:
    setp.gt.u32 %p6, %r34, %r11; @%p6 bra PT_CB_YN;
    shl.b32 %r35, %r34, 4; cvt.rn.f32.u32 %f49, %r35; add.f32 %f50, %f49, 0f41800000; // x0, x1

    // Exact tri_overlaps_tile rejection corner test
    setp.lt.f32 %p6, %f36, 0f00000000; selp.f32 %f51, %f50, %f49, %p6;
    setp.gt.f32 %p6, %f35, 0f00000000; selp.f32 %f52, %f48, %f47, %p6;
    sub.f32 %f52, %f52, %f38; sub.f32 %f51, %f51, %f37; mul.f32 %f53, %f36, %f51; neg.f32 %f53, %f53; fma.rn.f32 %f54, %f35, %f52, %f53;
    setp.lt.f32 %p6, %f54, 0f00000000; @%p6 bra PT_CB_XN;

    setp.lt.f32 %p6, %f40, 0f00000000; selp.f32 %f51, %f50, %f49, %p6;
    setp.gt.f32 %p6, %f39, 0f00000000; selp.f32 %f52, %f48, %f47, %p6;
    sub.f32 %f52, %f52, %f42; sub.f32 %f51, %f51, %f41; mul.f32 %f53, %f40, %f51; neg.f32 %f53, %f53; fma.rn.f32 %f54, %f39, %f52, %f53;
    setp.lt.f32 %p6, %f54, 0f00000000; @%p6 bra PT_CB_XN;

    setp.lt.f32 %p6, %f44, 0f00000000; selp.f32 %f51, %f50, %f49, %p6;
    setp.gt.f32 %p6, %f43, 0f00000000; selp.f32 %f52, %f48, %f47, %p6;
    sub.f32 %f52, %f52, %f46; sub.f32 %f51, %f51, %f45; mul.f32 %f53, %f44, %f51; neg.f32 %f53, %f53; fma.rn.f32 %f54, %f43, %f52, %f53;
    setp.lt.f32 %p6, %f54, 0f00000000; @%p6 bra PT_CB_XN;

    mad.lo.u32 %r35, %r33, tiles_x, %r34; // tile_id

    // Pre-Bin Tile Hi-Z reject
    @!%p5 bra PT_CB_HIZOK;
    mul.wide.u32 %rd2, %r35, 8; add.u64 %rd2, tile_hiz_ptr, %rd2;
    ld.global.nc.v2.f32 {%f51, %f52}, [%rd2]; // hz.x, hz.y
    setp.eq.u32 %p6, %r21, 1; @!%p6 bra PT_HZ3; setp.ge.f32 %p7, %f30, %f52; @%p7 bra PT_CB_XN; bra PT_CB_HIZOK;
PT_HZ3:
    setp.eq.u32 %p6, %r21, 3; @!%p6 bra PT_HZ4; setp.gt.f32 %p7, %f30, %f52; @%p7 bra PT_CB_XN; bra PT_CB_HIZOK;
PT_HZ4:
    setp.eq.u32 %p6, %r21, 4; @!%p6 bra PT_HZ6; setp.le.f32 %p7, %f31, %f51; @%p7 bra PT_CB_XN; bra PT_CB_HIZOK;
PT_HZ6:
    setp.eq.u32 %p6, %r21, 6; @!%p6 bra PT_CB_HIZOK; setp.lt.f32 %p7, %f31, %f51; @%p7 bra PT_CB_XN;
PT_CB_HIZOK:

    mul.wide.u32 %rd2, %r35, 4; add.u64 %rd2, tile_counts_ptr, %rd2;
    atom.global.add.u32 %r36, [%rd2], 1;
    setp.ge.u32 %p6, %r36, max_tris_per_tile; @%p6 bra PT_CB_XN;

    mad.lo.u32 %r37, %r35, max_tris_per_tile, %r36;
    mul.wide.u32 %rd3, %r37, 4; add.u64 %rd3, tile_bins_ptr, %rd3;
    st.global.u32 [%rd3], gtid;

    setp.eq.u32 %p6, %r36, 0; setp.eq.u32 %p7, %r23, 0; and.pred %p6, %p6, %p7;
    @!%p6 bra PT_CB_XN;
    add.u32 %r38, meta_idx, 8; add.u32 %r38, %r38, %r35;
    mul.wide.u32 %rd4, %r38, 4; add.u64 %rd4, tile_counts_ptr, %rd4;
    atom.global.exch.b32 %r39, [%rd4], 1;
    setp.eq.u32 %p7, %r39, 0; @!%p7 bra PT_CB_XN;
    atom.global.add.u32 %r40, [disp_cmds_ptr+32], 1;
    mul.wide.u32 %rd5, %r40, 4; add.u64 %rd5, active_tiles_ptr, %rd5;
    st.global.u32 [%rd5], %r35;
    setp.lt.u32 %p8, %r40, 312; @!%p8 bra PT_CB_XN;
    add.u32 %r41, %r40, 1; atom.global.max.u32 %r42, [disp_cmds_ptr+17008], %r41;

PT_CB_XN:
    add.u32 %r34, %r34, 1; bra PT_CB_X;
PT_CB_YN:
    add.u32 %r33, %r33, 1; bra PT_CB_Y;

PT_RET:
    ret;
}

// ============================================================================
// MAIN KERNEL: Full Indirect Mega-Batch + BDA Index Reuse + Near/Far Clip +
//              GPU Sense-Reversing Grid Barrier + Fine + Nanite 64-Mat / Fused Depth+HiZ
// ============================================================================
.visible .entry hopper_uber_mega_bin_fine_hiz(
    .param .u64 clip_verts_ptr,
    .param .u64 tris_ptr,
    .param .u64 tile_counts_ptr,
    .param .u64 tile_bins_ptr,
    .param .u64 vis_ptr,
    .param .u64 depth_ptr,
    .param .u64 active_tiles_ptr,
    .param .u64 tile_hiz_ptr,
    .param .u64 disp_cmds_ptr,
    .param .u64 mega_meta_ptr,
    .param .u64 mega_idx_ptr,
    .param .u64 sync_ptr,
    .param .u32 mega_base,
    .param .u32 K_draws,
    .param .u32 vert_stride_vec4,
    .param .u32 width,
    .param .u32 height,
    .param .u32 tiles_x,
    .param .u32 tiles_y,
    .param .u32 max_tris_per_tile,
    .param .u32 bin_flags,
    .param .u32 bin_flags2,
    .param .u32 fine_flags,
    .param .u32 fine_flags2,
    .param .f32 vp_x, .param .f32 vp_y, .param .f32 vp_w, .param .f32 vp_h,
    .param .f32 vp_min_d, .param .f32 vp_max_d,
    .param .s32 sc_x0, .param .s32 sc_y0, .param .s32 sc_x1, .param .s32 sc_y1,
    .param .f32 dbias_const, .param .f32 dbias_slope, .param .f32 dbias_clamp,
    .param .f32 min_db, .param .f32 max_db,
    .param .u32 extra_v_base,
    .param .u32 extra_t_base,
    .param .u32 meta_idx
)
.reqntid 256, 1, 1
.minnctapersm 2
{
    // Local clip polygon storage (only touched by ~0.5% near/far-clipped triangles!)
    .local .align 16 .u32 l_pid[8];
    .local .align 16 .f32 l_ppos[32];  // 8 * vec4
    .local .align 16 .u32 l_oid[8];
    .local .align 16 .f32 l_opos[32];
    .local .align 16 .f32 l_dist[8];

    // Shared memory (~6 KB/CTA -> guaranteed multi-CTA residency on Hopper!)
    .shared .align 16 .f32 s_e0[256];
    .shared .align 16 .f32 s_e1[256];
    .shared .align 16 .f32 s_e2[256];
    .shared .align 16 .f32 s_bbox[256];
    .shared .align 16 .f32 s_zinv[256];
    .shared .align 16 .u32 s_tid_tl[64];
    .shared .align 16 .u32 s_wmin[8];
    .shared .align 16 .u32 s_wmax[8];
    .shared .align 4  .u32 s_valid_cnt;
    .shared .align 4  .u32 s_work_idx;
    .shared .align 4  .u32 s_bin_lo;
    .shared .align 4  .u32 s_bin_same;
    .shared .align 4  .f32 s_tile_zmin;
    .shared .align 4  .f32 s_tile_zmax;
    .shared .align 4  .u32 s_mmask[4];

    .reg .u64 %rd<26>;
    .reg .u32 %r<88>;
    .reg .s32 %s<16>;
    .reg .f32 %f<70>;
    .reg .pred %p<28>;

    ld.param.u64 %rd1,  [clip_verts_ptr];
    ld.param.u64 %rd2,  [tris_ptr];
    ld.param.u64 %rd3,  [tile_counts_ptr];
    ld.param.u64 %rd4,  [tile_bins_ptr];
    ld.param.u64 %rd5,  [vis_ptr];
    ld.param.u64 %rd6,  [depth_ptr];
    ld.param.u64 %rd7,  [active_tiles_ptr];
    ld.param.u64 %rd8,  [tile_hiz_ptr];
    ld.param.u64 %rd9,  [disp_cmds_ptr];
    ld.param.u64 %rd10, [mega_meta_ptr];
    ld.param.u64 %rd11, [mega_idx_ptr];
    ld.param.u64 %rd12, [sync_ptr];

    ld.param.u32 %r1,  [mega_base];
    ld.param.u32 %r2,  [K_draws];
    ld.param.u32 %r3,  [vert_stride_vec4];
    ld.param.u32 %r4,  [width];
    ld.param.u32 %r5,  [height];
    ld.param.u32 %r6,  [tiles_x];
    ld.param.u32 %r7,  [tiles_y];
    ld.param.u32 %r8,  [max_tris_per_tile];
    ld.param.u32 %r9,  [bin_flags];
    ld.param.u32 %r10, [bin_flags2];
    ld.param.u32 %r11, [fine_flags];
    ld.param.u32 %r12, [fine_flags2];
    ld.param.u32 %r13, [meta_idx];

    mov.u32 %r14, %tid.x;         // local_tid 0..255
    mov.u32 %r15, %nctaid.x;      // grid_x (co-resident CTAs)
    mul.lo.u32 %r16, %r6, %r7;    // max_tiles

    // ========================================================================
    // PHASE 1: GRID-PERSISTENT INDIRECT MEGA-BIN + BDA IDX REUSE + NEAR CLIP
    // ========================================================================
    ld.global.u32 %r17, [%rd9+16916]; // disp_cmds[4229] = SM_DC_MEGA_TOTAL_TRIS
    min.u32 %r17, %r17, 2500000;      // tot_tris
    setp.eq.u32 %p1, %r2, 0;
    setp.eq.u32 %p2, %r17, 0;
    or.pred %p1, %p1, %p2;
    @%p1 bra M_PHASE1_DONE;

    and.b32 %r18, %r10, 65536;        // uni_state
    and.b32 %r19, %r10, 4194304;      // mega_idx_en
    setp.ne.u64 %p2, %rd11, 0;
    setp.ne.u32 %p3, %r19, 0;
    and.pred %p2, %p2, %p3;           // %p2 = mega_idx_en && mega_idx_ptr != 0

M_BIN_LOOP:
    setp.eq.u32 %p3, %r14, 0;
    @!%p3 bra M_BIN_AFTER_STEAL;
    st.shared.u32 [s_valid_cnt], 0;
    atom.global.add.u32 %r20, [%rd12+8], 256; // sync_ptr[2] = bin_cursor
    st.shared.u32 [s_work_idx], %r20;
    setp.ge.u32 %p4, %r20, %r17;
    @%p4 bra M_BIN_AFTER_STEAL;

    // O(log K) binary search on mega_meta[(mega_base + mid)*32 + 29] (tri_prefix_end)
    mov.u32 %r21, 0;              // lo0
    sub.u32 %r22, %r2, 1;         // hi0 = K - 1
M_BS0:
    setp.ge.u32 %p4, %r21, %r22;
    @%p4 bra M_BS0_DONE;
    add.u32 %r23, %r21, %r22; shr.u32 %r23, %r23, 1; // mid
    add.u32 %r24, %r1, %r23;
    mul.wide.u32 %rd13, %r24, 128; add.u64 %rd13, %rd10, %rd13;
    ld.global.nc.u32 %r25, [%rd13+116]; // word 29 = tri_prefix_end
    setp.le.u32 %p5, %r25, %r20;
    add.u32 %r26, %r23, 1;
    selp.u32 %r21, %r26, %r21, %p5;
    selp.u32 %r22, %r22, %r23, %p5;
    bra M_BS0;
M_BS0_DONE:
    st.shared.u32 [s_bin_lo], %r21;
    setp.eq.u32 %p4, %r2, 1;
    @%p4 bra M_SAME1;
    add.u32 %r24, %r1, %r21;
    mul.wide.u32 %rd13, %r24, 128; add.u64 %rd13, %rd10, %rd13;
    ld.global.nc.u32 %r25, [%rd13+116];
    add.u32 %r26, %r20, 256;
    setp.ge.u32 %p4, %r25, %r26;
M_SAME1:
    selp.u32 %r27, 1, 0, %p4;
    st.shared.u32 [s_bin_same], %r27;

M_BIN_AFTER_STEAL:
    bar.sync 0;
    ld.shared.u32 %r20, [s_work_idx]; // cbase
    setp.ge.u32 %p3, %r20, %r17;
    @%p3 bra M_PHASE1_DONE;

    add.u32 %r21, %r20, %r14;     // gid
    setp.ge.u32 %p3, %r21, %r17;
    @%p3 bra M_BIN_NEXT;

    // Resolve draw index `lo` for gid
    ld.shared.u32 %r22, [s_bin_lo];
    ld.shared.u32 %r23, [s_bin_same];
    setp.ne.u32 %p3, %r23, 0;
    @%p3 bra M_BS1_DONE;
    sub.u32 %r24, %r2, 1;
M_BS1:
    setp.ge.u32 %p4, %r22, %r24;
    @%p4 bra M_BS1_DONE;
    add.u32 %r25, %r22, %r24; shr.u32 %r25, %r25, 1;
    add.u32 %r26, %r1, %r25;
    mul.wide.u32 %rd13, %r26, 128; add.u64 %rd13, %rd10, %rd13;
    ld.global.nc.u32 %r27, [%rd13+116];
    setp.le.u32 %p5, %r27, %r21;
    add.u32 %r28, %r25, 1;
    selp.u32 %r22, %r28, %r22, %p5;
    selp.u32 %r24, %r24, %r25, %p5;
    bra M_BS1;
M_BS1_DONE:

    // Load SmMegaDrawMeta[mega_base + lo] (128 bytes)
    add.u32 %r24, %r1, %r22;
    mul.wide.u32 %rd13, %r24, 128; add.u64 %rd13, %rd10, %rd13;
    ld.global.nc.u32 %r25, [%rd13+112]; // word 28: draw_tb (tri_setup_base)
    ld.global.nc.u32 %r26, [%rd13+96];  // word 24: draw_tt (total_tris)
    setp.lt.u32 %p3, %r21, %r25; @%p3 bra M_BIN_NEXT;
    add.u32 %r27, %r25, %r26;
    setp.ge.u32 %p3, %r21, %r27; @%p3 bra M_BIN_NEXT;

    sub.u32 %r28, %r21, %r25;           // local_tid_in_draw = gid - draw_tb
    ld.global.nc.u32 %r29, [%rd13+100]; // word 25: draw_tpi
    ld.global.nc.u32 %r30, [%rd13+104]; // word 26: draw_vpi
    ld.global.nc.u32 %r31, [%rd13+108]; // word 27: draw_cvb

    // State: uniform fast-path or per-draw meta load
    setp.ne.u32 %p3, %r18, 0;
    @!%p3 bra M_LOAD_PER_DRAW_STATE;
    mov.u32 %r32, %r9;                  // g_flags
    and.b32 %r33, %r10, 0xFFBE7FFF;     // g_flags2 & ~(98304 | 4194304)
    ld.param.f32 %f1, [vp_x]; ld.param.f32 %f2, [vp_y]; ld.param.f32 %f3, [vp_w]; ld.param.f32 %f4, [vp_h];
    ld.param.f32 %f5, [vp_min_d]; ld.param.f32 %f6, [vp_max_d];
    ld.param.s32 %s1, [sc_x0]; ld.param.s32 %s2, [sc_y0]; ld.param.s32 %s3, [sc_x1]; ld.param.s32 %s4, [sc_y1];
    ld.param.f32 %f7, [dbias_const]; ld.param.f32 %f8, [dbias_slope]; ld.param.f32 %f9, [dbias_clamp];
    ld.param.f32 %f10, [min_db]; ld.param.f32 %f11, [max_db];
    bra M_STATE_READY;

M_LOAD_PER_DRAW_STATE:
    ld.global.nc.u32 %r32, [%rd13+24];  // word 6: bin_rflags
    ld.global.nc.u32 %r33, [%rd13+28];  // word 7: bin_rflags2
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd13+32]; // vp_x..vp_h
    ld.global.nc.v2.f32 {%f5, %f6},           [%rd13+48]; // vp_min_d, vp_max_d
    ld.global.nc.v2.s32 {%s1, %s2},           [%rd13+56]; // sc_x0, sc_y0
    ld.global.nc.v2.s32 {%s3, %s4},           [%rd13+64]; // sc_x1, sc_y1
    ld.global.nc.v2.f32 {%f7, %f8},           [%rd13+72]; // dbias_c, dbias_s
    ld.global.nc.v2.f32 {%f9, %f10},          [%rd13+80]; // dbias_cl, min_db
    ld.global.nc.f32    %f11,                 [%rd13+88]; // max_db

M_STATE_READY:
    sub.f32 %f6, %f6, %f5;              // vp_dz
    sub.s32 %s3, %s3, 1;                // sc_x1 - 1
    sub.s32 %s4, %s4, 1;                // sc_y1 - 1

    // inst_local, tri_local, vbase
    max.u32 %r34, %r29, 1;
    div.u32 %r35, %r28, %r34;           // inst_local
    rem.u32 %r36, %r28, %r34;           // tri_local
    mad.lo.u32 %r37, %r35, %r30, %r31;  // vbase = draw_cvb + inst_local * draw_vpi

    shr.u32 %r38, %r32, 8; and.b32 %r38, %r38, 7; // topo (0=LIST, 1=STRIP, 2=FAN)
    and.b32 %r39, %r33, 1;              // last_pv

    // Check BDA Indexed VS Vertex Reuse (SmMegaIdxMeta[mega_base + lo], 32B)
    @!%p2 bra M_NON_IDX_REUSE;
    setp.gt.u32 %p3, %r38, 2; @%p3 bra M_NON_IDX_REUSE;
    mul.wide.u32 %rd14, %r24, 32; add.u64 %rd14, %rd11, %rd14;
    ld.global.nc.u32 %r40, [%rd14+16];  // word 4: flags
    and.b32 %r41, %r40, 16;             // bit 4: reuse_active
    setp.eq.u32 %p3, %r41, 0; @%p3 bra M_NON_IDX_REUSE;

    // BDA Index Reuse active! Load raw index buffer descriptor
    ld.global.nc.v4.u32 {%r42, %r43, %r44, %r45}, [%rd14]; // bda_lo, bda_hi, byte_off, first_index
    ld.global.nc.u32    %r46,                     [%rd14+20]; // min_idx
    mov.b64 %rd15, {%r42, %r43};        // idx_bda_ptr
    and.b32 %r47, %r40, 3;              // idx_type (1=u16, 2=u32, 3=u8)
    and.b32 %r48, %r40, 4;              // prim_restart
    mov.u32 %r49, 0xFFFFFFFF;
    setp.eq.u32 %p4, %r47, 1; selp.u32 %r49, 0xFFFF, %r49, %p4;
    setp.eq.u32 %p4, %r47, 3; selp.u32 %r49, 0xFF,   %r49, %p4; // sentinel

    // Compute raw index element positions p0, p1, p2
    setp.eq.u32 %p4, %r38, 0;
    @!%p4 bra M_IDX_STRIP;
    mul.lo.u32 %r50, %r36, 3;
    setp.eq.u32 %p5, %r39, 0;
    add.u32 %r51, %r50, 1; add.u32 %r52, %r50, 2;
    selp.u32 %r53, %r50, %r52, %p5; // p0
    selp.u32 %r54, %r51, %r50, %p5; // p1
    selp.u32 %r55, %r52, %r51, %p5; // p2
    bra M_IDX_FETCH;

M_IDX_STRIP:
    setp.eq.u32 %p4, %r38, 1;
    @!%p4 bra M_IDX_FAN;
    and.b32 %r50, %r36, 1; // parity
    setp.ne.u32 %p5, %r48, 0; setp.gt.u32 %p6, %r36, 0; and.pred %p5, %p5, %p6;
    @!%p5 bra M_IDX_STR_PAR;
    mov.u32 %r51, 0; // strip_start
    min.u32 %r52, %r36, 256;
    mov.u32 %r56, 1;
M_IDX_STR_BK:
    setp.gt.u32 %p6, %r56, %r52; @%p6 bra M_IDX_STR_BK_DONE;
    add.u32 %r57, %r45, %r36; sub.u32 %r57, %r57, %r56;
    call (%r58), sm_read_bda_idx, (%rd15, %r44, %r57, %r47);
    setp.eq.u32 %p6, %r58, %r49;
    @!%p6 bra M_IDX_STR_BKN;
    sub.u32 %r51, %r36, %r56; add.u32 %r51, %r51, 1;
    bra M_IDX_STR_BK_DONE;
M_IDX_STR_BKN:
    add.u32 %r56, %r56, 1; bra M_IDX_STR_BK;
M_IDX_STR_BK_DONE:
    sub.u32 %r50, %r36, %r51; and.b32 %r50, %r50, 1;
M_IDX_STR_PAR:
    add.u32 %r51, %r36, 1; add.u32 %r52, %r36, 2;
    setp.eq.u32 %p5, %r50, 0;
    selp.u32 %r53, %r36, %r36, %p5; // if even: (t, t+1, t+2); if odd: (t, t+2, t+1)
    selp.u32 %r54, %r51, %r52, %p5;
    selp.u32 %r55, %r52, %r51, %p5;
    setp.ne.u32 %p5, %r39, 0;
    @!%p5 bra M_IDX_FETCH;
    selp.u32 %r53, %r52, %r52, %p5; // last_pv for strip: even (t+2,t,t+1), odd (t+2,t+1,t)
    setp.eq.u32 %p6, %r50, 0;
    selp.u32 %r54, %r36, %r51, %p6;
    selp.u32 %r55, %r51, %r36, %p6;
    bra M_IDX_FETCH;

M_IDX_FAN:
    mov.u32 %r53, 0; add.u32 %r54, %r36, 1; add.u32 %r55, %r36, 2;
    setp.ne.u32 %p5, %r39, 0;
    @!%p5 bra M_IDX_FETCH;
    mov.u32 %r53, %r55; mov.u32 %r54, 0; add.u32 %r55, %r36, 1;

M_IDX_FETCH:
    add.u32 %r53, %r53, %r45; call (%r56), sm_read_bda_idx, (%rd15, %r44, %r53, %r47);
    add.u32 %r54, %r54, %r45; call (%r57), sm_read_bda_idx, (%rd15, %r44, %r54, %r47);
    add.u32 %r55, %r55, %r45; call (%r58), sm_read_bda_idx, (%rd15, %r44, %r55, %r47);
    setp.ne.u32 %p4, %r48, 0;
    @!%p4 bra M_IDX_NO_PR;
    setp.eq.u32 %p5, %r56, %r49; @%p5 bra M_BIN_NEXT;
    setp.eq.u32 %p5, %r57, %r49; @%p5 bra M_BIN_NEXT;
    setp.eq.u32 %p5, %r58, %r49; @%p5 bra M_BIN_NEXT;
M_IDX_NO_PR:
    setp.lt.u32 %p5, %r56, %r46; @%p5 bra M_BIN_NEXT;
    setp.lt.u32 %p5, %r57, %r46; @%p5 bra M_BIN_NEXT;
    setp.lt.u32 %p5, %r58, %r46; @%p5 bra M_BIN_NEXT;
    sub.u32 %r56, %r56, %r46; setp.ge.u32 %p5, %r56, %r30; @%p5 bra M_BIN_NEXT;
    sub.u32 %r57, %r57, %r46; setp.ge.u32 %p5, %r57, %r30; @%p5 bra M_BIN_NEXT;
    sub.u32 %r58, %r58, %r46; setp.ge.u32 %p5, %r58, %r30; @%p5 bra M_BIN_NEXT;
    add.u32 %r56, %r37, %r56; // i0
    add.u32 %r57, %r37, %r57; // i1
    add.u32 %r58, %r37, %r58; // i2
    bra M_VERTS_READY;

M_NON_IDX_REUSE:
    setp.eq.u32 %p4, %r38, 0;
    @!%p4 bra M_NON_STRIP;
    mul.lo.u32 %r50, %r36, 3; add.u32 %r50, %r37, %r50;
    add.u32 %r51, %r50, 1; add.u32 %r52, %r50, 2;
    setp.eq.u32 %p5, %r39, 0;
    selp.u32 %r56, %r50, %r52, %p5;
    selp.u32 %r57, %r51, %r50, %p5;
    selp.u32 %r58, %r52, %r51, %p5;
    bra M_VERTS_READY;
M_NON_STRIP:
    setp.eq.u32 %p4, %r38, 1;
    @!%p4 bra M_NON_FAN;
    and.b32 %r50, %r36, 1;
    add.u32 %r51, %r37, %r36; add.u32 %r52, %r51, 1; add.u32 %r53, %r51, 2;
    setp.eq.u32 %p5, %r50, 0;
    selp.u32 %r56, %r51, %r51, %p5;
    selp.u32 %r57, %r52, %r53, %p5;
    selp.u32 %r58, %r53, %r52, %p5;
    bra M_VERTS_READY;
M_NON_FAN:
    mov.u32 %r56, %r37; add.u32 %r57, %r37, %r36; add.u32 %r57, %r57, 1; add.u32 %r58, %r57, 1;

M_VERTS_READY:
    // Load clip positions c0, c1, c2
    shl.b32 %r59, %r3, 4; // vert_stride_bytes
    mul.wide.u32 %rd16, %r56, %r59; add.u64 %rd16, %rd1, %rd16;
    mul.wide.u32 %rd17, %r57, %r59; add.u64 %rd17, %rd1, %rd17;
    mul.wide.u32 %rd18, %r58, %r59; add.u64 %rd18, %rd1, %rd18;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd16]; // c0
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd17]; // c1
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd18]; // c2

    // Fast-path: check if ALL 3 vertices are strictly inside near/far clip planes (99.5% of tris!)
    setp.ge.f32 %p4, %f15, 0f38D1B717; // w >= 1e-4
    setp.ge.f32 %p5, %f19, 0f38D1B717; and.pred %p4, %p4, %p5;
    setp.ge.f32 %p5, %f23, 0f38D1B717; and.pred %p4, %p4, %p5;
    and.b32 %r60, %r32, 2048; // depth_clamp
    setp.ne.u32 %p5, %r60, 0;
    @%p5 bra M_CHK_FAST;
    setp.ge.f32 %p6, %f14, 0f00000000; and.pred %p4, %p4, %p6;
    setp.ge.f32 %p6, %f18, 0f00000000; and.pred %p4, %p4, %p6;
    setp.ge.f32 %p6, %f22, 0f00000000; and.pred %p4, %p4, %p6;
    setp.le.f32 %p6, %f14, %f15;       and.pred %p4, %p4, %p6;
    setp.le.f32 %p6, %f18, %f19;       and.pred %p4, %p4, %p6;
    setp.le.f32 %p6, %f22, %f23;       and.pred %p4, %p4, %p6;
M_CHK_FAST:
    @!%p4 bra M_NEAR_CLIP;

    // 99.5% Fast Path: ZERO local memory traffic -> directly call sm_process_tri!
    mov.u32 %r81, s_valid_cnt; mov.u32 %r82, s_bbox; mov.u32 %r83, s_e0; mov.u32 %r84, s_e1;
    mov.u32 %r85, s_e2; mov.u32 %r86, s_zinv; mov.u32 %r87, s_tid_tl;
    call sm_process_tri, (
        %rd2, %rd3, %rd4, %rd5, %rd6, %rd7, %rd8, %rd9,
        %r21, %r36, %r22, %r56, %r57, %r58,
        %f12, %f13, %f14, %f15, %f16, %f17, %f18, %f19, %f20, %f21, %f22, %f23,
        %r4, %r6, %r7, %r8, %r32, %r33,
        %f1, %f2, %f3, %f4, %f5, %f6, %s1, %s2, %s3, %s4,
        %f7, %f8, %f9, %f10, %f11, %r13,
        %r81, %r82, %r83, %r84, %r85, %r86, %r87
    );
    bra M_BIN_NEXT;

M_NEAR_CLIP:
    // 0.5% Slow Path: 3-plane Sutherland-Hodgman Near/Far Clipper (w>=1e-4, z>=0, w-z>=0)
    st.local.u32 [l_pid+0], %r56; st.local.u32 [l_pid+4], %r57; st.local.u32 [l_pid+8], %r58;
    st.local.v4.f32 [l_ppos+0],  {%f12, %f13, %f14, %f15};
    st.local.v4.f32 [l_ppos+16], {%f16, %f17, %f18, %f19};
    st.local.v4.f32 [l_ppos+32], {%f20, %f21, %f22, %f23};
    mov.u32 %r61, 3; // n_poly = 3
    mov.u32 %r62, 0; // pl = 0..2
    ld.param.u32 %r63, [extra_v_base];
    ld.param.u32 %r64, [extra_t_base];

M_CL_PLANE:
    setp.ge.u32 %p4, %r62, 3; @%p4 bra M_CL_EMIT;
    setp.lt.u32 %p4, %r61, 3; @%p4 bra M_BIN_NEXT;
    setp.ne.u32 %p4, %r60, 0; setp.gt.u32 %p5, %r62, 0; and.pred %p4, %p4, %p5; @%p4 bra M_CL_PNEXT; // depth_clamp skips pl=1,2

    mov.u32 %r65, 1; // all_in
    mov.u32 %r66, 0; // any_in
    mov.u32 %r67, 0; // e
M_CL_DIST:
    setp.ge.u32 %p4, %r67, %r61; @%p4 bra M_CL_DCHK;
    shl.b32 %r68, %r67, 4;
    mov.u32 %r69, l_ppos; add.u32 %r69, %r69, %r68;
    ld.local.v4.f32 {%f24, %f25, %f26, %f27}, [%r69];
    setp.eq.u32 %p4, %r62, 0;
    @!%p4 bra M_CL_DP1;
    sub.f32 %f28, %f27, 0f38D1B717; // w - 1e-4
    bra M_CL_DST;
M_CL_DP1:
    setp.eq.u32 %p4, %r62, 1;
    @!%p4 bra M_CL_DP2;
    mov.f32 %f28, %f26;             // z
    bra M_CL_DST;
M_CL_DP2:
    sub.f32 %f28, %f27, %f26;       // w - z
M_CL_DST:
    shl.b32 %r68, %r67, 2; mov.u32 %r69, l_dist; add.u32 %r69, %r69, %r68; st.local.f32 [%r69], %f28;
    setp.lt.f32 %p4, %f28, 0f00000000;
    selp.u32 %r65, 0, %r65, %p4;
    selp.u32 %r66, %r66, 1, %p4;
    add.u32 %r67, %r67, 1; bra M_CL_DIST;

M_CL_DCHK:
    setp.ne.u32 %p4, %r65, 0; @%p4 bra M_CL_PNEXT;
    setp.eq.u32 %p4, %r66, 0; @%p4 bra M_BIN_NEXT;

    mov.u32 %r70, 0; // n_out
    mov.u32 %r67, 0; // e
M_CL_EDGE:
    setp.ge.u32 %p4, %r67, %r61; @%p4 bra M_CL_COPY;
    add.u32 %r71, %r67, 1; setp.eq.u32 %p4, %r71, %r61; selp.u32 %r71, 0, %r71, %p4; // ne
    shl.b32 %r68, %r67, 2; mov.u32 %r69, l_dist; add.u32 %r69, %r69, %r68; ld.local.f32 %f28, [%r69]; // da
    shl.b32 %r72, %r71, 2; mov.u32 %r69, l_dist; add.u32 %r69, %r69, %r72; ld.local.f32 %f29, [%r69]; // db
    setp.ge.f32 %p4, %f28, 0f00000000; // a_in
    setp.ge.f32 %p5, %f29, 0f00000000; // b_in

    @!%p4 bra M_CL_NO_A;
    setp.ge.u32 %p6, %r70, 8; @%p6 bra M_CL_NO_A;
    mov.u32 %r69, l_pid; add.u32 %r69, %r69, %r68; ld.local.u32 %r73, [%r69];
    shl.b32 %r74, %r70, 2; mov.u32 %r69, l_oid; add.u32 %r69, %r69, %r74; st.local.u32 [%r69], %r73;
    shl.b32 %r74, %r67, 4; mov.u32 %r69, l_ppos; add.u32 %r69, %r69, %r74; ld.local.v4.f32 {%f24, %f25, %f26, %f27}, [%r69];
    shl.b32 %r74, %r70, 4; mov.u32 %r69, l_opos; add.u32 %r69, %r69, %r74; st.local.v4.f32 [%r69], {%f24, %f25, %f26, %f27};
    add.u32 %r70, %r70, 1;
M_CL_NO_A:
    xor.pred %p6, %p4, %p5;
    @!%p6 bra M_CL_ENEXT;
    setp.ge.u32 %p6, %r70, 8; @%p6 bra M_CL_ENEXT;

    sub.f32 %f30, %f28, %f29; abs.f32 %f31, %f30;
    setp.gt.f32 %p6, %f31, 0f2B8CBCCC; // > 1e-12
    @!%p6 bra M_CL_THALF;
    div.rn.f32 %f32, %f28, %f30; max.f32 %f32, %f32, 0f00000000; min.f32 %f32, %f32, 0f3F800000;
    bra M_CL_ALLOCV;
M_CL_THALF:
    mov.f32 %f32, 0f3F000000;
M_CL_ALLOCV:
    mul.wide.u32 %rd16, %r13, 4; add.u64 %rd16, %rd3, %rd16;
    atom.global.add.u32 %r73, [%rd16], 1; // vslot = atomicAdd(tile_counts[meta_idx], 1)
    setp.ge.u32 %p6, %r73, 900000; @%p6 bra M_BIN_NEXT;
    add.u32 %r73, %r63, %r73; // nv = extra_v_base + vslot

    mov.u32 %r69, l_pid; add.u32 %r69, %r69, %r68; ld.local.u32 %r74, [%r69]; // poly_id[e]
    mov.u32 %r69, l_pid; add.u32 %r69, %r69, %r72; ld.local.u32 %r75, [%r69]; // poly_id[ne]
    call sm_emit_interp_vert, (%rd1, %r3, %r73, %r74, %r75, %f32);

    shl.b32 %r74, %r67, 4; mov.u32 %r69, l_ppos; add.u32 %r69, %r69, %r74; ld.local.v4.f32 {%f24, %f25, %f26, %f27}, [%r69];
    shl.b32 %r75, %r71, 4; mov.u32 %r69, l_ppos; add.u32 %r69, %r69, %r75; ld.local.v4.f32 {%f33, %f34, %f35, %f36}, [%r69];
    sub.f32 %f33, %f33, %f24; fma.rn.f32 %f24, %f33, %f32, %f24;
    sub.f32 %f34, %f34, %f25; fma.rn.f32 %f25, %f34, %f32, %f25;
    sub.f32 %f35, %f35, %f26; fma.rn.f32 %f26, %f35, %f32, %f26;
    sub.f32 %f36, %f36, %f27; fma.rn.f32 %f27, %f36, %f32, %f27;
    setp.eq.u32 %p6, %r62, 0; @%p6 max.f32 %f27, %f27, 0f38D1B717;
    setp.eq.u32 %p6, %r62, 1; @%p6 max.f32 %f26, %f26, 0f00000000;
    setp.eq.u32 %p6, %r62, 2; @!%p6 bra M_CL_STV; max.f32 %f27, %f27, 0f38D1B717; min.f32 %f26, %f26, %f27;
M_CL_STV:
    mul.wide.u32 %rd16, %r73, %r59; add.u64 %rd16, %rd1, %rd16;
    st.global.v4.f32 [%rd16], {%f24, %f25, %f26, %f27};
    shl.b32 %r74, %r70, 2; mov.u32 %r69, l_oid;  add.u32 %r69, %r69, %r74; st.local.u32 [%r69], %r73;
    shl.b32 %r74, %r70, 4; mov.u32 %r69, l_opos; add.u32 %r69, %r69, %r74; st.local.v4.f32 [%r69], {%f24, %f25, %f26, %f27};
    add.u32 %r70, %r70, 1;
M_CL_ENEXT:
    add.u32 %r67, %r67, 1; bra M_CL_EDGE;

M_CL_COPY:
    mov.u32 %r67, 0;
M_CL_CPY_L:
    setp.ge.u32 %p4, %r67, %r70; @%p4 bra M_CL_CPY_D;
    shl.b32 %r68, %r67, 2; mov.u32 %r69, l_oid; add.u32 %r69, %r69, %r68; ld.local.u32 %r73, [%r69];
    mov.u32 %r69, l_pid; add.u32 %r69, %r69, %r68; st.local.u32 [%r69], %r73;
    shl.b32 %r68, %r67, 4; mov.u32 %r69, l_opos; add.u32 %r69, %r69, %r68; ld.local.v4.f32 {%f24, %f25, %f26, %f27}, [%r69];
    mov.u32 %r69, l_ppos; add.u32 %r69, %r69, %r68; st.local.v4.f32 [%r69], {%f24, %f25, %f26, %f27};
    add.u32 %r67, %r67, 1; bra M_CL_CPY_L;
M_CL_CPY_D:
    mov.u32 %r61, %r70;
M_CL_PNEXT:
    add.u32 %r62, %r62, 1; bra M_CL_PLANE;

M_CL_EMIT:
    setp.lt.u32 %p4, %r61, 3; @%p4 bra M_BIN_NEXT;
    ld.local.u32 %r74, [l_pid+0]; ld.local.v4.f32 {%f12, %f13, %f14, %f15}, [l_ppos+0];
    mov.u32 %r67, 2;
M_CL_FAN:
    setp.ge.u32 %p4, %r67, %r61; @%p4 bra M_BIN_NEXT;
    sub.u32 %r68, %r67, 1;
    shl.b32 %r69, %r68, 2; mov.u32 %r70, l_pid; add.u32 %r70, %r70, %r69; ld.local.u32 %r75, [%r70];
    shl.b32 %r69, %r67, 2; mov.u32 %r70, l_pid; add.u32 %r70, %r70, %r69; ld.local.u32 %r76, [%r70];
    shl.b32 %r69, %r68, 4; mov.u32 %r70, l_ppos; add.u32 %r70, %r70, %r69; ld.local.v4.f32 {%f16, %f17, %f18, %f19}, [%r70];
    shl.b32 %r69, %r67, 4; mov.u32 %r70, l_ppos; add.u32 %r70, %r70, %r69; ld.local.v4.f32 {%f20, %f21, %f22, %f23}, [%r70];

    setp.eq.u32 %p5, %r67, 2;
    @!%p5 bra M_CL_EX_TRI;
    mov.u32 %r77, %r21; // first clipped tri reuses gtid
    bra M_CL_CALL;
M_CL_EX_TRI:
    add.u32 %r70, %r13, 1; mul.wide.u32 %rd16, %r70, 4; add.u64 %rd16, %rd3, %rd16;
    atom.global.add.u32 %r77, [%rd16], 1;
    setp.ge.u32 %p5, %r77, 390000; @%p5 bra M_CL_FNEXT;
    add.u32 %r77, %r64, %r77;
M_CL_CALL:
    mov.u32 %r81, s_valid_cnt; mov.u32 %r82, s_bbox; mov.u32 %r83, s_e0; mov.u32 %r84, s_e1;
    mov.u32 %r85, s_e2; mov.u32 %r86, s_zinv; mov.u32 %r87, s_tid_tl;
    call sm_process_tri, (
        %rd2, %rd3, %rd4, %rd5, %rd6, %rd7, %rd8, %rd9,
        %r77, %r36, %r22, %r74, %r75, %r76,
        %f12, %f13, %f14, %f15, %f16, %f17, %f18, %f19, %f20, %f21, %f22, %f23,
        %r4, %r6, %r7, %r8, %r32, %r33,
        %f1, %f2, %f3, %f4, %f5, %f6, %s1, %s2, %s3, %s4,
        %f7, %f8, %f9, %f10, %f11, %r13,
        %r81, %r82, %r83, %r84, %r85, %r86, %r87
    );
M_CL_FNEXT:
    add.u32 %r67, %r67, 1; bra M_CL_FAN;

M_BIN_NEXT:
    // 256-Thread Cooperative Big-Triangle Binning Pass (4x wider than Vulkan 64-thread Bin!)
    bar.sync 0;
    ld.shared.u32 %r70, [s_valid_cnt];
    setp.eq.u32 %p4, %r70, 0;
    @%p4 bra M_BIG_DONE;
    min.u32 %r70, %r70, 64;
    mov.u32 %r71, 0; // bi
M_BIG_TRI_LOOP:
    setp.ge.u32 %p4, %r71, %r70;
    @%p4 bra M_BIG_DONE;
    shl.b32 %r72, %r71, 4;
    mov.u32 %r73, s_bbox; add.u32 %r73, %r73, %r72; ld.shared.v4.u32 {%r74, %r75, %r76, %r77}, [%r73]; // tx0,ty0,tx1,ty1
    mov.u32 %r73, s_e0;   add.u32 %r73, %r73, %r72; ld.shared.v4.f32 {%f37, %f38, %f35, %f36}, [%r73]; // ax0,ay0,dx0,dy0
    mov.u32 %r73, s_e1;   add.u32 %r73, %r73, %r72; ld.shared.v4.f32 {%f41, %f42, %f39, %f40}, [%r73]; // ax1,ay1,dx1,dy1
    mov.u32 %r73, s_e2;   add.u32 %r73, %r73, %r72; ld.shared.v4.f32 {%f45, %f46, %f43, %f44}, [%r73]; // ax2,ay2,dx2,dy2
    mov.u32 %r73, s_zinv; add.u32 %r73, %r73, %r72; ld.shared.v4.f32 {%f30, %f31, %f32, %f33}, [%r73]; // zmin,zmax,flags,_
    shl.b32 %r72, %r71, 2;
    mov.u32 %r73, s_tid_tl; add.u32 %r73, %r73, %r72; ld.shared.u32 %r78, [%r73]; // gtid
    mov.b32 %r79, %f32; // zh_flags: bit0=use_hiz, bits1..3=dop, bit4=direct_2d
    and.b32 %r80, %r79, 1; setp.ne.u32 %p5, %r80, 0;  // %p5 = use_hiz
    shr.u32 %r81, %r79, 1; and.b32 %r81, %r81, 7;     // dop
    and.b32 %r82, %r79, 16;                           // direct_2d

    sub.u32 %r83, %r76, %r74; add.u32 %r83, %r83, 1;  // tw
    sub.u32 %r84, %r77, %r75; add.u32 %r84, %r84, 1;  // th
    mul.lo.u32 %r85, %r83, %r84;                      // ntiles

    mov.u32 %r86, %r14; // k = local_tid (0..255)
M_BIG_K_LOOP:
    setp.ge.u32 %p4, %r86, %r85;
    @%p4 bra M_BIG_TRI_NEXT;
    rem.u32 %r60, %r86, %r83; add.u32 %r60, %r74, %r60; // tx
    div.u32 %r61, %r86, %r83; add.u32 %r61, %r75, %r61; // ty
    shl.b32 %r62, %r60, 4; cvt.rn.f32.u32 %f49, %r62; add.f32 %f50, %f49, 0f41800000; // x0, x1
    shl.b32 %r62, %r61, 4; cvt.rn.f32.u32 %f47, %r62; add.f32 %f48, %f47, 0f41800000; // y0, y1

    // Exact tri_overlaps_tile rejection corner test
    setp.lt.f32 %p6, %f36, 0f00000000; selp.f32 %f51, %f50, %f49, %p6;
    setp.gt.f32 %p6, %f35, 0f00000000; selp.f32 %f52, %f48, %f47, %p6;
    sub.f32 %f52, %f52, %f38; sub.f32 %f51, %f51, %f37; mul.f32 %f53, %f36, %f51; neg.f32 %f53, %f53; fma.rn.f32 %f54, %f35, %f52, %f53;
    setp.lt.f32 %p6, %f54, 0f00000000; @%p6 bra M_BIG_K_NEXT;

    setp.lt.f32 %p6, %f40, 0f00000000; selp.f32 %f51, %f50, %f49, %p6;
    setp.gt.f32 %p6, %f39, 0f00000000; selp.f32 %f52, %f48, %f47, %p6;
    sub.f32 %f52, %f52, %f42; sub.f32 %f51, %f51, %f41; mul.f32 %f53, %f40, %f51; neg.f32 %f53, %f53; fma.rn.f32 %f54, %f39, %f52, %f53;
    setp.lt.f32 %p6, %f54, 0f00000000; @%p6 bra M_BIG_K_NEXT;

    setp.lt.f32 %p6, %f44, 0f00000000; selp.f32 %f51, %f50, %f49, %p6;
    setp.gt.f32 %p6, %f43, 0f00000000; selp.f32 %f52, %f48, %f47, %p6;
    sub.f32 %f52, %f52, %f46; sub.f32 %f51, %f51, %f45; mul.f32 %f53, %f44, %f51; neg.f32 %f53, %f53; fma.rn.f32 %f54, %f43, %f52, %f53;
    setp.lt.f32 %p6, %f54, 0f00000000; @%p6 bra M_BIG_K_NEXT;

    mad.lo.u32 %r63, %r61, %r6, %r60; // tile_id = ty * tiles_x + tx
    @!%p5 bra M_BIG_HIZOK;
    mul.wide.u32 %rd16, %r63, 8; add.u64 %rd16, %rd8, %rd16;
    ld.global.nc.v2.f32 {%f51, %f52}, [%rd16];
    setp.eq.u32 %p6, %r81, 1; @!%p6 bra M_BHZ3; setp.ge.f32 %p7, %f30, %f52; @%p7 bra M_BIG_K_NEXT; bra M_BIG_HIZOK;
M_BHZ3:
    setp.eq.u32 %p6, %r81, 3; @!%p6 bra M_BHZ4; setp.gt.f32 %p7, %f30, %f52; @%p7 bra M_BIG_K_NEXT; bra M_BIG_HIZOK;
M_BHZ4:
    setp.eq.u32 %p6, %r81, 4; @!%p6 bra M_BHZ6; setp.le.f32 %p7, %f31, %f51; @%p7 bra M_BIG_K_NEXT; bra M_BIG_HIZOK;
M_BHZ6:
    setp.eq.u32 %p6, %r81, 6; @!%p6 bra M_BIG_HIZOK; setp.lt.f32 %p7, %f31, %f51; @%p7 bra M_BIG_K_NEXT;
M_BIG_HIZOK:
    mul.wide.u32 %rd16, %r63, 4; add.u64 %rd16, %rd3, %rd16;
    atom.global.add.u32 %r64, [%rd16], 1;
    setp.ge.u32 %p6, %r64, %r8; @%p6 bra M_BIG_K_NEXT;
    mad.lo.u32 %r65, %r63, %r8, %r64;
    mul.wide.u32 %rd17, %r65, 4; add.u64 %rd17, %rd4, %rd17;
    st.global.u32 [%rd17], %r78;

    setp.eq.u32 %p6, %r64, 0; setp.eq.u32 %p7, %r82, 0; and.pred %p6, %p6, %p7;
    @!%p6 bra M_BIG_K_NEXT;
    add.u32 %r66, %r13, 8; add.u32 %r66, %r66, %r63;
    mul.wide.u32 %rd18, %r66, 4; add.u64 %rd18, %rd3, %rd18;
    atom.global.exch.b32 %r67, [%rd18], 1;
    setp.eq.u32 %p7, %r67, 0; @!%p7 bra M_BIG_K_NEXT;
    atom.global.add.u32 %r68, [%rd9+32], 1;
    mul.wide.u32 %rd19, %r68, 4; add.u64 %rd19, %rd7, %rd19;
    st.global.u32 [%rd19], %r63;
    setp.lt.u32 %p8, %r68, 312; @!%p8 bra M_BIG_K_NEXT;
    add.u32 %r69, %r68, 1; atom.global.max.u32 %r67, [%rd9+17008], %r69;

M_BIG_K_NEXT:
    add.u32 %r86, %r86, 256;
    bra M_BIG_K_LOOP;
M_BIG_TRI_NEXT:
    add.u32 %r71, %r71, 1;
    bra M_BIG_TRI_LOOP;
M_BIG_DONE:
    bar.sync 0;
M_BIN_LOOP_CONT:
    bra M_BIN_LOOP;

M_PHASE1_DONE:
    // ========================================================================
    // PHASE 2: HARDWARE-COHERENT SENSE-REVERSING GPU GRID BARRIER (~1.5 us!)
    // ========================================================================
    bar.sync 0;
    setp.eq.u32 %p1, %r14, 0;
    @!%p1 bra M_GB_DONE;
    ld.global.acquire.gpu.u32 %r78, [%rd12+4];
    fence.acq_rel.gpu;
    atom.global.add.u32 %r79, [%rd12], 1;
    sub.u32 %r80, %r15, 1;
    setp.eq.u32 %p2, %r79, %r80;
    @!%p2 bra M_GB_SPIN;
    st.global.u32 [%rd12],    0;
    st.global.u32 [%rd12+8],  0;
    st.global.u32 [%rd12+12], 0;
    fence.acq_rel.gpu;
    add.u32 %r78, %r78, 1;
    st.global.release.gpu.u32 [%rd12+4], %r78;
    bra M_GB_DONE;
M_GB_SPIN:
    ld.global.acquire.gpu.u32 %r81, [%rd12+4];
    setp.ne.u32 %p2, %r81, %r78; @%p2 bra M_GB_DONE;
    bra M_GB_SPIN;
M_GB_DONE:
    bar.sync 0;

    // ========================================================================
    // PHASE 3: GRID-PERSISTENT FINE + NANITE 64-MAT CLASSIFIER / FUSED DEPTH+HIZ
    // ========================================================================
    and.b32 %r20, %r14, 15;       // lx
    shr.u32 %r21, %r14, 4;        // ly
    shr.u32 %r22, %r14, 5;        // warp_id
    and.b32 %r23, %r14, 31;       // lane_id

    and.b32 %r24, %r11, 32768;    // direct_2d
    and.b32 %r25, %r12, 65536;    // nanite_cls
    and.b32 %r26, %r12, 2048;     // direct_dep_w
    and.b32 %r27, %r12, 4096;     // direct_hiz_w
    and.b32 %r28, %r12, 1;        // late_z
    and.b32 %r29, %r11, 8;        // raw dtest
    setp.ne.u32 %p1, %r29, 0; setp.eq.u32 %p2, %r28, 0; and.pred %p1, %p1, %p2; // %p1 = dtest
    shr.u32 %r30, %r11, 4; and.b32 %r30, %r30, 7; // dop
    setp.eq.u32 %p2, %r30, 4; setp.eq.u32 %p3, %r30, 6; or.pred %p2, %p2, %p3;  // %p2 = greater_wins
    setp.eq.u32 %p3, %r30, 1; setp.eq.u32 %p4, %r30, 3; or.pred %p3, %p3, %p4; and.pred %p3, %p3, %p1; // %p3 = hiz_less
    and.pred %p4, %p2, %p1;       // %p4 = hiz_greater
    or.pred %p11, %p3, %p4;       // %p11 = hiz_any
    and.b32 %r31, %r11, 8192;
    setp.ne.u32 %p5, %r31, 0; setp.eq.u32 %p6, %r28, 0; and.pred %p5, %p5, %p6; // %p5 = use_prebin_hiz
    and.b32 %r32, %r11, 262144;   // db_en

    setp.ne.u32 %p6, %r24, 0;
    @%p6 mov.u32 %r33, %r16;
    @%p6 bra M_F_GOTN;
    ld.global.u32 %r34, [%rd9+32]; // disp_cmds[8]
    min.u32 %r33, %r34, %r16;
M_F_GOTN:
    setp.eq.u32 %p6, %r33, 0; @%p6 bra M_EXIT;

    ld.param.f32 %f1, [min_db];
    ld.param.f32 %f2, [max_db];

M_F_WS_LOOP:
    setp.eq.u32 %p6, %r14, 0;
    @!%p6 bra M_F_STEAL_DONE;
    atom.global.add.u32 %r35, [%rd12+12], 1;
    st.shared.u32 [s_work_idx], %r35;
M_F_STEAL_DONE:
    bar.sync 0;
    ld.shared.u32 %r36, [s_work_idx];
    setp.ge.u32 %p6, %r36, %r33; @%p6 bra M_EXIT;

    setp.ne.u32 %p6, %r24, 0;
    @%p6 mov.u32 %r37, %r36;
    @%p6 bra M_F_GOTT;
    mul.wide.u32 %rd13, %r36, 4; add.u64 %rd13, %rd7, %rd13;
    ld.global.nc.u32 %r37, [%rd13];
M_F_GOTT:
    setp.ge.u32 %p6, %r37, %r16; @%p6 bra M_F_NEXT;

    // tile_id = %r37
    div.u32 %r39, %r37, %r6; // ty
    rem.u32 %r38, %r37, %r6; // tx
    shl.b32 %r40, %r38, 4; add.u32 %r42, %r40, %r20; // px
    shl.b32 %r41, %r39, 4; add.u32 %r43, %r41, %r21; // py
    setp.lt.u32 %p7, %r42, %r4; setp.lt.u32 %p8, %r43, %r5; and.pred %p7, %p7, %p8; // %p7 = in_bounds
    mad.lo.u32 %r44, %r43, %r4, %r42; selp.u32 %r44, %r44, 0, %p7; // pidx

    mul.wide.u32 %rd13, %r37, 4; add.u64 %rd13, %rd3, %rd13;
    ld.global.u32 %r45, [%rd13]; min.u32 %r45, %r45, %r8; // total

    // Load orig_vis & ref_d
    selp.f32 %f11, 0f3F800000, 0f00000000, %p2;
    mov.u64 %rd14, 0xFFFFFFFFFFFFFFFF;
    @!%p7 bra M_F_AFTER_LOAD_PX;
    mul.wide.u32 %rd15, %r44, 4; add.u64 %rd15, %rd6, %rd15; ld.global.f32 %f11, [%rd15];
    mul.wide.u32 %rd16, %r44, 8; add.u64 %rd16, %rd5, %rd16; ld.global.u64 %rd14, [%rd16];
M_F_AFTER_LOAD_PX:
    mov.u64 %rd15, %rd14; // best = orig_vis

    setp.eq.u32 %p8, %r45, 0;
    @%p8 bra M_F_OUTPUT;

    // Tile bounds + Warp-uniform Y-band via redux.sync
    cvt.rn.f32.u32 %f3, %r40; cvt.rn.f32.u32 %f4, %r41;
    add.f32 %f5, %f3, 0f41800000; add.f32 %f6, %f4, 0f41800000;
    cvt.rn.f32.u32 %f7, %r42; add.f32 %f7, %f7, 0f3F000000;
    cvt.rn.f32.u32 %f8, %r43; add.f32 %f8, %f8, 0f3F000000;
    mov.b32 %r46, %f8;
    redux.sync.min.u32 %r47, %r46, 0xffffffff;
    redux.sync.max.u32 %r48, %r46, 0xffffffff;
    mov.b32 %f9, %r47; mov.b32 %f10, %r48;

    setp.eq.u32 %p9, %r32, 0;
    setp.ge.f32 %p10, %f11, %f1; setp.le.f32 %p12, %f11, %f2; and.pred %p10, %p10, %p12;
    or.pred %p9, %p9, %p10; and.pred %p9, %p9, %p7; // %p9 = pixel_active

    // Exact IEEE-754 eff_ref_d + best_d with CuRast micro-tri vis (no artificial ULP slack)
    mov.f32 %f12, %f11;
M_F_BD:
    mov.f32 %f13, %f12;
    setp.ne.u64 %p10, %rd15, 0xFFFFFFFFFFFFFFFF; and.pred %p10, %p10, %p7; and.pred %p10, %p10, %p11;
    @!%p10 bra M_F_HIZINIT;
    shr.u64 %rd16, %rd15, 32; cvt.u32.u64 %r46, %rd16; setp.le.u32 %p12, %r46, 0x3F800000; @!%p12 bra M_F_HIZINIT;
    sub.u32 %r47, 0x3F800000, %r46; selp.u32 %r46, %r47, %r46, %p2; mov.b32 %f14, %r46;
    min.f32 %f15, %f12, %f14; max.f32 %f16, %f12, %f14; selp.f32 %f13, %f15, %f16, %p3;

M_F_HIZINIT:
    mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f3F800000;
    @!%p11 bra M_F_BLOOP_INIT;
    @!%p5 bra M_F_HIZ_REDUX;
    mul.wide.u32 %rd13, %r37, 8; add.u64 %rd13, %rd8, %rd13; ld.global.nc.v2.f32 {%f17, %f18}, [%rd13];
    bra M_F_BLOOP_INIT;
M_F_HIZ_REDUX:
    mov.u32 %r46, 0x7F7FFFFF; mov.u32 %r47, 0;
    @!%p7 bra M_F_HR1; max.f32 %f14, %f13, 0f00000000; mov.b32 %r46, %f14; mov.b32 %r47, %f14;
M_F_HR1:
    redux.sync.min.u32 %r48, %r46, 0xffffffff; redux.sync.max.u32 %r49, %r47, 0xffffffff;
    setp.eq.u32 %p10, %r23, 0; @!%p10 bra M_F_HR2;
    shl.b32 %r50, %r22, 2; mov.u32 %r51, s_wmin; add.u32 %r51, %r51, %r50; st.shared.u32 [%r51], %r48;
    mov.u32 %r51, s_wmax; add.u32 %r51, %r51, %r50; st.shared.u32 [%r51], %r49;
M_F_HR2:
    bar.sync 0;
    setp.lt.u32 %p10, %r14, 8; @!%p10 bra M_F_HR3;
    shl.b32 %r50, %r14, 2;
    mov.u32 %r51, s_wmin; add.u32 %r51, %r51, %r50; ld.shared.u32 %r52, [%r51];
    mov.u32 %r51, s_wmax; add.u32 %r51, %r51, %r50; ld.shared.u32 %r53, [%r51];
    redux.sync.min.u32 %r54, %r52, 0x000000ff; redux.sync.max.u32 %r55, %r53, 0x000000ff;
    setp.eq.u32 %p12, %r14, 0; @!%p12 bra M_F_HR3;
    mov.b32 %f14, %r54; st.shared.f32 [s_tile_zmin], %f14;
    mov.b32 %f15, %r55; st.shared.f32 [s_tile_zmax], %f15;
M_F_HR3:
    bar.sync 0;
    ld.shared.f32 %f17, [s_tile_zmin]; ld.shared.f32 %f18, [s_tile_zmax];

M_F_BLOOP_INIT:
    mul.lo.u32 %r49, %r37, %r8; // bin_base
    mov.u32 %r50, 0;            // base
M_F_BLOOP:
    setp.ge.u32 %p10, %r50, %r45; @%p10 bra M_F_OUTPUT;
    sub.u32 %r51, %r45, %r50; min.u32 %r51, %r51, 64;

    setp.eq.u32 %p10, %r14, 0; @%p10 st.shared.u32 [s_valid_cnt], 0;
    bar.sync 0;

    setp.lt.u32 %p10, %r14, %r51; @!%p10 bra M_F_ALOAD;
    add.u32 %r52, %r49, %r50; add.u32 %r52, %r52, %r14;
    mul.wide.u32 %rd13, %r52, 4; add.u64 %rd13, %rd4, %rd13;
    ld.global.nc.u32 %r53, [%rd13]; // tid
    mul.wide.u32 %rd16, %r53, 80; add.u64 %rd16, %rd2, %rd16;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd16];
    ld.global.nc.v4.f32 {%f24, %f25, %f26, %f27}, [%rd16+16];
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16+32];
    ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16+48];
    ld.global.nc.u32    %r54,                     [%rd16+76];

    // Loader-time Hi-Z cull (exact IEEE-754)
    @!%p3 bra M_F_HC4;
    min.f32 %f36, %f22, %f26; min.f32 %f36, %f36, %f30; max.f32 %f36, %f36, 0f00000000; min.f32 %f36, %f36, 0f3F800000;
    setp.gt.f32 %p12, %f36, %f18; @%p12 bra M_F_ALOAD;
    bra M_F_HOK;
M_F_HC4:
    @!%p4 bra M_F_HOK;
    max.f32 %f36, %f22, %f26; max.f32 %f36, %f36, %f30; max.f32 %f36, %f36, 0f00000000; min.f32 %f36, %f36, 0f3F800000;
    setp.lt.f32 %p12, %f36, %f17; @%p12 bra M_F_ALOAD;
M_F_HOK:

    and.b32 %r55, %r54, 0xFFFF; cvt.rn.f32.u32 %f37, %r55;
    add.f32 %f38, %f35, 0f3F800000; add.f32 %f39, %f37, 0f3F800000;
    setp.le.f32 %p12, %f5, %f33; setp.gt.f32 %p13, %f3, %f38; or.pred %p12, %p12, %p13;
    setp.le.f32 %p13, %f6, %f34; or.pred %p12, %p12, %p13;
    setp.gt.f32 %p13, %f4, %f39; or.pred %p12, %p12, %p13; @%p12 bra M_F_ALOAD;

    atom.shared.add.u32 %r56, [s_valid_cnt], 1;
    shl.b32 %r57, %r56, 4;
    mov.u32 %r58, s_bbox; add.u32 %r58, %r58, %r57; st.shared.v4.f32 [%r58], {%f33, %f34, %f38, %f39};
    mov.u32 %r58, s_zinv; add.u32 %r58, %r58, %r57; st.shared.v4.f32 [%r58], {%f22, %f26, %f30, %f32};

    sub.f32 %f40, %f28, %f24; sub.f32 %f41, %f29, %f25;
    setp.lt.f32 %p12, %f25, %f29; setp.eq.f32 %p13, %f25, %f29; setp.lt.f32 %p14, %f24, %f28; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.f32 %f42, %f24, %f28, %p12; selp.f32 %f43, %f25, %f29, %p12;
    mov.u32 %r58, s_e0; add.u32 %r58, %r58, %r57; st.shared.v4.f32 [%r58], {%f42, %f43, %f40, %f41};
    setp.lt.f32 %p12, %f41, 0f00000000; setp.eq.f32 %p13, %f41, 0f00000000; setp.gt.f32 %p14, %f40, 0f00000000; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.u32 %r59, 0x20000000, 0, %p12;

    sub.f32 %f40, %f20, %f28; sub.f32 %f41, %f21, %f29;
    setp.lt.f32 %p12, %f29, %f21; setp.eq.f32 %p13, %f29, %f21; setp.lt.f32 %p14, %f28, %f20; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.f32 %f42, %f28, %f20, %p12; selp.f32 %f43, %f29, %f21, %p12;
    mov.u32 %r58, s_e1; add.u32 %r58, %r58, %r57; st.shared.v4.f32 [%r58], {%f42, %f43, %f40, %f41};
    setp.lt.f32 %p12, %f41, 0f00000000; setp.eq.f32 %p13, %f41, 0f00000000; setp.gt.f32 %p14, %f40, 0f00000000; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.u32 %r60, 0x40000000, 0, %p12; or.b32 %r59, %r59, %r60;

    sub.f32 %f40, %f24, %f20; sub.f32 %f41, %f25, %f21;
    setp.lt.f32 %p12, %f21, %f25; setp.eq.f32 %p13, %f21, %f25; setp.lt.f32 %p14, %f20, %f24; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.f32 %f42, %f20, %f24, %p12; selp.f32 %f43, %f21, %f25, %p12;
    mov.u32 %r58, s_e2; add.u32 %r58, %r58, %r57; st.shared.v4.f32 [%r58], {%f42, %f43, %f40, %f41};
    setp.lt.f32 %p12, %f41, 0f00000000; setp.eq.f32 %p13, %f41, 0f00000000; setp.gt.f32 %p14, %f40, 0f00000000; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.u32 %r60, 0x80000000, 0, %p12; or.b32 %r59, %r59, %r60;

    and.b32 %r53, %r53, 0x1FFFFFFF; or.b32 %r59, %r59, %r53;
    shl.b32 %r57, %r56, 2; mov.u32 %r58, s_tid_tl; add.u32 %r58, %r58, %r57; st.shared.u32 [%r58], %r59;

M_F_ALOAD:
    bar.sync 0;
    ld.shared.u32 %r52, [s_valid_cnt];
    setp.eq.u32 %p10, %r52, 0; @%p10 bra M_F_BNEXT;
    @!%p9 bra M_F_BNEXT_SYNC;

    mov.u32 %r53, 0;
M_F_TLOOP:
    setp.ge.u32 %p10, %r53, %r52; @%p10 bra M_F_BNEXT_SYNC;
    shl.b32 %r54, %r53, 4;
    mov.u32 %r55, s_bbox; add.u32 %r55, %r55, %r54; ld.shared.v4.f32 {%f44, %f45, %f46, %f47}, [%r55];
    setp.lt.f32 %p12, %f10, %f45; setp.gt.f32 %p13, %f9, %f47; or.pred %p12, %p12, %p13; @%p12 bra M_F_TNEXT;
    setp.lt.f32 %p12, %f7, %f44;  setp.gt.f32 %p13, %f7, %f46; or.pred %p12, %p12, %p13;
    setp.lt.f32 %p13, %f8, %f45;  or.pred %p12, %p12, %p13;
    setp.gt.f32 %p13, %f8, %f47;  or.pred %p12, %p12, %p13; @%p12 bra M_F_TNEXT;

    shl.b32 %r56, %r53, 2; mov.u32 %r57, s_tid_tl; add.u32 %r57, %r57, %r56; ld.shared.u32 %r58, [%r57];

    mov.u32 %r55, s_e0; add.u32 %r55, %r55, %r54; ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r55];
    sub.f32 %f52, %f8, %f49; sub.f32 %f53, %f7, %f48; mul.rn.f32 %f54, %f51, %f53; neg.f32 %f68, %f54; fma.rn.f32 %f68, %f51, %f53, %f68; neg.f32 %f54, %f54; fma.rn.f32 %f55, %f50, %f52, %f54; sub.rn.f32 %f55, %f55, %f68;
    and.b32 %r59, %r58, 0x20000000; setp.ne.u32 %p12, %r59, 0;
    setp.lt.f32 %p13, %f55, 0f00000000; setp.le.f32 %p14, %f55, 0f00000000;
    selp.u32 %r60, 1, 0, %p13; selp.u32 %r61, 1, 0, %p14; selp.u32 %r60, %r60, %r61, %p12; setp.ne.u32 %p13, %r60, 0; @%p13 bra M_F_TNEXT;

    mov.u32 %r55, s_e1; add.u32 %r55, %r55, %r54; ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r55];
    sub.f32 %f52, %f8, %f49; sub.f32 %f53, %f7, %f48; mul.rn.f32 %f54, %f51, %f53; neg.f32 %f68, %f54; fma.rn.f32 %f68, %f51, %f53, %f68; neg.f32 %f54, %f54; fma.rn.f32 %f56, %f50, %f52, %f54; sub.rn.f32 %f56, %f56, %f68;
    and.b32 %r59, %r58, 0x40000000; setp.ne.u32 %p12, %r59, 0;
    setp.lt.f32 %p13, %f56, 0f00000000; setp.le.f32 %p14, %f56, 0f00000000;
    selp.u32 %r60, 1, 0, %p13; selp.u32 %r61, 1, 0, %p14; selp.u32 %r60, %r60, %r61, %p12; setp.ne.u32 %p13, %r60, 0; @%p13 bra M_F_TNEXT;

    mov.u32 %r55, s_e2; add.u32 %r55, %r55, %r54; ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r55];
    sub.f32 %f52, %f8, %f49; sub.f32 %f53, %f7, %f48; mul.rn.f32 %f54, %f51, %f53; neg.f32 %f68, %f54; fma.rn.f32 %f68, %f51, %f53, %f68; neg.f32 %f54, %f54; fma.rn.f32 %f57, %f50, %f52, %f54; sub.rn.f32 %f57, %f57, %f68;
    and.b32 %r59, %r58, 0x80000000; setp.ne.u32 %p12, %r59, 0;
    setp.lt.f32 %p13, %f57, 0f00000000; setp.le.f32 %p14, %f57, 0f00000000;
    selp.u32 %r60, 1, 0, %p13; selp.u32 %r61, 1, 0, %p14; selp.u32 %r60, %r60, %r61, %p12; setp.ne.u32 %p13, %r60, 0; @%p13 bra M_F_TNEXT;

    mov.u32 %r55, s_zinv; add.u32 %r55, %r55, %r54; ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r55];
    mul.f32 %f55, %f55, %f51; mul.f32 %f56, %f56, %f51;
    sub.f32 %f57, 0f3F800000, %f55; sub.f32 %f57, %f57, %f56;
    sub.f32 %f49, %f49, %f48; sub.f32 %f50, %f50, %f48;
    fma.rn.f32 %f58, %f56, %f49, %f48; fma.rn.f32 %f58, %f57, %f50, %f58;
    max.f32 %f58, %f58, 0f00000000; min.f32 %f58, %f58, 0f3F800000;

    @!%p3 bra M_F_DT4;
    setp.gt.f32 %p12, %f58, %f13; @%p12 bra M_F_TNEXT;
    setp.eq.u32 %p13, %r30, 1; setp.ge.f32 %p14, %f58, %f11; and.pred %p13, %p13, %p14; @%p13 bra M_F_TNEXT;
    bra M_F_DOK;
M_F_DT4:
    @!%p4 bra M_F_DTOTH;
    setp.lt.f32 %p12, %f58, %f13; @%p12 bra M_F_TNEXT;
    setp.eq.u32 %p13, %r30, 4; setp.le.f32 %p14, %f58, %f11; and.pred %p13, %p13, %p14; @%p13 bra M_F_TNEXT;
    bra M_F_DOK;
M_F_DTOTH:
    @!%p1 bra M_F_DOK;
    setp.eq.u32 %p12, %r30, 0; @%p12 bra M_F_TNEXT;
    setp.eq.u32 %p12, %r30, 7; @%p12 bra M_F_DOK;
    setp.eq.u32 %p12, %r30, 5; @!%p12 bra M_F_DTEQ; setp.eq.f32 %p13, %f58, %f11; @%p13 bra M_F_TNEXT; bra M_F_DOK;
M_F_DTEQ:
    setp.ne.f32 %p13, %f58, %f11; @%p13 bra M_F_TNEXT;

M_F_DOK:
    and.b32 %r59, %r58, 0x1FFFFFFF;
    setp.eq.u32 %p12, %r30, 7; not.pred %p13, %p1; or.pred %p12, %p12, %p13;
    @!%p12 bra M_F_PACKD;
    not.b32 %r60, %r59; bra M_F_PACK;
M_F_PACKD:
    // Equal-depth later-wins tie-break (Vulkan LEQUAL/GEQUAL/EQUAL/ALWAYS): bit31-inverted ~tid
    setp.eq.u32 %p12, %r30, 3; setp.eq.u32 %p13, %r30, 6; or.pred %p12, %p12, %p13;
    setp.eq.u32 %p13, %r30, 2; or.pred %p12, %p12, %p13;
    not.b32 %r61, %r59; selp.u32 %r59, %r61, %r59, %p12;
    mov.b32 %r60, %f58; and.b32 %r60, %r60, 0x7FFFFFFF;
    sub.u32 %r61, 0x3F800000, %r60; selp.u32 %r60, %r61, %r60, %p2;
M_F_PACK:
    mov.b64 %rd16, {%r59, %r60};
    setp.lt.u64 %p12, %rd16, %rd15;
    @!%p12 bra M_F_TNEXT;
    mov.u64 %rd15, %rd16; mov.f32 %f13, %f58;

M_F_TNEXT:
    add.u32 %r53, %r53, 1; bra M_F_TLOOP;

M_F_BNEXT_SYNC:
    bar.sync 0;
    // Live Tile Hi-Z tightening via Hopper hardware redux.sync.min/max.u32 when more 64-tri batches remain!
    add.u32 %r52, %r50, 64;
    setp.lt.u32 %p10, %r52, %r45;
    or.pred %p12, %p3, %p4;
    and.pred %p10, %p10, %p12;
    @!%p10 bra M_F_BNEXT;
    mov.u32 %r53, 0x7F7FFFFF; mov.u32 %r54, 0;
    @!%p7 bra M_F_LT1;
    max.f32 %f44, %f13, 0f00000000; mov.b32 %r53, %f44; mov.b32 %r54, %f44;
M_F_LT1:
    redux.sync.min.u32 %r55, %r53, 0xffffffff;
    redux.sync.max.u32 %r56, %r54, 0xffffffff;
    setp.eq.u32 %p12, %r23, 0; @!%p12 bra M_F_LT2;
    shl.b32 %r57, %r22, 2;
    mov.u32 %r58, s_wmin; add.u32 %r58, %r58, %r57; st.shared.u32 [%r58], %r55;
    mov.u32 %r58, s_wmax; add.u32 %r58, %r58, %r57; st.shared.u32 [%r58], %r56;
M_F_LT2:
    bar.sync 0;
    setp.lt.u32 %p12, %r14, 8; @!%p12 bra M_F_LT3;
    shl.b32 %r57, %r14, 2;
    mov.u32 %r58, s_wmin; add.u32 %r58, %r58, %r57; ld.shared.u32 %r59, [%r58];
    mov.u32 %r58, s_wmax; add.u32 %r58, %r58, %r57; ld.shared.u32 %r60, [%r58];
    redux.sync.min.u32 %r61, %r59, 0x000000ff;
    redux.sync.max.u32 %r62, %r60, 0x000000ff;
    setp.eq.u32 %p13, %r14, 0; @!%p13 bra M_F_LT3;
    mov.b32 %f44, %r61; st.shared.f32 [s_tile_zmin], %f44;
    mov.b32 %f45, %r62; st.shared.f32 [s_tile_zmax], %f45;
M_F_LT3:
    bar.sync 0;
    ld.shared.f32 %f17, [s_tile_zmin];
    ld.shared.f32 %f18, [s_tile_zmax];
M_F_BNEXT:
    add.u32 %r50, %r50, 64; bra M_F_BLOOP;

M_F_OUTPUT:
    // Case A: Fused DepthOnly + Hardware Redux Hi-Z (direct_dep_w)
    setp.ne.u32 %p10, %r26, 0;
    @!%p10 bra M_F_OUT_VIS;

    mov.f32 %f44, %f11;
    setp.ne.u64 %p12, %rd15, 0xFFFFFFFFFFFFFFFF; and.pred %p12, %p12, %p7;
    @!%p12 bra M_F_OUT_HIZ;
    setp.ne.u64 %p13, %rd14, 0xFFFFFFFFFFFFFFFF;
    @!%p13 bra M_F_OUT_DWR;
    mul.wide.u32 %rd13, %r44, 8; add.u64 %rd13, %rd5, %rd13;
    mov.u64 %rd16, 0xFFFFFFFFFFFFFFFF; st.global.u64 [%rd13], %rd16;
M_F_OUT_DWR:
    shr.u64 %rd16, %rd15, 32; cvt.u32.u64 %r52, %rd16;
    setp.le.u32 %p13, %r52, 0x3F800000; @!%p13 bra M_F_OUT_HIZ;
    sub.u32 %r53, 0x3F800000, %r52; selp.u32 %r52, %r53, %r52, %p2;
    mov.b32 %f44, %r52;
    mul.wide.u32 %rd13, %r44, 4; add.u64 %rd13, %rd6, %rd13; st.global.f32 [%rd13], %f44;
M_F_OUT_HIZ:
    setp.eq.u32 %p12, %r27, 0; @%p12 bra M_F_CLR_TC;
    mov.u32 %r52, 0x7F7FFFFF; mov.u32 %r53, 0;
    @!%p7 bra M_F_OH1; max.f32 %f45, %f44, 0f00000000; mov.b32 %r52, %f45; mov.b32 %r53, %f45;
M_F_OH1:
    redux.sync.min.u32 %r54, %r52, 0xffffffff; redux.sync.max.u32 %r55, %r53, 0xffffffff;
    setp.eq.u32 %p13, %r23, 0; @!%p13 bra M_F_OH2;
    shl.b32 %r56, %r22, 2;
    mov.u32 %r57, s_wmin; add.u32 %r57, %r57, %r56; st.shared.u32 [%r57], %r54;
    mov.u32 %r57, s_wmax; add.u32 %r57, %r57, %r56; st.shared.u32 [%r57], %r55;
M_F_OH2:
    bar.sync 0;
    setp.lt.u32 %p13, %r14, 8; @!%p13 bra M_F_CLR_TC;
    shl.b32 %r56, %r14, 2;
    mov.u32 %r57, s_wmin; add.u32 %r57, %r57, %r56; ld.shared.u32 %r58, [%r57];
    mov.u32 %r57, s_wmax; add.u32 %r57, %r57, %r56; ld.shared.u32 %r59, [%r57];
    redux.sync.min.u32 %r60, %r58, 0x000000ff; redux.sync.max.u32 %r61, %r59, 0x000000ff;
    setp.eq.u32 %p14, %r14, 0; @!%p14 bra M_F_CLR_TC;
    mul.wide.u32 %rd13, %r37, 8; add.u64 %rd13, %rd8, %rd13; st.global.v2.u32 [%rd13], {%r60, %r61};
    bra M_F_CLR_TC;

M_F_OUT_VIS:
    // Case B: Write winning VisBuf (if changed) + Optional Nanite 64-Material Inline Tile Classifier!
    setp.ne.u64 %p12, %rd15, %rd14; and.pred %p12, %p12, %p7;
    @!%p12 bra M_F_NANITE_CHK;
    mul.wide.u32 %rd13, %r44, 8; add.u64 %rd13, %rd5, %rd13; st.global.u64 [%rd13], %rd15;

M_F_NANITE_CHK:
    setp.ne.u32 %p12, %r25, 0; @!%p12 bra M_F_CLR_TC;
    // Nanite 128-Material Inline Tile Classification via Hopper Hardware redux.sync.or.b32!
    setp.lt.u32 %p13, %r14, 4; @!%p13 bra M_F_N1;
    shl.b32 %r52, %r14, 2; mov.u32 %r53, s_mmask; add.u32 %r53, %r53, %r52; st.shared.u32 [%r53], 0;
M_F_N1:
    bar.sync 0;
    mov.u32 %r52, 0; mov.u32 %r53, 0; mov.u32 %r60, 0; mov.u32 %r61, 0;
    setp.ne.u64 %p13, %rd15, 0xFFFFFFFFFFFFFFFF; and.pred %p13, %p13, %p7;
    @!%p13 bra M_F_N2;
    cvt.u32.u64 %r54, %rd15; // winning tid (decode bit31-inverted later-wins tid!)
    and.b32 %r55, %r54, 0x80000000; setp.ne.u32 %p14, %r55, 0;
    not.b32 %r55, %r54; selp.u32 %r54, %r55, %r54, %p14;
    mul.wide.u32 %rd13, %r54, 80; add.u64 %rd13, %rd2, %rd13;
    ld.global.nc.u32 %r55, [%rd13+76]; // idx.w
    shr.u32 %r55, %r55, 16; and.b32 %r55, %r55, 0xFFF; // did
    shr.u32 %r56, %r55, 2; add.u32 %r56, %r56, 5632;
    mul.wide.u32 %rd13, %r56, 4; add.u64 %rd13, %rd9, %rd13;
    ld.global.nc.u32 %r57, [%rd13];
    and.b32 %r58, %r55, 3; shl.b32 %r58, %r58, 3;
    shr.u32 %r57, %r57, %r58; and.b32 %r57, %r57, 127; // m (0..127)
    and.b32 %r58, %r57, 31; mov.u32 %r59, 1; shl.b32 %r58, %r59, %r58;
    shr.u32 %r59, %r57, 5;
    setp.eq.u32 %p14, %r59, 0; @%p14 mov.u32 %r52, %r58;
    setp.eq.u32 %p14, %r59, 1; @%p14 mov.u32 %r53, %r58;
    setp.eq.u32 %p14, %r59, 2; @%p14 mov.u32 %r60, %r58;
    setp.eq.u32 %p14, %r59, 3; @%p14 mov.u32 %r61, %r58;
M_F_N2:
    redux.sync.or.b32 %r54, %r52, 0xffffffff;
    redux.sync.or.b32 %r55, %r53, 0xffffffff;
    redux.sync.or.b32 %r62, %r60, 0xffffffff;
    redux.sync.or.b32 %r63, %r61, 0xffffffff;
    setp.eq.u32 %p13, %r23, 0; @!%p13 bra M_F_N3;
    setp.ne.u32 %p14, %r54, 0; @%p14 atom.shared.or.b32 %r56, [s_mmask+0],  %r54;
    setp.ne.u32 %p14, %r55, 0; @%p14 atom.shared.or.b32 %r56, [s_mmask+4],  %r55;
    setp.ne.u32 %p14, %r62, 0; @%p14 atom.shared.or.b32 %r56, [s_mmask+8],  %r62;
    setp.ne.u32 %p14, %r63, 0; @%p14 atom.shared.or.b32 %r56, [s_mmask+12], %r63;
M_F_N3:
    bar.sync 0;
    setp.ge.u32 %p13, %r14, 4; @%p13 bra M_F_CLR_TC;
    shl.b32 %r60, %r14, 5; // m_off
    shl.b32 %r55, %r14, 2; mov.u32 %r56, s_mmask; add.u32 %r56, %r56, %r55; ld.shared.u32 %r54, [%r56];
M_F_NLP:
    setp.eq.u32 %p14, %r54, 0; @%p14 bra M_F_CLR_TC;
    brev.b32 %r55, %r54; clz.b32 %r55, %r55; add.u32 %r55, %r55, %r60; // mid (0..127)
    sub.u32 %r56, %r54, 1; and.b32 %r54, %r54, %r56;
    shl.b32 %r57, %r55, 2; add.u32 %r57, %r57, 5120;
    mul.wide.u32 %rd13, %r57, 4; add.u64 %rd13, %rd9, %rd13;
    atom.global.add.u32 %r58, [%rd13], 1;
    add.u32 %r59, %r55, 1; mad.lo.u32 %r59, %r59, %r16, %r58;
    mul.wide.u32 %rd13, %r59, 4; add.u64 %rd13, %rd7, %rd13;
    st.global.u32 [%rd13], %r37;
    bra M_F_NLP;

M_F_CLR_TC:
    setp.eq.u32 %p10, %r14, 0; @!%p10 bra M_F_NEXT;
    mul.wide.u32 %rd13, %r37, 4; add.u64 %rd13, %rd3, %rd13; st.global.u32 [%rd13], 0;
    setp.eq.u32 %p12, %r24, 0; @!%p12 bra M_F_NEXT;
    add.u32 %r52, %r13, 8; add.u32 %r52, %r52, %r37;
    mul.wide.u32 %rd13, %r52, 4; add.u64 %rd13, %rd3, %rd13; st.global.u32 [%rd13], 0;

M_F_NEXT:
    bar.sync 0;
    bra M_F_WS_LOOP;

M_EXIT:
    ret;
}
)PTX";

bool sm_hopper_init_mega_uber(SmDevice* dev) {
    auto& H = dev->hopper;
    if (!dev->fn.CreateCuModuleNVX || !dev->fn.CreateCuFunctionNVX) return false;
    VkCuModuleCreateInfoNVX mci{VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX, nullptr,
                                strlen(kPtxUberMegaBinFine) + 1, kPtxUberMegaBinFine};
    VkResult r = dev->fn.CreateCuModuleNVX(dev->real_dev, &mci, nullptr, &H.mod_uber_mega);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[SmRast-Hopper] WARN: vkCreateCuModuleNVX(uber_mega) failed (%d)\n", r);
        if (H.libcuda_dl) {
            using CUres = int;
            auto pRet = (CUres(*)(void**, int))dlsym(H.libcuda_dl, "cuDevicePrimaryCtxRetain");
            auto pSet = (CUres(*)(void*))dlsym(H.libcuda_dl, "cuCtxSetCurrent");
            auto pMod = (CUres(*)(void**, const void*, unsigned, int*, void**))dlsym(H.libcuda_dl, "cuModuleLoadDataEx");
            if (pRet && pSet && pMod) {
                void* c = nullptr; pRet(&c, 0); pSet(c);
                char ebuf[4096] = {0}; int opts[2] = {5, 6}; void* vals[2] = {ebuf, (void*)sizeof(ebuf)};
                void* m = nullptr; pMod(&m, kPtxUberMegaBinFine, 2, opts, vals);
                if (ebuf[0]) fprintf(stderr, "[SmRast-Hopper] ptxas(uber_mega): %s\n", ebuf);
            }
        }
        H.mod_uber_mega = VK_NULL_HANDLE;
        return false;
    }
    VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                  H.mod_uber_mega, "hopper_uber_mega_bin_fine_hiz"};
    if (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_uber_mega_bf) != VK_SUCCESS) {
        H.fn_uber_mega_bf = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

void sm_hopper_destroy_mega_uber(SmDevice* dev) {
    auto& H = dev->hopper;
    if (H.fn_uber_mega_bf && dev->fn.DestroyCuFunctionNVX) {
        dev->fn.DestroyCuFunctionNVX(dev->real_dev, H.fn_uber_mega_bf, nullptr);
        H.fn_uber_mega_bf = VK_NULL_HANDLE;
    }
    if (H.mod_uber_mega && dev->fn.DestroyCuModuleNVX) {
        dev->fn.DestroyCuModuleNVX(dev->real_dev, H.mod_uber_mega, nullptr);
        H.mod_uber_mega = VK_NULL_HANDLE;
    }
}

bool sm_hopper_try_uber_mega_bin_fine(SmCommandBuffer* scb,
                                      uint64_t clip_verts_bda,
                                      uint64_t tris_bda,
                                      uint64_t tile_counts_bda,
                                      uint64_t tile_bins_bda,
                                      uint64_t vis_bda,
                                      uint64_t depth_bda,
                                      uint64_t active_tiles_bda,
                                      uint64_t tile_hiz_bda,
                                      uint64_t disp_cmds_bda,
                                      uint64_t mega_meta_bda,
                                      uint64_t mega_idx_bda,
                                      uint32_t mega_base,
                                      uint32_t K,
                                      uint32_t vert_stride_vec4,
                                      uint32_t W, uint32_t H_px,
                                      uint32_t tx, uint32_t ty,
                                      uint32_t max_tris_per_tile,
                                      uint32_t bin_flags,
                                      uint32_t bin_flags2,
                                      uint32_t fine_flags,
                                      uint32_t fine_flags2,
                                      float vp_x, float vp_y, float vp_w, float vp_h,
                                      float vp_min_d, float vp_max_d,
                                      int32_t sc_x0, int32_t sc_y0, int32_t sc_x1, int32_t sc_y1,
                                      float dbias_const, float dbias_slope, float dbias_clamp,
                                      float min_db, float max_db,
                                      uint32_t extra_v_base, uint32_t extra_t_base,
                                      uint32_t meta_idx,
                                      uint64_t sync_bda) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (((bin_flags | fine_flags) & 0x10000000u) != 0u) return false;
    static const bool kEnableMegaUber = []() -> bool {
        const char* s = getenv("SMRAST_HOPPER_MEGA_UBER");
        return (s && strcmp(s, "1") == 0);
    }();
    uint64_t eff_sync_bda = sync_bda ? sync_bda : H.sync_bda;
    if (!kEnableMegaUber || !H.ready || !H.use_uber_kernel || !H.fn_uber_mega_bf || eff_sync_bda == 0) return false;
    if (K == 0 || clip_verts_bda == 0 || tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 ||
        vis_bda == 0 || depth_bda == 0 || active_tiles_bda == 0 || disp_cmds_bda == 0 || mega_meta_bda == 0)
        return false;
    // Exclude MSAA 2x/4x, peel_mode (discard/blend_peel), small_tri_direct, user gl_ClipDistance/CullDistance
    if (((bin_flags | fine_flags) & 0x30000000u) != 0u) return false;
    if ((bin_flags2 & 4u) != 0u) return false;
    if ((fine_flags & 65536u) != 0u) return false;
    if ((fine_flags2 & 2u) != 0u) return false;
    if (((bin_flags2 >> 5u) & 0xFu) != 0u || ((bin_flags2 >> 19u) & 7u) != 0u) return false; // user clip/cull
    if ((bin_flags2 & 131072u) != 0u) return false; // GS prim_id override
    if (((bin_flags & 8192u) != 0u || (fine_flags & 8192u) != 0u || (fine_flags2 & 4096u) != 0u) && tile_hiz_bda == 0)
        return false;

    uint32_t grid_ctas = std::max(1u, H.sm_count * 2u); // 2 co-resident CTAs/SM guaranteed by .minnctapersm 2 (156 CTAs on H20)!
    if (const char* uenv = getenv("SMRAST_HOPPER_UBER_CTAS"); uenv && uenv[0]) {
        int v = atoi(uenv);
        if (v >= 1 && v <= (int)(H.sm_count * 2u)) grid_ctas = (uint32_t)v;
    }
    const void* params[] = {
        &clip_verts_bda, &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda,
        &active_tiles_bda, &tile_hiz_bda, &disp_cmds_bda, &mega_meta_bda, &mega_idx_bda, &eff_sync_bda,
        &mega_base, &K, &vert_stride_vec4, &W, &H_px, &tx, &ty, &max_tris_per_tile,
        &bin_flags, &bin_flags2, &fine_flags, &fine_flags2,
        &vp_x, &vp_y, &vp_w, &vp_h, &vp_min_d, &vp_max_d,
        &sc_x0, &sc_y0, &sc_x1, &sc_y1,
        &dbias_const, &dbias_slope, &dbias_clamp, &min_db, &max_db,
        &extra_v_base, &extra_t_base, &meta_idx
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_uber_mega_bf,
                         grid_ctas, 1, 1, 256, 1, 1, 0, 42, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.uber_mega_bin_fine.fetch_add(1, std::memory_order_relaxed);
    return true;
}
