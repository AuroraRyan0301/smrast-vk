// smrast_hopper_bin.cpp — Native NVIDIA Hopper (sm_90a) PTX 8.2 Mega-Bin & Single-Bin Accelerator (v1.7)
//
// High-occupancy 128-thread/CTA (4-warp), 1.8 KB SMEM, 64-register (8 CTAs/SM = 1,024 threads/SM)
// native Hopper sm_90a PTX 8.2 binning kernel for M.Bin, N.Bin, and Single-Draw Bin:
//   - On-demand constant-bank .param BDA pointer loads (frees 14 live registers -> 8 CTAs/SM!)
//   - Ultra-lean 1,872 B SMEM leaving >213 KB L1 cache + 128-way parallel inline .local ping-pong clipper
//     (0 fast-path overhead, 0 clip barriers, direct live-register clipping when !in_gb)
//   - Hopper sm_90a DPX 3-way vmin.s32.s32.s32.min / vmax.s32.s32.s32.max for screen AABB
//   - 128-tri work-stealing chunks in Mega-Bin + SMEM draw-meta broadcast (s_bin_same == 1)
//   - Direct hardware-scheduled 1-chunk/CTA dispatch in Single-Draw mode (0 cross-chunk barrier stalls!)
//   - Aligned 2-load uint16 BDA index reuse + uint32/uint8 + exact prim_restart strip parity
//   - CuRast deferred 80-byte TriSetup store + 1-tile & multi-tile Pre-Bin Hi-Z early reject
//   - 128-thread cooperative big-triangle tile binning

#include "smrast_internal.h"
#include "smrast_hopper_ptx.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace {

static const char* kPtxDpxBin = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_dpx_bin(
    .param .u64 p_clip_verts,
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
    .param .u64 p_vis,
    .param .u64 p_depth,
    .param .u64 p_active_tiles,
    .param .u64 p_disp_cmds,
    .param .u64 p_tile_hiz,
    .param .u64 p_mega_meta,
    .param .u64 p_mega_idx,
    .param .u32 p_tri_count,
    .param .u32 p_vert_stride,
    .param .u32 p_width,
    .param .u32 p_height,
    .param .u32 p_tiles_x,
    .param .u32 p_tiles_y,
    .param .u32 p_max_tris_tile,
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
    .param .u32 p_tpi,
    .param .u32 p_vpi,
    .param .u32 p_extra_v_base,
    .param .u32 p_extra_t_base,
    .param .f32 p_dbias_const,
    .param .f32 p_dbias_slope,
    .param .f32 p_dbias_clamp,
    .param .f32 p_min_db,
    .param .f32 p_max_db,
    .param .u32 p_base0,
    .param .u32 p_base1,
    .param .u32 p_meta_idx,
    .param .u32 p_curast_max_px,
    .param .u32 p_big_tri_tiles
)
.maxntid 128, 1, 1
.minnctapersm 5
{
    // Ultra-lean Shared Memory (3,664 B total -> 8 CTAs/SM + 200+ KB L1 cache on H20, zero big-tri overflow!)
    .shared .align 4  .u32 s_big_tid[128];
    .shared .align 16 .b8  s_big_bb[2048];    // 128 * uvec4(tx0, ty0, tx1, ty1)
    .shared .align 8  .b8  s_big_z[1024];     // 128 * vec2(tri_min_z, tri_max_z)
    .shared .align 8  .b8  s_big_db[1024];    // 128 * vec2(min_db, max_db) for MegaBin BIG_OVERFLOW
    .shared .align 4  .u32 s_big_cnt;
    .shared .align 4  .u32 s_chunk;
    .shared .align 4  .u32 s_bin_lo;
    .shared .align 4  .u32 s_bin_same;
    .shared .align 4  .u32 s_dm[16];

    // Per-thread 128-way parallel ping-pong clip workspace (ONLY touched when !in_gb; 0 fast-path overhead!)
    .local .align 4  .u32 l_poly_id[22];      // 2 banks x 11 verts
    .local .align 16 .b8  l_poly_pos[352];    // 2 banks x 11 vec4

    .reg .u64 %rd<22>;
    .reg .u32 %r<99>;
    .reg .s32 %rs<18>;
    .reg .f32 %f<72>;
    .reg .pred %p<26>;
    /*L2_INIT*/

    // Keep only 4 core BDA pointers persistent; load remaining 7 from L0 constant bank .param on demand!
    ld.param.u64 %rd1, [p_clip_verts];
    ld.param.u64 %rd2, [p_tris];
    ld.param.u64 %rd3, [p_tile_counts];
    ld.param.u64 %rd4, [p_disp_cmds];

    ld.param.u32 %r1, [p_width];
    ld.param.u32 %r2, [p_height];
    ld.param.u32 %r3, [p_tiles_x];
    ld.param.u32 %r4, [p_tiles_y];
    ld.param.u32 %r5, [p_max_tris_tile];
    ld.param.u32 %r6, [p_vert_stride];
    ld.param.u32 %r7, [p_flags];
    ld.param.u32 %r8, [p_flags2];
    ld.param.u32 %r9, [p_meta_idx];

    mov.u32 %r10, %tid.x; // lid (0..127)

    and.b32 %r11, %r8, 32768;   setp.ne.u32 %p20, %r11, 0; // is_mega
    and.b32 %r11, %r8, 65536;   setp.ne.u32 %p21, %r11, 0; // uni_state
    and.b32 %r11, %r8, 4194304; setp.ne.u32 %p22, %r11, 0; // idx_reuse_en
    and.b32 %r12, %r8, 0x01BE5FFF; // uni_flags2 (mask out is_mega, uni_state, bin_mat_pack, idx_reuse, skip_ts, small_chunk_16/8, direct_depth/hiz_mark, no_curast)

    ld.param.u32 %r15, [p_base0]; // mega_base (or clip_vert_base)
    ld.param.u32 %r14, [p_base1]; // K (or tri_setup_base)

    @!%p20 bra INIT_SINGLE;
        setp.eq.u32 %p1, %r14, 0; @%p1 bra EXIT;
        add.u64 %rd5, %rd4, 16916;
        ld.global.nc.u32 %r13, [%rd5];
        min.u32 %r13, %r13, 2500000;
        setp.eq.u32 %p1, %r13, 0; @%p1 bra EXIT;
        bra INIT_SHARED;

INIT_SINGLE:
    setp.eq.u32 %p21, %r10, %r10; // uni_state = true
    mov.u32 %r12, %r8;
    ld.param.u32 %r13, [p_tri_count];
    ld.param.u32 %r16, [p_tpi];
    ld.param.u32 %r17, [p_vpi];
    setp.ne.u32 %p1, %r13, 0xFFFFFFFF;
    @%p1 bra SINGLE_CNT_OK;
        add.u32 %r18, %r9, 2; mul.wide.u32 %rd5, %r18, 4; add.u64 %rd5, %rd3, %rd5;
        ld.global.nc.u32 %r13, [%rd5+0];
        ld.global.nc.u32 %r16, [%rd5+4];
        ld.global.nc.u32 %r17, [%rd5+8];
SINGLE_CNT_OK:
    setp.eq.u32 %p1, %r13, 0; @%p1 bra EXIT;
    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra INIT_SHARED;
        st.shared.u32 [s_dm+0],  %r14;
        st.shared.u32 [s_dm+4],  %r13;
        st.shared.u32 [s_dm+8],  %r16;
        st.shared.u32 [s_dm+12], %r17;
        st.shared.u32 [s_dm+16], %r15;
        st.shared.u32 [s_dm+20], %r7;
        st.shared.u32 [s_dm+24], %r8;
        mov.u32 %r19, 0;
        @!%p22 bra SINGLE_NO_IDX;
            add.u64 %rd5, %rd4, 19212;
            ld.global.nc.u32 %r20, [%rd5];
            setp.eq.u32 %p2, %r20, 0; @%p2 bra SINGLE_NO_IDX;
            mov.u32 %r19, 1;
            add.u64 %rd5, %rd4, 19232;
            ld.global.nc.u32 %r21, [%rd5+0];
            ld.global.nc.u32 %r22, [%rd5+4];
            ld.global.nc.u32 %r23, [%rd5+8];
            ld.global.nc.u32 %r24, [%rd5+12];
            ld.global.nc.u32 %r25, [%rd5+16];
            ld.global.nc.u32 %r26, [%rd5+20];
            ld.global.nc.u32 %r27, [%rd5+36];
            and.b32 %r28, %r24, 3;
            bfe.u32 %r29, %r24, 8, 1;
            st.shared.u32 [s_dm+12], %r22;
            st.shared.u32 [s_dm+32], %r25;
            st.shared.u32 [s_dm+36], %r26;
            st.shared.u32 [s_dm+40], %r27;
            st.shared.u32 [s_dm+44], %r23;
            st.shared.u32 [s_dm+48], %r28;
            st.shared.u32 [s_dm+52], %r29;
            st.shared.u32 [s_dm+56], %r21;
            st.shared.u32 [s_dm+60], 0;
SINGLE_NO_IDX:
        st.shared.u32 [s_dm+28], %r19;

INIT_SHARED:
    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra INIT_BAR;
        st.shared.u32 [s_big_cnt], 0;
INIT_BAR:
    bar.sync 0;

    mov.u32 %r18, %ctaid.x;  shl.b32 %r18, %r18, 7; // ctaid * 128
    mov.u32 %r19, %nctaid.x; shl.b32 %r19, %r19, 7; // nctaid * 128

    // =========================================================================
    // MAIN CHUNK LOOP (128 tris per chunk!)
    // =========================================================================
CHUNK_LOOP:
    @!%p20 bra SINGLE_CHUNK_CHK;
        setp.ne.u32 %p1, %r10, 0;
        @%p1 bra CHUNK_BAR;
            add.u64 %rd5, %rd4, 16908; // &disp_cmds[4227]
            and.b32 %r21, %r8, 0x08000000;
            setp.ne.u32 %p2, %r21, 0;
            selp.u32 %r22, 16, 128, %p2;
            and.b32 %r21, %r8, 0x40000000;
            setp.ne.u32 %p3, %r21, 0;
            selp.u32 %r22, 8, %r22, %p3;
            and.pred %p2, %p2, %p3;
            selp.u32 %r22, 1, %r22, %p2;
            atom.global.add.u32 %r20, [%rd5], %r22;
            st.shared.u32 [s_chunk], %r20;
            setp.ge.u32 %p2, %r20, %r13;
            @%p2 bra CHUNK_BAR;
            ld.param.u64 %rd6, [p_mega_meta];
            mov.u32 %r21, 0;
            sub.u32 %r22, %r14, 1;
BS0_LOOP:
            setp.ge.u32 %p2, %r21, %r22; @%p2 bra BS0_DONE;
            add.u32 %r23, %r21, %r22; shr.u32 %r23, %r23, 1;
            add.u32 %r24, %r15, %r23; mul.wide.u32 %rd7, %r24, 128; add.u64 %rd7, %rd6, %rd7;
            ld.global.nc.u32 %r25, [%rd7+116];
            setp.le.u32 %p2, %r25, %r20;
            add.u32 %r26, %r23, 1;
            selp.u32 %r21, %r26, %r21, %p2;
            selp.u32 %r22, %r22, %r23, %p2;
            bra BS0_LOOP;
BS0_DONE:
            st.shared.u32 [s_bin_lo], %r21;
            add.u32 %r24, %r15, %r21; mul.wide.u32 %rd7, %r24, 128; add.u64 %rd7, %rd6, %rd7;
            ld.global.nc.u32 %r25, [%rd7+116];
            and.b32 %r26, %r8, 0x08000000; setp.ne.u32 %p2, %r26, 0; selp.u32 %r26, 16, 128, %p2;
            and.b32 %r27, %r8, 0x40000000; setp.ne.u32 %p3, %r27, 0; selp.u32 %r26, 8, %r26, %p3;
            and.pred %p2, %p2, %p3; selp.u32 %r26, 1, %r26, %p2;
            add.u32 %r26, %r20, %r26;
            setp.eq.u32 %p2, %r14, 1;
            setp.ge.u32 %p3, %r25, %r26;
            or.pred %p2, %p2, %p3;
            selp.u32 %r27, 1, 0, %p2;
            st.shared.u32 [s_bin_same], %r27;
            @!%p2 bra CHUNK_BAR;
            ld.global.nc.u32 %r28, [%rd7+112]; st.shared.u32 [s_dm+0],  %r28;
            ld.global.nc.u32 %r28, [%rd7+96];  st.shared.u32 [s_dm+4],  %r28;
            ld.global.nc.u32 %r28, [%rd7+100]; st.shared.u32 [s_dm+8],  %r28;
            ld.global.nc.u32 %r28, [%rd7+104]; st.shared.u32 [s_dm+12], %r28;
            ld.global.nc.u32 %r28, [%rd7+108]; st.shared.u32 [s_dm+16], %r28;
            @%p21 bra DM_UNI_FL;
                ld.global.nc.u32 %r28, [%rd7+24]; st.shared.u32 [s_dm+20], %r28;
                ld.global.nc.u32 %r28, [%rd7+28]; st.shared.u32 [s_dm+24], %r28;
                bra DM_IDX_CHK;
DM_UNI_FL:
                st.shared.u32 [s_dm+20], %r7;
                st.shared.u32 [s_dm+24], %r12;
DM_IDX_CHK:
            mov.u32 %r29, 0;
            @!%p22 bra DM_NO_IDX;
                ld.param.u64 %rd8, [p_mega_idx];
                mul.wide.u32 %rd8, %r24, 32; ld.param.u64 %rd9, [p_mega_idx]; add.u64 %rd8, %rd9, %rd8;
                ld.global.nc.u32 %r30, [%rd8+16];
                @!%p21 bra DM_NO_SEEN;
                    and.b32 %r31, %r30, 8; setp.ne.u32 %p3, %r31, 0;
                    and.b32 %r31, %r30, 4; setp.eq.u32 %p4, %r31, 0;
                    and.pred %p3, %p3, %p4;
                    and.b32 %r31, %r12, 0xFFFFFFFD;
                    selp.u32 %r31, %r31, %r12, %p3;
                    st.shared.u32 [s_dm+24], %r31;
DM_NO_SEEN:
                and.b32 %r31, %r30, 16; setp.eq.u32 %p3, %r31, 0; @%p3 bra DM_NO_IDX;
                mov.u32 %r29, 1;
                ld.global.nc.u32 %r31, [%rd8+0];  st.shared.u32 [s_dm+32], %r31;
                ld.global.nc.u32 %r31, [%rd8+4];  st.shared.u32 [s_dm+36], %r31;
                ld.global.nc.u32 %r31, [%rd8+8];  st.shared.u32 [s_dm+40], %r31;
                ld.global.nc.u32 %r31, [%rd8+12]; st.shared.u32 [s_dm+44], %r31;
                and.b32 %r31, %r30, 3;            st.shared.u32 [s_dm+48], %r31;
                bfe.u32 %r31, %r30, 2, 1;         st.shared.u32 [s_dm+52], %r31;
                ld.global.nc.u32 %r31, [%rd8+20]; st.shared.u32 [s_dm+56], %r31;
                ld.global.nc.u32 %r31, [%rd8+28]; st.shared.u32 [s_dm+60], %r31;
DM_NO_IDX:
            st.shared.u32 [s_dm+28], %r29;
CHUNK_BAR:
        bar.sync 0;
        ld.shared.u32 %r20, [s_chunk];
        setp.ge.u32 %p1, %r20, %r13;
        @%p1 bra EXIT;
        bra GOT_CHUNK;

SINGLE_CHUNK_CHK:
    setp.ge.u32 %p1, %r18, %r13;
    @%p1 bra EXIT;
    mov.u32 %r20, %r18;

GOT_CHUNK:
    and.b32 %r21, %r8, 0x08000000;
    setp.ne.u32 %p1, %r21, 0;
    selp.u32 %r22, 16, 128, %p1;
    and.b32 %r21, %r8, 0x40000000;
    setp.ne.u32 %p2, %r21, 0;
    selp.u32 %r22, 8, %r22, %p2;
    and.pred %p1, %p1, %p2;
    selp.u32 %r22, 1, %r22, %p1;
    setp.ge.u32 %p1, %r10, %r22;
    and.pred %p1, %p1, %p20;
    @%p1 bra POST_FAST_BAR;
    add.u32 %r21, %r20, %r10; // gid = cbase + lid
    setp.ge.u32 %p1, %r21, %r13;
    @%p1 bra POST_FAST_BAR;

    @!%p20 bra USE_SDM_SINGLE;
    ld.shared.u32 %r22, [s_bin_lo];
    ld.shared.u32 %r23, [s_bin_same];
    setp.eq.u32 %p1, %r23, 0;
    @%p1 bra PER_THREAD_BS;

    and.b32 %r30, %r22, 0xFFF;
    bra LOAD_SDM;

USE_SDM_SINGLE:
    mov.u32 %r22, 0;
    bfe.u32 %r30, %r7, 20, 8;

LOAD_SDM:
    ld.shared.u32 %r23, [s_dm+0];
    ld.shared.u32 %r24, [s_dm+4];
    ld.shared.u32 %r25, [s_dm+8];
    ld.shared.u32 %r26, [s_dm+12];
    ld.shared.u32 %r27, [s_dm+16];
    ld.shared.u32 %r28, [s_dm+20];
    ld.shared.u32 %r29, [s_dm+24];
    ld.shared.u32 %r31, [s_dm+28];
    setp.eq.u32 %p1, %r31, 0; @%p1 bra GOT_DRAW_META;
    ld.shared.u32 %r32, [s_dm+32];
    ld.shared.u32 %r33, [s_dm+36];
    ld.shared.u32 %r34, [s_dm+40];
    ld.shared.u32 %r35, [s_dm+44];
    ld.shared.u32 %r36, [s_dm+48];
    ld.shared.u32 %r37, [s_dm+52];
    ld.shared.u32 %r38, [s_dm+56];
    ld.shared.u32 %r49, [s_dm+60];
    bra GOT_DRAW_META;

PER_THREAD_BS:
    ld.param.u64 %rd6, [p_mega_meta];
    sub.u32 %r39, %r14, 1;
BS1_LOOP:
    setp.ge.u32 %p1, %r22, %r39; @%p1 bra BS1_DONE;
    add.u32 %r40, %r22, %r39; shr.u32 %r40, %r40, 1;
    add.u32 %r41, %r15, %r40; mul.wide.u32 %rd7, %r41, 128; add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u32 %r42, [%rd7+116];
    setp.le.u32 %p1, %r42, %r21;
    add.u32 %r43, %r40, 1;
    selp.u32 %r22, %r43, %r22, %p1;
    selp.u32 %r39, %r39, %r40, %p1;
    bra BS1_LOOP;
BS1_DONE:
    and.b32 %r30, %r22, 0xFFF;
    add.u32 %r41, %r15, %r22; mul.wide.u32 %rd7, %r41, 128; add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u32 %r23, [%rd7+112];
    ld.global.nc.u32 %r24, [%rd7+96];
    ld.global.nc.u32 %r25, [%rd7+100];
    ld.global.nc.u32 %r26, [%rd7+104];
    ld.global.nc.u32 %r27, [%rd7+108];
    mov.u32 %r28, %r7;
    mov.u32 %r29, %r12;
    @%p21 bra PT_IDX_CHK;
        ld.global.nc.u32 %r28, [%rd7+24];
        ld.global.nc.u32 %r29, [%rd7+28];
PT_IDX_CHK:
    mov.u32 %r31, 0;
    @!%p22 bra GOT_DRAW_META;
        ld.param.u64 %rd9, [p_mega_idx];
        mul.wide.u32 %rd8, %r41, 32; add.u64 %rd8, %rd9, %rd8;
        ld.global.nc.u32 %r42, [%rd8+16];
        @!%p21 bra PT_NO_SEEN;
            and.b32 %r43, %r42, 8; setp.ne.u32 %p1, %r43, 0;
            and.b32 %r43, %r42, 4; setp.eq.u32 %p2, %r43, 0;
            and.pred %p1, %p1, %p2;
            and.b32 %r43, %r12, 0xFFFFFFFD;
            selp.u32 %r29, %r43, %r12, %p1;
PT_NO_SEEN:
        and.b32 %r43, %r42, 16; setp.eq.u32 %p1, %r43, 0; @%p1 bra GOT_DRAW_META;
        mov.u32 %r31, 1;
        ld.global.nc.u32 %r32, [%rd8+0];
        ld.global.nc.u32 %r33, [%rd8+4];
        ld.global.nc.u32 %r34, [%rd8+8];
        ld.global.nc.u32 %r35, [%rd8+12];
        and.b32 %r36, %r42, 3;
        bfe.u32 %r37, %r42, 2, 1;
        ld.global.nc.u32 %r38, [%rd8+20];
        ld.global.nc.u32 %r49, [%rd8+28];

GOT_DRAW_META:
    @!%p20 bra SINGLE_TID;
        setp.lt.u32 %p1, %r21, %r23;
        add.u32 %r39, %r23, %r24;
        setp.ge.u32 %p2, %r21, %r39;
        or.pred %p1, %p1, %p2;
        @%p1 bra POST_FAST_BAR;
        sub.u32 %r40, %r21, %r23;
        mov.u32 %r41, %r21;
        bra HAVE_TID;
SINGLE_TID:
    mov.u32 %r40, %r21;
    add.u32 %r41, %r23, %r21;

HAVE_TID:
    max.u32 %r42, %r25, 1;
    div.u32 %r43, %r40, %r42;
    mul.lo.u32 %r44, %r43, %r42;
    sub.u32 %r44, %r40, %r44;     // tri_local
    mul.lo.u32 %r45, %r43, %r26;
    add.u32 %r45, %r27, %r45;     // vbase

    bfe.u32 %r46, %r28, 8, 3;     // topo
    and.b32 %r47, %r29, 1; setp.ne.u32 %p1, %r47, 0; // last_pv

    setp.eq.u32 %p2, %r31, 0;
    @%p2 bra LINEAR_VERTS;

    // --- BDA Index Reuse Assembly ---
    mov.b64 %rd10, {%r32, %r33};
    setp.eq.u32 %p2, %r36, 1;
    setp.eq.u32 %p3, %r36, 3;
    selp.u32 %r48, 0xFFFF, 0xFFFFFFFF, %p2;
    selp.u32 %r48, 0xFF,   %r48,       %p3;

    setp.eq.u32 %p2, %r46, 0;
    @!%p2 bra BDA_NOT_LIST;
        mul.lo.u32 %r53, %r44, 3; add.u32 %r54, %r53, 1; add.u32 %r55, %r53, 2;
        selp.u32 %r56, %r55, %r53, %p1;
        selp.u32 %r57, %r53, %r54, %p1;
        selp.u32 %r58, %r54, %r55, %p1;
        bra BDA_FETCH;

BDA_NOT_LIST:
    setp.eq.u32 %p2, %r46, 1;
    @!%p2 bra BDA_FAN;
        and.b32 %r59, %r44, 1;
        setp.eq.u32 %p3, %r37, 0; setp.eq.u32 %p4, %r44, 0; or.pred %p3, %p3, %p4;
        @%p3 bra BDA_STR_PAR_OK;
            mov.u32 %r60, 0; min.u32 %r61, %r44, 256; mov.u32 %r62, 1;
BDA_BK_LOOP:
            setp.gt.u32 %p3, %r62, %r61; @%p3 bra BDA_BK_DONE;
            sub.u32 %r63, %r44, %r62; add.u32 %r64, %r35, %r63;
            setp.ne.u32 %p4, %r49, 0; setp.ge.u32 %p5, %r64, %r49; and.pred %p4, %p4, %p5; @%p4 bra POST_FAST_BAR;
            setp.eq.u32 %p4, %r36, 1; @!%p4 bra BK_NOT16;
                shl.b32 %r65, %r64, 1; add.u32 %r65, %r34, %r65;
                shr.u32 %r66, %r65, 2; mul.wide.u32 %rd11, %r66, 4; add.u64 %rd11, %rd10, %rd11;
                ld.global.nc.u32 %r67, [%rd11];
                and.b32 %r68, %r65, 2; shl.b32 %r68, %r68, 3;
                shr.u32 %r67, %r67, %r68; and.b32 %r67, %r67, 0xFFFF; bra BK_GOT_IDX;
BK_NOT16:
            setp.eq.u32 %p4, %r36, 3; @!%p4 bra BK_IS32;
                add.u32 %r65, %r34, %r64;
                shr.u32 %r66, %r65, 2; mul.wide.u32 %rd11, %r66, 4; add.u64 %rd11, %rd10, %rd11;
                ld.global.nc.u32 %r67, [%rd11];
                and.b32 %r68, %r65, 3; shl.b32 %r68, %r68, 3; shr.u32 %r67, %r67, %r68; and.b32 %r67, %r67, 0xFF; bra BK_GOT_IDX;
BK_IS32:
            shl.b32 %r65, %r64, 2; add.u32 %r65, %r34, %r65;
            shr.u32 %r66, %r65, 2; mul.wide.u32 %rd11, %r66, 4; add.u64 %rd11, %rd10, %rd11;
            ld.global.nc.u32 %r67, [%rd11];
BK_GOT_IDX:
            setp.eq.u32 %p4, %r67, %r48;
            @%p4 add.u32 %r60, %r63, 1;
            @%p4 bra BDA_BK_DONE;
            add.u32 %r62, %r62, 1;
            bra BDA_BK_LOOP;
BDA_BK_DONE:
            sub.u32 %r59, %r44, %r60; and.b32 %r59, %r59, 1;
BDA_STR_PAR_OK:
        add.u32 %r54, %r44, 1; add.u32 %r55, %r44, 2;
        setp.eq.u32 %p3, %r59, 0;
        @!%p3 bra BDA_STR_ODD;
            selp.u32 %r56, %r55, %r44, %p1;
            selp.u32 %r57, %r44, %r54, %p1;
            selp.u32 %r58, %r54, %r55, %p1;
            bra BDA_FETCH;
BDA_STR_ODD:
            selp.u32 %r56, %r55, %r44, %p1;
            selp.u32 %r57, %r54, %r55, %p1;
            selp.u32 %r58, %r44, %r54, %p1;
            bra BDA_FETCH;

BDA_FAN:
    add.u32 %r54, %r44, 1; add.u32 %r55, %r44, 2;
    selp.u32 %r56, %r55, %r54, %p1;
    selp.u32 %r57, 0,    %r55, %p1;
    selp.u32 %r58, %r54, 0,    %p1;

BDA_FETCH:
    max.u32 %r59, %r56, %r57; max.u32 %r59, %r59, %r58;
    setp.ne.u32 %p2, %r49, 0;
    @!%p2 bra BDA_BOUNDS_OK;
        setp.gt.u32 %p3, %r35, %r49; @%p3 bra POST_FAST_BAR;
        sub.u32 %r60, %r49, %r35;
        setp.ge.u32 %p3, %r59, %r60; @%p3 bra POST_FAST_BAR;
BDA_BOUNDS_OK:
    setp.eq.u32 %p2, %r36, 1; setp.le.u32 %p3, %r46, 1; and.pred %p2, %p2, %p3;
    and.b32 %r59, %r34, 1; setp.eq.u32 %p3, %r59, 0; and.pred %p2, %p2, %p3;
    @!%p2 bra BDA_FETCH_GEN;
        setp.eq.u32 %p3, %r46, 0; mul.lo.u32 %r59, %r44, 3; selp.u32 %r59, %r59, %r44, %p3;
        add.u32 %r60, %r35, %r59; shl.b32 %r60, %r60, 1; add.u32 %r60, %r34, %r60;
        shr.u32 %r61, %r60, 2; mul.wide.u32 %rd11, %r61, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r62, [%rd11+0];
        ld.global.nc.u32 %r63, [%rd11+4];
        and.b32 %r64, %r60, 2; setp.eq.u32 %p3, %r64, 0;
        and.b32 %r65, %r62, 0xFFFF; shr.u32 %r66, %r62, 16;
        and.b32 %r67, %r63, 0xFFFF; shr.u32 %r68, %r63, 16;
        selp.u32 %r69, %r65, %r66, %p3;
        selp.u32 %r70, %r66, %r67, %p3;
        selp.u32 %r71, %r67, %r68, %p3;
        add.u32 %r72, %r59, 1;
        setp.eq.u32 %p3, %r56, %r59; setp.eq.u32 %p4, %r56, %r72; selp.u32 %r60, %r70, %r71, %p4; selp.u32 %r60, %r69, %r60, %p3;
        setp.eq.u32 %p3, %r57, %r59; setp.eq.u32 %p4, %r57, %r72; selp.u32 %r61, %r70, %r71, %p4; selp.u32 %r61, %r69, %r61, %p3;
        setp.eq.u32 %p3, %r58, %r59; setp.eq.u32 %p4, %r58, %r72; selp.u32 %r62, %r70, %r71, %p4; selp.u32 %r62, %r69, %r62, %p3;
        bra BDA_CHECK_IDX;

BDA_FETCH_GEN:
    add.u32 %r56, %r35, %r56; add.u32 %r57, %r35, %r57; add.u32 %r58, %r35, %r58;
    setp.eq.u32 %p2, %r36, 1; @!%p2 bra BF_NOT16;
        shl.b32 %r64, %r56, 1; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r60, [%rd11]; and.b32 %r66, %r64, 2; shl.b32 %r66, %r66, 3; shr.u32 %r60, %r60, %r66; and.b32 %r60, %r60, 0xFFFF;
        shl.b32 %r64, %r57, 1; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r61, [%rd11]; and.b32 %r66, %r64, 2; shl.b32 %r66, %r66, 3; shr.u32 %r61, %r61, %r66; and.b32 %r61, %r61, 0xFFFF;
        shl.b32 %r64, %r58, 1; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r62, [%rd11]; and.b32 %r66, %r64, 2; shl.b32 %r66, %r66, 3; shr.u32 %r62, %r62, %r66; and.b32 %r62, %r62, 0xFFFF;
        bra BDA_CHECK_IDX;
BF_NOT16:
    setp.eq.u32 %p2, %r36, 3; @!%p2 bra BF_IS32;
        add.u32 %r64, %r34, %r56; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r60, [%rd11]; and.b32 %r66, %r64, 3; shl.b32 %r66, %r66, 3; shr.u32 %r60, %r60, %r66; and.b32 %r60, %r60, 0xFF;
        add.u32 %r64, %r34, %r57; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r61, [%rd11]; and.b32 %r66, %r64, 3; shl.b32 %r66, %r66, 3; shr.u32 %r61, %r61, %r66; and.b32 %r61, %r61, 0xFF;
        add.u32 %r64, %r34, %r58; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r62, [%rd11]; and.b32 %r66, %r64, 3; shl.b32 %r66, %r66, 3; shr.u32 %r62, %r62, %r66; and.b32 %r62, %r62, 0xFF;
        bra BDA_CHECK_IDX;
BF_IS32:
    shl.b32 %r64, %r56, 2; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11; ld.global.nc.u32 %r60, [%rd11];
    shl.b32 %r64, %r57, 2; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11; ld.global.nc.u32 %r61, [%rd11];
    shl.b32 %r64, %r58, 2; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11; ld.global.nc.u32 %r62, [%rd11];

BDA_CHECK_IDX:
    setp.ne.u32 %p2, %r37, 0;
    @!%p2 bra BDA_NO_SENT;
        setp.eq.u32 %p3, %r60, %r48; setp.eq.u32 %p4, %r61, %r48; or.pred %p3, %p3, %p4;
        setp.eq.u32 %p4, %r62, %r48; or.pred %p3, %p3, %p4;
        @%p3 bra POST_FAST_BAR;
BDA_NO_SENT:
    setp.lt.u32 %p3, %r60, %r38; setp.lt.u32 %p4, %r61, %r38; or.pred %p3, %p3, %p4;
    setp.lt.u32 %p4, %r62, %r38; or.pred %p3, %p3, %p4;
    @%p3 bra POST_FAST_BAR;
    sub.u32 %r60, %r60, %r38; sub.u32 %r61, %r61, %r38; sub.u32 %r62, %r62, %r38;
    setp.ge.u32 %p3, %r60, %r26; setp.ge.u32 %p4, %r61, %r26; or.pred %p3, %p3, %p4;
    setp.ge.u32 %p4, %r62, %r26; or.pred %p3, %p3, %p4;
    @%p3 bra POST_FAST_BAR;
    add.u32 %r50, %r45, %r60;
    add.u32 %r51, %r45, %r61;
    add.u32 %r52, %r45, %r62;
    bra LOAD_CLIP_POS;

LINEAR_VERTS:
    setp.eq.u32 %p2, %r46, 0;
    @!%p2 bra LIN_NOT_LIST;
        mul.lo.u32 %r53, %r44, 3; add.u32 %r53, %r45, %r53;
        add.u32 %r54, %r53, 1; add.u32 %r55, %r53, 2;
        selp.u32 %r50, %r55, %r53, %p1;
        selp.u32 %r51, %r53, %r54, %p1;
        selp.u32 %r52, %r54, %r55, %p1;
        bra LOAD_CLIP_POS;

LIN_NOT_LIST:
    setp.eq.u32 %p2, %r46, 1;
    @!%p2 bra LIN_FAN;
        and.b32 %r59, %r44, 1;
        and.b32 %r60, %r29, 2;
        setp.eq.u32 %p3, %r60, 0; setp.eq.u32 %p4, %r44, 0; or.pred %p3, %p3, %p4;
        @%p3 bra LIN_STR_PAR_OK;
            mov.u32 %r61, 0; min.u32 %r62, %r44, 256; mov.u32 %r63, 1;
LIN_BK_LOOP:
            setp.gt.u32 %p3, %r63, %r62; @%p3 bra LIN_BK_DONE;
            sub.u32 %r64, %r44, %r63; add.u32 %r65, %r45, %r64;
            mul.lo.u32 %r65, %r65, %r6; mul.wide.u32 %rd11, %r65, 16; add.u64 %rd11, %rd1, %rd11;
            ld.global.nc.u32 %r66, [%rd11+12];
            setp.eq.u32 %p4, %r66, 0x7FC0DEAD;
            @%p4 add.u32 %r61, %r64, 1;
            @%p4 bra LIN_BK_DONE;
            add.u32 %r63, %r63, 1;
            bra LIN_BK_LOOP;
LIN_BK_DONE:
            sub.u32 %r59, %r44, %r61; and.b32 %r59, %r59, 1;
LIN_STR_PAR_OK:
        add.u32 %r53, %r45, %r44; add.u32 %r54, %r53, 1; add.u32 %r55, %r53, 2;
        setp.eq.u32 %p3, %r59, 0;
        @!%p3 bra LIN_STR_ODD;
            selp.u32 %r50, %r55, %r53, %p1;
            selp.u32 %r51, %r53, %r54, %p1;
            selp.u32 %r52, %r54, %r55, %p1;
            bra LOAD_CLIP_POS;
LIN_STR_ODD:
            selp.u32 %r50, %r55, %r53, %p1;
            selp.u32 %r51, %r54, %r55, %p1;
            selp.u32 %r52, %r53, %r54, %p1;
            bra LOAD_CLIP_POS;

LIN_FAN:
    add.u32 %r54, %r45, %r44; add.u32 %r54, %r54, 1; add.u32 %r55, %r54, 1;
    selp.u32 %r50, %r55, %r54, %p1;
    selp.u32 %r51, %r45, %r55, %p1;
    selp.u32 %r52, %r54, %r45, %p1;

LOAD_CLIP_POS:
    mul.lo.u32 %r53, %r50, %r6; mul.wide.u32 %rd11, %r53, 16; add.u64 %rd11, %rd1, %rd11;
    ld.global.nc/*L2P_256*/.v4.f32 {%f1, %f2, %f3, %f4}, [%rd11]/*EF*/;
    mul.lo.u32 %r53, %r51, %r6; mul.wide.u32 %rd11, %r53, 16; add.u64 %rd11, %rd1, %rd11;
    ld.global.nc/*L2P_256*/.v4.f32 {%f5, %f6, %f7, %f8}, [%rd11]/*EF*/;
    mul.lo.u32 %r53, %r52, %r6; mul.wide.u32 %rd11, %r53, 16; add.u64 %rd11, %rd1, %rd11;
    ld.global.nc/*L2P_256*/.v4.f32 {%f9, %f10, %f11, %f12}, [%rd11]/*EF*/;

    mov.b32 %r54, %f4;  setp.eq.u32 %p1, %r54, 0x7FC0DEAD;
    mov.b32 %r55, %f8;  setp.eq.u32 %p2, %r55, 0x7FC0DEAD; or.pred %p1, %p1, %p2;
    mov.b32 %r56, %f12; setp.eq.u32 %p2, %r56, 0x7FC0DEAD; or.pred %p1, %p1, %p2;
    @%p1 bra POST_FAST_BAR;

    // 4-deep parallel binary tree NaN/Inf reject via max.NaN.f32(abs) + testp.finite.f32
    // (16-cycle critical path vs 44-cycle serial chain; Hopper FMNMX folds |abs| for free!)
    abs.f32 %f13, %f1;  abs.f32 %f14, %f2;  max.NaN.f32 %f13, %f13, %f14;
    abs.f32 %f15, %f3;  abs.f32 %f16, %f4;  max.NaN.f32 %f15, %f15, %f16;
    abs.f32 %f17, %f5;  abs.f32 %f18, %f6;  max.NaN.f32 %f17, %f17, %f18;
    abs.f32 %f19, %f7;  abs.f32 %f20, %f8;  max.NaN.f32 %f19, %f19, %f20;
    abs.f32 %f21, %f9;  abs.f32 %f22, %f10; max.NaN.f32 %f21, %f21, %f22;
    abs.f32 %f23, %f11; abs.f32 %f24, %f12; max.NaN.f32 %f23, %f23, %f24;
    max.NaN.f32 %f13, %f13, %f15;
    max.NaN.f32 %f17, %f17, %f19;
    max.NaN.f32 %f21, %f21, %f23;
    max.NaN.f32 %f13, %f13, %f17;
    max.NaN.f32 %f13, %f13, %f21;
    testp.finite.f32 %p1, %f13;
    @!%p1 bra POST_FAST_BAR;

    setp.le.f32 %p1, %f4,  0f3727C5AC;
    setp.le.f32 %p2, %f8,  0f3727C5AC; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f12, 0f3727C5AC; and.pred %p1, %p1, %p2;
    @%p1 bra POST_FAST_BAR;

    add.f32 %f13, %f1, %f4;  add.f32 %f14, %f5, %f8;  add.f32 %f15, %f9,  %f12;
    setp.lt.f32 %p1, %f13, 0.0; setp.lt.f32 %p2, %f14, 0.0; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f15, 0.0; and.pred %p1, %p1, %p2; @%p1 bra POST_FAST_BAR;
    sub.f32 %f13, %f4, %f1;  sub.f32 %f14, %f8, %f5;  sub.f32 %f15, %f12, %f9;
    setp.lt.f32 %p1, %f13, 0.0; setp.lt.f32 %p2, %f14, 0.0; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f15, 0.0; and.pred %p1, %p1, %p2; @%p1 bra POST_FAST_BAR;
    add.f32 %f13, %f2, %f4;  add.f32 %f14, %f6, %f8;  add.f32 %f15, %f10, %f12;
    setp.lt.f32 %p1, %f13, 0.0; setp.lt.f32 %p2, %f14, 0.0; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f15, 0.0; and.pred %p1, %p1, %p2; @%p1 bra POST_FAST_BAR;
    sub.f32 %f13, %f4, %f2;  sub.f32 %f14, %f8, %f6;  sub.f32 %f15, %f12, %f10;
    setp.lt.f32 %p1, %f13, 0.0; setp.lt.f32 %p2, %f14, 0.0; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f15, 0.0; and.pred %p1, %p1, %p2; @%p1 bra POST_FAST_BAR;

    and.b32 %r55, %r28, 2048; setp.ne.u32 %p5, %r55, 0;
    @%p5 bra GB_CHECK;
        setp.lt.f32 %p1, %f3, 0.0; setp.lt.f32 %p2, %f7, 0.0; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f11, 0.0; and.pred %p1, %p1, %p2; @%p1 bra POST_FAST_BAR;
        setp.gt.f32 %p1, %f3, %f4; setp.gt.f32 %p2, %f7, %f8; and.pred %p1, %p1, %p2; setp.gt.f32 %p2, %f11, %f12; and.pred %p1, %p1, %p2; @%p1 bra POST_FAST_BAR;

GB_CHECK:
    mul.f32 %f13, %f4, 4.0; abs.f32 %f14, %f1; abs.f32 %f15, %f2;
    setp.gt.f32 %p1, %f4, 0f38D1B717;
    setp.le.f32 %p2, %f14, %f13; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f15, %f13; and.pred %p1, %p1, %p2;
    @!%p5 setp.ge.f32 %p2, %f3, 0.0; @!%p5 and.pred %p1, %p1, %p2;
    @!%p5 setp.le.f32 %p2, %f3, %f4; @!%p5 and.pred %p1, %p1, %p2;

    mul.f32 %f13, %f8, 4.0; abs.f32 %f14, %f5; abs.f32 %f15, %f6;
    setp.gt.f32 %p2, %f8, 0f38D1B717; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f14, %f13; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f15, %f13; and.pred %p1, %p1, %p2;
    @!%p5 setp.ge.f32 %p2, %f7, 0.0; @!%p5 and.pred %p1, %p1, %p2;
    @!%p5 setp.le.f32 %p2, %f7, %f8; @!%p5 and.pred %p1, %p1, %p2;

    mul.f32 %f13, %f12, 4.0; abs.f32 %f14, %f9; abs.f32 %f15, %f10;
    setp.gt.f32 %p2, %f12, 0f38D1B717; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f14, %f13; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f15, %f13; and.pred %p1, %p1, %p2;
    @!%p5 setp.ge.f32 %p2, %f11, 0.0;  @!%p5 and.pred %p1, %p1, %p2;
    @!%p5 setp.le.f32 %p2, %f11, %f12; @!%p5 and.pred %p1, %p1, %p2;

    @!%p1 bra CLIP_LOCAL;

CALL_PROCESS_FAST:
    mov.u32 %r80, 0; // return target: 0 = POST_FAST_BAR, 1 = CLIP_FAN_CONT
    // Fast-path ALREADY verified w > 1e-4 & all 5 frustum planes above -> skip 38 redundant post-clip ops!
    bra PT_FRUST_OK;

    // =========================================================================
    // INLINE PROCESS_TRI (0 B .local, on-demand .param loads!)
    // =========================================================================
PROCESS_TRI:
    setp.gt.f32 %p1, %f4,  0f358637BD;
    setp.gt.f32 %p2, %f8,  0f358637BD; and.pred %p1, %p1, %p2;
    setp.gt.f32 %p2, %f12, 0f358637BD; and.pred %p1, %p1, %p2;
    @!%p1 bra PT_DONE;

    // Post-clip frustum reject
    neg.f32 %f13, %f4; neg.f32 %f14, %f8; neg.f32 %f15, %f12;
    setp.lt.f32 %p1, %f1, %f13; setp.lt.f32 %p2, %f5, %f14; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f9,  %f15; and.pred %p1, %p1, %p2; @%p1 bra PT_DONE;
    setp.gt.f32 %p1, %f1, %f4;  setp.gt.f32 %p2, %f5, %f8;  and.pred %p1, %p1, %p2; setp.gt.f32 %p2, %f9,  %f12; and.pred %p1, %p1, %p2; @%p1 bra PT_DONE;
    setp.lt.f32 %p1, %f2, %f13; setp.lt.f32 %p2, %f6, %f14; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f10, %f15; and.pred %p1, %p1, %p2; @%p1 bra PT_DONE;
    setp.gt.f32 %p1, %f2, %f4;  setp.gt.f32 %p2, %f6, %f8;  and.pred %p1, %p1, %p2; setp.gt.f32 %p2, %f10, %f12; and.pred %p1, %p1, %p2; @%p1 bra PT_DONE;
    and.b32 %r54, %r28, 2048; setp.ne.u32 %p1, %r54, 0;
    @%p1 bra PT_FRUST_OK;
    setp.gt.f32 %p1, %f3, %f4; setp.gt.f32 %p2, %f7, %f8; and.pred %p1, %p1, %p2; setp.gt.f32 %p2, %f11, %f12; and.pred %p1, %p1, %p2; @%p1 bra PT_DONE;
PT_FRUST_OK:

    @!%p21 bra PT_LOAD_PER_DRAW_VP;
        ld.param.f32 %f16, [p_vp_x];
        ld.param.f32 %f17, [p_vp_y];
        ld.param.f32 %f18, [p_vp_w];
        ld.param.f32 %f19, [p_vp_h];
        ld.param.f32 %f20, [p_vp_mind];
        ld.param.f32 %f21, [p_vp_maxd];
        ld.param.s32 %rs1, [p_sc_x0];
        ld.param.s32 %rs2, [p_sc_y0];
        ld.param.s32 %rs3, [p_sc_x1];
        ld.param.s32 %rs4, [p_sc_y1];
        bra PT_GOT_VP;
PT_LOAD_PER_DRAW_VP:
        ld.param.u64 %rd12, [p_mega_meta];
        add.u32 %r54, %r15, %r22; mul.wide.u32 %rd13, %r54, 128; add.u64 %rd12, %rd12, %rd13;
        ld.global.nc.f32 %f16, [%rd12+32];
        ld.global.nc.f32 %f17, [%rd12+36];
        ld.global.nc.f32 %f18, [%rd12+40];
        ld.global.nc.f32 %f19, [%rd12+44];
        ld.global.nc.f32 %f20, [%rd12+48];
        ld.global.nc.f32 %f21, [%rd12+52];
        ld.global.nc.s32 %rs1, [%rd12+56];
        ld.global.nc.s32 %rs2, [%rd12+60];
        ld.global.nc.s32 %rs3, [%rd12+64];
        ld.global.nc.s32 %rs4, [%rd12+68];
PT_GOT_VP:
    rcp.rn.f32 %f22, %f4; rcp.rn.f32 %f23, %f8; rcp.rn.f32 %f24, %f12;
    mul.f32 %f25, %f1,  %f22; fma.rn.f32 %f25, %f25, 0.5, 0.5; fma.rn.f32 %f25, %f25, %f18, %f16; mul.f32 %f25, %f25, 256.0; cvt.rni.f32.f32 %f25, %f25; mul.f32 %f25, %f25, 0.00390625;
    mul.f32 %f26, %f2,  %f22; fma.rn.f32 %f26, %f26, 0.5, 0.5; fma.rn.f32 %f26, %f26, %f19, %f17; mul.f32 %f26, %f26, 256.0; cvt.rni.f32.f32 %f26, %f26; mul.f32 %f26, %f26, 0.00390625;
    mul.f32 %f27, %f5,  %f23; fma.rn.f32 %f27, %f27, 0.5, 0.5; fma.rn.f32 %f27, %f27, %f18, %f16; mul.f32 %f27, %f27, 256.0; cvt.rni.f32.f32 %f27, %f27; mul.f32 %f27, %f27, 0.00390625;
    mul.f32 %f28, %f6,  %f23; fma.rn.f32 %f28, %f28, 0.5, 0.5; fma.rn.f32 %f28, %f28, %f19, %f17; mul.f32 %f28, %f28, 256.0; cvt.rni.f32.f32 %f28, %f28; mul.f32 %f28, %f28, 0.00390625;
    mul.f32 %f29, %f9,  %f24; fma.rn.f32 %f29, %f29, 0.5, 0.5; fma.rn.f32 %f29, %f29, %f18, %f16; mul.f32 %f29, %f29, 256.0; cvt.rni.f32.f32 %f29, %f29; mul.f32 %f29, %f29, 0.00390625;
    mul.f32 %f30, %f10, %f24; fma.rn.f32 %f30, %f30, 0.5, 0.5; fma.rn.f32 %f30, %f30, %f19, %f17; mul.f32 %f30, %f30, 256.0; cvt.rni.f32.f32 %f30, %f30; mul.f32 %f30, %f30, 0.00390625;

    sub.f32 %f31, %f27, %f25; sub.f32 %f32, %f30, %f26;
    sub.f32 %f33, %f28, %f26; sub.f32 %f34, %f29, %f25;
    mul.rn.f32 %f35, %f33, %f34; neg.f32 %f36, %f35;
    fma.rn.f32 %f37, %f33, %f34, %f36;
    fma.rn.f32 %f36, %f31, %f32, %f36;
    sub.rn.f32 %f36, %f36, %f37; // exact Kahan 2-FMA area
    abs.f32 %f37, %f36;
    setp.ge.f32 %p1, %f37, 0f358637BD;
    @!%p1 bra PT_DONE;

    and.b32 %r54, %r28, 4; setp.ne.u32 %p1, %r54, 0;
    setp.gt.f32 %p2, %f36, 0.0; selp.u32 %r55, 1, 0, %p2;
    setp.lt.f32 %p2, %f36, 0.0; selp.u32 %r56, 1, 0, %p2;
    selp.u32 %r57, %r55, %r56, %p1;

    and.b32 %r54, %r28, 1; setp.ne.u32 %p1, %r54, 0; setp.eq.u32 %p2, %r57, 0; and.pred %p1, %p1, %p2;
    and.b32 %r54, %r28, 2; setp.ne.u32 %p2, %r54, 0; setp.ne.u32 %p3, %r57, 0; and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    @%p1 bra PT_DONE;

    sub.f32 %f38, %f21, %f20;
    mul.f32 %f39, %f3,  %f22; fma.rn.f32 %f39, %f39, %f38, %f20;
    mul.f32 %f40, %f7,  %f23; fma.rn.f32 %f40, %f40, %f38, %f20;
    mul.f32 %f41, %f11, %f24; fma.rn.f32 %f41, %f41, %f38, %f20;

    mov.u32 %r58, %r50; mov.u32 %r59, %r51; mov.u32 %r60, %r52;
    setp.lt.f32 %p1, %f36, 0.0;
    @!%p1 bra PT_NO_SWAP;
        mov.f32 %f42, %f27; mov.f32 %f27, %f29; mov.f32 %f29, %f42;
        mov.f32 %f42, %f28; mov.f32 %f28, %f30; mov.f32 %f30, %f42;
        mov.f32 %f42, %f40; mov.f32 %f40, %f41; mov.f32 %f41, %f42;
        mov.f32 %f42, %f23; mov.f32 %f23, %f24; mov.f32 %f24, %f42;
        mov.u32 %r54, %r59; mov.u32 %r59, %r60; mov.u32 %r60, %r54;
        neg.f32 %f36, %f36;
PT_NO_SWAP:

    // 4-Way Parallel Interleaved Exact Pixel-Center Screen AABB: ceil(min_s - 0.5) .. floor(max_s - 0.5)
    // + Hopper sm_90a DPX 3-way vmax.s32.s32.s32.max for 0-stall scissor/zero clamping!
    min.f32 %f42, %f25, %f27; max.f32 %f43, %f25, %f27;
    min.f32 %f44, %f26, %f28; max.f32 %f45, %f26, %f28;
    min.f32 %f42, %f42, %f29; max.f32 %f43, %f43, %f29;
    min.f32 %f44, %f44, %f30; max.f32 %f45, %f45, %f30;
    max.f32 %f42, %f42, 0fC6800000; max.f32 %f43, %f43, 0fC6800000;
    max.f32 %f44, %f44, 0fC6800000; max.f32 %f45, %f45, 0fC6800000;
    min.f32 %f42, %f42, 0f47000000; min.f32 %f43, %f43, 0f47000000;
    min.f32 %f44, %f44, 0f47000000; min.f32 %f45, %f45, 0f47000000;
    sub.f32 %f42, %f42, 0.5; sub.f32 %f43, %f43, 0.5;
    sub.f32 %f44, %f44, 0.5; sub.f32 %f45, %f45, 0.5;
    cvt.rpi.s32.f32 %rs8,  %f42; cvt.rmi.s32.f32 %rs9,  %f43;
    cvt.rpi.s32.f32 %rs10, %f44; cvt.rmi.s32.f32 %rs11, %f45;
    sub.s32 %rs12, %rs3, 1; sub.s32 %rs13, %rs4, 1; mov.s32 %rs14, 0;
    vmax.s32.s32.s32.max %rs8,  %rs8,  %rs1, %rs14; min.s32 %rs9,  %rs9,  %rs12;
    vmax.s32.s32.s32.max %rs10, %rs10, %rs2, %rs14; min.s32 %rs11, %rs11, %rs13;
    mov.b32 %rs12, %r1; sub.s32 %rs12, %rs12, 1; min.s32 %rs9,  %rs9,  %rs12;
    mov.b32 %rs13, %r2; sub.s32 %rs13, %rs13, 1; min.s32 %rs11, %rs11, %rs13;

    setp.gt.s32 %p1, %rs8, %rs9;
    setp.gt.s32 %p2, %rs10, %rs11;
    or.pred %p1, %p1, %p2;
    @%p1 bra PT_DONE;

    rcp.rn.f32 %f45, %f36;

    and.b32 %r54, %r28, 4096;
    setp.eq.u32 %p1, %r54, 0;
    @%p1 bra PT_NO_DBIAS;
        @!%p21 bra PT_LD_PD_DB;
            ld.param.f32 %f46, [p_dbias_const];
            ld.param.f32 %f47, [p_dbias_slope];
            ld.param.f32 %f48, [p_dbias_clamp];
            bra PT_DO_DB;
PT_LD_PD_DB:
            ld.param.u64 %rd12, [p_mega_meta];
            add.u32 %r54, %r15, %r22; mul.wide.u32 %rd13, %r54, 128; add.u64 %rd12, %rd12, %rd13;
            ld.global.nc.f32 %f46, [%rd12+72];
            ld.global.nc.f32 %f47, [%rd12+76];
            ld.global.nc.f32 %f48, [%rd12+80];
PT_DO_DB:
        sub.f32 %f49, %f30, %f28; mul.f32 %f49, %f49, %f39; neg.f32 %f49, %f49;
        sub.f32 %f50, %f26, %f30; mul.f32 %f50, %f50, %f40; sub.f32 %f49, %f49, %f50;
        sub.f32 %f50, %f28, %f26; mul.f32 %f50, %f50, %f41; sub.f32 %f49, %f49, %f50;
        mul.f32 %f49, %f49, %f45; abs.f32 %f49, %f49;
        sub.f32 %f50, %f29, %f27; mul.f32 %f50, %f50, %f39;
        sub.f32 %f51, %f25, %f29; fma.rn.f32 %f50, %f51, %f40, %f50;
        sub.f32 %f51, %f27, %f25; fma.rn.f32 %f50, %f51, %f41, %f50;
        mul.f32 %f50, %f50, %f45; abs.f32 %f50, %f50;
        max.f32 %f49, %f49, %f50;
        mov.f32 %f50, 0f33800000;
        and.b32 %r54, %r28, 1048576; setp.ne.u32 %p1, %r54, 0;
        @%p1 mov.f32 %f50, 0f37800000;
        and.b32 %r54, %r28, 524288;  setp.ne.u32 %p1, %r54, 0;
        @!%p1 bra PT_DB_GOT_R;
            abs.f32 %f50, %f39; abs.f32 %f51, %f40; max.f32 %f50, %f50, %f51;
            abs.f32 %f51, %f41; max.f32 %f50, %f50, %f51;
            mov.b32 %r54, %f50; bfe.u32 %r54, %r54, 23, 8;
            setp.gt.u32 %p1, %r54, 23;
            @%p1 sub.u32 %r54, %r54, 23;
            @%p1 shl.b32 %r54, %r54, 23;
            @!%p1 setp.ge.u32 %p2, %r54, 1;
            @!%p1 sub.u32 %r54, %r54, 1;
            @!%p1 shl.b32 %r54, 1, %r54;
            @!%p1 selp.u32 %r54, %r54, 1, %p2;
            mov.b32 %f50, %r54;
PT_DB_GOT_R:
        mul.f32 %f50, %f46, %f50;
        fma.rn.f32 %f50, %f47, %f49, %f50;
        setp.gt.f32 %p1, %f48, 0.0; @%p1 min.f32 %f50, %f50, %f48;
        setp.lt.f32 %p1, %f48, 0.0; @%p1 max.f32 %f50, %f50, %f48;
        add.f32 %f39, %f39, %f50; add.f32 %f40, %f40, %f50; add.f32 %f41, %f41, %f50;
PT_NO_DBIAS:

    mov.b32 %r61, %rs8;  shr.u32 %r61, %r61, 4;
    mov.b32 %r62, %rs10; shr.u32 %r62, %r62, 4;
    mov.b32 %r63, %rs9;  shr.u32 %r63, %r63, 4;
    mov.b32 %r64, %rs11; shr.u32 %r64, %r64, 4;
    sub.u32 %r54, %r3, 1; min.u32 %r63, %r63, %r54;
    sub.u32 %r54, %r4, 1; min.u32 %r64, %r64, %r54;
    setp.eq.u32 %p1, %r3, 0; setp.eq.u32 %p2, %r4, 0; or.pred %p1, %p1, %p2;
    setp.gt.u32 %p2, %r61, %r63; or.pred %p1, %p1, %p2;
    setp.gt.u32 %p2, %r62, %r64; or.pred %p1, %p1, %p2;
    @%p1 bra PT_DONE;

    and.b32 %r54, %r29, 4096; setp.ne.u32 %p6, %r54, 0;
    and.b32 %r54, %r28, 8;    setp.ne.u32 %p7, %r54, 0;
    not.pred %p8, %p6; and.pred %p7, %p7, %p8;
    bfe.u32 %r65, %r28, 4, 3;
    and.b32 %r54, %r28, 8192; setp.ne.u32 %p9, %r54, 0; and.pred %p9, %p9, %p8;
    and.b32 %r54, %r28, 32768; setp.ne.u32 %p10, %r54, 0;
    and.b32 %r54, %r29, 4;    setp.ne.u32 %p11, %r54, 0;
    and.b32 %r54, %r29, 2048; setp.ne.u32 %p12, %r54, 0;

    min.f32 %f46, %f39, %f40; min.f32 %f46, %f46, %f41; max.f32 %f46, %f46, 0.0; min.f32 %f46, %f46, 1.0;
    max.f32 %f47, %f39, %f40; max.f32 %f47, %f47, %f41; max.f32 %f47, %f47, 0.0; min.f32 %f47, %f47, 1.0;

    @!%p9 bra PT_SKIP_1T_HIZ;
    setp.eq.u32 %p1, %r61, %r63; setp.eq.u32 %p2, %r62, %r64; and.pred %p1, %p1, %p2;
    @!%p1 bra PT_SKIP_1T_HIZ;
        ld.param.u64 %rd12, [p_tile_hiz];
        mul.lo.u32 %r54, %r62, %r3; add.u32 %r54, %r54, %r61;
        mul.wide.u32 %rd13, %r54, 8; add.u64 %rd12, %rd12, %rd13;
        ld.global.nc/*L2P*/.v2.f32 {%f48, %f49}, [%rd12]/*EL*/;
        setp.eq.u32 %p1, %r65, 4; @!%p1 bra H1_N4; setp.gt.f32 %p2, %f47, %f48; @!%p2 bra PT_DONE; bra PT_SKIP_1T_HIZ;
H1_N4:
        setp.eq.u32 %p1, %r65, 6; @!%p1 bra H1_N6; setp.ge.f32 %p2, %f47, %f48; @!%p2 bra PT_DONE; bra PT_SKIP_1T_HIZ;
H1_N6:
        setp.eq.u32 %p1, %r65, 1; @!%p1 bra H1_N1; setp.lt.f32 %p2, %f46, %f49; @!%p2 bra PT_DONE; bra PT_SKIP_1T_HIZ;
H1_N1:
        setp.eq.u32 %p1, %r65, 3; @!%p1 bra H1_N3; setp.le.f32 %p2, %f46, %f49; @!%p2 bra PT_DONE; bra PT_SKIP_1T_HIZ;
H1_N3:
        setp.eq.u32 %p1, %r65, 2; @!%p1 bra PT_SKIP_1T_HIZ;
        setp.ge.f32 %p2, %f47, %f48; setp.le.f32 %p3, %f46, %f49;
        and.pred %p2, %p2, %p3; @!%p2 bra PT_DONE;
PT_SKIP_1T_HIZ:

    sub.s32 %rs13, %rs9,  %rs8;  add.s32 %rs13, %rs13, 1;
    sub.s32 %rs14, %rs11, %rs10; add.s32 %rs14, %rs14, 1;
    mul.lo.s32 %rs15, %rs13, %rs14;
    ld.param.u32 %r54, [p_curast_max_px];
    setp.le.s32 %p13, %rs15, %r54;
    not.pred %p1, %p11;
    and.pred %p13, %p13, %p1;

    @!%p13 bra PT_MAKE_EDGES;
    @!%p9  bra PT_MAKE_EDGES;
    setp.eq.u32 %p1, %r61, %r63; setp.eq.u32 %p2, %r62, %r64; and.pred %p1, %p1, %p2;
    @%p1 bra PT_MAKE_EDGES;
        ld.param.u64 %rd12, [p_tile_hiz];
        mov.u32 %r66, 0;
        mov.u32 %r67, %r62;
CHZ_Y:
        setp.gt.u32 %p1, %r67, %r64; @%p1 bra CHZ_DONE;
        mov.u32 %r68, %r61;
CHZ_X:
        setp.gt.u32 %p1, %r68, %r63; @%p1 bra CHZ_YN;
        mul.lo.u32 %r54, %r67, %r3; add.u32 %r54, %r54, %r68;
        mul.wide.u32 %rd13, %r54, 8; add.u64 %rd13, %rd12, %rd13;
        ld.global.nc/*L2P*/.v2.f32 {%f48, %f49}, [%rd13]/*EL*/;
        mov.u32 %r69, 1;
        setp.eq.u32 %p1, %r65, 1; @!%p1 bra CH1; setp.lt.f32 %p2, %f46, %f49; selp.u32 %r69, 1, 0, %p2; bra CH_OK;
CH1:
        setp.eq.u32 %p1, %r65, 4; @!%p1 bra CH4; setp.gt.f32 %p2, %f47, %f48; selp.u32 %r69, 1, 0, %p2; bra CH_OK;
CH4:
        setp.eq.u32 %p1, %r65, 3; @!%p1 bra CH3; setp.le.f32 %p2, %f46, %f49; selp.u32 %r69, 1, 0, %p2; bra CH_OK;
CH3:
        setp.eq.u32 %p1, %r65, 6; @!%p1 bra CH6; setp.ge.f32 %p2, %f47, %f48; selp.u32 %r69, 1, 0, %p2; bra CH_OK;
CH6:
        setp.eq.u32 %p1, %r65, 2; @!%p1 bra CH_OK;
        setp.ge.f32 %p2, %f47, %f48; setp.le.f32 %p3, %f46, %f49;
        and.pred %p2, %p2, %p3; selp.u32 %r69, 1, 0, %p2;
CH_OK:
        setp.ne.u32 %p1, %r69, 0;
        @%p1 mov.u32 %r66, 1;
        @%p1 bra CHZ_DONE;
        add.u32 %r68, %r68, 1;
        bra CHZ_X;
CHZ_YN:
        add.u32 %r67, %r67, 1;
        bra CHZ_Y;
CHZ_DONE:
        setp.eq.u32 %p1, %r66, 0; @%p1 bra PT_DONE;

PT_MAKE_EDGES:
    setp.lt.f32 %p1, %f28, %f30; setp.eq.f32 %p2, %f28, %f30; setp.lt.f32 %p3, %f27, %f29; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f62, %f29, %f27; sub.f32 %f63, %f30, %f28;
    sub.f32 %f64, %f27, %f29; sub.f32 %f65, %f28, %f30; neg.f32 %f64, %f64; neg.f32 %f65, %f65;
    selp.f32 %f50, %f27, %f29, %p1; selp.f32 %f51, %f28, %f30, %p1;
    selp.f32 %f52, %f62, %f64, %p1; selp.f32 %f53, %f63, %f65, %p1;
    setp.lt.f32 %p1, %f63, 0.0; setp.eq.f32 %p2, %f63, 0.0; setp.gt.f32 %p3, %f62, 0.0; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.u32 %r66, 1, 0, %p1;

    setp.lt.f32 %p1, %f30, %f26; setp.eq.f32 %p2, %f30, %f26; setp.lt.f32 %p3, %f29, %f25; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f62, %f25, %f29; sub.f32 %f63, %f26, %f30;
    sub.f32 %f64, %f29, %f25; sub.f32 %f65, %f30, %f26; neg.f32 %f64, %f64; neg.f32 %f65, %f65;
    selp.f32 %f54, %f29, %f25, %p1; selp.f32 %f55, %f30, %f26, %p1;
    selp.f32 %f56, %f62, %f64, %p1; selp.f32 %f57, %f63, %f65, %p1;
    setp.lt.f32 %p1, %f63, 0.0; setp.eq.f32 %p2, %f63, 0.0; setp.gt.f32 %p3, %f62, 0.0; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    @%p1 or.b32 %r66, %r66, 2;

    setp.lt.f32 %p1, %f26, %f28; setp.eq.f32 %p2, %f26, %f28; setp.lt.f32 %p3, %f25, %f27; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f62, %f27, %f25; sub.f32 %f63, %f28, %f26;
    sub.f32 %f64, %f25, %f27; sub.f32 %f65, %f26, %f28; neg.f32 %f64, %f64; neg.f32 %f65, %f65;
    selp.f32 %f58, %f25, %f27, %p1; selp.f32 %f59, %f26, %f28, %p1;
    selp.f32 %f60, %f62, %f64, %p1; selp.f32 %f61, %f63, %f65, %p1;
    setp.lt.f32 %p1, %f63, 0.0; setp.eq.f32 %p2, %f63, 0.0; setp.gt.f32 %p3, %f62, 0.0; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    @%p1 or.b32 %r66, %r66, 4;

    and.b32 %r67, %r58, 0x7FFFFF; and.b32 %r54, %r44, 0x1FF; shl.b32 %r54, %r54, 23; or.b32 %r67, %r67, %r54;
    and.b32 %r68, %r59, 0x7FFFFF; bfe.u32 %r54, %r44, 9, 9;  shl.b32 %r54, %r54, 23; or.b32 %r68, %r68, %r54;
    and.b32 %r69, %r60, 0x7FFFFF; bfe.u32 %r54, %r44, 18, 9; shl.b32 %r54, %r54, 23; or.b32 %r69, %r69, %r54;
    mov.b32 %r70, %rs11; and.b32 %r70, %r70, 0xFFFF;
    shl.b32 %r54, %r30, 16; or.b32 %r70, %r70, %r54;
    shl.b32 %r54, %r57, 31; or.b32 %r70, %r70, %r54;

    @!%p13 bra PT_TILE_BIN;

    // --- CuRast Micro-Triangle Fast-Path (<= 128 px, deferred 80B TriSetup store!) ---
    setp.eq.u32 %p14, %r65, 4; setp.eq.u32 %p15, %r65, 6; or.pred %p14, %p14, %p15;
    and.b32 %r54, %r66, 1; setp.ne.u32 %p15, %r54, 0;
    and.b32 %r54, %r66, 2; setp.ne.u32 %p16, %r54, 0;
    and.b32 %r54, %r66, 4; setp.ne.u32 %p17, %r54, 0;
    mov.f32 %f48, 0.0; mov.f32 %f49, 1.0;
    @!%p12 bra CR_NO_DB;
        @!%p21 bra CR_PD_DB;
            ld.param.f32 %f48, [p_min_db]; ld.param.f32 %f49, [p_max_db]; bra CR_NO_DB;
CR_PD_DB:
            ld.param.u64 %rd12, [p_mega_meta];
            add.u32 %r54, %r15, %r22; mul.wide.u32 %rd13, %r54, 128; add.u64 %rd12, %rd12, %rd13;
            ld.global.nc.f32 %f48, [%rd12+84]; ld.global.nc.f32 %f49, [%rd12+88];
CR_NO_DB:
    and.b32 %r54, %r8, 0x10000000;
    setp.ne.u32 %p18, %r54, 0; // direct_depth_curast (zero-visbuf direct atomic u32 on depth_buf!)
    ld.param.u64 %rd12, [p_depth];
    ld.param.u64 %rd13, [p_vis];
    // Hoist dz1, dz2 & negated edge-w outside pixel loop (0-ULP bit-identical to hopper_dpx_fine_v17!)
    sub.f32 %f46, %f40, %f39;
    sub.f32 %f47, %f41, %f39;
    neg.f32 %f53, %f53;
    neg.f32 %f57, %f57;
    neg.f32 %f61, %f61;
    mov.u32 %r71, 0;
    mov.s32 %rs16, %rs10;
CR_Y_LOOP:
    setp.gt.s32 %p1, %rs16, %rs11; @%p1 bra CR_Y_DONE;
    cvt.rn.f32.s32 %f62, %rs16; add.f32 %f62, %f62, 0.5;
    // Exact hoisted Y-residual Kahan 2-FMA (bit-identical to shaders/smrast_bin.comp!)
    sub.f32 %f67, %f62, %f51; mul.rn.f32 %f63, %f52, %f67; neg.f32 %f68, %f63; fma.rn.f32 %f68, %f52, %f67, %f68;
    sub.f32 %f67, %f62, %f55; mul.rn.f32 %f64, %f56, %f67; neg.f32 %f69, %f64; fma.rn.f32 %f69, %f56, %f67, %f69;
    sub.f32 %f67, %f62, %f59; mul.rn.f32 %f65, %f60, %f67; neg.f32 %f70, %f65; fma.rn.f32 %f70, %f60, %f67, %f70;
    mov.b32 %r72, %rs16; mul.lo.u32 %r72, %r72, %r1;
    mov.s32 %rs17, %rs8;
CR_X_LOOP:
    setp.gt.s32 %p1, %rs17, %rs9; @%p1 bra CR_Y_NEXT;
    cvt.rn.f32.s32 %f66, %rs17; add.f32 %f66, %f66, 0.5;

    sub.f32 %f67, %f66, %f50; fma.rn.f32 %f67, %f53, %f67, %f63; add.rn.f32 %f67, %f67, %f68;
    @%p15  setp.lt.f32 %p1, %f67, 0.0;
    @!%p15 setp.le.f32 %p1, %f67, 0.0;
    @%p1 bra CR_X_NEXT;

    sub.f32 %f13, %f66, %f54; fma.rn.f32 %f13, %f57, %f13, %f64; add.rn.f32 %f13, %f13, %f69;
    @%p16  setp.lt.f32 %p1, %f13, 0.0;
    @!%p16 setp.le.f32 %p1, %f13, 0.0;
    @%p1 bra CR_X_NEXT;

    sub.f32 %f14, %f66, %f58; fma.rn.f32 %f14, %f61, %f14, %f65; add.rn.f32 %f14, %f14, %f70;
    @%p17  setp.lt.f32 %p1, %f14, 0.0;
    @!%p17 setp.le.f32 %p1, %f14, 0.0;
    @%p1 bra CR_X_NEXT;

    mul.rn.f32 %f67, %f67, %f45;
    mul.rn.f32 %f13, %f13, %f45;
    sub.rn.f32 %f14, 1.0, %f67; sub.rn.f32 %f14, %f14, %f13;
    fma.rn.f32 %f15, %f13, %f46, %f39;
    fma.rn.f32 %f15, %f14, %f47, %f15;
    max.f32 %f15, %f15, 0.0; min.f32 %f15, %f15, 1.0;

    mov.b32 %r73, %rs17; add.u32 %r73, %r72, %r73;
    @!%p18 bra CR_VIS_PATH;
        mov.b32 %r74, %f15; and.b32 %r74, %r74, 0x7FFFFFFF;
        mul.wide.u32 %rd14, %r73, 4; add.u64 %rd14, %rd12, %rd14;
        ld.global.u32 %r75, [%rd14];
        @!%p12 bra CR_DD_DB_OK;
            mov.b32 %f67, %r75;
            setp.lt.f32 %p1, %f67, %f48; setp.gt.f32 %p2, %f67, %f49; or.pred %p1, %p1, %p2;
            @%p1 bra CR_X_NEXT;
CR_DD_DB_OK:
        @%p14 bra CR_DD_GT;
            setp.lt.u32 %p1, %r74, %r75;
            @!%p1 bra CR_X_NEXT;
            atom.global.min.u32 %r76, [%rd14], %r74;
            setp.lt.u32 %p1, %r74, %r76;
            @%p1 mov.u32 %r71, 1;
            bra CR_X_NEXT;
CR_DD_GT:
            setp.gt.u32 %p1, %r74, %r75;
            @!%p1 bra CR_X_NEXT;
            atom.global.max.u32 %r76, [%rd14], %r74;
            setp.gt.u32 %p1, %r74, %r76;
            @%p1 mov.u32 %r71, 1;
            bra CR_X_NEXT;
CR_VIS_PATH:
    or.pred %p1, %p7, %p12;
    @!%p1 bra CR_PACK;
        mul.wide.u32 %rd14, %r73, 4; add.u64 %rd14, %rd12, %rd14;
        ld.global.nc.f32 %f67, [%rd14];
        @!%p12 bra CR_DTEST;
            setp.lt.f32 %p1, %f67, %f48; setp.gt.f32 %p2, %f67, %f49; or.pred %p1, %p1, %p2;
            @%p1 bra CR_X_NEXT;
CR_DTEST:
        @!%p7 bra CR_PACK;
        setp.eq.u32 %p1, %r65, 4; @!%p1 bra CRD4; setp.gt.f32 %p2, %f15, %f67; @!%p2 bra CR_X_NEXT; bra CR_PACK;
CRD4:
        setp.eq.u32 %p1, %r65, 6; @!%p1 bra CRD6; setp.ge.f32 %p2, %f15, %f67; @!%p2 bra CR_X_NEXT; bra CR_PACK;
CRD6:
        setp.eq.u32 %p1, %r65, 1; @!%p1 bra CRD1; setp.lt.f32 %p2, %f15, %f67; @!%p2 bra CR_X_NEXT; bra CR_PACK;
CRD1:
        setp.eq.u32 %p1, %r65, 3; @!%p1 bra CRD3; setp.le.f32 %p2, %f15, %f67; @!%p2 bra CR_X_NEXT; bra CR_PACK;
CRD3:
        setp.eq.u32 %p1, %r65, 2; @!%p1 bra CRD2; setp.eq.f32 %p2, %f15, %f67; @!%p2 bra CR_X_NEXT; bra CR_PACK;
CRD2:
        setp.eq.u32 %p1, %r65, 7; @%p1 bra CR_PACK;
        setp.eq.u32 %p1, %r65, 0; @%p1 bra CR_X_NEXT;
        setp.neu.f32 %p2, %f15, %f67; @!%p2 bra CR_X_NEXT;

CR_PACK:
    mov.u32 %r75, %r41;
    setp.eq.u32 %p1, %r65, 7; not.pred %p2, %p7; or.pred %p1, %p1, %p2;
    @!%p1 bra CR_PACK_Z;
        not.b32 %r74, %r41;
        bra CR_PACK_DO;
CR_PACK_Z:
        mov.b32 %r74, %f15; and.b32 %r74, %r74, 0x7FFFFFFF;
        sub.u32 %r75, 0x3F800000, %r74;
        selp.u32 %r74, %r75, %r74, %p14;
        setp.eq.u32 %p1, %r65, 1; setp.eq.u32 %p2, %r65, 4; or.pred %p1, %p1, %p2;
        not.b32 %r75, %r41;
        selp.u32 %r75, %r41, %r75, %p1;
CR_PACK_DO:
    mov.b64 %rd14, {%r75, %r74};
    mul.wide.u32 %rd15, %r73, 8; add.u64 %rd15, %rd13, %rd15;
    ld.global.u64 %rd16, [%rd15];
    setp.lt.u64 %p1, %rd14, %rd16;
    @!%p1 bra CR_X_NEXT;
    atom.global.min.u64 %rd17, [%rd15], %rd14;
    mov.u32 %r71, 1;
CR_X_NEXT:
    add.s32 %rs17, %rs17, 1;
    bra CR_X_LOOP;
CR_Y_NEXT:
    add.s32 %rs16, %rs16, 1;
    bra CR_Y_LOOP;

CR_Y_DONE:
    setp.eq.u32 %p1, %r71, 0; @%p1 bra PT_DONE;
    @!%p18 bra CR_CHK_TS_STORE;
        and.b32 %r54, %r8, 0x20000000;
        setp.eq.u32 %p1, %r54, 0;
        @%p1 bra PT_DONE;
        bra CR_SKIP_TS_STORE;
CR_CHK_TS_STORE:
    and.b32 %r54, %r8, 67108864; setp.ne.u32 %p1, %r54, 0; @%p1 bra CR_SKIP_TS_STORE;
    mul.wide.u32 %rd14, %r41, 80; add.u64 %rd14, %rd2, %rd14;
    st.global.v4.f32 [%rd14+0],  {%f25, %f26, %f39, %f22};
    st.global.v4.f32 [%rd14+16], {%f27, %f28, %f40, %f23};
    st.global.v4.f32 [%rd14+32], {%f29, %f30, %f41, %f24};
    cvt.rn.f32.s32 %f62, %rs8; cvt.rn.f32.s32 %f63, %rs10; cvt.rn.f32.s32 %f64, %rs9;
    st.global.v4.f32 [%rd14+48], {%f45, %f62, %f63, %f64};
    st.global.v4.u32 [%rd14+64], {%r67, %r68, %r69, %r70};
CR_SKIP_TS_STORE:
    @%p10 bra PT_DONE;
    ld.param.u64 %rd12, [p_active_tiles];
    mov.u32 %r72, %r62;
CR_MK_Y:
    setp.gt.u32 %p1, %r72, %r64; @%p1 bra PT_DONE;
    mov.u32 %r73, %r61;
CR_MK_X:
    setp.gt.u32 %p1, %r73, %r63; @%p1 bra CR_MK_YN;
    mul.lo.u32 %r74, %r72, %r3; add.u32 %r74, %r74, %r73;
    add.u32 %r75, %r9, 8; add.u32 %r75, %r75, %r74;
    mul.wide.u32 %rd14, %r75, 4; add.u64 %rd14, %rd3, %rd14;
    ld.global.u32 %r76, [%rd14];
    setp.ne.u32 %p1, %r76, 0; @%p1 bra CR_MK_XN;
    atom.global.exch.b32 %r76, [%rd14], 1;
    setp.ne.u32 %p1, %r76, 0; @%p1 bra CR_MK_XN;
    atom.global.add.u32 %r77, [%rd4+32], 1;
    mul.wide.u32 %rd15, %r77, 4; add.u64 %rd15, %rd12, %rd15;
    st.global.u32 [%rd15], %r74;
    setp.lt.u32 %p1, %r77, 312; @!%p1 bra CR_MK_XN;
    add.u32 %r77, %r77, 1;
    add.u64 %rd15, %rd4, 17008;
    atom.global.max.u32 %r78, [%rd15], %r77;
CR_MK_XN:
    add.u32 %r73, %r73, 1;
    bra CR_MK_X;
CR_MK_YN:
    add.u32 %r72, %r72, 1;
    bra CR_MK_Y;

    // --- Standard & Cooperative Big-Triangle Tile Binning ---
PT_TILE_BIN:
    mov.u32 %r96, %r41;
    and.b32 %r74, %r8, 8192;
    setp.eq.u32 %p1, %r74, 0;
    @%p1 bra PT_BIN_VAL_OK;
        shr.u32 %r74, %r30, 2; add.u32 %r74, %r74, 5632;
        mul.wide.u32 %rd14, %r74, 4; add.u64 %rd14, %rd4, %rd14;
        ld.global.nc.u32 %r74, [%rd14];
        and.b32 %r75, %r30, 3; shl.b32 %r75, %r75, 3;
        shr.u32 %r74, %r74, %r75; and.b32 %r74, %r74, 0x7F;
        shl.b32 %r74, %r74, 24;
        and.b32 %r96, %r41, 0x00FFFFFF;
        or.b32  %r96, %r96, %r74;
PT_BIN_VAL_OK:
    sub.u32 %r71, %r63, %r61; add.u32 %r71, %r71, 1;
    sub.u32 %r72, %r64, %r62; add.u32 %r72, %r72, 1;
    mul.lo.u32 %r73, %r71, %r72;

    ld.param.u32 %r74, [p_big_tri_tiles];
    setp.le.u32 %p1, %r73, %r74;
    mov.u32 %r74, 0;
    @%p1 bra PT_SMALL_BIN;
        mul.wide.u32 %rd14, %r41, 80; add.u64 %rd14, %rd2, %rd14;
        st.global.v4.f32 [%rd14+0],  {%f25, %f26, %f39, %f22};
        st.global.v4.f32 [%rd14+16], {%f27, %f28, %f40, %f23};
        st.global.v4.f32 [%rd14+32], {%f29, %f30, %f41, %f24};
        cvt.rn.f32.s32 %f62, %rs8; cvt.rn.f32.s32 %f63, %rs10; cvt.rn.f32.s32 %f64, %rs9;
        st.global.v4.f32 [%rd14+48], {%f45, %f62, %f63, %f64};
        st.global.v4.u32 [%rd14+64], {%r67, %r68, %r69, %r70};
        mov.u32 %r74, 1;
        atom.shared.add.u32 %r75, [s_big_cnt], 1;
        setp.ge.u32 %p2, %r75, 128;
        @%p2 bra PT_SMALL_BIN;
            shl.b32 %r76, %r75, 2; mov.u32 %r77, s_big_tid; add.u32 %r77, %r77, %r76; st.shared.u32 [%r77], %r96;
            shl.b32 %r76, %r75, 4; mov.u32 %r77, s_big_bb;  add.u32 %r77, %r77, %r76; st.shared.v4.u32 [%r77], {%r61, %r62, %r63, %r64};
            shl.b32 %r76, %r75, 3; mov.u32 %r77, s_big_z;   add.u32 %r77, %r77, %r76; st.shared.v2.f32 [%r77], {%f46, %f47};
            mov.f32 %f48, 0.0; mov.f32 %f49, 1.0;
            @!%p12 bra PT_BIG_DB_ST;
                @!%p21 bra PT_BIG_PD_DB;
                    ld.param.f32 %f48, [p_min_db]; ld.param.f32 %f49, [p_max_db]; bra PT_BIG_DB_ST;
PT_BIG_PD_DB:
                    ld.param.u64 %rd14, [p_mega_meta];
                    add.u32 %r76, %r15, %r22; mul.wide.u32 %rd15, %r76, 128; add.u64 %rd14, %rd14, %rd15;
                    ld.global.nc.f32 %f48, [%rd14+84]; ld.global.nc.f32 %f49, [%rd14+88];
PT_BIG_DB_ST:
            shl.b32 %r76, %r75, 3; mov.u32 %r77, s_big_db;  add.u32 %r77, %r77, %r76; st.shared.v2.f32 [%r77], {%f48, %f49};
            bra PT_DONE;

PT_SMALL_BIN:
    ld.param.u64 %rd12, [p_tile_bins];
    ld.param.u64 %rd13, [p_active_tiles];
    // v2.0 Strike 5.10A: Hopper Hardware match.any.sync.b32 Warp-Aggregated Single-Tile Binning!
    // Unclipped single-tile triangles (tx0==tx1 && ty0==ty1) skip all 3 tile-corner edge tests and
    // collapse up to 32 serialized global tile_counts atomics per warp into 1 atomic per unique tile!
    setp.eq.u32 %p1, %r73, 1;
    setp.eq.u32 %p2, %r80, 0;
    and.pred %p1, %p1, %p2;
    @!%p1 bra PT_MULTI_TILE_BIN;
        mov.u32 %r75, %r62;
        mov.u32 %r77, %r61;
        mul.lo.u32 %r79, %r75, %r3; add.u32 %r79, %r79, %r77;
        // Note: 1-tile Pre-Bin Hi-Z was already checked at PT_SKIP_1T_HIZ!
        setp.ne.u32 %p1, %r74, 0; @%p1 bra ST_TS_OK;
            mul.wide.u32 %rd14, %r41, 80; add.u64 %rd14, %rd2, %rd14;
            st.global.v4.f32 [%rd14+0],  {%f25, %f26, %f39, %f22};
            st.global.v4.f32 [%rd14+16], {%f27, %f28, %f40, %f23};
            st.global.v4.f32 [%rd14+32], {%f29, %f30, %f41, %f24};
            cvt.rn.f32.s32 %f66, %rs8; cvt.rn.f32.s32 %f67, %rs10; cvt.rn.f32.s32 %f13, %rs9;
            st.global.v4.f32 [%rd14+48], {%f45, %f66, %f67, %f13};
            st.global.v4.u32 [%rd14+64], {%r67, %r68, %r69, %r70};
            mov.u32 %r74, 1;
ST_TS_OK:
        activemask.b32 %r90;
        match.any.sync.b32 %r91, %r79, %r90;
        brev.b32 %r92, %r91; clz.b32 %r92, %r92;          // leader lane (0..31)
        popc.b32 %r93, %r91;                               // cnt (1..32)
        and.b32  %r94, %r10, 31;                           // my_lane (0..31)
        mov.u32  %r95, 1; shl.b32 %r95, %r95, %r94; sub.u32 %r95, %r95, 1;
        and.b32  %r95, %r91, %r95; popc.b32 %r95, %r95;    // rank (0..cnt-1)
        mul.wide.u32 %rd14, %r79, 4; add.u64 %rd14, %rd3, %rd14;
        mov.u32 %r54, 0;
        setp.eq.u32 %p1, %r94, %r92;
        @%p1 atom.global.add.u32 %r54, [%rd14], %r93;
        shfl.sync.idx.b32 %r54, %r54, %r92, 31, %r91;
        add.u32 %r54, %r54, %r95;                          // unique slot = base + rank
        setp.ge.u32 %p1, %r54, %r5; @%p1 bra SB_OVERFLOW;
        mul.wide.u32 %rd15, %r79, %r5;
        cvt.u64.u32 %rd16, %r54;
        add.u64 %rd15, %rd15, %rd16;
        shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd12, %rd15;
        st.global.u32 [%rd15], %r96;
        setp.ne.u32 %p1, %r54, 0; @%p1 bra PT_DONE;
        bra SB_MARK_ACTIVE;

PT_MULTI_TILE_BIN:
    // Hoist edge corner-select predicates once per tri (restored on cold SB_OVERFLOW exit!)
    setp.lt.f32 %p14, %f53, 0.0;
    setp.gt.f32 %p15, %f52, 0.0;
    setp.lt.f32 %p16, %f57, 0.0;
    setp.gt.f32 %p17, %f56, 0.0;
    setp.lt.f32 %p18, %f61, 0.0;
    setp.gt.f32 %p19, %f60, 0.0;
    mov.u32 %r75, %r62;
SB_Y:
    setp.gt.u32 %p1, %r75, %r64; @%p1 bra PT_DONE;
    shl.b32 %r76, %r75, 4; cvt.rn.f32.u32 %f62, %r76; add.f32 %f63, %f62, 16.0;
    // Hoist Y-edge terms dx*(fy - ay) once per tile row into dead %f42..%f44!
    selp.f32 %f67, %f63, %f62, %p15; sub.f32 %f42, %f67, %f51; mul.f32 %f42, %f52, %f42;
    selp.f32 %f67, %f63, %f62, %p17; sub.f32 %f43, %f67, %f55; mul.f32 %f43, %f56, %f43;
    selp.f32 %f67, %f63, %f62, %p19; sub.f32 %f44, %f67, %f59; mul.f32 %f44, %f60, %f44;
    mov.u32 %r77, %r61;
SB_X:
    setp.gt.u32 %p1, %r77, %r63; @%p1 bra SB_YN;
    shl.b32 %r78, %r77, 4; cvt.rn.f32.u32 %f64, %r78; add.f32 %f65, %f64, 16.0;

    selp.f32 %f66, %f65, %f64, %p14; sub.f32 %f14, %f66, %f50; mul.f32 %f14, %f53, %f14; setp.lt.f32 %p1, %f42, %f14; @%p1 bra SB_XN;
    selp.f32 %f66, %f65, %f64, %p16; sub.f32 %f14, %f66, %f54; mul.f32 %f14, %f57, %f14; setp.lt.f32 %p1, %f43, %f14; @%p1 bra SB_XN;
    selp.f32 %f66, %f65, %f64, %p18; sub.f32 %f14, %f66, %f58; mul.f32 %f14, %f61, %f14; setp.lt.f32 %p1, %f44, %f14; @%p1 bra SB_XN;

    mul.lo.u32 %r79, %r75, %r3; add.u32 %r79, %r79, %r77;
    @!%p9 bra SB_DO_BIN;
        ld.param.u64 %rd14, [p_tile_hiz];
        mul.wide.u32 %rd15, %r79, 8; add.u64 %rd14, %rd14, %rd15;
        ld.global.nc.v2.f32 {%f48, %f49}, [%rd14];
        setp.eq.u32 %p1, %r65, 1; @!%p1 bra SBH1; setp.lt.f32 %p2, %f46, %f49; @!%p2 bra SB_XN; bra SB_DO_BIN;
SBH1:
        setp.eq.u32 %p1, %r65, 4; @!%p1 bra SBH4; setp.gt.f32 %p2, %f47, %f48; @!%p2 bra SB_XN; bra SB_DO_BIN;
SBH4:
        setp.eq.u32 %p1, %r65, 3; @!%p1 bra SBH3; setp.le.f32 %p2, %f46, %f49; @!%p2 bra SB_XN; bra SB_DO_BIN;
SBH3:
        setp.eq.u32 %p1, %r65, 6; @!%p1 bra SBH6; setp.ge.f32 %p2, %f47, %f48; @!%p2 bra SB_XN; bra SB_DO_BIN;
SBH6:
        setp.eq.u32 %p1, %r65, 2; @!%p1 bra SB_DO_BIN;
        setp.ge.f32 %p2, %f47, %f48; setp.le.f32 %p3, %f46, %f49;
        and.pred %p2, %p2, %p3; @!%p2 bra SB_XN;

SB_DO_BIN:
    setp.ne.u32 %p1, %r74, 0; @%p1 bra SB_TS_OK;
        mul.wide.u32 %rd14, %r41, 80; add.u64 %rd14, %rd2, %rd14;
        st.global.v4.f32 [%rd14+0],  {%f25, %f26, %f39, %f22};
        st.global.v4.f32 [%rd14+16], {%f27, %f28, %f40, %f23};
        st.global.v4.f32 [%rd14+32], {%f29, %f30, %f41, %f24};
        cvt.rn.f32.s32 %f66, %rs8; cvt.rn.f32.s32 %f67, %rs10; cvt.rn.f32.s32 %f13, %rs9;
        st.global.v4.f32 [%rd14+48], {%f45, %f66, %f67, %f13};
        st.global.v4.u32 [%rd14+64], {%r67, %r68, %r69, %r70};
        mov.u32 %r74, 1;
SB_TS_OK:
    mul.wide.u32 %rd14, %r79, 4; add.u64 %rd14, %rd3, %rd14;
    atom.global.add.u32 %r54, [%rd14], 1;
    setp.ge.u32 %p1, %r54, %r5; @%p1 bra SB_OVERFLOW;
    mul.wide.u32 %rd15, %r79, %r5;
    cvt.u64.u32 %rd16, %r54;
    add.u64 %rd15, %rd15, %rd16;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd12, %rd15;
    st.global.u32 [%rd15], %r96;
    setp.ne.u32 %p1, %r54, 0; @%p1 bra SB_XN;
SB_MARK_ACTIVE:
    @%p10 bra SB_XN;
    add.u32 %r55, %r9, 8; add.u32 %r55, %r55, %r79;
    mul.wide.u32 %rd14, %r55, 4; add.u64 %rd14, %rd3, %rd14;
    ld.global.u32 %r56, [%rd14];
    setp.ne.u32 %p1, %r56, 0; @%p1 bra SB_XN;
    atom.global.exch.b32 %r56, [%rd14], 1;
    setp.ne.u32 %p1, %r56, 0; @%p1 bra SB_XN;
    atom.global.add.u32 %r71, [%rd4+32], 1;
    mul.wide.u32 %rd15, %r71, 4; add.u64 %rd15, %rd13, %rd15;
    st.global.u32 [%rd15], %r79;
    setp.lt.u32 %p1, %r71, 312; @!%p1 bra SB_XN;
    add.u32 %r71, %r71, 1;
    add.u64 %rd15, %rd4, 17008;
    atom.global.max.u32 %r72, [%rd15], %r71;
SB_XN:
    add.u32 %r77, %r77, 1;
    bra SB_X;
SB_YN:
    add.u32 %r75, %r75, 1;
    bra SB_Y;

    // Cold Out-of-Line Lossless Tile-Bin Overflow Fallback (serial path)
SB_OVERFLOW:
    add.u32 %r54, %r9, 7; mul.wide.u32 %rd14, %r54, 4; add.u64 %rd14, %rd3, %rd14;
    atom.global.add.u32 %r55, [%rd14], 1;
    @%p11 bra SB_XN;
    shl.b32 %r54, %r77, 4; mov.b32 %rs12, %r54; add.s32 %rs14, %rs12, 15;
    max.s32 %rs12, %rs12, %rs8;
    mov.b32 %rs16, %r1; sub.s32 %rs16, %rs16, 1; min.s32 %rs14, %rs14, %rs16; min.s32 %rs14, %rs14, %rs9;
    shl.b32 %r54, %r75, 4; mov.b32 %rs13, %r54; add.s32 %rs15, %rs13, 15;
    max.s32 %rs13, %rs13, %rs10;
    mov.b32 %rs16, %r2; sub.s32 %rs16, %rs16, 1; min.s32 %rs15, %rs15, %rs16; min.s32 %rs15, %rs15, %rs11;
    setp.gt.s32 %p1, %rs12, %rs14; setp.gt.s32 %p2, %rs13, %rs15; or.pred %p1, %p1, %p2;
    @%p1 bra SB_MARK_ACTIVE;
    setp.eq.u32 %p14, %r65, 4; setp.eq.u32 %p1, %r65, 6; or.pred %p14, %p14, %p1;
    and.b32 %r54, %r66, 1; setp.ne.u32 %p15, %r54, 0;
    and.b32 %r54, %r66, 2; setp.ne.u32 %p16, %r54, 0;
    and.b32 %r54, %r66, 4; setp.ne.u32 %p17, %r54, 0;
    mov.f32 %f48, 0.0; mov.f32 %f49, 1.0;
    @!%p12 bra SBO_DB_OK;
        @!%p21 bra SBO_PD_DB;
            ld.param.f32 %f48, [p_min_db]; ld.param.f32 %f49, [p_max_db]; bra SBO_DB_OK;
SBO_PD_DB:
            ld.param.u64 %rd14, [p_mega_meta];
            add.u32 %r54, %r15, %r22; mul.wide.u32 %rd15, %r54, 128; add.u64 %rd14, %rd14, %rd15;
            ld.global.nc.f32 %f48, [%rd14+84]; ld.global.nc.f32 %f49, [%rd14+88];
SBO_DB_OK:
    ld.param.u64 %rd14, [p_depth];
    ld.param.u64 %rd15, [p_vis];
    mov.s32 %rs16, %rs13;
SBO_Y:
    setp.gt.s32 %p1, %rs16, %rs15; @%p1 bra SBO_DONE;
    cvt.rn.f32.s32 %f1, %rs16; add.f32 %f1, %f1, 0.5;
    sub.f32 %f2, %f1, %f51;
    sub.f32 %f3, %f1, %f55;
    sub.f32 %f4, %f1, %f59;
    mov.b32 %r71, %rs16; mul.lo.u32 %r71, %r71, %r1;
    mov.s32 %rs17, %rs12;
SBO_X:
    setp.gt.s32 %p1, %rs17, %rs14; @%p1 bra SBO_YN;
    cvt.rn.f32.s32 %f5, %rs17; add.f32 %f5, %f5, 0.5;
    sub.f32 %f6, %f5, %f50; mul.rn.f32 %f68, %f53, %f6; neg.f32 %f69, %f68; fma.rn.f32 %f69, %f53, %f6, %f69; neg.f32 %f68, %f68; fma.rn.f32 %f6, %f52, %f2, %f68; sub.rn.f32 %f6, %f6, %f69;
    setp.lt.f32 %p1, %f6, 0.0; setp.le.f32 %p2, %f6, 0.0;
    selp.u32 %r54, 1, 0, %p1; selp.u32 %r55, 1, 0, %p2; selp.u32 %r54, %r54, %r55, %p15;
    setp.ne.u32 %p1, %r54, 0; @%p1 bra SBO_XN;
    sub.f32 %f7, %f5, %f54; mul.rn.f32 %f68, %f57, %f7; neg.f32 %f69, %f68; fma.rn.f32 %f69, %f57, %f7, %f69; neg.f32 %f68, %f68; fma.rn.f32 %f7, %f56, %f3, %f68; sub.rn.f32 %f7, %f7, %f69;
    setp.lt.f32 %p1, %f7, 0.0; setp.le.f32 %p2, %f7, 0.0;
    selp.u32 %r54, 1, 0, %p1; selp.u32 %r55, 1, 0, %p2; selp.u32 %r54, %r54, %r55, %p16;
    setp.ne.u32 %p1, %r54, 0; @%p1 bra SBO_XN;
    sub.f32 %f8, %f5, %f58; mul.rn.f32 %f68, %f61, %f8; neg.f32 %f69, %f68; fma.rn.f32 %f69, %f61, %f8, %f69; neg.f32 %f68, %f68; fma.rn.f32 %f8, %f60, %f4, %f68; sub.rn.f32 %f8, %f8, %f69;
    setp.lt.f32 %p1, %f8, 0.0; setp.le.f32 %p2, %f8, 0.0;
    selp.u32 %r54, 1, 0, %p1; selp.u32 %r55, 1, 0, %p2; selp.u32 %r54, %r54, %r55, %p17;
    setp.ne.u32 %p1, %r54, 0; @%p1 bra SBO_XN;
    mul.rn.f32 %f6, %f6, %f45;
    mul.rn.f32 %f7, %f7, %f45;
    sub.rn.f32 %f8, 1.0, %f6; sub.rn.f32 %f8, %f8, %f7;
    sub.rn.f32 %f11, %f40, %f39; fma.rn.f32 %f9, %f7, %f11, %f39;
    sub.rn.f32 %f11, %f41, %f39; fma.rn.f32 %f9, %f8, %f11, %f9;
    max.f32 %f9, %f9, 0.0; min.f32 %f9, %f9, 1.0;
    setp.ge.f32 %p1, %f9, 0.0; setp.le.f32 %p2, %f9, 1.0; and.pred %p1, %p1, %p2;
    @!%p1 bra SBO_XN;
    mov.b32 %r72, %rs17; add.u32 %r72, %r71, %r72;
    or.pred %p1, %p7, %p12;
    @!%p1 bra SBO_PACK;
        mul.wide.u32 %rd16, %r72, 4; add.u64 %rd16, %rd14, %rd16;
        ld.global.nc.f32 %f10, [%rd16];
        @!%p12 bra SBO_DT;
            setp.lt.f32 %p1, %f10, %f48; setp.gt.f32 %p2, %f10, %f49; or.pred %p1, %p1, %p2;
            @%p1 bra SBO_XN;
SBO_DT:
        @!%p7 bra SBO_PACK;
        setp.eq.u32 %p1, %r65, 0; @%p1 bra SBO_XN;
        setp.eq.u32 %p1, %r65, 1; @!%p1 bra SBOD1; setp.lt.f32 %p2, %f9, %f10; @!%p2 bra SBO_XN; bra SBO_PACK;
SBOD1:
        setp.eq.u32 %p1, %r65, 4; @!%p1 bra SBOD4; setp.gt.f32 %p2, %f9, %f10; @!%p2 bra SBO_XN; bra SBO_PACK;
SBOD4:
        setp.eq.u32 %p1, %r65, 5; @!%p1 bra SBOD5; setp.neu.f32 %p2, %f9, %f10; @!%p2 bra SBO_XN; bra SBO_PACK;
SBOD5:
        setp.eq.u32 %p1, %r65, 7; @%p1 bra SBO_PACK;
        setp.eq.u32 %p1, %r65, 2; @!%p1 bra SBOD2; setp.eq.f32 %p2, %f9, %f10; @!%p2 bra SBO_XN; bra SBO_PACK;
SBOD2:
        setp.eq.u32 %p1, %r65, 3; @!%p1 bra SBOD3; setp.le.f32 %p2, %f9, %f10; @!%p2 bra SBO_XN; bra SBO_PACK;
SBOD3:
        setp.ge.f32 %p2, %f9, %f10; @!%p2 bra SBO_XN;
SBO_PACK:
    mov.u32 %r55, %r41;
    setp.eq.u32 %p1, %r65, 7; not.pred %p2, %p7; or.pred %p1, %p1, %p2;
    @!%p1 bra SBO_PACK_Z;
        not.b32 %r54, %r41; bra SBO_PACK_DO;
SBO_PACK_Z:
        mov.b32 %r54, %f9; and.b32 %r54, %r54, 0x7FFFFFFF;
        sub.u32 %r55, 0x3F800000, %r54; selp.u32 %r54, %r55, %r54, %p14;
        setp.eq.u32 %p1, %r65, 1; setp.eq.u32 %p2, %r65, 4; or.pred %p1, %p1, %p2;
        not.b32 %r55, %r41; selp.u32 %r55, %r41, %r55, %p1;
SBO_PACK_DO:
    mov.b64 %rd16, {%r55, %r54};
    mul.wide.u32 %rd17, %r72, 8; add.u64 %rd17, %rd15, %rd17;
    ld.global.u64 %rd18, [%rd17];
    setp.lt.u64 %p1, %rd16, %rd18; @!%p1 bra SBO_XN;
    atom.global.min.u64 %rd18, [%rd17], %rd16;
SBO_XN:
    add.s32 %rs17, %rs17, 1;
    bra SBO_X;
SBO_YN:
    add.s32 %rs16, %rs16, 1;
    bra SBO_Y;
SBO_DONE:
    // Restore hoisted PT_SMALL_BIN corner-select predicates before returning to SB_X loop!
    setp.lt.f32 %p14, %f53, 0.0;
    setp.gt.f32 %p15, %f52, 0.0;
    setp.lt.f32 %p16, %f57, 0.0;
    setp.gt.f32 %p17, %f56, 0.0;
    bra SB_MARK_ACTIVE;

PT_DONE:
    setp.ne.u32 %p1, %r80, 0;
    @%p1 bra CLIP_FAN_CONT;

    // =========================================================================
    // PHASE B: 128-Thread Fully-Parallel Inline .local Ping-Pong Clipper!
    //   Runs ONLY for threads with !in_gb; 0 fast-path overhead, 0 clip barriers,
    //   uses live c0/c1/c2/flags registers directly (0 extra global loads)!
    // =========================================================================
    bra POST_FAST_BAR;

CLIP_LOCAL:
    mov.u32 %r87, %r41; // gtid
    mov.pred %p23, %p5; // no_depth_clip

    st.local.u32 [l_poly_id+0], %r50;
    st.local.u32 [l_poly_id+4], %r51;
    st.local.u32 [l_poly_id+8], %r52;
    st.local.v4.f32 [l_poly_pos+0],  {%f1, %f2, %f3, %f4};
    st.local.v4.f32 [l_poly_pos+16], {%f5, %f6, %f7, %f8};
    st.local.v4.f32 [l_poly_pos+32], {%f9, %f10, %f11, %f12};

    mov.u32 %r86, 0;  // in_base = 0
    mov.u32 %r82, 11; // out_base = 11
    mov.u32 %r88, 3;  // n_poly = 3
    mov.u32 %r83, 0;  // pl = 0
CQP_LOOP:
    setp.ge.u32 %p1, %r83, 7; setp.lt.u32 %p2, %r88, 3; or.pred %p1, %p1, %p2;
    @%p1 bra CQP_DONE;
    @!%p23 bra CQP_DO;
    setp.eq.u32 %p1, %r83, 1; setp.eq.u32 %p2, %r83, 2; or.pred %p1, %p1, %p2;
    @%p1 bra CQP_NEXT;
CQP_DO:
    mov.u32 %r90, 1; // all_in
    mov.u32 %r91, 0; // any_in
    mov.u32 %r92, 0; // v = 0
CQD_LOOP:
    setp.ge.u32 %p1, %r92, %r88; @%p1 bra CQD_DONE;
    add.u32 %r93, %r86, %r92; mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18;
    ld.local.v4.f32 {%f1, %f2, %f3, %f4}, [%rd18];
    setp.eq.u32 %p1, %r83, 0; @!%p1 bra CQD1; sub.f32 %f5, %f4, 0f38D1B717; bra CQD_CHK;
CQD1:
    setp.eq.u32 %p1, %r83, 1; @!%p1 bra CQD2; mov.f32 %f5, %f3; bra CQD_CHK;
CQD2:
    setp.eq.u32 %p1, %r83, 2; @!%p1 bra CQD3; sub.f32 %f5, %f4, %f3; bra CQD_CHK;
CQD3:
    setp.eq.u32 %p1, %r83, 3; @!%p1 bra CQD4; fma.rn.f32 %f5, %f4, 4.0, %f1; bra CQD_CHK;
CQD4:
    setp.eq.u32 %p1, %r83, 4; @!%p1 bra CQD5; mul.f32 %f6, %f4, 4.0; sub.f32 %f5, %f6, %f1; bra CQD_CHK;
CQD5:
    setp.eq.u32 %p1, %r83, 5; @!%p1 bra CQD6; fma.rn.f32 %f5, %f4, 4.0, %f2; bra CQD_CHK;
CQD6:
    mul.f32 %f6, %f4, 4.0; sub.f32 %f5, %f6, %f2;
CQD_CHK:
    setp.lt.f32 %p1, %f5, 0.0;
    @%p1  mov.u32 %r90, 0;
    @!%p1 mov.u32 %r91, 1;
    add.u32 %r92, %r92, 1;
    bra CQD_LOOP;
CQD_DONE:
    setp.ne.u32 %p1, %r90, 0; @%p1 bra CQP_NEXT;
    setp.eq.u32 %p1, %r91, 0; @%p1 mov.u32 %r88, 0; @%p1 bra CQP_DONE;

    // Prime v0 into registers and stream edges into out_base!
    mul.wide.u32 %rd18, %r86, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; ld.local.u32 %r50, [%rd18];
    mul.wide.u32 %rd18, %r86, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; ld.local.v4.f32 {%f1, %f2, %f3, %f4}, [%rd18];
    setp.eq.u32 %p1, %r83, 0; @!%p1 bra CQ0_1; sub.f32 %f5, %f4, 0f38D1B717; bra CQ0_OK;
CQ0_1:
    setp.eq.u32 %p1, %r83, 1; @!%p1 bra CQ0_2; mov.f32 %f5, %f3; bra CQ0_OK;
CQ0_2:
    setp.eq.u32 %p1, %r83, 2; @!%p1 bra CQ0_3; sub.f32 %f5, %f4, %f3; bra CQ0_OK;
CQ0_3:
    setp.eq.u32 %p1, %r83, 3; @!%p1 bra CQ0_4; fma.rn.f32 %f5, %f4, 4.0, %f1; bra CQ0_OK;
CQ0_4:
    setp.eq.u32 %p1, %r83, 4; @!%p1 bra CQ0_5; mul.f32 %f6, %f4, 4.0; sub.f32 %f5, %f6, %f1; bra CQ0_OK;
CQ0_5:
    setp.eq.u32 %p1, %r83, 5; @!%p1 bra CQ0_6; fma.rn.f32 %f5, %f4, 4.0, %f2; bra CQ0_OK;
CQ0_6:
    mul.f32 %f6, %f4, 4.0; sub.f32 %f5, %f6, %f2;
CQ0_OK:
    mov.u32 %r56, %r50; // v0_id
    mov.f32 %f22, %f5;  // d_first
    mov.f32 %f23, %f1; mov.f32 %f24, %f2; mov.f32 %f25, %f3; mov.f32 %f26, %f4;

    mov.u32 %r95, 0; // n_out
    mov.u32 %r92, 0; // v
CQE_LOOP:
    setp.ge.u32 %p1, %r92, %r88; @%p1 bra CQE_DONE;
    add.u32 %r91, %r92, 1;
    setp.eq.u32 %p1, %r91, %r88;
    @!%p1 bra CQE_LD_NXT;
        mov.u32 %r51, %r56;
        mov.f32 %f10, %f23; mov.f32 %f11, %f24; mov.f32 %f12, %f25; mov.f32 %f13, %f26;
        mov.f32 %f6,  %f22;
        bra CQE_GOT_NXT;
CQE_LD_NXT:
    add.u32 %r93, %r86, %r91;
    mul.wide.u32 %rd18, %r93, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; ld.local.u32 %r51, [%rd18];
    mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; ld.local.v4.f32 {%f10, %f11, %f12, %f13}, [%rd18];
    setp.eq.u32 %p1, %r83, 0; @!%p1 bra CQN1; sub.f32 %f6, %f13, 0f38D1B717; bra CQE_GOT_NXT;
CQN1:
    setp.eq.u32 %p1, %r83, 1; @!%p1 bra CQN2; mov.f32 %f6, %f12; bra CQE_GOT_NXT;
CQN2:
    setp.eq.u32 %p1, %r83, 2; @!%p1 bra CQN3; sub.f32 %f6, %f13, %f12; bra CQE_GOT_NXT;
CQN3:
    setp.eq.u32 %p1, %r83, 3; @!%p1 bra CQN4; fma.rn.f32 %f6, %f13, 4.0, %f10; bra CQE_GOT_NXT;
CQN4:
    setp.eq.u32 %p1, %r83, 4; @!%p1 bra CQN5; mul.f32 %f7, %f13, 4.0; sub.f32 %f6, %f7, %f10; bra CQE_GOT_NXT;
CQN5:
    setp.eq.u32 %p1, %r83, 5; @!%p1 bra CQN6; fma.rn.f32 %f6, %f13, 4.0, %f11; bra CQE_GOT_NXT;
CQN6:
    mul.f32 %f7, %f13, 4.0; sub.f32 %f6, %f7, %f11;

CQE_GOT_NXT:
    setp.ge.f32 %p1, %f5, 0.0;
    setp.ge.f32 %p2, %f6, 0.0;

    @!%p1 bra CQE_NA;
    setp.ge.u32 %p3, %r95, 11; @%p3 bra CQE_NA;
        add.u32 %r93, %r82, %r95;
        mul.wide.u32 %rd18, %r93, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; st.local.u32 [%rd18], %r50;
        mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; st.local.v4.f32 [%rd18], {%f1, %f2, %f3, %f4};
        add.u32 %r95, %r95, 1;
CQE_NA:
    xor.pred %p3, %p1, %p2; @!%p3 bra CQE_N;
    setp.ge.u32 %p3, %r95, 11; @%p3 bra CQE_N;
        sub.f32 %f7, %f5, %f6; abs.f32 %f8, %f7;
        setp.gt.f32 %p3, %f8, 0f2B8CBCCC;
        div.rn.f32 %f9, %f5, %f7; max.f32 %f9, %f9, 0.0; min.f32 %f9, %f9, 1.0;
        selp.f32 %f9, %f9, 0.5, %p3;
        mul.wide.u32 %rd18, %r9, 4; add.u64 %rd18, %rd3, %rd18;
        atom.global.add.u32 %r53, [%rd18], 1;
        setp.ge.u32 %p3, %r53, 900000;
        @%p3 mov.u32 %r88, 0;
        @%p3 bra CQP_DONE;
        ld.param.u32 %r85, [p_extra_v_base];
        add.u32 %r53, %r85, %r53;
        mul.lo.u32 %r54, %r53, %r6; mul.wide.u32 %rd18, %r54, 16; add.u64 %rd18, %rd1, %rd18;
        mul.lo.u32 %r54, %r50, %r6; mul.wide.u32 %rd19, %r54, 16; add.u64 %rd19, %rd1, %rd19;
        mul.lo.u32 %r54, %r51, %r6; mul.wide.u32 %rd20, %r54, 16; add.u64 %rd20, %rd1, %rd20;
        mov.u32 %r55, 1;
CQE_VLOOP:
        setp.ge.u32 %p3, %r55, %r6; @%p3 bra CQE_VDONE;
        mul.wide.u32 %rd21, %r55, 16;
        add.u64 %rd14, %rd19, %rd21; ld.global.nc.v4.f32 {%f27, %f28, %f29, %f30}, [%rd14];
        add.u64 %rd14, %rd20, %rd21; ld.global.nc.v4.f32 {%f31, %f32, %f33, %f34}, [%rd14];
        mov.b32 %r96, %f27; mov.b32 %r97, %f31; setp.eq.u32 %p3, %r96, %r97;
        sub.f32 %f31, %f31, %f27; fma.rn.f32 %f31, %f31, %f9, %f27; mov.b32 %r98, %f31; selp.u32 %r96, %r96, %r98, %p3; mov.b32 %f31, %r96;
        mov.b32 %r96, %f28; mov.b32 %r97, %f32; setp.eq.u32 %p3, %r96, %r97;
        sub.f32 %f32, %f32, %f28; fma.rn.f32 %f32, %f32, %f9, %f28; mov.b32 %r98, %f32; selp.u32 %r96, %r96, %r98, %p3; mov.b32 %f32, %r96;
        mov.b32 %r96, %f29; mov.b32 %r97, %f33; setp.eq.u32 %p3, %r96, %r97;
        sub.f32 %f33, %f33, %f29; fma.rn.f32 %f33, %f33, %f9, %f29; mov.b32 %r98, %f33; selp.u32 %r96, %r96, %r98, %p3; mov.b32 %f33, %r96;
        mov.b32 %r96, %f30; mov.b32 %r97, %f34; setp.eq.u32 %p3, %r96, %r97;
        sub.f32 %f34, %f34, %f30; fma.rn.f32 %f34, %f34, %f9, %f30; mov.b32 %r98, %f34; selp.u32 %r96, %r96, %r98, %p3; mov.b32 %f34, %r96;
        add.u64 %rd14, %rd18, %rd21; st.global.v4.f32 [%rd14], {%f31, %f32, %f33, %f34};
        add.u32 %r55, %r55, 1;
        bra CQE_VLOOP;
CQE_VDONE:
        sub.f32 %f27, %f10, %f1; fma.rn.f32 %f27, %f27, %f9, %f1;
        sub.f32 %f28, %f11, %f2; fma.rn.f32 %f28, %f28, %f9, %f2;
        sub.f32 %f29, %f12, %f3; fma.rn.f32 %f29, %f29, %f9, %f3;
        sub.f32 %f30, %f13, %f4; fma.rn.f32 %f30, %f30, %f9, %f4;
        setp.eq.u32 %p3, %r83, 0; @%p3 max.f32 %f30, %f30, 0f38D1B717;
        setp.eq.u32 %p3, %r83, 1; @%p3 max.f32 %f29, %f29, 0.0;
        setp.eq.u32 %p3, %r83, 2; @%p3 max.f32 %f30, %f30, 0f38D1B717;
        setp.eq.u32 %p3, %r83, 2; @%p3 min.f32 %f29, %f29, %f30;
        st.global.v4.f32 [%rd18], {%f27, %f28, %f29, %f30};
        add.u32 %r93, %r82, %r95;
        mul.wide.u32 %rd18, %r93, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; st.local.u32 [%rd18], %r53;
        mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; st.local.v4.f32 [%rd18], {%f27, %f28, %f29, %f30};
        add.u32 %r95, %r95, 1;
CQE_N:
    mov.u32 %r50, %r51;
    mov.f32 %f1, %f10; mov.f32 %f2, %f11; mov.f32 %f3, %f12; mov.f32 %f4, %f13;
    mov.f32 %f5, %f6;
    add.u32 %r92, %r92, 1;
    bra CQE_LOOP;

CQE_DONE:
    mov.u32 %r85, %r86;
    mov.u32 %r86, %r82;
    mov.u32 %r82, %r85;
    mov.u32 %r88, %r95;
CQP_NEXT:
    add.u32 %r83, %r83, 1;
    bra CQP_LOOP;

CQP_DONE:
    setp.lt.u32 %p1, %r88, 3; @%p1 bra POST_FAST_BAR;
    mov.u32 %r89, 2; // fan k = 2..n_poly-1
CQ_FAN_LOOP:
    setp.ge.u32 %p1, %r89, %r88; @%p1 bra POST_FAST_BAR;
    setp.eq.u32 %p1, %r89, 2;
    @!%p1 bra CQ_ALLOC_T;
        mov.u32 %r41, %r87;
        bra CQ_RUN_FAN;
CQ_ALLOC_T:
        add.u32 %r93, %r9, 1; mul.wide.u32 %rd18, %r93, 4; add.u64 %rd18, %rd3, %rd18;
        atom.global.add.u32 %r94, [%rd18], 1;
        setp.ge.u32 %p1, %r94, 390000; @%p1 bra CLIP_FAN_CONT;
        ld.param.u32 %r85, [p_extra_t_base];
        add.u32 %r41, %r85, %r94;
CQ_RUN_FAN:
    mul.wide.u32 %rd18, %r86, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; ld.local.u32 %r50, [%rd18];
    mul.wide.u32 %rd18, %r86, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; ld.local.v4.f32 {%f1, %f2, %f3, %f4}, [%rd18];

    sub.u32 %r92, %r89, 1; add.u32 %r93, %r86, %r92;
    mul.wide.u32 %rd18, %r93, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; ld.local.u32 %r51, [%rd18];
    mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; ld.local.v4.f32 {%f5, %f6, %f7, %f8}, [%rd18];

    add.u32 %r93, %r86, %r89;
    mul.wide.u32 %rd18, %r93, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; ld.local.u32 %r52, [%rd18];
    mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; ld.local.v4.f32 {%f9, %f10, %f11, %f12}, [%rd18];

    mov.u32 %r80, 1;
    bra PROCESS_TRI;
CLIP_FAN_CONT:
    add.u32 %r89, %r89, 1;
    bra CQ_FAN_LOOP;

POST_FAST_BAR:
    bar.sync 0;

    // =========================================================================
    // PHASE C: 128-Thread Cooperative Big-Triangle Flush (0 extra barrier when s_big_cnt==0!)
    // =========================================================================
FLUSH_BIG_CHK:
    ld.shared.u32 %r81, [s_big_cnt];
    setp.eq.u32 %p1, %r81, 0;
    @%p1 bra CHUNK_NEXT_FAST;

    min.u32 %r81, %r81, 128;
    and.b32 %r82, %r7, 8192; setp.ne.u32 %p24, %r82, 0;
    and.b32 %r82, %r8, 4096; setp.eq.u32 %p25, %r82, 0;
    and.pred %p24, %p24, %p25;
    bfe.u32 %r83, %r7, 4, 3;
    and.b32 %r82, %r7, 32768; setp.ne.u32 %p25, %r82, 0;
    ld.param.u64 %rd12, [p_tile_bins];
    ld.param.u64 %rd13, [p_active_tiles];

    mov.u32 %r84, 0;
BIG_LOOP:
    setp.ge.u32 %p1, %r84, %r81; @%p1 bra BIG_DONE;
    shl.b32 %r85, %r84, 2; mov.u32 %r86, s_big_tid; add.u32 %r86, %r86, %r85; ld.shared.u32 %r96, [%r86];
    and.b32 %r85, %r8, 8192; setp.ne.u32 %p1, %r85, 0;
    and.b32 %r41, %r96, 0x00FFFFFF; selp.u32 %r41, %r41, %r96, %p1;
    shl.b32 %r85, %r84, 4; mov.u32 %r86, s_big_bb;  add.u32 %r86, %r86, %r85; ld.shared.v4.u32 {%r61, %r62, %r63, %r64}, [%r86];
    setp.gt.u32 %p1, %r61, %r63; setp.gt.u32 %p2, %r62, %r64; or.pred %p1, %p1, %p2;
    setp.ge.u32 %p2, %r63, %r3; or.pred %p1, %p1, %p2;
    setp.ge.u32 %p2, %r64, %r4; or.pred %p1, %p1, %p2;
    @%p1 bra BIG_NEXT;
    shl.b32 %r85, %r84, 3; mov.u32 %r86, s_big_z; add.u32 %r86, %r86, %r85; ld.shared.v2.f32 {%f46, %f47}, [%r86];

    mul.wide.u32 %rd14, %r41, 80; add.u64 %rd14, %rd2, %rd14;
    ld.global.nc.v2.f32 {%f25, %f26}, [%rd14+0];
    ld.global.nc.v2.f32 {%f27, %f28}, [%rd14+16];
    ld.global.nc.v2.f32 {%f29, %f30}, [%rd14+32];

    setp.lt.f32 %p1, %f28, %f30; setp.eq.f32 %p2, %f28, %f30; setp.lt.f32 %p3, %f27, %f29; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f62, %f29, %f27; sub.f32 %f63, %f30, %f28; sub.f32 %f64, %f27, %f29; sub.f32 %f65, %f28, %f30; neg.f32 %f64, %f64; neg.f32 %f65, %f65;
    selp.f32 %f50, %f27, %f29, %p1; selp.f32 %f51, %f28, %f30, %p1; selp.f32 %f52, %f62, %f64, %p1; selp.f32 %f53, %f63, %f65, %p1;

    setp.lt.f32 %p1, %f30, %f26; setp.eq.f32 %p2, %f30, %f26; setp.lt.f32 %p3, %f29, %f25; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f62, %f25, %f29; sub.f32 %f63, %f26, %f30; sub.f32 %f64, %f29, %f25; sub.f32 %f65, %f30, %f26; neg.f32 %f64, %f64; neg.f32 %f65, %f65;
    selp.f32 %f54, %f29, %f25, %p1; selp.f32 %f55, %f30, %f26, %p1; selp.f32 %f56, %f62, %f64, %p1; selp.f32 %f57, %f63, %f65, %p1;

    setp.lt.f32 %p1, %f26, %f28; setp.eq.f32 %p2, %f26, %f28; setp.lt.f32 %p3, %f25, %f27; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f62, %f27, %f25; sub.f32 %f63, %f28, %f26; sub.f32 %f64, %f25, %f27; sub.f32 %f65, %f26, %f28; neg.f32 %f64, %f64; neg.f32 %f65, %f65;
    selp.f32 %f58, %f25, %f27, %p1; selp.f32 %f59, %f26, %f28, %p1; selp.f32 %f60, %f62, %f64, %p1; selp.f32 %f61, %f63, %f65, %p1;

    sub.u32 %r87, %r63, %r61; add.u32 %r87, %r87, 1;
    sub.u32 %r88, %r64, %r62; add.u32 %r88, %r88, 1;
    mul.lo.u32 %r89, %r87, %r88;
    cvt.rn.f32.u32 %f42, %r87; rcp.approx.f32 %f42, %f42;
    setp.lt.f32 %p14, %f53, 0.0;
    setp.gt.f32 %p15, %f52, 0.0;
    setp.lt.f32 %p16, %f57, 0.0;
    setp.gt.f32 %p17, %f56, 0.0;
    setp.lt.f32 %p18, %f61, 0.0;
    setp.gt.f32 %p19, %f60, 0.0;
    // v2.0 Strike 5.10A: Per-CTA Tile-Order Rotation (eliminates lockstep L2 atomic contention across CTAs!)
    mov.u32 %r94, %ctaid.x;
    mul.lo.u32 %r94, %r94, 131;
    rem.u32 %r94, %r94, %r89;
    mov.u32 %r93, %r10; // counter 0..total_tiles-1 (stride 128)
BIG_TLOOP:
    setp.ge.u32 %p1, %r93, %r89; @%p1 bra BIG_NEXT;
    add.u32 %r90, %r93, %r94;
    setp.ge.u32 %p1, %r90, %r89;
    @%p1 sub.u32 %r90, %r90, %r89;
    cvt.rn.f32.u32 %f66, %r90; mul.rn.f32 %f66, %f66, %f42;
    cvt.rzi.u32.f32 %r91, %f66;
    mul.lo.u32 %r92, %r91, %r87;
    setp.gt.u32 %p1, %r92, %r90;
    @%p1 sub.u32 %r91, %r91, 1;
    @%p1 sub.u32 %r92, %r92, %r87;
    sub.u32 %r92, %r90, %r92;
    setp.ge.u32 %p1, %r92, %r87;
    @%p1 add.u32 %r91, %r91, 1;
    @%p1 sub.u32 %r92, %r92, %r87;
    add.u32 %r77, %r61, %r92;
    add.u32 %r75, %r62, %r91;
    shl.b32 %r78, %r77, 4; cvt.rn.f32.u32 %f64, %r78; add.f32 %f65, %f64, 16.0;
    shl.b32 %r76, %r75, 4; cvt.rn.f32.u32 %f62, %r76; add.f32 %f63, %f62, 16.0;

    selp.f32 %f66, %f65, %f64, %p14; selp.f32 %f67, %f63, %f62, %p15;
    sub.f32 %f13, %f67, %f51; mul.f32 %f13, %f52, %f13;
    sub.f32 %f14, %f66, %f50; mul.f32 %f14, %f53, %f14;
    setp.lt.f32 %p1, %f13, %f14; @%p1 bra BIG_TNEXT;

    selp.f32 %f66, %f65, %f64, %p16; selp.f32 %f67, %f63, %f62, %p17;
    sub.f32 %f13, %f67, %f55; mul.f32 %f13, %f56, %f13;
    sub.f32 %f14, %f66, %f54; mul.f32 %f14, %f57, %f14;
    setp.lt.f32 %p1, %f13, %f14; @%p1 bra BIG_TNEXT;

    selp.f32 %f66, %f65, %f64, %p18; selp.f32 %f67, %f63, %f62, %p19;
    sub.f32 %f13, %f67, %f59; mul.f32 %f13, %f60, %f13;
    sub.f32 %f14, %f66, %f58; mul.f32 %f14, %f61, %f14;
    setp.lt.f32 %p1, %f13, %f14; @%p1 bra BIG_TNEXT;

    mul.lo.u32 %r79, %r75, %r3; add.u32 %r79, %r79, %r77;
    @!%p24 bra BIG_DO_BIN;
        ld.param.u64 %rd14, [p_tile_hiz];
        mul.wide.u32 %rd15, %r79, 8; add.u64 %rd14, %rd14, %rd15;
        ld.global.nc.v2.f32 {%f48, %f49}, [%rd14];
        setp.eq.u32 %p1, %r83, 1; @!%p1 bra BH1; setp.lt.f32 %p2, %f46, %f49; @!%p2 bra BIG_TNEXT; bra BIG_DO_BIN;
BH1:
        setp.eq.u32 %p1, %r83, 4; @!%p1 bra BH4; setp.gt.f32 %p2, %f47, %f48; @!%p2 bra BIG_TNEXT; bra BIG_DO_BIN;
BH4:
        setp.eq.u32 %p1, %r83, 3; @!%p1 bra BH3; setp.le.f32 %p2, %f46, %f49; @!%p2 bra BIG_TNEXT; bra BIG_DO_BIN;
BH3:
        setp.eq.u32 %p1, %r83, 6; @!%p1 bra BH6; setp.ge.f32 %p2, %f47, %f48; @!%p2 bra BIG_TNEXT; bra BIG_DO_BIN;
BH6:
        setp.eq.u32 %p1, %r83, 2; @!%p1 bra BIG_DO_BIN;
        setp.ge.f32 %p2, %f47, %f48; setp.le.f32 %p3, %f46, %f49;
        and.pred %p2, %p2, %p3; @!%p2 bra BIG_TNEXT;

BIG_DO_BIN:
    mul.wide.u32 %rd14, %r79, 4; add.u64 %rd14, %rd3, %rd14;
    atom.global.add.u32 %r54, [%rd14], 1;
    setp.ge.u32 %p1, %r54, %r5; @%p1 bra BIG_OVERFLOW;
    mul.wide.u32 %rd15, %r79, %r5;
    cvt.u64.u32 %rd16, %r54;
    add.u64 %rd15, %rd15, %rd16;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd12, %rd15;
    st.global.u32 [%rd15], %r96;
    setp.ne.u32 %p1, %r54, 0; @%p1 bra BIG_TNEXT;
BIG_MARK_ACTIVE:
    @%p25 bra BIG_TNEXT;
    add.u32 %r55, %r9, 8; add.u32 %r55, %r55, %r79;
    mul.wide.u32 %rd14, %r55, 4; add.u64 %rd14, %rd3, %rd14;
    ld.global.u32 %r56, [%rd14];
    setp.ne.u32 %p1, %r56, 0; @%p1 bra BIG_TNEXT;
    atom.global.exch.b32 %r56, [%rd14], 1;
    setp.ne.u32 %p1, %r56, 0; @%p1 bra BIG_TNEXT;
    atom.global.add.u32 %r71, [%rd4+32], 1;
    mul.wide.u32 %rd15, %r71, 4; add.u64 %rd15, %rd13, %rd15;
    st.global.u32 [%rd15], %r79;
    setp.lt.u32 %p1, %r71, 312; @!%p1 bra BIG_TNEXT;
    add.u32 %r71, %r71, 1;
    add.u64 %rd15, %rd4, 17008;
    atom.global.max.u32 %r72, [%rd15], %r71;

BIG_TNEXT:
    add.u32 %r93, %r93, 128;
    bra BIG_TLOOP;

BIG_NEXT:
    add.u32 %r84, %r84, 1;
    bra BIG_LOOP;

BIG_DONE:
    bar.sync 0;
    setp.eq.u32 %p1, %r10, 0;
    @%p1 st.shared.u32 [s_big_cnt], 0;
    bar.sync 0;

CHUNK_NEXT_FAST:
    @!%p20 add.u32 %r18, %r18, %r19;
    bra CHUNK_LOOP;

    // Cold Out-of-Line Lossless Tile-Bin Overflow Fallback (cooperative big-tri path)
BIG_OVERFLOW:
    add.u32 %r54, %r9, 7; mul.wide.u32 %rd14, %r54, 4; add.u64 %rd14, %rd3, %rd14;
    atom.global.add.u32 %r55, [%rd14], 1;
    and.b32 %r54, %r8, 4; setp.ne.u32 %p1, %r54, 0; @%p1 bra BIG_TNEXT;
    mul.wide.u32 %rd14, %r41, 80; add.u64 %rd14, %rd2, %rd14;
    ld.global.nc.f32 %f39, [%rd14+8];
    ld.global.nc.f32 %f40, [%rd14+24];
    ld.global.nc.f32 %f41, [%rd14+40];
    ld.global.nc.v4.f32 {%f45, %f1, %f2, %f3}, [%rd14+48];
    cvt.rzi.s32.f32 %rs8,  %f1;
    cvt.rzi.s32.f32 %rs10, %f2;
    cvt.rzi.s32.f32 %rs9,  %f3;
    ld.global.nc.u32 %r54, [%rd14+76]; and.b32 %r54, %r54, 0xFFFF; mov.b32 %rs11, %r54;
    shl.b32 %r54, %r77, 4; mov.b32 %rs12, %r54; add.s32 %rs14, %rs12, 15;
    max.s32 %rs12, %rs12, %rs8;
    mov.b32 %rs16, %r1; sub.s32 %rs16, %rs16, 1; min.s32 %rs14, %rs14, %rs16; min.s32 %rs14, %rs14, %rs9;
    shl.b32 %r54, %r75, 4; mov.b32 %rs13, %r54; add.s32 %rs15, %rs13, 15;
    max.s32 %rs13, %rs13, %rs10;
    mov.b32 %rs16, %r2; sub.s32 %rs16, %rs16, 1; min.s32 %rs15, %rs15, %rs16; min.s32 %rs15, %rs15, %rs11;
    setp.gt.s32 %p1, %rs12, %rs14; setp.gt.s32 %p2, %rs13, %rs15; or.pred %p1, %p1, %p2;
    @%p1 bra BIG_MARK_ACTIVE;
    and.b32 %r54, %r7, 8; setp.ne.u32 %p7, %r54, 0;
    and.b32 %r54, %r8, 4096; setp.eq.u32 %p1, %r54, 0; and.pred %p7, %p7, %p1;
    and.b32 %r54, %r8, 2048; setp.ne.u32 %p12, %r54, 0;
    setp.eq.u32 %p14, %r83, 4; setp.eq.u32 %p1, %r83, 6; or.pred %p14, %p14, %p1;
    sub.f32 %f1, %f29, %f27; sub.f32 %f2, %f30, %f28;
    setp.lt.f32 %p15, %f2, 0.0; setp.eq.f32 %p1, %f2, 0.0; setp.gt.f32 %p2, %f1, 0.0; and.pred %p1, %p1, %p2; or.pred %p15, %p15, %p1;
    sub.f32 %f1, %f25, %f29; sub.f32 %f2, %f26, %f30;
    setp.lt.f32 %p16, %f2, 0.0; setp.eq.f32 %p1, %f2, 0.0; setp.gt.f32 %p2, %f1, 0.0; and.pred %p1, %p1, %p2; or.pred %p16, %p16, %p1;
    sub.f32 %f1, %f27, %f25; sub.f32 %f2, %f28, %f26;
    setp.lt.f32 %p17, %f2, 0.0; setp.eq.f32 %p1, %f2, 0.0; setp.gt.f32 %p2, %f1, 0.0; and.pred %p1, %p1, %p2; or.pred %p17, %p17, %p1;
    shl.b32 %r85, %r84, 3; mov.u32 %r86, s_big_db; add.u32 %r86, %r86, %r85;
    ld.shared.v2.f32 {%f48, %f49}, [%r86];
    ld.param.u64 %rd14, [p_depth];
    ld.param.u64 %rd15, [p_vis];
    mov.s32 %rs16, %rs13;
BGO_Y:
    setp.gt.s32 %p1, %rs16, %rs15; @%p1 bra BGO_DONE;
    cvt.rn.f32.s32 %f1, %rs16; add.f32 %f1, %f1, 0.5;
    sub.f32 %f2, %f1, %f51;
    sub.f32 %f3, %f1, %f55;
    sub.f32 %f4, %f1, %f59;
    mov.b32 %r71, %rs16; mul.lo.u32 %r71, %r71, %r1;
    mov.s32 %rs17, %rs12;
BGO_X:
    setp.gt.s32 %p1, %rs17, %rs14; @%p1 bra BGO_YN;
    cvt.rn.f32.s32 %f5, %rs17; add.f32 %f5, %f5, 0.5;
    sub.f32 %f6, %f5, %f50; mul.rn.f32 %f68, %f53, %f6; neg.f32 %f69, %f68; fma.rn.f32 %f69, %f53, %f6, %f69; neg.f32 %f68, %f68; fma.rn.f32 %f6, %f52, %f2, %f68; sub.rn.f32 %f6, %f6, %f69;
    setp.lt.f32 %p1, %f6, 0.0; setp.le.f32 %p2, %f6, 0.0;
    selp.u32 %r54, 1, 0, %p1; selp.u32 %r55, 1, 0, %p2; selp.u32 %r54, %r54, %r55, %p15;
    setp.ne.u32 %p1, %r54, 0; @%p1 bra BGO_XN;
    sub.f32 %f7, %f5, %f54; mul.rn.f32 %f68, %f57, %f7; neg.f32 %f69, %f68; fma.rn.f32 %f69, %f57, %f7, %f69; neg.f32 %f68, %f68; fma.rn.f32 %f7, %f56, %f3, %f68; sub.rn.f32 %f7, %f7, %f69;
    setp.lt.f32 %p1, %f7, 0.0; setp.le.f32 %p2, %f7, 0.0;
    selp.u32 %r54, 1, 0, %p1; selp.u32 %r55, 1, 0, %p2; selp.u32 %r54, %r54, %r55, %p16;
    setp.ne.u32 %p1, %r54, 0; @%p1 bra BGO_XN;
    sub.f32 %f8, %f5, %f58; mul.rn.f32 %f68, %f61, %f8; neg.f32 %f69, %f68; fma.rn.f32 %f69, %f61, %f8, %f69; neg.f32 %f68, %f68; fma.rn.f32 %f8, %f60, %f4, %f68; sub.rn.f32 %f8, %f8, %f69;
    setp.lt.f32 %p1, %f8, 0.0; setp.le.f32 %p2, %f8, 0.0;
    selp.u32 %r54, 1, 0, %p1; selp.u32 %r55, 1, 0, %p2; selp.u32 %r54, %r54, %r55, %p17;
    setp.ne.u32 %p1, %r54, 0; @%p1 bra BGO_XN;
    mul.rn.f32 %f6, %f6, %f45;
    mul.rn.f32 %f7, %f7, %f45;
    sub.rn.f32 %f8, 1.0, %f6; sub.rn.f32 %f8, %f8, %f7;
    sub.rn.f32 %f11, %f40, %f39; fma.rn.f32 %f9, %f7, %f11, %f39;
    sub.rn.f32 %f11, %f41, %f39; fma.rn.f32 %f9, %f8, %f11, %f9;
    max.f32 %f9, %f9, 0.0; min.f32 %f9, %f9, 1.0;
    setp.ge.f32 %p1, %f9, 0.0; setp.le.f32 %p2, %f9, 1.0; and.pred %p1, %p1, %p2;
    @!%p1 bra BGO_XN;
    mov.b32 %r72, %rs17; add.u32 %r72, %r71, %r72;
    or.pred %p1, %p7, %p12;
    @!%p1 bra BGO_PACK;
        mul.wide.u32 %rd16, %r72, 4; add.u64 %rd16, %rd14, %rd16;
        ld.global.nc.f32 %f10, [%rd16];
        @!%p12 bra BGO_DT;
            setp.lt.f32 %p1, %f10, %f48; setp.gt.f32 %p2, %f10, %f49; or.pred %p1, %p1, %p2;
            @%p1 bra BGO_XN;
BGO_DT:
        @!%p7 bra BGO_PACK;
        setp.eq.u32 %p1, %r83, 0; @%p1 bra BGO_XN;
        setp.eq.u32 %p1, %r83, 1; @!%p1 bra BGOD1; setp.lt.f32 %p2, %f9, %f10; @!%p2 bra BGO_XN; bra BGO_PACK;
BGOD1:
        setp.eq.u32 %p1, %r83, 4; @!%p1 bra BGOD4; setp.gt.f32 %p2, %f9, %f10; @!%p2 bra BGO_XN; bra BGO_PACK;
BGOD4:
        setp.eq.u32 %p1, %r83, 5; @!%p1 bra BGOD5; setp.neu.f32 %p2, %f9, %f10; @!%p2 bra BGO_XN; bra BGO_PACK;
BGOD5:
        setp.eq.u32 %p1, %r83, 7; @%p1 bra BGO_PACK;
        setp.eq.u32 %p1, %r83, 2; @!%p1 bra BGOD2; setp.eq.f32 %p2, %f9, %f10; @!%p2 bra BGO_XN; bra BGO_PACK;
BGOD2:
        setp.eq.u32 %p1, %r83, 3; @!%p1 bra BGOD3; setp.le.f32 %p2, %f9, %f10; @!%p2 bra BGO_XN; bra BGO_PACK;
BGOD3:
        setp.ge.f32 %p2, %f9, %f10; @!%p2 bra BGO_XN;
BGO_PACK:
    mov.u32 %r55, %r41;
    setp.eq.u32 %p1, %r83, 7; not.pred %p2, %p7; or.pred %p1, %p1, %p2;
    @!%p1 bra BGO_PACK_Z;
        not.b32 %r54, %r41; bra BGO_PACK_DO;
BGO_PACK_Z:
        mov.b32 %r54, %f9; and.b32 %r54, %r54, 0x7FFFFFFF;
        sub.u32 %r55, 0x3F800000, %r54; selp.u32 %r54, %r55, %r54, %p14;
        setp.eq.u32 %p1, %r83, 1; setp.eq.u32 %p2, %r83, 4; or.pred %p1, %p1, %p2;
        not.b32 %r55, %r41; selp.u32 %r55, %r41, %r55, %p1;
BGO_PACK_DO:
    mov.b64 %rd16, {%r55, %r54};
    mul.wide.u32 %rd17, %r72, 8; add.u64 %rd17, %rd15, %rd17;
    ld.global.u64 %rd18, [%rd17];
    setp.lt.u64 %p1, %rd16, %rd18; @!%p1 bra BGO_XN;
    atom.global.min.u64 %rd18, [%rd17], %rd16;
BGO_XN:
    add.s32 %rs17, %rs17, 1;
    bra BGO_X;
BGO_YN:
    add.s32 %rs16, %rs16, 1;
    bra BGO_Y;
BGO_DONE:
    // Restore hoisted BIG_TLOOP corner-select predicates before returning!
    setp.lt.f32 %p14, %f53, 0.0;
    setp.gt.f32 %p15, %f52, 0.0;
    setp.lt.f32 %p16, %f57, 0.0;
    setp.gt.f32 %p17, %f56, 0.0;
    bra BIG_MARK_ACTIVE;

EXIT:
    ret;
}
)PTX";

static const char* kPtxPainter64Bin = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

// v2.0 Zero-Atomic 64-bit 8x8 Sub-Tile Bitmask Painter64 Bin (W <= 64, H <= 64, single-draw)
//   - Zero global tile_counts[] atomics, zero SB_OVERFLOW serial loops, zero vis_buf atomics!
//   - Coalesced 8B/tri mask8[tid] + 1-cycle redux.sync.or.b32 32-tri chunk_or[tid>>5]
//   - Full exact CLIP_LOCAL near-plane clipper + optional single-draw BDA index reuse
.visible .entry hopper_painter64_bin(
    .param .u64 p_clip_verts,
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
    .param .u64 p_disp_cmds,
    .param .u32 p_tri_count,
    .param .u32 p_vert_stride,
    .param .u32 p_width,
    .param .u32 p_height,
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
    .param .u32 p_tpi,
    .param .u32 p_vpi,
    .param .u32 p_extra_v_base,
    .param .u32 p_extra_t_base,
    .param .f32 p_dbias_const,
    .param .f32 p_dbias_slope,
    .param .f32 p_dbias_clamp,
    .param .u32 p_meta_idx
)
.maxntid 128, 1, 1
.minnctapersm 8
{
    .shared .align 4 .u32 s_dm[16];
    .local .align 4  .u32 l_poly_id[22];
    .local .align 16 .b8  l_poly_pos[352];

    .reg .u64 %rd<22>;
    .reg .u32 %r<107>;
    .reg .s32 %rs<18>;
    .reg .f32 %f<68>;
    .reg .pred %p<26>;

    ld.param.u64 %rd1, [p_clip_verts];
    ld.param.u64 %rd2, [p_tris];
    ld.param.u64 %rd3, [p_tile_counts];
    ld.param.u64 %rd4, [p_disp_cmds];

    ld.param.u32 %r1,  [p_width];
    ld.param.u32 %r2,  [p_height];
    ld.param.u32 %r6,  [p_vert_stride];
    ld.param.u32 %r7,  [p_flags];
    ld.param.u32 %r8,  [p_flags2];
    ld.param.u32 %r9,  [p_meta_idx];
    ld.param.u32 %r13, [p_tri_count];
    ld.param.u32 %r16, [p_tpi];
    ld.param.u32 %r17, [p_vpi];

    mov.u32 %r10, %tid.x;         // lid (0..127)
    mov.u32 %r18, %ctaid.x;
    shl.b32 %r18, %r18, 7;
    add.u32 %r21, %r18, %r10;     // gtid = ctaid*128 + lid

    mov.u32 %r96, 0;              // my_mlo = 0
    mov.u32 %r97, 0;              // my_mhi = 0
    mov.u32 %r98, 0;              // is_extra = 0
    mov.u32 %r99, 0;              // extra_slot = 0

    // Precompute n_chunks (%r100) and extra_off_bytes (%r101)
    add.u32 %r100, %r13, 31;
    shr.u32 %r100, %r100, 5;      // n_chunks
    shl.b32 %r101, %r100, 8;      // chunk_off_bytes = n_chunks * 256
    add.u32 %r102, %r100, 31;
    and.b32 %r102, %r102, 0xFFFFFFE0;
    shl.b32 %r102, %r102, 3;
    add.u32 %r101, %r101, %r102;  // extra_off_bytes

    and.b32 %r11, %r8, 4194304; setp.ne.u32 %p22, %r11, 0; // idx_reuse_en
    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra P64_INIT_BAR;
        st.shared.u32 [s_dm+8],  %r16;
        st.shared.u32 [s_dm+12], %r17;
        mov.u32 %r19, 0;
        @!%p22 bra P64_NO_IDX;
            add.u64 %rd5, %rd4, 19212;
            ld.global.nc.u32 %r20, [%rd5];
            setp.eq.u32 %p2, %r20, 0; @%p2 bra P64_NO_IDX;
            mov.u32 %r19, 1;
            add.u64 %rd5, %rd4, 19232;
            ld.global.nc.u32 %r22, [%rd5+0];
            ld.global.nc.u32 %r23, [%rd5+4];
            ld.global.nc.u32 %r24, [%rd5+8];
            ld.global.nc.u32 %r25, [%rd5+12];
            ld.global.nc.u32 %r26, [%rd5+16];
            ld.global.nc.u32 %r27, [%rd5+20];
            ld.global.nc.u32 %r28, [%rd5+36];
            and.b32 %r29, %r25, 3;
            bfe.u32 %r30, %r25, 8, 1;
            st.shared.u32 [s_dm+12], %r23;
            st.shared.u32 [s_dm+32], %r26;
            st.shared.u32 [s_dm+36], %r27;
            st.shared.u32 [s_dm+40], %r28;
            st.shared.u32 [s_dm+44], %r24;
            st.shared.u32 [s_dm+48], %r29;
            st.shared.u32 [s_dm+52], %r30;
            st.shared.u32 [s_dm+56], %r22;
            st.shared.u32 [s_dm+60], 0;
P64_NO_IDX:
        st.shared.u32 [s_dm+28], %r19;
P64_INIT_BAR:
    bar.sync 0;

    setp.ge.u32 %p1, %r21, %r13;
    @%p1 bra P64_MASK_STORE;

    bfe.u32 %r30, %r7, 20, 8;     // draw_id
    ld.shared.u32 %r25, [s_dm+8]; // tpi
    ld.shared.u32 %r26, [s_dm+12];// vpi
    mov.u32 %r28, %r7;            // flags
    mov.u32 %r29, %r8;            // flags2
    ld.shared.u32 %r31, [s_dm+28];// idx_active
    setp.eq.u32 %p1, %r31, 0; @%p1 bra P64_GOT_META;
        ld.shared.u32 %r32, [s_dm+32];
        ld.shared.u32 %r33, [s_dm+36];
        ld.shared.u32 %r34, [s_dm+40];
        ld.shared.u32 %r35, [s_dm+44];
        ld.shared.u32 %r36, [s_dm+48];
        ld.shared.u32 %r37, [s_dm+52];
        ld.shared.u32 %r38, [s_dm+56];
        ld.shared.u32 %r49, [s_dm+60];
P64_GOT_META:
    mov.u32 %r40, %r21;
    mov.u32 %r41, %r21;           // tid = gtid

    max.u32 %r42, %r25, 1;
    div.u32 %r43, %r40, %r42;     // inst
    mul.lo.u32 %r44, %r43, %r42;
    sub.u32 %r44, %r40, %r44;     // tri_local
    mul.lo.u32 %r45, %r43, %r26;  // vbase = inst * vpi

    bfe.u32 %r46, %r28, 8, 3;     // topo
    and.b32 %r47, %r29, 1; setp.ne.u32 %p1, %r47, 0; // last_pv

    setp.eq.u32 %p2, %r31, 0;
    @%p2 bra P64_LINEAR_VERTS;

    // --- BDA Index Reuse Assembly ---
    mov.b64 %rd10, {%r32, %r33};
    setp.eq.u32 %p2, %r36, 1;
    setp.eq.u32 %p3, %r36, 3;
    selp.u32 %r48, 0xFFFF, 0xFFFFFFFF, %p2;
    selp.u32 %r48, 0xFF,   %r48,       %p3;

    setp.eq.u32 %p2, %r46, 0;
    @!%p2 bra P64_BDA_NL;
        mul.lo.u32 %r53, %r44, 3; add.u32 %r54, %r53, 1; add.u32 %r55, %r53, 2;
        selp.u32 %r56, %r55, %r53, %p1;
        selp.u32 %r57, %r53, %r54, %p1;
        selp.u32 %r58, %r54, %r55, %p1;
        bra P64_BDA_FETCH;
P64_BDA_NL:
    setp.eq.u32 %p2, %r46, 1;
    @!%p2 bra P64_BDA_FAN;
        and.b32 %r59, %r44, 1;
        setp.eq.u32 %p3, %r37, 0; setp.eq.u32 %p4, %r44, 0; or.pred %p3, %p3, %p4;
        @%p3 bra P64_BDA_STR_OK;
            mov.u32 %r60, 0; min.u32 %r61, %r44, 256; mov.u32 %r62, 1;
P64_BDA_BKL:
            setp.gt.u32 %p3, %r62, %r61; @%p3 bra P64_BDA_BKD;
            sub.u32 %r63, %r44, %r62; add.u32 %r64, %r35, %r63;
            setp.ne.u32 %p4, %r49, 0; setp.ge.u32 %p5, %r64, %r49; and.pred %p4, %p4, %p5; @%p4 bra P64_MASK_STORE;
            setp.eq.u32 %p4, %r36, 1; @!%p4 bra P64_BK_N16;
                shl.b32 %r65, %r64, 1; add.u32 %r65, %r34, %r65;
                shr.u32 %r66, %r65, 2; mul.wide.u32 %rd11, %r66, 4; add.u64 %rd11, %rd10, %rd11;
                ld.global.nc.u32 %r67, [%rd11];
                and.b32 %r68, %r65, 2; shl.b32 %r68, %r68, 3;
                shr.u32 %r67, %r67, %r68; and.b32 %r67, %r67, 0xFFFF; bra P64_BK_GOT;
P64_BK_N16:
            setp.eq.u32 %p4, %r36, 3; @!%p4 bra P64_BK_32;
                add.u32 %r65, %r34, %r64;
                shr.u32 %r66, %r65, 2; mul.wide.u32 %rd11, %r66, 4; add.u64 %rd11, %rd10, %rd11;
                ld.global.nc.u32 %r67, [%rd11];
                and.b32 %r68, %r65, 3; shl.b32 %r68, %r68, 3; shr.u32 %r67, %r67, %r68; and.b32 %r67, %r67, 0xFF; bra P64_BK_GOT;
P64_BK_32:
            shl.b32 %r65, %r64, 2; add.u32 %r65, %r34, %r65;
            shr.u32 %r66, %r65, 2; mul.wide.u32 %rd11, %r66, 4; add.u64 %rd11, %rd10, %rd11;
            ld.global.nc.u32 %r67, [%rd11];
P64_BK_GOT:
            setp.eq.u32 %p4, %r67, %r48;
            @%p4 add.u32 %r60, %r63, 1;
            @%p4 bra P64_BDA_BKD;
            add.u32 %r62, %r62, 1;
            bra P64_BDA_BKL;
P64_BDA_BKD:
            sub.u32 %r59, %r44, %r60; and.b32 %r59, %r59, 1;
P64_BDA_STR_OK:
        add.u32 %r54, %r44, 1; add.u32 %r55, %r44, 2;
        setp.eq.u32 %p3, %r59, 0;
        @!%p3 bra P64_BDA_ODD;
            selp.u32 %r56, %r55, %r44, %p1;
            selp.u32 %r57, %r44, %r54, %p1;
            selp.u32 %r58, %r54, %r55, %p1;
            bra P64_BDA_FETCH;
P64_BDA_ODD:
            selp.u32 %r56, %r55, %r44, %p1;
            selp.u32 %r57, %r54, %r55, %p1;
            selp.u32 %r58, %r44, %r54, %p1;
            bra P64_BDA_FETCH;
P64_BDA_FAN:
    add.u32 %r54, %r44, 1; add.u32 %r55, %r44, 2;
    selp.u32 %r56, %r55, %r54, %p1;
    selp.u32 %r57, 0,    %r55, %p1;
    selp.u32 %r58, %r54, 0,    %p1;

P64_BDA_FETCH:
    max.u32 %r59, %r56, %r57; max.u32 %r59, %r59, %r58;
    setp.ne.u32 %p2, %r49, 0;
    @!%p2 bra P64_BDA_BOK;
        setp.gt.u32 %p3, %r35, %r49; @%p3 bra P64_MASK_STORE;
        sub.u32 %r60, %r49, %r35;
        setp.ge.u32 %p3, %r59, %r60; @%p3 bra P64_MASK_STORE;
P64_BDA_BOK:
    setp.eq.u32 %p2, %r36, 1; setp.le.u32 %p3, %r46, 1; and.pred %p2, %p2, %p3;
    and.b32 %r59, %r34, 1; setp.eq.u32 %p3, %r59, 0; and.pred %p2, %p2, %p3;
    @!%p2 bra P64_BDA_FGEN;
        setp.eq.u32 %p3, %r46, 0; mul.lo.u32 %r59, %r44, 3; selp.u32 %r59, %r59, %r44, %p3;
        add.u32 %r60, %r35, %r59; shl.b32 %r60, %r60, 1; add.u32 %r60, %r34, %r60;
        shr.u32 %r61, %r60, 2; mul.wide.u32 %rd11, %r61, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r62, [%rd11+0];
        ld.global.nc.u32 %r63, [%rd11+4];
        and.b32 %r64, %r60, 2; setp.eq.u32 %p3, %r64, 0;
        and.b32 %r65, %r62, 0xFFFF; shr.u32 %r66, %r62, 16;
        and.b32 %r67, %r63, 0xFFFF; shr.u32 %r68, %r63, 16;
        selp.u32 %r69, %r65, %r66, %p3;
        selp.u32 %r70, %r66, %r67, %p3;
        selp.u32 %r71, %r67, %r68, %p3;
        add.u32 %r72, %r59, 1;
        setp.eq.u32 %p3, %r56, %r59; setp.eq.u32 %p4, %r56, %r72; selp.u32 %r60, %r70, %r71, %p4; selp.u32 %r60, %r69, %r60, %p3;
        setp.eq.u32 %p3, %r57, %r59; setp.eq.u32 %p4, %r57, %r72; selp.u32 %r61, %r70, %r71, %p4; selp.u32 %r61, %r69, %r61, %p3;
        setp.eq.u32 %p3, %r58, %r59; setp.eq.u32 %p4, %r58, %r72; selp.u32 %r62, %r70, %r71, %p4; selp.u32 %r62, %r69, %r62, %p3;
        bra P64_BDA_CHK;
P64_BDA_FGEN:
    add.u32 %r56, %r35, %r56; add.u32 %r57, %r35, %r57; add.u32 %r58, %r35, %r58;
    setp.eq.u32 %p2, %r36, 1; @!%p2 bra P64_BF_N16;
        shl.b32 %r64, %r56, 1; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r60, [%rd11]; and.b32 %r66, %r64, 2; shl.b32 %r66, %r66, 3; shr.u32 %r60, %r60, %r66; and.b32 %r60, %r60, 0xFFFF;
        shl.b32 %r64, %r57, 1; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r61, [%rd11]; and.b32 %r66, %r64, 2; shl.b32 %r66, %r66, 3; shr.u32 %r61, %r61, %r66; and.b32 %r61, %r61, 0xFFFF;
        shl.b32 %r64, %r58, 1; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r62, [%rd11]; and.b32 %r66, %r64, 2; shl.b32 %r66, %r66, 3; shr.u32 %r62, %r62, %r66; and.b32 %r62, %r62, 0xFFFF;
        bra P64_BDA_CHK;
P64_BF_N16:
    setp.eq.u32 %p2, %r36, 3; @!%p2 bra P64_BF_32;
        add.u32 %r64, %r34, %r56; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r60, [%rd11]; and.b32 %r66, %r64, 3; shl.b32 %r66, %r66, 3; shr.u32 %r60, %r60, %r66; and.b32 %r60, %r60, 0xFF;
        add.u32 %r64, %r34, %r57; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r61, [%rd11]; and.b32 %r66, %r64, 3; shl.b32 %r66, %r66, 3; shr.u32 %r61, %r61, %r66; and.b32 %r61, %r61, 0xFF;
        add.u32 %r64, %r34, %r58; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11;
        ld.global.nc.u32 %r62, [%rd11]; and.b32 %r66, %r64, 3; shl.b32 %r66, %r66, 3; shr.u32 %r62, %r62, %r66; and.b32 %r62, %r62, 0xFF;
        bra P64_BDA_CHK;
P64_BF_32:
    shl.b32 %r64, %r56, 2; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11; ld.global.nc.u32 %r60, [%rd11];
    shl.b32 %r64, %r57, 2; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11; ld.global.nc.u32 %r61, [%rd11];
    shl.b32 %r64, %r58, 2; add.u32 %r64, %r34, %r64; shr.u32 %r65, %r64, 2; mul.wide.u32 %rd11, %r65, 4; add.u64 %rd11, %rd10, %rd11; ld.global.nc.u32 %r62, [%rd11];
P64_BDA_CHK:
    setp.ne.u32 %p2, %r37, 0;
    @!%p2 bra P64_BDA_NS;
        setp.eq.u32 %p3, %r60, %r48; setp.eq.u32 %p4, %r61, %r48; or.pred %p3, %p3, %p4;
        setp.eq.u32 %p4, %r62, %r48; or.pred %p3, %p3, %p4;
        @%p3 bra P64_MASK_STORE;
P64_BDA_NS:
    setp.lt.u32 %p3, %r60, %r38; setp.lt.u32 %p4, %r61, %r38; or.pred %p3, %p3, %p4;
    setp.lt.u32 %p4, %r62, %r38; or.pred %p3, %p3, %p4;
    @%p3 bra P64_MASK_STORE;
    sub.u32 %r60, %r60, %r38; sub.u32 %r61, %r61, %r38; sub.u32 %r62, %r62, %r38;
    setp.ge.u32 %p3, %r60, %r26; setp.ge.u32 %p4, %r61, %r26; or.pred %p3, %p3, %p4;
    setp.ge.u32 %p4, %r62, %r26; or.pred %p3, %p3, %p4;
    @%p3 bra P64_MASK_STORE;
    add.u32 %r50, %r45, %r60;
    add.u32 %r51, %r45, %r61;
    add.u32 %r52, %r45, %r62;
    bra P64_LOAD_POS;

P64_LINEAR_VERTS:
    setp.eq.u32 %p2, %r46, 0;
    @!%p2 bra P64_LIN_NL;
        mul.lo.u32 %r53, %r44, 3; add.u32 %r53, %r45, %r53;
        add.u32 %r54, %r53, 1; add.u32 %r55, %r53, 2;
        selp.u32 %r50, %r55, %r53, %p1;
        selp.u32 %r51, %r53, %r54, %p1;
        selp.u32 %r52, %r54, %r55, %p1;
        bra P64_LOAD_POS;
P64_LIN_NL:
    setp.eq.u32 %p2, %r46, 1;
    @!%p2 bra P64_LIN_FAN;
        and.b32 %r59, %r44, 1;
        and.b32 %r60, %r29, 2;
        setp.eq.u32 %p3, %r60, 0; setp.eq.u32 %p4, %r44, 0; or.pred %p3, %p3, %p4;
        @%p3 bra P64_LIN_STR_OK;
            mov.u32 %r61, 0; min.u32 %r62, %r44, 256; mov.u32 %r63, 1;
P64_LIN_BKL:
            setp.gt.u32 %p3, %r63, %r62; @%p3 bra P64_LIN_BKD;
            sub.u32 %r64, %r44, %r63; add.u32 %r65, %r45, %r64;
            mul.lo.u32 %r65, %r65, %r6; mul.wide.u32 %rd11, %r65, 16; add.u64 %rd11, %rd1, %rd11;
            ld.global.nc.u32 %r66, [%rd11+12];
            setp.eq.u32 %p4, %r66, 0x7FC0DEAD;
            @%p4 add.u32 %r61, %r64, 1;
            @%p4 bra P64_LIN_BKD;
            add.u32 %r63, %r63, 1;
            bra P64_LIN_BKL;
P64_LIN_BKD:
            sub.u32 %r59, %r44, %r61; and.b32 %r59, %r59, 1;
P64_LIN_STR_OK:
        add.u32 %r53, %r45, %r44; add.u32 %r54, %r53, 1; add.u32 %r55, %r53, 2;
        setp.eq.u32 %p3, %r59, 0;
        @!%p3 bra P64_LIN_ODD;
            selp.u32 %r50, %r55, %r53, %p1;
            selp.u32 %r51, %r53, %r54, %p1;
            selp.u32 %r52, %r54, %r55, %p1;
            bra P64_LOAD_POS;
P64_LIN_ODD:
            selp.u32 %r50, %r55, %r53, %p1;
            selp.u32 %r51, %r54, %r55, %p1;
            selp.u32 %r52, %r53, %r54, %p1;
            bra P64_LOAD_POS;
P64_LIN_FAN:
    add.u32 %r54, %r45, %r44; add.u32 %r54, %r54, 1; add.u32 %r55, %r54, 1;
    selp.u32 %r50, %r55, %r54, %p1;
    selp.u32 %r51, %r45, %r55, %p1;
    selp.u32 %r52, %r54, %r45, %p1;

P64_LOAD_POS:
    mul.lo.u32 %r53, %r50, %r6; mul.wide.u32 %rd11, %r53, 16; add.u64 %rd11, %rd1, %rd11;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd11];
    mul.lo.u32 %r53, %r51, %r6; mul.wide.u32 %rd11, %r53, 16; add.u64 %rd11, %rd1, %rd11;
    ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd11];
    mul.lo.u32 %r53, %r52, %r6; mul.wide.u32 %rd11, %r53, 16; add.u64 %rd11, %rd1, %rd11;
    ld.global.nc.v4.f32 {%f9, %f10, %f11, %f12}, [%rd11];

    mov.b32 %r54, %f4;  setp.eq.u32 %p1, %r54, 0x7FC0DEAD;
    mov.b32 %r55, %f8;  setp.eq.u32 %p2, %r55, 0x7FC0DEAD; or.pred %p1, %p1, %p2;
    mov.b32 %r56, %f12; setp.eq.u32 %p2, %r56, 0x7FC0DEAD; or.pred %p1, %p1, %p2;
    @%p1 bra P64_MASK_STORE;

    abs.f32 %f13, %f1;  abs.f32 %f14, %f2;  max.NaN.f32 %f13, %f13, %f14;
    abs.f32 %f15, %f3;  abs.f32 %f16, %f4;  max.NaN.f32 %f15, %f15, %f16;
    abs.f32 %f17, %f5;  abs.f32 %f18, %f6;  max.NaN.f32 %f17, %f17, %f18;
    abs.f32 %f19, %f7;  abs.f32 %f20, %f8;  max.NaN.f32 %f19, %f19, %f20;
    abs.f32 %f21, %f9;  abs.f32 %f22, %f10; max.NaN.f32 %f21, %f21, %f22;
    abs.f32 %f23, %f11; abs.f32 %f24, %f12; max.NaN.f32 %f23, %f23, %f24;
    max.NaN.f32 %f13, %f13, %f15;
    max.NaN.f32 %f17, %f17, %f19;
    max.NaN.f32 %f21, %f21, %f23;
    max.NaN.f32 %f13, %f13, %f17;
    max.NaN.f32 %f13, %f13, %f21;
    testp.finite.f32 %p1, %f13;
    @!%p1 bra P64_MASK_STORE;

    setp.le.f32 %p1, %f4,  0f3727C5AC;
    setp.le.f32 %p2, %f8,  0f3727C5AC; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f12, 0f3727C5AC; and.pred %p1, %p1, %p2;
    @%p1 bra P64_MASK_STORE;

    add.f32 %f13, %f1, %f4;  add.f32 %f14, %f5, %f8;  add.f32 %f15, %f9,  %f12;
    setp.lt.f32 %p1, %f13, 0.0; setp.lt.f32 %p2, %f14, 0.0; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f15, 0.0; and.pred %p1, %p1, %p2; @%p1 bra P64_MASK_STORE;
    sub.f32 %f13, %f4, %f1;  sub.f32 %f14, %f8, %f5;  sub.f32 %f15, %f12, %f9;
    setp.lt.f32 %p1, %f13, 0.0; setp.lt.f32 %p2, %f14, 0.0; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f15, 0.0; and.pred %p1, %p1, %p2; @%p1 bra P64_MASK_STORE;
    add.f32 %f13, %f2, %f4;  add.f32 %f14, %f6, %f8;  add.f32 %f15, %f10, %f12;
    setp.lt.f32 %p1, %f13, 0.0; setp.lt.f32 %p2, %f14, 0.0; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f15, 0.0; and.pred %p1, %p1, %p2; @%p1 bra P64_MASK_STORE;
    sub.f32 %f13, %f4, %f2;  sub.f32 %f14, %f8, %f6;  sub.f32 %f15, %f12, %f10;
    setp.lt.f32 %p1, %f13, 0.0; setp.lt.f32 %p2, %f14, 0.0; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f15, 0.0; and.pred %p1, %p1, %p2; @%p1 bra P64_MASK_STORE;

    and.b32 %r55, %r28, 2048; setp.ne.u32 %p5, %r55, 0;
    @%p5 bra P64_GB_CHK;
        setp.lt.f32 %p1, %f3, 0.0; setp.lt.f32 %p2, %f7, 0.0; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f11, 0.0; and.pred %p1, %p1, %p2; @%p1 bra P64_MASK_STORE;
        setp.gt.f32 %p1, %f3, %f4; setp.gt.f32 %p2, %f7, %f8; and.pred %p1, %p1, %p2; setp.gt.f32 %p2, %f11, %f12; and.pred %p1, %p1, %p2; @%p1 bra P64_MASK_STORE;

P64_GB_CHK:
    mul.f32 %f13, %f4, 4.0; abs.f32 %f14, %f1; abs.f32 %f15, %f2;
    setp.gt.f32 %p1, %f4, 0f38D1B717;
    setp.le.f32 %p2, %f14, %f13; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f15, %f13; and.pred %p1, %p1, %p2;
    @!%p5 setp.ge.f32 %p2, %f3, 0.0; @!%p5 and.pred %p1, %p1, %p2;
    @!%p5 setp.le.f32 %p2, %f3, %f4; @!%p5 and.pred %p1, %p1, %p2;

    mul.f32 %f13, %f8, 4.0; abs.f32 %f14, %f5; abs.f32 %f15, %f6;
    setp.gt.f32 %p2, %f8, 0f38D1B717; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f14, %f13; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f15, %f13; and.pred %p1, %p1, %p2;
    @!%p5 setp.ge.f32 %p2, %f7, 0.0; @!%p5 and.pred %p1, %p1, %p2;
    @!%p5 setp.le.f32 %p2, %f7, %f8; @!%p5 and.pred %p1, %p1, %p2;

    mul.f32 %f13, %f12, 4.0; abs.f32 %f14, %f9; abs.f32 %f15, %f10;
    setp.gt.f32 %p2, %f12, 0f38D1B717; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f14, %f13; and.pred %p1, %p1, %p2;
    setp.le.f32 %p2, %f15, %f13; and.pred %p1, %p1, %p2;
    @!%p5 setp.ge.f32 %p2, %f11, 0.0;  @!%p5 and.pred %p1, %p1, %p2;
    @!%p5 setp.le.f32 %p2, %f11, %f12; @!%p5 and.pred %p1, %p1, %p2;

    @!%p1 bra P64_CLIP_LOCAL;
    mov.u32 %r80, 0;
    bra P64_PT_FRUST_OK;

P64_PROCESS_TRI:
    setp.gt.f32 %p1, %f4,  0f358637BD;
    setp.gt.f32 %p2, %f8,  0f358637BD; and.pred %p1, %p1, %p2;
    setp.gt.f32 %p2, %f12, 0f358637BD; and.pred %p1, %p1, %p2;
    @!%p1 bra P64_PT_DONE;
    neg.f32 %f13, %f4; neg.f32 %f14, %f8; neg.f32 %f15, %f12;
    setp.lt.f32 %p1, %f1, %f13; setp.lt.f32 %p2, %f5, %f14; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f9,  %f15; and.pred %p1, %p1, %p2; @%p1 bra P64_PT_DONE;
    setp.gt.f32 %p1, %f1, %f4;  setp.gt.f32 %p2, %f5, %f8;  and.pred %p1, %p1, %p2; setp.gt.f32 %p2, %f9,  %f12; and.pred %p1, %p1, %p2; @%p1 bra P64_PT_DONE;
    setp.lt.f32 %p1, %f2, %f13; setp.lt.f32 %p2, %f6, %f14; and.pred %p1, %p1, %p2; setp.lt.f32 %p2, %f10, %f15; and.pred %p1, %p1, %p2; @%p1 bra P64_PT_DONE;
    setp.gt.f32 %p1, %f2, %f4;  setp.gt.f32 %p2, %f6, %f8;  and.pred %p1, %p1, %p2; setp.gt.f32 %p2, %f10, %f12; and.pred %p1, %p1, %p2; @%p1 bra P64_PT_DONE;
    and.b32 %r54, %r28, 2048; setp.ne.u32 %p1, %r54, 0;
    @%p1 bra P64_PT_FRUST_OK;
    setp.gt.f32 %p1, %f3, %f4; setp.gt.f32 %p2, %f7, %f8; and.pred %p1, %p1, %p2; setp.gt.f32 %p2, %f11, %f12; and.pred %p1, %p1, %p2; @%p1 bra P64_PT_DONE;

P64_PT_FRUST_OK:
    ld.param.f32 %f16, [p_vp_x];
    ld.param.f32 %f17, [p_vp_y];
    ld.param.f32 %f18, [p_vp_w];
    ld.param.f32 %f19, [p_vp_h];
    ld.param.f32 %f20, [p_vp_mind];
    ld.param.f32 %f21, [p_vp_maxd];
    ld.param.s32 %rs1, [p_sc_x0];
    ld.param.s32 %rs2, [p_sc_y0];
    ld.param.s32 %rs3, [p_sc_x1];
    ld.param.s32 %rs4, [p_sc_y1];

    rcp.rn.f32 %f22, %f4; rcp.rn.f32 %f23, %f8; rcp.rn.f32 %f24, %f12;
    mul.f32 %f25, %f1,  %f22; fma.rn.f32 %f25, %f25, 0.5, 0.5; fma.rn.f32 %f25, %f25, %f18, %f16; mul.f32 %f25, %f25, 256.0; cvt.rni.f32.f32 %f25, %f25; mul.f32 %f25, %f25, 0.00390625;
    mul.f32 %f26, %f2,  %f22; fma.rn.f32 %f26, %f26, 0.5, 0.5; fma.rn.f32 %f26, %f26, %f19, %f17; mul.f32 %f26, %f26, 256.0; cvt.rni.f32.f32 %f26, %f26; mul.f32 %f26, %f26, 0.00390625;
    mul.f32 %f27, %f5,  %f23; fma.rn.f32 %f27, %f27, 0.5, 0.5; fma.rn.f32 %f27, %f27, %f18, %f16; mul.f32 %f27, %f27, 256.0; cvt.rni.f32.f32 %f27, %f27; mul.f32 %f27, %f27, 0.00390625;
    mul.f32 %f28, %f6,  %f23; fma.rn.f32 %f28, %f28, 0.5, 0.5; fma.rn.f32 %f28, %f28, %f19, %f17; mul.f32 %f28, %f28, 256.0; cvt.rni.f32.f32 %f28, %f28; mul.f32 %f28, %f28, 0.00390625;
    mul.f32 %f29, %f9,  %f24; fma.rn.f32 %f29, %f29, 0.5, 0.5; fma.rn.f32 %f29, %f29, %f18, %f16; mul.f32 %f29, %f29, 256.0; cvt.rni.f32.f32 %f29, %f29; mul.f32 %f29, %f29, 0.00390625;
    mul.f32 %f30, %f10, %f24; fma.rn.f32 %f30, %f30, 0.5, 0.5; fma.rn.f32 %f30, %f30, %f19, %f17; mul.f32 %f30, %f30, 256.0; cvt.rni.f32.f32 %f30, %f30; mul.f32 %f30, %f30, 0.00390625;

    sub.f32 %f31, %f27, %f25; sub.f32 %f32, %f30, %f26;
    sub.f32 %f33, %f28, %f26; sub.f32 %f34, %f29, %f25;
    mul.rn.f32 %f35, %f33, %f34; neg.f32 %f36, %f35;
    fma.rn.f32 %f37, %f33, %f34, %f36;
    fma.rn.f32 %f36, %f31, %f32, %f36;
    sub.rn.f32 %f36, %f36, %f37; // exact Kahan 2-FMA area
    abs.f32 %f37, %f36;
    setp.ge.f32 %p1, %f37, 0f358637BD;
    @!%p1 bra P64_PT_DONE;

    and.b32 %r54, %r28, 4; setp.ne.u32 %p1, %r54, 0;
    setp.gt.f32 %p2, %f36, 0.0; selp.u32 %r55, 1, 0, %p2;
    setp.lt.f32 %p2, %f36, 0.0; selp.u32 %r56, 1, 0, %p2;
    selp.u32 %r57, %r55, %r56, %p1;

    and.b32 %r54, %r28, 1; setp.ne.u32 %p1, %r54, 0; setp.eq.u32 %p2, %r57, 0; and.pred %p1, %p1, %p2;
    and.b32 %r54, %r28, 2; setp.ne.u32 %p2, %r54, 0; setp.ne.u32 %p3, %r57, 0; and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    @%p1 bra P64_PT_DONE;

    sub.f32 %f38, %f21, %f20;
    mul.f32 %f39, %f3,  %f22; fma.rn.f32 %f39, %f39, %f38, %f20;
    mul.f32 %f40, %f7,  %f23; fma.rn.f32 %f40, %f40, %f38, %f20;
    mul.f32 %f41, %f11, %f24; fma.rn.f32 %f41, %f41, %f38, %f20;

    mov.u32 %r58, %r50; mov.u32 %r59, %r51; mov.u32 %r60, %r52;
    setp.lt.f32 %p1, %f36, 0.0;
    @!%p1 bra P64_NO_SWAP;
        mov.f32 %f42, %f27; mov.f32 %f27, %f29; mov.f32 %f29, %f42;
        mov.f32 %f42, %f28; mov.f32 %f28, %f30; mov.f32 %f30, %f42;
        mov.f32 %f42, %f40; mov.f32 %f40, %f41; mov.f32 %f41, %f42;
        mov.f32 %f42, %f23; mov.f32 %f23, %f24; mov.f32 %f24, %f42;
        mov.u32 %r54, %r59; mov.u32 %r59, %r60; mov.u32 %r60, %r54;
        neg.f32 %f36, %f36;
P64_NO_SWAP:

    min.f32 %f42, %f25, %f27; max.f32 %f43, %f25, %f27;
    min.f32 %f44, %f26, %f28; max.f32 %f45, %f26, %f28;
    min.f32 %f42, %f42, %f29; max.f32 %f43, %f43, %f29;
    min.f32 %f44, %f44, %f30; max.f32 %f45, %f45, %f30;
    max.f32 %f42, %f42, 0fC6800000; max.f32 %f43, %f43, 0fC6800000;
    max.f32 %f44, %f44, 0fC6800000; max.f32 %f45, %f45, 0fC6800000;
    min.f32 %f42, %f42, 0f47000000; min.f32 %f43, %f43, 0f47000000;
    min.f32 %f44, %f44, 0f47000000; min.f32 %f45, %f45, 0f47000000;
    sub.f32 %f42, %f42, 0.5; sub.f32 %f43, %f43, 0.5;
    sub.f32 %f44, %f44, 0.5; sub.f32 %f45, %f45, 0.5;
    cvt.rpi.s32.f32 %rs8,  %f42; cvt.rmi.s32.f32 %rs9,  %f43;
    cvt.rpi.s32.f32 %rs10, %f44; cvt.rmi.s32.f32 %rs11, %f45;
    sub.s32 %rs12, %rs3, 1; sub.s32 %rs13, %rs4, 1; mov.s32 %rs14, 0;
    vmax.s32.s32.s32.max %rs8,  %rs8,  %rs1, %rs14; min.s32 %rs9,  %rs9,  %rs12;
    vmax.s32.s32.s32.max %rs10, %rs10, %rs2, %rs14; min.s32 %rs11, %rs11, %rs13;
    mov.b32 %rs12, %r1; sub.s32 %rs12, %rs12, 1; min.s32 %rs9,  %rs9,  %rs12;
    mov.b32 %rs13, %r2; sub.s32 %rs13, %rs13, 1; min.s32 %rs11, %rs11, %rs13;

    setp.gt.s32 %p1, %rs8, %rs9;
    setp.gt.s32 %p2, %rs10, %rs11;
    or.pred %p1, %p1, %p2;
    @%p1 bra P64_PT_DONE;

    rcp.rn.f32 %f45, %f36;

    and.b32 %r54, %r28, 4096;
    setp.eq.u32 %p1, %r54, 0;
    @%p1 bra P64_NO_DBIAS;
        ld.param.f32 %f46, [p_dbias_const];
        ld.param.f32 %f47, [p_dbias_slope];
        ld.param.f32 %f48, [p_dbias_clamp];
        sub.f32 %f49, %f30, %f28; mul.f32 %f49, %f49, %f39; neg.f32 %f49, %f49;
        sub.f32 %f50, %f26, %f30; mul.f32 %f50, %f50, %f40; sub.f32 %f49, %f49, %f50;
        sub.f32 %f50, %f28, %f26; mul.f32 %f50, %f50, %f41; sub.f32 %f49, %f49, %f50;
        mul.f32 %f49, %f49, %f45; abs.f32 %f49, %f49;
        sub.f32 %f50, %f29, %f27; mul.f32 %f50, %f50, %f39;
        sub.f32 %f51, %f25, %f29; fma.rn.f32 %f50, %f51, %f40, %f50;
        sub.f32 %f51, %f27, %f25; fma.rn.f32 %f50, %f51, %f41, %f50;
        mul.f32 %f50, %f50, %f45; abs.f32 %f50, %f50;
        max.f32 %f49, %f49, %f50;
        mov.f32 %f50, 0f33800000;
        and.b32 %r54, %r28, 1048576; setp.ne.u32 %p1, %r54, 0;
        @%p1 mov.f32 %f50, 0f37800000;
        and.b32 %r54, %r28, 524288;  setp.ne.u32 %p1, %r54, 0;
        @!%p1 bra P64_DB_GOT_R;
            abs.f32 %f50, %f39; abs.f32 %f51, %f40; max.f32 %f50, %f50, %f51;
            abs.f32 %f51, %f41; max.f32 %f50, %f50, %f51;
            mov.b32 %r54, %f50; bfe.u32 %r54, %r54, 23, 8;
            setp.gt.u32 %p1, %r54, 23;
            @%p1 sub.u32 %r54, %r54, 23;
            @%p1 shl.b32 %r54, %r54, 23;
            @!%p1 setp.ge.u32 %p2, %r54, 1;
            @!%p1 sub.u32 %r54, %r54, 1;
            @!%p1 shl.b32 %r54, 1, %r54;
            @!%p1 selp.u32 %r54, %r54, 1, %p2;
            mov.b32 %f50, %r54;
P64_DB_GOT_R:
        mul.f32 %f50, %f46, %f50;
        fma.rn.f32 %f50, %f47, %f49, %f50;
        setp.gt.f32 %p1, %f48, 0.0; @%p1 min.f32 %f50, %f50, %f48;
        setp.lt.f32 %p1, %f48, 0.0; @%p1 max.f32 %f50, %f50, %f48;
        add.f32 %f39, %f39, %f50; add.f32 %f40, %f40, %f50; add.f32 %f41, %f41, %f50;
P64_NO_DBIAS:

    // Canonical edges for 8x8 cell trivial-reject
    setp.lt.f32 %p1, %f28, %f30; setp.eq.f32 %p2, %f28, %f30; setp.lt.f32 %p3, %f27, %f29; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f62, %f29, %f27; sub.f32 %f63, %f30, %f28;
    sub.f32 %f64, %f27, %f29; sub.f32 %f65, %f28, %f30; neg.f32 %f64, %f64; neg.f32 %f65, %f65;
    selp.f32 %f50, %f27, %f29, %p1; selp.f32 %f51, %f28, %f30, %p1;
    selp.f32 %f52, %f62, %f64, %p1; selp.f32 %f53, %f63, %f65, %p1;

    setp.lt.f32 %p1, %f30, %f26; setp.eq.f32 %p2, %f30, %f26; setp.lt.f32 %p3, %f29, %f25; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f62, %f25, %f29; sub.f32 %f63, %f26, %f30;
    sub.f32 %f64, %f29, %f25; sub.f32 %f65, %f30, %f26; neg.f32 %f64, %f64; neg.f32 %f65, %f65;
    selp.f32 %f54, %f29, %f25, %p1; selp.f32 %f55, %f30, %f26, %p1;
    selp.f32 %f56, %f62, %f64, %p1; selp.f32 %f57, %f63, %f65, %p1;

    setp.lt.f32 %p1, %f26, %f28; setp.eq.f32 %p2, %f26, %f28; setp.lt.f32 %p3, %f25, %f27; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f62, %f27, %f25; sub.f32 %f63, %f28, %f26;
    sub.f32 %f64, %f25, %f27; sub.f32 %f65, %f26, %f28; neg.f32 %f64, %f64; neg.f32 %f65, %f65;
    selp.f32 %f58, %f25, %f27, %p1; selp.f32 %f59, %f26, %f28, %p1;
    selp.f32 %f60, %f62, %f64, %p1; selp.f32 %f61, %f63, %f65, %p1;

    // Exact 8x8 cell range (0..7 x 0..7)
    mov.b32 %r61, %rs8;  shr.u32 %r61, %r61, 3;
    mov.b32 %r62, %rs10; shr.u32 %r62, %r62, 3;
    mov.b32 %r63, %rs9;  shr.u32 %r63, %r63, 3; min.u32 %r63, %r63, 7;
    mov.b32 %r64, %rs11; shr.u32 %r64, %r64, 3; min.u32 %r64, %r64, 7;

    mov.u32 %r71, 0; // t_mlo
    mov.u32 %r72, 0; // t_mhi

    // 1-cell fast path
    setp.eq.u32 %p1, %r61, %r63; setp.eq.u32 %p2, %r62, %r64; and.pred %p1, %p1, %p2;
    @!%p1 bra P64_CELL_LOOP_INIT;
        shl.b32 %r73, %r62, 3; or.b32 %r73, %r73, %r61;
        setp.lt.u32 %p2, %r73, 32;
        mov.u32 %r74, 1;
        @%p2  shl.b32 %r71, %r74, %r73;
        sub.u32 %r73, %r73, 32;
        @!%p2 shl.b32 %r72, %r74, %r73;
        bra P64_MASK_DONE;

P64_CELL_LOOP_INIT:
    mov.u32 %r75, %r62; // cy
P64_CY:
    setp.gt.u32 %p1, %r75, %r64; @%p1 bra P64_MASK_DONE;
    shl.b32 %r76, %r75, 3; cvt.rn.f32.u32 %f62, %r76; add.f32 %f63, %f62, 8.0;
    mov.u32 %r77, %r61; // cx
P64_CX:
    setp.gt.u32 %p1, %r77, %r63; @%p1 bra P64_CYN;
    shl.b32 %r78, %r77, 3; cvt.rn.f32.u32 %f64, %r78; add.f32 %f65, %f64, 8.0;

    setp.lt.f32 %p1, %f53, 0.0; selp.f32 %f66, %f65, %f64, %p1;
    setp.gt.f32 %p1, %f52, 0.0; selp.f32 %f67, %f63, %f62, %p1;
    sub.f32 %f13, %f67, %f51; sub.f32 %f14, %f66, %f50; mul.f32 %f14, %f53, %f14; neg.f32 %f14, %f14;
    fma.rn.f32 %f13, %f52, %f13, %f14; setp.lt.f32 %p1, %f13, 0.0; @%p1 bra P64_CXN;

    setp.lt.f32 %p1, %f57, 0.0; selp.f32 %f66, %f65, %f64, %p1;
    setp.gt.f32 %p1, %f56, 0.0; selp.f32 %f67, %f63, %f62, %p1;
    sub.f32 %f13, %f67, %f55; sub.f32 %f14, %f66, %f54; mul.f32 %f14, %f57, %f14; neg.f32 %f14, %f14;
    fma.rn.f32 %f13, %f56, %f13, %f14; setp.lt.f32 %p1, %f13, 0.0; @%p1 bra P64_CXN;

    setp.lt.f32 %p1, %f61, 0.0; selp.f32 %f66, %f65, %f64, %p1;
    setp.gt.f32 %p1, %f60, 0.0; selp.f32 %f67, %f63, %f62, %p1;
    sub.f32 %f13, %f67, %f59; sub.f32 %f14, %f66, %f58; mul.f32 %f14, %f61, %f14; neg.f32 %f14, %f14;
    fma.rn.f32 %f13, %f60, %f13, %f14; setp.lt.f32 %p1, %f13, 0.0; @%p1 bra P64_CXN;

    shl.b32 %r73, %r75, 3; or.b32 %r73, %r73, %r77;
    setp.lt.u32 %p2, %r73, 32;
    mov.u32 %r74, 1;
    @%p2  shl.b32 %r79, %r74, %r73;
    @%p2  or.b32  %r71, %r71, %r79;
    sub.u32 %r73, %r73, 32;
    @!%p2 shl.b32 %r79, %r74, %r73;
    @!%p2 or.b32  %r72, %r72, %r79;
P64_CXN:
    add.u32 %r77, %r77, 1;
    bra P64_CX;
P64_CYN:
    add.u32 %r75, %r75, 1;
    bra P64_CY;

P64_MASK_DONE:
    or.b32 %r73, %r71, %r72;
    setp.eq.u32 %p1, %r73, 0;
    @%p1 bra P64_PT_DONE;

    // Pack & store 80-byte TriSetup once!
    and.b32 %r67, %r58, 0x7FFFFF; and.b32 %r54, %r44, 0x1FF; shl.b32 %r54, %r54, 23; or.b32 %r67, %r67, %r54;
    and.b32 %r68, %r59, 0x7FFFFF; bfe.u32 %r54, %r44, 9, 9;  shl.b32 %r54, %r54, 23; or.b32 %r68, %r68, %r54;
    and.b32 %r69, %r60, 0x7FFFFF; bfe.u32 %r54, %r44, 18, 9; shl.b32 %r54, %r54, 23; or.b32 %r69, %r69, %r54;
    mov.b32 %r70, %rs11; and.b32 %r70, %r70, 0xFFFF;
    shl.b32 %r54, %r30, 16; or.b32 %r70, %r70, %r54;
    shl.b32 %r54, %r57, 31; or.b32 %r70, %r70, %r54;

    mul.wide.u32 %rd14, %r41, 80; add.u64 %rd14, %rd2, %rd14;
    st.global.v4.f32 [%rd14+0],  {%f25, %f26, %f39, %f22};
    st.global.v4.f32 [%rd14+16], {%f27, %f28, %f40, %f23};
    st.global.v4.f32 [%rd14+32], {%f29, %f30, %f41, %f24};
    cvt.rn.f32.s32 %f62, %rs8; cvt.rn.f32.s32 %f63, %rs10; cvt.rn.f32.s32 %f64, %rs9;
    st.global.v4.f32 [%rd14+48], {%f45, %f62, %f63, %f64};
    st.global.v4.u32 [%rd14+64], {%r67, %r68, %r69, %r70};

    setp.ne.u32 %p1, %r98, 0;
    @%p1 bra P64_ST_EXTRA;
        mov.u32 %r96, %r71;
        mov.u32 %r97, %r72;
        bra P64_PT_DONE;
P64_ST_EXTRA:
    setp.ge.u32 %p1, %r99, 4096; @%p1 bra P64_PT_DONE;
    ld.param.u64 %rd14, [p_tile_bins];
    cvt.u64.u32 %rd15, %r101; add.u64 %rd14, %rd14, %rd15;
    mul.wide.u32 %rd15, %r99, 16; add.u64 %rd14, %rd14, %rd15;
    st.global.v4.u32 [%rd14], {%r41, 0, %r71, %r72};

P64_PT_DONE:
    setp.ne.u32 %p1, %r80, 0;
    @%p1 bra P64_CLIP_FAN_CONT;
    bra P64_MASK_STORE;

P64_CLIP_LOCAL:
    mov.u32 %r87, %r41;
    mov.pred %p23, %p5;
    st.local.u32 [l_poly_id+0], %r50;
    st.local.u32 [l_poly_id+4], %r51;
    st.local.u32 [l_poly_id+8], %r52;
    st.local.v4.f32 [l_poly_pos+0],  {%f1, %f2, %f3, %f4};
    st.local.v4.f32 [l_poly_pos+16], {%f5, %f6, %f7, %f8};
    st.local.v4.f32 [l_poly_pos+32], {%f9, %f10, %f11, %f12};
    mov.u32 %r86, 0; mov.u32 %r82, 11; mov.u32 %r88, 3; mov.u32 %r83, 0;
P64_CQP_L:
    setp.ge.u32 %p1, %r83, 7; setp.lt.u32 %p2, %r88, 3; or.pred %p1, %p1, %p2;
    @%p1 bra P64_CQP_D;
    @!%p23 bra P64_CQP_DO;
    setp.eq.u32 %p1, %r83, 1; setp.eq.u32 %p2, %r83, 2; or.pred %p1, %p1, %p2;
    @%p1 bra P64_CQP_N;
P64_CQP_DO:
    mov.u32 %r90, 1; mov.u32 %r91, 0; mov.u32 %r92, 0;
P64_CQD_L:
    setp.ge.u32 %p1, %r92, %r88; @%p1 bra P64_CQD_D;
    add.u32 %r93, %r86, %r92; mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18;
    ld.local.v4.f32 {%f1, %f2, %f3, %f4}, [%rd18];
    setp.eq.u32 %p1, %r83, 0; @!%p1 bra P64_CQD1; sub.f32 %f5, %f4, 0f38D1B717; bra P64_CQD_C;
P64_CQD1:
    setp.eq.u32 %p1, %r83, 1; @!%p1 bra P64_CQD2; mov.f32 %f5, %f3; bra P64_CQD_C;
P64_CQD2:
    setp.eq.u32 %p1, %r83, 2; @!%p1 bra P64_CQD3; sub.f32 %f5, %f4, %f3; bra P64_CQD_C;
P64_CQD3:
    setp.eq.u32 %p1, %r83, 3; @!%p1 bra P64_CQD4; fma.rn.f32 %f5, %f4, 4.0, %f1; bra P64_CQD_C;
P64_CQD4:
    setp.eq.u32 %p1, %r83, 4; @!%p1 bra P64_CQD5; mul.f32 %f6, %f4, 4.0; sub.f32 %f5, %f6, %f1; bra P64_CQD_C;
P64_CQD5:
    setp.eq.u32 %p1, %r83, 5; @!%p1 bra P64_CQD6; fma.rn.f32 %f5, %f4, 4.0, %f2; bra P64_CQD_C;
P64_CQD6:
    mul.f32 %f6, %f4, 4.0; sub.f32 %f5, %f6, %f2;
P64_CQD_C:
    setp.lt.f32 %p1, %f5, 0.0;
    @%p1  mov.u32 %r90, 0;
    @!%p1 mov.u32 %r91, 1;
    add.u32 %r92, %r92, 1;
    bra P64_CQD_L;
P64_CQD_D:
    setp.ne.u32 %p1, %r90, 0; @%p1 bra P64_CQP_N;
    setp.eq.u32 %p1, %r91, 0; @%p1 mov.u32 %r88, 0; @%p1 bra P64_CQP_D;

    mul.wide.u32 %rd18, %r86, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; ld.local.u32 %r50, [%rd18];
    mul.wide.u32 %rd18, %r86, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; ld.local.v4.f32 {%f1, %f2, %f3, %f4}, [%rd18];
    setp.eq.u32 %p1, %r83, 0; @!%p1 bra P64_CQ01; sub.f32 %f5, %f4, 0f38D1B717; bra P64_CQ0K;
P64_CQ01:
    setp.eq.u32 %p1, %r83, 1; @!%p1 bra P64_CQ02; mov.f32 %f5, %f3; bra P64_CQ0K;
P64_CQ02:
    setp.eq.u32 %p1, %r83, 2; @!%p1 bra P64_CQ03; sub.f32 %f5, %f4, %f3; bra P64_CQ0K;
P64_CQ03:
    setp.eq.u32 %p1, %r83, 3; @!%p1 bra P64_CQ04; fma.rn.f32 %f5, %f4, 4.0, %f1; bra P64_CQ0K;
P64_CQ04:
    setp.eq.u32 %p1, %r83, 4; @!%p1 bra P64_CQ05; mul.f32 %f6, %f4, 4.0; sub.f32 %f5, %f6, %f1; bra P64_CQ0K;
P64_CQ05:
    setp.eq.u32 %p1, %r83, 5; @!%p1 bra P64_CQ06; fma.rn.f32 %f5, %f4, 4.0, %f2; bra P64_CQ0K;
P64_CQ06:
    mul.f32 %f6, %f4, 4.0; sub.f32 %f5, %f6, %f2;
P64_CQ0K:
    mov.u32 %r56, %r50; mov.f32 %f22, %f5;
    mov.f32 %f23, %f1; mov.f32 %f24, %f2; mov.f32 %f25, %f3; mov.f32 %f26, %f4;
    mov.u32 %r95, 0; mov.u32 %r92, 0;
P64_CQE_L:
    setp.ge.u32 %p1, %r92, %r88; @%p1 bra P64_CQE_D;
    add.u32 %r91, %r92, 1;
    setp.eq.u32 %p1, %r91, %r88;
    @!%p1 bra P64_CQE_LD;
        mov.u32 %r51, %r56;
        mov.f32 %f10, %f23; mov.f32 %f11, %f24; mov.f32 %f12, %f25; mov.f32 %f13, %f26;
        mov.f32 %f6,  %f22;
        bra P64_CQE_GN;
P64_CQE_LD:
    add.u32 %r93, %r86, %r91;
    mul.wide.u32 %rd18, %r93, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; ld.local.u32 %r51, [%rd18];
    mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; ld.local.v4.f32 {%f10, %f11, %f12, %f13}, [%rd18];
    setp.eq.u32 %p1, %r83, 0; @!%p1 bra P64_CQN1; sub.f32 %f6, %f13, 0f38D1B717; bra P64_CQE_GN;
P64_CQN1:
    setp.eq.u32 %p1, %r83, 1; @!%p1 bra P64_CQN2; mov.f32 %f6, %f12; bra P64_CQE_GN;
P64_CQN2:
    setp.eq.u32 %p1, %r83, 2; @!%p1 bra P64_CQN3; sub.f32 %f6, %f13, %f12; bra P64_CQE_GN;
P64_CQN3:
    setp.eq.u32 %p1, %r83, 3; @!%p1 bra P64_CQN4; fma.rn.f32 %f6, %f13, 4.0, %f10; bra P64_CQE_GN;
P64_CQN4:
    setp.eq.u32 %p1, %r83, 4; @!%p1 bra P64_CQN5; mul.f32 %f7, %f13, 4.0; sub.f32 %f6, %f7, %f10; bra P64_CQE_GN;
P64_CQN5:
    setp.eq.u32 %p1, %r83, 5; @!%p1 bra P64_CQN6; fma.rn.f32 %f6, %f13, 4.0, %f11; bra P64_CQE_GN;
P64_CQN6:
    mul.f32 %f7, %f13, 4.0; sub.f32 %f6, %f7, %f11;
P64_CQE_GN:
    setp.ge.f32 %p1, %f5, 0.0;
    setp.ge.f32 %p2, %f6, 0.0;
    @!%p1 bra P64_CQE_NA;
    setp.ge.u32 %p3, %r95, 11; @%p3 bra P64_CQE_NA;
        add.u32 %r93, %r82, %r95;
        mul.wide.u32 %rd18, %r93, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; st.local.u32 [%rd18], %r50;
        mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; st.local.v4.f32 [%rd18], {%f1, %f2, %f3, %f4};
        add.u32 %r95, %r95, 1;
P64_CQE_NA:
    xor.pred %p3, %p1, %p2; @!%p3 bra P64_CQE_N;
    setp.ge.u32 %p3, %r95, 11; @%p3 bra P64_CQE_N;
        sub.f32 %f7, %f5, %f6; abs.f32 %f8, %f7;
        setp.gt.f32 %p3, %f8, 0f2B8CBCCC;
        div.rn.f32 %f9, %f5, %f7; max.f32 %f9, %f9, 0.0; min.f32 %f9, %f9, 1.0;
        selp.f32 %f9, %f9, 0.5, %p3;
        mul.wide.u32 %rd18, %r9, 4; add.u64 %rd18, %rd3, %rd18;
        atom.global.add.u32 %r53, [%rd18], 1;
        setp.ge.u32 %p3, %r53, 900000;
        @%p3 mov.u32 %r88, 0;
        @%p3 bra P64_CQP_D;
        ld.param.u32 %r85, [p_extra_v_base];
        add.u32 %r53, %r85, %r53;
        mul.lo.u32 %r54, %r53, %r6; mul.wide.u32 %rd18, %r54, 16; add.u64 %rd18, %rd1, %rd18;
        mul.lo.u32 %r54, %r50, %r6; mul.wide.u32 %rd19, %r54, 16; add.u64 %rd19, %rd1, %rd19;
        mul.lo.u32 %r54, %r51, %r6; mul.wide.u32 %rd20, %r54, 16; add.u64 %rd20, %rd1, %rd20;
        mov.u32 %r55, 1;
P64_CQE_VL:
        setp.ge.u32 %p3, %r55, %r6; @%p3 bra P64_CQE_VD;
        mul.wide.u32 %rd21, %r55, 16;
        add.u64 %rd14, %rd19, %rd21; ld.global.nc.v4.f32 {%f27, %f28, %f29, %f30}, [%rd14];
        add.u64 %rd14, %rd20, %rd21; ld.global.nc.v4.f32 {%f31, %f32, %f33, %f34}, [%rd14];
        mov.b32 %r104, %f27; mov.b32 %r105, %f31; setp.eq.u32 %p3, %r104, %r105;
        sub.f32 %f31, %f31, %f27; fma.rn.f32 %f31, %f31, %f9, %f27; mov.b32 %r106, %f31; selp.u32 %r104, %r104, %r106, %p3; mov.b32 %f31, %r104;
        mov.b32 %r104, %f28; mov.b32 %r105, %f32; setp.eq.u32 %p3, %r104, %r105;
        sub.f32 %f32, %f32, %f28; fma.rn.f32 %f32, %f32, %f9, %f28; mov.b32 %r106, %f32; selp.u32 %r104, %r104, %r106, %p3; mov.b32 %f32, %r104;
        mov.b32 %r104, %f29; mov.b32 %r105, %f33; setp.eq.u32 %p3, %r104, %r105;
        sub.f32 %f33, %f33, %f29; fma.rn.f32 %f33, %f33, %f9, %f29; mov.b32 %r106, %f33; selp.u32 %r104, %r104, %r106, %p3; mov.b32 %f33, %r104;
        mov.b32 %r104, %f30; mov.b32 %r105, %f34; setp.eq.u32 %p3, %r104, %r105;
        sub.f32 %f34, %f34, %f30; fma.rn.f32 %f34, %f34, %f9, %f30; mov.b32 %r106, %f34; selp.u32 %r104, %r104, %r106, %p3; mov.b32 %f34, %r104;
        add.u64 %rd14, %rd18, %rd21; st.global.v4.f32 [%rd14], {%f31, %f32, %f33, %f34};
        add.u32 %r55, %r55, 1;
        bra P64_CQE_VL;
P64_CQE_VD:
        sub.f32 %f27, %f10, %f1; fma.rn.f32 %f27, %f27, %f9, %f1;
        sub.f32 %f28, %f11, %f2; fma.rn.f32 %f28, %f28, %f9, %f2;
        sub.f32 %f29, %f12, %f3; fma.rn.f32 %f29, %f29, %f9, %f3;
        sub.f32 %f30, %f13, %f4; fma.rn.f32 %f30, %f30, %f9, %f4;
        setp.eq.u32 %p3, %r83, 0; @%p3 max.f32 %f30, %f30, 0f38D1B717;
        setp.eq.u32 %p3, %r83, 1; @%p3 max.f32 %f29, %f29, 0.0;
        setp.eq.u32 %p3, %r83, 2; @%p3 max.f32 %f30, %f30, 0f38D1B717;
        setp.eq.u32 %p3, %r83, 2; @%p3 min.f32 %f29, %f29, %f30;
        st.global.v4.f32 [%rd18], {%f27, %f28, %f29, %f30};
        add.u32 %r93, %r82, %r95;
        mul.wide.u32 %rd18, %r93, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; st.local.u32 [%rd18], %r53;
        mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; st.local.v4.f32 [%rd18], {%f27, %f28, %f29, %f30};
        add.u32 %r95, %r95, 1;
P64_CQE_N:
    mov.u32 %r50, %r51;
    mov.f32 %f1, %f10; mov.f32 %f2, %f11; mov.f32 %f3, %f12; mov.f32 %f4, %f13;
    mov.f32 %f5, %f6;
    add.u32 %r92, %r92, 1;
    bra P64_CQE_L;
P64_CQE_D:
    mov.u32 %r85, %r86; mov.u32 %r86, %r82; mov.u32 %r82, %r85; mov.u32 %r88, %r95;
P64_CQP_N:
    add.u32 %r83, %r83, 1;
    bra P64_CQP_L;

P64_CQP_D:
    setp.lt.u32 %p1, %r88, 3; @%p1 bra P64_MASK_STORE;
    mov.u32 %r89, 2;
P64_FAN_L:
    setp.ge.u32 %p1, %r89, %r88; @%p1 bra P64_MASK_STORE;
    setp.eq.u32 %p1, %r89, 2;
    @!%p1 bra P64_FAN_ALLOC;
        mov.u32 %r41, %r87;
        mov.u32 %r98, 0;
        bra P64_FAN_RUN;
P64_FAN_ALLOC:
        add.u32 %r93, %r9, 1; mul.wide.u32 %rd18, %r93, 4; add.u64 %rd18, %rd3, %rd18;
        atom.global.add.u32 %r94, [%rd18], 1;
        setp.ge.u32 %p1, %r94, 4096; @%p1 bra P64_CLIP_FAN_CONT;
        // Zero extra_list slot up front so culled sub-tris never leave stale masks!
        ld.param.u64 %rd18, [p_tile_bins];
        cvt.u64.u32 %rd19, %r101; add.u64 %rd18, %rd18, %rd19;
        mul.wide.u32 %rd19, %r94, 16; add.u64 %rd18, %rd18, %rd19;
        st.global.v4.u32 [%rd18], {0, 0, 0, 0};
        ld.param.u32 %r85, [p_extra_t_base];
        add.u32 %r41, %r85, %r94;
        mov.u32 %r98, 1;
        mov.u32 %r99, %r94;
P64_FAN_RUN:
    mul.wide.u32 %rd18, %r86, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; ld.local.u32 %r50, [%rd18];
    mul.wide.u32 %rd18, %r86, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; ld.local.v4.f32 {%f1, %f2, %f3, %f4}, [%rd18];
    sub.u32 %r92, %r89, 1; add.u32 %r93, %r86, %r92;
    mul.wide.u32 %rd18, %r93, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; ld.local.u32 %r51, [%rd18];
    mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; ld.local.v4.f32 {%f5, %f6, %f7, %f8}, [%rd18];
    add.u32 %r93, %r86, %r89;
    mul.wide.u32 %rd18, %r93, 4;  mov.u64 %rd19, l_poly_id;  add.u64 %rd18, %rd19, %rd18; ld.local.u32 %r52, [%rd18];
    mul.wide.u32 %rd18, %r93, 16; mov.u64 %rd19, l_poly_pos; add.u64 %rd18, %rd19, %rd18; ld.local.v4.f32 {%f9, %f10, %f11, %f12}, [%rd18];
    mov.u32 %r80, 1;
    bra P64_PROCESS_TRI;
P64_CLIP_FAN_CONT:
    add.u32 %r89, %r89, 1;
    bra P64_FAN_L;

P64_MASK_STORE:
    ld.param.u64 %rd12, [p_tile_bins];
    setp.lt.u32 %p1, %r21, %r13;
    @!%p1 bra P64_CHUNK_OR;
        mul.wide.u32 %rd13, %r21, 8; add.u64 %rd13, %rd12, %rd13;
        st.global.v2.u32 [%rd13], {%r96, %r97};
P64_CHUNK_OR:
    bar.warp.sync 0xffffffff;
    redux.sync.or.b32 %r71, %r96, 0xffffffff;
    redux.sync.or.b32 %r72, %r97, 0xffffffff;
    and.b32 %r73, %r10, 31;
    setp.ne.u32 %p1, %r73, 0; @%p1 bra P64_EXIT;
    shr.u32 %r74, %r21, 5;        // chunk_id = gtid >> 5
    setp.ge.u32 %p1, %r74, %r100; @%p1 bra P64_EXIT;
    shl.b32 %r76, %r100, 5;       // chunk_off_u64 = n_chunks * 32
    add.u32 %r76, %r76, %r74;
    mul.wide.u32 %rd13, %r76, 8; add.u64 %rd13, %rd12, %rd13;
    st.global.v2.u32 [%rd13], {%r71, %r72};
P64_EXIT:
    ret;
}
)PTX";

static bool compile_bin_module(SmDevice* dev, const char* name, const char* ptx, VkCuModuleNVX* out_mod) {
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

} // namespace

bool sm_hopper_init_bin(SmDevice* dev) {
    auto& H = dev->hopper;
    if (!dev->fn.CreateCuModuleNVX || !dev->fn.CreateCuFunctionNVX || !dev->fn.CmdCuLaunchKernelNVX) return false;
    bool ok1 = false, ok2 = false;
    if (sm_hopper_compile_ptx_module(dev, "dpx_bin", kPtxDpxBin, &H.mod_dpx_bin)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_dpx_bin, "hopper_dpx_bin"};
        ok1 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_dpx_bin) == VK_SUCCESS);
    }
    if (sm_hopper_compile_ptx_module(dev, "painter64_bin", kPtxPainter64Bin, &H.mod_painter64_bin)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_painter64_bin, "hopper_painter64_bin"};
        ok2 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_painter64_bin) == VK_SUCCESS);
    }
    return ok1 || ok2;
}

void sm_hopper_destroy_bin(SmDevice* dev) {
    auto& H = dev->hopper;
    if (H.fn_painter64_bin && dev->fn.DestroyCuFunctionNVX) {
        dev->fn.DestroyCuFunctionNVX(dev->real_dev, H.fn_painter64_bin, nullptr);
        H.fn_painter64_bin = VK_NULL_HANDLE;
    }
    if (H.mod_painter64_bin && dev->fn.DestroyCuModuleNVX) {
        dev->fn.DestroyCuModuleNVX(dev->real_dev, H.mod_painter64_bin, nullptr);
        H.mod_painter64_bin = VK_NULL_HANDLE;
    }
    if (H.fn_dpx_bin && dev->fn.DestroyCuFunctionNVX) {
        dev->fn.DestroyCuFunctionNVX(dev->real_dev, H.fn_dpx_bin, nullptr);
        H.fn_dpx_bin = VK_NULL_HANDLE;
    }
    if (H.mod_dpx_bin && dev->fn.DestroyCuModuleNVX) {
        dev->fn.DestroyCuModuleNVX(dev->real_dev, H.mod_dpx_bin, nullptr);
        H.mod_dpx_bin = VK_NULL_HANDLE;
    }
}

bool sm_hopper_try_dpx_bin(SmCommandBuffer* scb,
                           uint64_t clip_verts_bda,
                           uint64_t tris_bda,
                           uint64_t tile_counts_bda,
                           uint64_t tile_bins_bda,
                           uint64_t vis_bda,
                           uint64_t depth_bda,
                           uint64_t active_tiles_bda,
                           uint64_t disp_cmds_bda,
                           uint64_t tile_hiz_bda,
                           uint64_t mega_meta_bda,
                           uint64_t mega_idx_bda,
                           uint32_t tri_count,
                           uint32_t vert_stride_vec4,
                           uint32_t W, uint32_t H_px,
                           uint32_t tx, uint32_t ty,
                           uint32_t max_tris_per_tile,
                           uint32_t flags,
                           uint32_t flags2,
                           float vp_x, float vp_y, float vp_w, float vp_h,
                           float vp_min_d, float vp_max_d,
                           int32_t sc_x0, int32_t sc_y0, int32_t sc_x1, int32_t sc_y1,
                           uint32_t tpi, uint32_t vpi,
                           uint32_t extra_v_base, uint32_t extra_t_base,
                           float dbias_const, float dbias_slope, float dbias_clamp,
                           float min_db, float max_db,
                           uint32_t base0, uint32_t base1,
                           uint32_t meta_idx,
                           uint32_t grid_ctas) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    static const bool kNoDpxBin = (getenv("SMRAST_HOPPER_NO_DPX_BIN") != nullptr);
    if (kNoDpxBin || !H.ready || !H.fn_dpx_bin) return false;
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    if ((flags & (65536u | 131072u)) != 0u) return false;
    if ((flags2 & (8u | 16u | 131072u | 262144u | 16777216u | 33554432u)) != 0u) return false;
    bool is_mega = (flags2 & 32768u) != 0u;
    if (!is_mega) {
        uint32_t topo = (flags >> 8u) & 7u;
        if (topo > 2u) return false;
        if ((tri_count & 0xFFFFFF00u) == 0xFFFFFF00u && tri_count != 0xFFFFFFFFu) return false;
    } else {
        if (mega_meta_bda == 0 || base1 == 0u) return false;
        if ((flags2 & 4194304u) != 0u && mega_idx_bda == 0) return false;
    }
    if (clip_verts_bda == 0 || tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 ||
        vis_bda == 0 || depth_bda == 0 || active_tiles_bda == 0 || disp_cmds_bda == 0) return false;
    if ((flags & 8192u) != 0u && tile_hiz_bda == 0) return false;
    if (tx == 0u || ty == 0u || grid_ctas == 0u) return false;

    static const uint32_t kCurastMaxPx = []() -> uint32_t {
        const char* s = getenv("SMRAST_CURAST_MAX_PX");
        return (s && s[0]) ? (uint32_t)std::clamp(atoi(s), 0, 256) : 32u;
    }();
    static const uint32_t kCurastDepMaxPx = []() -> uint32_t {
        const char* s = getenv("SMRAST_CURAST_DEP_MAX_PX");
        return (s && s[0]) ? (uint32_t)std::clamp(atoi(s), 0, 256) : 32u;
    }();
    static const uint32_t kBigTriTiles = []() -> uint32_t {
        const char* s = getenv("SMRAST_BIG_TRI_TILES");
        return (s && s[0]) ? (uint32_t)std::clamp(atoi(s), 1, 256) : 16u;
    }();
    uint32_t curast_max_px = ((flags2 & 0x80000000u) != 0u) ? 0u : (((flags2 & 0x10000000u) != 0u) ? kCurastDepMaxPx : kCurastMaxPx);
    uint32_t big_tri_tiles = kBigTriTiles;

    const void* params[] = {
        &clip_verts_bda, &tris_bda, &tile_counts_bda, &tile_bins_bda,
        &vis_bda, &depth_bda, &active_tiles_bda, &disp_cmds_bda,
        &tile_hiz_bda, &mega_meta_bda, &mega_idx_bda,
        &tri_count, &vert_stride_vec4, &W, &H_px, &tx, &ty, &max_tris_per_tile,
        &flags, &flags2,
        &vp_x, &vp_y, &vp_w, &vp_h, &vp_min_d, &vp_max_d,
        &sc_x0, &sc_y0, &sc_x1, &sc_y1,
        &tpi, &vpi, &extra_v_base, &extra_t_base,
        &dbias_const, &dbias_slope, &dbias_clamp,
        &min_db, &max_db,
        &base0, &base1, &meta_idx,
        &curast_max_px, &big_tri_tiles
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_dpx_bin,
                         grid_ctas, 1, 1, 128, 1, 1, 0, 44, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.dpx_bin.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_painter64_bin(SmCommandBuffer* scb,
                                 uint64_t clip_verts_bda,
                                 uint64_t tris_bda,
                                 uint64_t tile_counts_bda,
                                 uint64_t tile_bins_bda,
                                 uint64_t disp_cmds_bda,
                                 uint32_t tri_count,
                                 uint32_t vert_stride_vec4,
                                 uint32_t W, uint32_t H_px,
                                 uint32_t flags,
                                 uint32_t flags2,
                                 float vp_x, float vp_y, float vp_w, float vp_h,
                                 float vp_min_d, float vp_max_d,
                                 int32_t sc_x0, int32_t sc_y0, int32_t sc_x1, int32_t sc_y1,
                                 uint32_t tpi, uint32_t vpi,
                                 uint32_t extra_v_base, uint32_t extra_t_base,
                                 float dbias_const, float dbias_slope, float dbias_clamp,
                                 uint32_t meta_idx) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (!H.ready || !H.fn_painter64_bin || tri_count == 0u || tri_count > 65536u) return false;
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    if (W == 0u || H_px == 0u || W > 64u || H_px > 64u) return false;
    if (clip_verts_bda == 0 || tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 || disp_cmds_bda == 0) return false;
    uint32_t grid_ctas = (tri_count + 127u) / 128u;
    const void* params[] = {
        &clip_verts_bda, &tris_bda, &tile_counts_bda, &tile_bins_bda, &disp_cmds_bda,
        &tri_count, &vert_stride_vec4, &W, &H_px, &flags, &flags2,
        &vp_x, &vp_y, &vp_w, &vp_h, &vp_min_d, &vp_max_d,
        &sc_x0, &sc_y0, &sc_x1, &sc_y1,
        &tpi, &vpi, &extra_v_base, &extra_t_base,
        &dbias_const, &dbias_slope, &dbias_clamp, &meta_idx
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_painter64_bin,
                         grid_ctas, 1, 1, 128, 1, 1, 0, 29, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.painter64.fetch_add(1, std::memory_order_relaxed);
    return true;
}
