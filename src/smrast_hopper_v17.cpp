// smrast_hopper_v17.cpp — SmRast-VK v1.7 Native Hopper (sm_90a) PTX 8.2 Live-Gameplay Accelerators
//   [1] hopper_fused_indprep_idxscan:
//       Single-launch 0-local, 0-DescriptorSet Hopper PTX kernel fusing:
//         - Inline tile_counts / disp_cmds / peel / WS / Nanite d2m reset (CTA 0)
//         - 1-Warp-Per-Draw BDA Indirect Command Parsing (zero ind_prep_ds splitting!)
//         - 2x u16 vectorized BDA Index Min/Max + Sentinel Scan with 1-cycle redux.sync.min/max/or
//         - Dynamic Primitive-Restart Elimination (clears seen_sent==0 flags)
//         - Last-CTA 2-barrier shfl.sync Dual Prefix Sum (verts + tris) + culled-draw write skip
//   [2] hopper_painter_subtile_fine:
//       4-Way 8x8 Sub-Tile Split for tiny-RT painter's-order draws (e.g. 64x64 occlusion -> 64 CTAs on 78 SMs!):
//         - 64 threads/CTA (2 warps), 4x tighter 8x8 sub-tile AABB cull, BATCH=64
//         - Reverse-order painter_only early-cull skipping tid < subtile_min_tid BEFORE HBM3 tris[] loads
//         - 1-cycle hardware redux.sync.min.u32 inter-batch tightening + race-free 4-CTA tile cleanup

#include "smrast_internal.h"
#include "smrast_hopper_ptx.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <dlfcn.h>

// ============================================================================
// PTX MODULE 1: hopper_fused_indprep_idxscan (sm_90a, PTX 8.2, 0 B .local)
// ============================================================================
static const char* kPtxFusedIndPrepIdxScan = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_fused_indprep_idxscan(
    .param .u64 p_mega_meta,
    .param .u64 p_mega_idx,
    .param .u64 p_mega_ind_bda,
    .param .u64 p_vs_ubo,
    .param .u64 p_disp_cmds,
    .param .u64 p_tile_counts,
    .param .u64 p_sync,
    .param .u32 p_meta_base,
    .param .u32 p_K,
    .param .u32 p_num_ctas,
    .param .u32 p_max_verts,
    .param .u32 p_max_tris,
    .param .u32 p_meta_idx,
    .param .u32 p_num_ws_vs,
    .param .u32 p_nanite_packed,
    .param .u32 p_mode_flags
)
{
    .shared .align 4 .u32 s_is_last;
    .shared .align 4 .u32 s_wv[8];
    .shared .align 4 .u32 s_wt[8];
    .shared .align 4 .u32 s_bv[8];
    .shared .align 4 .u32 s_bt[8];
    .shared .align 4 .u32 s_tot_v;
    .shared .align 4 .u32 s_tot_t;

    .reg .u64 %rd<26>;
    .reg .u32 %r<96>;
    .reg .pred %p<24>;

    ld.param.u64 %rd1, [p_mega_meta];
    ld.param.u64 %rd2, [p_mega_idx];
    ld.param.u64 %rd3, [p_mega_ind_bda];
    ld.param.u64 %rd4, [p_vs_ubo];
    ld.param.u64 %rd5, [p_disp_cmds];
    ld.param.u64 %rd6, [p_tile_counts];
    ld.param.u64 %rd7, [p_sync];

    ld.param.u32 %r1, [p_meta_base];
    ld.param.u32 %r2, [p_K];
    ld.param.u32 %r3, [p_num_ctas];
    ld.param.u32 %r4, [p_max_verts];
    ld.param.u32 %r5, [p_max_tris];
    ld.param.u32 %r6, [p_meta_idx];
    ld.param.u32 %r7, [p_num_ws_vs];
    ld.param.u32 %r8, [p_nanite_packed];
    ld.param.u32 %r9, [p_mode_flags]; // bit0=do_idx_scan, bit1=reset_peel, bit2=is_indirect

    mov.u32 %r10, %tid.x;         // lid (0..255)
    mov.u32 %r11, %ctaid.x;       // cta_id
    and.b32 %r12, %r10, 31;       // lane (0..31)
    shr.u32 %r13, %r10, 5;        // warp (0..7)

    setp.eq.u32 %p1, %r2, 0;
    @%p1 bra EXIT;

    // ------------------------------------------------------------------------
    // PHASE 0 (CTA 0 only): Parallel inline reset of tile_counts, disp_cmds,
    //   peel headers, WS cursors, VS run cursors, Nanite headers & d2m table
    // ------------------------------------------------------------------------
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra PHASE1_START;

    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra P0_PEEL;
        mul.wide.u32 %rd8, %r6, 4;
        add.u64 %rd8, %rd6, %rd8;
        st.global.u32 [%rd8+0], 0;
        st.global.u32 [%rd8+4], 0;
        st.global.u32 [%rd5+32], 0;
        st.global.u32 [%rd5+36], 1;
        st.global.u32 [%rd5+40], 1;
        st.global.u32 [%rd5+44], 0;
        st.global.u32 [%rd5+48], 0;
        st.global.u32 [%rd5+52], 0;
        st.global.u32 [%rd5+56], 0;
        st.global.u32 [%rd5+60], 0;

P0_PEEL:
    and.b32 %r14, %r9, 6;         // reset_peel || is_indirect
    setp.eq.u32 %p1, %r14, 0;
    @%p1 bra P0_WS;
    setp.ge.u32 %p1, %r10, 20;
    @%p1 bra P0_WS;
        and.b32 %r15, %r10, 3;
        setp.eq.u32 %p2, %r15, 1;
        setp.eq.u32 %p3, %r15, 2;
        or.pred %p2, %p2, %p3;
        selp.u32 %r16, 1, 0, %p2;
        add.u32 %r15, %r10, 4200;
        mul.wide.u32 %rd8, %r15, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r16;

P0_WS:
    setp.ge.u32 %p1, %r10, 32;
    @%p1 bra P0_VSC;
        setp.eq.u32 %p2, %r10, 29;
        setp.eq.u32 %p3, %r10, 30;
        or.pred %p2, %p2, %p3;
        selp.u32 %r16, 1, 0, %p2;
        add.u32 %r15, %r10, 4224;
        mul.wide.u32 %rd8, %r15, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r16;

P0_VSC:
    min.u32 %r14, %r7, 512;
    mov.u32 %r15, %r10;
P0_VSC_LOOP:
    setp.ge.u32 %p1, %r15, %r14;
    @%p1 bra P0_NANITE;
    add.u32 %r16, %r15, 4256;
    mul.wide.u32 %rd8, %r16, 4;
    add.u64 %rd8, %rd5, %rd8;
    st.global.u32 [%rd8], 0;
    add.u32 %r15, %r15, 256;
    bra P0_VSC_LOOP;

P0_NANITE:
    setp.eq.u32 %p1, %r8, 0;
    @%p1 bra PHASE1_START;
    and.b32 %r14, %r8, 255;       // M
    min.u32 %r14, %r14, 64;
    shr.u32 %r15, %r8, 8;
    and.b32 %r15, %r15, 15;       // nlay
    min.u32 %r15, %r15, 6;
    shl.b32 %r16, %r14, 2;        // M * 4
    setp.ge.u32 %p1, %r10, %r16;
    @%p1 bra P0_D2M;
        and.b32 %r17, %r10, 3;
        setp.eq.u32 %p2, %r17, 1;
        setp.eq.u32 %p3, %r17, 2;
        or.pred %p2, %p2, %p3;
        selp.u32 %r18, 1, 0, %p2;
        add.u32 %r17, %r10, 5120;
        mul.wide.u32 %rd8, %r17, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r18;
        mov.u32 %r19, 1;          // lay = 1
P0_LAY_LOOP:
        setp.ge.u32 %p2, %r19, %r15;
        @%p2 bra P0_D2M;
        sub.u32 %r20, %r19, 1;
        shl.b32 %r20, %r20, 8;    // (lay - 1) * 256
        add.u32 %r20, %r20, 6144;
        add.u32 %r20, %r20, %r10;
        mul.wide.u32 %rd8, %r20, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r18;
        add.u32 %r19, %r19, 1;
        bra P0_LAY_LOOP;

P0_D2M:
    add.u32 %r14, %r2, 3;
    shr.u32 %r14, %r14, 2;        // n_d2m = (K + 3) >> 2
    mov.u32 %r15, %r10;           // w = lid
P0_D2M_LOOP:
    setp.ge.u32 %p1, %r15, %r14;
    @%p1 bra PHASE1_START;
    shl.b32 %r16, %r15, 2;        // d0 = w * 4
    mov.u32 %r17, 0;              // pk = 0
    mov.u32 %r18, 0;              // ln = 0
P0_D2M_IN:
    setp.ge.u32 %p2, %r18, 4;
    @%p2 bra P0_D2M_ST;
    add.u32 %r19, %r16, %r18;     // di = d0 + ln
    setp.ge.u32 %p2, %r19, %r2;
    @%p2 bra P0_D2M_ST;
    add.u32 %r20, %r1, %r19;      // meta_base + di
    mul.wide.u32 %rd8, %r20, 128;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.nc.u32 %r21, [%rd8+20]; // word 5 (topo_code | (mat_id << 16))
    shr.u32 %r21, %r21, 16;
    and.b32 %r21, %r21, 63;
    shl.b32 %r22, %r18, 3;        // ln * 8
    shl.b32 %r21, %r21, %r22;
    or.b32 %r17, %r17, %r21;
    add.u32 %r18, %r18, 1;
    bra P0_D2M_IN;
P0_D2M_ST:
    add.u32 %r20, %r15, 5632;
    mul.wide.u32 %rd8, %r20, 4;
    add.u64 %rd8, %rd5, %rd8;
    st.global.u32 [%rd8], %r17;
    add.u32 %r15, %r15, 256;
    bra P0_D2M_LOOP;

    // ------------------------------------------------------------------------
    // PHASE 1: 1-Warp-Per-Draw Work-Stealing Fused IndPrep + BDA IdxScan
    //   Uses sync[4] (offset 16) as draw steal cursor!
    // ------------------------------------------------------------------------
PHASE1_START:
    and.b32 %r23, %r9, 1;         // do_idx_scan
    setp.ne.u32 %p20, %r23, 0;
    setp.ne.u64 %p21, %rd2, 0;
    and.pred %p20, %p20, %p21;    // %p20 = (do_idx_scan && mega_idx_ptr != 0)
    add.u64 %rd18, %rd7, 16;      // &sync[4]

STEAL_LOOP:
    bar.warp.sync 0xffffffff;
    mov.u32 %r14, 0;
    setp.eq.u32 %p1, %r12, 0;
    @%p1 atom.global.add.u32 %r14, [%rd18], 1;
    shfl.sync.idx.b32 %r14, %r14, 0, 31, 0xffffffff; // d
    setp.ge.u32 %p1, %r14, %r2;
    @%p1 bra PHASE2_BARRIER;

    add.u32 %r15, %r1, %r14;      // slot = meta_base + d
    mul.wide.u32 %rd8, %r15, 128;
    add.u64 %rd8, %rd1, %rd8;     // mb = mega_meta + slot*128

    // Load words 0..5 of SmMegaDrawMeta
    ld.global.nc.v4.u32 {%r16, %r17, %r18, %r19}, [%rd8+0];  // ind_w, cnt_w, d_idx, vslot
    ld.global.nc.v2.u32 {%r20, %r21},             [%rd8+16]; // is_idx, topo_packed

    mul.wide.u32 %rd9, %r19, 256;
    add.u64 %rd9, %rd4, %rd9;     // vs_ubo_slot_ptr = vs_ubo + vslot*256

    setp.eq.u32 %p2, %r16, 0xFFFFFFFF; // is_direct?
    @!%p2 bra DO_INDIRECT_PARSE;

    // Direct draw merged in batch: reuse pre-populated CPU counts (scalar loads: +92 is 4B-aligned!)
    ld.global.u32 %r24, [%rd8+92];  // tv(w23)
    ld.global.u32 %r25, [%rd8+96];  // tt(w24)
    ld.global.u32 %r26, [%rd8+100]; // tpi(w25)
    ld.global.u32 %r27, [%rd8+104]; // vpi(w26)
    ld.global.u32 %r28, [%rd9+16];  // first_idx = vs_ubo[4]
    bra AFTER_IND_PARSE;

DO_INDIRECT_PARSE:
    // Load {ind_bda, cnt_bda} from mega_ind_bda[slot]
    mul.wide.u32 %rd10, %r15, 16;
    add.u64 %rd10, %rd3, %rd10;
    ld.global.nc.v2.u64 {%rd11, %rd12}, [%rd10]; // ind_bda, cnt_bda

    mov.u32 %r29, 0;              // cv = 0
    mov.u32 %r30, 0;              // ic = 0
    mov.u32 %r31, 0;              // fv = 0
    mov.u32 %r32, 0;              // vo = 0
    mov.u32 %r33, 0;              // finst = 0

    setp.eq.u64 %p3, %rd11, 0;
    @%p3 bra COMPUTE_COUNTS;

    setp.eq.u32 %p3, %r17, 0xFFFFFFFF; // no count buffer?
    @%p3 bra LOAD_IND_CMD;
    setp.eq.u64 %p3, %rd12, 0;
    @%p3 bra COMPUTE_COUNTS;
    mul.wide.u32 %rd13, %r17, 4;
    add.u64 %rd13, %rd12, %rd13;
    ld.global.nc.u32 %r34, [%rd13]; // draw_count
    setp.ge.u32 %p3, %r18, %r34;  // d_idx >= draw_count -> culled!
    @%p3 bra COMPUTE_COUNTS;

LOAD_IND_CMD:
    mul.wide.u32 %rd13, %r16, 4;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.nc.u32 %r29, [%rd13+0];  // cv
    ld.global.nc.u32 %r30, [%rd13+4];  // ic
    ld.global.nc.u32 %r31, [%rd13+8];  // fv / first_idx
    ld.global.nc.u32 %r34, [%rd13+12]; // vo (if idx) or finst (if non-idx)
    setp.ne.u32 %p3, %r20, 0;
    @%p3 mov.u32 %r32, %r34;
    @!%p3 mov.u32 %r33, %r34;
    @%p3 ld.global.nc.u32 %r33, [%rd13+16];

COMPUTE_COUNTS:
    // Exact match to smrast_indirect_prep.comp::compute_counts()
    mov.u32 %r24, 0; // tv
    mov.u32 %r25, 0; // tt
    mov.u32 %r26, 0; // tpi
    mov.u32 %r27, 0; // vpi
    setp.gt.u32 %p3, %r29, 0x08000000;
    setp.gt.u32 %p4, %r30, 0x01000000;
    or.pred %p3, %p3, %p4;
    setp.eq.u32 %p4, %r30, 0;
    or.pred %p3, %p3, %p4;
    @%p3 bra CC_DONE;

    and.b32 %r35, %r21, 255;      // topo = topo_packed & 0xFF
    setp.ne.u32 %p3, %r35, 0;
    @%p3 bra CC_T12;
        // topo == 0 (TRIANGLE_LIST)
        setp.lt.u32 %p4, %r29, 3;
        @%p4 bra CC_DONE;
        div.u32 %r26, %r29, 3;
        mul.lo.u32 %r27, %r26, 3;
        bra CC_INST;
CC_T12:
    setp.eq.u32 %p3, %r35, 1;
    setp.eq.u32 %p4, %r35, 2;
    or.pred %p3, %p3, %p4;
    @!%p3 bra CC_T3;
        setp.lt.u32 %p4, %r29, 3;
        @%p4 bra CC_DONE;
        sub.u32 %r26, %r29, 2;
        mov.u32 %r27, %r29;
        bra CC_INST;
CC_T3:
    setp.ne.u32 %p3, %r35, 3;
    @%p3 bra CC_T4;
        setp.lt.u32 %p4, %r29, 2;
        @%p4 bra CC_DONE;
        shr.u32 %r26, %r29, 1;
        shl.b32 %r27, %r26, 1;
        bra CC_INST;
CC_T4:
    setp.ne.u32 %p3, %r35, 4;
    @%p3 bra CC_T5;
        setp.lt.u32 %p4, %r29, 2;
        @%p4 bra CC_DONE;
        sub.u32 %r26, %r29, 1;
        mov.u32 %r27, %r29;
        bra CC_INST;
CC_T5:
    setp.ne.u32 %p3, %r35, 5;
    @%p3 bra CC_T6;
        setp.lt.u32 %p4, %r29, 1;
        @%p4 bra CC_DONE;
        mov.u32 %r26, %r29;
        mov.u32 %r27, %r29;
        bra CC_INST;
CC_T6:
    setp.ne.u32 %p3, %r35, 6;
    @%p3 bra CC_T7;
        setp.lt.u32 %p4, %r29, 4;
        @%p4 bra CC_DONE;
        shr.u32 %r26, %r29, 2;
        shl.b32 %r27, %r26, 2;
        bra CC_INST;
CC_T7:
    setp.ne.u32 %p3, %r35, 7;
    @%p3 bra CC_T8;
        setp.lt.u32 %p4, %r29, 4;
        @%p4 bra CC_DONE;
        sub.u32 %r26, %r29, 3;
        mov.u32 %r27, %r29;
        bra CC_INST;
CC_T8:
    setp.ne.u32 %p3, %r35, 8;
    @%p3 bra CC_T9;
        setp.lt.u32 %p4, %r29, 6;
        @%p4 bra CC_DONE;
        div.u32 %r26, %r29, 6;
        mul.lo.u32 %r27, %r26, 6;
        bra CC_INST;
CC_T9:
    setp.ne.u32 %p3, %r35, 9;
    @%p3 bra CC_T10;
        setp.lt.u32 %p4, %r29, 6;
        @%p4 bra CC_DONE;
        sub.u32 %r36, %r29, 4;
        shr.u32 %r26, %r36, 1;
        mov.u32 %r27, %r29;
        bra CC_INST;
CC_T10:
    setp.ne.u32 %p3, %r35, 10;
    @%p3 bra CC_DONE;
        shr.u32 %r36, %r21, 8;
        and.b32 %r36, %r36, 255;
        max.u32 %r36, %r36, 1;
        setp.lt.u32 %p4, %r29, %r36;
        @%p4 bra CC_DONE;
        div.u32 %r26, %r29, %r36;
        mul.lo.u32 %r27, %r26, %r36;

CC_INST:
    setp.eq.u32 %p3, %r26, 0;
    setp.eq.u32 %p4, %r27, 0;
    or.pred %p3, %p3, %p4;
    @%p3 bra CC_DONE;
    div.u32 %r36, %r4, %r27;      // max_iv = max_v / vpi
    div.u32 %r37, %r5, %r26;      // max_it = max_t / tpi
    min.u32 %r38, %r36, %r37;     // max_i
    setp.eq.u32 %p3, %r38, 0;
    @!%p3 bra CC_MUL;
        min.u32 %r24, %r27, %r4;
        min.u32 %r25, %r26, %r5;
        bra CC_DONE;
CC_MUL:
    min.u32 %r38, %r30, %r38;     // eff_i = min(ic, max_i)
    mul.lo.u32 %r24, %r27, %r38;  // tv = vpi * eff_i
    mul.lo.u32 %r25, %r26, %r38;  // tt = tpi * eff_i

CC_DONE:
    setp.ne.u32 %p3, %r20, 0;
    selp.u32 %r28, %r31, 0, %p3;  // first_idx = is_idx ? fv : 0
    selp.u32 %r39, 0, %r31, %p3;  // first_vert = is_idx ? 0 : fv

    // Write indirect draw args to vs_ubo (Lane 0 only! Culled draws only write word 0 = 0!)
    setp.ne.u32 %p3, %r12, 0;
    @%p3 bra AFTER_IND_PARSE;
    setp.eq.u32 %p3, %r24, 0;
    @!%p3 bra ST_VS_IND_LIVE;
        st.global.u32 [%rd9+0], 0;
        bra AFTER_IND_PARSE;
ST_VS_IND_LIVE:
    st.global.u32 [%rd9+4],  %r39; // first_vert
    st.global.u32 [%rd9+8],  %r33; // first_inst
    st.global.u32 [%rd9+16], %r28; // first_idx
    st.global.u32 [%rd9+20], %r32; // vertex_offset

AFTER_IND_PARSE:
    // ------------------------------------------------------------------------
    // Fused In-Warp BDA Index Scan (zero intermediate barrier or HBM3 roundtrip!)
    // ------------------------------------------------------------------------
    @!%p20 bra STORE_DRAW_COUNTS;
    mul.wide.u32 %rd14, %r15, 32;
    add.u64 %rd14, %rd2, %rd14;   // ib = mega_idx_ptr + slot*32
    ld.global.nc.u32 %r40, [%rd14+16]; // fl = ib[4]
    and.b32 %r41, %r40, 8;
    setp.eq.u32 %p3, %r41, 0;     // eligible?
    @%p3 bra STORE_DRAW_COUNTS;

    setp.lt.u32 %p3, %r27, 12;    // vpi < 12?
    setp.lt.u32 %p4, %r24, %r27;  // tv < vpi?
    or.pred %p3, %p3, %p4;
    @%p3 bra CLR_REUSE_FLAG;
    div.u32 %r42, %r24, %r27;     // inst_c = tv / vpi
    mul.lo.u32 %r43, %r42, %r27;
    setp.ne.u32 %p3, %r43, %r24;  // (tv % vpi) != 0?
    @%p3 bra CLR_REUSE_FLAG;

    ld.global.nc.u32 %r44, [%rd14+0];  // bda_lo
    ld.global.nc.u32 %r45, [%rd14+4];  // bda_hi
    ld.global.nc.u32 %r46, [%rd14+8];  // byte_off
    ld.global.nc.u32 %r47, [%rd14+28]; // max_elem

    mov.b64 %rd15, {%r44, %r45};  // idx_bda
    setp.eq.u64 %p3, %rd15, 0;
    setp.gt.u32 %p4, %r27, %r47;
    or.pred %p3, %p3, %p4;
    @%p3 bra CLR_REUSE_FLAG;
    sub.u32 %r48, %r47, %r27;     // max_elem - vpi
    setp.gt.u32 %p3, %r28, %r48;  // first_idx > max_elem - vpi?
    @%p3 bra CLR_REUSE_FLAG;

    and.b32 %r49, %r40, 3;        // itype (0=u32, 1=u16, 3=u8)
    and.b32 %r50, %r40, 4;        // prestart
    setp.ne.u32 %p5, %r50, 0;     // %p5 = prestart
    setp.eq.u32 %p6, %r49, 1;
    setp.eq.u32 %p7, %r49, 3;
    selp.u32 %r51, 0xFFFF, 0xFFFFFFFF, %p6;
    selp.u32 %r51, 0xFF,   %r51,       %p7; // sent

    mov.u32 %r52, 0xFFFFFFFF;     // loc_min
    mov.u32 %r53, 0;              // loc_max
    mov.u32 %r54, 0;              // loc_sent

    @!%p6 bra SCAN_NON_U16;
    // v1.7 Hopper 4x ld.global.nc.v4.u32 + DPX vmin2/vmax2 SIMD scan (32 u16/lane = 1,024 u16/warp/iter, 4.14x faster on cold HBM3!)
    shr.u32 %r55, %r46, 1;
    add.u32 %r55, %r55, %r28;        // base_i = (byte_off >> 1) + first_idx
    mul.wide.u32 %rd16, %r55, 2;
    add.u64 %rd16, %rd15, %rd16;     // p_start = idx_bda + base_i * 2 (2B-aligned)
    mul.wide.u32 %rd17, %r27, 2;
    add.u64 %rd17, %rd16, %rd17;     // p_end = p_start + vpi * 2

    add.u64 %rd20, %rd16, 15;
    and.b64 %rd20, %rd20, 0xFFFFFFFFFFFFFFF0; // a0 = ceil16(p_start)
    and.b64 %rd21, %rd17, 0xFFFFFFFFFFFFFFF0; // a1 = floor16(p_end)

    setp.lt.u64 %p8, %rd20, %rd21;   // has 16B-aligned body?
    @%p8 bra U16_ALIGNED_BODY;

    // Tiny draw (< 16 u16s without full 16B chunk): 1-shot parallel u16 load across lanes
    mul.wide.u32 %rd22, %r12, 2;
    add.u64 %rd22, %rd16, %rd22;
    setp.ge.u64 %p9, %rd22, %rd17;
    @%p9 bra U16_DPX_REDUCE;
        ld.global.nc.u16 %r61, [%rd22];
        min.u32 %r52, %r52, %r61;
        max.u32 %r53, %r53, %r61;
    bra U16_DPX_REDUCE;

U16_ALIGNED_BODY:
    // Head scalar (< 8 u16s, lanes 0..7 in parallel)
    mul.wide.u32 %rd22, %r12, 2;
    add.u64 %rd23, %rd16, %rd22;
    setp.lt.u64 %p9, %rd23, %rd20;
    @!%p9 bra U16_TAIL_SCALAR;
        ld.global.nc.u16 %r61, [%rd23];
        min.u32 %r52, %r52, %r61;
        max.u32 %r53, %r53, %r61;
U16_TAIL_SCALAR:
    add.u64 %rd23, %rd21, %rd22;
    setp.lt.u64 %p9, %rd23, %rd17;
    @!%p9 bra U16_V4_INIT;
        ld.global.nc.u16 %r61, [%rd23];
        min.u32 %r52, %r52, %r61;
        max.u32 %r53, %r53, %r61;

U16_V4_INIT:
    sub.u64 %rd22, %rd21, %rd20;
    shr.u64 %rd22, %rd22, 4;
    cvt.u32.u64 %r56, %rd22;         // n_v4 = (a1 - a0) >> 4
    mov.u32 %r57, %r12;              // idx = lane
    mov.u32 %r70, 0xFFFFFFFF;        // min2_a
    mov.u32 %r71, 0;                 // max2_a
    mov.u32 %r72, 0xFFFFFFFF;        // min2_b
    mov.u32 %r73, 0;                 // max2_b

U16_V4_4X_LOOP:
    add.u32 %r58, %r57, 96;
    setp.ge.u32 %p8, %r58, %r56;
    @%p8 bra U16_V4_1X_LOOP;
    mul.wide.u32 %rd23, %r57, 16;
    add.u64 %rd23, %rd20, %rd23;
    ld.global.nc.v4.u32 {%r74, %r75, %r76, %r77}, [%rd23+0];
    ld.global.nc.v4.u32 {%r78, %r79, %r80, %r81}, [%rd23+512];
    ld.global.nc.v4.u32 {%r82, %r83, %r84, %r85}, [%rd23+1024];
    ld.global.nc.v4.u32 {%r86, %r87, %r88, %r89}, [%rd23+1536];
    vmin2.u32.u32.u32 %r70, %r70, %r74, %r70; vmax2.u32.u32.u32 %r71, %r71, %r74, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r75, %r72; vmax2.u32.u32.u32 %r73, %r73, %r75, %r73;
    vmin2.u32.u32.u32 %r70, %r70, %r76, %r70; vmax2.u32.u32.u32 %r71, %r71, %r76, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r77, %r72; vmax2.u32.u32.u32 %r73, %r73, %r77, %r73;
    vmin2.u32.u32.u32 %r70, %r70, %r78, %r70; vmax2.u32.u32.u32 %r71, %r71, %r78, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r79, %r72; vmax2.u32.u32.u32 %r73, %r73, %r79, %r73;
    vmin2.u32.u32.u32 %r70, %r70, %r80, %r70; vmax2.u32.u32.u32 %r71, %r71, %r80, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r81, %r72; vmax2.u32.u32.u32 %r73, %r73, %r81, %r73;
    vmin2.u32.u32.u32 %r70, %r70, %r82, %r70; vmax2.u32.u32.u32 %r71, %r71, %r82, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r83, %r72; vmax2.u32.u32.u32 %r73, %r73, %r83, %r73;
    vmin2.u32.u32.u32 %r70, %r70, %r84, %r70; vmax2.u32.u32.u32 %r71, %r71, %r84, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r85, %r72; vmax2.u32.u32.u32 %r73, %r73, %r85, %r73;
    vmin2.u32.u32.u32 %r70, %r70, %r86, %r70; vmax2.u32.u32.u32 %r71, %r71, %r86, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r87, %r72; vmax2.u32.u32.u32 %r73, %r73, %r87, %r73;
    vmin2.u32.u32.u32 %r70, %r70, %r88, %r70; vmax2.u32.u32.u32 %r71, %r71, %r88, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r89, %r72; vmax2.u32.u32.u32 %r73, %r73, %r89, %r73;
    add.u32 %r57, %r57, 128;
    bra U16_V4_4X_LOOP;

U16_V4_1X_LOOP:
    setp.ge.u32 %p8, %r57, %r56;
    @%p8 bra U16_V4_MERGE;
    mul.wide.u32 %rd23, %r57, 16;
    add.u64 %rd23, %rd20, %rd23;
    ld.global.nc.v4.u32 {%r74, %r75, %r76, %r77}, [%rd23+0];
    vmin2.u32.u32.u32 %r70, %r70, %r74, %r70; vmax2.u32.u32.u32 %r71, %r71, %r74, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r75, %r72; vmax2.u32.u32.u32 %r73, %r73, %r75, %r73;
    vmin2.u32.u32.u32 %r70, %r70, %r76, %r70; vmax2.u32.u32.u32 %r71, %r71, %r76, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r77, %r72; vmax2.u32.u32.u32 %r73, %r73, %r77, %r73;
    add.u32 %r57, %r57, 32;
    bra U16_V4_1X_LOOP;

U16_V4_MERGE:
    vmin2.u32.u32.u32 %r70, %r70, %r72, %r70;
    vmax2.u32.u32.u32 %r71, %r71, %r73, %r71;
    and.b32 %r74, %r70, 0xFFFF; shr.u32 %r75, %r70, 16; min.u32 %r74, %r74, %r75; min.u32 %r52, %r52, %r74;
    and.b32 %r74, %r71, 0xFFFF; shr.u32 %r75, %r71, 16; max.u32 %r74, %r74, %r75; max.u32 %r53, %r53, %r74;

U16_DPX_REDUCE:
    // Exact prestart check: 0xFFFF is the max u16! If gmax < 0xFFFF (99.9% of draws), 0 sentinels exist -> done at 4.14x speed!
    @!%p5 bra SCAN_REDUCE;
    redux.sync.max.u32 %r64, %r53, 0xffffffff;
    setp.ne.u32 %p8, %r64, 0xFFFF;
    @%p8 bra SCAN_REDUCE;
    // Rare sentinel (0xFFFF) actually present: exact scalar rescan excluding 0xFFFF!
    mov.u32 %r52, 0xFFFFFFFF;
    mov.u32 %r53, 0;
    mov.u32 %r54, 1;
    mov.u32 %r59, %r12;
U16_SENT_RESCAN:
    setp.ge.u32 %p8, %r59, %r27;
    @%p8 bra SCAN_REDUCE;
    mul.wide.u32 %rd23, %r59, 2;
    add.u64 %rd23, %rd16, %rd23;
    ld.global.nc.u16 %r61, [%rd23];
    setp.eq.u32 %p9, %r61, 0xFFFF;
    @!%p9 min.u32 %r52, %r52, %r61;
    @!%p9 max.u32 %r53, %r53, %r61;
    add.u32 %r59, %r59, 32;
    bra U16_SENT_RESCAN;

SCAN_NON_U16:
    mov.u32 %r59, %r12;           // i = lane
NON_U16_LOOP:
    setp.ge.u32 %p8, %r59, %r27;
    @%p8 bra SCAN_REDUCE;
    add.u32 %r60, %r28, %r59;     // elem = first_idx + i
    @!%p7 bra LD_U32_IDX;
        add.u32 %r60, %r60, %r46;
        cvt.u64.u32 %rd16, %r60;
        add.u64 %rd16, %rd15, %rd16;
        ld.global.nc.u8 %r61, [%rd16];
        bra UPD_NON_U16;
LD_U32_IDX:
        shl.b32 %r60, %r60, 2;
        add.u32 %r60, %r60, %r46;
        cvt.u64.u32 %rd16, %r60;
        add.u64 %rd16, %rd15, %rd16;
        ld.global.nc.u32 %r61, [%rd16];
UPD_NON_U16:
    setp.eq.u32 %p9, %r61, %r51; and.pred %p9, %p9, %p5;
    @%p9 mov.u32 %r54, 1;
    @!%p9 min.u32 %r52, %r52, %r61;
    @!%p9 max.u32 %r53, %r53, %r61;
    add.u32 %r59, %r59, 32;
    bra NON_U16_LOOP;

SCAN_REDUCE:
    // 1-cycle Hopper hardware warp reductions!
    redux.sync.min.u32 %r63, %r52, 0xffffffff; // gmin
    redux.sync.max.u32 %r64, %r53, 0xffffffff; // gmax
    redux.sync.or.b32  %r65, %r54, 0xffffffff; // gsent

    setp.ne.u32 %p8, %r12, 0;
    @%p8 bra STEAL_LOOP;

    // Lane 0: dynamic primitive-restart elimination
    setp.eq.u32 %p9, %r65, 0;
    and.pred %p9, %p9, %p5;       // prestart && !gsent
    @!%p9 bra CHK_PROFITABLE;
        and.b32 %r40, %r40, 0xFFFFFFFB; // fl &= ~4u
        ld.global.u32 %r66, [%rd8+28];  // mb[7]
        and.b32 %r66, %r66, 0xFFFFFFFD; // &= ~2u
        st.global.u32 [%rd8+28], %r66;

CHK_PROFITABLE:
    setp.le.u32 %p9, %r63, %r64;  // gmin <= gmax
    sub.u32 %r66, %r64, %r63;     // diff = gmax - gmin
    setp.lt.u32 %p10, %r66, %r27; // diff < vpi
    and.pred %p9, %p9, %p10;
    @!%p9 bra NOT_PROFITABLE;
    add.u32 %r67, %r66, 1;        // span = diff + 1
    shl.b32 %r68, %r67, 2;        // span * 4
    mul.lo.u32 %r69, %r27, 3;     // vpi * 3
    setp.lt.u32 %p9, %r68, %r69;  // span*4 < vpi*3
    @!%p9 bra NOT_PROFITABLE;

    // Profitable! Activate indexed VS vertex reuse!
    or.b32 %r40, %r40, 16;
    st.global.u32 [%rd14+12], %r28; // ib[3] = orig first_idx
    st.global.u32 [%rd14+16], %r40; // ib[4] = fl | 16
    st.global.u32 [%rd14+20], %r63; // ib[5] = gmin
    st.global.u32 [%rd14+24], %r67; // ib[6] = span
    mul.lo.u32 %r24, %r67, %r42;    // tv = span * inst_c
    mov.u32 %r27, %r67;             // vpi = span
    st.global.u32 [%rd9+12], 4;     // vs_ubo[3] = indexed = 4u
    st.global.u32 [%rd9+16], %r63;  // vs_ubo[4] = first_index = gmin
    bra STORE_DRAW_COUNTS_L0;

NOT_PROFITABLE:
    and.b32 %r40, %r40, 0xFFFFFFEF;
    st.global.u32 [%rd14+16], %r40;
    bra STORE_DRAW_COUNTS_L0;

CLR_REUSE_FLAG:
    setp.ne.u32 %p8, %r12, 0;
    @%p8 bra STEAL_LOOP;
    and.b32 %r66, %r40, 16;
    setp.eq.u32 %p9, %r66, 0;
    @%p9 bra STORE_DRAW_COUNTS_L0;
    and.b32 %r40, %r40, 0xFFFFFFEF;
    st.global.u32 [%rd14+16], %r40;
    bra STORE_DRAW_COUNTS_L0;

STORE_DRAW_COUNTS:
    setp.ne.u32 %p8, %r12, 0;
    @%p8 bra STEAL_LOOP;
STORE_DRAW_COUNTS_L0:
    max.u32 %r26, %r26, 1;        // max(tpi, 1)
    max.u32 %r27, %r27, 1;        // max(vpi, 1)
    st.global.u32 [%rd8+92],  %r24; // mb[23] = tv
    st.global.u32 [%rd8+96],  %r25; // mb[24] = tt
    st.global.u32 [%rd8+100], %r26; // mb[25] = tpi
    st.global.u32 [%rd8+104], %r27; // mb[26] = vpi
    bra STEAL_LOOP;

    // ------------------------------------------------------------------------
    // PHASE 2: Self-Resetting Last-CTA Completion Barrier (sync[5] at +20)
    // ------------------------------------------------------------------------
PHASE2_BARRIER:
    bar.sync 0;
    fence.acq_rel.gpu;
    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra P2_WAIT;
        add.u64 %rd19, %rd7, 20;  // &sync[5]
        atom.global.add.u32 %r14, [%rd19], 1;
        add.u32 %r14, %r14, 1;
        setp.eq.u32 %p2, %r14, %r3;
        selp.u32 %r15, 1, 0, %p2;
        st.shared.u32 [s_is_last], %r15;
        @!%p2 bra P2_WAIT;
            st.global.u32 [%rd7+16], 0; // reset sync[4]
            st.global.u32 [%rd7+20], 0; // reset sync[5]
            fence.acq_rel.gpu;
P2_WAIT:
    bar.sync 0;
    ld.shared.u32 %r15, [s_is_last];
    setp.eq.u32 %p1, %r15, 0;
    @%p1 bra EXIT;

    // ------------------------------------------------------------------------
    // PHASE 3 (Last CTA): 256-Thread 2-Barrier shfl.sync Dual Prefix Sum
    //   Compacts BOTH verts (vb, vert_prefix_end) AND tris (tb, tri_prefix_end)
    // ------------------------------------------------------------------------
    add.u32 %r16, %r2, 255;
    shr.u32 %r16, %r16, 8;        // per_t = (K + 255) >> 8
    mul.lo.u32 %r17, %r10, %r16;  // i0 = lid * per_t
    add.u32 %r18, %r17, %r16;
    min.u32 %r18, %r18, %r2;      // i1 = min(i0 + per_t, K)

    mov.u32 %r19, 0;              // sum_v
    mov.u32 %r20, 0;              // sum_t
    mov.u32 %r21, %r17;
P3_SUM_LOOP:
    setp.ge.u32 %p1, %r21, %r18;
    @%p1 bra P3_WARP_SCAN;
    add.u32 %r22, %r1, %r21;
    mul.wide.u32 %rd8, %r22, 128;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.u32 %r23, [%rd8+92]; // tv
    ld.global.u32 %r24, [%rd8+96]; // tt
    add.u32 %r19, %r19, %r23;
    add.u32 %r20, %r20, %r24;
    add.u32 %r21, %r21, 1;
    bra P3_SUM_LOOP;

P3_WARP_SCAN:
    // 5-step warp inclusive scan on inc_v (%r25) and inc_t (%r26)
    mov.u32 %r25, %r19;
    mov.u32 %r26, %r20;
    shfl.sync.up.b32 %r27|%p1, %r25, 1,  0, 0xffffffff; @%p1 add.u32 %r25, %r25, %r27;
    shfl.sync.up.b32 %r28|%p1, %r26, 1,  0, 0xffffffff; @%p1 add.u32 %r26, %r26, %r28;
    shfl.sync.up.b32 %r27|%p1, %r25, 2,  0, 0xffffffff; @%p1 add.u32 %r25, %r25, %r27;
    shfl.sync.up.b32 %r28|%p1, %r26, 2,  0, 0xffffffff; @%p1 add.u32 %r26, %r26, %r28;
    shfl.sync.up.b32 %r27|%p1, %r25, 4,  0, 0xffffffff; @%p1 add.u32 %r25, %r25, %r27;
    shfl.sync.up.b32 %r28|%p1, %r26, 4,  0, 0xffffffff; @%p1 add.u32 %r26, %r26, %r28;
    shfl.sync.up.b32 %r27|%p1, %r25, 8,  0, 0xffffffff; @%p1 add.u32 %r25, %r25, %r27;
    shfl.sync.up.b32 %r28|%p1, %r26, 8,  0, 0xffffffff; @%p1 add.u32 %r26, %r26, %r28;
    shfl.sync.up.b32 %r27|%p1, %r25, 16, 0, 0xffffffff; @%p1 add.u32 %r25, %r25, %r27;
    shfl.sync.up.b32 %r28|%p1, %r26, 16, 0, 0xffffffff; @%p1 add.u32 %r26, %r26, %r28;

    setp.eq.u32 %p1, %r12, 31;
    @!%p1 bra P3_WBAR;
        shl.b32 %r29, %r13, 2;
        mov.u32 %r30, s_wv; add.u32 %r30, %r30, %r29; st.shared.u32 [%r30], %r25;
        mov.u32 %r30, s_wt; add.u32 %r30, %r30, %r29; st.shared.u32 [%r30], %r26;
P3_WBAR:
    bar.sync 0;

    setp.ge.u32 %p1, %r10, 8;
    @%p1 bra P3_WBAR2;
        shl.b32 %r29, %r10, 2;
        mov.u32 %r30, s_wv; add.u32 %r30, %r30, %r29; ld.shared.u32 %r31, [%r30];
        mov.u32 %r30, s_wt; add.u32 %r30, %r30, %r29; ld.shared.u32 %r32, [%r30];
        mov.u32 %r33, %r31;
        mov.u32 %r34, %r32;
        shfl.sync.up.b32 %r35|%p2, %r33, 1, 0, 0x000000ff; @%p2 add.u32 %r33, %r33, %r35;
        shfl.sync.up.b32 %r36|%p2, %r34, 1, 0, 0x000000ff; @%p2 add.u32 %r34, %r34, %r36;
        shfl.sync.up.b32 %r35|%p2, %r33, 2, 0, 0x000000ff; @%p2 add.u32 %r33, %r33, %r35;
        shfl.sync.up.b32 %r36|%p2, %r34, 2, 0, 0x000000ff; @%p2 add.u32 %r34, %r34, %r36;
        shfl.sync.up.b32 %r35|%p2, %r33, 4, 0, 0x000000ff; @%p2 add.u32 %r33, %r33, %r35;
        shfl.sync.up.b32 %r36|%p2, %r34, 4, 0, 0x000000ff; @%p2 add.u32 %r34, %r34, %r36;
        sub.u32 %r37, %r33, %r31; // exclusive warp base v
        sub.u32 %r38, %r34, %r32; // exclusive warp base t
        mov.u32 %r30, s_bv; add.u32 %r30, %r30, %r29; st.shared.u32 [%r30], %r37;
        mov.u32 %r30, s_bt; add.u32 %r30, %r30, %r29; st.shared.u32 [%r30], %r38;
        setp.eq.u32 %p2, %r10, 7;
        @!%p2 bra P3_WBAR2;
            st.shared.u32 [s_tot_v], %r33;
            st.shared.u32 [s_tot_t], %r34;
P3_WBAR2:
    bar.sync 0;

    shl.b32 %r29, %r13, 2;
    mov.u32 %r30, s_bv; add.u32 %r30, %r30, %r29; ld.shared.u32 %r31, [%r30];
    mov.u32 %r30, s_bt; add.u32 %r30, %r30, %r29; ld.shared.u32 %r32, [%r30];
    add.u32 %r31, %r31, %r25; sub.u32 %r31, %r31, %r19; // my_v_off
    add.u32 %r32, %r32, %r26; sub.u32 %r32, %r32, %r20; // my_t_off

    mov.u32 %r21, %r17;
P3_WRITE_LOOP:
    setp.ge.u32 %p1, %r21, %r18;
    @%p1 bra P3_HDRS;
    add.u32 %r22, %r1, %r21;
    mul.wide.u32 %rd8, %r22, 128;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.u32 %r33, [%rd8+92];  // orig_tv
    ld.global.u32 %r34, [%rd8+96];  // orig_tt
    ld.global.u32 %r35, [%rd8+100]; // tpi
    ld.global.u32 %r36, [%rd8+104]; // vpi

    min.u32 %r37, %r31, %r4;      // vb = min(my_v_off, max_verts)
    min.u32 %r38, %r32, %r5;      // tb = min(my_t_off, max_tris)

    // Fast skip for already-culled draw (orig_tv == 0 && orig_tt == 0)
    or.b32 %r39, %r33, %r34;
    setp.ne.u32 %p2, %r39, 0;
    @%p2 bra P3_LIVE_DRAW;
        st.global.u32 [%rd8+108], %r37; // mb[27] = vb
        st.global.u32 [%rd8+112], %r38; // mb[28] = tb
        st.global.u32 [%rd8+116], %r38; // mb[29] = tb
        st.global.u32 [%rd8+120], %r37; // mb[30] = vb
        mov.u32 %r31, %r37;
        mov.u32 %r32, %r38;
        add.u32 %r21, %r21, 1;
        bra P3_WRITE_LOOP;

P3_LIVE_DRAW:
    mov.u32 %r40, %r33;           // tv
    mov.u32 %r41, %r34;           // tt
    sub.u32 %r42, %r4, %r37;      // max_v - vb
    sub.u32 %r43, %r5, %r38;      // max_t - tb
    setp.ge.u32 %p2, %r37, %r4;
    setp.gt.u32 %p3, %r40, %r42;  or.pred %p2, %p2, %p3;
    setp.ge.u32 %p3, %r38, %r5;   or.pred %p2, %p2, %p3;
    setp.gt.u32 %p3, %r41, %r43;  or.pred %p2, %p2, %p3;
    @%p2 mov.u32 %r40, 0;
    @%p2 mov.u32 %r41, 0;

    add.u32 %r31, %r37, %r40;     // vb + tv
    add.u32 %r32, %r38, %r41;     // tb + tt
    @%p2 st.global.u32 [%rd8+92], %r40;
    @%p2 st.global.u32 [%rd8+96], %r41;
    st.global.u32 [%rd8+108], %r37; // mb[27] = vb
    st.global.u32 [%rd8+112], %r38; // mb[28] = tb
    st.global.u32 [%rd8+116], %r32; // mb[29] = tb + tt
    st.global.u32 [%rd8+120], %r31; // mb[30] = vb + tv

    ld.global.nc.u32 %r44, [%rd8+12]; // vslot
    mul.wide.u32 %rd9, %r44, 256;
    add.u64 %rd9, %rd4, %rd9;
    st.global.u32 [%rd9+0],  %r40; // vs_ubo[0]  = tv
    st.global.u32 [%rd9+64], %r36; // vs_ubo[16] = vpi
    st.global.u32 [%rd9+76], %r37; // vs_ubo[19] = vb

    add.u32 %r21, %r21, 1;
    bra P3_WRITE_LOOP;

P3_HDRS:
    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra EXIT;
    ld.shared.u32 %r45, [s_tot_v];
    ld.shared.u32 %r46, [s_tot_t];
    min.u32 %r45, %r45, %r4;      // new_tot_v
    min.u32 %r46, %r46, %r5;      // new_tot_t
    st.global.u32 [%rd5+48], %r45; // disp_cmds[12]
    st.global.u32 [%rd5+52], %r46; // disp_cmds[13]
    add.u64 %rd10, %rd5, 16916;    // &disp_cmds[4229]
    st.global.u32 [%rd10+0], %r46; // 4229 = TOTAL_TRIS
    st.global.u32 [%rd10+4], %r45; // 4230 = TOTAL_VERTS

    add.u32 %r47, %r46, 63; shr.u32 %r47, %r47, 6; min.u32 %r47, %r47, 312; // bin_wgs
    add.u32 %r48, %r45, 63; shr.u32 %r48, %r48, 6; min.u32 %r48, %r48, 312; // vs_wgs
    setp.gt.u32 %p2, %r47, 0; selp.u32 %r49, 1, 0, %p2;
    setp.gt.u32 %p3, %r48, 0; selp.u32 %r50, 1, 0, %p3;
    add.u64 %rd10, %rd5, 16976;    // &disp_cmds[4244]
    st.global.v4.u32 [%rd10+0],  {%r47, %r49, %r49, 0};
    st.global.v4.u32 [%rd10+16], {%r48, %r50, %r50, 0};

EXIT:
    ret;
}
)PTX";

// ============================================================================
// PTX MODULE 2: hopper_painter_subtile_fine (sm_90a, PTX 8.2, 0 B .local)
//   4-Way 8x8 Sub-Tile Split (64 threads/CTA = 2 warps):
//   Saturates 64/78 SMs on 64x64 occlusion (4x tighter AABB + 4x faster reverse early-cull!)
// ============================================================================
static const char* kPtxPainterSubtileFine = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_painter_subtile_fine(
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
    .param .u64 p_vis,
    .param .u64 p_depth,
    .param .u64 p_sync,
    .param .u32 p_width,
    .param .u32 p_height,
    .param .u32 p_tiles_x,
    .param .u32 p_max_tris,
    .param .u32 p_flags,
    .param .u32 p_tiles_y,
    .param .f32 p_min_db,
    .param .f32 p_max_db,
    .param .u32 p_meta_idx
)
{
    .shared .align 16 .b8 s_e0[1024];     // 64 * 16B
    .shared .align 16 .b8 s_e1[1024];     // 64 * 16B
    .shared .align 16 .b8 s_e2[1024];     // 64 * 16B
    .shared .align 16 .b8 s_zinv[1024];   // 64 * 16B
    .shared .align 16 .b8 s_bbox[1024];   // 64 * 16B
    .shared .align 4  .u32 s_tid_tl[64];
    .shared .align 4  .u32 s_valid_cnt;
    .shared .align 4  .u32 s_wmin[2];
    .shared .align 4  .u32 s_tile_min;

    .reg .u64 %rd<16>;
    .reg .u32 %r<64>;
    .reg .f32 %f<48>;
    .reg .pred %p<20>;

    ld.param.u64 %rd1, [p_tris];
    ld.param.u64 %rd2, [p_tile_counts];
    ld.param.u64 %rd3, [p_tile_bins];
    ld.param.u64 %rd4, [p_vis];
    ld.param.u64 %rd5, [p_depth];
    ld.param.u64 %rd6, [p_sync];

    ld.param.u32 %r1, [p_width];
    ld.param.u32 %r2, [p_height];
    ld.param.u32 %r3, [p_tiles_x];
    ld.param.u32 %r4, [p_max_tris];
    ld.param.u32 %r5, [p_flags];
    ld.param.u32 %r6, [p_tiles_y];
    ld.param.f32 %f1, [p_min_db];
    ld.param.f32 %f2, [p_max_db];
    ld.param.u32 %r7, [p_meta_idx];

    mov.u32 %r8, %ctaid.x;        // 0 .. tiles_x*tiles_y*4 - 1
    shr.u32 %r9, %r8, 2;          // tile_id
    and.b32 %r10, %r8, 3;         // sub_q (0..3)
    div.u32 %r11, %r9, %r3;       // tile_y
    mul.lo.u32 %r12, %r11, %r3;
    sub.u32 %r12, %r9, %r12;      // tile_x

    mov.u32 %r13, %tid.x;         // lid (0..63)
    and.b32 %r14, %r13, 7;        // lx (0..7)
    shr.u32 %r15, %r13, 3;        // ly (0..7)
    and.b32 %r16, %r10, 1;        // qx (0..1)
    shr.u32 %r17, %r10, 1;        // qy (0..1)

    shl.b32 %r18, %r12, 4;        // tile_x * 16
    shl.b32 %r19, %r16, 3;        // qx * 8
    add.u32 %r18, %r18, %r19;     // sx0
    shl.b32 %r20, %r11, 4;        // tile_y * 16
    shl.b32 %r21, %r17, 3;        // qy * 8
    add.u32 %r20, %r20, %r21;     // sy0

    add.u32 %r22, %r18, %r14;     // px
    add.u32 %r23, %r20, %r15;     // py

    // Check total = min(tile_counts[tile_id], max_tris)
    mul.wide.u32 %rd7, %r9, 4;
    add.u64 %rd7, %rd2, %rd7;
    ld.global.u32 %r24, [%rd7];
    min.u32 %r24, %r24, %r4;      // total
    setp.eq.u32 %p1, %r24, 0;
    @%p1 bra CLEANUP_ONLY;

    setp.lt.u32 %p2, %r22, %r1;
    setp.lt.u32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;       // in_bounds
    mad.lo.u32 %r25, %r23, %r1, %r22; // pidx
    selp.u32 %r25, %r25, 0, %p2;

    // Depth bounds check (if flags & 262144)
    and.b32 %r26, %r5, 262144;
    setp.ne.u32 %p3, %r26, 0;
    mov.pred %p4, %p2;            // peel_active = in_bounds && db_ok
    @!%p3 bra LOAD_ORIG_VIS;
    @!%p2 bra LOAD_ORIG_VIS;
        mul.wide.u32 %rd8, %r25, 4;
        add.u64 %rd8, %rd5, %rd8;
        ld.global.f32 %f3, [%rd8];
        setp.ge.f32 %p5, %f3, %f1;
        setp.le.f32 %p6, %f3, %f2;
        and.pred %p4, %p5, %p6;

LOAD_ORIG_VIS:
    mov.u64 %rd9, 0xFFFFFFFFFFFFFFFF; // orig_vis
    @!%p2 bra INIT_BEST;
        mul.wide.u32 %rd8, %r25, 8;
        add.u64 %rd8, %rd4, %rd8;
        ld.global.u64 %rd9, [%rd8];
INIT_BEST:
    mov.u64 %rd10, %rd9;          // best
    setp.ne.u64 %p5, %rd10, 0xFFFFFFFFFFFFFFFF;
    and.pred %p5, %p5, %p2;
    cvt.u32.u64 %r27, %rd10;
    selp.u32 %r27, %r27, 0, %p5;  // best_tid

    cvt.rn.f32.u32 %f4, %r18;     // sx0_f
    cvt.rn.f32.u32 %f5, %r20;     // sy0_f
    add.f32 %f6, %f4, 0f41000000; // sx1_f = sx0 + 8.0
    add.f32 %f7, %f5, 0f41000000; // sy1_f = sy0 + 8.0
    cvt.rn.f32.u32 %f8, %r22; add.f32 %f8, %f8, 0f3F000000; // fx = px + 0.5
    cvt.rn.f32.u32 %f9, %r23; add.f32 %f9, %f9, 0f3F000000; // fy = py + 0.5

    mul.lo.u32 %r28, %r9, %r4;    // bin_base = tile_id * max_tris
    add.u32 %r29, %r24, 63;
    shr.u32 %r29, %r29, 6;        // n_batches = (total + 63) / 64

    // Compute initial subtile_min_tid via 1-cycle redux.sync.min.u32 across 2 warps
    mov.u32 %r30, 0;              // tile_min_tid
    setp.le.u32 %p5, %r29, 1;
    @%p5 bra REVERSE_LOOP_INIT;
        selp.u32 %r31, %r27, 0xFFFFFFFF, %p4;
        redux.sync.min.u32 %r32, %r31, 0xffffffff;
        shr.u32 %r33, %r13, 5;    // warp 0 or 1
        and.b32 %r34, %r13, 31;
        setp.eq.u32 %p6, %r34, 0;
        @!%p6 bra INIT_TMIN_BAR;
            shl.b32 %r35, %r33, 2;
            mov.u32 %r36, s_wmin; add.u32 %r36, %r36, %r35; st.shared.u32 [%r36], %r32;
INIT_TMIN_BAR:
        bar.sync 0;
        ld.shared.u32 %r35, [s_wmin];
        ld.shared.u32 %r36, [s_wmin+4];
        min.u32 %r30, %r35, %r36;

REVERSE_LOOP_INIT:
    mov.u32 %r37, 0;              // bi = 0
REVERSE_LOOP:
    setp.ge.u32 %p5, %r37, %r29;
    @%p5 bra WRITE_VIS;
    sub.u32 %r38, %r29, 1;
    sub.u32 %r38, %r38, %r37;
    shl.b32 %r38, %r38, 6;        // base = (n_batches - 1 - bi) * 64
    sub.u32 %r39, %r24, %r38;
    min.u32 %r39, %r39, 64;       // count = min(64, total - base)

    setp.eq.u32 %p5, %r13, 0;
    @%p5 st.shared.u32 [s_valid_cnt], 0;
    bar.sync 0;

    setp.ge.u32 %p5, %r13, %r39;
    @%p5 bra LOAD_DONE;

    add.u32 %r40, %r28, %r38;
    add.u32 %r40, %r40, %r13;
    mul.wide.u32 %rd8, %r40, 4;
    add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.u32 %r41, [%rd8]; // tid

    // Reverse painter_only early-cull BEFORE HBM3 TriSetup load!
    setp.lt.u32 %p5, %r41, %r30;
    @%p5 bra LOAD_DONE;

    mul.wide.u32 %rd11, %r41, 80;
    add.u64 %rd11, %rd1, %rd11;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd11+48]; // inv_area, minx, miny, maxx
    ld.global.nc.u32    %r42,                     [%rd11+76]; // idx.w
    and.b32 %r43, %r42, 0xFFFF;
    cvt.rn.f32.u32 %f14, %r43;    // maxy_f

    // Tight 8x8 sub-tile AABB overlap test BEFORE loading v0..v2!
    add.f32 %f15, %f13, 0f3F800000; // maxx + 1
    add.f32 %f16, %f14, 0f3F800000; // maxy + 1
    setp.le.f32 %p5, %f6, %f11;   // sx1 <= minx
    setp.gt.f32 %p6, %f4, %f15;   or.pred %p5, %p5, %p6; // sx0 > maxx + 1
    setp.le.f32 %p6, %f7, %f12;   or.pred %p5, %p5, %p6; // sy1 <= miny
    setp.gt.f32 %p6, %f5, %f16;   or.pred %p5, %p5, %p6; // sy0 > maxy + 1
    @%p5 bra LOAD_DONE;

    ld.global.nc.v4.f32 {%f17, %f18, %f19, %f20}, [%rd11+0];  // s0.x, s0.y, z0, invw0
    ld.global.nc.v4.f32 {%f21, %f22, %f23, %f24}, [%rd11+16]; // s1.x, s1.y, z1, invw1
    ld.global.nc.v4.f32 {%f25, %f26, %f27, %f28}, [%rd11+32]; // s2.x, s2.y, z2, invw2

    // Build IEEE-754 watertight canonical edges & top-left flags (exact match to smrast_fine.comp::make_edge)
    sub.f32 %f29, %f25, %f21; sub.f32 %f30, %f26, %f22; // d0 = s2 - s1
    sub.f32 %f31, %f17, %f25; sub.f32 %f32, %f18, %f26; // d1 = s0 - s2
    sub.f32 %f33, %f21, %f17; sub.f32 %f34, %f22, %f18; // d2 = s1 - s0

    // is_top_left(d): (d.y < 0.0) || (d.y == 0.0 && d.x > 0.0)
    setp.lt.f32 %p6, %f30, 0f00000000; setp.eq.f32 %p7, %f30, 0f00000000; setp.gt.f32 %p8, %f29, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.u32 %r44, 0x20000000, 0, %p6;
    setp.lt.f32 %p6, %f32, 0f00000000; setp.eq.f32 %p7, %f32, 0f00000000; setp.gt.f32 %p8, %f31, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.u32 %r45, 0x40000000, 0, %p6; or.b32 %r44, %r44, %r45;
    setp.lt.f32 %p6, %f34, 0f00000000; setp.eq.f32 %p7, %f34, 0f00000000; setp.gt.f32 %p8, %f33, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.u32 %r45, 0x80000000, 0, %p6; or.b32 %r44, %r44, %r45;
    and.b32 %r45, %r41, 0x0FFFFFFF;
    or.b32 %r44, %r44, %r45;      // packed tid_tl

    atom.shared.add.u32 %r46, [s_valid_cnt], 1;
    shl.b32 %r47, %r46, 4;        // slot * 16

    // Canonical edge 0: make_edge(s1, s2)
    setp.lt.f32 %p6, %f22, %f26; setp.eq.f32 %p7, %f22, %f26; setp.lt.f32 %p8, %f21, %f25; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    sub.f32 %f35, %f21, %f25; neg.f32 %f35, %f35;
    sub.f32 %f36, %f22, %f26; neg.f32 %f36, %f36;
    selp.f32 %f37, %f21, %f25, %p6; selp.f32 %f38, %f22, %f26, %p6;
    selp.f32 %f39, %f29, %f35, %p6; selp.f32 %f40, %f30, %f36, %p6;
    mov.u32 %r48, s_e0;   add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f37, %f38, %f39, %f40};

    // Canonical edge 1: make_edge(s2, s0)
    setp.lt.f32 %p6, %f26, %f18; setp.eq.f32 %p7, %f26, %f18; setp.lt.f32 %p8, %f25, %f17; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    sub.f32 %f35, %f25, %f17; neg.f32 %f35, %f35;
    sub.f32 %f36, %f26, %f18; neg.f32 %f36, %f36;
    selp.f32 %f37, %f25, %f17, %p6; selp.f32 %f38, %f26, %f18, %p6;
    selp.f32 %f39, %f31, %f35, %p6; selp.f32 %f40, %f32, %f36, %p6;
    mov.u32 %r48, s_e1;   add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f37, %f38, %f39, %f40};

    // Canonical edge 2: make_edge(s0, s1)
    setp.lt.f32 %p6, %f18, %f22; setp.eq.f32 %p7, %f18, %f22; setp.lt.f32 %p8, %f17, %f21; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    sub.f32 %f35, %f17, %f21; neg.f32 %f35, %f35;
    sub.f32 %f36, %f18, %f22; neg.f32 %f36, %f36;
    selp.f32 %f37, %f17, %f21, %p6; selp.f32 %f38, %f18, %f22, %p6;
    selp.f32 %f39, %f33, %f35, %p6; selp.f32 %f40, %f34, %f36, %p6;
    mov.u32 %r48, s_e2;   add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f37, %f38, %f39, %f40};

    mov.u32 %r48, s_zinv; add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f19, %f23, %f27, %f10};
    mov.u32 %r48, s_bbox; add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f11, %f12, %f15, %f16};
    shl.b32 %r47, %r46, 2;
    mov.u32 %r48, s_tid_tl; add.u32 %r48, %r48, %r47; st.shared.u32 [%r48], %r44;

LOAD_DONE:
    bar.sync 0;
    ld.shared.u32 %r49, [s_valid_cnt];
    setp.eq.u32 %p5, %r49, 0;
    @%p5 bra NEXT_BATCH_NO_BAR;

    @!%p4 bra AFTER_PIXEL_LOOP;
    mov.u32 %r50, 0;              // k = 0
PIXEL_LOOP:
    setp.ge.u32 %p5, %r50, %r49;
    @%p5 bra AFTER_PIXEL_LOOP;
    shl.b32 %r51, %r50, 2;
    mov.u32 %r52, s_tid_tl; add.u32 %r52, %r52, %r51; ld.shared.u32 %r53, [%r52];
    and.b32 %r54, %r53, 0x0FFFFFFF; // tid
    setp.lt.u32 %p6, %r54, %r27;  // tid < best_tid -> skip BEFORE bbox/edge!
    @%p6 bra NEXT_TRI;

    shl.b32 %r51, %r50, 4;
    mov.u32 %r52, s_bbox; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    setp.lt.f32 %p6, %f8, %f35;
    setp.gt.f32 %p7, %f8, %f37; or.pred %p6, %p6, %p7;
    setp.lt.f32 %p7, %f9, %f36; or.pred %p6, %p6, %p7;
    setp.gt.f32 %p7, %f9, %f38; or.pred %p6, %p6, %p7;
    @%p6 bra NEXT_TRI;

    mov.u32 %r52, s_e0; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    sub.f32 %f39, %f9, %f36; sub.f32 %f40, %f8, %f35;
    mul.f32 %f41, %f37, %f39; neg.f32 %f42, %f38; fma.rn.f32 %f41, %f42, %f40, %f41; // e0
    and.b32 %r55, %r53, 0x20000000; setp.ne.u32 %p6, %r55, 0;
    setp.lt.f32 %p7, %f41, 0f00000000; setp.le.f32 %p8, %f41, 0f00000000;
    selp.u32 %r56, 1, 0, %p7; selp.u32 %r57, 1, 0, %p8; selp.u32 %r56, %r56, %r57, %p6;
    setp.ne.u32 %p6, %r56, 0; @%p6 bra NEXT_TRI;

    mov.u32 %r52, s_e1; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    sub.f32 %f39, %f9, %f36; sub.f32 %f40, %f8, %f35;
    mul.f32 %f43, %f37, %f39; neg.f32 %f42, %f38; fma.rn.f32 %f43, %f42, %f40, %f43; // e1
    and.b32 %r55, %r53, 0x40000000; setp.ne.u32 %p6, %r55, 0;
    setp.lt.f32 %p7, %f43, 0f00000000; setp.le.f32 %p8, %f43, 0f00000000;
    selp.u32 %r56, 1, 0, %p7; selp.u32 %r57, 1, 0, %p8; selp.u32 %r56, %r56, %r57, %p6;
    setp.ne.u32 %p6, %r56, 0; @%p6 bra NEXT_TRI;

    mov.u32 %r52, s_e2; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    sub.f32 %f39, %f9, %f36; sub.f32 %f40, %f8, %f35;
    mul.f32 %f44, %f37, %f39; neg.f32 %f42, %f38; fma.rn.f32 %f44, %f42, %f40, %f44; // e2
    and.b32 %r55, %r53, 0x80000000; setp.ne.u32 %p6, %r55, 0;
    setp.lt.f32 %p7, %f44, 0f00000000; setp.le.f32 %p8, %f44, 0f00000000;
    selp.u32 %r56, 1, 0, %p7; selp.u32 %r57, 1, 0, %p8; selp.u32 %r56, %r56, %r57, %p6;
    setp.ne.u32 %p6, %r56, 0; @%p6 bra NEXT_TRI;

    // Depth clamp & NaN check (matches smrast_fine.comp lines 578-582)
    mov.u32 %r52, s_zinv; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    mul.f32 %f39, %f41, %f38;     // l0
    mul.f32 %f40, %f43, %f38;     // l1
    sub.f32 %f42, 0f3F800000, %f39; sub.f32 %f42, %f42, %f40; // l2
    mul.f32 %f45, %f39, %f35;
    fma.rn.f32 %f45, %f40, %f36, %f45;
    fma.rn.f32 %f45, %f42, %f37, %f45;
    max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000;
    setp.ge.f32 %p6, %f45, 0f00000000;
    setp.le.f32 %p7, %f45, 0f3F800000;
    and.pred %p6, %p6, %p7;
    @!%p6 bra NEXT_TRI;

    // cand = (uint64_t(~tid) << 32) | uint64_t(tid)
    not.b32 %r58, %r54;
    mov.b64 %rd12, {%r54, %r58};
    setp.lt.u64 %p6, %rd12, %rd10;
    @!%p6 bra NEXT_TRI;
        mov.u64 %rd10, %rd12;
        mov.u32 %r27, %r54;       // best_tid = tid

NEXT_TRI:
    add.u32 %r50, %r50, 1;
    bra PIXEL_LOOP;

AFTER_PIXEL_LOOP:
    // Inter-batch subtile_min_tid tightening via 1-cycle redux.sync.min.u32!
    add.u32 %r58, %r37, 1;
    setp.ge.u32 %p5, %r58, %r29;
    @%p5 bra NEXT_BATCH_NO_BAR;
        selp.u32 %r31, %r27, 0xFFFFFFFF, %p4;
        redux.sync.min.u32 %r32, %r31, 0xffffffff;
        shr.u32 %r33, %r13, 5;
        and.b32 %r34, %r13, 31;
        setp.eq.u32 %p6, %r34, 0;
        @!%p6 bra UPD_TMIN_BAR;
            shl.b32 %r35, %r33, 2;
            mov.u32 %r36, s_wmin; add.u32 %r36, %r36, %r35; st.shared.u32 [%r36], %r32;
UPD_TMIN_BAR:
        bar.sync 0;
        ld.shared.u32 %r35, [s_wmin];
        ld.shared.u32 %r36, [s_wmin+4];
        min.u32 %r35, %r35, %r36;
        max.u32 %r30, %r30, %r35;

NEXT_BATCH_NO_BAR:
    add.u32 %r37, %r37, 1;
    bra REVERSE_LOOP;

WRITE_VIS:
    @!%p2 bra CLEANUP_ONLY;
    setp.eq.u64 %p5, %rd10, %rd9;
    @%p5 bra CLEANUP_ONLY;
        mul.wide.u32 %rd8, %r25, 8;
        add.u64 %rd8, %rd4, %rd8;
        st.global.u64 [%rd8], %rd10;

CLEANUP_ONLY:
    // Race-free 4-CTA tile cleanup using sync[64 + tile_id] (offset 256 + tile_id*4)!
    bar.sync 0;
    setp.ne.u32 %p5, %r13, 0;
    @%p5 bra EXIT;
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd13, %rd6, %rd13;
    add.u64 %rd13, %rd13, 256;    // &sync[64 + tile_id]
    atom.global.acq_rel.gpu.add.u32 %r59, [%rd13], 1;
    setp.ne.u32 %p5, %r59, 3;     // 4th (last) sub-tile CTA?
    @%p5 bra EXIT;
        st.global.u32 [%rd13], 0; // reset sync counter for next draw
        st.global.u32 [%rd7], 0;  // tile_counts[tile_id] = 0
        and.b32 %r60, %r5, 32768; // direct_2d?
        setp.ne.u32 %p6, %r60, 0;
        @%p6 bra EXIT;
            add.u32 %r61, %r7, 8;
            add.u32 %r61, %r61, %r9; // flag_idx = meta_idx + 8 + tile_id
            mul.wide.u32 %rd14, %r61, 4;
            add.u64 %rd14, %rd2, %rd14;
            st.global.u32 [%rd14], 0;

EXIT:
    ret;
}
)PTX";

// ============================================================================
// C++ LIFECYCLE & DISPATCH HOOKS
// ============================================================================
namespace {
static bool compile_v17_module(SmDevice* dev, const char* name, const char* ptx, VkCuModuleNVX* out_mod) {
    VkCuModuleCreateInfoNVX ci{VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX, nullptr, strlen(ptx) + 1, ptx};
    VkResult r = dev->fn.CreateCuModuleNVX(dev->real_dev, &ci, nullptr, out_mod);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[SmRast-Hopper] vkCreateCuModuleNVX(%s) failed: %d\n", name, (int)r);
        if (dev->hopper.libcuda_dl) {
            using CuModFn = int(*)(void**, const void*, unsigned, int*, void**);
            auto pMod = (CuModFn)dlsym(dev->hopper.libcuda_dl, "cuModuleLoadDataEx");
            if (pMod) {
                char ebuf[4096] = {0};
                int opts[2] = {5 /* ERROR_LOG_BUFFER */, 6 /* ERROR_LOG_BUFFER_SIZE_BYTES */};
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

bool sm_hopper_init_v17(SmDevice* dev) {
    auto& H = dev->hopper;
    if (!dev->fn.CreateCuModuleNVX || !dev->fn.CreateCuFunctionNVX || !dev->fn.CmdCuLaunchKernelNVX) return false;
    bool ok1 = false, ok2 = false;
    if (compile_v17_module(dev, "fused_indprep_idxscan", kPtxFusedIndPrepIdxScan, &H.mod_fused_ip)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_fused_ip, "hopper_fused_indprep_idxscan"};
        ok1 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_fused_ip) == VK_SUCCESS);
    }
    if (compile_v17_module(dev, "painter_subtile_fine", kPtxPainterSubtileFine, &H.mod_painter_sub)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_painter_sub, "hopper_painter_subtile_fine"};
        ok2 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_painter_sub) == VK_SUCCESS);
    }
    return ok1 || ok2;
}

void sm_hopper_destroy_v17(SmDevice* dev) {
    auto& H = dev->hopper;
    if (H.fn_fused_ip && dev->fn.DestroyCuFunctionNVX) {
        dev->fn.DestroyCuFunctionNVX(dev->real_dev, H.fn_fused_ip, nullptr);
        H.fn_fused_ip = VK_NULL_HANDLE;
    }
    if (H.mod_fused_ip && dev->fn.DestroyCuModuleNVX) {
        dev->fn.DestroyCuModuleNVX(dev->real_dev, H.mod_fused_ip, nullptr);
        H.mod_fused_ip = VK_NULL_HANDLE;
    }
    if (H.fn_painter_sub && dev->fn.DestroyCuFunctionNVX) {
        dev->fn.DestroyCuFunctionNVX(dev->real_dev, H.fn_painter_sub, nullptr);
        H.fn_painter_sub = VK_NULL_HANDLE;
    }
    if (H.mod_painter_sub && dev->fn.DestroyCuModuleNVX) {
        dev->fn.DestroyCuModuleNVX(dev->real_dev, H.mod_painter_sub, nullptr);
        H.mod_painter_sub = VK_NULL_HANDLE;
    }
}

bool sm_hopper_try_fused_indprep_idxscan(SmCommandBuffer* scb,
                                         uint32_t meta_base,
                                         uint32_t K,
                                         uint32_t max_verts,
                                         uint32_t max_tris,
                                         uint32_t meta_idx,
                                         uint32_t num_ws_vs_runs,
                                         uint32_t nanite_topo_packed,
                                         uint32_t mode_flags) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    auto& R = dev->rast;
    static const bool kNoFusedIp = (getenv("SMRAST_HOPPER_NO_FUSED_IP") != nullptr);
    if (kNoFusedIp || !H.ready || !H.fn_fused_ip || H.sync_bda == 0 || K == 0u || K > 2048u) return false;
    if (R.mega_meta_bda == 0 || R.mega_ind_bda_bda == 0 || R.vs_ubo_bda == 0 ||
        R.ind_disp_bda == 0 || R.tile_count_bda == 0) return false;
    if ((mode_flags & 1u) != 0u && R.mega_idx_bda == 0) return false;

    uint32_t max_ctas = std::max(1u, H.sm_count * 2u);
    uint32_t num_ctas = std::clamp<uint32_t>((K + 3u) / 4u, 1u, max_ctas);
    uint64_t mega_idx_bda = ((mode_flags & 1u) != 0u) ? R.mega_idx_bda : 0ULL;

    const void* params[] = {
        &R.mega_meta_bda, &mega_idx_bda, &R.mega_ind_bda_bda, &R.vs_ubo_bda,
        &R.ind_disp_bda, &R.tile_count_bda, &H.sync_bda,
        &meta_base, &K, &num_ctas, &max_verts, &max_tris, &meta_idx,
        &num_ws_vs_runs, &nanite_topo_packed, &mode_flags
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_fused_ip,
                         num_ctas, 1, 1, 256, 1, 1, 0, 16, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.fused_indprep_idxscan.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_painter_subtile_fine(SmCommandBuffer* scb,
                                        uint64_t tris_bda,
                                        uint64_t tile_counts_bda,
                                        uint64_t tile_bins_bda,
                                        uint64_t vis_bda,
                                        uint64_t depth_bda,
                                        uint32_t W, uint32_t H_px,
                                        uint32_t tx, uint32_t ty,
                                        uint32_t max_tris_per_tile,
                                        uint32_t flags,
                                        uint32_t flags2,
                                        float min_db, float max_db,
                                        uint32_t meta_idx) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    static const bool kNoSubPainter = (getenv("SMRAST_HOPPER_NO_SUB_PAINTER") != nullptr);
    if (kNoSubPainter || !H.ready || !H.fn_painter_sub || H.sync_bda == 0) return false;
    uint32_t num_tiles = tx * ty;
    if (num_tiles == 0u || num_tiles > 64u) return false; // sync[64..127] holds up to 64 tiles (e.g. 64x64=16 tiles, 128x128=64 tiles!)
    if ((flags & 65536u) != 0u) return false; // not small_tri_direct
    if ((flags2 & (2u | 2048u | 4096u | 65536u)) != 0u) return false; // not blend_order / fused_dep / nanite_cls
    if ((flags2 >> 16u) != 0u) return false; // not peel_out_hdr
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 || vis_bda == 0) return false;
    if ((flags & 262144u) != 0u && depth_bda == 0) return false;

    uint32_t grid_ctas = num_tiles * 4u; // 4x 8x8 sub-tile CTAs per 16x16 tile -> 64 CTAs for 64x64!
    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda, &H.sync_bda,
        &W, &H_px, &tx, &max_tris_per_tile, &flags, &ty, &min_db, &max_db, &meta_idx
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_painter_sub,
                         grid_ctas, 1, 1, 64, 1, 1, 0, 15, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.painter_subtile_fine.fetch_add(1, std::memory_order_relaxed);
    return true;
}
