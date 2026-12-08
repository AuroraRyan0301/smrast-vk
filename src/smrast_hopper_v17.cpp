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
    .param .u64 p_idx_cache,
    .param .u64 p_idx_snap,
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

    .reg .u64 %rd<32>;
    .reg .u32 %r<112>;
    .reg .pred %p<26>;

    ld.param.u64 %rd1, [p_mega_meta];
    ld.param.u64 %rd2, [p_mega_idx];
    ld.param.u64 %rd3, [p_mega_ind_bda];
    ld.param.u64 %rd4, [p_vs_ubo];
    ld.param.u64 %rd5, [p_disp_cmds];
    ld.param.u64 %rd6, [p_tile_counts];
    ld.param.u64 %rd7, [p_sync];
    ld.param.u64 %rd26, [p_idx_cache];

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
    setp.ge.u32 %p1, %r10, 36;
    @%p1 bra P0_WS;
        and.b32 %r15, %r10, 3;
        setp.eq.u32 %p2, %r15, 1;
        setp.eq.u32 %p3, %r15, 2;
        or.pred %p2, %p2, %p3;
        selp.u32 %r16, 1, 0, %p2;
        add.u32 %r15, %r10, 4184;
        mul.wide.u32 %rd8, %r15, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r16;
        setp.ge.u32 %p2, %r10, 32;
        @%p2 bra P0_WS;
        add.u32 %r15, %r10, 4832;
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
    min.u32 %r14, %r14, 128;
    shr.u32 %r15, %r8, 8;
    and.b32 %r15, %r15, 15;       // nlay
    min.u32 %r15, %r15, 6;
    shr.u32 %r22, %r8, 12;
    and.b32 %r22, %r22, 15;       // novf (0..8)
    min.u32 %r22, %r22, 8;
    max.u32 %r23, %r15, 1;        // ovf_nlay = max(nlay, 1)
    shl.b32 %r16, %r14, 2;        // M * 4 (up to 512)
    mov.u32 %r21, %r10;           // w = lid
P0_HDR_LOOP:
    setp.ge.u32 %p1, %r21, %r16;
    @%p1 bra P0_D2M;
        and.b32 %r17, %r21, 3;
        setp.eq.u32 %p2, %r17, 1;
        setp.eq.u32 %p3, %r17, 2;
        or.pred %p2, %p2, %p3;
        selp.u32 %r18, 1, 0, %p2;
        add.u32 %r17, %r21, 5120;
        mul.wide.u32 %rd8, %r17, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r18;
        mov.u32 %r19, 1;          // lay = 1
P0_LAY_LOOP:
        setp.ge.u32 %p2, %r19, %r15;
        @%p2 bra P0_OVF_INIT;
        sub.u32 %r20, %r19, 1;
        shl.b32 %r20, %r20, 9;    // (lay - 1) * 512
        add.u32 %r20, %r20, 6144;
        add.u32 %r20, %r20, %r21;
        mul.wide.u32 %rd8, %r20, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r18;
        add.u32 %r19, %r19, 1;
        bra P0_LAY_LOOP;
P0_OVF_INIT:
        setp.eq.u32 %p2, %r22, 0;
        @%p2 bra P0_HDR_NEXT;
        mov.u32 %r24, 0;          // r = 0..novf-1
P0_OVF_RLOOP:
        setp.ge.u32 %p2, %r24, %r22;
        @%p2 bra P0_HDR_NEXT;
        mul.lo.u32 %r25, %r24, 3072;
        add.u32 %r25, %r25, 8704;
        add.u32 %r25, %r25, %r21;
        mov.u32 %r19, 0;          // lay = 0..ovf_nlay-1
P0_OVF_LLOOP:
        setp.ge.u32 %p2, %r19, %r23;
        @%p2 bra P0_OVF_RNEXT;
        shl.b32 %r20, %r19, 9;
        add.u32 %r20, %r20, %r25;
        mul.wide.u32 %rd8, %r20, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r18;
        add.u32 %r19, %r19, 1;
        bra P0_OVF_LLOOP;
P0_OVF_RNEXT:
        add.u32 %r24, %r24, 1;
        bra P0_OVF_RLOOP;
P0_HDR_NEXT:
        add.u32 %r21, %r21, 256;
        bra P0_HDR_LOOP;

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
    and.b32 %r21, %r21, 127;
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

    // Zero-atomic 1-warp-per-draw static assignment when K <= num_ctas * 8;
    // 4-draw chunked stealing otherwise (4x less global atomic contention!)
    shl.b32 %r92, %r3, 3;         // num_warps = num_ctas * 8
    setp.le.u32 %p22, %r2, %r92;  // static_assign
    @!%p22 bra INIT_DYN_STEAL;
        shl.b32 %r90, %r11, 3;
        add.u32 %r90, %r90, %r13; // cur_d = cta_id * 8 + warp
        add.u32 %r91, %r90, 1;
        min.u32 %r91, %r91, %r2;  // end_d = min(cur_d + 1, K)
        bra STEAL_LOOP;
INIT_DYN_STEAL:
    mov.u32 %r90, 0;
    mov.u32 %r91, 0;

STEAL_LOOP:
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p1, %r90, %r91;
    @%p1 bra HAVE_DRAW;
    @%p22 bra PHASE2_BARRIER;
    mov.u32 %r90, 0;
    setp.eq.u32 %p1, %r12, 0;
    @%p1 atom.global.add.u32 %r90, [%rd18], 4;
    shfl.sync.idx.b32 %r90, %r90, 0, 31, 0xffffffff;
    setp.ge.u32 %p1, %r90, %r2;
    @%p1 bra PHASE2_BARRIER;
    add.u32 %r91, %r90, 4;
    min.u32 %r91, %r91, %r2;
HAVE_DRAW:
    mov.u32 %r14, %r90;
    add.u32 %r90, %r90, 1;

    add.u32 %r15, %r1, %r14;      // slot = meta_base + d
    mul.wide.u32 %rd8, %r15, 128;
    add.u64 %rd8, %rd1, %rd8;     // mb = mega_meta + slot*128

    // Load words 0..5 of SmMegaDrawMeta
    ld.global.nc.v4.u32 {%r16, %r17, %r18, %r19}, [%rd8+0];  // ind_w, cnt_w, d_idx, vslot
    ld.global.nc.v2.u32 {%r20, %r21},             [%rd8+16]; // is_idx, topo_packed

    mul.wide.u32 %rd9, %r19, 256;
    add.u64 %rd9, %rd4, %rd9;     // vs_ubo_slot_ptr = vs_ubo + vslot*256

    setp.eq.u32 %p2, %r16, 0xFFFFFFFF; // is_direct?
    not.pred %p15, %p2;                 // %p15 = is_indirect (live across Phase 1!)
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

    // Culled indirect draw: write vs_ubo[0] = 0 immediately; live indirect vs_ubo writes
    // are deferred to STORE_DRAW_COUNTS_L0 AFTER idx_cache probe so fence.acq_rel.gpu
    // never stalls waiting for 4 global vs_ubo stores to drain to L2, and vs_ubo[4] is written once!
    setp.ne.u32 %p3, %r12, 0;
    @%p3 bra AFTER_IND_PARSE;
    setp.eq.u32 %p3, %r24, 0;
    @%p3 st.global.u32 [%rd9+0], 0;

AFTER_IND_PARSE:
    // Culled indirect draw (tv == 0): skip mega_idx load/store completely!
    setp.eq.u32 %p3, %r24, 0;
    @%p3 bra STORE_DRAW_COUNTS;

    // ------------------------------------------------------------------------
    // Fused In-Warp BDA Index Scan + Lock-Free L2 Static Index-Scan Cache!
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

    // Lock-free 2-way L2-resident static index-scan cache (65,536 x 32B = 2 MB pure DEVICE_LOCAL)
    ld.global.nc.u32 %r92, [%rd14+24]; // cache_gen passed in ib[6] (0 = bypass; bit31=1 -> GPU chunk snapshot!)
    and.b32 %r95, %r92, 0x80000000;
    setp.ne.u32 %p8, %r95, 0;
    @!%p8 bra SNAP_GEN_DONE;
        setp.ne.u32 %p8, %r12, 0;
        @%p8 bra SNAP_GEN_BCAST;
            ld.param.u64 %rd27, [p_idx_snap];
            setp.eq.u64 %p9, %rd27, 0;
            @%p9 mov.u32 %r92, 0;
            @%p9 bra SNAP_GEN_BCAST;
            shr.u32 %r96, %r92, 6; and.b32 %r96, %r96, 0x3FFF;
            and.b32 %r97, %r92, 63;
            selp.u32 %r95, 1, 2, %p6;
            selp.u32 %r95, 0, %r95, %p7;
            cvt.u64.u32 %rd28, %r28; shl.b64 %rd28, %rd28, %r95;
            cvt.u64.u32 %rd29, %r46; add.u64 %rd28, %rd28, %rd29;
            cvt.u64.u32 %rd29, %r27; shl.b64 %rd29, %rd29, %r95;
            add.u64 %rd29, %rd28, %rd29; sub.u64 %rd29, %rd29, 1;
            shr.u64 %rd28, %rd28, %r97; cvt.u32.u64 %r98, %rd28; min.u32 %r98, %r98, 63;
            shr.u64 %rd29, %rd29, %r97; cvt.u32.u64 %r99, %rd29; min.u32 %r99, %r99, 63;
            mul.wide.u32 %rd28, %r96, 256; add.u64 %rd27, %rd27, %rd28;
            setp.ne.u32 %p9, %r98, %r99;
            @%p9 bra SNAP_MULTI_CHUNK;
                mul.wide.u32 %rd28, %r98, 4; add.u64 %rd28, %rd27, %rd28;
                ld.global.nc.u32 %r92, [%rd28];
                bra SNAP_MIX_BDA;
SNAP_MULTI_CHUNK:
            mov.u32 %r100, 2166136261;
            mov.u32 %r101, %r98;
SNAP_MC_LOOP:
            setp.gt.u32 %p9, %r101, %r99; @%p9 bra SNAP_MC_DONE;
            mul.wide.u32 %rd28, %r101, 4; add.u64 %rd28, %rd27, %rd28;
            ld.global.nc.u32 %r102, [%rd28];
            setp.eq.u32 %p9, %r102, 0;
            @%p9 mov.u32 %r92, 0;
            @%p9 bra SNAP_GEN_BCAST;
            xor.b32 %r100, %r100, %r102;
            mul.lo.u32 %r100, %r100, 16777619;
            add.u32 %r101, %r101, 1;
            bra SNAP_MC_LOOP;
SNAP_MC_DONE:
            and.b32 %r100, %r100, 0x7FFFFFFF;
            setp.eq.u32 %p9, %r100, 0;
            selp.u32 %r92, 1, %r100, %p9;
SNAP_MIX_BDA:
            setp.eq.u32 %p9, %r92, 0; @%p9 bra SNAP_GEN_BCAST;
            ld.global.nc.u32 %r100, [%rd14+20];
            setp.eq.u32 %p9, %r100, 0; @%p9 bra SNAP_GEN_BCAST;
            mul.lo.u32 %r101, %r92, 0x9E3779B1;
            mul.lo.u32 %r102, %r100, 0x85EBCA6B;
            xor.b32 %r92, %r101, %r102;
            and.b32 %r92, %r92, 0x7FFFFFFF;
            setp.eq.u32 %p9, %r92, 0;
            selp.u32 %r92, 1, %r92, %p9;
SNAP_GEN_BCAST:
        shfl.sync.idx.b32 %r92, %r92, 0, 31, 0xffffffff;
SNAP_GEN_DONE:
    setp.ne.u32 %p23, %r92, 0;
    setp.ne.u64 %p8, %rd26, 0;        and.pred %p23, %p23, %p8;
    setp.ge.u32 %p8, %r27, 32;        and.pred %p23, %p23, %p8;
    setp.lt.u32 %p8, %r27, 0x10000000; and.pred %p23, %p23, %p8;
    mov.u32 %r93, 1; // s0 (odd = busy/unprobed)
    mov.u32 %r94, 1; // s1
    mov.u32 %r104, 0; // stale_mask (bit0=way0 stale, bit1=way1 stale)
    @!%p23 bra DO_LIVE_SCAN;
        selp.u32 %r95, 1, 2, %p6;
        selp.u32 %r95, 0, %r95, %p7;  // elem_shift (0=u8, 1=u16, 2=u32)
        cvt.u64.u32 %rd27, %r28;
        shl.b64 %rd27, %rd27, %r95;
        cvt.u64.u32 %rd28, %r46;
        add.u64 %rd27, %rd27, %rd28;
        add.u64 %rd27, %rd15, %rd27;  // tag_a = exact 64-bit p_start
        shl.b32 %r96, %r49, 28;
        selp.u32 %r97, 0x40000000, 0, %p5;
        or.b32 %r96, %r96, %r97;
        or.b32 %r96, %r96, %r27;
        mov.b64 %rd28, {%r96, %r92};  // tag_b = {vpi|(itype<<28)|(prestart<<30), cache_gen}
        mov.u32 %r98, 0;              // hit = 0
        setp.ne.u32 %p8, %r12, 0;
        @%p8 bra CACHE_BCAST;
            mov.b64 {%r99, %r100}, %rd27;
            shr.u32 %r101, %r99, 3; xor.b32 %r101, %r101, %r100;
            xor.b32 %r102, %r96, %r92;
            mad.lo.u32 %r101, %r102, 0x9E3779B1, %r101;
            mul.lo.u32 %r101, %r101, 0x85EBCA6B;
            shr.u32 %r101, %r101, 16;
            and.b32 %r101, %r101, 65535;
            xor.b32 %r102, %r101, 1;
            mul.wide.u32 %rd29, %r101, 32; add.u64 %rd29, %rd26, %rd29; // entry0
            mul.wide.u32 %rd30, %r102, 32; add.u64 %rd30, %rd26, %rd30; // entry1
            // Lock-free Seqlock Way 0 probe (even nonzero = stable, odd = writer active)
            ld.acquire.gpu.global.u32 %r93, [%rd29+0];
            and.b32 %r103, %r93, 1;
            setp.eq.u32 %p9, %r93, 0; setp.ne.u32 %p10, %r103, 0; or.pred %p9, %p9, %p10;
            @%p9 bra PROBE_WAY1;
                ld.global.u64 %rd31, [%rd29+16];
                mov.b64 {%r105, %r106}, %rd31;
                setp.ne.u32 %p10, %r106, %r92; @%p10 or.b32 %r104, %r104, 1;
                setp.ne.u64 %p9, %rd31, %rd28; @%p9 bra PROBE_WAY1;
                ld.global.u64 %rd31, [%rd29+8];
                setp.ne.u64 %p9, %rd31, %rd27; @%p9 bra PROBE_WAY1;
                ld.global.u64 %rd31, [%rd29+24];
                fence.acq_rel.gpu;
                ld.acquire.gpu.global.u32 %r103, [%rd29+0];
                setp.ne.u32 %p9, %r103, %r93; @%p9 bra PROBE_WAY1;
                mov.u32 %r98, 1;
                bra CACHE_BCAST;
PROBE_WAY1:
            ld.acquire.gpu.global.u32 %r94, [%rd30+0];
            and.b32 %r103, %r94, 1;
            setp.eq.u32 %p9, %r94, 0; setp.ne.u32 %p10, %r103, 0; or.pred %p9, %p9, %p10;
            @%p9 bra CACHE_BCAST;
                ld.global.u64 %rd31, [%rd30+16];
                mov.b64 {%r105, %r106}, %rd31;
                setp.ne.u32 %p10, %r106, %r92; @%p10 or.b32 %r104, %r104, 2;
                setp.ne.u64 %p9, %rd31, %rd28; @%p9 bra CACHE_BCAST;
                ld.global.u64 %rd31, [%rd30+8];
                setp.ne.u64 %p9, %rd31, %rd27; @%p9 bra CACHE_BCAST;
                ld.global.u64 %rd31, [%rd30+24];
                fence.acq_rel.gpu;
                ld.acquire.gpu.global.u32 %r103, [%rd30+0];
                setp.ne.u32 %p9, %r103, %r94; @%p9 bra CACHE_BCAST;
                mov.u32 %r98, 1;
CACHE_BCAST:
        shfl.sync.idx.b32 %r98, %r98, 0, 31, 0xffffffff;
        setp.eq.u32 %p8, %r98, 0;
        @%p8 bra DO_LIVE_SCAN;
            setp.ne.u32 %p9, %r12, 0;
            @%p9 bra STEAL_LOOP;
            mov.b64 {%r63, %r64}, %rd31;
            shr.u32 %r65, %r64, 31;
            and.b32 %r64, %r64, 0x7FFFFFFF;
            bra CACHE_HIT_APPLY;

DO_LIVE_SCAN:

    @!%p6 bra SCAN_NON_U16;
    // v1.7 Hopper 4x ld.global.nc.v4.u32 + DPX vmin2/vmax2 SIMD scan (32 u16/lane = 1,024 u16/warp/iter, 4.14x faster on cold HBM3!)
    // Exact byte-addressed offset: p_start = idx_bda + byte_off + first_idx * 2 (audit-safe for any byte_off!)
    mul.wide.u32 %rd16, %r28, 2;
    cvt.u64.u32 %rd17, %r46;
    add.u64 %rd16, %rd16, %rd17;
    add.u64 %rd16, %rd15, %rd16;     // p_start = idx_bda + byte_off + first_idx * 2
    mul.wide.u32 %rd17, %r27, 2;
    add.u64 %rd17, %rd16, %rd17;     // p_end = p_start + vpi * 2

    add.u64 %rd20, %rd16, 15;
    and.b64 %rd20, %rd20, 0xFFFFFFFFFFFFFFF0; // a0 = ceil16(p_start)
    and.b64 %rd21, %rd17, 0xFFFFFFFFFFFFFFF0; // a1 = floor16(p_end)

    and.b32 %r55, %r46, 1;
    setp.eq.u32 %p9, %r55, 0;
    setp.lt.u64 %p8, %rd20, %rd21;   // has 16B-aligned body && 2B-aligned byte_off?
    and.pred %p8, %p8, %p9;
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

    // Publish valid scan result via lock-free Seqlock (empty -> stale-gen -> pseudo-random victim, 0 wipes ever!)
    @!%p23 bra CACHE_HIT_APPLY;
    setp.gt.u32 %p9, %r63, %r64;
    setp.gt.u32 %p10, %r63, 0x7FFFFFFF; or.pred %p9, %p9, %p10;
    setp.gt.u32 %p10, %r64, 0x7FFFFFFF; or.pred %p9, %p9, %p10;
    @%p9 bra CACHE_HIT_APPLY;
        shl.b32 %r99, %r65, 31;
        or.b32 %r99, %r99, %r64;
        mov.b64 %rd31, {%r63, %r99};
        // Pick victim: empty0 -> empty1 -> stale_even0 -> stale_even1 -> pseudo-random even
        and.b32 %r107, %r93, 1; setp.eq.u32 %p9,  %r107, 0; // w0_even
        and.b32 %r108, %r94, 1; setp.eq.u32 %p10, %r108, 0; // w1_even
        setp.eq.u32 %p8, %r93, 0; @%p8 bra DO_STORE_W0;
        setp.eq.u32 %p8, %r94, 0; @%p8 bra DO_STORE_W1;
        and.b32 %r107, %r104, 1; setp.ne.u32 %p8, %r107, 0; and.pred %p8, %p8, %p9;  @%p8 bra DO_STORE_W0;
        and.b32 %r108, %r104, 2; setp.ne.u32 %p8, %r108, 0; and.pred %p8, %p8, %p10; @%p8 bra DO_STORE_W1;
        xor.b32 %r107, %r101, %r92; and.b32 %r107, %r107, 1;
        setp.eq.u32 %p8, %r107, 0; and.pred %p8, %p8, %p9;  @%p8 bra DO_STORE_W0;
        @%p10 bra DO_STORE_W1;
        @%p9  bra DO_STORE_W0;
        bra CACHE_HIT_APPLY;
DO_STORE_W1:
        mov.u64 %rd29, %rd30;
        mov.u32 %r93,  %r94;
DO_STORE_W0:
        add.u32 %r105, %r93, 1;
        atom.global.cas.b32 %r100, [%rd29+0], %r93, %r105;
        setp.ne.u32 %p9, %r100, %r93;
        @%p9 bra CACHE_HIT_APPLY;
        fence.acq_rel.gpu;
        st.global.u64 [%rd29+8],  %rd27;
        st.global.u64 [%rd29+16], %rd28;
        st.global.u64 [%rd29+24], %rd31;
        add.u32 %r105, %r93, 2;
        setp.eq.u32 %p9, %r105, 0;
        selp.u32 %r105, 2, %r105, %p9;
        st.release.gpu.global.u32 [%rd29+0], %r105;

CACHE_HIT_APPLY:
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
    st.global.u32    [%rd14+12], %r28;          // ib[3] = orig first_idx
    st.global.v2.u32 [%rd14+16], {%r40, %r63};  // ib[4..5] = {fl | 16, gmin} (16B-aligned!)
    st.global.u32    [%rd14+24], %r67;          // ib[6] = span
    mul.lo.u32 %r24, %r67, %r42;    // tv = span * inst_c
    mov.u32 %r27, %r67;             // vpi = span
    st.global.u32 [%rd9+12], 4;     // vs_ubo[3] = indexed = 4u
    mov.u32 %r28, %r63;             // indirect path writes {gmin, vo} once at STORE_DRAW_COUNTS_L0!
    @!%p15 st.global.u32 [%rd9+16], %r63; // direct draw updates vs_ubo[4] = gmin directly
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
    setp.ne.u32 %p8, %r24, 0;
    and.pred %p8, %p8, %p15;        // live indirect draw -> flush deferred vs_ubo stores now!
    @!%p8 bra SKIP_VS_IND_ST;
        st.global.u32    [%rd9+4],  %r39;        // first_vert
        st.global.u32    [%rd9+8],  %r33;        // first_inst
        st.global.v2.u32 [%rd9+16], {%r28, %r32}; // {first_idx (or gmin), vertex_offset} (16B-aligned!)
SKIP_VS_IND_ST:
    max.u32 %r26, %r26, 1;        // max(tpi, 1)
    max.u32 %r27, %r27, 1;        // max(vpi, 1)
    st.global.u32    [%rd8+92], %r24;             // mb[23] = tv
    st.global.v4.u32 [%rd8+96], {%r25, %r26, %r27, 0}; // mb[24..27] = {tt, tpi, vpi, 0} (16B-aligned!)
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
    ld.global.u32    %r33,                     [%rd8+92]; // orig_tv
    ld.global.v4.u32 {%r34, %r35, %r36, %r39}, [%rd8+96]; // orig_tt, tpi, vpi, _ (16B-aligned!)

    min.u32 %r37, %r31, %r4;      // vb = min(my_v_off, max_verts)
    min.u32 %r38, %r32, %r5;      // tb = min(my_t_off, max_tris)

    // Fast skip for already-culled draw (orig_tv == 0 && orig_tt == 0)
    or.b32 %r39, %r33, %r34;
    setp.ne.u32 %p2, %r39, 0;
    @%p2 bra P3_LIVE_DRAW;
        st.global.u32 [%rd8+108], %r37; // mb[27] = vb
        st.global.v2.u32 [%rd8+112], {%r38, %r38}; // mb[28..29] = tb, tb (16B-aligned!)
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
    st.global.v2.u32 [%rd8+112], {%r38, %r32}; // mb[28..29] = tb, tb+tt (16B-aligned!)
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

    add.u32 %r47, %r46, 63; shr.u32 %r47, %r47, 6; min.u32 %r47, %r47, 624; // bin_wgs
    add.u32 %r48, %r45, 127; shr.u32 %r48, %r48, 7; min.u32 %r48, %r48, 624; // vs_wgs
    setp.gt.u32 %p2, %r47, 0; selp.u32 %r49, 1, 0, %p2;
    setp.gt.u32 %p3, %r48, 0; selp.u32 %r50, 1, 0, %p3;
    add.u64 %rd10, %rd5, 16976;    // &disp_cmds[4244]
    st.global.v4.u32 [%rd10+0],  {%r47, %r49, %r49, 0};
    st.global.v4.u32 [%rd10+16], {%r48, %r50, %r50, 0};

EXIT:
    ret;
}

// ============================================================================
// PTX MODULE 1B: hopper_fused_indprep_idxscan_1cta (sm_90a, PTX 8.2)
//   Single-CTA (256 threads) 1-Thread-Per-Draw Fused Reset + IndPrep + L2 Cache
//   Probe + Warp-Ballot Cooperative DPX Miss Scan + SMEM-Fused Prefix Sum +
//   Single-Pass Vectorized BAR1 Writes (ZERO global barrier, ZERO mega_meta re-read!)
// ============================================================================
.visible .entry hopper_fused_indprep_idxscan_1cta(
    .param .u64 p_mega_meta,
    .param .u64 p_mega_idx,
    .param .u64 p_mega_ind_bda,
    .param .u64 p_vs_ubo,
    .param .u64 p_disp_cmds,
    .param .u64 p_tile_counts,
    .param .u64 p_sync,
    .param .u64 p_idx_cache,
    .param .u64 p_idx_snap,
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
.reqntid 256, 1, 1
{
    .shared .align 4 .u32 s_tv[2048];
    .shared .align 4 .u32 s_tt[2048];
    .shared .align 4 .u32 s_tpi[2048];
    .shared .align 4 .u32 s_vpi[2048];
    .shared .align 4 .u32 s_vslot[2048];
    .shared .align 4 .u32 s_wv[8];
    .shared .align 4 .u32 s_wt[8];
    .shared .align 4 .u32 s_bv[8];
    .shared .align 4 .u32 s_bt[8];
    .shared .align 4 .u32 s_tot_v;
    .shared .align 4 .u32 s_tot_t;

    .reg .u64 %rd<32>;
    .reg .u32 %r<126>;
    .reg .pred %p<24>;

    ld.param.u64 %rd1,  [p_mega_meta];
    ld.param.u64 %rd2,  [p_mega_idx];
    ld.param.u64 %rd3,  [p_mega_ind_bda];
    ld.param.u64 %rd4,  [p_vs_ubo];
    ld.param.u64 %rd5,  [p_disp_cmds];
    ld.param.u64 %rd6,  [p_tile_counts];
    ld.param.u64 %rd26, [p_idx_cache];

    ld.param.u32 %r1, [p_meta_base];
    ld.param.u32 %r2, [p_K];
    ld.param.u32 %r4, [p_max_verts];
    ld.param.u32 %r5, [p_max_tris];
    ld.param.u32 %r6, [p_meta_idx];
    ld.param.u32 %r7, [p_num_ws_vs];
    ld.param.u32 %r8, [p_nanite_packed];
    ld.param.u32 %r9, [p_mode_flags];

    mov.u32 %r10, %tid.x;         // lid (0..255)
    and.b32 %r12, %r10, 31;       // lane (0..31)
    shr.u32 %r13, %r10, 5;        // warp (0..7)

    setp.eq.u32 %p1, %r2, 0;
    @%p1 bra S_EXIT;

    // --- PHASE 0: Parallel Inline Reset (all 256 threads, 0 barriers!) ---
    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra S_P0_PEEL;
        mul.wide.u32 %rd8, %r6, 4;
        add.u64 %rd8, %rd6, %rd8;
        st.global.u32 [%rd8+0], 0;
        st.global.u32 [%rd8+4], 0;
        st.global.v4.u32 [%rd5+32], {0, 1, 1, 0};
        st.global.v4.u32 [%rd5+48], {0, 0, 0, 0};

S_P0_PEEL:
    and.b32 %r14, %r9, 6;
    setp.eq.u32 %p1, %r14, 0;
    @%p1 bra S_P0_WS;
    setp.ge.u32 %p1, %r10, 36;
    @%p1 bra S_P0_WS;
        and.b32 %r15, %r10, 3;
        setp.eq.u32 %p2, %r15, 1;
        setp.eq.u32 %p3, %r15, 2;
        or.pred %p2, %p2, %p3;
        selp.u32 %r16, 1, 0, %p2;
        add.u32 %r15, %r10, 4184;
        mul.wide.u32 %rd8, %r15, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r16;
        setp.ge.u32 %p2, %r10, 32;
        @%p2 bra S_P0_WS;
        add.u32 %r15, %r10, 4832;
        mul.wide.u32 %rd8, %r15, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r16;

S_P0_WS:
    setp.ge.u32 %p1, %r10, 32;
    @%p1 bra S_P0_VSC;
        setp.eq.u32 %p2, %r10, 29;
        setp.eq.u32 %p3, %r10, 30;
        or.pred %p2, %p2, %p3;
        selp.u32 %r16, 1, 0, %p2;
        add.u32 %r15, %r10, 4224;
        mul.wide.u32 %rd8, %r15, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r16;

S_P0_VSC:
    min.u32 %r14, %r7, 512;
    mov.u32 %r15, %r10;
S_P0_VSC_LOOP:
    setp.ge.u32 %p1, %r15, %r14;
    @%p1 bra S_P0_NANITE;
    add.u32 %r16, %r15, 4256;
    mul.wide.u32 %rd8, %r16, 4;
    add.u64 %rd8, %rd5, %rd8;
    st.global.u32 [%rd8], 0;
    add.u32 %r15, %r15, 256;
    bra S_P0_VSC_LOOP;

S_P0_NANITE:
    setp.eq.u32 %p1, %r8, 0;
    @%p1 bra S_P1_INIT;
    and.b32 %r14, %r8, 255;
    min.u32 %r14, %r14, 128;
    shr.u32 %r15, %r8, 8;
    and.b32 %r15, %r15, 15;
    min.u32 %r15, %r15, 6;
    shr.u32 %r22, %r8, 12;
    and.b32 %r22, %r22, 15;
    min.u32 %r22, %r22, 8;
    max.u32 %r23, %r15, 1;
    shl.b32 %r16, %r14, 2;
    mov.u32 %r21, %r10;
S_P0_HDR_LOOP:
    setp.ge.u32 %p1, %r21, %r16;
    @%p1 bra S_P0_D2M;
        and.b32 %r17, %r21, 3;
        setp.eq.u32 %p2, %r17, 1;
        setp.eq.u32 %p3, %r17, 2;
        or.pred %p2, %p2, %p3;
        selp.u32 %r18, 1, 0, %p2;
        add.u32 %r17, %r21, 5120;
        mul.wide.u32 %rd8, %r17, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r18;
        mov.u32 %r19, 1;
S_P0_LAY_LOOP:
        setp.ge.u32 %p2, %r19, %r15;
        @%p2 bra S_P0_OVF_INIT;
        sub.u32 %r20, %r19, 1;
        shl.b32 %r20, %r20, 9;
        add.u32 %r20, %r20, 6144;
        add.u32 %r20, %r20, %r21;
        mul.wide.u32 %rd8, %r20, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r18;
        add.u32 %r19, %r19, 1;
        bra S_P0_LAY_LOOP;
S_P0_OVF_INIT:
        setp.eq.u32 %p2, %r22, 0;
        @%p2 bra S_P0_HDR_NEXT;
        mov.u32 %r24, 0;
S_P0_OVF_RLOOP:
        setp.ge.u32 %p2, %r24, %r22;
        @%p2 bra S_P0_HDR_NEXT;
        mul.lo.u32 %r25, %r24, 3072;
        add.u32 %r25, %r25, 8704;
        add.u32 %r25, %r25, %r21;
        mov.u32 %r19, 0;
S_P0_OVF_LLOOP:
        setp.ge.u32 %p2, %r19, %r23;
        @%p2 bra S_P0_OVF_RNEXT;
        shl.b32 %r20, %r19, 9;
        add.u32 %r20, %r20, %r25;
        mul.wide.u32 %rd8, %r20, 4;
        add.u64 %rd8, %rd5, %rd8;
        st.global.u32 [%rd8], %r18;
        add.u32 %r19, %r19, 1;
        bra S_P0_OVF_LLOOP;
S_P0_OVF_RNEXT:
        add.u32 %r24, %r24, 1;
        bra S_P0_OVF_RLOOP;
S_P0_HDR_NEXT:
        add.u32 %r21, %r21, 256;
        bra S_P0_HDR_LOOP;

S_P0_D2M:
    add.u32 %r14, %r2, 3;
    shr.u32 %r14, %r14, 2;
    mov.u32 %r15, %r10;
S_P0_D2M_LOOP:
    setp.ge.u32 %p1, %r15, %r14;
    @%p1 bra S_P1_INIT;
    shl.b32 %r16, %r15, 2;
    mov.u32 %r17, 0;
    mov.u32 %r18, 0;
S_P0_D2M_IN:
    setp.ge.u32 %p2, %r18, 4;
    @%p2 bra S_P0_D2M_ST;
    add.u32 %r19, %r16, %r18;
    setp.ge.u32 %p2, %r19, %r2;
    @%p2 bra S_P0_D2M_ST;
    add.u32 %r20, %r1, %r19;
    mul.wide.u32 %rd8, %r20, 128;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.nc.u32 %r21, [%rd8+20];
    shr.u32 %r21, %r21, 16;
    and.b32 %r21, %r21, 127;
    shl.b32 %r22, %r18, 3;
    shl.b32 %r21, %r21, %r22;
    or.b32 %r17, %r17, %r21;
    add.u32 %r18, %r18, 1;
    bra S_P0_D2M_IN;
S_P0_D2M_ST:
    add.u32 %r20, %r15, 5632;
    mul.wide.u32 %rd8, %r20, 4;
    add.u64 %rd8, %rd5, %rd8;
    st.global.u32 [%rd8], %r17;
    add.u32 %r15, %r15, 256;
    bra S_P0_D2M_LOOP;

    // --- PHASE 1: 1-Thread-Per-Draw + Warp-Ballot Cooperative Cold-Miss Scan ---
S_P1_INIT:
    and.b32 %r23, %r9, 1;
    setp.ne.u32 %p20, %r23, 0;
    setp.ne.u64 %p1,  %rd2, 0;
    and.pred %p20, %p20, %p1;     // %p20 = (do_idx_scan && mega_idx != 0)

    add.u32 %r106, %r2, 255;
    shr.u32 %r106, %r106, 8;      // per_t = (K + 255) >> 8 (1..8, uniform!)
    mul.lo.u32 %r107, %r10, %r106;// i0 = lid * per_t
    add.u32 %r108, %r107, %r106;
    min.u32 %r108, %r108, %r2;    // i1 = min(i0 + per_t, K)
    mov.u32 %r109, 0;             // step = 0
    mov.u32 %r110, 0;             // sum_v = 0
    mov.u32 %r111, 0;             // sum_t = 0

S_STEP_LOOP:
    setp.ge.u32 %p1, %r109, %r106;
    @%p1 bra S_P2_WARP_SCAN;

    add.u32 %r14, %r107, %r109;   // d = i0 + step
    setp.lt.u32 %p15, %r14, %r108;// in_range
    mov.u32 %r112, 0;             // need_scan = 0
    mov.u32 %r113, 0;             // have_scan_res = 0
    mov.u32 %r114, 0;             // cacheable = 0
    mov.u32 %r24, 0; mov.u32 %r25, 0; mov.u32 %r26, 0; mov.u32 %r27, 0;
    @!%p15 bra S_WARP_SYNC;

    add.u32 %r15, %r1, %r14;      // slot = meta_base + d
    mul.wide.u32 %rd8, %r15, 128;
    add.u64 %rd8, %rd1, %rd8;     // mb
    ld.global.nc.v4.u32 {%r16, %r17, %r18, %r19}, [%rd8+0];
    ld.global.nc.v2.u32 {%r20, %r21},             [%rd8+16];

    mul.wide.u32 %rd9, %r19, 256;
    add.u64 %rd9, %rd4, %rd9;     // vs_ubo_p

    setp.eq.u32 %p2, %r16, 0xFFFFFFFF;
    @!%p2 bra S_IND_PARSE;
        ld.global.u32 %r24, [%rd8+92];
        ld.global.u32 %r25, [%rd8+96];
        ld.global.u32 %r26, [%rd8+100];
        ld.global.u32 %r27, [%rd8+104];
        ld.global.u32 %r28, [%rd9+16];
        bra S_AFTER_IND;

S_IND_PARSE:
    mul.wide.u32 %rd10, %r15, 16;
    add.u64 %rd10, %rd3, %rd10;
    ld.global.nc.v2.u64 {%rd11, %rd12}, [%rd10];

    mov.u32 %r29, 0; mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    setp.eq.u64 %p3, %rd11, 0; @%p3 bra S_CC;
    setp.eq.u32 %p3, %r17, 0xFFFFFFFF; @%p3 bra S_LD_IND;
    setp.eq.u64 %p3, %rd12, 0; @%p3 bra S_CC;
    mul.wide.u32 %rd13, %r17, 4; add.u64 %rd13, %rd12, %rd13;
    ld.global.nc.u32 %r34, [%rd13];
    setp.ge.u32 %p3, %r18, %r34; @%p3 bra S_CC;

S_LD_IND:
    mul.wide.u32 %rd13, %r16, 4; add.u64 %rd13, %rd11, %rd13;
    ld.global.nc.u32 %r29, [%rd13+0];
    ld.global.nc.u32 %r30, [%rd13+4];
    ld.global.nc.u32 %r31, [%rd13+8];
    ld.global.nc.u32 %r34, [%rd13+12];
    setp.ne.u32 %p3, %r20, 0;
    @%p3  mov.u32 %r32, %r34;
    @!%p3 mov.u32 %r33, %r34;
    @%p3  ld.global.nc.u32 %r33, [%rd13+16];

S_CC:
    setp.gt.u32 %p3, %r29, 0x08000000;
    setp.gt.u32 %p4, %r30, 0x01000000; or.pred %p3, %p3, %p4;
    setp.eq.u32 %p4, %r30, 0;          or.pred %p3, %p3, %p4;
    @%p3 bra S_CC_DONE;
    and.b32 %r35, %r21, 255;
    setp.ne.u32 %p3, %r35, 0; @%p3 bra S_CC_T12;
        setp.lt.u32 %p4, %r29, 3; @%p4 bra S_CC_DONE;
        div.u32 %r26, %r29, 3; mul.lo.u32 %r27, %r26, 3; bra S_CC_INST;
S_CC_T12:
    setp.eq.u32 %p3, %r35, 1; setp.eq.u32 %p4, %r35, 2; or.pred %p3, %p3, %p4; @!%p3 bra S_CC_T3;
        setp.lt.u32 %p4, %r29, 3; @%p4 bra S_CC_DONE;
        sub.u32 %r26, %r29, 2; mov.u32 %r27, %r29; bra S_CC_INST;
S_CC_T3:
    setp.ne.u32 %p3, %r35, 3; @%p3 bra S_CC_T4;
        setp.lt.u32 %p4, %r29, 2; @%p4 bra S_CC_DONE;
        shr.u32 %r26, %r29, 1; shl.b32 %r27, %r26, 1; bra S_CC_INST;
S_CC_T4:
    setp.ne.u32 %p3, %r35, 4; @%p3 bra S_CC_T5;
        setp.lt.u32 %p4, %r29, 2; @%p4 bra S_CC_DONE;
        sub.u32 %r26, %r29, 1; mov.u32 %r27, %r29; bra S_CC_INST;
S_CC_T5:
    setp.ne.u32 %p3, %r35, 5; @%p3 bra S_CC_T6;
        setp.lt.u32 %p4, %r29, 1; @%p4 bra S_CC_DONE;
        mov.u32 %r26, %r29; mov.u32 %r27, %r29; bra S_CC_INST;
S_CC_T6:
    setp.ne.u32 %p3, %r35, 6; @%p3 bra S_CC_T7;
        setp.lt.u32 %p4, %r29, 4; @%p4 bra S_CC_DONE;
        shr.u32 %r26, %r29, 2; shl.b32 %r27, %r26, 2; bra S_CC_INST;
S_CC_T7:
    setp.ne.u32 %p3, %r35, 7; @%p3 bra S_CC_T8;
        setp.lt.u32 %p4, %r29, 4; @%p4 bra S_CC_DONE;
        sub.u32 %r26, %r29, 3; mov.u32 %r27, %r29; bra S_CC_INST;
S_CC_T8:
    setp.ne.u32 %p3, %r35, 8; @%p3 bra S_CC_T9;
        setp.lt.u32 %p4, %r29, 6; @%p4 bra S_CC_DONE;
        div.u32 %r26, %r29, 6; mul.lo.u32 %r27, %r26, 6; bra S_CC_INST;
S_CC_T9:
    setp.ne.u32 %p3, %r35, 9; @%p3 bra S_CC_T10;
        setp.lt.u32 %p4, %r29, 6; @%p4 bra S_CC_DONE;
        sub.u32 %r36, %r29, 4; shr.u32 %r26, %r36, 1; mov.u32 %r27, %r29; bra S_CC_INST;
S_CC_T10:
    setp.ne.u32 %p3, %r35, 10; @%p3 bra S_CC_DONE;
        shr.u32 %r36, %r21, 8; and.b32 %r36, %r36, 255; max.u32 %r36, %r36, 1;
        setp.lt.u32 %p4, %r29, %r36; @%p4 bra S_CC_DONE;
        div.u32 %r26, %r29, %r36; mul.lo.u32 %r27, %r26, %r36;

S_CC_INST:
    setp.eq.u32 %p3, %r26, 0; setp.eq.u32 %p4, %r27, 0; or.pred %p3, %p3, %p4; @%p3 bra S_CC_DONE;
    div.u32 %r36, %r4, %r27;
    div.u32 %r37, %r5, %r26;
    min.u32 %r38, %r36, %r37;
    setp.eq.u32 %p3, %r38, 0; @!%p3 bra S_CC_MUL;
        min.u32 %r24, %r27, %r4; min.u32 %r25, %r26, %r5; bra S_CC_DONE;
S_CC_MUL:
    min.u32 %r38, %r30, %r38;
    mul.lo.u32 %r24, %r27, %r38;
    mul.lo.u32 %r25, %r26, %r38;

S_CC_DONE:
    setp.ne.u32 %p3, %r20, 0;
    selp.u32 %r28, %r31, 0, %p3;  // first_idx
    selp.u32 %r39, 0, %r31, %p3;  // first_vert
    setp.eq.u32 %p3, %r24, 0;
    @!%p3 bra S_ST_VS_LIVE;
        st.global.u32 [%rd9+0], 0;
        bra S_WARP_SYNC;
S_ST_VS_LIVE:
    st.global.u32 [%rd9+4], %r39;
    st.global.u32 [%rd9+8], %r33;
    st.global.v2.u32 [%rd9+16], {%r28, %r32};

S_AFTER_IND:
    setp.eq.u32 %p3, %r24, 0; @%p3 bra S_WARP_SYNC;
    @!%p20 bra S_WARP_SYNC;

    mul.wide.u32 %rd14, %r15, 32;
    add.u64 %rd14, %rd2, %rd14;   // ib
    ld.global.nc.u32 %r40, [%rd14+16]; // fl
    and.b32 %r41, %r40, 8;
    setp.eq.u32 %p3, %r41, 0; @%p3 bra S_WARP_SYNC;

    setp.lt.u32 %p3, %r27, 12; setp.lt.u32 %p4, %r24, %r27; or.pred %p3, %p3, %p4; @%p3 bra S_CLR_REUSE;
    div.u32 %r42, %r24, %r27;
    mul.lo.u32 %r43, %r42, %r27;
    setp.ne.u32 %p3, %r43, %r24; @%p3 bra S_CLR_REUSE;

    ld.global.nc.u32 %r44, [%rd14+0];  // my_bda_lo
    ld.global.nc.u32 %r45, [%rd14+4];  // my_bda_hi
    ld.global.nc.u32 %r46, [%rd14+8];  // my_byte_off
    ld.global.nc.u32 %r47, [%rd14+28]; // max_elem
    mov.b64 %rd15, {%r44, %r45};
    setp.eq.u64 %p3, %rd15, 0; setp.gt.u32 %p4, %r27, %r47; or.pred %p3, %p3, %p4; @%p3 bra S_CLR_REUSE;
    sub.u32 %r48, %r47, %r27;
    setp.gt.u32 %p3, %r28, %r48; @%p3 bra S_CLR_REUSE;

    // Probe 2-way L2 static index-scan cache in 1 thread!
    and.b32 %r49, %r40, 3;        // itype
    and.b32 %r50, %r40, 4;        // prestart
    setp.eq.u32 %p6, %r49, 1;
    setp.eq.u32 %p7, %r49, 3;
    selp.u32 %r95, 1, 2, %p6;
    selp.u32 %r95, 0, %r95, %p7;
    ld.global.nc.u32 %r92, [%rd14+24]; // cache_gen (bit31=1 -> GPU chunk snapshot!)
    and.b32 %r96, %r92, 0x80000000;
    setp.ne.u32 %p3, %r96, 0;
    @!%p3 bra S_SNAP_DONE;
        ld.param.u64 %rd27, [p_idx_snap];
        setp.eq.u64 %p4, %rd27, 0;
        @%p4 mov.u32 %r92, 0;
        @%p4 bra S_SNAP_DONE;
        shr.u32 %r96, %r92, 6; and.b32 %r96, %r96, 0x3FFF;
        and.b32 %r97, %r92, 63;
        cvt.u64.u32 %rd28, %r28; shl.b64 %rd28, %rd28, %r95;
        cvt.u64.u32 %rd29, %r46; add.u64 %rd28, %rd28, %rd29;
        cvt.u64.u32 %rd29, %r27; shl.b64 %rd29, %rd29, %r95;
        add.u64 %rd29, %rd28, %rd29; sub.u64 %rd29, %rd29, 1;
        shr.u64 %rd28, %rd28, %r97; cvt.u32.u64 %r98, %rd28; min.u32 %r98, %r98, 63;
        shr.u64 %rd29, %rd29, %r97; cvt.u32.u64 %r99, %rd29; min.u32 %r99, %r99, 63;
        mul.wide.u32 %rd28, %r96, 256; add.u64 %rd27, %rd27, %rd28;
        setp.ne.u32 %p4, %r98, %r99;
        @%p4 bra S_SNAP_MC;
            mul.wide.u32 %rd28, %r98, 4; add.u64 %rd28, %rd27, %rd28;
            ld.global.nc.u32 %r92, [%rd28];
            bra S_SNAP_BDA;
S_SNAP_MC:
        mov.u32 %r100, 2166136261;
        mov.u32 %r101, %r98;
S_SNAP_MC_L:
        setp.gt.u32 %p4, %r101, %r99; @%p4 bra S_SNAP_MC_D;
        mul.wide.u32 %rd28, %r101, 4; add.u64 %rd28, %rd27, %rd28;
        ld.global.nc.u32 %r102, [%rd28];
        setp.eq.u32 %p4, %r102, 0;
        @%p4 mov.u32 %r92, 0;
        @%p4 bra S_SNAP_DONE;
        xor.b32 %r100, %r100, %r102;
        mul.lo.u32 %r100, %r100, 16777619;
        add.u32 %r101, %r101, 1;
        bra S_SNAP_MC_L;
S_SNAP_MC_D:
        and.b32 %r100, %r100, 0x7FFFFFFF;
        setp.eq.u32 %p4, %r100, 0;
        selp.u32 %r92, 1, %r100, %p4;
S_SNAP_BDA:
        setp.eq.u32 %p4, %r92, 0; @%p4 bra S_SNAP_DONE;
        ld.global.nc.u32 %r100, [%rd14+20];
        setp.eq.u32 %p4, %r100, 0; @%p4 bra S_SNAP_DONE;
        mul.lo.u32 %r101, %r92, 0x9E3779B1;
        mul.lo.u32 %r102, %r100, 0x85EBCA6B;
        xor.b32 %r92, %r101, %r102;
        and.b32 %r92, %r92, 0x7FFFFFFF;
        setp.eq.u32 %p4, %r92, 0;
        selp.u32 %r92, 1, %r92, %p4;
S_SNAP_DONE:
    setp.ne.u32 %p3, %r92, 0;
    setp.ne.u64 %p4, %rd26, 0;        and.pred %p3, %p3, %p4;
    setp.ge.u32 %p4, %r27, 32;        and.pred %p3, %p3, %p4;
    setp.lt.u32 %p4, %r27, 0x10000000; and.pred %p3, %p3, %p4;
    selp.u32 %r114, 1, 0, %p3;    // cacheable
    mov.u32 %r93, 1; mov.u32 %r94, 1; mov.u32 %r117, 0;
    @!%p3 bra S_MARK_MISS;

    cvt.u64.u32 %rd27, %r28;
    shl.b64 %rd27, %rd27, %r95;
    cvt.u64.u32 %rd28, %r46;
    add.u64 %rd27, %rd27, %rd28;
    add.u64 %rd27, %rd15, %rd27;  // tag_a
    shl.b32 %r96, %r49, 28;
    setp.ne.u32 %p5, %r50, 0;
    selp.u32 %r97, 0x40000000, 0, %p5;
    or.b32 %r96, %r96, %r97;
    or.b32 %r96, %r96, %r27;
    mov.b64 %rd28, {%r96, %r92};  // tag_b

    mov.b64 {%r99, %r100}, %rd27;
    shr.u32 %r101, %r99, 3; xor.b32 %r101, %r101, %r100;
    xor.b32 %r102, %r96, %r92;
    mad.lo.u32 %r101, %r102, 0x9E3779B1, %r101;
    mul.lo.u32 %r101, %r101, 0x85EBCA6B;
    shr.u32 %r101, %r101, 16;
    and.b32 %r101, %r101, 65535;
    xor.b32 %r102, %r101, 1;
    mul.wide.u32 %rd29, %r101, 32; add.u64 %rd29, %rd26, %rd29;
    mul.wide.u32 %rd30, %r102, 32; add.u64 %rd30, %rd26, %rd30;

    ld.acquire.gpu.global.u32 %r93, [%rd29+0];
    and.b32 %r118, %r93, 1;
    setp.eq.u32 %p9, %r93, 0; setp.ne.u32 %p10, %r118, 0; or.pred %p9, %p9, %p10;
    @%p9 bra S_PROBE_W1;
        ld.global.u64 %rd31, [%rd29+16];
        mov.b64 {%r119, %r120}, %rd31;
        setp.ne.u32 %p10, %r120, %r92; @%p10 or.b32 %r117, %r117, 1;
        setp.ne.u64 %p9, %rd31, %rd28; @%p9 bra S_PROBE_W1;
        ld.global.u64 %rd31, [%rd29+8];  setp.ne.u64 %p9, %rd31, %rd27; @%p9 bra S_PROBE_W1;
        ld.global.u64 %rd31, [%rd29+24];
        fence.acq_rel.gpu;
        ld.acquire.gpu.global.u32 %r118, [%rd29+0];
        setp.ne.u32 %p9, %r118, %r93; @%p9 bra S_PROBE_W1;
        mov.b64 {%r63, %r64}, %rd31;
        shr.u32 %r65, %r64, 31; and.b32 %r64, %r64, 0x7FFFFFFF;
        mov.u32 %r113, 1;
        bra S_WARP_SYNC;

S_PROBE_W1:
    ld.acquire.gpu.global.u32 %r94, [%rd30+0];
    and.b32 %r118, %r94, 1;
    setp.eq.u32 %p9, %r94, 0; setp.ne.u32 %p10, %r118, 0; or.pred %p9, %p9, %p10;
    @%p9 bra S_MARK_MISS;
        ld.global.u64 %rd31, [%rd30+16];
        mov.b64 {%r119, %r120}, %rd31;
        setp.ne.u32 %p10, %r120, %r92; @%p10 or.b32 %r117, %r117, 2;
        setp.ne.u64 %p9, %rd31, %rd28; @%p9 bra S_MARK_MISS;
        ld.global.u64 %rd31, [%rd30+8];  setp.ne.u64 %p9, %rd31, %rd27; @%p9 bra S_MARK_MISS;
        ld.global.u64 %rd31, [%rd30+24];
        fence.acq_rel.gpu;
        ld.acquire.gpu.global.u32 %r118, [%rd30+0];
        setp.ne.u32 %p9, %r118, %r94; @%p9 bra S_MARK_MISS;
        mov.b64 {%r63, %r64}, %rd31;
        shr.u32 %r65, %r64, 31; and.b32 %r64, %r64, 0x7FFFFFFF;
        mov.u32 %r113, 1;
        bra S_WARP_SYNC;

S_MARK_MISS:
    mov.u32 %r112, 1;             // need_scan = 1
    bra S_WARP_SYNC;

S_CLR_REUSE:
    and.b32 %r66, %r40, 16;
    setp.eq.u32 %p9, %r66, 0; @%p9 bra S_WARP_SYNC;
    and.b32 %r40, %r40, 0xFFFFFFEF;
    st.global.u32 [%rd14+16], %r40;

    // --- WARP-CONVERGENT BALLOT COOPERATIVE COLD-MISS SCAN (0 overhead on 99% hits!) ---
S_WARP_SYNC:
    bar.warp.sync 0xffffffff;
    setp.ne.u32 %p1, %r112, 0;
    vote.sync.ballot.b32 %r115, %p1, 0xffffffff;
    setp.eq.u32 %p1, %r115, 0;
    @%p1 bra S_STEP_COMMIT;

S_MISS_LOOP:
    setp.eq.u32 %p1, %r115, 0;
    @%p1 bra S_STEP_COMMIT;
    brev.b32 %r48, %r115;
    clz.b32  %r116, %r48;         // src_lane
    sub.u32  %r48, %r115, 1;
    and.b32  %r115, %r115, %r48;

    shfl.sync.idx.b32 %r48, %r44, %r116, 31, 0xffffffff; // s_bda_lo
    shfl.sync.idx.b32 %r49, %r45, %r116, 31, 0xffffffff; // s_bda_hi
    shfl.sync.idx.b32 %r99, %r46, %r116, 31, 0xffffffff; // s_boff
    shfl.sync.idx.b32 %r98, %r28, %r116, 31, 0xffffffff; // s_fidx
    shfl.sync.idx.b32 %r97, %r27, %r116, 31, 0xffffffff; // s_vpi
    shfl.sync.idx.b32 %r50, %r40, %r116, 31, 0xffffffff; // s_fl

    mov.b64 %rd15, {%r48, %r49};
    and.b32 %r95, %r50, 3;        // s_itype
    and.b32 %r50, %r50, 4;        // s_prestart
    setp.ne.u32 %p5, %r50, 0;
    setp.eq.u32 %p6, %r95, 1;
    setp.eq.u32 %p7, %r95, 3;
    selp.u32 %r96, 0xFFFF, 0xFFFFFFFF, %p6;
    selp.u32 %r96, 0xFF,   %r96,       %p7; // s_sent

    mov.u32 %r52, 0xFFFFFFFF;     // loc_min
    mov.u32 %r53, 0;              // loc_max
    mov.u32 %r54, 0;              // loc_sent

    @!%p6 bra S_SCAN_NON_U16;
    mul.wide.u32 %rd16, %r98, 2;
    cvt.u64.u32 %rd17, %r99;
    add.u64 %rd16, %rd16, %rd17;
    add.u64 %rd16, %rd15, %rd16;  // p_start
    mul.wide.u32 %rd17, %r97, 2;
    add.u64 %rd17, %rd16, %rd17;  // p_end
    add.u64 %rd20, %rd16, 15;
    and.b64 %rd20, %rd20, 0xFFFFFFFFFFFFFFF0;
    and.b64 %rd21, %rd17, 0xFFFFFFFFFFFFFFF0;
    and.b32 %r55, %r99, 1;
    setp.eq.u32 %p9, %r55, 0;
    setp.lt.u64 %p8, %rd20, %rd21;
    and.pred %p8, %p8, %p9;
    @%p8 bra S_U16_ALIGNED;
        mul.wide.u32 %rd22, %r12, 2; add.u64 %rd22, %rd16, %rd22;
        setp.ge.u64 %p9, %rd22, %rd17; @%p9 bra S_U16_RED;
        ld.global.nc.u16 %r61, [%rd22];
        min.u32 %r52, %r52, %r61; max.u32 %r53, %r53, %r61;
        bra S_U16_RED;

S_U16_ALIGNED:
    mul.wide.u32 %rd22, %r12, 2;
    add.u64 %rd23, %rd16, %rd22;
    setp.lt.u64 %p9, %rd23, %rd20; @!%p9 bra S_U16_TAIL;
        ld.global.nc.u16 %r61, [%rd23];
        min.u32 %r52, %r52, %r61; max.u32 %r53, %r53, %r61;
S_U16_TAIL:
    add.u64 %rd23, %rd21, %rd22;
    setp.lt.u64 %p9, %rd23, %rd17; @!%p9 bra S_U16_V4_INIT;
        ld.global.nc.u16 %r61, [%rd23];
        min.u32 %r52, %r52, %r61; max.u32 %r53, %r53, %r61;

S_U16_V4_INIT:
    sub.u64 %rd22, %rd21, %rd20; shr.u64 %rd22, %rd22, 4; cvt.u32.u64 %r56, %rd22;
    mov.u32 %r57, %r12;
    mov.u32 %r70, 0xFFFFFFFF; mov.u32 %r71, 0;
    mov.u32 %r72, 0xFFFFFFFF; mov.u32 %r73, 0;
S_U16_4X:
    add.u32 %r58, %r57, 96; setp.ge.u32 %p8, %r58, %r56; @%p8 bra S_U16_1X;
    mul.wide.u32 %rd23, %r57, 16; add.u64 %rd23, %rd20, %rd23;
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
    bra S_U16_4X;
S_U16_1X:
    setp.ge.u32 %p8, %r57, %r56; @%p8 bra S_U16_MERGE;
    mul.wide.u32 %rd23, %r57, 16; add.u64 %rd23, %rd20, %rd23;
    ld.global.nc.v4.u32 {%r74, %r75, %r76, %r77}, [%rd23+0];
    vmin2.u32.u32.u32 %r70, %r70, %r74, %r70; vmax2.u32.u32.u32 %r71, %r71, %r74, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r75, %r72; vmax2.u32.u32.u32 %r73, %r73, %r75, %r73;
    vmin2.u32.u32.u32 %r70, %r70, %r76, %r70; vmax2.u32.u32.u32 %r71, %r71, %r76, %r71;
    vmin2.u32.u32.u32 %r72, %r72, %r77, %r72; vmax2.u32.u32.u32 %r73, %r73, %r77, %r73;
    add.u32 %r57, %r57, 32;
    bra S_U16_1X;
S_U16_MERGE:
    vmin2.u32.u32.u32 %r70, %r70, %r72, %r70; vmax2.u32.u32.u32 %r71, %r71, %r73, %r71;
    and.b32 %r74, %r70, 0xFFFF; shr.u32 %r75, %r70, 16; min.u32 %r74, %r74, %r75; min.u32 %r52, %r52, %r74;
    and.b32 %r74, %r71, 0xFFFF; shr.u32 %r75, %r71, 16; max.u32 %r74, %r74, %r75; max.u32 %r53, %r53, %r74;

S_U16_RED:
    @!%p5 bra S_SCAN_RED;
    redux.sync.max.u32 %r58, %r53, 0xffffffff;
    setp.ne.u32 %p8, %r58, 0xFFFF; @%p8 bra S_SCAN_RED;
    mov.u32 %r52, 0xFFFFFFFF; mov.u32 %r53, 0; mov.u32 %r54, 1; mov.u32 %r59, %r12;
S_U16_SENT:
    setp.ge.u32 %p8, %r59, %r97; @%p8 bra S_SCAN_RED;
    mul.wide.u32 %rd23, %r59, 2; add.u64 %rd23, %rd16, %rd23;
    ld.global.nc.u16 %r61, [%rd23];
    setp.eq.u32 %p9, %r61, 0xFFFF;
    @!%p9 min.u32 %r52, %r52, %r61;
    @!%p9 max.u32 %r53, %r53, %r61;
    add.u32 %r59, %r59, 32;
    bra S_U16_SENT;

S_SCAN_NON_U16:
    mov.u32 %r59, %r12;
S_NON_U16_LOOP:
    setp.ge.u32 %p8, %r59, %r97; @%p8 bra S_SCAN_RED;
    add.u32 %r60, %r98, %r59;
    @!%p7 bra S_LD_U32;
        add.u32 %r60, %r60, %r99; cvt.u64.u32 %rd16, %r60; add.u64 %rd16, %rd15, %rd16;
        ld.global.nc.u8 %r61, [%rd16]; bra S_UPD_NON_U16;
S_LD_U32:
        shl.b32 %r60, %r60, 2; add.u32 %r60, %r60, %r99; cvt.u64.u32 %rd16, %r60; add.u64 %rd16, %rd15, %rd16;
        ld.global.nc.u32 %r61, [%rd16];
S_UPD_NON_U16:
    setp.eq.u32 %p9, %r61, %r96; and.pred %p9, %p9, %p5;
    @%p9  mov.u32 %r54, 1;
    @!%p9 min.u32 %r52, %r52, %r61;
    @!%p9 max.u32 %r53, %r53, %r61;
    add.u32 %r59, %r59, 32;
    bra S_NON_U16_LOOP;

S_SCAN_RED:
    redux.sync.min.u32 %r58, %r52, 0xffffffff;
    redux.sync.max.u32 %r59, %r53, 0xffffffff;
    redux.sync.or.b32  %r60, %r54, 0xffffffff;
    setp.eq.u32 %p1, %r12, %r116;
    @%p1 mov.u32 %r63, %r58;
    @%p1 mov.u32 %r64, %r59;
    @%p1 mov.u32 %r65, %r60;
    bra S_MISS_LOOP;

    // --- PER-STEP COMMIT (1 thread/draw, SMEM store -> 0 mega_meta writes yet!) ---
S_STEP_COMMIT:
    @!%p15 bra S_NEXT_STEP;

    setp.eq.u32 %p1, %r112, 0; @%p1 bra S_CHK_APPLY;
    mov.u32 %r113, 1;
    setp.eq.u32 %p1, %r114, 0; @%p1 bra S_CHK_APPLY;
    setp.gt.u32 %p9, %r63, %r64;
    setp.gt.u32 %p10, %r63, 0x7FFFFFFF; or.pred %p9, %p9, %p10;
    setp.gt.u32 %p10, %r64, 0x7FFFFFFF; or.pred %p9, %p9, %p10;
    @%p9 bra S_CHK_APPLY;
        shl.b32 %r99, %r65, 31; or.b32 %r99, %r99, %r64;
        mov.b64 %rd31, {%r63, %r99};
        and.b32 %r121, %r93, 1; setp.eq.u32 %p9,  %r121, 0;
        and.b32 %r122, %r94, 1; setp.eq.u32 %p10, %r122, 0;
        setp.eq.u32 %p8, %r93, 0; @%p8 bra S_PUB_W0;
        setp.eq.u32 %p8, %r94, 0; @%p8 bra S_PUB_W1;
        and.b32 %r121, %r117, 1; setp.ne.u32 %p8, %r121, 0; and.pred %p8, %p8, %p9;  @%p8 bra S_PUB_W0;
        and.b32 %r122, %r117, 2; setp.ne.u32 %p8, %r122, 0; and.pred %p8, %p8, %p10; @%p8 bra S_PUB_W1;
        xor.b32 %r121, %r101, %r92; and.b32 %r121, %r121, 1;
        setp.eq.u32 %p8, %r121, 0; and.pred %p8, %p8, %p9;  @%p8 bra S_PUB_W0;
        @%p10 bra S_PUB_W1;
        @%p9  bra S_PUB_W0;
        bra S_CHK_APPLY;
S_PUB_W1:
        mov.u64 %rd29, %rd30;
        mov.u32 %r93,  %r94;
S_PUB_W0:
        add.u32 %r118, %r93, 1;
        atom.global.cas.b32 %r100, [%rd29+0], %r93, %r118;
        setp.ne.u32 %p9, %r100, %r93; @%p9 bra S_CHK_APPLY;
        fence.acq_rel.gpu;
        st.global.u64 [%rd29+8],  %rd27;
        st.global.u64 [%rd29+16], %rd28;
        st.global.u64 [%rd29+24], %rd31;
        add.u32 %r118, %r93, 2;
        setp.eq.u32 %p9, %r118, 0;
        selp.u32 %r118, 2, %r118, %p9;
        st.release.gpu.global.u32 [%rd29+0], %r118;

S_CHK_APPLY:
    setp.eq.u32 %p1, %r113, 0; @%p1 bra S_SMEM_ST;
    and.b32 %r50, %r40, 4; setp.ne.u32 %p5, %r50, 0;
    setp.eq.u32 %p9, %r65, 0; and.pred %p9, %p9, %p5;
    @!%p9 bra S_CHK_PROF;
        and.b32 %r40, %r40, 0xFFFFFFFB;
        ld.global.u32 %r66, [%rd8+28];
        and.b32 %r66, %r66, 0xFFFFFFFD;
        st.global.u32 [%rd8+28], %r66;

S_CHK_PROF:
    setp.le.u32 %p9, %r63, %r64;
    sub.u32 %r66, %r64, %r63;
    setp.lt.u32 %p10, %r66, %r27; and.pred %p9, %p9, %p10; @!%p9 bra S_NOT_PROF;
    add.u32 %r67, %r66, 1;        // span
    shl.b32 %r68, %r67, 2;
    mul.lo.u32 %r69, %r27, 3;
    setp.lt.u32 %p9, %r68, %r69; @!%p9 bra S_NOT_PROF;
        or.b32 %r40, %r40, 16;
        st.global.u32 [%rd14+12], %r28;
        st.global.v2.u32 [%rd14+16], {%r40, %r63};
        st.global.u32 [%rd14+24], %r67;
        mul.lo.u32 %r24, %r67, %r42;
        mov.u32 %r27, %r67;
        st.global.u32 [%rd9+12], 4;
        st.global.u32 [%rd9+16], %r63;
        bra S_SMEM_ST;
S_NOT_PROF:
    and.b32 %r40, %r40, 0xFFFFFFEF;
    st.global.u32 [%rd14+16], %r40;

S_SMEM_ST:
    max.u32 %r26, %r26, 1;
    max.u32 %r27, %r27, 1;
    shl.b32 %r30, %r14, 2;
    mov.u32 %r31, s_tv;    add.u32 %r31, %r31, %r30; st.shared.u32 [%r31], %r24;
    mov.u32 %r31, s_tt;    add.u32 %r31, %r31, %r30; st.shared.u32 [%r31], %r25;
    mov.u32 %r31, s_tpi;   add.u32 %r31, %r31, %r30; st.shared.u32 [%r31], %r26;
    mov.u32 %r31, s_vpi;   add.u32 %r31, %r31, %r30; st.shared.u32 [%r31], %r27;
    mov.u32 %r31, s_vslot; add.u32 %r31, %r31, %r30; st.shared.u32 [%r31], %r19;
    add.u32 %r110, %r110, %r24;
    add.u32 %r111, %r111, %r25;

S_NEXT_STEP:
    add.u32 %r109, %r109, 1;
    bra S_STEP_LOOP;

    // --- PHASE 2: ZERO-GLOBAL-BARRIER 2-bar.sync Dual Prefix Sum ---
S_P2_WARP_SCAN:
    mov.u32 %r25, %r110;
    mov.u32 %r26, %r111;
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

    setp.eq.u32 %p1, %r12, 31; @!%p1 bra S_P2_BAR1;
        shl.b32 %r29, %r13, 2;
        mov.u32 %r30, s_wv; add.u32 %r30, %r30, %r29; st.shared.u32 [%r30], %r25;
        mov.u32 %r30, s_wt; add.u32 %r30, %r30, %r29; st.shared.u32 [%r30], %r26;
S_P2_BAR1:
    bar.sync 0;

    setp.ge.u32 %p1, %r10, 8; @%p1 bra S_P2_BAR2;
        shl.b32 %r29, %r10, 2;
        mov.u32 %r30, s_wv; add.u32 %r30, %r30, %r29; ld.shared.u32 %r31, [%r30];
        mov.u32 %r30, s_wt; add.u32 %r30, %r30, %r29; ld.shared.u32 %r32, [%r30];
        mov.u32 %r33, %r31; mov.u32 %r34, %r32;
        shfl.sync.up.b32 %r35|%p2, %r33, 1, 0, 0x000000ff; @%p2 add.u32 %r33, %r33, %r35;
        shfl.sync.up.b32 %r36|%p2, %r34, 1, 0, 0x000000ff; @%p2 add.u32 %r34, %r34, %r36;
        shfl.sync.up.b32 %r35|%p2, %r33, 2, 0, 0x000000ff; @%p2 add.u32 %r33, %r33, %r35;
        shfl.sync.up.b32 %r36|%p2, %r34, 2, 0, 0x000000ff; @%p2 add.u32 %r34, %r34, %r36;
        shfl.sync.up.b32 %r35|%p2, %r33, 4, 0, 0x000000ff; @%p2 add.u32 %r33, %r33, %r35;
        shfl.sync.up.b32 %r36|%p2, %r34, 4, 0, 0x000000ff; @%p2 add.u32 %r34, %r34, %r36;
        sub.u32 %r37, %r33, %r31;
        sub.u32 %r38, %r34, %r32;
        mov.u32 %r30, s_bv; add.u32 %r30, %r30, %r29; st.shared.u32 [%r30], %r37;
        mov.u32 %r30, s_bt; add.u32 %r30, %r30, %r29; st.shared.u32 [%r30], %r38;
        setp.eq.u32 %p2, %r10, 7; @!%p2 bra S_P2_BAR2;
            st.shared.u32 [s_tot_v], %r33;
            st.shared.u32 [s_tot_t], %r34;
S_P2_BAR2:
    bar.sync 0;

    shl.b32 %r29, %r13, 2;
    mov.u32 %r30, s_bv; add.u32 %r30, %r30, %r29; ld.shared.u32 %r31, [%r30];
    mov.u32 %r30, s_bt; add.u32 %r30, %r30, %r29; ld.shared.u32 %r32, [%r30];
    add.u32 %r31, %r31, %r25; sub.u32 %r31, %r31, %r110; // my_v_off
    add.u32 %r32, %r32, %r26; sub.u32 %r32, %r32, %r111; // my_t_off

    // --- PHASE 3: Single-Pass Vectorized BAR1 Write (0 mega_meta re-reads!) ---
    mov.u32 %r21, %r107;
S_P3_LOOP:
    setp.ge.u32 %p1, %r21, %r108; @%p1 bra S_P3_HDRS;
    shl.b32 %r29, %r21, 2;
    mov.u32 %r30, s_tv;    add.u32 %r30, %r30, %r29; ld.shared.u32 %r33, [%r30]; // tv
    mov.u32 %r30, s_tt;    add.u32 %r30, %r30, %r29; ld.shared.u32 %r34, [%r30]; // tt
    mov.u32 %r30, s_tpi;   add.u32 %r30, %r30, %r29; ld.shared.u32 %r35, [%r30]; // tpi
    mov.u32 %r30, s_vpi;   add.u32 %r30, %r30, %r29; ld.shared.u32 %r36, [%r30]; // vpi
    mov.u32 %r30, s_vslot; add.u32 %r30, %r30, %r29; ld.shared.u32 %r44, [%r30]; // vslot

    add.u32 %r22, %r1, %r21;
    mul.wide.u32 %rd8, %r22, 128; add.u64 %rd8, %rd1, %rd8;

    min.u32 %r37, %r31, %r4;      // vb
    min.u32 %r38, %r32, %r5;      // tb

    or.b32 %r39, %r33, %r34;
    setp.ne.u32 %p2, %r39, 0; @%p2 bra S_P3_LIVE;
        st.global.u32    [%rd8+92],  0;
        st.global.v4.u32 [%rd8+96],  {0, %r35, %r36, %r37};
        st.global.v2.u32 [%rd8+112], {%r38, %r38};
        st.global.u32    [%rd8+120], %r37;
        mov.u32 %r31, %r37;
        mov.u32 %r32, %r38;
        add.u32 %r21, %r21, 1;
        bra S_P3_LOOP;

S_P3_LIVE:
    mov.u32 %r40, %r33;
    mov.u32 %r41, %r34;
    sub.u32 %r42, %r4, %r37;
    sub.u32 %r43, %r5, %r38;
    setp.ge.u32 %p2, %r37, %r4;
    setp.gt.u32 %p3, %r40, %r42; or.pred %p2, %p2, %p3;
    setp.ge.u32 %p3, %r38, %r5;  or.pred %p2, %p2, %p3;
    setp.gt.u32 %p3, %r41, %r43; or.pred %p2, %p2, %p3;
    @%p2 mov.u32 %r40, 0;
    @%p2 mov.u32 %r41, 0;

    add.u32 %r31, %r37, %r40;     // vb + tv
    add.u32 %r32, %r38, %r41;     // tb + tt
    st.global.u32    [%rd8+92],  %r40;
    st.global.v4.u32 [%rd8+96],  {%r41, %r35, %r36, %r37};
    st.global.v2.u32 [%rd8+112], {%r38, %r32};
    st.global.u32    [%rd8+120], %r31;

    mul.wide.u32 %rd9, %r44, 256; add.u64 %rd9, %rd4, %rd9;
    st.global.u32 [%rd9+0],  %r40;
    st.global.u32 [%rd9+64], %r36;
    st.global.u32 [%rd9+76], %r37;
    add.u32 %r21, %r21, 1;
    bra S_P3_LOOP;

S_P3_HDRS:
    setp.ne.u32 %p1, %r10, 0; @%p1 bra S_EXIT;
    ld.shared.u32 %r45, [s_tot_v];
    ld.shared.u32 %r46, [s_tot_t];
    min.u32 %r45, %r45, %r4;
    min.u32 %r46, %r46, %r5;
    st.global.v2.u32 [%rd5+48], {%r45, %r46};
    add.u64 %rd10, %rd5, 16916;
    st.global.u32 [%rd10+0], %r46;
    st.global.u32 [%rd10+4], %r45;

    add.u32 %r47, %r46, 63; shr.u32 %r47, %r47, 6; min.u32 %r47, %r47, 624;
    add.u32 %r48, %r45, 127; shr.u32 %r48, %r48, 7; min.u32 %r48, %r48, 624;
    setp.gt.u32 %p2, %r47, 0; selp.u32 %r49, 1, 0, %p2;
    setp.gt.u32 %p3, %r48, 0; selp.u32 %r50, 1, 0, %p3;
    add.u64 %rd10, %rd5, 16976;
    st.global.v4.u32 [%rd10+0],  {%r47, %r49, %r49, 0};
    st.global.v4.u32 [%rd10+16], {%r48, %r50, %r50, 0};

S_EXIT:
    ret;
}
)PTX";

// ============================================================================
// PTX MODULE 2: hopper_painter_subtile_fine (sm_90a, PTX 8.2, 0 B .local)
//   16-Way 4x4 Warp-Only Split-Warp Sub-Tile Fine (32 threads/CTA = 1 warp, 256 CTAs on 64x64!):
//     - Zero SMEM atomics (1-cycle vote.sync.ballot + popc compaction!)
//     - 4x tighter 4x4 sub-tile AABB cull BEFORE loading TriSetup v0..v2
//     - 2x pixel throughput via split-warp (lanes 0..15 even tris, lanes 16..31 odd tris + shfl.bfly merge!)
//     - 1-cycle redux.sync.min.u32 subtile_min_tid early-cull (zero s_wmin, zero extra barriers!)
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
.maxntid 32, 1, 1
{
    .shared .align 16 .b8 s_e0[512];      // 32 * 16B
    .shared .align 16 .b8 s_e1[512];      // 32 * 16B
    .shared .align 16 .b8 s_e2[512];      // 32 * 16B
    .shared .align 16 .b8 s_zinv[512];    // 32 * 16B
    .shared .align 16 .b8 s_bbox[512];    // 32 * 16B
    .shared .align 4  .u32 s_tid_tl[32];  // 128B (Total SMEM = 2,688 B!)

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

    mov.u32 %r8, %ctaid.x;        // 0 .. tiles_x*tiles_y*16 - 1
    shr.u32 %r9, %r8, 4;          // tile_id
    and.b32 %r10, %r8, 15;        // sub_q (0..15)
    div.u32 %r11, %r9, %r3;       // tile_y
    mul.lo.u32 %r12, %r11, %r3;
    sub.u32 %r12, %r9, %r12;      // tile_x

    mov.u32 %r13, %tid.x;         // lid (0..31)
    shr.u32 %r33, %r13, 4;        // half (0 or 1: even vs odd tri split!)
    and.b32 %r34, %r13, 15;       // pid (0..15)
    and.b32 %r14, %r34, 3;        // lx (0..3)
    shr.u32 %r15, %r34, 2;        // ly (0..3)
    and.b32 %r16, %r10, 3;        // qx (0..3)
    shr.u32 %r17, %r10, 2;        // qy (0..3)

    shl.b32 %r18, %r12, 4;        // tile_x * 16
    shl.b32 %r19, %r16, 2;        // qx * 4
    add.u32 %r18, %r18, %r19;     // sx0
    shl.b32 %r20, %r11, 4;        // tile_y * 16
    shl.b32 %r21, %r17, 2;        // qy * 4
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
        ld.global.nc.f32 %f3, [%rd8];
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
    add.f32 %f6, %f4, 0f40800000; // sx1_f = sx0 + 4.0
    add.f32 %f7, %f5, 0f40800000; // sy1_f = sy0 + 4.0
    cvt.rn.f32.u32 %f8, %r22; add.f32 %f8, %f8, 0f3F000000; // fx = px + 0.5
    cvt.rn.f32.u32 %f9, %r23; add.f32 %f9, %f9, 0f3F000000; // fy = py + 0.5

    mul.lo.u32 %r28, %r9, %r4;    // bin_base = tile_id * max_tris
    add.u32 %r29, %r24, 31;
    shr.u32 %r29, %r29, 5;        // n_batches = (total + 31) / 32

    // 1-cycle initial subtile_min_tid directly via redux.sync.min.u32 (0 SMEM, 0 bar!)
    selp.u32 %r31, %r27, 0xFFFFFFFF, %p4;
    redux.sync.min.u32 %r30, %r31, 0xffffffff;

    mov.u32 %r37, 0;              // bi = 0
REVERSE_LOOP:
    setp.ge.u32 %p5, %r37, %r29;
    @%p5 bra WRITE_VIS;
    sub.u32 %r38, %r29, 1;
    sub.u32 %r38, %r38, %r37;
    shl.b32 %r38, %r38, 5;        // base = (n_batches - 1 - bi) * 32
    sub.u32 %r39, %r24, %r38;
    min.u32 %r39, %r39, 32;       // count = min(32, total - base)

    setp.lt.u32 %p10, %r13, %r39; // keep = (lid < count)
    @!%p10 bra LOAD_BALLOT;

    add.u32 %r40, %r28, %r38;
    add.u32 %r40, %r40, %r13;
    mul.wide.u32 %rd8, %r40, 4;
    add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.u32 %r41, [%rd8]; // tid

    // Reverse painter_only early-cull BEFORE HBM3 TriSetup load!
    setp.ge.u32 %p10, %r41, %r30;
    @!%p10 bra LOAD_BALLOT;

    mul.wide.u32 %rd11, %r41, 80;
    add.u64 %rd11, %rd1, %rd11;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd11+48]; // inv_area, minx, miny, maxx
    ld.global.nc.u32    %r42,                     [%rd11+76]; // idx.w
    and.b32 %r43, %r42, 0xFFFF;
    cvt.rn.f32.u32 %f14, %r43;    // maxy_f

    // Tight 4x4 sub-tile AABB overlap test BEFORE loading v0..v2!
    add.f32 %f15, %f13, 0f3F800000; // maxx + 1
    add.f32 %f16, %f14, 0f3F800000; // maxy + 1
    setp.gt.f32 %p5, %f6, %f11;   // sx1 > minx
    setp.le.f32 %p6, %f4, %f15;   and.pred %p5, %p5, %p6; // sx0 <= maxx + 1
    setp.gt.f32 %p6, %f7, %f12;   and.pred %p5, %p5, %p6; // sy1 > miny
    setp.le.f32 %p6, %f5, %f16;   and.pred %p10, %p5, %p6; // sy0 <= maxy + 1

LOAD_BALLOT:
    // 1-cycle zero-atomic warp ballot compaction!
    vote.sync.ballot.b32 %r46, %p10, 0xffffffff;
    popc.b32 %r49, %r46;          // valid_cnt (register-resident in all 32 lanes!)
    setp.eq.u32 %p5, %r49, 0;
    @%p5 bra NEXT_BATCH_NO_BAR;

    @!%p10 bra LOAD_DONE;

    ld.global.nc.v4.f32 {%f17, %f18, %f19, %f20}, [%rd11+0];  // s0.x, s0.y, z0, invw0
    ld.global.nc.v4.f32 {%f21, %f22, %f23, %f24}, [%rd11+16]; // s1.x, s1.y, z1, invw1
    ld.global.nc.v4.f32 {%f25, %f26, %f27, %f28}, [%rd11+32]; // s2.x, s2.y, z2, invw2

    // Build IEEE-754 watertight canonical edges & top-left flags
    sub.f32 %f29, %f25, %f21; sub.f32 %f30, %f26, %f22; // d0 = s2 - s1
    sub.f32 %f31, %f17, %f25; sub.f32 %f32, %f18, %f26; // d1 = s0 - s2
    sub.f32 %f33, %f21, %f17; sub.f32 %f34, %f22, %f18; // d2 = s1 - s0

    setp.lt.f32 %p6, %f30, 0f00000000; setp.eq.f32 %p7, %f30, 0f00000000; setp.gt.f32 %p8, %f29, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.u32 %r44, 0x20000000, 0, %p6;
    setp.lt.f32 %p6, %f32, 0f00000000; setp.eq.f32 %p7, %f32, 0f00000000; setp.gt.f32 %p8, %f31, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.u32 %r45, 0x40000000, 0, %p6; or.b32 %r44, %r44, %r45;
    setp.lt.f32 %p6, %f34, 0f00000000; setp.eq.f32 %p7, %f34, 0f00000000; setp.gt.f32 %p8, %f33, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.u32 %r45, 0x80000000, 0, %p6; or.b32 %r44, %r44, %r45;
    and.b32 %r45, %r41, 0x0FFFFFFF;
    or.b32 %r44, %r44, %r45;      // packed tid_tl

    mov.u32 %r47, %lanemask_lt;
    and.b32 %r47, %r46, %r47;
    popc.b32 %r46, %r47;          // compact slot = popc(ballot & lanemask_lt)
    shl.b32 %r47, %r46, 4;        // slot * 16

    setp.lt.f32 %p6, %f22, %f26; setp.eq.f32 %p7, %f22, %f26; setp.lt.f32 %p8, %f21, %f25; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    sub.f32 %f35, %f21, %f25; neg.f32 %f35, %f35;
    sub.f32 %f36, %f22, %f26; neg.f32 %f36, %f36;
    selp.f32 %f37, %f21, %f25, %p6; selp.f32 %f38, %f22, %f26, %p6;
    selp.f32 %f39, %f29, %f35, %p6; selp.f32 %f40, %f30, %f36, %p6;
    mov.u32 %r48, s_e0;   add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f37, %f38, %f39, %f40};

    setp.lt.f32 %p6, %f26, %f18; setp.eq.f32 %p7, %f26, %f18; setp.lt.f32 %p8, %f25, %f17; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    sub.f32 %f35, %f25, %f17; neg.f32 %f35, %f35;
    sub.f32 %f36, %f26, %f18; neg.f32 %f36, %f36;
    selp.f32 %f37, %f25, %f17, %p6; selp.f32 %f38, %f26, %f18, %p6;
    selp.f32 %f39, %f31, %f35, %p6; selp.f32 %f40, %f32, %f36, %p6;
    mov.u32 %r48, s_e1;   add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f37, %f38, %f39, %f40};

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

    // 2-Way Split-Warp Raster: lanes 0..15 evaluate even tris (0,2,4..), lanes 16..31 evaluate odd tris (1,3,5..)!
    @!%p4 bra AFTER_PIXEL_LOOP;
    mov.u32 %r50, %r33;           // k = half (0 or 1), stride 2!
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
    mul.rn.f32 %f41, %f38, %f40; neg.f32 %f42, %f41; fma.rn.f32 %f42, %f38, %f40, %f42;
    neg.f32 %f41, %f41; fma.rn.f32 %f41, %f37, %f39, %f41; sub.rn.f32 %f41, %f41, %f42; // e0
    and.b32 %r55, %r53, 0x20000000; setp.ne.u32 %p6, %r55, 0;
    setp.lt.f32 %p7, %f41, 0f00000000; setp.le.f32 %p8, %f41, 0f00000000;
    selp.u32 %r56, 1, 0, %p7; selp.u32 %r57, 1, 0, %p8; selp.u32 %r56, %r56, %r57, %p6;
    setp.ne.u32 %p6, %r56, 0; @%p6 bra NEXT_TRI;

    mov.u32 %r52, s_e1; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    sub.f32 %f39, %f9, %f36; sub.f32 %f40, %f8, %f35;
    mul.rn.f32 %f43, %f38, %f40; neg.f32 %f42, %f43; fma.rn.f32 %f42, %f38, %f40, %f42;
    neg.f32 %f43, %f43; fma.rn.f32 %f43, %f37, %f39, %f43; sub.rn.f32 %f43, %f43, %f42; // e1
    and.b32 %r55, %r53, 0x40000000; setp.ne.u32 %p6, %r55, 0;
    setp.lt.f32 %p7, %f43, 0f00000000; setp.le.f32 %p8, %f43, 0f00000000;
    selp.u32 %r56, 1, 0, %p7; selp.u32 %r57, 1, 0, %p8; selp.u32 %r56, %r56, %r57, %p6;
    setp.ne.u32 %p6, %r56, 0; @%p6 bra NEXT_TRI;

    mov.u32 %r52, s_e2; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    sub.f32 %f39, %f9, %f36; sub.f32 %f40, %f8, %f35;
    mul.rn.f32 %f44, %f38, %f40; neg.f32 %f42, %f44; fma.rn.f32 %f42, %f38, %f40, %f42;
    neg.f32 %f44, %f44; fma.rn.f32 %f44, %f37, %f39, %f44; sub.rn.f32 %f44, %f44, %f42; // e2
    and.b32 %r55, %r53, 0x80000000; setp.ne.u32 %p6, %r55, 0;
    setp.lt.f32 %p7, %f44, 0f00000000; setp.le.f32 %p8, %f44, 0f00000000;
    selp.u32 %r56, 1, 0, %p7; selp.u32 %r57, 1, 0, %p8; selp.u32 %r56, %r56, %r57, %p6;
    setp.ne.u32 %p6, %r56, 0; @%p6 bra NEXT_TRI;

    // Canonical depth clamp & NaN check: z0 + (z1-z0)*l1 + (z2-z0)*l2
    mov.u32 %r52, s_zinv; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    mul.rn.f32 %f39, %f41, %f38;
    mul.rn.f32 %f40, %f43, %f38;
    sub.rn.f32 %f42, 0f3F800000, %f39; sub.rn.f32 %f42, %f42, %f40;
    sub.rn.f32 %f36, %f36, %f35;
    sub.rn.f32 %f37, %f37, %f35;
    fma.rn.f32 %f45, %f40, %f36, %f35;
    fma.rn.f32 %f45, %f42, %f37, %f45;
    max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000;
    setp.ge.f32 %p6, %f45, 0f00000000;
    setp.le.f32 %p7, %f45, 0f3F800000;
    and.pred %p6, %p6, %p7;
    @!%p6 bra NEXT_TRI;

    not.b32 %r58, %r54;
    mov.b64 %rd12, {%r54, %r58};
    setp.lt.u64 %p6, %rd12, %rd10;
    @!%p6 bra NEXT_TRI;
        mov.u64 %rd10, %rd12;
        mov.u32 %r27, %r54;

NEXT_TRI:
    add.u32 %r50, %r50, 2;        // stride 2!
    bra PIXEL_LOOP;

AFTER_PIXEL_LOOP:
    // 1-cycle split-warp merge (lane i <-> lane i+16) + 1-cycle redux.sync.min.u32!
    mov.b64 {%r58, %r59}, %rd10;
    shfl.sync.bfly.b32 %r60, %r58, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r61, %r59, 16, 31, 0xffffffff;
    mov.b64 %rd12, {%r60, %r61};
    min.u64 %rd10, %rd10, %rd12;
    shfl.sync.bfly.b32 %r58, %r27, 16, 31, 0xffffffff;
    max.u32 %r27, %r27, %r58;

    selp.u32 %r31, %r27, 0xFFFFFFFF, %p4;
    redux.sync.min.u32 %r32, %r31, 0xffffffff;
    max.u32 %r30, %r30, %r32;

NEXT_BATCH_NO_BAR:
    add.u32 %r37, %r37, 1;
    bra REVERSE_LOOP;

WRITE_VIS:
    setp.ne.u32 %p5, %r33, 0;     // ONLY half 0 (lanes 0..15) writes the 4x4 pixels!
    @%p5 bra CLEANUP_ONLY;
    @!%p2 bra CLEANUP_ONLY;
    setp.eq.u64 %p5, %rd10, %rd9;
    @%p5 bra CLEANUP_ONLY;
        mul.wide.u32 %rd8, %r25, 8;
        add.u64 %rd8, %rd4, %rd8;
        st.global.u64 [%rd8], %rd10;

CLEANUP_ONLY:
    // Race-free 16-CTA tile cleanup using sync[64 + tile_id] (offset 256 + tile_id*4)!
    bar.sync 0;
    setp.ne.u32 %p5, %r13, 0;
    @%p5 bra EXIT;
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd13, %rd6, %rd13;
    add.u64 %rd13, %rd13, 256;
    atom.global.acq_rel.gpu.add.u32 %r59, [%rd13], 1;
    setp.ne.u32 %p5, %r59, 15;    // 16th (last) sub-tile CTA?
    @%p5 bra EXIT;
        st.global.u32 [%rd13], 0;
        st.global.u32 [%rd7], 0;
        and.b32 %r60, %r5, 32768;
        setp.ne.u32 %p6, %r60, 0;
        @%p6 bra EXIT;
            add.u32 %r61, %r7, 8;
            add.u32 %r61, %r61, %r9;
            mul.wide.u32 %rd14, %r61, 4;
            add.u64 %rd14, %rd2, %rd14;
            st.global.u32 [%rd14], 0;

EXIT:
    ret;
}
)PTX";

// ============================================================================
// PTX MODULE 2B: hopper_painter64_fine (sm_90a, PTX 8.2, 0 B .local)
//   v2.0 4-Warp (128 threads/CTA = 13.1 warps/SM) 8-Way Split-Warp 4x4 Sub-Tile
//   Strict-Descending 64-bit 8x8 Bitmask Painter Fine (256 CTAs on 64x64!):
//     - Uniform 4-chunk chunk_or skip (0 barriers, 0 mask8 loads on empty 128-tri blocks)
//     - 4x tighter 8x8 bitmask + 4x4 AABB cull before TriSetup v0..v2 loads
//     - Strict descending tid order -> IMMEDIATE full-subtile coverage early exit!
//     - Zero tile_counts/active_tiles/sync cleanup atomics!
// ============================================================================
static const char* kPtxPainter64Fine = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_painter64_fine(
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
    .param .u64 p_vis,
    .param .u64 p_depth,
    .param .u32 p_tri_count,
    .param .u32 p_width,
    .param .u32 p_height,
    .param .u32 p_tx,
    .param .u32 p_ty,
    .param .u32 p_flags,
    .param .f32 p_min_db,
    .param .f32 p_max_db,
    .param .u32 p_meta_idx
)
.maxntid 128, 1, 1
{
    .shared .align 16 .b8  s_e0[2048];     // 128 * 16B
    .shared .align 16 .b8  s_e1[2048];     // 128 * 16B
    .shared .align 16 .b8  s_e2[2048];     // 128 * 16B
    .shared .align 16 .b8  s_bbox[2048];   // 128 * 16B
    .shared .align 16 .b8  s_zinv[2048];   // 128 * 16B: {v0.z, v1.z, v2.z, inv_area} (dtest mode)
    .shared .align 4  .u32 s_tid_tl[128];  // 512B
    .shared .align 4  .u32 s_tkey[128];    // 512B: tri_best_dkey (pre-edge depth early-reject!)
    .shared .align 4  .u32 s_wcnt[4];      // 16B
    .shared .align 8  .u64 s_wbest[64];    // 512B (4 warps x 16 pixels)
    .shared .align 8  .u64 s_orig[16];     // 128B
    .shared .align 4  .f32 s_refd[16];     // 64B (per-pixel ref_d in dtest mode)

    .reg .u64 %rd<18>;
    .reg .u32 %r<84>;
    .reg .f32 %f<54>;
    .reg .pred %p<24>;

    ld.param.u64 %rd1, [p_tris];
    ld.param.u64 %rd2, [p_tile_counts];
    ld.param.u64 %rd3, [p_tile_bins];
    ld.param.u64 %rd4, [p_vis];
    ld.param.u64 %rd5, [p_depth];

    ld.param.u32 %r1, [p_tri_count];
    ld.param.u32 %r2, [p_width];
    ld.param.u32 %r3, [p_height];
    ld.param.u32 %r4, [p_tx];
    ld.param.u32 %r5, [p_ty];
    ld.param.u32 %r6, [p_flags];
    ld.param.f32 %f1, [p_min_db];
    ld.param.f32 %f2, [p_max_db];
    ld.param.u32 %r7, [p_meta_idx];

    mov.u32 %r10, %tid.x;         // lid (0..127)
    shr.u32 %r11, %r10, 5;        // warp (0..3)
    and.b32 %r12, %r10, 31;       // lane (0..31)
    shr.u32 %r13, %r10, 4;        // half_id (0..7)
    and.b32 %r14, %r10, 15;       // pid (0..15)

    shl.b32 %r15, %r4, 2;         // sub_tx = tx * 4
    mov.u32 %r16, %ctaid.x;       // sub_id
    div.u32 %r17, %r16, %r15;     // qy (0..ty*4-1)
    mul.lo.u32 %r18, %r17, %r15;
    sub.u32 %r18, %r16, %r18;     // qx (0..tx*4-1)

    shl.b32 %r19, %r18, 2;        // sx0 = qx * 4
    shl.b32 %r20, %r17, 2;        // sy0 = qy * 4
    and.b32 %r40, %r14, 3;        // lx (0..3)
    shr.u32 %r41, %r14, 2;        // ly (0..3)
    add.u32 %r21, %r19, %r40;     // px
    add.u32 %r22, %r20, %r41;     // py

    setp.lt.u32 %p2, %r21, %r2;
    setp.lt.u32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;       // in_bounds
    mad.lo.u32 %r23, %r22, %r2, %r21;
    selp.u32 %r23, %r23, 0, %p2;  // pidx

    // 8x8 cell bit inside 64-bit mask (word 0 or 1, bit 0..31)
    shr.u32 %r40, %r17, 1;
    shl.b32 %r40, %r40, 3;
    shr.u32 %r41, %r18, 1;
    or.b32  %r24, %r40, %r41;     // c8 (0..63)
    shr.u32 %r25, %r24, 5;
    shl.b32 %r25, %r25, 2;        // my_word_byte (0 or 4)
    and.b32 %r40, %r24, 31;
    mov.u32 %r41, 1;
    shl.b32 %r26, %r41, %r40;     // my_bit32

    // Depth test mode predicates (%p15 = dtest && dop in {1,3,4,6}, %p16 = greater_wins, %p17 = strict LESS/GREATER)
    and.b32 %r40, %r6, 8;
    shr.u32 %r41, %r6, 4; and.b32 %r41, %r41, 7;
    setp.eq.u32 %p16, %r41, 4; setp.eq.u32 %p5, %r41, 6; or.pred %p16, %p16, %p5;
    setp.eq.u32 %p6,  %r41, 1; setp.eq.u32 %p7, %r41, 3; or.pred %p6,  %p6,  %p7;
    or.pred %p15, %p16, %p6;
    setp.ne.u32 %p5, %r40, 0;
    and.pred %p15, %p15, %p5;
    setp.eq.u32 %p17, %r41, 1; setp.eq.u32 %p5, %r41, 4; or.pred %p17, %p17, %p5;

    // Depth bounds check (if flags & 262144)
    and.b32 %r40, %r6, 262144;
    setp.ne.u32 %p3, %r40, 0;
    mov.pred %p4, %p2;            // peel_active
    @!%p3 bra P64F_LD_ORIG;
    @!%p2 bra P64F_LD_ORIG;
        mul.wide.u32 %rd8, %r23, 4;
        add.u64 %rd8, %rd5, %rd8;
        ld.global.nc.f32 %f3, [%rd8];
        setp.ge.f32 %p5, %f3, %f1;
        setp.le.f32 %p6, %f3, %f2;
        and.pred %p4, %p5, %p6;

P64F_LD_ORIG:
    setp.ge.u32 %p5, %r10, 16;
    @%p5 bra P64F_ORIG_BAR;
        mov.u64 %rd9, 0xFFFFFFFFFFFFFFFF;
        selp.f32 %f46, 0f00000000, 0f3F800000, %p16;
        @!%p2 bra P64F_ST_ORIG;
            mul.wide.u32 %rd8, %r23, 8;
            add.u64 %rd8, %rd4, %rd8;
            ld.global.u64 %rd9, [%rd8];
            @!%p15 bra P64F_ST_ORIG;
            mul.wide.u32 %rd8, %r23, 4;
            add.u64 %rd8, %rd5, %rd8;
            ld.global.f32 %f46, [%rd8];
P64F_ST_ORIG:
        shl.b32 %r40, %r14, 3;
        mov.u32 %r41, s_orig; add.u32 %r41, %r41, %r40;
        st.shared.u64 [%r41], %rd9;
        @!%p15 bra P64F_ORIG_BAR;
        shl.b32 %r40, %r14, 2;
        mov.u32 %r41, s_refd; add.u32 %r41, %r41, %r40;
        st.shared.f32 [%r41], %f46;
P64F_ORIG_BAR:
    bar.sync 0;

    shl.b32 %r40, %r14, 3;
    mov.u32 %r41, s_orig; add.u32 %r41, %r41, %r40;
    ld.shared.u64 %rd9, [%r41];   // orig_vis
    mov.u64 %rd10, %rd9;          // best
    mov.f32 %f45, 0f3F800000;
    mov.f32 %f46, 0f3F800000;
    mov.u32 %r30, 0;
    @%p15 bra P64F_INIT_DTEST;
    setp.ne.u64 %p5, %rd10, 0xFFFFFFFFFFFFFFFF;
    and.pred %p5, %p5, %p2;
    cvt.u32.u64 %r27, %rd10;
    selp.u32 %r27, %r27, 0, %p5;  // best_tid

    add.u32 %r32, %r27, 1;
    selp.u32 %r32, %r32, 0, %p5;
    selp.u32 %r32, %r32, 0xFFFFFFFF, %p4;
    redux.sync.min.u32 %r30, %r32, 0xffffffff; // subtile_min_tid_p1
    setp.eq.u32 %p5, %r30, 0xFFFFFFFF;
    @%p5 bra P64F_EXIT;
    bra P64F_INIT_DONE;

P64F_INIT_DTEST:
    vote.sync.any.pred %p5, %p4, 0xffffffff;
    @!%p5 bra P64F_EXIT;
    shl.b32 %r40, %r14, 2;
    mov.u32 %r41, s_refd; add.u32 %r41, %r41, %r40;
    ld.shared.f32 %f46, [%r41];   // ref_d
    mov.f32 %f45, %f46;           // best_d = ref_d
    setp.ne.u64 %p5, %rd10, 0xFFFFFFFFFFFFFFFF;
    and.pred %p5, %p5, %p2;
    @!%p5 bra P64F_INIT_DKEY;
        shr.u64 %rd8, %rd10, 32; cvt.u32.u64 %r40, %rd8;
        setp.le.u32 %p6, %r40, 0x3F800000;
        @!%p6 bra P64F_INIT_DKEY;
        sub.u32 %r41, 0x3F800000, %r40;
        selp.u32 %r40, %r41, %r40, %p16;
        mov.b32 %f47, %r40;
        min.f32 %f48, %f46, %f47;
        max.f32 %f49, %f46, %f47;
        selp.f32 %f45, %f49, %f48, %p16;
P64F_INIT_DKEY:
    max.f32 %f47, %f45, 0f00000000;
    min.f32 %f47, %f47, 0f3F800000;
    mov.b32 %r27, %f47; and.b32 %r27, %r27, 0x7FFFFFFF;
    sub.u32 %r40, 0x3F800000, %r27;
    selp.u32 %r27, %r40, %r27, %p16; // best_hi (d_key)
    setp.eq.f32 %p5, %f45, %f45;
    selp.u32 %r27, %r27, 0x3F800000, %p5;
P64F_INIT_DONE:

    cvt.rn.f32.u32 %f4, %r19;                     // sx0_f
    cvt.rn.f32.u32 %f5, %r20;                     // sy0_f
    add.f32 %f6, %f4, 0f40800000;                 // sx1_f = sx0 + 4.0
    add.f32 %f7, %f5, 0f40800000;                 // sy1_f = sy0 + 4.0
    cvt.rn.f32.u32 %f8, %r21; add.f32 %f8, %f8, 0f3F000000; // fx = px + 0.5
    cvt.rn.f32.u32 %f9, %r22; add.f32 %f9, %f9, 0f3F000000; // fy = py + 0.5

    // Precompute n_chunks (%r28), chunk_off_bytes (%r29), extra_off_bytes (%r31)
    add.u32 %r28, %r1, 31; shr.u32 %r28, %r28, 5;
    shl.b32 %r29, %r28, 8;
    add.u32 %r31, %r28, 31; and.b32 %r31, %r31, 0xFFFFFFE0; shl.b32 %r31, %r31, 3;
    add.u32 %r31, %r29, %r31;

    // Phase A: Clipped extra_list (extra_tid >= extra_t_base > tri_count!)
    add.u32 %r40, %r7, 1;
    mul.wide.u32 %rd8, %r40, 4; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.u32 %r33, [%rd8];
    min.u32 %r33, %r33, 4096;     // extra_cnt
    mov.u32 %r34, 0;              // eb = 0
    setp.ne.u32 %p19, %r33, 0;    // in_extra_phase
    @!%p19 bra P64F_START_MAIN;

P64F_EXTRA_LOOP:
    setp.ge.u32 %p5, %r34, %r33;
    @%p5 bra P64F_START_MAIN;
    add.u32 %r35, %r34, %r10;     // ei = eb + lid
    setp.lt.u32 %p10, %r35, %r33;
    @!%p10 bra P64F_BATCH_COMMON;
        cvt.u64.u32 %rd8, %r31; add.u64 %rd8, %rd3, %rd8;
        mul.wide.u32 %rd11, %r35, 16; add.u64 %rd8, %rd8, %rd11;
        ld.global.nc.u32 %r41, [%rd8+0]; // e_tid
        add.u32 %r42, %r25, 8;
        cvt.u64.u32 %rd11, %r42; add.u64 %rd8, %rd8, %rd11;
        ld.global.nc.u32 %r42, [%rd8];   // e_mask_word
        and.b32 %r42, %r42, %r26;
        setp.ne.u32 %p10, %r42, 0;
        bra P64F_BATCH_COMMON;

P64F_START_MAIN:
    setp.ne.u32 %p19, %r10, %r10; // in_extra_phase = false
    add.u32 %r36, %r28, 3; shr.u32 %r36, %r36, 2; // c4 = ceil(n_chunks / 4)

P64F_MAIN_LOOP:
    setp.eq.u32 %p5, %r36, 0;
    @%p5 bra P64F_WRITE_VIS;
    sub.u32 %r36, %r36, 1;
    shl.b32 %r37, %r36, 7;        // base = c4 * 128
    add.u32 %r38, %r37, 128;
    min.u32 %r38, %r38, %r1;      // end_excl = min(base + 128, tri_count)

    // Strict Descending Coverage Early-Exit (painter mode only): all active pixels already have best_tid >= end_excl - 1!
    @%p15 bra P64F_AFTER_PEARLY;
    setp.ge.u32 %p5, %r30, %r38;
    @%p5 bra P64F_WRITE_VIS;
P64F_AFTER_PEARLY:

    // Uniform 4-chunk chunk_or check (0 barriers, 0 mask8 loads on empty 128-tri blocks!)
    shl.b32 %r39, %r36, 2;        // c0 = c4 * 4
    cvt.u64.u32 %rd8, %r29; add.u64 %rd8, %rd3, %rd8;
    cvt.u64.u32 %rd11, %r25; add.u64 %rd8, %rd8, %rd11;
    mul.wide.u32 %rd11, %r39, 8; add.u64 %rd8, %rd8, %rd11;

    mov.u32 %r64, 0; mov.u32 %r65, 0; mov.u32 %r66, 0; mov.u32 %r67, 0;
    setp.lt.u32 %p5, %r39, %r28; @%p5 ld.global.nc.u32 %r64, [%rd8+0];
    add.u32 %r40, %r39, 1; setp.lt.u32 %p5, %r40, %r28; @%p5 ld.global.nc.u32 %r65, [%rd8+8];
    add.u32 %r40, %r39, 2; setp.lt.u32 %p5, %r40, %r28; @%p5 ld.global.nc.u32 %r66, [%rd8+16];
    add.u32 %r40, %r39, 3; setp.lt.u32 %p5, %r40, %r28; @%p5 ld.global.nc.u32 %r67, [%rd8+24];

    or.b32 %r40, %r64, %r65; or.b32 %r40, %r40, %r66; or.b32 %r40, %r40, %r67;
    and.b32 %r40, %r40, %r26;
    setp.eq.u32 %p5, %r40, 0;
    @%p5 bra P64F_MAIN_LOOP;

    // Select my warp's chunk_or word
    setp.eq.u32 %p5, %r11, 0; selp.u32 %r40, %r64, %r65, %p5;
    setp.eq.u32 %p5, %r11, 2; selp.u32 %r42, %r66, %r67, %p5;
    setp.lt.u32 %p5, %r11, 2; selp.u32 %r40, %r40, %r42, %p5;
    and.b32 %r40, %r40, %r26;
    setp.ne.u32 %p10, %r40, 0;

    add.u32 %r41, %r37, %r10;     // tid = base + lid
    setp.lt.u32 %p5, %r41, %r1;
    and.pred %p10, %p10, %p5;
    @!%p10 bra P64F_BATCH_COMMON;
        mul.wide.u32 %rd8, %r41, 8; add.u64 %rd8, %rd3, %rd8;
        cvt.u64.u32 %rd11, %r25; add.u64 %rd8, %rd8, %rd11;
        ld.global.nc.u32 %r42, [%rd8];
        and.b32 %r42, %r42, %r26;
        setp.ne.u32 %p10, %r42, 0;

P64F_BATCH_COMMON:
    @!%p10 bra P64F_BALLOT;
    // Early-cull BEFORE TriSetup HBM3 load (painter mode only): skip if tid + 1 <= subtile_min_tid_p1!
    @%p15 bra P64F_LOAD_AABB;
    add.u32 %r42, %r41, 1;
    setp.gt.u32 %p10, %r42, %r30;
    @!%p10 bra P64F_BALLOT;
P64F_LOAD_AABB:

    mul.wide.u32 %rd11, %r41, 80;
    add.u64 %rd11, %rd1, %rd11;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd11+48]; // inv_area, minx, miny, maxx
    ld.global.nc.u32    %r42,                     [%rd11+76]; // idx.w
    and.b32 %r43, %r42, 0xFFFF;
    cvt.rn.f32.u32 %f14, %r43;    // maxy_f

    // 4x4 sub-tile AABB test BEFORE v0..v2 load!
    add.f32 %f15, %f13, 0f3F800000; // maxx + 1.0
    add.f32 %f16, %f14, 0f3F800000; // maxy + 1.0
    setp.lt.f32 %p5, %f11, %f6;
    setp.gt.f32 %p6, %f15, %f4; and.pred %p5, %p5, %p6;
    setp.lt.f32 %p6, %f12, %f7; and.pred %p5, %p5, %p6;
    setp.gt.f32 %p6, %f16, %f5; and.pred %p10, %p5, %p6;

P64F_BALLOT:
    vote.sync.ballot.b32 %r46, %p10, 0xffffffff;
    popc.b32 %r47, %r46;
    setp.ne.u32 %p5, %r12, 0;
    @%p5 bra P64F_CNT_BAR;
        shl.b32 %r48, %r11, 2;
        mov.u32 %r49, s_wcnt; add.u32 %r49, %r49, %r48;
        st.shared.u32 [%r49], %r47;
P64F_CNT_BAR:
    bar.sync 0;

    ld.shared.u32 %r68, [s_wcnt+0];
    ld.shared.u32 %r69, [s_wcnt+4];
    ld.shared.u32 %r70, [s_wcnt+8];
    ld.shared.u32 %r71, [s_wcnt+12];
    add.u32 %r72, %r68, %r69;
    add.u32 %r73, %r72, %r70;
    add.u32 %r49, %r73, %r71;     // tot_cnt
    setp.eq.u32 %p5, %r49, 0;
    @!%p5 bra P64F_COMPACT;
        bar.sync 0;
        bra P64F_BATCH_NEXT;

P64F_COMPACT:
    @!%p10 bra P64F_LOAD_DONE;
    setp.eq.u32 %p5, %r11, 0; selp.u32 %r47, 0,    %r68, %p5;
    setp.eq.u32 %p5, %r11, 2; selp.u32 %r48, %r72, %r73, %p5;
    setp.lt.u32 %p5, %r11, 2; selp.u32 %r47, %r47, %r48, %p5; // w_base
    mov.u32 %r48, %lanemask_lt;
    and.b32 %r48, %r46, %r48;
    popc.b32 %r46, %r48;
    add.u32 %r46, %r46, %r47;     // global SMEM slot (0..127)

    ld.global.nc.v4.f32 {%f17, %f18, %f19, %f20}, [%rd11+0];
    ld.global.nc.v4.f32 {%f21, %f22, %f23, %f24}, [%rd11+16];
    ld.global.nc.v4.f32 {%f25, %f26, %f27, %f28}, [%rd11+32];

    sub.f32 %f29, %f25, %f21; sub.f32 %f30, %f26, %f22;
    sub.f32 %f31, %f17, %f25; sub.f32 %f32, %f18, %f26;
    sub.f32 %f33, %f21, %f17; sub.f32 %f34, %f22, %f18;

    setp.lt.f32 %p6, %f30, 0f00000000; setp.eq.f32 %p7, %f30, 0f00000000; setp.gt.f32 %p8, %f29, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.u32 %r44, 0x20000000, 0, %p6;
    setp.lt.f32 %p6, %f32, 0f00000000; setp.eq.f32 %p7, %f32, 0f00000000; setp.gt.f32 %p8, %f31, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.u32 %r45, 0x40000000, 0, %p6; or.b32 %r44, %r44, %r45;
    setp.lt.f32 %p6, %f34, 0f00000000; setp.eq.f32 %p7, %f34, 0f00000000; setp.gt.f32 %p8, %f33, 0f00000000; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    selp.u32 %r45, 0x80000000, 0, %p6; or.b32 %r44, %r44, %r45;
    and.b32 %r45, %r41, 0x0FFFFFFF;
    or.b32 %r44, %r44, %r45;

    shl.b32 %r47, %r46, 4;
    setp.lt.f32 %p6, %f22, %f26; setp.eq.f32 %p7, %f22, %f26; setp.lt.f32 %p8, %f21, %f25; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    sub.f32 %f35, %f21, %f25; neg.f32 %f35, %f35;
    sub.f32 %f36, %f22, %f26; neg.f32 %f36, %f36;
    selp.f32 %f37, %f21, %f25, %p6; selp.f32 %f38, %f22, %f26, %p6;
    selp.f32 %f39, %f29, %f35, %p6; selp.f32 %f40, %f30, %f36, %p6; neg.f32 %f40, %f40;
    mov.u32 %r48, s_e0; add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f37, %f38, %f39, %f40};

    setp.lt.f32 %p6, %f26, %f18; setp.eq.f32 %p7, %f26, %f18; setp.lt.f32 %p8, %f25, %f17; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    sub.f32 %f35, %f25, %f17; neg.f32 %f35, %f35;
    sub.f32 %f36, %f26, %f18; neg.f32 %f36, %f36;
    selp.f32 %f37, %f25, %f17, %p6; selp.f32 %f38, %f26, %f18, %p6;
    selp.f32 %f39, %f31, %f35, %p6; selp.f32 %f40, %f32, %f36, %p6; neg.f32 %f40, %f40;
    mov.u32 %r48, s_e1; add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f37, %f38, %f39, %f40};

    setp.lt.f32 %p6, %f18, %f22; setp.eq.f32 %p7, %f18, %f22; setp.lt.f32 %p8, %f17, %f21; and.pred %p7, %p7, %p8; or.pred %p6, %p6, %p7;
    sub.f32 %f35, %f17, %f21; neg.f32 %f35, %f35;
    sub.f32 %f36, %f18, %f22; neg.f32 %f36, %f36;
    selp.f32 %f37, %f17, %f21, %p6; selp.f32 %f38, %f18, %f22, %p6;
    selp.f32 %f39, %f33, %f35, %p6; selp.f32 %f40, %f34, %f36, %p6; neg.f32 %f40, %f40;
    mov.u32 %r48, s_e2; add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f37, %f38, %f39, %f40};

    mov.u32 %r48, s_bbox; add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f11, %f12, %f15, %f16};
    @!%p15 bra P64F_ST_TIDTL;
        mov.u32 %r48, s_zinv; add.u32 %r48, %r48, %r47; st.shared.v4.f32 [%r48], {%f19, %f23, %f27, %f10};
        min.f32 %f35, %f19, %f23; min.f32 %f35, %f35, %f27;
        max.f32 %f36, %f19, %f23; max.f32 %f36, %f36, %f27;
        selp.f32 %f35, %f36, %f35, %p16;
        max.f32 %f35, %f35, 0f00000000; min.f32 %f35, %f35, 0f3F800000;
        mov.b32 %r42, %f35; and.b32 %r42, %r42, 0x7FFFFFFF;
        sub.u32 %r43, 0x3F800000, %r42;
        selp.u32 %r42, %r43, %r42, %p16; // tri_best_dkey
        shl.b32 %r43, %r46, 2;
        mov.u32 %r48, s_tkey; add.u32 %r48, %r48, %r43; st.shared.u32 [%r48], %r42;
P64F_ST_TIDTL:
    shl.b32 %r47, %r46, 2;
    mov.u32 %r48, s_tid_tl; add.u32 %r48, %r48, %r47; st.shared.u32 [%r48], %r44;

P64F_LOAD_DONE:
    bar.sync 0;

    // 8-Way Split-Warp Pixel Evaluation across all 4 warps!
    @!%p4 bra P64F_MERGE;
    mov.u32 %r50, %r13;           // k = half_id (0..7), stride 8
P64F_PIX_LOOP:
    setp.ge.u32 %p5, %r50, %r49;
    @%p5 bra P64F_MERGE;
    shl.b32 %r51, %r50, 2;
    @!%p15 bra P64F_CHK_PTID;
        mov.u32 %r52, s_tkey; add.u32 %r52, %r52, %r51; ld.shared.u32 %r55, [%r52];
        setp.gt.u32 %p6, %r55, %r27;
        @%p6 bra P64F_NEXT_TRI;
        mov.u32 %r52, s_tid_tl; add.u32 %r52, %r52, %r51; ld.shared.u32 %r53, [%r52];
        and.b32 %r54, %r53, 0x0FFFFFFF;
        bra P64F_CHK_BBOX;
P64F_CHK_PTID:
    mov.u32 %r52, s_tid_tl; add.u32 %r52, %r52, %r51; ld.shared.u32 %r53, [%r52];
    and.b32 %r54, %r53, 0x0FFFFFFF;
    setp.lt.u32 %p6, %r54, %r27;
    @%p6 bra P64F_NEXT_TRI;
P64F_CHK_BBOX:

    shl.b32 %r51, %r50, 4;
    mov.u32 %r52, s_bbox; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    setp.lt.f32 %p6, %f8, %f35;
    setp.gt.f32 %p7, %f8, %f37; or.pred %p6, %p6, %p7;
    setp.lt.f32 %p7, %f9, %f36; or.pred %p6, %p6, %p7;
    setp.gt.f32 %p7, %f9, %f38; or.pred %p6, %p6, %p7;
    @%p6 bra P64F_NEXT_TRI;

    mov.u32 %r52, s_e0; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    sub.f32 %f39, %f9, %f36; sub.f32 %f40, %f8, %f35;
    mul.rn.f32 %f41, %f38, %f40; neg.f32 %f42, %f41; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f41, %f37, %f39, %f41; add.rn.f32 %f41, %f41, %f42;
    and.b32 %r55, %r53, 0x20000000; setp.ne.u32 %p6, %r55, 0;
    @%p6  setp.lt.f32 %p7, %f41, 0f00000000;
    @!%p6 setp.le.f32 %p7, %f41, 0f00000000;
    @%p7  bra P64F_NEXT_TRI;

    mov.u32 %r52, s_e1; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    sub.f32 %f39, %f9, %f36; sub.f32 %f40, %f8, %f35;
    mul.rn.f32 %f43, %f38, %f40; neg.f32 %f42, %f43; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f43, %f37, %f39, %f43; add.rn.f32 %f43, %f43, %f42;
    and.b32 %r55, %r53, 0x40000000; setp.ne.u32 %p6, %r55, 0;
    @%p6  setp.lt.f32 %p7, %f43, 0f00000000;
    @!%p6 setp.le.f32 %p7, %f43, 0f00000000;
    @%p7  bra P64F_NEXT_TRI;

    mov.u32 %r52, s_e2; add.u32 %r52, %r52, %r51; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r52];
    sub.f32 %f39, %f9, %f36; sub.f32 %f40, %f8, %f35;
    mul.rn.f32 %f44, %f38, %f40; neg.f32 %f42, %f44; fma.rn.f32 %f42, %f38, %f40, %f42;
    fma.rn.f32 %f44, %f37, %f39, %f44; add.rn.f32 %f44, %f44, %f42;
    and.b32 %r55, %r53, 0x80000000; setp.ne.u32 %p6, %r55, 0;
    @%p6  setp.lt.f32 %p7, %f44, 0f00000000;
    @!%p6 setp.le.f32 %p7, %f44, 0f00000000;
    @%p7  bra P64F_NEXT_TRI;

    @!%p15 bra P64F_PACK_PAINTER;
        mov.u32 %r52, s_zinv; add.u32 %r52, %r52, %r51;
        ld.shared.v4.f32 {%f47, %f48, %f49, %f50}, [%r52];
        mul.rn.f32 %f41, %f41, %f50;
        mul.rn.f32 %f43, %f43, %f50;
        sub.rn.f32 %f44, 0f3F800000, %f41; sub.rn.f32 %f44, %f44, %f43;
        sub.rn.f32 %f48, %f48, %f47; sub.rn.f32 %f49, %f49, %f47;
        fma.rn.f32 %f51, %f43, %f48, %f47;
        fma.rn.f32 %f51, %f44, %f49, %f51;
        max.f32 %f51, %f51, 0f00000000;
        min.f32 %f51, %f51, 0f3F800000;
        @%p16 bra P64F_DT_GT;
            setp.gt.f32 %p6, %f51, %f45; @%p6 bra P64F_NEXT_TRI;
            setp.ge.f32 %p7, %f51, %f46; and.pred %p7, %p7, %p17; @%p7 bra P64F_NEXT_TRI;
            bra P64F_DT_PASS;
P64F_DT_GT:
            setp.lt.f32 %p6, %f51, %f45; @%p6 bra P64F_NEXT_TRI;
            setp.le.f32 %p7, %f51, %f46; and.pred %p7, %p7, %p17; @%p7 bra P64F_NEXT_TRI;
P64F_DT_PASS:
        mov.b32 %r58, %f51;
        and.b32 %r58, %r58, 0x7FFFFFFF;
        sub.u32 %r59, 0x3F800000, %r58;
        selp.u32 %r58, %r59, %r58, %p16;
        not.b32 %r59, %r54;
        selp.u32 %r59, %r54, %r59, %p17;
        mov.b64 %rd12, {%r59, %r58};
        setp.lt.u64 %p6, %rd12, %rd10;
        @!%p6 bra P64F_NEXT_TRI;
            mov.u64 %rd10, %rd12;
            mov.f32 %f45, %f51;
            mov.u32 %r27, %r58;
        bra P64F_NEXT_TRI;

P64F_PACK_PAINTER:
    not.b32 %r58, %r54;
    mov.b64 %rd12, {%r54, %r58};
    setp.lt.u64 %p6, %rd12, %rd10;
    @!%p6 bra P64F_NEXT_TRI;
        mov.u64 %rd10, %rd12;
        mov.u32 %r27, %r54;

P64F_NEXT_TRI:
    add.u32 %r50, %r50, 8;
    bra P64F_PIX_LOOP;

P64F_MERGE:
    // Intra-warp merge (lane i <-> lane i+16)
    mov.b64 {%r58, %r59}, %rd10;
    shfl.sync.bfly.b32 %r60, %r58, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r61, %r59, 16, 31, 0xffffffff;
    mov.b64 %rd12, {%r60, %r61};
    min.u64 %rd10, %rd10, %rd12;

    setp.ge.u32 %p5, %r12, 16;
    @%p5 bra P64F_MERGE_BAR;
        shl.b32 %r58, %r11, 4;
        add.u32 %r58, %r58, %r14;
        shl.b32 %r58, %r58, 3;
        mov.u32 %r59, s_wbest; add.u32 %r59, %r59, %r58;
        st.shared.u64 [%r59], %rd10;
P64F_MERGE_BAR:
    bar.sync 0;

    // 4-warp cross-merge into all 8 half-warps + tight bound update!
    shl.b32 %r58, %r14, 3;
    mov.u32 %r59, s_wbest; add.u32 %r59, %r59, %r58;
    ld.shared.u64 %rd10, [%r59+0];
    ld.shared.u64 %rd12, [%r59+128]; min.u64 %rd10, %rd10, %rd12;
    ld.shared.u64 %rd12, [%r59+256]; min.u64 %rd10, %rd10, %rd12;
    ld.shared.u64 %rd12, [%r59+384]; min.u64 %rd10, %rd10, %rd12;

    @%p15 bra P64F_MERGE_DTEST;
    setp.ne.u64 %p5, %rd10, 0xFFFFFFFFFFFFFFFF;
    and.pred %p5, %p5, %p2;
    cvt.u32.u64 %r27, %rd10;
    selp.u32 %r27, %r27, 0, %p5;
    add.u32 %r32, %r27, 1;
    selp.u32 %r32, %r32, 0, %p5;
    selp.u32 %r32, %r32, 0xFFFFFFFF, %p4;
    redux.sync.min.u32 %r30, %r32, 0xffffffff;
    bra P64F_BATCH_NEXT;

P64F_MERGE_DTEST:
    mov.f32 %f45, %f46;
    setp.ne.u64 %p5, %rd10, 0xFFFFFFFFFFFFFFFF;
    and.pred %p5, %p5, %p2;
    @!%p5 bra P64F_MD_KEY;
        shr.u64 %rd8, %rd10, 32; cvt.u32.u64 %r58, %rd8;
        setp.le.u32 %p6, %r58, 0x3F800000;
        @!%p6 bra P64F_MD_KEY;
        sub.u32 %r59, 0x3F800000, %r58;
        selp.u32 %r58, %r59, %r58, %p16;
        mov.b32 %f47, %r58;
        min.f32 %f48, %f46, %f47;
        max.f32 %f49, %f46, %f47;
        selp.f32 %f45, %f49, %f48, %p16;
P64F_MD_KEY:
    max.f32 %f47, %f45, 0f00000000;
    min.f32 %f47, %f47, 0f3F800000;
    mov.b32 %r27, %f47; and.b32 %r27, %r27, 0x7FFFFFFF;
    sub.u32 %r58, 0x3F800000, %r27;
    selp.u32 %r27, %r58, %r27, %p16;
    setp.eq.f32 %p5, %f45, %f45;
    selp.u32 %r27, %r27, 0x3F800000, %p5;

P64F_BATCH_NEXT:
    @!%p19 bra P64F_MAIN_LOOP;
    add.u32 %r34, %r34, 128;
    bra P64F_EXTRA_LOOP;

P64F_WRITE_VIS:
    setp.ge.u32 %p5, %r10, 16;
    @%p5 bra P64F_EXIT;
    @!%p2 bra P64F_EXIT;
    setp.eq.u64 %p5, %rd10, %rd9;
    @%p5 bra P64F_EXIT;
        mul.wide.u32 %rd8, %r23, 8;
        add.u64 %rd8, %rd4, %rd8;
        st.global.u64 [%rd8], %rd10;

P64F_EXIT:
    ret;
}
)PTX";

// ============================================================================
// PTX MODULE 2C: hopper_depth64_fine (sm_90a, PTX 8.2, 64 CTAs x 64 threads = 8x8 Sub-Tile!)
//   Dedicated Zero-Reduction, 100%-Active-Pixel Exact IEEE-754 Depth64 Fine Rasterizer for W<=64, H<=64:
//     - Consumes hopper_painter64_bin's zero-atomic 64-bit exact 8x8 sub-tile bitmask + 32-tri chunk_or!
//     - 64 CTAs (8x8 sub-tiles -> 82% of H20's 78 SMs!) x 64 threads (2 warps = 64 pixels, 0 idle threads!)
//     - 0 SMEM tree reductions, 0 B .local, ~4.9 KB SMEM (.minnctapersm 8 -> 16 warps/SM!)
//     - BATCH=64 2-warp ballot compaction + 1-load packed local 8x8 s_mb[64] + s_tkey[64] pre-edge early-Z
//     - 1-cycle Hopper redux.sync.min/max.u32 live 2-warp sub-tile Hi-Z tightening!
// ============================================================================
static const char* kPtxDepth64Fine = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_depth64_fine(
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
    .param .u64 p_vis,
    .param .u64 p_depth,
    .param .u32 p_tri_count,
    .param .u32 p_width,
    .param .u32 p_height,
    .param .u32 p_tiles_x,
    .param .u32 p_tiles_y,
    .param .u32 p_flags,
    .param .f32 p_min_db,
    .param .f32 p_max_db,
    .param .u32 p_meta_idx
)
.maxntid 64, 1, 1
.minnctapersm 8
{
    .shared .align 16 .b8  s_e0[1024];     // 64 * 16B: (ax, ay, dx, dy)
    .shared .align 16 .b8  s_e1[1024];     // 64 * 16B
    .shared .align 16 .b8  s_e2[1024];     // 64 * 16B
    .shared .align 16 .b8  s_zinv[1024];   // 64 * 16B: (z0, z1, z2, inv_area)
    .shared .align 4  .u32 s_tid_tl[64];   // 256B: tid[0..28] | tl0[29] | tl1[30] | tl2[31]
    .shared .align 4  .u32 s_mb[64];       // 256B: cx0[0..2] | cx1[3..5] | cy0[6..8] | cy1[9..11]
    .shared .align 4  .u32 s_tkey[64];     // 256B: tri depth-key for pre-edge early-Z reject
    .shared .align 4  .u32 s_wcnt[2];      // 8B: 2-warp ballot counts
    .shared .align 4  .u32 s_wz[4];        // 16B: 2-warp Hi-Z min/max
    .shared .align 4  .u32 s_any;          // 4B: CTA active-pixel flag

    .reg .u64 %rd<14>;
    .reg .u32 %r<76>;
    .reg .s32 %rs<8>;
    .reg .f32 %f<52>;
    .reg .pred %p<22>;

    ld.param.u64 %rd1, [p_tris];
    ld.param.u64 %rd2, [p_tile_counts];
    ld.param.u64 %rd3, [p_tile_bins];
    ld.param.u64 %rd4, [p_vis];
    ld.param.u64 %rd5, [p_depth];

    ld.param.u32 %r1, [p_tri_count];
    ld.param.u32 %r2, [p_width];
    ld.param.u32 %r3, [p_height];
    ld.param.u32 %r4, [p_tiles_x];
    ld.param.u32 %r5, [p_tiles_y];
    ld.param.u32 %r6, [p_flags];
    ld.param.u32 %r7, [p_meta_idx];
    ld.param.f32 %f1, [p_min_db];
    ld.param.f32 %f2, [p_max_db];

    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra D64_EXIT;

    // Decode depth op (LESS=1, LEQUAL=3, GREATER=4, GEQUAL=6) + depth_bounds
    shr.u32 %r8, %r6, 4; and.b32 %r8, %r8, 7;
    setp.eq.u32 %p16, %r8, 4; setp.eq.u32 %p1, %r8, 6; or.pred %p16, %p16, %p1; // %p16 = greater_wins
    setp.eq.u32 %p17, %r8, 1; setp.eq.u32 %p1, %r8, 4; or.pred %p17, %p17, %p1; // %p17 = strict_ineq
    and.b32 %r9, %r6, 262144; setp.ne.u32 %p18, %r9, 0;                          // %p18 = db_en

    // Thread -> 8x8 pixel mapping (64 threads = 2 warps = 64 pixels!)
    mov.u32 %r10, %tid.x;          // lid (0..63)
    shr.u32 %r11, %r10, 5;         // warp (0..1)
    and.b32 %r12, %r10, 31;        // lane (0..31)
    and.b32 %r13, %r10, 7;         // lx (0..7)
    shr.u32 %r14, %r10, 3;         // ly (0..7)

    // CTA -> 8x8 sub-tile mapping (matches painter64_bin bit_idx = (sy<<3)|sx!)
    shl.b32 %r15, %r4, 1;          // sub_tx = tx * 2 (<= 8)
    mov.u32 %r16, %ctaid.x;
    div.u32 %r18, %r16, %r15;      // sy (0..7)
    mul.lo.u32 %r17, %r18, %r15;
    sub.u32 %r17, %r16, %r17;      // sx (0..7)

    shl.b32 %r19, %r17, 3;         // sx0 = sx * 8
    shl.b32 %r20, %r18, 3;         // sy0 = sy * 8
    add.u32 %r21, %r19, %r13;      // px
    add.u32 %r22, %r20, %r14;      // py
    setp.lt.u32 %p2, %r21, %r2;
    setp.lt.u32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;        // %p2 = in_bounds
    mad.lo.u32 %r26, %r22, %r2, %r21;
    selp.u32 %r26, %r26, 0, %p2;   // pidx

    // 64-bit exact 8x8 bitmask addressing
    shl.b32 %r23, %r18, 3; or.b32 %r23, %r23, %r17; // bit_idx (0..63)
    setp.ge.u32 %p1, %r23, 32;
    selp.u32 %r24, 4, 0, %p1;      // word_byte_off (0 or 4)
    and.b32 %r25, %r23, 31;
    mov.u32 %r30, 1;
    shl.b32 %r25, %r30, %r25;      // bit_mask

    // Load orig_vis & ref_d directly into per-pixel registers (0 SMEM!)
    mov.u64 %rd9, 0xFFFFFFFFFFFFFFFF;
    selp.f32 %f46, 0f00000000, 0f3F800000, %p16;
    @!%p2 bra D64_AFTER_LD;
        mul.wide.u32 %rd8, %r26, 8; add.u64 %rd8, %rd4, %rd8;
        ld.global.u64 %rd9, [%rd8];
        mul.wide.u32 %rd8, %r26, 4; add.u64 %rd8, %rd5, %rd8;
        ld.global.f32 %f46, [%rd8];
D64_AFTER_LD:
    mov.u64 %rd10, %rd9;           // best = orig_vis
    mov.f32 %f45, %f46;            // best_d = ref_d

    // Pixel active check (in_bounds && depth_bounds)
    mov.pred %p4, %p2;
    @!%p18 bra D64_CHK_ANY;
        setp.ge.f32 %p5, %f46, %f1;
        setp.le.f32 %p6, %f46, %f2;
        and.pred %p5, %p5, %p6;
        and.pred %p4, %p4, %p5;
D64_CHK_ANY:
    setp.eq.u32 %p1, %r10, 0;
    @%p1 st.shared.u32 [s_any], 0;
    bar.sync 0;
    vote.sync.any.pred %p5, %p4, 0xffffffff;
    setp.eq.u32 %p6, %r12, 0; and.pred %p5, %p5, %p6;
    @%p5 st.shared.u32 [s_any], 1;
    bar.sync 0;
    ld.shared.u32 %r30, [s_any];
    setp.eq.u32 %p1, %r30, 0;
    @%p1 bra D64_EXIT;

    // Tighten best_d if orig_vis already holds a winning depth (CuRast / prior pass)
    setp.ne.u64 %p5, %rd10, 0xFFFFFFFFFFFFFFFF;
    and.pred %p5, %p5, %p2;
    @!%p5 bra D64_INIT_KEY;
        shr.u64 %rd8, %rd10, 32; cvt.u32.u64 %r30, %rd8;
        setp.le.u32 %p6, %r30, 0x3F800000;
        @!%p6 bra D64_INIT_KEY;
        sub.u32 %r32, 0x3F800000, %r30;
        selp.u32 %r30, %r32, %r30, %p16;
        mov.b32 %f47, %r30;
        min.f32 %f48, %f46, %f47;
        max.f32 %f49, %f46, %f47;
        selp.f32 %f45, %f49, %f48, %p16;
D64_INIT_KEY:
    // Compute my_bkey_p4 (%r27) for pre-edge early-Z reject (+4 ULP safety against FMA rounding!)
    max.f32 %f47, %f45, 0f00000000;
    min.f32 %f47, %f47, 0f3F800000;
    mov.b32 %r27, %f47; and.b32 %r27, %r27, 0x7FFFFFFF;
    sub.u32 %r30, 0x3F800000, %r27;
    selp.u32 %r27, %r30, %r27, %p16;
    setp.eq.f32 %p5, %f45, %f45;
    selp.u32 %r27, %r27, 0x3F800000, %p5;
    add.u32 %r27, %r27, 4;

    // Initial 2-warp sub-tile Hi-Z (tile_zmin=%f40, tile_zmax=%f41)
    // Inactive pixels contribute 1.0 to min / 0.0 to max; NaN active pixels contribute 0.0 to min / 1.0 to max!
    mov.b32 %r30, %f47; and.b32 %r30, %r30, 0x7FFFFFFF;
    selp.u32 %r32, %r30, 0x00000000, %p5; // safe_min_u (NaN -> 0.0)
    selp.u32 %r34, %r30, 0x3F800000, %p5; // safe_max_u (NaN -> 1.0)
    selp.u32 %r32, %r32, 0x3F800000, %p4; // inactive -> 1.0 for min
    selp.u32 %r34, %r34, 0x00000000, %p4; // inactive -> 0.0 for max
    redux.sync.min.u32 %r32, %r32, 0xffffffff;
    redux.sync.max.u32 %r34, %r34, 0xffffffff;
    setp.eq.u32 %p5, %r12, 0;
    @!%p5 bra D64_HZ0_BAR;
        shl.b32 %r35, %r11, 2;
        mov.u32 %r36, s_wz; add.u32 %r36, %r36, %r35; st.shared.u32 [%r36],   %r32;
        st.shared.u32 [%r36+8], %r34;
D64_HZ0_BAR:
    bar.sync 0;
    ld.shared.u32 %r32, [s_wz+0]; ld.shared.u32 %r35, [s_wz+4]; min.u32 %r32, %r32, %r35;
    ld.shared.u32 %r34, [s_wz+8]; ld.shared.u32 %r35, [s_wz+12]; max.u32 %r34, %r34, %r35;
    // Apply 4-ULP conservative slack to sub-tile Hi-Z bounds
    setp.gt.u32 %p5, %r32, 4; sub.u32 %r35, %r32, 4; selp.u32 %r32, %r35, 0, %p5;
    add.u32 %r34, %r34, 4; min.u32 %r34, %r34, 0x3F800000;
    mov.b32 %f40, %r32; // tile_zmin
    mov.b32 %f41, %r34; // tile_zmax

    cvt.rn.f32.u32 %f4, %r19;                     // sx0_f
    cvt.rn.f32.u32 %f5, %r20;                     // sy0_f
    add.f32 %f6, %f4, 0f41000000;                 // sx1_f = sx0 + 8.0
    add.f32 %f7, %f5, 0f41000000;                 // sy1_f = sy0 + 8.0
    cvt.rn.f32.u32 %f8, %r21; add.f32 %f8, %f8, 0f3F000000; // fx = px + 0.5
    cvt.rn.f32.u32 %f9, %r22; add.f32 %f9, %f9, 0f3F000000; // fy = py + 0.5

    // Precompute n_chunks (%r28), chunk_off_bytes (%r29), extra_off_bytes (%r31)
    add.u32 %r28, %r1, 31; shr.u32 %r28, %r28, 5;
    shl.b32 %r29, %r28, 8;
    add.u32 %r31, %r28, 31; and.b32 %r31, %r31, 0xFFFFFFE0; shl.b32 %r31, %r31, 3;
    add.u32 %r31, %r29, %r31;

    // Phase A: Clipped extra_list (up to 4096 extra triangles, 64/batch!)
    add.u32 %r32, %r7, 1;
    mul.wide.u32 %rd8, %r32, 4; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.u32 %r33, [%rd8];
    min.u32 %r33, %r33, 4096;      // extra_cnt
    mov.u32 %r34, 0;               // eb = 0
    setp.ne.u32 %p19, %r33, 0;     // in_extra_phase
    @!%p19 bra D64_START_MAIN;

D64_EXTRA_LOOP:
    setp.ge.u32 %p5, %r34, %r33;
    @%p5 bra D64_START_MAIN;
    add.u32 %r35, %r34, %r10;      // ei = eb + lid
    setp.lt.u32 %p10, %r35, %r33;
    @!%p10 bra D64_BATCH_COMMON;
        cvt.u64.u32 %rd8, %r31; add.u64 %rd8, %rd3, %rd8;
        mul.wide.u32 %rd11, %r35, 16; add.u64 %rd8, %rd8, %rd11;
        ld.global.nc.u32 %r41, [%rd8+0]; // e_tid
        add.u32 %r42, %r24, 8;
        cvt.u64.u32 %rd11, %r42; add.u64 %rd8, %rd8, %rd11;
        ld.global.nc.u32 %r42, [%rd8];
        and.b32 %r42, %r42, %r25;
        setp.ne.u32 %p10, %r42, 0;
        bra D64_BATCH_COMMON;

D64_START_MAIN:
    setp.ne.u32 %p19, %r10, %r10;  // in_extra_phase = false
    mov.u32 %r36, 0;               // b = 0
    add.u32 %r37, %r28, 1; shr.u32 %r37, %r37, 1; // n_batches = ceil(n_chunks / 2)

D64_MAIN_LOOP:
    setp.ge.u32 %p5, %r36, %r37;
    @%p5 bra D64_WRITE_VIS;
    shl.b32 %r38, %r36, 1;         // c0 = b * 2
    add.u32 %r39, %r38, 1;         // c1 = c0 + 1
    shl.b32 %r40, %r36, 6;         // base = b * 64
    add.u32 %r36, %r36, 1;

    // 2-chunk hierarchical chunk_or skip (0 barriers, 0 mask8 loads on empty 64-tri blocks!)
    cvt.u64.u32 %rd8, %r29; add.u64 %rd8, %rd3, %rd8;
    cvt.u64.u32 %rd11, %r24; add.u64 %rd8, %rd8, %rd11;
    mul.wide.u32 %rd11, %r38, 8; add.u64 %rd8, %rd8, %rd11;

    ld.global.nc.u32 %r64, [%rd8+0];
    mov.u32 %r65, 0;
    setp.lt.u32 %p5, %r39, %r28;
    @%p5 ld.global.nc.u32 %r65, [%rd8+8];

    or.b32 %r42, %r64, %r65;
    and.b32 %r42, %r42, %r25;
    setp.eq.u32 %p5, %r42, 0;
    @%p5 bra D64_MAIN_LOOP;

    setp.eq.u32 %p5, %r11, 0;
    selp.u32 %r42, %r64, %r65, %p5;
    and.b32 %r42, %r42, %r25;
    setp.ne.u32 %p10, %r42, 0;

    add.u32 %r41, %r40, %r10;      // tid = base + lid
    setp.lt.u32 %p5, %r41, %r1;
    and.pred %p10, %p10, %p5;
    @!%p10 bra D64_BATCH_COMMON;
        mul.wide.u32 %rd8, %r41, 8; add.u64 %rd8, %rd3, %rd8;
        cvt.u64.u32 %rd11, %r24; add.u64 %rd8, %rd8, %rd11;
        ld.global.nc.u32 %r42, [%rd8];
        and.b32 %r42, %r42, %r25;
        setp.ne.u32 %p10, %r42, 0;

D64_BATCH_COMMON:
    @!%p10 bra D64_BALLOT;
    // Load TriSetup for passing triangle & apply sub-tile Hi-Z + AABB cull BEFORE SMEM compaction!
    mul.wide.u32 %rd11, %r41, 80;
    add.u64 %rd11, %rd1, %rd11;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd11+0];  // x0, y0, z0, _
    ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd11+16]; // x1, y1, z1, _
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11+32]; // x2, y2, z2, _
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11+48]; // inv_area, minx, miny, maxx
    ld.global.nc.u32    %r42,                     [%rd11+76]; // idx.w
    and.b32 %r43, %r42, 0xFFFF;
    cvt.rn.f32.u32 %f26, %r43;     // maxy_f

    // Exact 8x8 sub-tile Hi-Z cull
    @%p16 bra D64_LD_HZ_GT;
        min.f32 %f27, %f12, %f16; min.f32 %f27, %f27, %f20;
        max.f32 %f27, %f27, 0f00000000; min.f32 %f27, %f27, 0f3F800000;
        setp.gt.f32 %p5, %f27, %f41;
        @%p5 setp.ne.u32 %p10, %r10, %r10;
        @%p5 bra D64_BALLOT;
        mov.b32 %r66, %f27; and.b32 %r66, %r66, 0x7FFFFFFF; // tkey
        bra D64_LD_AABB;
D64_LD_HZ_GT:
        max.f32 %f27, %f12, %f16; max.f32 %f27, %f27, %f20;
        max.f32 %f27, %f27, 0f00000000; min.f32 %f27, %f27, 0f3F800000;
        setp.lt.f32 %p5, %f27, %f40;
        @%p5 setp.ne.u32 %p10, %r10, %r10;
        @%p5 bra D64_BALLOT;
        mov.b32 %r66, %f27; and.b32 %r66, %r66, 0x7FFFFFFF;
        sub.u32 %r66, 0x3F800000, %r66; // tkey (greater_wins)

D64_LD_AABB:
    add.f32 %f28, %f25, 0f3F800000; // maxx + 1.0
    add.f32 %f29, %f26, 0f3F800000; // maxy + 1.0
    setp.lt.f32 %p5, %f23, %f6;
    setp.gt.f32 %p6, %f28, %f4; and.pred %p5, %p5, %p6;
    setp.lt.f32 %p6, %f24, %f7; and.pred %p5, %p5, %p6;
    setp.gt.f32 %p6, %f29, %f5; and.pred %p10, %p5, %p6;

D64_BALLOT:
    vote.sync.ballot.b32 %r46, %p10, 0xffffffff;
    popc.b32 %r47, %r46;
    setp.ne.u32 %p5, %r12, 0;
    @%p5 bra D64_CNT_BAR;
        shl.b32 %r48, %r11, 2;
        mov.u32 %r49, s_wcnt; add.u32 %r49, %r49, %r48;
        st.shared.u32 [%r49], %r47;
D64_CNT_BAR:
    bar.sync 0;

    ld.shared.u32 %r68, [s_wcnt+0];
    ld.shared.u32 %r69, [s_wcnt+4];
    add.u32 %r50, %r68, %r69;      // vcnt (0..64)
    setp.eq.u32 %p5, %r50, 0;
    @%p5 bra D64_EMPTY_NEXT;

    // Compact surviving triangles into SMEM (0 atomics!)
    @!%p10 bra D64_STORE_BAR;
        mov.u32 %r51, 1; shl.b32 %r51, %r51, %r12; sub.u32 %r51, %r51, 1;
        and.b32 %r51, %r46, %r51;
        popc.b32 %r52, %r51;
        setp.ne.u32 %p5, %r11, 0;
        @%p5 add.u32 %r52, %r52, %r68; // compact slot (0..63)

        // Pack tight local 8x8 bbox into s_mb[slot]
        cvt.rzi.s32.f32 %rs1, %f23; mov.b32 %rs5, %r19; sub.s32 %rs1, %rs1, %rs5; max.s32 %rs1, %rs1, 0; min.s32 %rs1, %rs1, 7;
        cvt.rzi.s32.f32 %rs2, %f25; sub.s32 %rs2, %rs2, %rs5; max.s32 %rs2, %rs2, 0; min.s32 %rs2, %rs2, 7;
        cvt.rzi.s32.f32 %rs3, %f24; mov.b32 %rs5, %r20; sub.s32 %rs3, %rs3, %rs5; max.s32 %rs3, %rs3, 0; min.s32 %rs3, %rs3, 7;
        mov.b32 %rs4, %r43;         sub.s32 %rs4, %rs4, %rs5; max.s32 %rs4, %rs4, 0; min.s32 %rs4, %rs4, 7;
        mov.b32 %r53, %rs1;
        mov.b32 %r54, %rs2; shl.b32 %r54, %r54, 3; or.b32 %r53, %r53, %r54;
        mov.b32 %r54, %rs3; shl.b32 %r54, %r54, 6; or.b32 %r53, %r53, %r54;
        mov.b32 %r54, %rs4; shl.b32 %r54, %r54, 9; or.b32 %r53, %r53, %r54;

        shl.b32 %r55, %r52, 2;
        mov.u32 %r56, s_mb;   add.u32 %r56, %r56, %r55; st.shared.u32 [%r56], %r53;
        mov.u32 %r56, s_tkey; add.u32 %r56, %r56, %r55; st.shared.u32 [%r56], %r66;

        // Canonical edge setup (e0 = v1->v2, e1 = v2->v0, e2 = v0->v1)
        shl.b32 %r57, %r52, 4;
        mov.u32 %r56, s_zinv; add.u32 %r56, %r56, %r57;
        st.shared.v4.f32 [%r56], {%f12, %f16, %f20, %f22};

        // e0: (s1 -> s2)
        sub.f32 %f30, %f18, %f14; sub.f32 %f31, %f19, %f15;
        setp.lt.f32 %p5, %f15, %f19; setp.eq.f32 %p6, %f15, %f19; setp.lt.f32 %p7, %f14, %f18;
        and.pred %p6, %p6, %p7; or.pred %p5, %p5, %p6;
        selp.f32 %f32, %f14, %f18, %p5; selp.f32 %f33, %f15, %f19, %p5;
        mov.u32 %r56, s_e0; add.u32 %r56, %r56, %r57; st.shared.v4.f32 [%r56], {%f32, %f33, %f30, %f31};
        setp.lt.f32 %p5, %f31, 0f00000000; setp.eq.f32 %p6, %f31, 0f00000000; setp.gt.f32 %p7, %f30, 0f00000000;
        and.pred %p6, %p6, %p7; or.pred %p5, %p5, %p6;
        selp.u32 %r58, 0x20000000, 0, %p5;

        // e1: (s2 -> s0)
        sub.f32 %f30, %f10, %f18; sub.f32 %f31, %f11, %f19;
        setp.lt.f32 %p5, %f19, %f11; setp.eq.f32 %p6, %f19, %f11; setp.lt.f32 %p7, %f18, %f10;
        and.pred %p6, %p6, %p7; or.pred %p5, %p5, %p6;
        selp.f32 %f32, %f18, %f10, %p5; selp.f32 %f33, %f19, %f11, %p5;
        mov.u32 %r56, s_e1; add.u32 %r56, %r56, %r57; st.shared.v4.f32 [%r56], {%f32, %f33, %f30, %f31};
        setp.lt.f32 %p5, %f31, 0f00000000; setp.eq.f32 %p6, %f31, 0f00000000; setp.gt.f32 %p7, %f30, 0f00000000;
        and.pred %p6, %p6, %p7; or.pred %p5, %p5, %p6;
        selp.u32 %r59, 0x40000000, 0, %p5; or.b32 %r58, %r58, %r59;

        // e2: (s0 -> s1)
        sub.f32 %f30, %f14, %f10; sub.f32 %f31, %f15, %f11;
        setp.lt.f32 %p5, %f11, %f15; setp.eq.f32 %p6, %f11, %f15; setp.lt.f32 %p7, %f10, %f14;
        and.pred %p6, %p6, %p7; or.pred %p5, %p5, %p6;
        selp.f32 %f32, %f10, %f14, %p5; selp.f32 %f33, %f11, %f15, %p5;
        mov.u32 %r56, s_e2; add.u32 %r56, %r56, %r57; st.shared.v4.f32 [%r56], {%f32, %f33, %f30, %f31};
        setp.lt.f32 %p5, %f31, 0f00000000; setp.eq.f32 %p6, %f31, 0f00000000; setp.gt.f32 %p7, %f30, 0f00000000;
        and.pred %p6, %p6, %p7; or.pred %p5, %p5, %p6;
        selp.u32 %r59, 0x80000000, 0, %p5; or.b32 %r58, %r58, %r59;

        and.b32 %r59, %r41, 0x1FFFFFFF;
        or.b32 %r58, %r58, %r59;
        mov.u32 %r56, s_tid_tl; add.u32 %r56, %r56, %r55; st.shared.u32 [%r56], %r58;

D64_STORE_BAR:
    bar.sync 0;

    // 64-Pixel Parallel Inner Loop (100% active threads, 0 SMEM reductions!)
    @!%p4 bra D64_AFTER_PIX;
    mov.u32 %r51, 0;
D64_TLOOP:
    setp.ge.u32 %p5, %r51, %r50;
    @%p5 bra D64_AFTER_PIX;

    shl.b32 %r52, %r51, 2;
    // Fast 1-load local 8x8 bbox test
    mov.u32 %r53, s_mb; add.u32 %r53, %r53, %r52; ld.shared.u32 %r54, [%r53];
    and.b32 %r55, %r54, 7;        setp.lt.u32 %p5, %r13, %r55;
    bfe.u32 %r55, %r54, 3, 3;     setp.gt.u32 %p6, %r13, %r55; or.pred %p5, %p5, %p6;
    bfe.u32 %r55, %r54, 6, 3;     setp.lt.u32 %p6, %r14, %r55; or.pred %p5, %p5, %p6;
    bfe.u32 %r55, %r54, 9, 3;     setp.gt.u32 %p6, %r14, %r55; or.pred %p5, %p5, %p6;
    @%p5 bra D64_TNEXT;

    // Pre-edge early-Z reject
    mov.u32 %r53, s_tkey; add.u32 %r53, %r53, %r52; ld.shared.u32 %r55, [%r53];
    setp.gt.u32 %p5, %r55, %r27;
    @%p5 bra D64_TNEXT;

    mov.u32 %r53, s_tid_tl; add.u32 %r53, %r53, %r52; ld.shared.u32 %r56, [%r53];
    shl.b32 %r57, %r51, 4;

    // Edge 0 (exact Kahan 2-FMA)
    mov.u32 %r53, s_e0; add.u32 %r53, %r53, %r57; ld.shared.v4.f32 {%f30, %f31, %f32, %f33}, [%r53];
    sub.f32 %f34, %f9, %f31; sub.f32 %f35, %f8, %f30;
    mul.rn.f32 %f36, %f33, %f35; neg.f32 %f37, %f36; fma.rn.f32 %f37, %f33, %f35, %f37;
    neg.f32 %f36, %f36; fma.rn.f32 %f36, %f32, %f34, %f36; sub.rn.f32 %f36, %f36, %f37;
    and.b32 %r58, %r56, 0x20000000; setp.ne.u32 %p5, %r58, 0;
    setp.lt.f32 %p6, %f36, 0f00000000; setp.le.f32 %p7, %f36, 0f00000000;
    selp.u32 %r59, 1, 0, %p6; selp.u32 %r60, 1, 0, %p7; selp.u32 %r59, %r59, %r60, %p5;
    setp.ne.u32 %p5, %r59, 0; @%p5 bra D64_TNEXT;

    // Edge 1
    mov.u32 %r53, s_e1; add.u32 %r53, %r53, %r57; ld.shared.v4.f32 {%f30, %f31, %f32, %f33}, [%r53];
    sub.f32 %f34, %f9, %f31; sub.f32 %f35, %f8, %f30;
    mul.rn.f32 %f38, %f33, %f35; neg.f32 %f37, %f38; fma.rn.f32 %f37, %f33, %f35, %f37;
    neg.f32 %f38, %f38; fma.rn.f32 %f38, %f32, %f34, %f38; sub.rn.f32 %f38, %f38, %f37;
    and.b32 %r58, %r56, 0x40000000; setp.ne.u32 %p5, %r58, 0;
    setp.lt.f32 %p6, %f38, 0f00000000; setp.le.f32 %p7, %f38, 0f00000000;
    selp.u32 %r59, 1, 0, %p6; selp.u32 %r60, 1, 0, %p7; selp.u32 %r59, %r59, %r60, %p5;
    setp.ne.u32 %p5, %r59, 0; @%p5 bra D64_TNEXT;

    // Edge 2
    mov.u32 %r53, s_e2; add.u32 %r53, %r53, %r57; ld.shared.v4.f32 {%f30, %f31, %f32, %f33}, [%r53];
    sub.f32 %f34, %f9, %f31; sub.f32 %f35, %f8, %f30;
    mul.rn.f32 %f39, %f33, %f35; neg.f32 %f37, %f39; fma.rn.f32 %f37, %f33, %f35, %f37;
    neg.f32 %f39, %f39; fma.rn.f32 %f39, %f32, %f34, %f39; sub.rn.f32 %f39, %f39, %f37;
    and.b32 %r58, %r56, 0x80000000; setp.ne.u32 %p5, %r58, 0;
    setp.lt.f32 %p6, %f39, 0f00000000; setp.le.f32 %p7, %f39, 0f00000000;
    selp.u32 %r59, 1, 0, %p6; selp.u32 %r60, 1, 0, %p7; selp.u32 %r59, %r59, %r60, %p5;
    setp.ne.u32 %p5, %r59, 0; @%p5 bra D64_TNEXT;

    // Exact barycentric depth + IEEE-754 depth test
    mov.u32 %r53, s_zinv; add.u32 %r53, %r53, %r57; ld.shared.v4.f32 {%f30, %f31, %f32, %f33}, [%r53];
    mul.rn.f32 %f34, %f36, %f33; mul.rn.f32 %f35, %f38, %f33;
    sub.rn.f32 %f37, 0f3F800000, %f34; sub.rn.f32 %f37, %f37, %f35;
    sub.rn.f32 %f31, %f31, %f30; sub.rn.f32 %f32, %f32, %f30;
    fma.rn.f32 %f42, %f35, %f31, %f30; fma.rn.f32 %f42, %f37, %f32, %f42;
    max.f32 %f42, %f42, 0f00000000; min.f32 %f42, %f42, 0f3F800000;
    setp.ge.f32 %p5, %f42, 0f00000000; setp.le.f32 %p6, %f42, 0f3F800000; and.pred %p5, %p5, %p6;
    @!%p5 bra D64_TNEXT;

    @%p16 bra D64_DT_GT;
        setp.gt.f32 %p5, %f42, %f45; @%p5 bra D64_TNEXT;
        setp.ge.f32 %p6, %f42, %f46; and.pred %p6, %p6, %p17; @%p6 bra D64_TNEXT;
        bra D64_DT_PASS;
D64_DT_GT:
        setp.lt.f32 %p5, %f42, %f45; @%p5 bra D64_TNEXT;
        setp.le.f32 %p6, %f42, %f46; and.pred %p6, %p6, %p17; @%p6 bra D64_TNEXT;

D64_DT_PASS:
    and.b32 %r58, %r56, 0x1FFFFFFF; // tid
    mov.b32 %r59, %f42; and.b32 %r59, %r59, 0x7FFFFFFF;
    sub.u32 %r60, 0x3F800000, %r59;
    selp.u32 %r59, %r60, %r59, %p16; // d_key
    not.b32 %r60, %r58;
    selp.u32 %r58, %r58, %r60, %p17; // strict LESS/GREATER -> min(tid); LEQUAL/GEQUAL -> max(tid) via ~tid
    mov.b64 %rd12, {%r58, %r59};
    setp.lt.u64 %p5, %rd12, %rd10;
    @!%p5 bra D64_TNEXT;
        mov.u64 %rd10, %rd12;
        mov.f32 %f45, %f42;
        add.u32 %r27, %r59, 4;

D64_TNEXT:
    add.u32 %r51, %r51, 1;
    bra D64_TLOOP;

D64_AFTER_PIX:
    bar.sync 0;
    // Live 2-warp sub-tile Hi-Z tightening!
    max.f32 %f47, %f45, 0f00000000; min.f32 %f47, %f47, 0f3F800000;
    setp.eq.f32 %p5, %f45, %f45;
    mov.b32 %r52, %f47; and.b32 %r52, %r52, 0x7FFFFFFF;
    selp.u32 %r53, %r52, 0x00000000, %p5;
    selp.u32 %r54, %r52, 0x3F800000, %p5;
    selp.u32 %r53, %r53, 0x3F800000, %p4;
    selp.u32 %r54, %r54, 0x00000000, %p4;
    redux.sync.min.u32 %r53, %r53, 0xffffffff;
    redux.sync.max.u32 %r54, %r54, 0xffffffff;
    setp.eq.u32 %p5, %r12, 0;
    @!%p5 bra D64_HZ1_BAR;
        shl.b32 %r55, %r11, 2;
        mov.u32 %r56, s_wz; add.u32 %r56, %r56, %r55; st.shared.u32 [%r56], %r53;
        st.shared.u32 [%r56+8], %r54;
D64_HZ1_BAR:
    bar.sync 0;
    ld.shared.u32 %r53, [s_wz+0]; ld.shared.u32 %r55, [s_wz+4]; min.u32 %r53, %r53, %r55;
    ld.shared.u32 %r54, [s_wz+8]; ld.shared.u32 %r55, [s_wz+12]; max.u32 %r54, %r54, %r55;
    setp.gt.u32 %p5, %r53, 4; sub.u32 %r55, %r53, 4; selp.u32 %r53, %r55, 0, %p5;
    add.u32 %r54, %r54, 4; min.u32 %r54, %r54, 0x3F800000;
    mov.b32 %f40, %r53;
    mov.b32 %f41, %r54;
    bra D64_BATCH_NEXT;

D64_EMPTY_NEXT:
    bar.sync 0;

D64_BATCH_NEXT:
    @!%p19 bra D64_MAIN_LOOP;
    add.u32 %r34, %r34, 64;
    bra D64_EXTRA_LOOP;

D64_WRITE_VIS:
    @!%p2 bra D64_EXIT;
    setp.eq.u64 %p5, %rd10, %rd9;
    @%p5 bra D64_EXIT;
        mul.wide.u32 %rd8, %r26, 8;
        add.u64 %rd8, %rd4, %rd8;
        st.global.u64 [%rd8], %rd10;

D64_EXIT:
    ret;
}
)PTX";

// ============================================================================
// PTX MODULE 3: hopper_dpx_fine_sp (sm_90a, PTX 8.2, 0 B .local)
//   Dedicated Single-Pass Register Top-K (kDP=1..3) Discard/Foliage Fine Rasterizer:
//     - BATCH=128 + 8x4 Warp-Coherent 2D Sub-Tile Bitmask s_sub[8][4] + 2-cycle brev+clz
//     - Packed 32-bit s_mb[128] = {cx0:4, cx1:4, cy0:4, cy1:4, mat_id:8} (saves 2 KB SMEM!)
//     - 1-cycle Hopper redux.sync.min/max.u32 Hi-Z + redux.sync.or.b32 Nanite (Flat & Per-Layer!)
//     - Compact register footprint (top0/top1/top2 + 1-reg packed m_pack) -> up to 4 CTAs/SM (312 CTAs)!
// ============================================================================
static const char* kPtxDpxFineSp = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_dpx_fine_sp(
    .param .u64 p_tris,
    .param .u64 p_tile_counts,
    .param .u64 p_tile_bins,
    .param .u64 p_vis,
    .param .u64 p_depth,
    .param .u64 p_active_tiles,
    .param .u64 p_tile_hiz,
    .param .u64 p_disp_cmds,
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
    .param .u32 p_active_base,
    .param .u32 p_in_hdr_idx
)
.maxntid 256, 1, 1
.minnctapersm 4
{
    .shared .align 16 .b8 s_e0[4096];     // Opt 22.1b: 256 * 16B (all 8 warps load cooperatively!)
    .shared .align 16 .b8 s_e1[4096];     // 256 * 16B
    .shared .align 16 .b8 s_e2[4096];     // 256 * 16B
    .shared .align 16 .b8 s_zinv[4096];   // 256 * 16B
    .shared .align 4  .u32 s_tid_tl[256]; // 1024B
    .shared .align 4  .u32 s_mb[256];     // 1024B: cx0|(cx1<<4)|(cy0<<8)|(cy1<<12)|(mat_id<<16)
    .shared .align 4  .u32 s_tkey[256];   // 1024B: tri_best_key (pre-edge Top-K depth early-reject!)
    .shared .align 4  .u32 s_sub[64];     // 256B: 8 sub-tiles x 8 uint32 words (256 bits/sub-tile)
    .shared .align 4  .u32 s_valid_cnt;
    .shared .align 4  .u32 s_work_idx;
    .shared .align 4  .u32 s_tile_zmin;
    .shared .align 4  .u32 s_tile_zmax;
    .shared .align 4  .u32 s_act_mask;    // Opt 20.1b: (act_row_mask<<16) | act_col_or for sp_cont_round exact bbox culling
    .shared .align 4  .u32 s_wzmin[8];
    .shared .align 4  .u32 s_wzmax[8];
    .shared .align 4  .u32 s_sub_k[8];    // Opt 27.2: per-8x4-sub-tile monotonic Hi-Z depth key + 4 ULP!
    .shared .align 4  .u32 s_mmask[24];

    .reg .u64 %rd<26>;
    .reg .u64 %rd_pvis, %rd_t6, %rd_t7, %rd_t8, %rd_t9;
    .reg .u32 %r<96>;
    .reg .u32 %r_m69;
    .reg .f32 %f<48>;
    .reg .f32 %f_pzmin, %f_pzmax;
    .reg .pred %p<30>;
    .reg .pred %p_cont, %p_chit;
    /*L2_INIT*/

    ld.param.u64 %rd1, [p_tris];
    ld.param.u64 %rd2, [p_tile_counts];
    ld.param.u64 %rd3, [p_tile_bins];
    ld.param.u64 %rd8, [p_disp_cmds];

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

    // 8x4 Warp-Coherent 2D Sub-Tile Thread Mapping (sub = lid >> 5 = Warp ID 0..7!)
    mov.u32 %r9, %tid.x;          // lid (0..255)
    shr.u32 %r10, %r9, 5;         // sub (0..7)
    and.b32 %r11, %r9, 31;        // lane (0..31)
    and.b32 %r12, %r11, 7;
    and.b32 %r31, %r10, 1; shl.b32 %r31, %r31, 3; or.b32 %r12, %r12, %r31; // lx (0..15)
    shr.u32 %r13, %r11, 3;
    shr.u32 %r31, %r10, 1; shl.b32 %r31, %r31, 2; or.b32 %r13, %r13, %r31; // ly (0..15)

    mul.lo.u32 %r14, %r3, %r6;    // num_tiles = tx * ty
    mul.lo.u32 %r15, %r1, %r2;    // layer_stride = W * H
    shr.u32 %r16, %r5, 4; and.b32 %r16, %r16, 7;  // dop (1,2,3,4,6)
    shr.u32 %r17, %r7, 13; and.b32 %r17, %r17, 7;
    shr.u32 %r31, %r7, 25; and.b32 %r31, %r31, 8;
    or.b32  %r17, %r17, %r31; // sp_k (1..10)

    // Uniform CTA predicates (%p10..%p19)
    and.b32 %r31, %r5, 32768;  setp.ne.u32 %p10, %r31, 0; // direct_2d
    and.b32 %r31, %r7, 4;      setp.ne.u32 %p11, %r31, 0; // persistent_ws
    and.b32 %r31, %r5, 262144; setp.ne.u32 %p12, %r31, 0; // db_en
    and.b32 %r31, %r5, 8192;   setp.ne.u32 %p13, %r31, 0; // use_prebin_hiz
    and.b32 %r31, %r7, 65536;  setp.ne.u32 %p14, %r31, 0; // nanite_cls
    and.b32 %r31, %r7, 131072; setp.ne.u32 %p15, %r31, 0;
    and.pred %p15, %p15, %p14;                            // per_layer_nanite
    setp.eq.u32 %p16, %r16, 1; setp.eq.u32 %p1, %r16, 3; or.pred %p16, %p16, %p1; // hiz_less
    setp.eq.u32 %p17, %r16, 4; setp.eq.u32 %p1, %r16, 6; or.pred %p17, %p17, %p1; // hiz_greater
    setp.eq.u32 %p18, %r16, 2;                                                     // hiz_equal
    setp.eq.u32 %p19, %r16, 1; setp.eq.u32 %p1, %r16, 4; or.pred %p19, %p19, %p1; // strict_op (LT or GT)
    and.b32 %r31, %r7, 0x00040000; setp.ne.u32 %p29, %r31, 0;                      // sp_ovf_emit
    and.b32 %r31, %r7, 0x00080000; setp.ne.u32 %p_cont, %r31, 0;                   // Opt 16.2: sp_cont_round

    @!%p11 bra NON_PERS_TILE;
    // Persistent Work-Stealing setup
    shr.u32 %r31, %r7, 3; and.b32 %r31, %r31, 31; add.u32 %r31, %r31, 4224;
    mul.wide.u32 %rd9, %r31, 4; add.u64 %rd9, %rd8, %rd9; // cursor_ptr
    @%p10 mov.u32 %r18, %r14;
    @%p10 bra WS_HAVE_NACT;
        ld.param.u32 %r31, [p_in_hdr_idx];
        mul.wide.u32 %rd14, %r31, 4; add.u64 %rd14, %rd8, %rd14;
        ld.global.u32 %r18, [%rd14];       // disp_cmds[in_hdr_idx] (8 for Round 0, peel_hdr(r) for Round r!)
WS_HAVE_NACT:
    min.u32 %r18, %r18, %r14;             // n_active
    setp.eq.u32 %p1, %r18, 0;
    @%p1 bra EXIT;

WS_LOOP:
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra WS_WAIT;
        atom.global.add.u32 %r31, [%rd9], 1;
        st.shared.u32 [s_work_idx], %r31;
WS_WAIT:
    bar.sync 0;
    ld.shared.u32 %r31, [s_work_idx];
    setp.ge.u32 %p1, %r31, %r18;
    @%p1 bra EXIT;
    @%p10 mov.u32 %r19, %r31;
    @%p10 bra WS_GOT_TID;
        ld.param.u32 %r32, [p_active_base];
        add.u32 %r31, %r31, %r32;
        ld.param.u64 %rd14, [p_active_tiles];
        mul.wide.u32 %rd13, %r31, 4;
        add.u64 %rd13, %rd14, %rd13;
        ld.global.nc.u32 %r19, [%rd13]; // tile_id
WS_GOT_TID:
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
    @%p10 bra RUN_TILE;
        mov.u32 %r31, %ctaid.x;
        ld.param.u32 %r32, [p_active_base];
        add.u32 %r31, %r31, %r32;
        ld.param.u64 %rd14, [p_active_tiles];
        mul.wide.u32 %rd13, %r31, 4;
        add.u64 %rd13, %rd14, %rd13;
        ld.global.nc.u32 %r19, [%rd13];
        div.u32 %r21, %r19, %r3;
        mul.lo.u32 %r20, %r21, %r3;
        sub.u32 %r20, %r19, %r20;

RUN_TILE:
    mul.wide.u32 %rd13, %r19, 4;
    add.u64 %rd13, %rd2, %rd13;   // &tile_counts[tile_id]
    ld.global.u32 %r22, [%rd13];
    min.u32 %r22, %r22, %r4;      // total
    setp.ne.u32 %p1, %r22, 0;
    @%p1 bra TILE_NONEMPTY;
        @%p10 bra NEXT_TILE;
        @%p_cont bra NEXT_TILE;
        setp.ne.u32 %p1, %r9, 0;
        @%p1 bra NEXT_TILE;
        add.u32 %r31, %r8, 8; add.u32 %r31, %r31, %r19;
        mul.wide.u32 %rd14, %r31, 4; add.u64 %rd14, %rd2, %rd14;
        st.global.u32 [%rd14], 0;
        bra NEXT_TILE;

TILE_NONEMPTY:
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

    // Load ref_d & check depth bounds
    selp.f32 %f3, 0f3F800000, 0f00000000, %p17; // default (greater ? 1.0 : 0.0)
    @!%p20 bra AFTER_REF_LD;
        ld.param.u64 %rd15, [p_depth];
        mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd15, %rd14;
        ld.global.nc/*L2P*/.f32 %f3, [%rd14]/*EL*/;
AFTER_REF_LD:
    mov.b32 %r26, %f3; and.b32 %r26, %r26, 0x7FFFFFFF; // ref_u
    mov.pred %p21, %p20;          // peel_active = in_bounds && db_ok
    @!%p12 bra EFF_REF_D;
    @!%p20 bra EFF_REF_D;
        setp.ge.f32 %p1, %f3, %f1;
        setp.le.f32 %p2, %f3, %f2;
        and.pred %p21, %p1, %p2;

EFF_REF_D:
    // Opt 16.2: Exact sp_cont_round prev_vis / active pixel filter + zero-active tile early-clear!
    mov.u64 %rd_pvis, 0;
    @!%p_cont bra CONT_INIT_DONE;
        setp.eq.u32 %p1, %r1, 0;  // c_act = false
        @!%p21 bra CONT_VOTE;
            ld.param.u64 %rd16, [p_vis];
            sub.u32 %r31, %r17, 1;
            mad.lo.u32 %r31, %r31, %r15, %r25;
            mul.wide.u32 %rd14, %r31, 8; add.u64 %rd14, %rd16, %rd14;
            ld.global/*L2P*/.u64 %rd17, [%rd14]/*EL*/; // pcut = vis_px[(sp_k - 1)*stride + pidx]
            setp.eq.u64 %p2, %rd17, 0xFFFFFFFFFFFFFFFF;
            @%p2 bra CONT_VOTE;
            and.b32 %r32, %r7, 0x02000000; setp.ne.u32 %p3, %r32, 0; // sp_depth_atomic_cont
            @!%p3 bra CONT_CHK_DISC;
                mov.b64 {%r32, %r33}, %rd17;          // raw_pcut_d
                sub.u32 %r34, 0x3F800000, %r33;
                selp.u32 %r33, %r34, %r33, %p17;
                mov.b32 %f10, %r33;                   // pcut_d
                @%p17  setp.lt.f32 %p2, %f3, %f10;
                @!%p17 setp.gt.f32 %p2, %f3, %f10;
                @!%p2 bra CONT_VOTE;
                mov.u64 %rd_pvis, %rd17;
                mov.pred %p1, %p2;
                bra CONT_VOTE;
CONT_CHK_DISC:
            mul.wide.u32 %rd14, %r25, 8; add.u64 %rd14, %rd16, %rd14;
            ld.global/*L2P*/.u64 %rd18, [%rd14]/*EL*/; // v0 = vis_px[pidx]
            setp.eq.u64 %p2, %rd18, 0xFFFFFFFFFFFFFFFE;
            @!%p2 bra CONT_VOTE;
            mov.u64 %rd_pvis, %rd17;
            mov.pred %p1, %p2;
CONT_VOTE:
        mov.pred %p21, %p1;       // peel_active = c_act
        setp.eq.u32 %p2, %r9, 0;
        @%p2 st.shared.u32 [s_tile_zmax], 0;
        @%p2 st.shared.u32 [s_act_mask], 0;
        bar.sync 0;
        // Opt 20.1b: 1-cycle Hopper redux.sync.or.b32 exact active-pixel col/row bitmask (0 extra barriers, 0 extra regs!)
        mov.u32 %r31, 1;
        shl.b32 %r32, %r31, %r12; selp.u32 %r32, %r32, 0, %p21;
        shl.b32 %r33, %r31, %r13; selp.u32 %r33, %r33, 0, %p21;
        redux.sync.or.b32 %r34, %r32, 0xffffffff;
        redux.sync.or.b32 %r35, %r33, 0xffffffff;
        shl.b32 %r35, %r35, 16; or.b32 %r34, %r34, %r35;
        setp.ne.u32 %p2, %r34, 0;
        setp.eq.u32 %p3, %r11, 0; and.pred %p2, %p2, %p3;
        @%p2 atom.shared.or.b32 %r31, [s_act_mask], %r34;
        @%p2 st.shared.u32 [s_tile_zmax], 1;
        bar.sync 0;
        ld.shared.u32 %r31, [s_tile_zmax];
        setp.ne.u32 %p2, %r31, 0;
        @%p2 bra CONT_INIT_DONE;
            @!%p20 bra NEXT_TILE;
            ld.param.u64 %rd16, [p_vis];
            mul.wide.u32 %rd14, %r25, 8; add.u64 %rd14, %rd16, %rd14;
            mul.wide.u32 %rd15, %r15, 8;
            mov.u64 %rd17, 0xFFFFFFFFFFFFFFFF;
            mov.u32 %r32, 0;
CONT_ZCLR_LOOP:
            setp.ge.u32 %p2, %r32, %r17; @%p2 bra NEXT_TILE;
            st.global/*L2P*/.u64 [%rd14], %rd17/*EL*/;
            add.u64 %rd14, %rd14, %rd15;
            add.u32 %r32, %r32, 1;
            bra CONT_ZCLR_LOOP;
CONT_INIT_DONE:
    // Exact IEEE-754 Vulkan depth semantics (0 ULP relaxation)
    mov.f32 %f4, %f3;
SET_BEST_D:
    mov.f32 %f5, %f4;             // best_d = ref_d
    // Initialize my_bkey_p4 (%r88): pre-edge Top-K depth key + 4-ULP margin
    max.f32 %f10, %f5, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
    mov.b32 %r88, %f10; and.b32 %r88, %r88, 0x7FFFFFFF;
    sub.u32 %r31, 0x3F800000, %r88;
    selp.u32 %r88, %r31, %r88, %p17;
    add.u32 %r88, %r88, 4;
    @%p18 mov.u32 %r88, 0xFFFFFFFF;
    mov.u32 %r91, %r88;           // initial ref_d key + 4 ULP (opaque wall bound for exact has_more!)

    // Initial Tile Hi-Z Bounds (prebin tile_hiz[] OR 1-cycle Hopper redux.sync.min/max.u32!)
    // On sp_cont_round always use live redux over active continuation pixels (tighter than stale prebin Hi-Z!)
    not.pred %p1, %p_cont; and.pred %p1, %p1, %p13;
    @!%p1 bra COMPUTE_HIZ_REDUX;
        ld.param.u64 %rd7, [p_tile_hiz];
        mul.wide.u32 %rd14, %r19, 8; add.u64 %rd14, %rd7, %rd14;
        ld.global.nc/*L2P*/.v2.f32 {%f8, %f9}, [%rd14]/*EL*/; // tile_zmin, tile_zmax
        max.f32 %f10, %f8, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
        mov.b32 %r28, %f10; and.b32 %r28, %r28, 0x7FFFFFFF; // hmin_u
        max.f32 %f10, %f9, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
        mov.b32 %r29, %f10; and.b32 %r29, %r29, 0x7FFFFFFF; // hmax_u
        setp.lt.u32 %p1, %r9, 8;
        @!%p1 bra HIZ_READY;
            add.u32 %r34, %r29, 4;
            sub.u32 %r35, 0x3F800000, %r28; add.u32 %r35, %r35, 4;
            selp.u32 %r34, %r34, %r35, %p16;
            @%p18 mov.u32 %r34, 0xFFFFFFFF;
            shl.b32 %r36, %r9, 2; mov.u32 %r37, s_sub_k; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r34;
        bra HIZ_READY;

COMPUTE_HIZ_REDUX:
    max.f32 %f10, %f3, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
    mov.b32 %r31, %f10; and.b32 %r31, %r31, 0x7FFFFFFF;
    mov.pred %p3, %p20; @%p_cont mov.pred %p3, %p21; // z_act = sp_cont_round ? peel_active : in_bounds
    selp.u32 %r32, %r31, 0x3F800000, %p3;
    selp.u32 %r33, %r31, 0,          %p3;
    redux.sync.min.u32 %r34, %r32, 0xffffffff;
    redux.sync.max.u32 %r35, %r33, 0xffffffff;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra HIZ_BAR1;
        shl.b32 %r36, %r10, 2;
        mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r34;
        mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r35;
        add.u32 %r32, %r35, 4;
        sub.u32 %r33, 0x3F800000, %r34; add.u32 %r33, %r33, 4;
        selp.u32 %r32, %r32, %r33, %p16;
        @%p18 mov.u32 %r32, 0xFFFFFFFF;
        mov.u32 %r37, s_sub_k; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r32;
HIZ_BAR1:
    bar.sync 0;
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra HIZ_BAR2;
        ld.shared.u32 %r34, [s_wzmin+0];  ld.shared.u32 %r35, [s_wzmax+0];
        ld.shared.u32 %r36, [s_wzmin+4];  min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+4];  max.u32 %r35, %r35, %r37;
        ld.shared.u32 %r36, [s_wzmin+8];  min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+8];  max.u32 %r35, %r35, %r37;
        ld.shared.u32 %r36, [s_wzmin+12]; min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+12]; max.u32 %r35, %r35, %r37;
        ld.shared.u32 %r36, [s_wzmin+16]; min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+16]; max.u32 %r35, %r35, %r37;
        ld.shared.u32 %r36, [s_wzmin+20]; min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+20]; max.u32 %r35, %r35, %r37;
        ld.shared.u32 %r36, [s_wzmin+24]; min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+24]; max.u32 %r35, %r35, %r37;
        ld.shared.u32 %r36, [s_wzmin+28]; min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+28]; max.u32 %r35, %r35, %r37;
        st.shared.u32 [s_tile_zmin], %r34;
        st.shared.u32 [s_tile_zmax], %r35;
HIZ_BAR2:
    bar.sync 0;
    ld.shared.u32 %r28, [s_tile_zmin]; // hmin_u
    ld.shared.u32 %r29, [s_tile_zmax]; // hmax_u
    mov.b32 %f8, %r28;                 // tile_zmin
    mov.b32 %f9, %r29;                 // tile_zmax

HIZ_READY:
    // Opt 16.2: 1-cycle Hopper redux.sync prev_vis depth range for sp_cont_round loader culling!
    mov.f32 %f_pzmin, 0f00000000;
    mov.f32 %f_pzmax, 0f3F800000;
    or.pred %p1, %p16, %p17; and.pred %p1, %p1, %p_cont;
    @!%p1 bra CONT_PZ_DONE;
        selp.u32 %r31, 0x3F800000, 0, %p17;
        @!%p21 bra CONT_PZ_REDUX;
            mov.b64 {%r32, %r33}, %rd_pvis;
            setp.le.u32 %p2, %r33, 0x3F800000;
            @!%p2 bra CONT_PZ_REDUX;
            sub.u32 %r34, 0x3F800000, %r33;
            selp.u32 %r31, %r34, %r33, %p17;
CONT_PZ_REDUX:
        selp.u32 %r32, %r31, 0x3F800000, %p21;
        selp.u32 %r33, %r31, 0,          %p21;
        redux.sync.min.u32 %r34, %r32, 0xffffffff;
        redux.sync.max.u32 %r35, %r33, 0xffffffff;
        setp.ne.u32 %p1, %r11, 0;
        @%p1 bra CONT_PZ_B1;
            shl.b32 %r36, %r10, 2;
            mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r34;
            mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r35;
CONT_PZ_B1:
        bar.sync 0;
        setp.ne.u32 %p1, %r9, 0;
        @%p1 bra CONT_PZ_B2;
            ld.shared.u32 %r34, [s_wzmin+0];  ld.shared.u32 %r35, [s_wzmax+0];
            ld.shared.u32 %r36, [s_wzmin+4];  min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+4];  max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r36, [s_wzmin+8];  min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+8];  max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r36, [s_wzmin+12]; min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+12]; max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r36, [s_wzmin+16]; min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+16]; max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r36, [s_wzmin+20]; min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+20]; max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r36, [s_wzmin+24]; min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+24]; max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r36, [s_wzmin+28]; min.u32 %r34, %r34, %r36; ld.shared.u32 %r37, [s_wzmax+28]; max.u32 %r35, %r35, %r37;
            st.shared.u32 [s_tile_zmin], %r34;
            st.shared.u32 [s_tile_zmax], %r35;
CONT_PZ_B2:
        bar.sync 0;
        ld.shared.u32 %r34, [s_tile_zmin];
        ld.shared.u32 %r35, [s_tile_zmax];
        mov.b32 %f_pzmin, %r34;
        mov.b32 %f_pzmax, %r35;
CONT_PZ_DONE:
    mov.u64 %rd10, 0xFFFFFFFFFFFFFFFF; // top0
    mov.u64 %rd11, 0xFFFFFFFFFFFFFFFF; // top1
    mov.u64 %rd12, 0xFFFFFFFFFFFFFFFF; // top2
    mov.u64 %rd22, 0xFFFFFFFFFFFFFFFF; // top3
    mov.u64 %rd23, 0xFFFFFFFFFFFFFFFF; // top4
    mov.u64 %rd24, 0xFFFFFFFFFFFFFFFF; // top5
    mov.u64 %rd_t6, 0xFFFFFFFFFFFFFFFF; // top6
    mov.u64 %rd_t7, 0xFFFFFFFFFFFFFFFF; // top7
    mov.u64 %rd_t8, 0xFFFFFFFFFFFFFFFF; // top8
    mov.u64 %rd_t9, 0xFFFFFFFFFFFFFFFF; // top9
    mov.u32 %r30,  0x00FFFFFF;         // packed m_pack0 = m0 | (m1<<8) | (m2<<16)
    mov.u32 %r90,  0x00FFFFFF;         // packed m_pack1 = m3 | (m4<<8) | (m5<<16)
    mov.u32 %r_m69, 0xFFFFFFFF;        // packed m_pack2 = m6 | (m7<<8) | (m8<<16) | (m9<<24)
    setp.eq.u32 %p25, %r1, 0;          // exact has_more = false (zero false-positive overflow!)
    setp.eq.u32 %p26, %r1, 0;          // tail_filled = false (all sp_k slots not yet occupied)
    setp.eq.u32 %p27, %r1, 0;          // tightened = false (Opt 15.1 inter-batch Hi-Z tightening)

    mul.lo.u32 %r38, %r19, %r4;        // bin_base = tile_id * max_tris
    add.u32 %r27, %r22, 255; shr.u32 %r27, %r27, 8; // Opt 22.1b: n_batches = (total + 255) >> 8
    mov.u32 %r39, 0;                   // bi = 0

BATCH_LOOP:
    setp.ge.u32 %p1, %r39, %r27;
    @%p1 bra OUTPUT_PHASE;
    shl.b32 %r40, %r39, 8;             // base = bi * 256
    sub.u32 %r41, %r22, %r40;
    min.u32 %r41, %r41, 256;           // count = min(256, total - base)

    setp.eq.u32 %p1, %r9, 0;
    @%p1 st.shared.u32 [s_valid_cnt], 0;
    setp.lt.u32 %p1, %r9, 64;
    @!%p1 bra CLR_SUB_BAR;
        shl.b32 %r42, %r9, 2;
        mov.u32 %r43, s_sub; add.u32 %r43, %r43, %r42; st.shared.u32 [%r43], 0;
CLR_SUB_BAR:
    bar.sync 0;

    // Opt 22.1b: All 8 warps (256 threads) cooperatively load/cull/setup 256 tris/batch!
    setp.lt.u32 %p28, %r9, %r41;
    @!%p28 bra SP_BALLOT_COMPACT;

    add.u32 %r42, %r38, %r40; add.u32 %r42, %r42, %r9;
    mul.wide.u32 %rd14, %r42, 4; add.u64 %rd14, %rd3, %rd14;
    ld.global.nc/*L2P_256*/.u32 %r44, [%rd14]/*EF*/;    // tid

    mul.wide.u32 %rd15, %r44, 80; add.u64 %rd15, %rd1, %rd15;
    // Opt 23.2b: On sp_cont_round check s_act_mask BEFORE loading 48B s0/s1/s2 (rejects 85-95% of tris with 2.5x less HBM3!)
    @!%p_cont bra SP_LD_S012;
        ld.global.nc/*L2P*/.v4.f32 {%f25, %f26, %f27, %f28}, [%rd15+48]/*EF*/;
        ld.global.nc/*L2P*/.u32    %r48,                     [%rd15+76]/*EF*/;
        and.b32 %r49, %r48, 0xFFFF;
        cvt.rzi.s32.f32 %r50, %f26; sub.s32 %r50, %r50, %r23;
        cvt.rzi.s32.f32 %r51, %f28; sub.s32 %r51, %r51, %r23;
        cvt.rzi.s32.f32 %r52, %f27; sub.s32 %r52, %r52, %r24;
        sub.s32 %r53, %r49, %r24;
        setp.le.s32 %p1, %r50, 15; setp.ge.s32 %p2, %r51, 0; and.pred %p1, %p1, %p2;
        setp.le.s32 %p2, %r52, 15; and.pred %p1, %p1, %p2;
        setp.ge.s32 %p2, %r53, 0;  and.pred %p1, %p1, %p2;
        @!%p1 bra SP_REJECT_TRI;
        max.s32 %r50, %r50, 0; min.s32 %r51, %r51, 15;
        max.s32 %r52, %r52, 0; min.s32 %r53, %r53, 15;
        setp.gt.s32 %p1, %r50, %r51; @%p1 bra SP_REJECT_TRI;
        setp.gt.s32 %p1, %r52, %r53; @%p1 bra SP_REJECT_TRI;
        ld.shared.u32 %r54, [s_act_mask];
        mov.u32 %r55, 2; shl.b32 %r55, %r55, %r51;
        mov.u32 %r56, 1; shl.b32 %r56, %r56, %r50;
        sub.u32 %r55, %r55, %r56;
        and.b32 %r55, %r55, %r54;
        setp.eq.u32 %p1, %r55, 0; @%p1 bra SP_REJECT_TRI;
        shr.u32 %r54, %r54, 16;
        mov.u32 %r55, 2; shl.b32 %r55, %r55, %r53;
        mov.u32 %r56, 1; shl.b32 %r56, %r56, %r52;
        sub.u32 %r55, %r55, %r56;
        and.b32 %r55, %r55, %r54;
        setp.eq.u32 %p1, %r55, 0; @%p1 bra SP_REJECT_TRI;

SP_LD_S012:
    ld.global.nc/*L2P_256*/.v4.f32 {%f11, %f12, %f13, %f14}, [%rd15+0]/*EF*/;  // s0.x, s0.y, z0, invw0
    ld.global.nc/*L2P*/.v4.f32 {%f15, %f16, %f17, %f18}, [%rd15+16]/*EF*/; // s1.x, s1.y, z1, invw1
    ld.global.nc/*L2P*/.v4.f32 {%f19, %f20, %f21, %f22}, [%rd15+32]/*EF*/; // s2.x, s2.y, z2, invw2

    // Exact IEEE-754 Hi-Z Pre-Cull + Precompute tri_best_key (%r47) for pre-edge depth reject!
    @!%p16 bra HIZ_CHK_GT;
        min.f32 %f23, %f13, %f17; min.f32 %f23, %f23, %f21;
        max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000; // tri_min_z
        mov.b32 %r47, %f23; and.b32 %r47, %r47, 0x7FFFFFFF;             // tri_best_key (LESS)
        not.pred %p2, %p27; and.pred %p2, %p19, %p2;                    // strict_op && !tightened
        @%p2  setp.ge.f32 %p1, %f23, %f9;
        @!%p2 setp.gt.f32 %p1, %f23, %f9;
        @!%p_cont bra HIZ_DO_CULL;
            max.f32 %f24, %f13, %f17; max.f32 %f24, %f24, %f21;
            max.f32 %f24, %f24, 0f00000000; min.f32 %f24, %f24, 0f3F800000;
            setp.lt.f32 %p2, %f24, %f_pzmin;
            or.pred %p1, %p1, %p2;
        bra HIZ_DO_CULL;

HIZ_CHK_GT:
    @!%p17 bra HIZ_CHK_EQ;
        max.f32 %f23, %f13, %f17; max.f32 %f23, %f23, %f21;
        max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000; // tri_max_z
        mov.b32 %r45, %f23; and.b32 %r45, %r45, 0x7FFFFFFF;
        sub.u32 %r47, 0x3F800000, %r45;                                 // tri_best_key (GREATER)
        not.pred %p2, %p27; and.pred %p2, %p19, %p2;                    // strict_op && !tightened
        @%p2  setp.le.f32 %p1, %f23, %f8;
        @!%p2 setp.lt.f32 %p1, %f23, %f8;
        @!%p_cont bra HIZ_DO_CULL;
            min.f32 %f24, %f13, %f17; min.f32 %f24, %f24, %f21;
            max.f32 %f24, %f24, 0f00000000; min.f32 %f24, %f24, 0f3F800000;
            setp.gt.f32 %p2, %f24, %f_pzmax;
            or.pred %p1, %p1, %p2;
        bra HIZ_DO_CULL;

HIZ_CHK_EQ:
    min.f32 %f23, %f13, %f17; min.f32 %f23, %f23, %f21;
    max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f3F800000;
    max.f32 %f24, %f13, %f17; max.f32 %f24, %f24, %f21;
    max.f32 %f24, %f24, 0f00000000; min.f32 %f24, %f24, 0f3F800000;
    setp.lt.f32 %p1, %f24, %f8;
    setp.gt.f32 %p2, %f23, %f9;
    or.pred %p1, %p1, %p2;
    mov.u32 %r47, 0; // EQUAL: never rejected by s_tkey

HIZ_DO_CULL:
    @%p1 bra SP_REJECT_TRI;
    @%p_cont bra SP_BALLOT_COMPACT; // Opt 23.2b: bbox + s_act_mask already validated in SP_CONT_EARLY_BBOX!

    ld.global.nc/*L2P*/.v4.f32 {%f25, %f26, %f27, %f28}, [%rd15+48]/*EF*/; // inv_area, minx, miny, maxx
    ld.global.nc/*L2P*/.u32    %r48,                     [%rd15+76]/*EF*/; // idx.w
    and.b32 %r49, %r48, 0xFFFF;        // maxy_u

    // Exact integer tile overlap test BEFORE allocating shared slot!
    cvt.rzi.s32.f32 %r50, %f26; sub.s32 %r50, %r50, %r23; // ix0
    cvt.rzi.s32.f32 %r51, %f28; sub.s32 %r51, %r51, %r23; // ix1
    cvt.rzi.s32.f32 %r52, %f27; sub.s32 %r52, %r52, %r24; // iy0
    sub.s32 %r53, %r49, %r24;                              // iy1
    setp.le.s32 %p1, %r50, 15; setp.ge.s32 %p2, %r51, 0; and.pred %p1, %p1, %p2;
    setp.le.s32 %p2, %r52, 15; and.pred %p1, %p1, %p2;
    setp.ge.s32 %p2, %r53, 0;  and.pred %p1, %p1, %p2;
    @!%p1 bra SP_REJECT_TRI;

    // Clamp to [0..15] for packed 16-bit tile-relative bbox & 8x4 sub-tile bitmask
    max.s32 %r50, %r50, 0;             // cx0 (0..15)
    min.s32 %r51, %r51, 15;            // cx1 (0..15)
    max.s32 %r52, %r52, 0;             // cy0 (0..15)
    min.s32 %r53, %r53, 15;            // cy1 (0..15)
    bra SP_BALLOT_COMPACT;

SP_REJECT_TRI:
    setp.ne.u32 %p28, %r9, %r9; // keep = false

SP_BALLOT_COMPACT:
    // Warp-aggregated ballot compaction: 1 shared atomic per warp instead of 32!
    vote.sync.ballot.b32 %r57, %p28, 0xffffffff;
    setp.eq.u32 %p1, %r57, 0; @%p1 bra LOAD_BAR;
    mov.u32 %r58, 1; shl.b32 %r58, %r58, %r11; sub.u32 %r58, %r58, 1;
    and.b32 %r58, %r57, %r58;
    popc.b32 %r58, %r58; // lane_rank
    popc.b32 %r59, %r57; // warp_cnt
    mov.u32 %r60, 0;
    setp.eq.u32 %p1, %r11, 0;
    @%p1 atom.shared.add.u32 %r60, [s_valid_cnt], %r59;
    shfl.sync.idx.b32 %r60, %r60, 0, 0x1f, 0xffffffff;
    @!%p28 bra LOAD_BAR;
    add.u32 %r58, %r60, %r58; // compact slot (0..127)

    // Pre-resolve Nanite 7-bit mat_id if nanite_cls (preserve %r58!)
    mov.u32 %r54, 255;
    @!%p14 bra PACK_MB;
        shr.u32 %r55, %r48, 16; and.b32 %r55, %r55, 0xFFF; // did
        shr.u32 %r56, %r55, 2; add.u32 %r56, %r56, 5632;
        mul.wide.u32 %rd16, %r56, 4; add.u64 %rd16, %rd8, %rd16;
        ld.global.nc.u32 %r57, [%rd16];
        and.b32 %r59, %r55, 3; shl.b32 %r59, %r59, 3;
        shr.u32 %r54, %r57, %r59; and.b32 %r54, %r54, 127;

PACK_MB:
    shl.b32 %r55, %r51, 4;  or.b32 %r55, %r55, %r50;
    shl.b32 %r56, %r52, 8;  or.b32 %r55, %r55, %r56;
    shl.b32 %r56, %r53, 12; or.b32 %r55, %r55, %r56;
    shl.b32 %r56, %r54, 16; or.b32 %r55, %r55, %r56; // packed s_mb

    // Canonical watertight edges & top-left flags
    sub.f32 %f29, %f19, %f15; sub.f32 %f30, %f20, %f16; // d0 = s2 - s1
    sub.f32 %f31, %f11, %f19; sub.f32 %f32, %f12, %f20; // d1 = s0 - s2
    sub.f32 %f33, %f15, %f11; sub.f32 %f34, %f16, %f12; // d2 = s1 - s0

    setp.lt.f32 %p1, %f30, 0f00000000; setp.eq.f32 %p2, %f30, 0f00000000; setp.gt.f32 %p3, %f29, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.u32 %r56, 0x20000000, 0, %p1;
    setp.lt.f32 %p1, %f32, 0f00000000; setp.eq.f32 %p2, %f32, 0f00000000; setp.gt.f32 %p3, %f31, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.u32 %r57, 0x40000000, 0, %p1; or.b32 %r56, %r56, %r57;
    setp.lt.f32 %p1, %f34, 0f00000000; setp.eq.f32 %p2, %f34, 0f00000000; setp.gt.f32 %p3, %f33, 0f00000000; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.u32 %r57, 0x80000000, 0, %p1; or.b32 %r56, %r56, %r57;
    and.b32 %r57, %r44, 0x0FFFFFFF; or.b32 %r56, %r56, %r57; // tid_tl

    shl.b32 %r59, %r58, 4;                      // slot * 16

    // Canonical edge 0: make_edge(s1, s2), store -dy in .w for 0-neg FMA!
    setp.lt.f32 %p1, %f16, %f20; setp.eq.f32 %p2, %f16, %f20; setp.lt.f32 %p3, %f15, %f19; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f35, %f15, %f19; neg.f32 %f35, %f35; sub.f32 %f36, %f16, %f20; neg.f32 %f36, %f36;
    selp.f32 %f37, %f15, %f19, %p1; selp.f32 %f38, %f16, %f20, %p1;
    selp.f32 %f39, %f29, %f35, %p1; selp.f32 %f40, %f30, %f36, %p1; neg.f32 %f40, %f40;
    mov.u32 %r60, s_e0; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};

    // Canonical edge 1: make_edge(s2, s0), store -dy in .w
    setp.lt.f32 %p1, %f20, %f12; setp.eq.f32 %p2, %f20, %f12; setp.lt.f32 %p3, %f19, %f11; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f35, %f19, %f11; neg.f32 %f35, %f35; sub.f32 %f36, %f20, %f12; neg.f32 %f36, %f36;
    selp.f32 %f37, %f19, %f11, %p1; selp.f32 %f38, %f20, %f12, %p1;
    selp.f32 %f39, %f31, %f35, %p1; selp.f32 %f40, %f32, %f36, %p1; neg.f32 %f40, %f40;
    mov.u32 %r60, s_e1; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};

    // Canonical edge 2: make_edge(s0, s1), store -dy in .w
    setp.lt.f32 %p1, %f12, %f16; setp.eq.f32 %p2, %f12, %f16; setp.lt.f32 %p3, %f11, %f15; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    sub.f32 %f35, %f11, %f15; neg.f32 %f35, %f35; sub.f32 %f36, %f12, %f16; neg.f32 %f36, %f36;
    selp.f32 %f37, %f11, %f15, %p1; selp.f32 %f38, %f12, %f16, %p1;
    selp.f32 %f39, %f33, %f35, %p1; selp.f32 %f40, %f34, %f36, %p1; neg.f32 %f40, %f40;
    mov.u32 %r60, s_e2; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f37, %f38, %f39, %f40};

    sub.f32 %f17, %f17, %f13; sub.f32 %f21, %f21, %f13; // precompute dz1, dz2 once per tri!
    mov.u32 %r60, s_zinv; add.u32 %r60, %r60, %r59; st.shared.v4.f32 [%r60], {%f13, %f17, %f21, %f25};
    shl.b32 %r59, %r58, 2;
    mov.u32 %r60, s_tid_tl; add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r56;
    mov.u32 %r60, s_mb;     add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r55;
    mov.u32 %r60, s_tkey;   add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r47;

    // Populate 8x4 sub-tile bitmask s_sub[(ry<<1)|rx][slot>>5]
    shr.u32 %r50, %r50, 3;        // rx0 (0..1)
    shr.u32 %r51, %r51, 3;        // rx1 (0..1)
    shr.u32 %r52, %r52, 2;        // ry0 (0..3)
    shr.u32 %r53, %r53, 2;        // ry1 (0..3)
    shr.u32 %r61, %r58, 5;        // w_idx (0..3)
    and.b32 %r62, %r58, 31; mov.u32 %r63, 1; shl.b32 %r62, %r63, %r62; // bit
    setp.eq.u32 %p22, %r50, 0;    // hit_rx0
    setp.eq.u32 %p23, %r51, 1;    // hit_rx1
    mov.u32 %r64, %r52;           // ry = ry0
SUB_RY_LOOP:
    setp.gt.u32 %p1, %r64, %r53;
    @%p1 bra LOAD_BAR;
    shl.b32 %r65, %r64, 4;        // (ry * 2) * 8 words (Opt 22.1b: 256 bits/sub-tile)
    add.u32 %r65, %r65, %r61;
    shl.b32 %r65, %r65, 2;
    mov.u32 %r66, s_sub; add.u32 %r66, %r66, %r65;
    // Opt 27.2: Exact per-8x4-sub-tile Hi-Z filter (culls occluded tris on 7/8 wall sub-tiles even when 1 sub-tile sees sky!)
    shl.b32 %r55, %r64, 3; mov.u32 %r56, s_sub_k; add.u32 %r56, %r56, %r55;
    @!%p22 bra SUB_RY_R;
        ld.shared.u32 %r57, [%r56+0];
        setp.le.u32 %p1, %r47, %r57;
        @%p1 atom.shared.or.b32 %r67, [%r66+0],  %r62;
SUB_RY_R:
    @!%p23 bra SUB_RY_NXT;
        ld.shared.u32 %r57, [%r56+4];
        setp.le.u32 %p1, %r47, %r57;
        @%p1 atom.shared.or.b32 %r67, [%r66+32], %r62;
SUB_RY_NXT:
    add.u32 %r64, %r64, 1;
    bra SUB_RY_LOOP;

LOAD_BAR:
    bar.sync 0;
    ld.shared.u32 %r68, [s_valid_cnt];
    setp.eq.u32 %p1, %r68, 0;
    @%p1 bra NEXT_BATCH_NOBAR;

    @!%p21 bra AFTER_PIXELS;
    // Sparse Warp-Uniform 8x4 Sub-Tile Bitmask Loop (ph = 0..7 -> 0..255)
    shl.b32 %r69, %r10, 5;        // sub * 32 bytes (8 uint32 words)
    mov.u32 %r70, s_sub; add.u32 %r70, %r70, %r69;
    mov.u32 %r71, 0;              // ph = 0
PH_LOOP:
    setp.ge.u32 %p1, %r71, 8;
    @%p1 bra AFTER_PIXELS;
    shl.b32 %r72, %r71, 2;
    add.u32 %r73, %r70, %r72;
    ld.shared.u32 %r74, [%r73];   // mask = s_sub[sub][ph]
    shl.b32 %r75, %r71, 5;        // k_base = ph * 32

TRI_LOOP:
    setp.eq.u32 %p1, %r74, 0;
    @%p1 bra NEXT_PH;
    brev.b32 %r76, %r74;
    clz.b32  %r77, %r76;
    add.u32  %r77, %r77, %r75;    // k = k_base + findLSB(mask)
    sub.u32  %r76, %r74, 1;
    and.b32  %r74, %r74, %r76;    // mask &= (mask - 1)

    // Ultra-fast 1-load packed integer AABB test!
    shl.b32 %r78, %r77, 2;
    mov.u32 %r79, s_mb; add.u32 %r79, %r79, %r78; ld.shared.u32 %r80, [%r79];
    and.b32 %r81, %r80, 15;       setp.lt.u32 %p1, %r12, %r81;
    bfe.u32 %r81, %r80, 4, 4;     setp.gt.u32 %p2, %r12, %r81; or.pred %p1, %p1, %p2;
    bfe.u32 %r81, %r80, 8, 4;     setp.lt.u32 %p2, %r13, %r81; or.pred %p1, %p1, %p2;
    bfe.u32 %r81, %r80, 12, 4;    setp.gt.u32 %p2, %r13, %r81; or.pred %p1, %p1, %p2;
    @%p1 bra TRI_LOOP;

    // Opt 22.1a: Exact pre-edge Top-K depth key early-reject (ZERO false-positive has_more on AABB misses!)
    //   (a) strictly behind pre-existing opaque wall ref_d (%r81 > %r91) -> ALWAYS reject (never sets has_more!)
    //   (b) behind current Top-K tail best_d (%r81 > %r88) AND (!sp_ovf_emit || has_more already true) -> reject!
    //   Otherwise run exact Kahan edge test so %p25 is ONLY set by genuine pixel hits (100% bit-exact!).
    mov.u32 %r79, s_tkey; add.u32 %r79, %r79, %r78; ld.shared.u32 %r81, [%r79];
    setp.gt.u32 %p1, %r81, %r91;
    @%p1 bra TRI_LOOP;
    setp.gt.u32 %p1, %r81, %r88;
    not.pred %p2, %p29;
    or.pred  %p2, %p2, %p25;
    and.pred %p1, %p1, %p2;
    @%p1 bra TRI_LOOP;

    mov.u32 %r79, s_tid_tl; add.u32 %r79, %r79, %r78; ld.shared.u32 %r82, [%r79]; // tt
    shl.b32 %r83, %r77, 4;        // k * 16

    // Edge 0 (exact Kahan 2-FMA, -dy pre-negated in s_e0.w)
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

    // Canonical interpolate depth z0 + dz1*l1 + dz2*l2 & NaN check
    mov.u32 %r79, s_zinv; add.u32 %r79, %r79, %r83; ld.shared.v4.f32 {%f35, %f36, %f37, %f38}, [%r79];
    mul.rn.f32 %f39, %f41, %f38;     // l0
    mul.rn.f32 %f40, %f43, %f38;     // l1
    sub.rn.f32 %f42, 0f3F800000, %f39; sub.rn.f32 %f42, %f42, %f40; // l2
    fma.rn.f32 %f45, %f40, %f36, %f35;
    fma.rn.f32 %f45, %f42, %f37, %f45;
    max.f32 %f45, %f45, 0f00000000; min.f32 %f45, %f45, 0f3F800000;
    setp.ge.f32 %p1, %f45, 0f00000000;
    setp.le.f32 %p2, %f45, 0f3F800000;
    and.pred %p1, %p1, %p2;
    @!%p1 bra TRI_LOOP;

    // Intra-tile Early-Z reject against tightest Top-K winning depth best_d (+ exact has_more tracking)!
    @!%p16 bra DTEST_GT;
        setp.gt.f32 %p1, %f45, %f5;
        setp.ge.f32 %p2, %f45, %f3; and.pred %p2, %p2, %p19;
        or.pred %p3, %p1, %p2;
        @!%p3 bra BUILD_CAND;
            setp.le.f32 %p3, %f45, %f3;
            not.pred %p2, %p2;
            and.pred %p3, %p3, %p2;
            and.pred %p3, %p3, %p1;
            or.pred %p25, %p25, %p3;
            bra TRI_LOOP;

DTEST_GT:
    @!%p17 bra DTEST_EQ;
        setp.lt.f32 %p1, %f45, %f5;
        setp.le.f32 %p2, %f45, %f3; and.pred %p2, %p2, %p19;
        or.pred %p3, %p1, %p2;
        @!%p3 bra BUILD_CAND;
            setp.ge.f32 %p3, %f45, %f3;
            not.pred %p2, %p2;
            and.pred %p3, %p3, %p2;
            and.pred %p3, %p3, %p1;
            or.pred %p25, %p25, %p3;
            bra TRI_LOOP;

DTEST_EQ:
    setp.ne.f32 %p1, %f45, %f3;
    @%p1 bra TRI_LOOP;

BUILD_CAND:
    mov.b32 %r84, %f45; and.b32 %r84, %r84, 0x7FFFFFFF; // du
    sub.u32 %r85, 0x3F800000, %r84;
    selp.u32 %r84, %r85, %r84, %p17; // greater_wins ? (0x3F800000 - du) : du
    mov.u32 %r89, %r84;              // save cand_key for my_bkey_p4 update
    and.b32 %r85, %r82, 0x0FFFFFFF;  // tid
    not.b32 %r86, %r85;
    selp.u32 %r85, %r85, %r86, %p19; // strict LESS/GREATER -> min(tid); LEQUAL/GEQUAL/EQUAL -> max(tid) via ~tid
    mov.b64 %rd17, {%r85, %r84};     // cand = (d_u32 << 32) | vis_lo
    @!%p_cont bra SP_CONT_PASS;
        setp.le.u64 %p1, %rd17, %rd_pvis;
        @%p1 bra TRI_LOOP;
SP_CONT_PASS:
    shr.u32 %r86, %r80, 16; and.b32 %r86, %r86, 255; // mk = mat_id (0..63 or 255)

    // Register Top-K (k=1..6) bubble insertion + best_d & my_bkey_p4 tightening!
    setp.eq.u32 %p4, %r17, 0; // ins = false (sp_k >= 1)
    // Slot 0
    setp.lt.u64 %p1, %rd17, %rd10;
    @!%p1 bra SP_INS1;
        mov.u64 %rd18, %rd10; mov.u64 %rd10, %rd17; mov.u64 %rd17, %rd18;
        and.b32 %r84, %r30, 0xFF;
        and.b32 %r85, %r30, 0xFFFFFF00;
        or.b32  %r30, %r85, %r86;
        mov.u32 %r86, %r84;
        mov.pred %p4, %p1;
SP_INS1:
    setp.ge.u32 %p2, %r17, 2;
    setp.lt.u64 %p1, %rd17, %rd11;
    and.pred %p1, %p1, %p2;
    @!%p1 bra SP_INS2;
        mov.u64 %rd18, %rd11; mov.u64 %rd11, %rd17; mov.u64 %rd17, %rd18;
        shr.u32 %r84, %r30, 8; and.b32 %r84, %r84, 0xFF;
        and.b32 %r85, %r30, 0xFFFF00FF;
        shl.b32 %r87, %r86, 8;
        or.b32  %r30, %r85, %r87;
        mov.u32 %r86, %r84;
        mov.pred %p4, %p1;
SP_INS2:
    setp.ge.u32 %p2, %r17, 3;
    setp.lt.u64 %p1, %rd17, %rd12;
    and.pred %p1, %p1, %p2;
    @!%p1 bra SP_INS3;
        mov.u64 %rd18, %rd12; mov.u64 %rd12, %rd17; mov.u64 %rd17, %rd18;
        shr.u32 %r84, %r30, 16; and.b32 %r84, %r84, 0xFF;
        and.b32 %r85, %r30, 0xFF00FFFF;
        shl.b32 %r87, %r86, 16;
        or.b32  %r30, %r85, %r87;
        mov.u32 %r86, %r84;
        mov.pred %p4, %p1;
SP_INS3:
    setp.ge.u32 %p2, %r17, 4;
    setp.lt.u64 %p1, %rd17, %rd22;
    and.pred %p1, %p1, %p2;
    @!%p1 bra SP_INS4;
        mov.u64 %rd18, %rd22; mov.u64 %rd22, %rd17; mov.u64 %rd17, %rd18;
        and.b32 %r84, %r90, 0xFF;
        and.b32 %r85, %r90, 0xFFFFFF00;
        or.b32  %r90, %r85, %r86;
        mov.u32 %r86, %r84;
        mov.pred %p4, %p1;
SP_INS4:
    setp.ge.u32 %p2, %r17, 5;
    setp.lt.u64 %p1, %rd17, %rd23;
    and.pred %p1, %p1, %p2;
    @!%p1 bra SP_INS5;
        mov.u64 %rd18, %rd23; mov.u64 %rd23, %rd17; mov.u64 %rd17, %rd18;
        shr.u32 %r84, %r90, 8; and.b32 %r84, %r84, 0xFF;
        and.b32 %r85, %r90, 0xFFFF00FF;
        shl.b32 %r87, %r86, 8;
        or.b32  %r90, %r85, %r87;
        mov.u32 %r86, %r84;
        mov.pred %p4, %p1;
SP_INS5:
    setp.ge.u32 %p2, %r17, 6;
    setp.lt.u64 %p1, %rd17, %rd24;
    and.pred %p1, %p1, %p2;
    @!%p1 bra SP_INS6;
        mov.u64 %rd18, %rd24; mov.u64 %rd24, %rd17; mov.u64 %rd17, %rd18;
        shr.u32 %r84, %r90, 16; and.b32 %r84, %r84, 0xFF;
        and.b32 %r85, %r90, 0xFF00FFFF;
        shl.b32 %r87, %r86, 16;
        or.b32  %r90, %r85, %r87;
        mov.u32 %r86, %r84;
        mov.pred %p4, %p1;
SP_INS6:
    setp.lt.u32 %p2, %r17, 7; @%p2 bra SP_TIGHTEN;
    setp.lt.u64 %p1, %rd17, %rd_t6;
    @!%p1 bra SP_INS7;
        mov.u64 %rd18, %rd_t6; mov.u64 %rd_t6, %rd17; mov.u64 %rd17, %rd18;
        and.b32 %r84, %r_m69, 0xFF;
        and.b32 %r85, %r_m69, 0xFFFFFF00;
        or.b32  %r_m69, %r85, %r86;
        mov.u32 %r86, %r84;
        mov.pred %p4, %p1;
SP_INS7:
    setp.lt.u32 %p2, %r17, 8; @%p2 bra SP_TIGHTEN;
    setp.lt.u64 %p1, %rd17, %rd_t7;
    @!%p1 bra SP_INS8;
        mov.u64 %rd18, %rd_t7; mov.u64 %rd_t7, %rd17; mov.u64 %rd17, %rd18;
        shr.u32 %r84, %r_m69, 8; and.b32 %r84, %r84, 0xFF;
        and.b32 %r85, %r_m69, 0xFFFF00FF;
        shl.b32 %r87, %r86, 8;
        or.b32  %r_m69, %r85, %r87;
        mov.u32 %r86, %r84;
        mov.pred %p4, %p1;
SP_INS8:
    setp.lt.u32 %p2, %r17, 9; @%p2 bra SP_TIGHTEN;
    setp.lt.u64 %p1, %rd17, %rd_t8;
    @!%p1 bra SP_INS9;
        mov.u64 %rd18, %rd_t8; mov.u64 %rd_t8, %rd17; mov.u64 %rd17, %rd18;
        shr.u32 %r84, %r_m69, 16; and.b32 %r84, %r84, 0xFF;
        and.b32 %r85, %r_m69, 0xFF00FFFF;
        shl.b32 %r87, %r86, 16;
        or.b32  %r_m69, %r85, %r87;
        mov.u32 %r86, %r84;
        mov.pred %p4, %p1;
SP_INS9:
    setp.lt.u32 %p2, %r17, 10; @%p2 bra SP_TIGHTEN;
    setp.lt.u64 %p1, %rd17, %rd_t9;
    @!%p1 bra SP_TIGHTEN;
        mov.u64 %rd18, %rd_t9; mov.u64 %rd_t9, %rd17; mov.u64 %rd17, %rd18;
        and.b32 %r85, %r_m69, 0x00FFFFFF;
        shl.b32 %r87, %r86, 24;
        or.b32  %r_m69, %r85, %r87;
        mov.pred %p4, %p1;
SP_TIGHTEN:
    setp.ne.u64 %p2, %rd17, 0xFFFFFFFFFFFFFFFF;
    or.pred %p25, %p25, %p2;
    @!%p4 bra TRI_LOOP;
        mov.u64 %rd18, %rd_t9;
        setp.eq.u32 %p2, %r17, 9; selp.b64 %rd18, %rd_t8, %rd18, %p2;
        setp.eq.u32 %p2, %r17, 8; selp.b64 %rd18, %rd_t7, %rd18, %p2;
        setp.eq.u32 %p2, %r17, 7; selp.b64 %rd18, %rd_t6, %rd18, %p2;
        setp.eq.u32 %p2, %r17, 6; selp.b64 %rd18, %rd24,  %rd18, %p2;
        setp.eq.u32 %p2, %r17, 5; selp.b64 %rd18, %rd23,  %rd18, %p2;
        setp.eq.u32 %p2, %r17, 4; selp.b64 %rd18, %rd22,  %rd18, %p2;
        setp.eq.u32 %p2, %r17, 3; selp.b64 %rd18, %rd12,  %rd18, %p2;
        setp.eq.u32 %p2, %r17, 2; selp.b64 %rd18, %rd11,  %rd18, %p2;
        setp.eq.u32 %p2, %r17, 1; selp.b64 %rd18, %rd10,  %rd18, %p2;
        setp.eq.u64 %p3, %rd18, 0xFFFFFFFFFFFFFFFF;
        @%p3 bra TRI_LOOP;
        setp.ne.u32 %p26, %r1, 0;          // tail_filled = true (all sp_k slots now occupied)
        mov.b64 {%r84, %r85}, %rd18;       // %r85 = raw_d (already in key space!)
        setp.le.u32 %p3, %r85, 0x3F800000;
        @!%p3 bra TRI_LOOP;
        add.u32 %r89, %r85, 4;
        @!%p18 mov.u32 %r88, %r89;
        sub.u32 %r84, 0x3F800000, %r85;
        selp.u32 %r85, %r84, %r85, %p17;
        mov.b32 %f5, %r85;
        bra TRI_LOOP;

NEXT_PH:
    add.u32 %r71, %r71, 1;
    bra PH_LOOP;

AFTER_PIXELS:
    add.u32 %r39, %r39, 1;
    setp.ge.u32 %p1, %r39, %r27;
    @%p1 bra OUTPUT_PHASE; // skip final-batch bar.sync 0!
    bar.sync 0;
    // Opt 15.1 + Opt 20.1c + Opt 22.1b: Inter-Batch Hi-Z Tightening every 2nd 256-tri batch (512-tri cadence!)
    and.b32 %r31, %r39, 1;
    setp.ne.u32 %p1, %r31, 1;
    @%p1 bra BATCH_LOOP;
    or.pred %p1, %p16, %p17;
    @!%p1 bra BATCH_LOOP;
    not.pred %p2, %p29;
    or.pred  %p2, %p2, %p25;
    and.pred %p2, %p2, %p26;            // can_tight = tail_filled && (!sp_ovf_emit || has_more)
    selp.f32 %f10, %f5, %f3, %p2;       // tight_d = can_tight ? best_d : ref_d
    max.f32 %f10, %f10, 0f00000000; min.f32 %f10, %f10, 0f3F800000;
    mov.b32 %r31, %f10; and.b32 %r31, %r31, 0x7FFFFFFF;
    mov.pred %p3, %p20; @%p_cont mov.pred %p3, %p21;
    @!%p16 bra SP_TIGHT_GT;
        selp.u32 %r33, %r31, 0, %p3;
        redux.sync.max.u32 %r35, %r33, 0xffffffff;
        setp.ne.u32 %p1, %r11, 0;
        @%p1 bra SP_TIGHT_LT_B1;
            shl.b32 %r36, %r10, 2;
            mov.u32 %r37, s_wzmax; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r35;
            add.u32 %r34, %r35, 4;
            mov.u32 %r37, s_sub_k; add.u32 %r37, %r37, %r36;
            ld.shared.u32 %r33, [%r37]; min.u32 %r34, %r33, %r34; st.shared.u32 [%r37], %r34;
SP_TIGHT_LT_B1:
        bar.sync 0;
        setp.ne.u32 %p1, %r9, 0;
        @%p1 bra SP_TIGHT_LT_B2;
            ld.shared.u32 %r35, [s_wzmax+0];
            ld.shared.u32 %r37, [s_wzmax+4];  max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r37, [s_wzmax+8];  max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r37, [s_wzmax+12]; max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r37, [s_wzmax+16]; max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r37, [s_wzmax+20]; max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r37, [s_wzmax+24]; max.u32 %r35, %r35, %r37;
            ld.shared.u32 %r37, [s_wzmax+28]; max.u32 %r35, %r35, %r37;
            min.u32 %r35, %r29, %r35;
            st.shared.u32 [s_tile_zmax], %r35;
SP_TIGHT_LT_B2:
        bar.sync 0;
        ld.shared.u32 %r29, [s_tile_zmax];
        mov.b32 %f9, %r29;
        setp.ne.u32 %p27, %r1, 0;       // tightened = true
        bra BATCH_LOOP;
SP_TIGHT_GT:
        selp.u32 %r32, %r31, 0x3F800000, %p3;
        redux.sync.min.u32 %r34, %r32, 0xffffffff;
        setp.ne.u32 %p1, %r11, 0;
        @%p1 bra SP_TIGHT_GT_B1;
            shl.b32 %r36, %r10, 2;
            mov.u32 %r37, s_wzmin; add.u32 %r37, %r37, %r36; st.shared.u32 [%r37], %r34;
            sub.u32 %r35, 0x3F800000, %r34; add.u32 %r35, %r35, 4;
            mov.u32 %r37, s_sub_k; add.u32 %r37, %r37, %r36;
            ld.shared.u32 %r33, [%r37]; min.u32 %r35, %r33, %r35; st.shared.u32 [%r37], %r35;
SP_TIGHT_GT_B1:
        bar.sync 0;
        setp.ne.u32 %p1, %r9, 0;
        @%p1 bra SP_TIGHT_GT_B2;
            ld.shared.u32 %r34, [s_wzmin+0];
            ld.shared.u32 %r36, [s_wzmin+4];  min.u32 %r34, %r34, %r36;
            ld.shared.u32 %r36, [s_wzmin+8];  min.u32 %r34, %r34, %r36;
            ld.shared.u32 %r36, [s_wzmin+12]; min.u32 %r34, %r34, %r36;
            ld.shared.u32 %r36, [s_wzmin+16]; min.u32 %r34, %r34, %r36;
            ld.shared.u32 %r36, [s_wzmin+20]; min.u32 %r34, %r34, %r36;
            ld.shared.u32 %r36, [s_wzmin+24]; min.u32 %r34, %r34, %r36;
            ld.shared.u32 %r36, [s_wzmin+28]; min.u32 %r34, %r34, %r36;
            max.u32 %r34, %r28, %r34;
            st.shared.u32 [s_tile_zmin], %r34;
SP_TIGHT_GT_B2:
        bar.sync 0;
        ld.shared.u32 %r28, [s_tile_zmin];
        mov.b32 %f8, %r28;
        setp.ne.u32 %p27, %r1, 0;       // tightened = true
        bra BATCH_LOOP;
NEXT_BATCH_NOBAR:
    add.u32 %r39, %r39, 1;
    bra BATCH_LOOP;

    // ------------------------------------------------------------------------
    // OUTPUT PHASE: Sparse-tile overflow emit + sp_cont_round surviving-hit FS + Self-clear tile_counts + vis_px + Nanite classify
    // ------------------------------------------------------------------------
OUTPUT_PHASE:
    setp.eq.u32 %p28, %r1, 0;      // sp_keep_tc = false (W > 0)
    @!%p29 bra OUT_CONT_FS;        // skip if !sp_ovf_emit
        // Exact CTA check: bit0 = any genuine >sp_k overflow, bit1 = !sp_cont_round && non-Nanite tail_filled (cleanup 4216 only)
        setp.eq.u32 %p2, %r9, 0;
        @%p2 st.shared.u32 [s_tile_zmax], 0;
        bar.sync 0;
        and.pred %p2, %p25, %p20;
        vote.sync.any.pred %p3, %p2, 0xffffffff;
        not.pred %p4, %p14;
        not.pred %p1, %p_cont;
        and.pred %p4, %p4, %p1;
        and.pred %p2, %p26, %p20;
        and.pred %p2, %p2, %p4;
        vote.sync.any.pred %p4, %p2, 0xffffffff;
        selp.u32 %r31, 1, 0, %p3;
        selp.u32 %r32, 2, 0, %p4;
        or.b32 %r31, %r31, %r32;
        setp.eq.u32 %p2, %r11, 0;
        setp.ne.u32 %p3, %r31, 0;
        and.pred %p2, %p2, %p3;
        @%p2 atom.shared.or.b32 %r32, [s_tile_zmax], %r31;
        bar.sync 0;
        ld.shared.u32 %r33, [s_tile_zmax];
        setp.eq.u32 %p1, %r33, 0;
        @%p1 bra OUT_CONT_FS;
            and.b32 %r32, %r33, 1;
            setp.ne.u32 %p4, %r32, 0;             // need_round1
            @%p4 mov.pred %p28, %p4;              // sp_keep_tc = true
            setp.ne.u32 %p2, %r9, 0;
            @%p2 bra OUT_CONT_FS;
                // sp_ovf_sel4 = ((flags2>>20)&7) | ((flags2&0x01000000)?8:0); sp_ovf_out_sel = sel4 ? sel4 : 1
                shr.u32 %r34, %r7, 20; and.b32 %r34, %r34, 7;
                and.b32 %r35, %r7, 0x01000000; setp.ne.u32 %p2, %r35, 0;
                @%p2 or.b32 %r34, %r34, 8;
                setp.eq.u32 %p2, %r34, 0;
                @%p2 mov.u32 %r34, 1;             // sp_ovf_out_sel (1..9)
                // out_hdr = (sel <= 4) ? (4200 + (sel-1)*4) : (4848 + (sel-5)*4)
                setp.le.u32 %p2, %r34, 4;
                sub.u32 %r35, %r34, 1; shl.b32 %r35, %r35, 2; add.u32 %r35, %r35, 4200;
                sub.u32 %r36, %r34, 5; shl.b32 %r36, %r36, 2; add.u32 %r36, %r36, 4848;
                selp.u32 %r35, %r35, %r36, %p2;   // out_hdr
                ld.param.u64 %rd16, [p_active_tiles];
                @%p_cont bra OUT_OVF_CONT_BASE;
                    // Round 0: clean_base = (nanite_cls ? (1 + (per_layer ? sp_k : 1)*128) : 2) * num_tiles
                    selp.u32 %r31, %r17, 1, %p15;
                    shl.b32  %r31, %r31, 7;
                    add.u32  %r31, %r31, 1;
                    selp.u32 %r31, %r31, 2, %p14;
                    mul.lo.u32 %r31, %r31, %r14;      // clean_base
                    // disp_cmds[4216] -> active_tiles[clean_base + cslot] = tile_id
                    add.u64 %rd14, %rd8, 16864;       // 4216 * 4
                    atom.global.add.u32 %r32, [%rd14], 1;
                    add.u32 %r32, %r31, %r32;
                    mul.wide.u32 %rd14, %r32, 4; add.u64 %rd14, %rd16, %rd14;
                    st.global.u32 [%rd14], %r19;
                    add.u32 %r31, %r31, %r14;         // out_base = clean_base + num_tiles
                    bra OUT_OVF_EMIT_NEXT;
OUT_OVF_CONT_BASE:
                    // Continuation round: ping-pong out_base = ((sel&1)==0) ? (active_base+nt) : (active_base-nt)
                    ld.param.u32 %r31, [p_active_base];
                    and.b32 %r36, %r34, 1; setp.eq.u32 %p2, %r36, 0;
                    add.u32 %r37, %r31, %r14;
                    sub.u32 %r36, %r31, %r14;
                    selp.u32 %r31, %r37, %r36, %p2;
OUT_OVF_EMIT_NEXT:
                @!%p4 bra OUT_CONT_FS;
                    mul.wide.u32 %rd14, %r35, 4; add.u64 %rd14, %rd8, %rd14;
                    atom.global.add.u32 %r32, [%rd14], 1;
                    add.u32 %r32, %r31, %r32;
                    mul.wide.u32 %rd14, %r32, 4; add.u64 %rd14, %rd16, %rd14;
                    st.global.u32 [%rd14], %r19;

OUT_CONT_FS:
    // Surviving-hit FS tile compaction for sp_cont_round (Round r >= 1)
    setp.ne.u32 %p_chit, %r1, 0;  // sp_cont_any_hit = true (W > 0)
    mov.u32 %r38, 0;              // sp_cont_r = 0 (preserved across OUT_CLR_TC & WRITE_VIS to NANITE_CLS!)
    @!%p_cont bra OUT_CLR_TC;
        // sp_cont_r = sp_ovf_emit ? (sp_ovf_out_sel - 1) : sp_ovf_sel4
        shr.u32 %r34, %r7, 20; and.b32 %r34, %r34, 7;
        and.b32 %r35, %r7, 0x01000000; setp.ne.u32 %p2, %r35, 0;
        @%p2 or.b32 %r34, %r34, 8;
        setp.eq.u32 %p2, %r34, 0;
        selp.u32 %r35, 1, %r34, %p2;
        sub.u32 %r35, %r35, 1;
        selp.u32 %r38, %r35, %r34, %p29;  // sp_cont_r (1..8)
        setp.eq.u32 %p2, %r9, 0;
        @%p2 st.shared.u32 [s_tile_zmax], 0;
        bar.sync 0;
        setp.ne.u64 %p2, %rd10, 0xFFFFFFFFFFFFFFFF;
        and.pred %p2, %p2, %p20;
        vote.sync.any.pred %p3, %p2, 0xffffffff;
        setp.eq.u32 %p2, %r11, 0; and.pred %p2, %p2, %p3;
        @%p2 atom.shared.or.b32 %r32, [s_tile_zmax], 1;
        bar.sync 0;
        ld.shared.u32 %r32, [s_tile_zmax];
        setp.ne.u32 %p_chit, %r32, 0;
        @%p14 bra OUT_CLR_TC;             // Nanite uses per-material headers below
        @!%p_chit bra OUT_CLR_TC;
        setp.ne.u32 %p2, %r9, 0; @%p2 bra OUT_CLR_TC;
        setp.ge.u32 %p2, %r38, 1; setp.le.u32 %p3, %r38, 8; and.pred %p2, %p2, %p3;
        @!%p2 bra OUT_CLR_TC;
            sub.u32 %r31, %r38, 1;
            and.b32 %r32, %r31, 1;        // pp = (r - 1) & 1
            sub.u32 %r32, 2, %r32;        // 2 - pp
            ld.param.u32 %r33, [p_active_base];
            mad.lo.u32 %r33, %r32, %r14, %r33; // fs_hit_base = active_base + (2 - pp) * nt
            setp.le.u32 %p2, %r38, 4;
            shl.b32 %r34, %r31, 2; add.u32 %r34, %r34, 4184;
            sub.u32 %r35, %r38, 5; shl.b32 %r35, %r35, 2; add.u32 %r35, %r35, 4832;
            selp.u32 %r34, %r34, %r35, %p2; // fs_hdr
            mul.wide.u32 %rd14, %r34, 4; add.u64 %rd14, %rd8, %rd14;
            atom.global.add.u32 %r35, [%rd14], 1;
            add.u32 %r33, %r33, %r35;
            ld.param.u64 %rd16, [p_active_tiles];
            mul.wide.u32 %rd14, %r33, 4; add.u64 %rd14, %rd16, %rd14;
            st.global.u32 [%rd14], %r19;

OUT_CLR_TC:
    @%p28 bra WRITE_VIS;
    @%p_cont bra WRITE_VIS;
    setp.ne.u32 %p1, %r9, 0;
    @%p1 bra WRITE_VIS;
        st.global.u32 [%rd13], 0;     // tile_counts[tile_id] = 0
        @%p10 bra WRITE_VIS;
            add.u32 %r31, %r8, 8; add.u32 %r31, %r31, %r19;
            mul.wide.u32 %rd14, %r31, 4; add.u64 %rd14, %rd2, %rd14;
            st.global.u32 [%rd14], 0;

WRITE_VIS:
    @!%p20 bra NANITE_CLS;
    setp.eq.u64 %p1, %rd10, 0xFFFFFFFFFFFFFFFF;
    @%p_cont not.pred %p1, %p_chit;
    @%p1 bra NANITE_CLS;
        ld.param.u64 %rd16, [p_vis];
        mul.wide.u32 %rd14, %r25, 8; add.u64 %rd14, %rd16, %rd14;
        st.global/*L2P*/.u64 [%rd14], %rd10/*EL*/;
        setp.lt.u32 %p1, %r17, 2;
        setp.eq.u64 %p2, %rd11, 0xFFFFFFFFFFFFFFFF;
        @!%p_cont or.pred %p1, %p1, %p2;
        @%p1 bra NANITE_CLS;
            mul.wide.u32 %rd15, %r15, 8;
            add.u64 %rd14, %rd14, %rd15;
            st.global/*L2P*/.u64 [%rd14], %rd11/*EL*/;
            setp.lt.u32 %p1, %r17, 3;
            setp.eq.u64 %p2, %rd12, 0xFFFFFFFFFFFFFFFF;
            @!%p_cont or.pred %p1, %p1, %p2;
            @%p1 bra NANITE_CLS;
                add.u64 %rd14, %rd14, %rd15;
                st.global/*L2P*/.u64 [%rd14], %rd12/*EL*/;
                setp.lt.u32 %p1, %r17, 4;
                setp.eq.u64 %p2, %rd22, 0xFFFFFFFFFFFFFFFF;
                @!%p_cont or.pred %p1, %p1, %p2;
                @%p1 bra NANITE_CLS;
                    add.u64 %rd14, %rd14, %rd15;
                    st.global/*L2P*/.u64 [%rd14], %rd22/*EL*/;
                    setp.lt.u32 %p1, %r17, 5;
                    setp.eq.u64 %p2, %rd23, 0xFFFFFFFFFFFFFFFF;
                    @!%p_cont or.pred %p1, %p1, %p2;
                    @%p1 bra NANITE_CLS;
                        add.u64 %rd14, %rd14, %rd15;
                        st.global/*L2P*/.u64 [%rd14], %rd23/*EL*/;
                        setp.lt.u32 %p1, %r17, 6;
                        setp.eq.u64 %p2, %rd24, 0xFFFFFFFFFFFFFFFF;
                        @!%p_cont or.pred %p1, %p1, %p2;
                        @%p1 bra NANITE_CLS;
                            add.u64 %rd14, %rd14, %rd15;
                            st.global/*L2P*/.u64 [%rd14], %rd24/*EL*/;
                            setp.lt.u32 %p1, %r17, 7;
                            setp.eq.u64 %p2, %rd_t6, 0xFFFFFFFFFFFFFFFF;
                            @!%p_cont or.pred %p1, %p1, %p2;
                            @%p1 bra NANITE_CLS;
                                add.u64 %rd14, %rd14, %rd15;
                                st.global/*L2P*/.u64 [%rd14], %rd_t6/*EL*/;
                                setp.lt.u32 %p1, %r17, 8;
                                setp.eq.u64 %p2, %rd_t7, 0xFFFFFFFFFFFFFFFF;
                                @!%p_cont or.pred %p1, %p1, %p2;
                                @%p1 bra NANITE_CLS;
                                    add.u64 %rd14, %rd14, %rd15;
                                    st.global/*L2P*/.u64 [%rd14], %rd_t7/*EL*/;
                                    setp.lt.u32 %p1, %r17, 9;
                                    setp.eq.u64 %p2, %rd_t8, 0xFFFFFFFFFFFFFFFF;
                                    @!%p_cont or.pred %p1, %p1, %p2;
                                    @%p1 bra NANITE_CLS;
                                        add.u64 %rd14, %rd14, %rd15;
                                        st.global/*L2P*/.u64 [%rd14], %rd_t8/*EL*/;
                                        setp.lt.u32 %p1, %r17, 10;
                                        setp.eq.u64 %p2, %rd_t9, 0xFFFFFFFFFFFFFFFF;
                                        @!%p_cont or.pred %p1, %p1, %p2;
                                        @%p1 bra NANITE_CLS;
                                            add.u64 %rd14, %rd14, %rd15;
                                            st.global/*L2P*/.u64 [%rd14], %rd_t9/*EL*/;

NANITE_CLS:
    @!%p14 bra NEXT_TILE;
    not.pred %p1, %p_chit; and.pred %p1, %p_cont, %p1;
    @%p1 bra NEXT_TILE;
    setp.lt.u32 %p1, %r9, 24;
    @!%p1 bra NAN_CLR_BAR;
        shl.b32 %r31, %r9, 2;
        mov.u32 %r32, s_mmask; add.u32 %r32, %r32, %r31; st.shared.u32 [%r32], 0;
NAN_CLR_BAR:
    bar.sync 0;

    // Extract valid rm0..rm5 (0..127 or 255)
    setp.ne.u64 %p1, %rd10, 0xFFFFFFFFFFFFFFFF; and.pred %p1, %p1, %p20;
    and.b32 %r40, %r30, 255; selp.u32 %r40, %r40, 255, %p1;

    setp.ge.u32 %p2, %r17, 2; setp.ne.u64 %p3, %rd11, 0xFFFFFFFFFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
    shr.u32 %r41, %r30, 8; and.b32 %r41, %r41, 255; selp.u32 %r41, %r41, 255, %p2;

    setp.ge.u32 %p2, %r17, 3; setp.ne.u64 %p3, %rd12, 0xFFFFFFFFFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
    shr.u32 %r42, %r30, 16; and.b32 %r42, %r42, 255; selp.u32 %r42, %r42, 255, %p2;

    setp.ge.u32 %p2, %r17, 4; setp.ne.u64 %p3, %rd22, 0xFFFFFFFFFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
    and.b32 %r91, %r90, 255; selp.u32 %r91, %r91, 255, %p2;

    setp.ge.u32 %p2, %r17, 5; setp.ne.u64 %p3, %rd23, 0xFFFFFFFFFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
    shr.u32 %r92, %r90, 8; and.b32 %r92, %r92, 255; selp.u32 %r92, %r92, 255, %p2;

    setp.ge.u32 %p2, %r17, 6; setp.ne.u64 %p3, %rd24, 0xFFFFFFFFFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
    shr.u32 %r93, %r90, 16; and.b32 %r93, %r93, 255; selp.u32 %r93, %r93, 255, %p2;

    mov.u32 %r47, 1;
    @%p15 bra NAN_PER_LAYER;

    // Flat 128-mat Nanite classification (all 6 layers OR'd into s_mmask[0..3]) via 1-cycle redux.sync.or.b32!
    mov.u32 %r43, 0; mov.u32 %r44, 0; mov.u32 %r45, 0; mov.u32 %r46, 0;
    and.b32 %r48, %r40, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r40, 5;
    setp.eq.u32 %p1, %r49, 0; @%p1 or.b32 %r43, %r43, %r48;
    setp.eq.u32 %p1, %r49, 1; @%p1 or.b32 %r44, %r44, %r48;
    setp.eq.u32 %p1, %r49, 2; @%p1 or.b32 %r45, %r45, %r48;
    setp.eq.u32 %p1, %r49, 3; @%p1 or.b32 %r46, %r46, %r48;
    and.b32 %r48, %r41, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r41, 5;
    setp.eq.u32 %p1, %r49, 0; @%p1 or.b32 %r43, %r43, %r48;
    setp.eq.u32 %p1, %r49, 1; @%p1 or.b32 %r44, %r44, %r48;
    setp.eq.u32 %p1, %r49, 2; @%p1 or.b32 %r45, %r45, %r48;
    setp.eq.u32 %p1, %r49, 3; @%p1 or.b32 %r46, %r46, %r48;
    and.b32 %r48, %r42, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r42, 5;
    setp.eq.u32 %p1, %r49, 0; @%p1 or.b32 %r43, %r43, %r48;
    setp.eq.u32 %p1, %r49, 1; @%p1 or.b32 %r44, %r44, %r48;
    setp.eq.u32 %p1, %r49, 2; @%p1 or.b32 %r45, %r45, %r48;
    setp.eq.u32 %p1, %r49, 3; @%p1 or.b32 %r46, %r46, %r48;
    and.b32 %r48, %r91, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r91, 5;
    setp.eq.u32 %p1, %r49, 0; @%p1 or.b32 %r43, %r43, %r48;
    setp.eq.u32 %p1, %r49, 1; @%p1 or.b32 %r44, %r44, %r48;
    setp.eq.u32 %p1, %r49, 2; @%p1 or.b32 %r45, %r45, %r48;
    setp.eq.u32 %p1, %r49, 3; @%p1 or.b32 %r46, %r46, %r48;
    and.b32 %r48, %r92, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r92, 5;
    setp.eq.u32 %p1, %r49, 0; @%p1 or.b32 %r43, %r43, %r48;
    setp.eq.u32 %p1, %r49, 1; @%p1 or.b32 %r44, %r44, %r48;
    setp.eq.u32 %p1, %r49, 2; @%p1 or.b32 %r45, %r45, %r48;
    setp.eq.u32 %p1, %r49, 3; @%p1 or.b32 %r46, %r46, %r48;
    and.b32 %r48, %r93, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r93, 5;
    setp.eq.u32 %p1, %r49, 0; @%p1 or.b32 %r43, %r43, %r48;
    setp.eq.u32 %p1, %r49, 1; @%p1 or.b32 %r44, %r44, %r48;
    setp.eq.u32 %p1, %r49, 2; @%p1 or.b32 %r45, %r45, %r48;
    setp.eq.u32 %p1, %r49, 3; @%p1 or.b32 %r46, %r46, %r48;
    setp.lt.u32 %p2, %r17, 7; @%p2 bra NAN_FLAT_REDUX;
        setp.ge.u32 %p2, %r17, 7; setp.ne.u64 %p3, %rd_t6, 0xFFFFFFFFFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
        and.b32 %r50, %r_m69, 255; selp.u32 %r50, %r50, 255, %p2;
        and.b32 %r48, %r50, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r50, 5;
        setp.eq.u32 %p1, %r49, 0; @%p1 or.b32 %r43, %r43, %r48;
        setp.eq.u32 %p1, %r49, 1; @%p1 or.b32 %r44, %r44, %r48;
        setp.eq.u32 %p1, %r49, 2; @%p1 or.b32 %r45, %r45, %r48;
        setp.eq.u32 %p1, %r49, 3; @%p1 or.b32 %r46, %r46, %r48;
        setp.ge.u32 %p2, %r17, 8; setp.ne.u64 %p3, %rd_t7, 0xFFFFFFFFFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
        shr.u32 %r50, %r_m69, 8; and.b32 %r50, %r50, 255; selp.u32 %r50, %r50, 255, %p2;
        and.b32 %r48, %r50, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r50, 5;
        setp.eq.u32 %p1, %r49, 0; @%p1 or.b32 %r43, %r43, %r48;
        setp.eq.u32 %p1, %r49, 1; @%p1 or.b32 %r44, %r44, %r48;
        setp.eq.u32 %p1, %r49, 2; @%p1 or.b32 %r45, %r45, %r48;
        setp.eq.u32 %p1, %r49, 3; @%p1 or.b32 %r46, %r46, %r48;
        setp.ge.u32 %p2, %r17, 9; setp.ne.u64 %p3, %rd_t8, 0xFFFFFFFFFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
        shr.u32 %r50, %r_m69, 16; and.b32 %r50, %r50, 255; selp.u32 %r50, %r50, 255, %p2;
        and.b32 %r48, %r50, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r50, 5;
        setp.eq.u32 %p1, %r49, 0; @%p1 or.b32 %r43, %r43, %r48;
        setp.eq.u32 %p1, %r49, 1; @%p1 or.b32 %r44, %r44, %r48;
        setp.eq.u32 %p1, %r49, 2; @%p1 or.b32 %r45, %r45, %r48;
        setp.eq.u32 %p1, %r49, 3; @%p1 or.b32 %r46, %r46, %r48;
        setp.ge.u32 %p2, %r17, 10; setp.ne.u64 %p3, %rd_t9, 0xFFFFFFFFFFFFFFFF; and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p20;
        shr.u32 %r50, %r_m69, 24; and.b32 %r50, %r50, 255; selp.u32 %r50, %r50, 255, %p2;
        and.b32 %r48, %r50, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r50, 5;
        setp.eq.u32 %p1, %r49, 0; @%p1 or.b32 %r43, %r43, %r48;
        setp.eq.u32 %p1, %r49, 1; @%p1 or.b32 %r44, %r44, %r48;
        setp.eq.u32 %p1, %r49, 2; @%p1 or.b32 %r45, %r45, %r48;
        setp.eq.u32 %p1, %r49, 3; @%p1 or.b32 %r46, %r46, %r48;
NAN_FLAT_REDUX:

    redux.sync.or.b32 %r43, %r43, 0xffffffff;
    redux.sync.or.b32 %r44, %r44, 0xffffffff;
    redux.sync.or.b32 %r45, %r45, 0xffffffff;
    redux.sync.or.b32 %r46, %r46, 0xffffffff;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra NAN_FLAT_BAR;
        setp.ne.u32 %p2, %r43, 0; @%p2 atom.shared.or.b32 %r48, [s_mmask+0],  %r43;
        setp.ne.u32 %p2, %r44, 0; @%p2 atom.shared.or.b32 %r48, [s_mmask+4],  %r44;
        setp.ne.u32 %p2, %r45, 0; @%p2 atom.shared.or.b32 %r48, [s_mmask+8],  %r45;
        setp.ne.u32 %p2, %r46, 0; @%p2 atom.shared.or.b32 %r48, [s_mmask+12], %r46;
NAN_FLAT_BAR:
    bar.sync 0;
    setp.ge.u32 %p1, %r9, 4;
    @%p1 bra NEXT_TILE;
    setp.ge.u32 %p2, %r38, 1; setp.le.u32 %p3, %r38, 8;
    and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p_cont;
    sub.u32 %r46, %r38, 1; mad.lo.u32 %r46, %r46, 3072, 8704;
    selp.u32 %r47, %r46, 5120, %p2; // hbase = ovf_rbase ? ovf_rbase : 5120
    mov.u32 %r48, 1;              // abase
    shl.b32 %r50, %r9, 5;         // m_off = w * 32
    shl.b32 %r51, %r9, 2;
    mov.u32 %r52, s_mmask; add.u32 %r52, %r52, %r51; ld.shared.u32 %r49, [%r52];
    ld.param.u64 %rd16, [p_active_tiles];
    bra NAN_EMIT_LOOP;

NAN_PER_LAYER:
    // Per-Layer 128-mat Nanite classification (up to 6 layers) via 1-cycle redux.sync.or.b32!
    // Layer 0
    and.b32 %r48, %r40, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r40, 5;
    setp.eq.u32 %p1, %r49, 0; selp.u32 %r43, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 1; selp.u32 %r44, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 2; selp.u32 %r45, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 3; selp.u32 %r46, %r48, 0, %p1;
    redux.sync.or.b32 %r43, %r43, 0xffffffff; redux.sync.or.b32 %r44, %r44, 0xffffffff;
    redux.sync.or.b32 %r45, %r45, 0xffffffff; redux.sync.or.b32 %r46, %r46, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r43, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+0],  %r43;
    setp.ne.u32 %p2, %r44, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+4],  %r44;
    setp.ne.u32 %p2, %r45, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+8],  %r45;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+12], %r46;
    // Layer 1 (warp-wide fast skip when no pixel in this warp has a L1 hit!)
    setp.lt.u32 %p3, %r17, 2; @%p3 bra NAN_PL_BAR;
    setp.ne.u32 %p1, %r41, 255;
    vote.sync.any.pred %p2, %p1, 0xffffffff;
    @!%p2 bra NAN_PL_L2;
    and.b32 %r48, %r41, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r41, 5;
    setp.eq.u32 %p1, %r49, 0; selp.u32 %r43, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 1; selp.u32 %r44, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 2; selp.u32 %r45, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 3; selp.u32 %r46, %r48, 0, %p1;
    redux.sync.or.b32 %r43, %r43, 0xffffffff; redux.sync.or.b32 %r44, %r44, 0xffffffff;
    redux.sync.or.b32 %r45, %r45, 0xffffffff; redux.sync.or.b32 %r46, %r46, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r43, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+16], %r43;
    setp.ne.u32 %p2, %r44, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+20], %r44;
    setp.ne.u32 %p2, %r45, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+24], %r45;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+28], %r46;
NAN_PL_L2:
    setp.lt.u32 %p3, %r17, 3; @%p3 bra NAN_PL_BAR;
    setp.ne.u32 %p1, %r42, 255;
    vote.sync.any.pred %p2, %p1, 0xffffffff;
    @!%p2 bra NAN_PL_L3;
    and.b32 %r48, %r42, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r42, 5;
    setp.eq.u32 %p1, %r49, 0; selp.u32 %r43, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 1; selp.u32 %r44, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 2; selp.u32 %r45, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 3; selp.u32 %r46, %r48, 0, %p1;
    redux.sync.or.b32 %r43, %r43, 0xffffffff; redux.sync.or.b32 %r44, %r44, 0xffffffff;
    redux.sync.or.b32 %r45, %r45, 0xffffffff; redux.sync.or.b32 %r46, %r46, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r43, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+32], %r43;
    setp.ne.u32 %p2, %r44, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+36], %r44;
    setp.ne.u32 %p2, %r45, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+40], %r45;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+44], %r46;
NAN_PL_L3:
    setp.lt.u32 %p3, %r17, 4; @%p3 bra NAN_PL_BAR;
    setp.ne.u32 %p1, %r91, 255;
    vote.sync.any.pred %p2, %p1, 0xffffffff;
    @!%p2 bra NAN_PL_L4;
    and.b32 %r48, %r91, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r91, 5;
    setp.eq.u32 %p1, %r49, 0; selp.u32 %r43, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 1; selp.u32 %r44, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 2; selp.u32 %r45, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 3; selp.u32 %r46, %r48, 0, %p1;
    redux.sync.or.b32 %r43, %r43, 0xffffffff; redux.sync.or.b32 %r44, %r44, 0xffffffff;
    redux.sync.or.b32 %r45, %r45, 0xffffffff; redux.sync.or.b32 %r46, %r46, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r43, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+48], %r43;
    setp.ne.u32 %p2, %r44, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+52], %r44;
    setp.ne.u32 %p2, %r45, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+56], %r45;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+60], %r46;
NAN_PL_L4:
    setp.lt.u32 %p3, %r17, 5; @%p3 bra NAN_PL_BAR;
    setp.ne.u32 %p1, %r92, 255;
    vote.sync.any.pred %p2, %p1, 0xffffffff;
    @!%p2 bra NAN_PL_L5;
    and.b32 %r48, %r92, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r92, 5;
    setp.eq.u32 %p1, %r49, 0; selp.u32 %r43, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 1; selp.u32 %r44, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 2; selp.u32 %r45, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 3; selp.u32 %r46, %r48, 0, %p1;
    redux.sync.or.b32 %r43, %r43, 0xffffffff; redux.sync.or.b32 %r44, %r44, 0xffffffff;
    redux.sync.or.b32 %r45, %r45, 0xffffffff; redux.sync.or.b32 %r46, %r46, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r43, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+64], %r43;
    setp.ne.u32 %p2, %r44, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+68], %r44;
    setp.ne.u32 %p2, %r45, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+72], %r45;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+76], %r46;
NAN_PL_L5:
    setp.lt.u32 %p3, %r17, 6; @%p3 bra NAN_PL_BAR;
    setp.ne.u32 %p1, %r93, 255;
    vote.sync.any.pred %p2, %p1, 0xffffffff;
    @!%p2 bra NAN_PL_BAR;
    and.b32 %r48, %r93, 31; shl.b32 %r48, %r47, %r48; shr.u32 %r49, %r93, 5;
    setp.eq.u32 %p1, %r49, 0; selp.u32 %r43, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 1; selp.u32 %r44, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 2; selp.u32 %r45, %r48, 0, %p1;
    setp.eq.u32 %p1, %r49, 3; selp.u32 %r46, %r48, 0, %p1;
    redux.sync.or.b32 %r43, %r43, 0xffffffff; redux.sync.or.b32 %r44, %r44, 0xffffffff;
    redux.sync.or.b32 %r45, %r45, 0xffffffff; redux.sync.or.b32 %r46, %r46, 0xffffffff;
    setp.eq.u32 %p1, %r11, 0;
    setp.ne.u32 %p2, %r43, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+80], %r43;
    setp.ne.u32 %p2, %r44, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+84], %r44;
    setp.ne.u32 %p2, %r45, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+88], %r45;
    setp.ne.u32 %p2, %r46, 0; and.pred %p2, %p1, %p2; @%p2 atom.shared.or.b32 %r48, [s_mmask+92], %r46;

NAN_PL_BAR:
    bar.sync 0;
    shl.b32 %r46, %r17, 2;
    setp.ge.u32 %p1, %r9, %r46;
    @%p1 bra NEXT_TILE;
    // Threads 0..(sp_k*4-1) drain (lay, word) pairs in parallel!
    shr.u32 %r45, %r9, 2;         // lay
    and.b32 %r46, %r9, 3; shl.b32 %r50, %r46, 5; // m_off = w * 32
    setp.eq.u32 %p2, %r45, 0;
    sub.u32 %r46, %r45, 1; shl.b32 %r46, %r46, 9; add.u32 %r46, %r46, 6144;
    selp.u32 %r47, 5120, %r46, %p2;              // normal hbase
    setp.ge.u32 %p2, %r38, 1; setp.le.u32 %p3, %r38, 8;
    and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p_cont;
    sub.u32 %r46, %r38, 1; mad.lo.u32 %r46, %r46, 3072, 8704;
    shl.b32 %r48, %r45, 9; add.u32 %r46, %r46, %r48; // ovf_rbase + lay * 512
    selp.u32 %r47, %r46, %r47, %p2;              // hbase
    shl.b32 %r48, %r45, 7; add.u32 %r48, %r48, 1; // abase = 1 + lay * 128
    shl.b32 %r51, %r9, 2;
    mov.u32 %r52, s_mmask; add.u32 %r52, %r52, %r51; ld.shared.u32 %r49, [%r52];
    ld.param.u64 %rd16, [p_active_tiles];

NAN_EMIT_LOOP:
    setp.eq.u32 %p1, %r49, 0;
    @%p1 bra NEXT_TILE;
    brev.b32 %r52, %r49; clz.b32 %r53, %r52; // bit (0..31)
    sub.u32 %r52, %r49, 1; and.b32 %r49, %r49, %r52;
    add.u32 %r53, %r53, %r50;                // mid (0..127)
    shl.b32 %r54, %r53, 2; add.u32 %r54, %r47, %r54;
    mul.wide.u32 %rd14, %r54, 4; add.u64 %rd14, %rd8, %rd14;
    atom.global.add.u32 %r55, [%rd14], 1;    // slot
    add.u32 %r56, %r48, %r53;
    mad.lo.u32 %r56, %r56, %r14, %r55;
    mul.wide.u32 %rd14, %r56, 4; add.u64 %rd14, %rd16, %rd14;
    st.global.u32 [%rd14], %r19;
    bra NAN_EMIT_LOOP;

NEXT_TILE:
    @!%p11 bra EXIT;
    bar.sync 0;
    bra WS_LOOP;

EXIT:
    ret;
}
)PTX";

// ============================================================================
// C++ LIFECYCLE & DISPATCH HOOKS
// ============================================================================
namespace {
static bool compile_v17_module(SmDevice* dev, const char* name, const char* ptx, VkCuModuleNVX* out_mod) {
    return sm_hopper_compile_ptx_module(dev, name, ptx, out_mod);
}
} // namespace

bool sm_hopper_init_v17(SmDevice* dev) {
    auto& H = dev->hopper;
    if (!dev->fn.CreateCuModuleNVX || !dev->fn.CreateCuFunctionNVX || !dev->fn.CmdCuLaunchKernelNVX) return false;
    bool ok1 = false, ok2 = false, ok3 = false;
    if (compile_v17_module(dev, "fused_indprep_idxscan", kPtxFusedIndPrepIdxScan, &H.mod_fused_ip)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_fused_ip, "hopper_fused_indprep_idxscan"};
        ok1 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_fused_ip) == VK_SUCCESS);
        VkCuFunctionCreateInfoNVX fci1{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                       H.mod_fused_ip, "hopper_fused_indprep_idxscan_1cta"};
        dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci1, nullptr, &H.fn_fused_ip_1cta);
    }
    if (compile_v17_module(dev, "painter_subtile_fine", kPtxPainterSubtileFine, &H.mod_painter_sub)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_painter_sub, "hopper_painter_subtile_fine"};
        ok2 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_painter_sub) == VK_SUCCESS);
    }
    if (compile_v17_module(dev, "painter64_fine", kPtxPainter64Fine, &H.mod_painter64_fine)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_painter64_fine, "hopper_painter64_fine"};
        ok2 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_painter64_fine) == VK_SUCCESS) || ok2;
    }
    if (compile_v17_module(dev, "depth64_fine", kPtxDepth64Fine, &H.mod_depth64_fine)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_depth64_fine, "hopper_depth64_fine"};
        ok2 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_depth64_fine) == VK_SUCCESS) || ok2;
    }
    if (sm_hopper_compile_ptx_module(dev, "dpx_fine_sp", kPtxDpxFineSp, &H.mod_dpx_fine_sp)) {
        VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr,
                                      H.mod_dpx_fine_sp, "hopper_dpx_fine_sp"};
        ok3 = (dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, &H.fn_dpx_fine_sp) == VK_SUCCESS);
    }
    return ok1 || ok2 || ok3;
}

void sm_hopper_destroy_v17(SmDevice* dev) {
    auto& H = dev->hopper;
    auto dfn = [&](VkCuFunctionNVX& f) {
        if (f && dev->fn.DestroyCuFunctionNVX) { dev->fn.DestroyCuFunctionNVX(dev->real_dev, f, nullptr); f = VK_NULL_HANDLE; }
    };
    auto dmod = [&](VkCuModuleNVX& m) {
        if (m && dev->fn.DestroyCuModuleNVX) { dev->fn.DestroyCuModuleNVX(dev->real_dev, m, nullptr); m = VK_NULL_HANDLE; }
    };
    dfn(H.fn_fused_ip_1cta);
    dfn(H.fn_fused_ip);     dmod(H.mod_fused_ip);
    dfn(H.fn_painter_sub);  dmod(H.mod_painter_sub);
    dfn(H.fn_painter64_fine); dmod(H.mod_painter64_fine);
    dfn(H.fn_depth64_fine);   dmod(H.mod_depth64_fine);
    dfn(H.fn_dpx_fine_sp);  dmod(H.mod_dpx_fine_sp);
}

bool sm_hopper_try_fused_indprep_idxscan(SmCommandBuffer* scb,
                                         uint32_t meta_base,
                                         uint32_t K,
                                         uint32_t max_verts,
                                         uint32_t max_tris,
                                         uint32_t meta_idx,
                                         uint32_t num_ws_vs_runs,
                                         uint32_t nanite_topo_packed,
                                         uint32_t mode_flags,
                                         uint32_t slot_idx) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    auto& R = dev->rast;
    auto& S = R.slot(slot_idx);
    static const bool kNoFusedIp = (getenv("SMRAST_HOPPER_NO_FUSED_IP") != nullptr);
    uint64_t eff_sync_bda = S.sync_bda ? S.sync_bda : H.sync_bda;
    if (kNoFusedIp || !H.ready || !H.fn_fused_ip || eff_sync_bda == 0 || K == 0u || K > 2048u) return false;
    if (R.mega_meta_bda == 0 || R.mega_ind_bda_bda == 0 || R.vs_ubo_bda == 0 ||
        S.ind_disp_bda == 0 || S.tile_count_bda == 0) return false;
    if ((mode_flags & 1u) != 0u && R.mega_idx_bda == 0) return false;

    static const bool kNoIdxCache = (getenv("SMRAST_HOPPER_NO_IDX_CACHE") != nullptr);
    static const bool kLegacyFip  = (getenv("SMRAST_HOPPER_FIP_LEGACY") != nullptr);
    static const int kFip1CtaMaxKEnv = []() -> int {
        const char* s = getenv("SMRAST_HOPPER_FIP_1CTA_MAX");
        return (s && s[0]) ? std::clamp(atoi(s), 0, 2048) : -1;
    }();
    const uint32_t kFip1CtaMaxK = (kFip1CtaMaxKEnv >= 0) ? (uint32_t)kFip1CtaMaxKEnv : ((H.cc_major >= 10u) ? 64u : 0u);
    static const uint32_t kFipDrawsPerCta = []() -> uint32_t {
        const char* s = getenv("SMRAST_HOPPER_FIP_DPC");
        return (s && s[0]) ? (uint32_t)std::clamp(atoi(s), 1, 128) : 8u;
    }();
    const bool use_1cta = (!kLegacyFip && H.fn_fused_ip_1cta != VK_NULL_HANDLE && K <= kFip1CtaMaxK);
    // Multi-CTA fused_ip uses a spin-wait PHASE2_BARRIER tuned for sm_90a; on cc >= 10 fall back to parallel GLSL for K > 64.
    if (!use_1cta && H.cc_major >= 10u && !getenv("SMRAST_HOPPER_FIP_MULTI")) return false;
    uint32_t max_ctas = std::max(1u, H.sm_count); // 1 CTA/SM single-wave -> 3-4x less PHASE2_BARRIER contention!
    uint32_t num_ctas = use_1cta ? 1u : std::clamp<uint32_t>((K + kFipDrawsPerCta - 1u) / kFipDrawsPerCta, 1u, max_ctas);
    uint64_t mega_idx_bda = ((mode_flags & 1u) != 0u) ? R.mega_idx_bda : 0ULL;
    uint64_t idx_cache_bda = (!kNoIdxCache && R.idx_cache_bda != 0ULL) ? R.idx_cache_bda : 0ULL;
    uint64_t idx_snap_bda  = (!kNoIdxCache && R.idx_snap_bda  != 0ULL) ? R.idx_snap_bda  : 0ULL;

    const void* params[] = {
        &R.mega_meta_bda, &mega_idx_bda, &R.mega_ind_bda_bda, &R.vs_ubo_bda,
        &S.ind_disp_bda, &S.tile_count_bda, &eff_sync_bda, &idx_cache_bda, &idx_snap_bda,
        &meta_base, &K, &num_ctas, &max_verts, &max_tris, &meta_idx,
        &num_ws_vs_runs, &nanite_topo_packed, &mode_flags
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, use_1cta ? H.fn_fused_ip_1cta : H.fn_fused_ip,
                         num_ctas, 1, 1, 256, 1, 1, 0, 18, params, 0, nullptr};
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
                                        uint32_t meta_idx,
                                        uint64_t sync_bda) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    static const bool kNoSubPainter = (getenv("SMRAST_HOPPER_NO_SUB_PAINTER") != nullptr);
    uint64_t eff_sync_bda = sync_bda ? sync_bda : H.sync_bda;
    if (kNoSubPainter || !H.ready || !H.fn_painter_sub || eff_sync_bda == 0) return false;
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    uint32_t num_tiles = tx * ty;
    if (num_tiles == 0u || num_tiles > 64u) return false; // sync[64..127] holds up to 64 tiles (e.g. 64x64=16 tiles, 128x128=64 tiles!)
    if ((flags & 65536u) != 0u) return false; // not small_tri_direct
    if ((flags2 & (2u | 2048u | 4096u | 65536u)) != 0u) return false; // not blend_order / fused_dep / nanite_cls
    if ((flags2 >> 16u) != 0u) return false; // not peel_out_hdr
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 || vis_bda == 0) return false;
    if ((flags & (8u | 262144u)) != 0u && depth_bda == 0) return false;

    uint32_t grid_ctas = num_tiles * 16u; // 16x 4x4 warp-only split-warp sub-tile CTAs per 16x16 tile -> 256 CTAs on 64x64!
    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda, &eff_sync_bda,
        &W, &H_px, &tx, &max_tris_per_tile, &flags, &ty, &min_db, &max_db, &meta_idx
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_painter_sub,
                         grid_ctas, 1, 1, 32, 1, 1, 0, 15, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.painter_subtile_fine.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_painter64_fine(SmCommandBuffer* scb,
                                  uint64_t tris_bda,
                                  uint64_t tile_counts_bda,
                                  uint64_t tile_bins_bda,
                                  uint64_t vis_bda,
                                  uint64_t depth_bda,
                                  uint32_t tri_count,
                                  uint32_t W, uint32_t H_px,
                                  uint32_t tx, uint32_t ty,
                                  uint32_t flags,
                                  float min_db, float max_db,
                                  uint32_t meta_idx) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (!H.ready || !H.fn_painter64_fine || tri_count == 0u || tri_count > 65536u) return false;
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    if (W == 0u || H_px == 0u || W > 64u || H_px > 64u || tx == 0u || ty == 0u || tx > 4u || ty > 4u) return false;
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 || vis_bda == 0) return false;
    if ((flags & (8u | 262144u)) != 0u && depth_bda == 0) return false;
    uint32_t grid_ctas = (tx * 4u) * (ty * 4u); // 256 CTAs x 128 threads (13.1 warps/SM) on 64x64!
    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda,
        &tri_count, &W, &H_px, &tx, &ty, &flags, &min_db, &max_db, &meta_idx
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_painter64_fine,
                         grid_ctas, 1, 1, 128, 1, 1, 0, 14, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    return true;
}

bool sm_hopper_try_depth64_fine(SmCommandBuffer* scb,
                                uint64_t tris_bda,
                                uint64_t tile_counts_bda,
                                uint64_t tile_bins_bda,
                                uint64_t vis_bda,
                                uint64_t depth_bda,
                                uint32_t tri_count,
                                uint32_t W, uint32_t H_px,
                                uint32_t tx, uint32_t ty,
                                uint32_t flags,
                                float min_db, float max_db,
                                uint32_t meta_idx) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    static const bool kNoDepth64 = (getenv("SMRAST_HOPPER_NO_DEPTH64") != nullptr);
    if (kNoDepth64 || !H.ready || !H.fn_depth64_fine || tri_count == 0u || tri_count > 65536u) return false;
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    if (W == 0u || H_px == 0u || W > 64u || H_px > 64u || tx == 0u || ty == 0u || tx > 4u || ty > 4u) return false;
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 || vis_bda == 0 || depth_bda == 0) return false;
    uint32_t dop = (flags >> 4u) & 7u;
    if (dop != 1u && dop != 3u && dop != 4u && dop != 6u) return false;
    uint32_t grid_ctas = (tx * 2u) * (ty * 2u); // 64 CTAs x 64 threads (100% active pixels, 82% of H20's 78 SMs!)
    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda,
        &tri_count, &W, &H_px, &tx, &ty, &flags, &min_db, &max_db, &meta_idx
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_depth64_fine,
                         grid_ctas, 1, 1, 64, 1, 1, 0, 14, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    return true;
}

bool sm_hopper_try_fine_sp(SmCommandBuffer* scb,
                           uint64_t tris_bda,
                           uint64_t tile_counts_bda,
                           uint64_t tile_bins_bda,
                           uint64_t vis_bda,
                           uint64_t depth_bda,
                           uint64_t active_tiles_bda,
                           uint64_t tile_hiz_bda,
                           uint64_t disp_cmds_bda,
                           uint32_t W, uint32_t H_px,
                           uint32_t tx, uint32_t ty,
                           uint32_t max_tris_per_tile,
                           uint32_t flags,
                           uint32_t flags2,
                           float min_db, float max_db,
                           uint32_t meta_idx,
                           uint32_t launch_wgs,
                           uint32_t active_base,
                           uint32_t in_hdr_idx) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    static const bool kNoFineSp = (getenv("SMRAST_HOPPER_NO_FINE_SP") != nullptr);
    // Opt 20.1a: Keep Hopper sm_90a DPX fine_sp active on sp_cont_round (r=1..4) — >2x faster than GLSL on real foliage overflow tiles
    // and exits in ~2us when n_active==0! Opt-out via SMRAST_HOPPER_NO_FINE_SP_CONT=1.
    static const bool kNoFineSpCont = (getenv("SMRAST_HOPPER_NO_FINE_SP_CONT") != nullptr);
    if (kNoFineSp || !H.ready || !H.fn_dpx_fine_sp || !H.use_dpx_fine) return false;
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    if ((flags & 65536u) != 0u) return false;       // not small_tri_direct
    if ((flags2 & (1u | 2u | 2048u | 4096u)) != 0u) return false; // not late_z, blend_order, fused_dep
    if ((flags2 & 0x00080000u) != 0u && kNoFineSpCont) return false;
    if ((flags & 8u) == 0u) return false;           // requires dtest
    uint32_t dop  = (flags >> 4u) & 7u;
    if (dop != 1u && dop != 2u && dop != 3u && dop != 4u && dop != 6u) return false;
    uint32_t sp_k = ((flags2 >> 13u) & 7u) | (((flags2 >> 28u) & 1u) << 3u);
    if (sp_k < 1u || sp_k > 10u) return false;
    if (sp_k > 6u && (flags2 & 131072u) != 0u) return false; // per_layer_nanite supports <= 6 layers
    bool direct_2d = (flags & 32768u) != 0u;
    bool pers_ws   = (flags2 & 4u) != 0u;
    if (!pers_ws && !direct_2d) return false;       // indirect non-persistent uses Vulkan fallback
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 ||
        vis_bda == 0 || depth_bda == 0 || active_tiles_bda == 0 || disp_cmds_bda == 0) return false;
    if ((flags & 8192u) != 0u && tile_hiz_bda == 0) return false;
    if (tx == 0u || ty == 0u) return false;

    uint32_t gx = direct_2d ? tx : 1u;
    uint32_t gy = direct_2d ? ty : 1u;
    if (pers_ws) {
        // Higher SM occupancy (up to 4 CTAs/SM = 312 CTAs on headless H20) hides HBM3 tris[] latency;
        // on Blackwell desktop (cc >= 10) keep preemption-friendly launch_wgs unless overridden!
        static const int kFineMultEnv = []() -> int {
            const char* s = getenv("SMRAST_HOPPER_FINE_CTA_MULT");
            return (s && s[0]) ? std::clamp(atoi(s), 0, 8) : -1;
        }();
        static const int kOvfMultEnv = []() -> int {
            const char* s = getenv("SMRAST_HOPPER_OVF_CTA_MULT");
            return (s && s[0]) ? std::clamp(atoi(s), 1, 8) : 1;
        }();
        const bool is_ovf_cont = (flags2 & 0x00080000u) != 0u;
        uint32_t mult = (kFineMultEnv >= 0) ? (uint32_t)kFineMultEnv : ((H.cc_major == 9u) ? 4u : 0u);
        uint32_t cap = is_ovf_cont
            ? std::max(1u, H.sm_count * (uint32_t)kOvfMultEnv)
            : ((mult > 0u) ? std::max(launch_wgs, H.sm_count * mult) : std::max(1u, launch_wgs));
        gx = std::min<uint32_t>(cap, std::max<uint32_t>(1u, tx * ty));
        gy = 1u;
    }
    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda,
        &active_tiles_bda, &tile_hiz_bda, &disp_cmds_bda,
        &W, &H_px, &tx, &max_tris_per_tile, &flags, &ty, &min_db, &max_db, &flags2, &meta_idx,
        &active_base, &in_hdr_idx
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_dpx_fine_sp,
                         gx, gy, 1, 256, 1, 1, 0, 20, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.dpx_fine_sp.fetch_add(1, std::memory_order_relaxed);
    return true;
}
