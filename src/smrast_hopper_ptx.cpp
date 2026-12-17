// smrast_hopper_ptx.cpp — Native NVIDIA Hopper (sm_90a / H20 / H100 / H200) CUDA/PTX 8.2 Backend
//
// Features:
//   1. Inline VK_NVX_binary_import PTX 8.2 execution inside Vulkan VkCommandBuffers (raw 64-bit BDA pointers)
//   2. Hopper TMA Async Bulk Clear (cp.async.bulk.global.shared::cta.bulk_group) & Double-Buffered TMA Copy
//   3. Hopper Hardware Warp-Reduction Hi-Z (redux.sync.min/max.u32 over monotonic IEEE-754 depth bits)
//   4. Hopper DPX 3-way Min/Max (vmin.s32.s32.s32.min / vmax.s32.s32.s32.max) + Read-Only Cache (ld.global.nc)
//   5. Persistent Work-Stealing Depth-Only & Fine Rasterizer (+ Fused Depth + Redux Hi-Z)
//   6. Single-Launch Co-Resident Persistent Uber-Kernel (Bin + Sense-Reversing Grid Barrier + Fine + Depth + HiZ)
//   7. Native CUDA Driver API (libcuda.so.1 cuLaunchKernelEx) 4-SM Thread Block Cluster + TMA + DSMEM Engine

#include "smrast_internal.h"
#include "smrast_hopper_ptx.h"
#include "smrast_icd_internal.h"
#include "smrast/common/cache_key.h"
#include <thread>
#include <vector>
#include <spawn.h>
#include <unistd.h>
extern char** environ;
#include <sys/wait.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <dlfcn.h>

// ============================================================================
// 1. HOPPER PTX 8.2 (sm_90a) KERNEL LIBRARY
// ============================================================================

// --- Module A: Hopper TMA Async Bulk Clear (u32 / u64 / 16B) & Double-Buffered TMA Bulk Copy ---
static const char* kPtxTmaClearAndCopy = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

// TMA Bulk Fill: 32-bit pattern (depth, stencil, 4B color, tile_counts)
// Grid: up to 156 CTAs x 128 threads; each CTA fills a 4096B SMEM tile once and blasts it via TMA bulk store!
.visible .entry hopper_tma_clear_u32(
    .param .u64 dst_ptr,
    .param .u64 total_bytes,
    .param .u32 pattern
)
.reqntid 128, 1, 1
{
    .shared .align 128 .b8 smem[4096];
    .reg .u64 %rd<10>;
    .reg .u32 %r<14>;
    .reg .pred %p<6>;

    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [total_bytes];
    ld.param.u32 %r1,  [pattern];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %nctaid.x;

    // Populate 4096B SMEM pattern (128 threads x 32B = 4096B via two v4.u32 stores)
    mov.u32 %r5, smem;
    shl.b32 %r6, %r2, 5;          // tid * 32
    add.u32 %r7, %r5, %r6;
    st.shared.v4.u32 [%r7],    {%r1, %r1, %r1, %r1};
    st.shared.v4.u32 [%r7+16], {%r1, %r1, %r1, %r1};
    fence.proxy.async.shared::cta;
    bar.sync 0;

    // Only thread 0 issues hardware TMA async bulk stores (zero register/ALU contention!)
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra DONE;

    // Compute aligned 16B bulk byte count
    and.b64 %rd3, %rd2, -16;      // bulk_bytes = total_bytes & ~15ULL
    cvt.u64.u32 %rd4, %r3;
    shl.b64 %rd4, %rd4, 12;       // off = ctaid * 4096
    cvt.u64.u32 %rd5, %r4;
    shl.b64 %rd5, %rd5, 12;       // stride = nctaid * 4096

TMA_LOOP:
    setp.ge.u64 %p2, %rd4, %rd3;
    @%p2 bra TMA_WAIT;
    sub.u64 %rd6, %rd3, %rd4;     // rem = bulk_bytes - off
    min.u64 %rd7, %rd6, 4096;     // chunk = min(rem, 4096) (always 16B-aligned)
    cvt.u32.u64 %r8, %rd7;
    add.u64 %rd8, %rd1, %rd4;
    cp.async.bulk.global.shared::cta.bulk_group [%rd8], [%r5], %r8;
    add.u64 %rd4, %rd4, %rd5;
    bra TMA_LOOP;

TMA_WAIT:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group 0;

    // CTA 0 handles optional 4B/8B/12B tail beyond 16B alignment
    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra DONE;
TAIL_LOOP:
    setp.ge.u64 %p4, %rd3, %rd2;
    @%p4 bra DONE;
    add.u64 %rd9, %rd1, %rd3;
    st.global.u32 [%rd9], %r1;
    add.u64 %rd3, %rd3, 4;
    bra TAIL_LOOP;

DONE:
    ret;
}

// TMA Bulk Fill: 64-bit pattern (vis_px = 0xFFFFFFFFFFFFFFFF, tile_hiz = {d, d}, 8B color)
.visible .entry hopper_tma_clear_u64(
    .param .u64 dst_ptr,
    .param .u64 total_bytes,
    .param .u32 pat_lo,
    .param .u32 pat_hi
)
.reqntid 128, 1, 1
{
    .shared .align 128 .b8 smem[4096];
    .reg .u64 %rd<10>;
    .reg .u32 %r<14>;
    .reg .pred %p<6>;

    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [total_bytes];
    ld.param.u32 %r1,  [pat_lo];
    ld.param.u32 %r9,  [pat_hi];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %nctaid.x;

    mov.u32 %r5, smem;
    shl.b32 %r6, %r2, 5;
    add.u32 %r7, %r5, %r6;
    st.shared.v4.u32 [%r7],    {%r1, %r9, %r1, %r9};
    st.shared.v4.u32 [%r7+16], {%r1, %r9, %r1, %r9};
    fence.proxy.async.shared::cta;
    bar.sync 0;

    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra DONE;

    and.b64 %rd3, %rd2, -16;
    cvt.u64.u32 %rd4, %r3;
    shl.b64 %rd4, %rd4, 12;
    cvt.u64.u32 %rd5, %r4;
    shl.b64 %rd5, %rd5, 12;

TMA_LOOP:
    setp.ge.u64 %p2, %rd4, %rd3;
    @%p2 bra TMA_WAIT;
    sub.u64 %rd6, %rd3, %rd4;
    min.u64 %rd7, %rd6, 4096;
    cvt.u32.u64 %r8, %rd7;
    add.u64 %rd8, %rd1, %rd4;
    cp.async.bulk.global.shared::cta.bulk_group [%rd8], [%r5], %r8;
    add.u64 %rd4, %rd4, %rd5;
    bra TMA_LOOP;

TMA_WAIT:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group 0;

    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra DONE;
    setp.ge.u64 %p4, %rd3, %rd2;
    @%p4 bra DONE;
    add.u64 %rd9, %rd1, %rd3;
    st.global.v2.u32 [%rd9], {%r1, %r9};

DONE:
    ret;
}

// TMA Bulk Fill: 128-bit pattern (16B RGBA32F / RGBA32UI HDR color)
.visible .entry hopper_tma_clear_16b(
    .param .u64 dst_ptr,
    .param .u64 total_bytes,
    .param .u32 p0,
    .param .u32 p1,
    .param .u32 p2,
    .param .u32 p3
)
.reqntid 128, 1, 1
{
    .shared .align 128 .b8 smem[4096];
    .reg .u64 %rd<10>;
    .reg .u32 %r<16>;
    .reg .pred %p<5>;

    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [total_bytes];
    ld.param.u32 %r1,  [p0];
    ld.param.u32 %r9,  [p1];
    ld.param.u32 %r10, [p2];
    ld.param.u32 %r11, [p3];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %nctaid.x;

    mov.u32 %r5, smem;
    shl.b32 %r6, %r2, 5;
    add.u32 %r7, %r5, %r6;
    st.shared.v4.u32 [%r7],    {%r1, %r9, %r10, %r11};
    st.shared.v4.u32 [%r7+16], {%r1, %r9, %r10, %r11};
    fence.proxy.async.shared::cta;
    bar.sync 0;

    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra DONE;

    and.b64 %rd3, %rd2, -16;
    cvt.u64.u32 %rd4, %r3;
    shl.b64 %rd4, %rd4, 12;
    cvt.u64.u32 %rd5, %r4;
    shl.b64 %rd5, %rd5, 12;

TMA_LOOP:
    setp.ge.u64 %p2, %rd4, %rd3;
    @%p2 bra TMA_WAIT;
    sub.u64 %rd6, %rd3, %rd4;
    min.u64 %rd7, %rd6, 4096;
    cvt.u32.u64 %r8, %rd7;
    add.u64 %rd8, %rd1, %rd4;
    cp.async.bulk.global.shared::cta.bulk_group [%rd8], [%r5], %r8;
    add.u64 %rd4, %rd4, %rd5;
    bra TMA_LOOP;

TMA_WAIT:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group 0;

DONE:
    ret;
}

// Hopper TMA Async Bulk Buffer Copy (Global -> SMEM via mbarrier -> Global via bulk_group)
// Requires 16B-aligned src_ptr, dst_ptr, total_bytes.

// Opt 29.1: 256-thread vectorized BDA compute buffer copy (works on ALL BDA memory: DEVICE_LOCAL & HOST_VISIBLE,
// ANY size & ANY alignment; stays 100% L2-hot on Hopper Compute Engine with ZERO GR<->CE copy-engine handoffs!)
.visible .entry hopper_bda_copy_buf(
    .param .u64 src_ptr,
    .param .u64 dst_ptr,
    .param .u64 total_bytes
)
.reqntid 256, 1, 1
{
    .reg .u64 %rd<12>;
    .reg .u32 %r<16>;
    .reg .pred %p<6>;

    ld.param.u64 %rd1, [src_ptr];
    ld.param.u64 %rd2, [dst_ptr];
    ld.param.u64 %rd3, [total_bytes];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    mov.u32 %r5, %nctaid.x;
    mul.lo.u32 %r6, %r5, %r2;

    or.b64 %rd4, %rd1, %rd2;
    or.b64 %rd4, %rd4, %rd3;
    and.b64 %rd5, %rd4, 15;
    setp.ne.u64 %p1, %rd5, 0;
    @%p1 bra BDA_CHK_4B;
        cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 4;
        cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 4;
BDA_LP_16B:
        setp.ge.u64 %p2, %rd6, %rd3; @%p2 bra BDA_DONE;
        add.u64 %rd8, %rd1, %rd6;
        add.u64 %rd9, %rd2, %rd6;
        ld.global.v4.u32 {%r8, %r9, %r10, %r11}, [%rd8];
        st.global.v4.u32 [%rd9], {%r8, %r9, %r10, %r11};
        add.u64 %rd6, %rd6, %rd7;
        bra BDA_LP_16B;

BDA_CHK_4B:
    and.b64 %rd5, %rd4, 3;
    setp.ne.u64 %p1, %rd5, 0;
    @%p1 bra BDA_DO_1B;
        cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;
        cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 2;
BDA_LP_4B:
        setp.ge.u64 %p2, %rd6, %rd3; @%p2 bra BDA_DONE;
        add.u64 %rd8, %rd1, %rd6;
        add.u64 %rd9, %rd2, %rd6;
        ld.global.u32 %r8, [%rd8];
        st.global.u32 [%rd9], %r8;
        add.u64 %rd6, %rd6, %rd7;
        bra BDA_LP_4B;

BDA_DO_1B:
    cvt.u64.u32 %rd6, %r4;
    cvt.u64.u32 %rd7, %r6;
BDA_LP_1B:
    setp.ge.u64 %p2, %rd6, %rd3; @%p2 bra BDA_DONE;
    add.u64 %rd8, %rd1, %rd6;
    add.u64 %rd9, %rd2, %rd6;
    ld.global.u8 %r8, [%rd8];
    st.global.u8 [%rd9], %r8;
    add.u64 %rd6, %rd6, %rd7;
    bra BDA_LP_1B;

BDA_DONE:
    ret;
}

// Batched 1-warp-per-region BDA scatter copy (reads VkBufferCopy[count]: {srcOffset, dstOffset, size} = 24 B).
// Bit-exact for any alignment and memory type (DEVICE_LOCAL or HOST_VISIBLE); assumes disjoint destination ranges.
.visible .entry hopper_bda_copy_batch(
    .param .u64 src_base,
    .param .u64 dst_base,
    .param .u64 desc_ptr,
    .param .u32 reg_count
)
.reqntid 256, 1, 1
{
    .reg .u64 %rd<12>;
    .reg .u32 %r<16>;
    .reg .pred %p<6>;

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, %ctaid.x;
    mad.lo.u32 %r5, %r4, 8, %r2;
    ld.param.u32 %r6, [reg_count];
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra BB_DONE;

    ld.param.u64 %rd1, [src_base];
    ld.param.u64 %rd2, [dst_base];
    ld.param.u64 %rd3, [desc_ptr];
    mul.wide.u32 %rd4, %r5, 24;
    add.u64 %rd3, %rd3, %rd4;
    ld.global.u64 %rd5, [%rd3];
    ld.global.u64 %rd6, [%rd3+8];
    ld.global.u64 %rd7, [%rd3+16];
    setp.eq.u64 %p1, %rd7, 0;
    @%p1 bra BB_DONE;
    add.u64 %rd1, %rd1, %rd5;
    add.u64 %rd2, %rd2, %rd6;

    or.b64 %rd4, %rd1, %rd2;
    or.b64 %rd4, %rd4, %rd7;
    and.b64 %rd5, %rd4, 15;
    setp.ne.u64 %p1, %rd5, 0;
    @%p1 bra BB_CHK_4B;
        cvt.u64.u32 %rd6, %r3; shl.b64 %rd6, %rd6, 4;
BB_LP_16B:
        setp.ge.u64 %p2, %rd6, %rd7; @%p2 bra BB_DONE;
        add.u64 %rd8, %rd1, %rd6;
        add.u64 %rd9, %rd2, %rd6;
        ld.global.v4.u32 {%r8, %r9, %r10, %r11}, [%rd8];
        st.global.v4.u32 [%rd9], {%r8, %r9, %r10, %r11};
        add.u64 %rd6, %rd6, 512;
        bra BB_LP_16B;

BB_CHK_4B:
    and.b64 %rd5, %rd4, 3;
    setp.ne.u64 %p1, %rd5, 0;
    @%p1 bra BB_DO_1B;
        cvt.u64.u32 %rd6, %r3; shl.b64 %rd6, %rd6, 2;
BB_LP_4B:
        setp.ge.u64 %p2, %rd6, %rd7; @%p2 bra BB_DONE;
        add.u64 %rd8, %rd1, %rd6;
        add.u64 %rd9, %rd2, %rd6;
        ld.global.u32 %r8, [%rd8];
        st.global.u32 [%rd9], %r8;
        add.u64 %rd6, %rd6, 128;
        bra BB_LP_4B;

BB_DO_1B:
    cvt.u64.u32 %rd6, %r3;
BB_LP_1B:
    setp.ge.u64 %p2, %rd6, %rd7; @%p2 bra BB_DONE;
    add.u64 %rd8, %rd1, %rd6;
    add.u64 %rd9, %rd2, %rd6;
    ld.global.u8 %r8, [%rd8];
    st.global.u8 [%rd9], %r8;
    add.u64 %rd6, %rd6, 32;
    bra BB_LP_1B;

BB_DONE:
    ret;
}
)PTX";

// --- Module B: Hopper Hardware Warp-Reduction Hi-Z Updater (+ Optional VisBuf Clear) ---
// Uses Hopper `redux.sync.min.u32` & `redux.sync.max.u32` (1 hardware cycle per warp!) over
// IEEE-754 non-negative depth bits, plus persistent work-stealing!
static const char* kPtxHizRedux = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_tma_hiz_redux(
    .param .u64 active_tiles_ptr,
    .param .u64 depth_ptr,
    .param .u64 hiz_ptr,
    .param .u64 disp_cmds_ptr,
    .param .u64 vis_ptr,
    .param .u32 width,
    .param .u32 height,
    .param .u32 tiles_x,
    .param .u32 direct_2d_flags,
    .param .u32 tiles_y,
    .param .u32 ws_cursor
)
.reqntid 256, 1, 1
{
    .shared .align 16 .u32 s_wmin[8];
    .shared .align 16 .u32 s_wmax[8];
    .shared .align 4  .u32 s_work_idx;

    .reg .u64 %rd<16>;
    .reg .u32 %r<40>;
    .reg .f32 %f<4>;
    .reg .pred %p<12>;

    ld.param.u64 %rd1, [active_tiles_ptr];
    ld.param.u64 %rd2, [depth_ptr];
    ld.param.u64 %rd3, [hiz_ptr];
    ld.param.u64 %rd4, [disp_cmds_ptr];
    ld.param.u64 %rd5, [vis_ptr];
    ld.param.u32 %r1,  [width];
    ld.param.u32 %r2,  [height];
    ld.param.u32 %r3,  [tiles_x];
    ld.param.u32 %r4,  [direct_2d_flags];
    ld.param.u32 %r5,  [tiles_y];
    ld.param.u32 %r6,  [ws_cursor];

    mov.u32 %r7, %tid.x;          // local_tid 0..255
    and.b32 %r8, %r7, 15;         // lx = tid & 15
    shr.u32 %r9, %r7, 4;          // ly = tid >> 4
    shr.u32 %r10, %r7, 5;         // warp_id = tid >> 5 (0..7)
    and.b32 %r11, %r7, 31;        // lane_id = tid & 31

    // clr_layers = (flags >> 3) & 15; if (0 && (flags & 2)) clr_layers = 1
    shr.u32 %r12, %r4, 3;
    and.b32 %r12, %r12, 15;
    and.b32 %r13, %r4, 2;
    setp.eq.u32 %p1, %r12, 0;
    setp.ne.u32 %p2, %r13, 0;
    and.pred %p1, %p1, %p2;
    selp.u32 %r12, 1, %r12, %p1;

    and.b32 %r14, %r4, 1;         // is_d2d
    and.b32 %r15, %r4, 4;         // skip_hiz
    mul.lo.u32 %r16, %r3, %r5;    // max_tiles = tiles_x * tiles_y
    mul.lo.u32 %r17, %r1, %r2;    // lstride = width * height

    // Determine n_active for persistent loop or single tile
    setp.eq.u32 %p3, %r6, 0;
    @%p3 bra SINGLE_TILE;

    // Persistent work-stealing setup
    setp.ne.u32 %p4, %r14, 0;
    @%p4 mov.u32 %r18, %r16;
    @%p4 bra _PB_1;

        ld.global.u32 %r19, [%rd4+32]; // disp_cmds[8]
        min.u32 %r18, %r19, %r16;
    
_PB_1:
    setp.eq.u32 %p5, %r18, 0;
    @%p5 bra EXIT;

    // ws_ptr = disp_cmds_ptr + ws_cursor * 4
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd6, %rd4, %rd6;

WS_LOOP:
    setp.eq.u32 %p6, %r7, 0;
    @!%p6 bra _PB_2;

        atom.global.add.u32 %r20, [%rd6], 1;
        st.shared.u32 [s_work_idx], %r20;
    
_PB_2:
    bar.sync 0;
    ld.shared.u32 %r21, [s_work_idx];
    setp.ge.u32 %p7, %r21, %r18;
    @%p7 bra EXIT;

    setp.ne.u32 %p4, %r14, 0;
    @%p4 mov.u32 %r22, %r21;
    @%p4 bra _PB_3;

        mul.wide.u32 %rd7, %r21, 4;
        add.u64 %rd7, %rd1, %rd7;
        ld.global.nc.u32 %r22, [%rd7];
    
_PB_3:
    setp.ge.u32 %p7, %r22, %r16;
    @%p7 bra WS_NEXT;
    bra DO_TILE;

SINGLE_TILE:
    setp.ne.u32 %p4, %r14, 0;
    @%p4 bra _PB_4;

        mov.u32 %r21, %ctaid.x;
        mul.wide.u32 %rd7, %r21, 4;
        add.u64 %rd7, %rd1, %rd7;
        ld.global.nc.u32 %r22, [%rd7];
    
_PB_4:
    @!%p4 bra _PB_5;

        mov.u32 %r23, %ctaid.x;
        mov.u32 %r24, %ctaid.y;
        mad.lo.u32 %r22, %r24, %r3, %r23;
    
_PB_5:
    setp.ge.u32 %p7, %r22, %r16;
    @%p7 bra EXIT;

DO_TILE:
    // tile_id = %r22 -> tx = tile_id % tiles_x, ty = tile_id / tiles_x
    div.u32 %r24, %r22, %r3;      // ty
    rem.u32 %r23, %r22, %r3;      // tx
    shl.b32 %r25, %r23, 4;
    add.u32 %r25, %r25, %r8;      // px = tx*16 + lx
    shl.b32 %r26, %r24, 4;
    add.u32 %r26, %r26, %r9;      // py = ty*16 + ly

    setp.lt.u32 %p8, %r25, %r1;
    setp.lt.u32 %p9, %r26, %r2;
    and.pred %p8, %p8, %p9;       // in_b
    mad.lo.u32 %r27, %r26, %r1, %r25; // pidx

    // Optional inline VisBuf clear (clr_layers > 0)
    setp.eq.u32 %p10, %r12, 0;
    @%p10 bra AFTER_VIS_CLR;
    @!%p8 bra AFTER_VIS_CLR;
    mov.u32 %r28, 0;
    mov.u64 %rd10, 0xFFFFFFFFFFFFFFFF;
VIS_CLR_LOOP:
    setp.ge.u32 %p11, %r28, %r12;
    @%p11 bra AFTER_VIS_CLR;
    mad.lo.u32 %r29, %r28, %r17, %r27;
    mul.wide.u32 %rd8, %r29, 8;
    add.u64 %rd8, %rd5, %rd8;
    st.global.u64 [%rd8], %rd10;
    add.u32 %r28, %r28, 1;
    bra VIS_CLR_LOOP;

AFTER_VIS_CLR:
    setp.ne.u32 %p10, %r15, 0;    // skip_hiz
    @%p10 bra TILE_DONE;

    // Load depth as non-negative IEEE-754 float -> monotonic u32 bit order!
    mov.u32 %r30, 0x7F7FFFFF;     // identity for min (FLT_MAX)
    mov.u32 %r31, 0;              // identity for max (+0.0f)
    @!%p8 bra _PB_6;

        mul.wide.u32 %rd9, %r27, 4;
        add.u64 %rd9, %rd2, %rd9;
        ld.global.nc.f32 %f1, [%rd9];
        max.f32 %f1, %f1, 0f00000000; // clamp -0.0 / negative to +0.0f
        mov.b32 %r30, %f1;
        mov.b32 %r31, %f1;
    
_PB_6:

    // Hopper Hardware Warp Reduction: 1 cycle each!
    redux.sync.min.u32 %r32, %r30, 0xffffffff;
    redux.sync.max.u32 %r33, %r31, 0xffffffff;

    setp.eq.u32 %p11, %r11, 0;    // lane_id == 0
    @!%p11 bra _PB_7;

        shl.b32 %r34, %r10, 2;
        mov.u32 %r35, s_wmin;
        add.u32 %r35, %r35, %r34;
        st.shared.u32 [%r35], %r32;
        mov.u32 %r35, s_wmax;
        add.u32 %r35, %r35, %r34;
        st.shared.u32 [%r35], %r33;
    
_PB_7:
    bar.sync 0;

    // Warp 0 lanes 0..7 do final 2nd-level hardware redux.sync across the 8 warps!
    setp.lt.u32 %p11, %r7, 8;
    @!%p11 bra _PB_8;

        shl.b32 %r34, %r7, 2;
        mov.u32 %r35, s_wmin;
        add.u32 %r35, %r35, %r34;
        ld.shared.u32 %r36, [%r35];
        mov.u32 %r35, s_wmax;
        add.u32 %r35, %r35, %r34;
        ld.shared.u32 %r37, [%r35];
        redux.sync.min.u32 %r38, %r36, 0x000000ff;
        redux.sync.max.u32 %r39, %r37, 0x000000ff;
        setp.eq.u32 %p10, %r7, 0;
        @!%p10 bra _PB_9;

            mul.wide.u32 %rd11, %r22, 8;
            add.u64 %rd11, %rd3, %rd11;
            st.global.v2.u32 [%rd11], {%r38, %r39};
        
_PB_9:
    
_PB_8:

TILE_DONE:
    setp.eq.u32 %p3, %r6, 0;
    @%p3 bra EXIT;
WS_NEXT:
    bar.sync 0;
    bra WS_LOOP;

EXIT:
    ret;
}
)PTX";

// --- Module C: Hopper Depth-Only Flush + VisBuf Self-Clear (Persistent Work-Stealing) ---
static const char* kPtxDepthOnly = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_dpx_depth_only(
    .param .u64 tris_ptr,
    .param .u64 vis_ptr,
    .param .u64 depth_ptr,
    .param .u64 active_tiles_ptr,
    .param .u64 disp_cmds_ptr,
    .param .u32 width,
    .param .u32 height,
    .param .u32 depth_write,
    .param .u32 tiles_x_flags,
    .param .u32 tiles_y,
    .param .u32 ws_cursor
)
.reqntid 256, 1, 1
{
    .shared .align 4 .u32 s_work_idx;
    .reg .u64 %rd<16>;
    .reg .u32 %r<32>;
    .reg .f32 %f<34>;
    .reg .pred %p<14>;

    ld.param.u64 %rd1, [tris_ptr];
    ld.param.u64 %rd2, [vis_ptr];
    ld.param.u64 %rd3, [depth_ptr];
    ld.param.u64 %rd4, [active_tiles_ptr];
    ld.param.u64 %rd5, [disp_cmds_ptr];
    ld.param.u32 %r1,  [width];
    ld.param.u32 %r2,  [height];
    ld.param.u32 %r3,  [depth_write];
    ld.param.u32 %r4,  [tiles_x_flags];
    ld.param.u32 %r5,  [tiles_y];
    ld.param.u32 %r6,  [ws_cursor];

    and.b32 %r7, %r4, 0x7FFFFFFF;  // tw
    shr.u32 %r8, %r4, 31;          // direct_2d
    mul.lo.u32 %r9, %r7, %r5;      // max_tiles
    mov.u32 %r10, %tid.x;
    and.b32 %r11, %r10, 15;        // lx
    shr.u32 %r12, %r10, 4;         // ly

    setp.eq.u32 %p1, %r6, 0;
    @%p1 bra SINGLE;

    setp.ne.u32 %p2, %r8, 0;
    @%p2 mov.u32 %r13, %r9;
    @%p2 bra _PB_1;

        ld.global.u32 %r14, [%rd5+32];
        min.u32 %r13, %r14, %r9;
    
_PB_1:
    setp.eq.u32 %p3, %r13, 0;
    @%p3 bra EXIT;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd6, %rd5, %rd6;

WS_LOOP:
    setp.eq.u32 %p4, %r10, 0;
    @!%p4 bra _PB_2;

        atom.global.add.u32 %r15, [%rd6], 1;
        st.shared.u32 [s_work_idx], %r15;
    
_PB_2:
    bar.sync 0;
    ld.shared.u32 %r16, [s_work_idx];
    setp.ge.u32 %p5, %r16, %r13;
    @%p5 bra EXIT;
    setp.ne.u32 %p2, %r8, 0;
    @%p2 mov.u32 %r17, %r16;
    @%p2 bra _PB_3;

        mul.wide.u32 %rd7, %r16, 4;
        add.u64 %rd7, %rd4, %rd7;
        ld.global.nc.u32 %r17, [%rd7];
    
_PB_3:
    setp.ge.u32 %p5, %r17, %r9;
    @%p5 bra WS_NEXT;
    bra DO_TILE;

SINGLE:
    setp.ne.u32 %p2, %r8, 0;
    @!%p2 bra _PB_4;

        mov.u32 %r18, %ctaid.x;
        mov.u32 %r19, %ctaid.y;
        mad.lo.u32 %r17, %r19, %r7, %r18;
    
_PB_4:
    @%p2 bra _PB_5;

        mov.u32 %r16, %ctaid.x;
        mul.wide.u32 %rd7, %r16, 4;
        add.u64 %rd7, %rd4, %rd7;
        ld.global.nc.u32 %r17, [%rd7];
    
_PB_5:
    setp.ge.u32 %p5, %r17, %r9;
    @%p5 bra EXIT;

DO_TILE:
    div.u32 %r19, %r17, %r7;      // ty
    rem.u32 %r18, %r17, %r7;      // tx
    shl.b32 %r20, %r18, 4; add.u32 %r20, %r20, %r11; // px
    shl.b32 %r21, %r19, 4; add.u32 %r21, %r21, %r12; // py
    setp.lt.u32 %p6, %r20, %r1;
    setp.lt.u32 %p7, %r21, %r2;
    and.pred %p6, %p6, %p7;
    @!%p6 bra TILE_DONE;

    mad.lo.u32 %r22, %r21, %r1, %r20; // pidx
    mul.wide.u32 %rd8, %r22, 8;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.u64 %rd9, [%rd8];
    setp.eq.u64 %p8, %rd9, 0xFFFFFFFFFFFFFFFF;
    @%p8 bra TILE_DONE;

    // Self-clear vis_px
    mov.u64 %rd10, 0xFFFFFFFFFFFFFFFF;
    st.global.u64 [%rd8], %rd10;
    setp.eq.u32 %p9, %r3, 0;
    @%p9 bra TILE_DONE;

    // tid = decoded uint32(vis) (bit31=1 encodes ~tid for Vulkan LEQUAL/GEQUAL/EQUAL later-wins tie-break)
    cvt.u32.u64 %r23, %rd9;
    and.b32 %r24, %r23, 0x80000000; setp.ne.u32 %p9, %r24, 0;
    not.b32 %r24, %r23; selp.u32 %r23, %r24, %r23, %p9;
    mul.wide.u32 %rd11, %r23, 80;
    add.u64 %rd11, %rd1, %rd11;

    // Load TriSetup v0, v1, v2, area via read-only cache
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4},   [%rd11];     // s0.x, s0.y, z0, invw0
    ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8},   [%rd11+16];  // s1.x, s1.y, z1, invw1
    ld.global.nc.v4.f32 {%f9, %f10, %f11, %f12},[%rd11+32];  // s2.x, s2.y, z2, invw2
    ld.global.nc.f32    %f13,                   [%rd11+48];  // inv_area

    cvt.rn.f32.u32 %f14, %r20; add.f32 %f14, %f14, 0f3F000000; // fx = px + 0.5
    cvt.rn.f32.u32 %f15, %r21; add.f32 %f15, %f15, 0f3F000000; // fy = py + 0.5

    // Canonical edge e0 = make_edge(s1, s2)
    setp.lt.f32 %p10, %f6, %f10;
    setp.eq.f32 %p11, %f6, %f10;
    setp.lt.f32 %p12, %f5, %f9;
    and.pred %p11, %p11, %p12;
    or.pred  %p10, %p10, %p11;
    @!%p10 bra _PB_6;

        sub.f32 %f16, %f9,  %f5;   // dx = s2.x - s1.x
        sub.f32 %f17, %f10, %f6;   // dy = s2.y - s1.y
        sub.f32 %f18, %f15, %f6;   // fy - s1.y
        sub.f32 %f19, %f14, %f5;   // fx - s1.x
    
_PB_6:
    @%p10 bra _PB_7;

        sub.f32 %f16, %f9,  %f5;   // -(s1.x - s2.x) = s2.x - s1.x
        sub.f32 %f17, %f10, %f6;   // -(s1.y - s2.y) = s2.y - s1.y
        sub.f32 %f18, %f15, %f10;  // fy - s2.y
        sub.f32 %f19, %f14, %f9;   // fx - s2.x
    
_PB_7:
    mul.rn.f32 %f20, %f17, %f19;
    neg.f32 %f32, %f20; fma.rn.f32 %f32, %f17, %f19, %f32;
    neg.f32 %f20, %f20; fma.rn.f32 %f21, %f16, %f18, %f20; sub.rn.f32 %f21, %f21, %f32; // e0 exact Kahan 2-FMA

    // Canonical edge e1 = make_edge(s2, s0)
    setp.lt.f32 %p10, %f10, %f2;
    setp.eq.f32 %p11, %f10, %f2;
    setp.lt.f32 %p12, %f9,  %f1;
    and.pred %p11, %p11, %p12;
    or.pred  %p10, %p10, %p11;
    @!%p10 bra _PB_8;

        sub.f32 %f16, %f1, %f9;
        sub.f32 %f17, %f2, %f10;
        sub.f32 %f18, %f15, %f10;
        sub.f32 %f19, %f14, %f9;
    
_PB_8:
    @%p10 bra _PB_9;

        sub.f32 %f16, %f1, %f9;
        sub.f32 %f17, %f2, %f10;
        sub.f32 %f18, %f15, %f2;
        sub.f32 %f19, %f14, %f1;
    
_PB_9:
    mul.rn.f32 %f20, %f17, %f19;
    neg.f32 %f32, %f20; fma.rn.f32 %f32, %f17, %f19, %f32;
    neg.f32 %f20, %f20; fma.rn.f32 %f22, %f16, %f18, %f20; sub.rn.f32 %f22, %f22, %f32;
    // Canonical edge e2 = make_edge(s0, s1)
    setp.lt.f32 %p10, %f2, %f6;
    setp.eq.f32 %p11, %f2, %f6;
    setp.lt.f32 %p12, %f1, %f5;
    and.pred %p11, %p11, %p12;
    or.pred  %p10, %p10, %p11;
    sub.f32 %f16, %f5, %f1;
    sub.f32 %f17, %f6, %f2;
    selp.f32 %f19, %f1, %f5, %p10;
    selp.f32 %f18, %f2, %f6, %p10;
    sub.f32 %f19, %f14, %f19;
    sub.f32 %f18, %f15, %f18;
    mul.rn.f32 %f20, %f17, %f19;
    neg.f32 %f32, %f20; fma.rn.f32 %f32, %f17, %f19, %f32;
    neg.f32 %f20, %f20; fma.rn.f32 %f23, %f16, %f18, %f20; sub.rn.f32 %f23, %f23, %f32;
    )PTX" SM_PTX_INTERP_DEPTH("%f21", "%f22", "%f23", "%f3", "%f7", "%f11", "%f24") R"PTX(
    max.f32 %f24, %f24, 0f00000000;
    min.f32 %f24, %f24, 0f3F800000;

    mul.wide.u32 %rd12, %r22, 4;
    add.u64 %rd12, %rd3, %rd12;
    st.global.f32 [%rd12], %f24;

TILE_DONE:
    setp.eq.u32 %p1, %r6, 0;
    @%p1 bra EXIT;
WS_NEXT:
    bar.sync 0;
    bra WS_LOOP;

EXIT:
    ret;
}
)PTX";

// --- Module D: Hopper Native sm_90a Persistent Work-Stealing Fine Rasterizer ---
// Matches smrast_fine.comp (peel_mode==0, !small_tri_direct, !nanite_cls, !blend_order) BIT-EXACTLY!
// Uses:
//   - ld.global.nc.v4.f32 read-only cache loads for TriSetup
//   - Hopper hardware redux.sync.min/max.u32 for warp-uniform Y-band, Tile Hi-Z, live tightening & fused Hi-Z writeback
//   - Branchless canonical edge equations in SMEM (BATCH=64)
//   - Watertight Top-Left Fill-Rule + exact IEEE-754 depth test + Fused DepthOnly+HiZ
static const char* kPtxDpxFine = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_dpx_fine(
    .param .u64 tris_ptr,
    .param .u64 tile_counts_ptr,
    .param .u64 tile_bins_ptr,
    .param .u64 vis_ptr,
    .param .u64 depth_ptr,
    .param .u64 active_tiles_ptr,
    .param .u64 tile_hiz_ptr,
    .param .u64 disp_cmds_ptr,
    .param .u32 width,
    .param .u32 height,
    .param .u32 tiles_x,
    .param .u32 max_tris_per_tile,
    .param .u32 flags,
    .param .u32 tiles_y,
    .param .f32 min_db,
    .param .f32 max_db,
    .param .u32 flags2,
    .param .u32 meta_idx
)
.reqntid 256, 1, 1
{
    // Shared memory: 64-tri batch (~5.5 KB total -> allows 4+ resident CTAs/SM on Hopper!)
    .shared .align 16 .f32 s_e0[256];      // 64 * vec4 (ax, ay, dx, dy)
    .shared .align 16 .f32 s_e1[256];
    .shared .align 16 .f32 s_e2[256];
    .shared .align 16 .f32 s_bbox[256];    // 64 * vec4 (minx, miny, maxx+1, maxy+1)
    .shared .align 16 .f32 s_zinv[256];    // 64 * vec4 (z0, z1, z2, inv_area)
    .shared .align 16 .u32 s_tid_tl[64];   // (tid & 0x1FFFFFFF) | (tl_mask << 29)
    .shared .align 16 .u32 s_wmin[8];
    .shared .align 16 .u32 s_wmax[8];
    .shared .align 4  .u32 s_valid_cnt;
    .shared .align 4  .u32 s_work_idx;
    .shared .align 4  .f32 s_tile_zmin;
    .shared .align 4  .f32 s_tile_zmax;
    .shared .align 4  .u32 s_mmask[4];

    .reg .u64 %rd<22>;
    .reg .u32 %r<72>;
    .reg .f32 %f<66>;
    .reg .pred %p<28>;

    ld.param.u64 %rd1, [tris_ptr];
    ld.param.u64 %rd2, [tile_counts_ptr];
    ld.param.u64 %rd3, [tile_bins_ptr];
    ld.param.u64 %rd4, [vis_ptr];
    ld.param.u64 %rd5, [depth_ptr];
    ld.param.u64 %rd6, [active_tiles_ptr];
    ld.param.u64 %rd7, [tile_hiz_ptr];
    ld.param.u64 %rd8, [disp_cmds_ptr];

    ld.param.u32 %r1,  [width];
    ld.param.u32 %r2,  [height];
    ld.param.u32 %r3,  [tiles_x];
    ld.param.u32 %r4,  [max_tris_per_tile];
    ld.param.u32 %r5,  [flags];
    ld.param.u32 %r6,  [tiles_y];
    ld.param.f32 %f1,  [min_db];
    ld.param.f32 %f2,  [max_db];
    ld.param.u32 %r7,  [flags2];
    ld.param.u32 %r8,  [meta_idx];

    mov.u32 %r9,  %tid.x;         // local_tid 0..255
    and.b32 %r10, %r9, 15;        // lx
    shr.u32 %r11, %r9, 4;         // ly
    shr.u32 %r12, %r9, 5;         // warp_id 0..7
    and.b32 %r13, %r9, 31;        // lane_id 0..31

    mul.lo.u32 %r14, %r3, %r6;    // max_tiles = tiles_x * tiles_y

    // Decode flags
    and.b32 %r15, %r5, 32768;     // direct_2d
    and.b32 %r16, %r7, 4;         // use_ws (flags2 bit 2)
    and.b32 %r17, %r7, 2048;      // direct_dep_w
    and.b32 %r18, %r7, 4096;      // direct_hiz_w (only if direct_dep_w)
    and.b32 %r19, %r7, 1;         // late_z
    and.b32 %r20, %r5, 8;         // raw dtest
    setp.ne.u32 %p1, %r20, 0;
    setp.eq.u32 %p2, %r19, 0;
    and.pred %p1, %p1, %p2;       // %p1 = dtest
    shr.u32 %r21, %r5, 4;
    and.b32 %r21, %r21, 7;        // dop (0..7)
    // greater_wins = (dop == 4 || dop == 6)
    setp.eq.u32 %p2, %r21, 4;
    setp.eq.u32 %p3, %r21, 6;
    or.pred %p2, %p2, %p3;        // %p2 = greater_wins
    // hiz_less = dtest && (dop == 1 || dop == 3)
    setp.eq.u32 %p3, %r21, 1;
    setp.eq.u32 %p4, %r21, 3;
    or.pred %p3, %p3, %p4;
    and.pred %p3, %p3, %p1;       // %p3 = hiz_less
    // hiz_greater = dtest && greater_wins
    and.pred %p4, %p2, %p1;       // %p4 = hiz_greater
    // use_prebin_hiz = (flags & 8192) && !late_z
    and.b32 %r22, %r5, 8192;
    setp.ne.u32 %p5, %r22, 0;
    setp.eq.u32 %p6, %r19, 0;
    and.pred %p5, %p5, %p6;       // %p5 = use_prebin_hiz
    and.b32 %r23, %r5, 262144;    // db_en

    // Work-stealing setup
    setp.eq.u32 %p6, %r16, 0;
    @%p6 bra SINGLE_DISPATCH;

    // ws_cursor_idx = SM_DC_WS_BASE(4224) + ((flags2 >> 3) & 31)
    shr.u32 %r24, %r7, 3;
    and.b32 %r24, %r24, 31;
    add.u32 %r24, %r24, 4224;
    mul.wide.u32 %rd9, %r24, 4;
    add.u64 %rd9, %rd8, %rd9;     // ws_cursor_ptr

    setp.ne.u32 %p7, %r15, 0;
    @%p7 mov.u32 %r25, %r14;      // n_active = max_tiles
    @%p7 bra _PB_1;

        ld.global.u32 %r26, [%rd8+32]; // disp_cmds[8]
        min.u32 %r25, %r26, %r14;
    
_PB_1:
    setp.eq.u32 %p8, %r25, 0;
    @%p8 bra EXIT;

WS_LOOP:
    setp.eq.u32 %p8, %r9, 0;
    @!%p8 bra _PB_2;

        atom.global.add.u32 %r27, [%rd9], 1;
        st.shared.u32 [s_work_idx], %r27;
    
_PB_2:
    bar.sync 0;
    ld.shared.u32 %r28, [s_work_idx];
    setp.ge.u32 %p8, %r28, %r25;
    @%p8 bra EXIT;

    setp.ne.u32 %p7, %r15, 0;
    @%p7 mov.u32 %r29, %r28;
    @%p7 bra _PB_3;

        mul.wide.u32 %rd10, %r28, 4;
        add.u64 %rd10, %rd6, %rd10;
        ld.global.nc.u32 %r29, [%rd10];
    
_PB_3:
    setp.ge.u32 %p8, %r29, %r14;
    @%p8 bra WS_NEXT;
    bra RUN_TILE;

SINGLE_DISPATCH:
    setp.ne.u32 %p7, %r15, 0;
    @!%p7 bra _PB_4;

        mov.u32 %r30, %ctaid.x;
        mov.u32 %r31, %ctaid.y;
        mad.lo.u32 %r29, %r31, %r3, %r30;
    
_PB_4:
    @%p7 bra _PB_5;

        mov.u32 %r28, %ctaid.x;
        mul.wide.u32 %rd10, %r28, 4;
        add.u64 %rd10, %rd6, %rd10;
        ld.global.nc.u32 %r29, [%rd10];
    
_PB_5:
    setp.ge.u32 %p8, %r29, %r14;
    @%p8 bra EXIT;

RUN_TILE:
    // %r29 = tile_id
    div.u32 %r31, %r29, %r3;      // tile_y
    rem.u32 %r30, %r29, %r3;      // tile_x
    shl.b32 %r32, %r30, 4;        // tile_x * 16
    shl.b32 %r33, %r31, 4;        // tile_y * 16
    add.u32 %r34, %r32, %r10;     // px
    add.u32 %r35, %r33, %r11;     // py
    setp.lt.u32 %p9, %r34, %r1;
    setp.lt.u32 %p10, %r35, %r2;
    and.pred %p9, %p9, %p10;      // %p9 = in_bounds
    mad.lo.u32 %r36, %r35, %r1, %r34; // pidx
    selp.u32 %r36, %r36, 0, %p9;

    // flag_idx = meta_idx + 8 + tile_id
    add.u32 %r37, %r8, 8;
    add.u32 %r37, %r37, %r29;

    // total = min(tile_counts[tile_id], max_tris_per_tile)
    mul.wide.u32 %rd11, %r29, 4;
    add.u64 %rd11, %rd2, %rd11;
    ld.global.u32 %r38, [%rd11];
    min.u32 %r38, %r38, %r4;      // total

    setp.ne.u32 %p10, %r38, 0;
    @%p10 bra HAS_TRIS;

    // total == 0: clear active flag if !direct_2d, and flush CuRast micro-tris if direct_dep_w
    setp.eq.u32 %p10, %r15, 0;
    setp.eq.u32 %p11, %r9, 0;
    and.pred %p10, %p10, %p11;
    @!%p10 bra _PB_6;

        mul.wide.u32 %rd12, %r37, 4;
        add.u64 %rd12, %rd2, %rd12;
        st.global.u32 [%rd12], 0;
    
_PB_6:
    setp.eq.u32 %p10, %r17, 0;
    @!%p10 bra CURAST_DEP_ONLY;
    // Check Nanite 64-Material Classifier (flags2 bit 16 = 65536) on CuRast-only tile!
    and.b32 %r39, %r7, 65536;
    setp.eq.u32 %p10, %r39, 0;
    @%p10 bra TILE_DONE;
    mov.u64 %rd15, 0xFFFFFFFFFFFFFFFF;
    @!%p9 bra NANITE_CLS;
    mul.wide.u32 %rd13, %r36, 8;
    add.u64 %rd13, %rd4, %rd13;
    ld.global.u64 %rd15, [%rd13];
    bra NANITE_CLS;

CURAST_DEP_ONLY:
    // Fused DepthOnly+HiZ fast flush for CuRast-only micro-triangle tile
    mov.f32 %f3, 0f00000000;
    @!%p9 bra _PB_7;

        mul.wide.u32 %rd12, %r36, 4;
        add.u64 %rd12, %rd5, %rd12;
        ld.global.f32 %f3, [%rd12];
        mul.wide.u32 %rd13, %r36, 8;
        add.u64 %rd13, %rd4, %rd13;
        ld.global.u64 %rd14, [%rd13];
        setp.ne.u64 %p11, %rd14, 0xFFFFFFFFFFFFFFFF;
        @!%p11 bra _PB_8;

            mov.u64 %rd15, 0xFFFFFFFFFFFFFFFF;
            st.global.u64 [%rd13], %rd15;
            shr.u64 %rd14, %rd14, 32;
            cvt.u32.u64 %r39, %rd14;
            setp.le.u32 %p12, %r39, 0x3F800000;
            @!%p12 bra _PB_9;

                sub.u32 %r40, 0x3F800000, %r39;
                selp.u32 %r39, %r40, %r39, %p2;
                mov.b32 %f3, %r39;
                st.global.f32 [%rd12], %f3;
            
_PB_9:
        
_PB_8:
    
_PB_7:
    setp.eq.u32 %p10, %r18, 0;
    @%p10 bra TILE_DONE;
    // Hardware redux.sync Hi-Z update for CuRast-only tile
    mov.u32 %r39, 0x7F7FFFFF;
    mov.u32 %r40, 0;
    @!%p9 bra _PB_10;

        max.f32 %f4, %f3, 0f00000000;
        mov.b32 %r39, %f4;
        mov.b32 %r40, %f4;
    
_PB_10:
    redux.sync.min.u32 %r41, %r39, 0xffffffff;
    redux.sync.max.u32 %r42, %r40, 0xffffffff;
    setp.eq.u32 %p11, %r13, 0;
    @!%p11 bra _PB_11;

        shl.b32 %r43, %r12, 2;
        mov.u32 %r44, s_wmin; add.u32 %r44, %r44, %r43; st.shared.u32 [%r44], %r41;
        mov.u32 %r44, s_wmax; add.u32 %r44, %r44, %r43; st.shared.u32 [%r44], %r42;
    
_PB_11:
    bar.sync 0;
    setp.lt.u32 %p11, %r9, 8;
    @!%p11 bra _PB_12;

        shl.b32 %r43, %r9, 2;
        mov.u32 %r44, s_wmin; add.u32 %r44, %r44, %r43; ld.shared.u32 %r45, [%r44];
        mov.u32 %r44, s_wmax; add.u32 %r44, %r44, %r43; ld.shared.u32 %r46, [%r44];
        redux.sync.min.u32 %r47, %r45, 0x000000ff;
        redux.sync.max.u32 %r48, %r46, 0x000000ff;
        setp.eq.u32 %p12, %r9, 0;
        @!%p12 bra _PB_13;

            mul.wide.u32 %rd12, %r29, 8;
            add.u64 %rd12, %rd7, %rd12;
            st.global.v2.u32 [%rd12], {%r47, %r48};
        
_PB_13:
    
_PB_12:
    bra TILE_DONE;

HAS_TRIS:
    // Tile bounds float
    cvt.rn.f32.u32 %f3, %r32;     // tx0
    cvt.rn.f32.u32 %f4, %r33;     // ty0
    add.f32 %f5, %f3, 0f41800000; // tx1 = tx0 + 16.0
    add.f32 %f6, %f4, 0f41800000; // ty1 = ty0 + 16.0

    // Pixel center fx, fy + Warp-uniform Y-band via redux.sync (2 cycles!)
    cvt.rn.f32.u32 %f7, %r34; add.f32 %f7, %f7, 0f3F000000; // fx
    cvt.rn.f32.u32 %f8, %r35; add.f32 %f8, %f8, 0f3F000000; // fy
    mov.b32 %r39, %f8;
    redux.sync.min.u32 %r40, %r39, 0xffffffff;
    redux.sync.max.u32 %r41, %r39, 0xffffffff;
    mov.b32 %f9,  %r40;           // wy_lo
    mov.b32 %f10, %r41;           // wy_hi

    // Load ref_d and orig_vis
    selp.f32 %f11, 0f3F800000, 0f00000000, %p2; // default ref_d
    mov.u64 %rd14, 0xFFFFFFFFFFFFFFFF;           // orig_vis
    @!%p9 bra _PB_14;

        mul.wide.u32 %rd12, %r36, 4;
        add.u64 %rd12, %rd5, %rd12;
        ld.global.f32 %f11, [%rd12];
        mul.wide.u32 %rd13, %r36, 8;
        add.u64 %rd13, %rd4, %rd13;
        ld.global.u64 %rd14, [%rd13];
    
_PB_14:
    mov.u64 %rd15, %rd14;         // best = orig_vis

    // Depth bounds check
    setp.eq.u32 %p10, %r23, 0;
    setp.ge.f32 %p11, %f11, %f1;
    setp.le.f32 %p12, %f11, %f2;
    and.pred %p11, %p11, %p12;
    or.pred  %p10, %p10, %p11;
    and.pred %p10, %p10, %p9;     // %p10 = pixel_active (in_bounds && db_ok)

    // Exact IEEE-754 Vulkan depth semantics (0 ULP relaxation)
    mov.f32 %f12, %f11;           // eff_ref_d = ref_d

    // best_d accounts for existing CuRast/SB_OVERFLOW hit in orig_vis, re-validated against current ref_d
    mov.f32 %f13, %f12;           // best_d
    or.pred %p11, %p3, %p4;       // hiz_any = hiz_less || hiz_greater
    setp.ne.u64 %p12, %rd15, 0xFFFFFFFFFFFFFFFF;
    and.pred %p12, %p12, %p9;
    @!%p12 bra _PB_17;

        shr.u64 %rd16, %rd15, 32;
        cvt.u32.u64 %r39, %rd16;
        setp.le.u32 %p13, %r39, 0x3F800000;
        @!%p13 bra _PB_18;

            sub.u32 %r40, 0x3F800000, %r39;
            selp.u32 %r39, %r40, %r39, %p2;
            mov.b32 %f14, %r39;   // vis_d
            @!%p1 bra _PB_17_UPD;
            setp.eq.u32 %p13, %r21, 7;
            setp.eq.u32 %p14, %r21, 1; setp.lt.f32 %p15, %f14, %f12; and.pred %p14, %p14, %p15; or.pred %p13, %p13, %p14;
            setp.eq.u32 %p14, %r21, 2; setp.eq.f32 %p15, %f14, %f12; and.pred %p14, %p14, %p15; or.pred %p13, %p13, %p14;
            setp.eq.u32 %p14, %r21, 3; setp.le.f32 %p15, %f14, %f12; and.pred %p14, %p14, %p15; or.pred %p13, %p13, %p14;
            setp.eq.u32 %p14, %r21, 4; setp.gt.f32 %p15, %f14, %f12; and.pred %p14, %p14, %p15; or.pred %p13, %p13, %p14;
            setp.eq.u32 %p14, %r21, 5; setp.ne.f32 %p15, %f14, %f12; and.pred %p14, %p14, %p15; or.pred %p13, %p13, %p14;
            setp.eq.u32 %p14, %r21, 6; setp.ge.f32 %p15, %f14, %f12; and.pred %p14, %p14, %p15; or.pred %p13, %p13, %p14;
            @%p13 bra _PB_17_UPD;
                mov.u64 %rd15, 0xFFFFFFFFFFFFFFFF;
                bra _PB_18;
_PB_17_UPD:
            @!%p11 bra _PB_18;
            min.f32 %f15, %f12, %f14;
            max.f32 %f16, %f12, %f14;
            selp.f32 %f13, %f15, %f16, %p3;
        
_PB_18:
    
_PB_17:

    // Initial Tile Hi-Z (1-read prebin Hi-Z OR 2-level hardware redux.sync!)
    mov.f32 %f17, 0f00000000;     // tile_zmin
    mov.f32 %f18, 0f3F800000;     // tile_zmax
    @!%p11 bra HIZ_INIT_DONE;
    @!%p5 bra _PB_19;

        mul.wide.u32 %rd12, %r29, 8;
        add.u64 %rd12, %rd7, %rd12;
        ld.global.nc.v2.f32 {%f17, %f18}, [%rd12];
        bra HIZ_INIT_DONE;
    
_PB_19:
    mov.u32 %r39, 0x7F7FFFFF;
    mov.u32 %r40, 0;
    @!%p9 bra _PB_20;

        max.f32 %f14, %f13, 0f00000000;
        mov.b32 %r39, %f14;
        mov.b32 %r40, %f14;
    
_PB_20:
    redux.sync.min.u32 %r41, %r39, 0xffffffff;
    redux.sync.max.u32 %r42, %r40, 0xffffffff;
    setp.eq.u32 %p12, %r13, 0;
    @!%p12 bra _PB_21;

        shl.b32 %r43, %r12, 2;
        mov.u32 %r44, s_wmin; add.u32 %r44, %r44, %r43; st.shared.u32 [%r44], %r41;
        mov.u32 %r44, s_wmax; add.u32 %r44, %r44, %r43; st.shared.u32 [%r44], %r42;
    
_PB_21:
    bar.sync 0;
    setp.lt.u32 %p12, %r9, 8;
    @!%p12 bra _PB_22;

        shl.b32 %r43, %r9, 2;
        mov.u32 %r44, s_wmin; add.u32 %r44, %r44, %r43; ld.shared.u32 %r45, [%r44];
        mov.u32 %r44, s_wmax; add.u32 %r44, %r44, %r43; ld.shared.u32 %r46, [%r44];
        redux.sync.min.u32 %r47, %r45, 0x000000ff;
        redux.sync.max.u32 %r48, %r46, 0x000000ff;
        setp.eq.u32 %p13, %r9, 0;
        @!%p13 bra _PB_23;

            mov.b32 %f14, %r47; st.shared.f32 [s_tile_zmin], %f14;
            mov.b32 %f15, %r48; st.shared.f32 [s_tile_zmax], %f15;
        
_PB_23:
    
_PB_22:
    bar.sync 0;
    ld.shared.f32 %f17, [s_tile_zmin];
    ld.shared.f32 %f18, [s_tile_zmax];

HIZ_INIT_DONE:
    mul.lo.u32 %r49, %r29, %r4;   // bin_base = tile_id * max_tris_per_tile
    mov.u32 %r50, 0;              // base = 0
    mov.u32 %r51, 0;              // tightened = 0

BATCH_LOOP:
    setp.ge.u32 %p12, %r50, %r38;
    @%p12 bra BATCH_DONE;
    sub.u32 %r52, %r38, %r50;
    min.u32 %r52, %r52, 64;       // count = min(64, total - base)

    setp.eq.u32 %p12, %r9, 0;
    @%p12 st.shared.u32 [s_valid_cnt], 0;
    bar.sync 0;

    // First 64 threads collaboratively load & Hi-Z-cull TriSetup into SMEM
    setp.lt.u32 %p12, %r9, %r52;
    @!%p12 bra AFTER_LOAD;

    add.u32 %r53, %r49, %r50;
    add.u32 %r53, %r53, %r9;
    mul.wide.u32 %rd12, %r53, 4;
    add.u64 %rd12, %rd3, %rd12;
    ld.global.nc.u32 %r54, [%rd12]; // tid

    mul.wide.u32 %rd13, %r54, 80;
    add.u64 %rd13, %rd1, %rd13;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13];    // s0.x, s0.y, z0, invw0
    ld.global.nc.v4.f32 {%f24, %f25, %f26, %f27}, [%rd13+16]; // s1.x, s1.y, z1, invw1
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd13+32]; // s2.x, s2.y, z2, invw2
    ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd13+48]; // inv_area, minx, miny, maxx
    ld.global.nc.u32    %r55,                     [%rd13+76]; // idx.w

    // Loader-time Tile Hi-Z cull
    @!%p3 bra _PB_24;

        min.f32 %f36, %f22, %f26; min.f32 %f36, %f36, %f30;
        max.f32 %f36, %f36, 0f00000000; min.f32 %f36, %f36, 0f3F800000; // tri_min_z
        setp.eq.u32 %p13, %r51, 0;
        setp.eq.u32 %p14, %r21, 1;
        and.pred %p14, %p13, %p14;
        @!%p14 bra _PB_25;

            setp.ge.f32 %p15, %f36, %f18;
            @%p15 bra AFTER_LOAD;
            bra HIZ_CULL_OK;
        
_PB_25:
        setp.gt.f32 %p15, %f36, %f18;
        @%p15 bra AFTER_LOAD;
    
_PB_24:
    @!%p4 bra _PB_27;

        max.f32 %f36, %f22, %f26; max.f32 %f36, %f36, %f30;
        max.f32 %f36, %f36, 0f00000000; min.f32 %f36, %f36, 0f3F800000; // tri_max_z
        setp.eq.u32 %p13, %r51, 0;
        setp.eq.u32 %p14, %r21, 4;
        and.pred %p14, %p13, %p14;
        @!%p14 bra _PB_28;

            setp.le.f32 %p15, %f36, %f17;
            @%p15 bra AFTER_LOAD;
            bra HIZ_CULL_OK;
        
_PB_28:
        setp.lt.f32 %p15, %f36, %f17;
        @%p15 bra AFTER_LOAD;
    
_PB_27:

HIZ_CULL_OK:
    // Tile AABB overlap check
    and.b32 %r56, %r55, 0xFFFF;
    cvt.rn.f32.u32 %f37, %r56;
    add.f32 %f38, %f35, 0f3F800000; // maxx + 1
    add.f32 %f39, %f37, 0f3F800000; // maxy + 1
    setp.le.f32 %p13, %f5, %f33;
    setp.gt.f32 %p14, %f3, %f38;
    or.pred %p13, %p13, %p14;
    setp.le.f32 %p14, %f6, %f34;
    or.pred %p13, %p13, %p14;
    setp.gt.f32 %p14, %f4, %f39;
    or.pred %p13, %p13, %p14;
    @%p13 bra AFTER_LOAD;

    // Compact into SMEM slot
    atom.shared.add.u32 %r57, [s_valid_cnt], 1;
    shl.b32 %r58, %r57, 4;        // slot * 16 bytes (vec4)

    // Store bbox & zinv
    mov.u32 %r59, s_bbox; add.u32 %r59, %r59, %r58;
    st.shared.v4.f32 [%r59], {%f33, %f34, %f38, %f39};
    mov.u32 %r59, s_zinv; add.u32 %r59, %r59, %r58;
    st.shared.v4.f32 [%r59], {%f22, %f26, %f30, %f32};

    // Canonical edge e0 = make_edge(s1, s2), top-left(s2 - s1)
    sub.f32 %f40, %f28, %f24;     // d0x = s2.x - s1.x
    sub.f32 %f41, %f29, %f25;     // d0y = s2.y - s1.y
    setp.lt.f32 %p13, %f25, %f29;
    setp.eq.f32 %p14, %f25, %f29;
    setp.lt.f32 %p15, %f24, %f28;
    and.pred %p14, %p14, %p15;
    or.pred %p13, %p13, %p14;
    selp.f32 %f42, %f24, %f28, %p13; // ax
    selp.f32 %f43, %f25, %f29, %p13; // ay
    mov.u32 %r59, s_e0; add.u32 %r59, %r59, %r58;
    st.shared.v4.f32 [%r59], {%f42, %f43, %f40, %f41};
    // tl0: d0y < 0 || (d0y == 0 && d0x > 0)
    setp.lt.f32 %p13, %f41, 0f00000000;
    setp.eq.f32 %p14, %f41, 0f00000000;
    setp.gt.f32 %p15, %f40, 0f00000000;
    and.pred %p14, %p14, %p15;
    or.pred %p13, %p13, %p14;
    selp.u32 %r60, 0x20000000, 0, %p13;

    // Canonical edge e1 = make_edge(s2, s0), top-left(s0 - s2)
    sub.f32 %f40, %f20, %f28;
    sub.f32 %f41, %f21, %f29;
    setp.lt.f32 %p13, %f29, %f21;
    setp.eq.f32 %p14, %f29, %f21;
    setp.lt.f32 %p15, %f28, %f20;
    and.pred %p14, %p14, %p15;
    or.pred %p13, %p13, %p14;
    selp.f32 %f42, %f28, %f20, %p13;
    selp.f32 %f43, %f29, %f21, %p13;
    mov.u32 %r59, s_e1; add.u32 %r59, %r59, %r58;
    st.shared.v4.f32 [%r59], {%f42, %f43, %f40, %f41};
    setp.lt.f32 %p13, %f41, 0f00000000;
    setp.eq.f32 %p14, %f41, 0f00000000;
    setp.gt.f32 %p15, %f40, 0f00000000;
    and.pred %p14, %p14, %p15;
    or.pred %p13, %p13, %p14;
    selp.u32 %r61, 0x40000000, 0, %p13;
    or.b32 %r60, %r60, %r61;

    // Canonical edge e2 = make_edge(s0, s1), top-left(s1 - s0)
    sub.f32 %f40, %f24, %f20;
    sub.f32 %f41, %f25, %f21;
    setp.lt.f32 %p13, %f21, %f25;
    setp.eq.f32 %p14, %f21, %f25;
    setp.lt.f32 %p15, %f20, %f24;
    and.pred %p14, %p14, %p15;
    or.pred %p13, %p13, %p14;
    selp.f32 %f42, %f20, %f24, %p13;
    selp.f32 %f43, %f21, %f25, %p13;
    mov.u32 %r59, s_e2; add.u32 %r59, %r59, %r58;
    st.shared.v4.f32 [%r59], {%f42, %f43, %f40, %f41};
    setp.lt.f32 %p13, %f41, 0f00000000;
    setp.eq.f32 %p14, %f41, 0f00000000;
    setp.gt.f32 %p15, %f40, 0f00000000;
    and.pred %p14, %p14, %p15;
    or.pred %p13, %p13, %p14;
    selp.u32 %r61, 0x80000000, 0, %p13;
    or.b32 %r60, %r60, %r61;

    and.b32 %r54, %r54, 0x1FFFFFFF;
    or.b32  %r60, %r60, %r54;
    shl.b32 %r58, %r57, 2;
    mov.u32 %r59, s_tid_tl; add.u32 %r59, %r59, %r58;
    st.shared.u32 [%r59], %r60;

AFTER_LOAD:
    bar.sync 0;
    ld.shared.u32 %r53, [s_valid_cnt]; // vc
    setp.eq.u32 %p12, %r53, 0;
    @%p12 bra NEXT_BATCH;

    @!%p10 bra AFTER_SHADE;

    // Pixel rasterization inner loop over k = 0..vc-1
    mov.u32 %r54, 0;
TRI_LOOP:
    setp.ge.u32 %p12, %r54, %r53;
    @%p12 bra AFTER_SHADE;

    shl.b32 %r55, %r54, 4;        // k * 16
    mov.u32 %r56, s_bbox; add.u32 %r56, %r56, %r55;
    ld.shared.v4.f32 {%f44, %f45, %f46, %f47}, [%r56]; // minx, miny, maxx+1, maxy+1

    // Warp-uniform Y-band reject + pixel bbox reject
    setp.lt.f32 %p13, %f10, %f45;
    setp.gt.f32 %p14, %f9,  %f47;
    or.pred %p13, %p13, %p14;
    @%p13 bra NEXT_TRI;

    setp.lt.f32 %p13, %f7, %f44;
    setp.gt.f32 %p14, %f7, %f46;
    or.pred %p13, %p13, %p14;
    setp.lt.f32 %p14, %f8, %f45;
    or.pred %p13, %p13, %p14;
    setp.gt.f32 %p14, %f8, %f47;
    or.pred %p13, %p13, %p14;
    @%p13 bra NEXT_TRI;

    shl.b32 %r57, %r54, 2;
    mov.u32 %r58, s_tid_tl; add.u32 %r58, %r58, %r57;
    ld.shared.u32 %r59, [%r58];   // tt

    // Edge 0 (exact Kahan 2-FMA)
    mov.u32 %r56, s_e0; add.u32 %r56, %r56, %r55;
    ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r56];
    sub.f32 %f52, %f8, %f49;      // fy - ay
    sub.f32 %f53, %f7, %f48;      // fx - ax
    mul.rn.f32 %f54, %f51, %f53;
    neg.f32 %f64, %f54; fma.rn.f32 %f64, %f51, %f53, %f64;
    neg.f32 %f54, %f54; fma.rn.f32 %f55, %f50, %f52, %f54; sub.rn.f32 %f55, %f55, %f64; // e0
    and.b32 %r60, %r59, 0x20000000;
    setp.ne.u32 %p13, %r60, 0;
    setp.lt.f32 %p14, %f55, 0f00000000;
    setp.le.f32 %p15, %f55, 0f00000000;
    selp.u32 %r61, 1, 0, %p14;
    selp.u32 %r62, 1, 0, %p15;
    selp.u32 %r61, %r61, %r62, %p13;
    setp.ne.u32 %p14, %r61, 0;
    @%p14 bra NEXT_TRI;

    // Edge 1 (exact Kahan 2-FMA)
    mov.u32 %r56, s_e1; add.u32 %r56, %r56, %r55;
    ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r56];
    sub.f32 %f52, %f8, %f49;
    sub.f32 %f53, %f7, %f48;
    mul.rn.f32 %f54, %f51, %f53;
    neg.f32 %f64, %f54; fma.rn.f32 %f64, %f51, %f53, %f64;
    neg.f32 %f54, %f54; fma.rn.f32 %f56, %f50, %f52, %f54; sub.rn.f32 %f56, %f56, %f64; // e1
    and.b32 %r60, %r59, 0x40000000;
    setp.ne.u32 %p13, %r60, 0;
    setp.lt.f32 %p14, %f56, 0f00000000;
    setp.le.f32 %p15, %f56, 0f00000000;
    selp.u32 %r61, 1, 0, %p14;
    selp.u32 %r62, 1, 0, %p15;
    selp.u32 %r61, %r61, %r62, %p13;
    setp.ne.u32 %p14, %r61, 0;
    @%p14 bra NEXT_TRI;

    // Edge 2 (exact Kahan 2-FMA)
    mov.u32 %r56, s_e2; add.u32 %r56, %r56, %r55;
    ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r56];
    sub.f32 %f52, %f8, %f49;
    sub.f32 %f53, %f7, %f48;
    mul.rn.f32 %f54, %f51, %f53;
    neg.f32 %f64, %f54; fma.rn.f32 %f64, %f51, %f53, %f64;
    neg.f32 %f54, %f54; fma.rn.f32 %f57, %f50, %f52, %f54; sub.rn.f32 %f57, %f57, %f64; // e2
    and.b32 %r60, %r59, 0x80000000;
    setp.ne.u32 %p13, %r60, 0;
    setp.lt.f32 %p14, %f57, 0f00000000;
    setp.le.f32 %p15, %f57, 0f00000000;
    selp.u32 %r61, 1, 0, %p14;
    selp.u32 %r62, 1, 0, %p15;
    selp.u32 %r61, %r61, %r62, %p13;
    setp.ne.u32 %p14, %r61, 0;
    @%p14 bra NEXT_TRI;

    // Canonical barycentric depth interpolation: z0 + (z1-z0)*l1 + (z2-z0)*l2 (exact constant-plane invariance)
    mov.u32 %r56, s_zinv; add.u32 %r56, %r56, %r55;
    ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r56]; // z0, z1, z2, inv_area
    )PTX" SM_PTX_INTERP_DEPTH("%f55", "%f56", "%f57", "%f48", "%f49", "%f50", "%f58") R"PTX(
    max.f32 %f58, %f58, 0f00000000;
    min.f32 %f58, %f58, 0f3F800000; // d

    // Intra-tile Early-Z / Depth test
    @!%p3 bra _PB_30;

        setp.gt.f32 %p13, %f58, %f13;
        @%p13 bra NEXT_TRI;
        setp.eq.u32 %p14, %r21, 1;
        setp.ge.f32 %p15, %f58, %f11;
        and.pred %p14, %p14, %p15;
        @%p14 bra NEXT_TRI;
        bra DEPTH_OK;
    
_PB_30:
    @!%p4 bra _PB_31;

        setp.lt.f32 %p13, %f58, %f13;
        @%p13 bra NEXT_TRI;
        setp.eq.u32 %p14, %r21, 4;
        setp.le.f32 %p15, %f58, %f11;
        and.pred %p14, %p14, %p15;
        @%p14 bra NEXT_TRI;
        bra DEPTH_OK;
    
_PB_31:
    @!%p1 bra _PB_32;

        // Non-HiZ depth ops: 0=NEVER, 2=EQUAL(16ULP), 5=NOTEQUAL, 7=ALWAYS
        setp.eq.u32 %p13, %r21, 0; @%p13 bra NEXT_TRI;
        setp.eq.u32 %p13, %r21, 7; @%p13 bra DEPTH_OK;
        setp.eq.u32 %p13, %r21, 5;
        @!%p13 bra _PB_33;

            setp.eq.f32 %p14, %f58, %f11;
            @%p14 bra NEXT_TRI;
            bra DEPTH_OK;
        
_PB_33:
        // EQUAL (dop == 2): exact IEEE-754 f32 equality
        setp.ne.f32 %p14, %f58, %f11;
        @%p14 bra NEXT_TRI;
    
_PB_32:

DEPTH_OK:
    // Pack 64-bit cand
    and.b32 %r60, %r59, 0x1FFFFFFF; // tid
    setp.eq.u32 %p13, %r21, 7;
    not.pred %p14, %p1;
    or.pred %p13, %p13, %p14;       // !dtest || dop == 7 -> painter's order (~tid << 32 | tid)
    @!%p13 bra _PB_34;

        not.b32 %r61, %r60;
        bra PACK_CAND;
    
_PB_34:
    mov.b32 %r61, %f58;
    and.b32 %r61, %r61, 0x7FFFFFFF;
    sub.u32 %r62, 0x3F800000, %r61;
    selp.u32 %r61, %r62, %r61, %p2;

PACK_CAND:
    mov.b64 %rd16, {%r60, %r61};    // cand = (uint64(hi) << 32) | lo
    setp.lt.u64 %p13, %rd16, %rd15;
    @!%p13 bra _PB_35;

        mov.u64 %rd15, %rd16;       // best = cand
        mov.f32 %f13, %f58;         // best_d = d
    
_PB_35:

NEXT_TRI:
    add.u32 %r54, %r54, 1;
    bra TRI_LOOP;

AFTER_SHADE:
    // Inter-batch Live Hi-Z Tightening (using Hopper hardware redux.sync!)
    add.u32 %r54, %r50, 64;
    setp.lt.u32 %p12, %r54, %r38;
    and.pred %p12, %p12, %p11;
    @!%p12 bra SYNC_NEXT_BATCH;

    @!%p3 bra _PB_36;

        mov.u32 %r55, 0;
        @!%p9 bra _PB_37;
 max.f32 %f44, %f13, 0f00000000; mov.b32 %r55, %f44; 
_PB_37:
        redux.sync.max.u32 %r56, %r55, 0xffffffff;
        setp.eq.u32 %p13, %r13, 0;
        @!%p13 bra _PB_38;
 shl.b32 %r57, %r12, 2; mov.u32 %r58, s_wmax; add.u32 %r58, %r58, %r57; st.shared.u32 [%r58], %r56; 
_PB_38:
        bar.sync 0;
        setp.lt.u32 %p13, %r9, 8;
        @!%p13 bra _PB_39;

            shl.b32 %r57, %r9, 2; mov.u32 %r58, s_wmax; add.u32 %r58, %r58, %r57; ld.shared.u32 %r59, [%r58];
            redux.sync.max.u32 %r60, %r59, 0x000000ff;
            setp.eq.u32 %p14, %r9, 0;
            @!%p14 bra _PB_40;
 mov.b32 %f45, %r60; min.f32 %f45, %f18, %f45; st.shared.f32 [s_tile_zmax], %f45; 
_PB_40:
        
_PB_39:
        bar.sync 0;
        ld.shared.f32 %f18, [s_tile_zmax];
        mov.u32 %r51, 1;
        bra NEXT_BATCH;
    
_PB_36:
    // hiz_greater
    mov.u32 %r55, 0x7F7FFFFF;
    @!%p9 bra _PB_41;
 max.f32 %f44, %f13, 0f00000000; mov.b32 %r55, %f44; 
_PB_41:
    redux.sync.min.u32 %r56, %r55, 0xffffffff;
    setp.eq.u32 %p13, %r13, 0;
    @!%p13 bra _PB_42;
 shl.b32 %r57, %r12, 2; mov.u32 %r58, s_wmin; add.u32 %r58, %r58, %r57; st.shared.u32 [%r58], %r56; 
_PB_42:
    bar.sync 0;
    setp.lt.u32 %p13, %r9, 8;
    @!%p13 bra _PB_43;

        shl.b32 %r57, %r9, 2; mov.u32 %r58, s_wmin; add.u32 %r58, %r58, %r57; ld.shared.u32 %r59, [%r58];
        redux.sync.min.u32 %r60, %r59, 0x000000ff;
        setp.eq.u32 %p14, %r9, 0;
        @!%p14 bra _PB_44;
 mov.b32 %f45, %r60; max.f32 %f45, %f17, %f45; st.shared.f32 [s_tile_zmin], %f45; 
_PB_44:
    
_PB_43:
    bar.sync 0;
    ld.shared.f32 %f17, [s_tile_zmin];
    mov.u32 %r51, 1;
    bra NEXT_BATCH;

SYNC_NEXT_BATCH:
    bar.sync 0;
NEXT_BATCH:
    add.u32 %r50, %r50, 64;
    bra BATCH_LOOP;

BATCH_DONE:
    // Write final winning VisBuf OR Fused DepthOnly + Hardware Redux Hi-Z!
    setp.ne.u32 %p12, %r17, 0;    // direct_dep_w
    @%p12 bra FUSED_DEPTH_OUT;

    setp.ne.u64 %p13, %rd15, %rd14;
    and.pred %p13, %p13, %p9;
    @!%p13 bra _PB_45;

        mul.wide.u32 %rd12, %r36, 8;
        add.u64 %rd12, %rd4, %rd12;
        st.global.u64 [%rd12], %rd15;
    
_PB_45:
    and.b32 %r55, %r7, 65536;     // nanite_cls (flags2 bit 16)
    setp.eq.u32 %p13, %r55, 0;
    @%p13 bra CLEAR_TILE_CNT;

NANITE_CLS:
    // Hopper Hardware redux.sync.or.b32 Nanite 128-Material Inline Tile Classifier!
    setp.lt.u32 %p13, %r9, 4;
    @!%p13 bra NCLS_S1;
    shl.b32 %r55, %r9, 2; mov.u32 %r56, s_mmask; add.u32 %r56, %r56, %r55; st.shared.u32 [%r56], 0;
NCLS_S1:
    bar.sync 0;
    mov.u32 %r55, 0; mov.u32 %r56, 0; mov.u32 %r63, 0; mov.u32 %r64, 0;
    setp.ne.u64 %p13, %rd15, 0xFFFFFFFFFFFFFFFF;
    and.pred %p13, %p13, %p9;
    @!%p13 bra NCLS_S2;
    cvt.u32.u64 %r57, %rd15;
    and.b32 %r58, %r57, 0x80000000; setp.ne.u32 %p14, %r58, 0;
    not.b32 %r58, %r57; selp.u32 %r57, %r58, %r57, %p14;
    mul.wide.u32 %rd12, %r57, 80; add.u64 %rd12, %rd1, %rd12;
    ld.global.nc.u32 %r58, [%rd12+76];
    shr.u32 %r58, %r58, 16; and.b32 %r58, %r58, 0xFFF; // did
    shr.u32 %r59, %r58, 2; add.u32 %r59, %r59, 5632;
    mul.wide.u32 %rd12, %r59, 4; add.u64 %rd12, %rd8, %rd12;
    ld.global.nc.u32 %r60, [%rd12];
    and.b32 %r61, %r58, 3; shl.b32 %r61, %r61, 3;
    shr.u32 %r60, %r60, %r61; and.b32 %r60, %r60, 127; // m (0..127)
    and.b32 %r61, %r60, 31; mov.u32 %r62, 1; shl.b32 %r61, %r62, %r61;
    shr.u32 %r62, %r60, 5;
    setp.eq.u32 %p14, %r62, 0; @%p14 mov.u32 %r55, %r61;
    setp.eq.u32 %p14, %r62, 1; @%p14 mov.u32 %r56, %r61;
    setp.eq.u32 %p14, %r62, 2; @%p14 mov.u32 %r63, %r61;
    setp.eq.u32 %p14, %r62, 3; @%p14 mov.u32 %r64, %r61;
NCLS_S2:
    redux.sync.or.b32 %r57, %r55, 0xffffffff;
    redux.sync.or.b32 %r58, %r56, 0xffffffff;
    redux.sync.or.b32 %r65, %r63, 0xffffffff;
    redux.sync.or.b32 %r66, %r64, 0xffffffff;
    setp.eq.u32 %p13, %r13, 0;
    @!%p13 bra NCLS_S3;
    setp.ne.u32 %p14, %r57, 0; @%p14 atom.shared.or.b32 %r59, [s_mmask+0],  %r57;
    setp.ne.u32 %p14, %r58, 0; @%p14 atom.shared.or.b32 %r59, [s_mmask+4],  %r58;
    setp.ne.u32 %p14, %r65, 0; @%p14 atom.shared.or.b32 %r59, [s_mmask+8],  %r65;
    setp.ne.u32 %p14, %r66, 0; @%p14 atom.shared.or.b32 %r59, [s_mmask+12], %r66;
NCLS_S3:
    bar.sync 0;
    setp.ge.u32 %p13, %r9, 4;
    @%p13 bra CLEAR_TILE_CNT;
    shl.b32 %r63, %r9, 5; // m_off
    shl.b32 %r56, %r9, 2; mov.u32 %r57, s_mmask; add.u32 %r57, %r57, %r56; ld.shared.u32 %r55, [%r57];
NCLS_LP:
    setp.eq.u32 %p13, %r55, 0; @%p13 bra CLEAR_TILE_CNT;
    brev.b32 %r57, %r55; clz.b32 %r58, %r57; // bit = findLSB
    sub.u32 %r59, %r55, 1; and.b32 %r55, %r55, %r59;
    add.u32 %r58, %r58, %r63; // mid (0..127)
    shl.b32 %r60, %r58, 2; add.u32 %r60, %r60, 5120;
    mul.wide.u32 %rd12, %r60, 4; add.u64 %rd12, %rd8, %rd12;
    atom.global.add.u32 %r61, [%rd12], 1;
    add.u32 %r62, %r58, 1; mul.lo.u32 %r62, %r62, %r14; add.u32 %r62, %r62, %r61;
    mul.wide.u32 %rd12, %r62, 4; add.u64 %rd12, %rd6, %rd12;
    st.global.u32 [%rd12], %r29;
    bra NCLS_LP;

FUSED_DEPTH_OUT:
    mov.f32 %f44, %f11;           // out_d = ref_d
    setp.ne.u64 %p14, %rd14, 0xFFFFFFFFFFFFFFFF;
    and.pred %p14, %p14, %p9;
    @!%p14 bra _PB_47;

        mul.wide.u32 %rd12, %r36, 8;
        add.u64 %rd12, %rd4, %rd12;
        mov.u64 %rd16, 0xFFFFFFFFFFFFFFFF;
        st.global.u64 [%rd12], %rd16;
    
_PB_47:
    setp.ne.u64 %p13, %rd15, 0xFFFFFFFFFFFFFFFF;
    and.pred %p13, %p13, %p9;
    @!%p13 bra _PB_46;

        shr.u64 %rd16, %rd15, 32;
        cvt.u32.u64 %r55, %rd16;
        setp.le.u32 %p14, %r55, 0x3F800000;
        @!%p14 bra _PB_48;

            sub.u32 %r56, 0x3F800000, %r55;
            selp.u32 %r55, %r56, %r55, %p2;
            mov.b32 %f44, %r55;
            mul.wide.u32 %rd12, %r36, 4;
            add.u64 %rd12, %rd5, %rd12;
            st.global.f32 [%rd12], %f44;
        
_PB_48:
    
_PB_46:
    setp.eq.u32 %p13, %r18, 0;    // !direct_hiz_w
    @%p13 bra CLEAR_TILE_CNT;

    mov.u32 %r55, 0x7F7FFFFF;
    mov.u32 %r56, 0;
    @!%p9 bra _PB_49;

        max.f32 %f45, %f44, 0f00000000;
        mov.b32 %r55, %f45;
        mov.b32 %r56, %f45;
    
_PB_49:
    redux.sync.min.u32 %r57, %r55, 0xffffffff;
    redux.sync.max.u32 %r58, %r56, 0xffffffff;
    setp.eq.u32 %p14, %r13, 0;
    @!%p14 bra _PB_50;

        shl.b32 %r59, %r12, 2;
        mov.u32 %r60, s_wmin; add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r57;
        mov.u32 %r60, s_wmax; add.u32 %r60, %r60, %r59; st.shared.u32 [%r60], %r58;
    
_PB_50:
    bar.sync 0;
    setp.lt.u32 %p14, %r9, 8;
    @!%p14 bra _PB_51;

        shl.b32 %r59, %r9, 2;
        mov.u32 %r60, s_wmin; add.u32 %r60, %r60, %r59; ld.shared.u32 %r61, [%r60];
        mov.u32 %r60, s_wmax; add.u32 %r60, %r60, %r59; ld.shared.u32 %r62, [%r60];
        redux.sync.min.u32 %r63, %r61, 0x000000ff;
        redux.sync.max.u32 %r64, %r62, 0x000000ff;
        setp.eq.u32 %p15, %r9, 0;
        @!%p15 bra _PB_52;

            mul.wide.u32 %rd12, %r29, 8;
            add.u64 %rd12, %rd7, %rd12;
            st.global.v2.u32 [%rd12], {%r63, %r64};
        
_PB_52:
    
_PB_51:

CLEAR_TILE_CNT:
    setp.eq.u32 %p12, %r9, 0;
    @!%p12 bra _PB_53;

        mul.wide.u32 %rd12, %r29, 4;
        add.u64 %rd12, %rd2, %rd12;
        st.global.u32 [%rd12], 0;
        setp.eq.u32 %p13, %r15, 0;
        @!%p13 bra _PB_54;

            mul.wide.u32 %rd13, %r37, 4;
            add.u64 %rd13, %rd2, %rd13;
            st.global.u32 [%rd13], 0;
        
_PB_54:
    
_PB_53:

TILE_DONE:
    setp.eq.u32 %p6, %r16, 0;
    @%p6 bra EXIT;
WS_NEXT:
    bar.sync 0;
    bra WS_LOOP;

EXIT:
    ret;
}
)PTX";

// --- Module E: SINGLE-LAUNCH CO-RESIDENT PERSISTENT HOPPER UBER-KERNEL ---
// Fuses: Phase 1 (Grid-Persistent DPX 3-way AABB Binning + CuRast Micro-Tri Atomic)
//     -> Phase 2 (Hardware-Coherent Sense-Reversing GPU Grid Barrier, ~1.5 us, ZERO Vulkan Barrier!)
//     -> Phase 3 (Grid-Persistent Fine Rasterizer + Optional Fused DepthOnly + Hardware redux.sync Hi-Z!)
// Launches grid_x = sm_count (78 co-resident CTAs on H20, 132 on H200) x 256 threads/CTA.
static const char* kPtxUberBinFineHiz = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_uber_bin_fine_hiz(
    .param .u64 clip_verts_ptr,
    .param .u64 tris_ptr,
    .param .u64 tile_counts_ptr,
    .param .u64 tile_bins_ptr,
    .param .u64 vis_ptr,
    .param .u64 depth_ptr,
    .param .u64 active_tiles_ptr,
    .param .u64 tile_hiz_ptr,
    .param .u64 disp_cmds_ptr,
    .param .u64 sync_ptr,
    .param .u32 total_tris,
    .param .u32 vert_stride_vec4,
    .param .u32 width,
    .param .u32 height,
    .param .u32 tiles_x,
    .param .u32 tiles_y,
    .param .u32 max_tris_per_tile,
    .param .u32 bin_flags,
    .param .u32 fine_flags,
    .param .u32 fine_flags2,
    .param .f32 vp_x,
    .param .f32 vp_y,
    .param .f32 vp_w,
    .param .f32 vp_h,
    .param .f32 vp_min_d,
    .param .f32 vp_max_d,
    .param .s32 sc_x0,
    .param .s32 sc_y0,
    .param .s32 sc_x1,
    .param .s32 sc_y1,
    .param .u32 tris_per_inst,
    .param .u32 verts_per_inst,
    .param .f32 min_db,
    .param .f32 max_db,
    .param .u32 meta_idx
)
.reqntid 256, 1, 1
{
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
    .shared .align 4  .f32 s_tile_zmin;
    .shared .align 4  .f32 s_tile_zmax;
    .shared .align 4  .u32 s_mmask[4];

    .reg .u64 %rd<24>;
    .reg .u32 %r<80>;
    .reg .s32 %s<24>;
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
    ld.param.u64 %rd10, [sync_ptr];

    ld.param.u32 %r1,  [total_tris];
    ld.param.u32 %r2,  [vert_stride_vec4];
    ld.param.u32 %r3,  [width];
    ld.param.u32 %r4,  [height];
    ld.param.u32 %r5,  [tiles_x];
    ld.param.u32 %r6,  [tiles_y];
    ld.param.u32 %r7,  [max_tris_per_tile];
    ld.param.u32 %r8,  [bin_flags];
    ld.param.u32 %r9,  [fine_flags];
    ld.param.u32 %r10, [fine_flags2];
    ld.param.u32 %r11, [tris_per_inst];
    ld.param.u32 %r12, [verts_per_inst];
    ld.param.u32 %r13, [meta_idx];

    mov.u32 %r14, %tid.x;         // local_tid 0..255
    mov.u32 %r15, %ctaid.x;
    mov.u32 %r16, %nctaid.x;      // grid_x (sm_count)
    mul.lo.u32 %r17, %r5, %r6;    // max_tiles

    // ========================================================================
    // PHASE 1: GRID-PERSISTENT HOPPER DPX BINNING (256 tris/chunk work-steal!)
    // ========================================================================
    ld.param.f32 %f1, [vp_x];
    ld.param.f32 %f2, [vp_y];
    ld.param.f32 %f3, [vp_w];
    ld.param.f32 %f4, [vp_h];
    ld.param.f32 %f5, [vp_min_d];
    ld.param.f32 %f6, [vp_max_d];
    sub.f32 %f7, %f6, %f5;        // vp_dz = max_d - min_d
    ld.param.s32 %s1, [sc_x0];
    ld.param.s32 %s2, [sc_y0];
    ld.param.s32 %s3, [sc_x1]; sub.s32 %s3, %s3, 1; // sc_x1 - 1
    ld.param.s32 %s4, [sc_y1]; sub.s32 %s4, %s4, 1; // sc_y1 - 1

    and.b32 %r18, %r8, 32768;     // direct_2d
    shr.u32 %r19, %r8, 4; and.b32 %r19, %r19, 7; // dop
    setp.eq.u32 %p1, %r19, 4; setp.eq.u32 %p2, %r19, 6;
    or.pred %p1, %p1, %p2;        // %p1 = greater_wins
    and.b32 %r20, %r8, 8;         // dtest
    and.b32 %r21, %r8, 8192;      // use_hiz
    and.b32 %r22, %r8, 2048;      // depth_clamp

BIN_CHUNK_LOOP:
    setp.eq.u32 %p2, %r14, 0;
    @!%p2 bra _PB_1;

        atom.global.add.u32 %r23, [%rd10+8], 256; // sync_ptr[2] = bin_cursor
        st.shared.u32 [s_work_idx], %r23;
    
_PB_1:
    bar.sync 0;
    ld.shared.u32 %r24, [s_work_idx];
    setp.ge.u32 %p2, %r24, %r1;
    @%p2 bra PHASE1_DONE;

    add.u32 %r25, %r24, %r14;     // tid
    setp.ge.u32 %p2, %r25, %r1;
    @%p2 bra BIN_NEXT;

    // inst_local = tid / tris_per_inst, tri_local = tid % tris_per_inst
    max.u32 %r26, %r11, 1;
    div.u32 %r27, %r25, %r26;     // inst_local
    rem.u32 %r28, %r25, %r26;     // tri_local
    mad.lo.u32 %r29, %r27, %r12, 0; // vbase
    mul.lo.u32 %r30, %r28, 3;
    add.u32 %r30, %r29, %r30;     // i0 (TRIANGLE_LIST non-indexed or pre-expanded)
    add.u32 %r31, %r30, 1;        // i1
    add.u32 %r32, %r30, 2;        // i2

    // Load clip positions c0, c1, c2 via read-only L1 cache
    shl.b32 %r33, %r2, 4;         // vert_stride_bytes = vert_stride_vec4 * 16
    mul.wide.u32 %rd11, %r30, %r33; add.u64 %rd11, %rd1, %rd11;
    mul.wide.u32 %rd12, %r31, %r33; add.u64 %rd12, %rd1, %rd12;
    mul.wide.u32 %rd13, %r32, %r33; add.u64 %rd13, %rd1, %rd13;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd11]; // c0
    ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd12]; // c1
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd13]; // c2

    // Near-plane w > 1e-6 & z >= 0 guard (triangles crossing near plane handled by Vulkan fallback if clip needed)
    setp.gt.f32 %p3, %f13, 0f358637BD;
    setp.gt.f32 %p4, %f17, 0f358637BD;
    and.pred %p3, %p3, %p4;
    setp.gt.f32 %p4, %f21, 0f358637BD;
    and.pred %p3, %p3, %p4;
    @!%p3 bra BIN_NEXT;

    // Trivial frustum rejection (x < -w, x > w, y < -w, y > w, z > w)
    neg.f32 %f22, %f13; neg.f32 %f23, %f17; neg.f32 %f24, %f21;
    setp.lt.f32 %p3, %f10, %f22; setp.lt.f32 %p4, %f14, %f23; and.pred %p3, %p3, %p4; setp.lt.f32 %p4, %f18, %f24; and.pred %p3, %p3, %p4; @%p3 bra BIN_NEXT;
    setp.gt.f32 %p3, %f10, %f13; setp.gt.f32 %p4, %f14, %f17; and.pred %p3, %p3, %p4; setp.gt.f32 %p4, %f18, %f21; and.pred %p3, %p3, %p4; @%p3 bra BIN_NEXT;
    setp.lt.f32 %p3, %f11, %f22; setp.lt.f32 %p4, %f15, %f23; and.pred %p3, %p3, %p4; setp.lt.f32 %p4, %f19, %f24; and.pred %p3, %p3, %p4; @%p3 bra BIN_NEXT;
    setp.gt.f32 %p3, %f11, %f13; setp.gt.f32 %p4, %f15, %f17; and.pred %p3, %p3, %p4; setp.gt.f32 %p4, %f19, %f21; and.pred %p3, %p3, %p4; @%p3 bra BIN_NEXT;
    setp.eq.u32 %p5, %r22, 0;
    @!%p5 bra _PB_2;

        setp.gt.f32 %p3, %f12, %f13; setp.gt.f32 %p4, %f16, %f17; and.pred %p3, %p3, %p4; setp.gt.f32 %p4, %f20, %f21; and.pred %p3, %p3, %p4; @%p3 bra BIN_NEXT;
        setp.lt.f32 %p3, %f12, 0f00000000; setp.lt.f32 %p4, %f16, 0f00000000; and.pred %p3, %p3, %p4; setp.lt.f32 %p4, %f20, 0f00000000; and.pred %p3, %p3, %p4; @%p3 bra BIN_NEXT;
    
_PB_2:

    // IEEE-754 exact inv_w + viewport transform + 8-bit subpixel snap (matches smrast_bin.comp!)
    rcp.rn.f32 %f25, %f13;        // invw0
    rcp.rn.f32 %f26, %f17;        // invw1
    rcp.rn.f32 %f27, %f21;        // invw2

    mul.f32 %f28, %f10, %f25; fma.rn.f32 %f28, %f28, 0f3F000000, 0f3F000000; fma.rn.f32 %f28, %f28, %f3, %f1; mul.f32 %f28, %f28, 0f43800000; cvt.rni.f32.f32 %f28, %f28; mul.f32 %f28, %f28, 0f3B800000; // s0.x
    mul.f32 %f29, %f11, %f25; fma.rn.f32 %f29, %f29, 0f3F000000, 0f3F000000; fma.rn.f32 %f29, %f29, %f4, %f2; mul.f32 %f29, %f29, 0f43800000; cvt.rni.f32.f32 %f29, %f29; mul.f32 %f29, %f29, 0f3B800000; // s0.y
    mul.f32 %f30, %f14, %f26; fma.rn.f32 %f30, %f30, 0f3F000000, 0f3F000000; fma.rn.f32 %f30, %f30, %f3, %f1; mul.f32 %f30, %f30, 0f43800000; cvt.rni.f32.f32 %f30, %f30; mul.f32 %f30, %f30, 0f3B800000; // s1.x
    mul.f32 %f31, %f15, %f26; fma.rn.f32 %f31, %f31, 0f3F000000, 0f3F000000; fma.rn.f32 %f31, %f31, %f4, %f2; mul.f32 %f31, %f31, 0f43800000; cvt.rni.f32.f32 %f31, %f31; mul.f32 %f31, %f31, 0f3B800000; // s1.y
    mul.f32 %f32, %f18, %f27; fma.rn.f32 %f32, %f32, 0f3F000000, 0f3F000000; fma.rn.f32 %f32, %f32, %f3, %f1; mul.f32 %f32, %f32, 0f43800000; cvt.rni.f32.f32 %f32, %f32; mul.f32 %f32, %f32, 0f3B800000; // s2.x
    mul.f32 %f33, %f19, %f27; fma.rn.f32 %f33, %f33, 0f3F000000, 0f3F000000; fma.rn.f32 %f33, %f33, %f4, %f2; mul.f32 %f33, %f33, 0f43800000; cvt.rni.f32.f32 %f33, %f33; mul.f32 %f33, %f33, 0f3B800000; // s2.y

    mul.f32 %f34, %f12, %f25; fma.rn.f32 %f34, %f34, %f7, %f5; // z0
    mul.f32 %f35, %f16, %f26; fma.rn.f32 %f35, %f35, %f7, %f5; // z1
    mul.f32 %f36, %f20, %f27; fma.rn.f32 %f36, %f36, %f7, %f5; // z2

    // Signed area = (s1.x - s0.x)*(s2.y - s0.y) - (s1.y - s0.y)*(s2.x - s0.x) (exact Kahan 2-FMA)
    sub.f32 %f37, %f30, %f28; sub.f32 %f38, %f33, %f29;
    sub.f32 %f39, %f31, %f29; sub.f32 %f40, %f32, %f28;
    mul.rn.f32 %f41, %f39, %f40;
    neg.f32 %f68, %f41; fma.rn.f32 %f68, %f39, %f40, %f68;
    neg.f32 %f41, %f41; fma.rn.f32 %f42, %f37, %f38, %f41; sub.rn.f32 %f42, %f42, %f68; // area
    abs.f32 %f43, %f42;
    setp.lt.f32 %p3, %f43, 0f358637BD;
    @%p3 bra BIN_NEXT;

    // Backface / frontface culling
    and.b32 %r34, %r8, 4;         // front_cw
    setp.gt.f32 %p3, %f42, 0f00000000;
    setp.lt.f32 %p4, %f42, 0f00000000;
    setp.ne.u32 %p5, %r34, 0;
    selp.u32 %r35, 1, 0, %p3;
    selp.u32 %r36, 1, 0, %p4;
    selp.u32 %r35, %r35, %r36, %p5; // is_front (0 or 1)
    and.b32 %r37, %r8, 1;         // cull_back
    and.b32 %r38, %r8, 2;         // cull_front
    setp.ne.u32 %p3, %r37, 0; setp.eq.u32 %p4, %r35, 0; and.pred %p3, %p3, %p4; @%p3 bra BIN_NEXT;
    setp.ne.u32 %p3, %r38, 0; setp.ne.u32 %p4, %r35, 0; and.pred %p3, %p3, %p4; @%p3 bra BIN_NEXT;

    // Flip winding if area < 0
    setp.lt.f32 %p3, %f42, 0f00000000;
    @!%p3 bra _PB_3;

        mov.f32 %f43, %f30; mov.f32 %f30, %f32; mov.f32 %f32, %f43;
        mov.f32 %f43, %f31; mov.f32 %f31, %f33; mov.f32 %f33, %f43;
        mov.f32 %f43, %f35; mov.f32 %f35, %f36; mov.f32 %f36, %f43;
        mov.f32 %f43, %f26; mov.f32 %f26, %f27; mov.f32 %f27, %f43;
        mov.u32 %r39, %r31; mov.u32 %r31, %r32; mov.u32 %r32, %r39;
        neg.f32 %f42, %f42;
    
_PB_3:

    // HOPPER DPX 1-CYCLE 3-WAY INTEGER AABB + SCISSOR CLAMP!
    cvt.rmi.s32.f32 %s5, %f28; cvt.rmi.s32.f32 %s6, %f30; cvt.rmi.s32.f32 %s7, %f32;
    vmin.s32.s32.s32.min %s8, %s5, %s6, %s7; // DPX 3-way minx!
    max.s32 %s8, %s8, %s1;

    cvt.rpi.s32.f32 %s5, %f28; cvt.rpi.s32.f32 %s6, %f30; cvt.rpi.s32.f32 %s7, %f32;
    vmax.s32.s32.s32.max %s9, %s5, %s6, %s7; // DPX 3-way maxx!
    min.s32 %s9, %s9, %s3;

    cvt.rmi.s32.f32 %s5, %f29; cvt.rmi.s32.f32 %s6, %f31; cvt.rmi.s32.f32 %s7, %f33;
    vmin.s32.s32.s32.min %s10, %s5, %s6, %s7; // DPX 3-way miny!
    max.s32 %s10, %s10, %s2;

    cvt.rpi.s32.f32 %s5, %f29; cvt.rpi.s32.f32 %s6, %f31; cvt.rpi.s32.f32 %s7, %f33;
    vmax.s32.s32.s32.max %s11, %s5, %s6, %s7; // DPX 3-way maxy!
    min.s32 %s11, %s11, %s4;

    setp.gt.s32 %p3, %s8, %s9;  @%p3 bra BIN_NEXT;
    setp.gt.s32 %p3, %s10, %s11; @%p3 bra BIN_NEXT;

    // Tile range
    shr.u32 %r40, %s8,  4;        // tx0
    shr.u32 %r41, %s10, 4;        // ty0
    shr.u32 %r42, %s9,  4; sub.u32 %r44, %r5, 1; min.u32 %r42, %r42, %r44; // tx1
    shr.u32 %r43, %s11, 4; sub.u32 %r44, %r6, 1; min.u32 %r43, %r43, %r44; // ty1
    setp.gt.u32 %p3, %r40, %r42; @%p3 bra BIN_NEXT;
    setp.gt.u32 %p3, %r41, %r43; @%p3 bra BIN_NEXT;

    rcp.rn.f32 %f44, %f42;        // inv_area

    // Write TriSetup (80B)
    mul.wide.u32 %rd14, %r25, 80;
    add.u64 %rd14, %rd2, %rd14;
    cvt.rn.f32.s32 %f45, %s8;
    cvt.rn.f32.s32 %f46, %s10;
    cvt.rn.f32.s32 %f47, %s9;
    st.global.v4.f32 [%rd14],    {%f28, %f29, %f34, %f25};
    st.global.v4.f32 [%rd14+16], {%f30, %f31, %f35, %f26};
    st.global.v4.f32 [%rd14+32], {%f32, %f33, %f36, %f27};
    st.global.v4.f32 [%rd14+48], {%f44, %f45, %f46, %f47};

    // Pack idx with 27-bit prim_id (= tri_local) and maxy | is_front
    and.b32 %r45, %r30, 0x7FFFFF; and.b32 %r48, %r28, 0x1FF; shl.b32 %r48, %r48, 23; or.b32 %r45, %r45, %r48;
    and.b32 %r46, %r31, 0x7FFFFF; shr.u32 %r48, %r28, 9; and.b32 %r48, %r48, 0x1FF; shl.b32 %r48, %r48, 23; or.b32 %r46, %r46, %r48;
    and.b32 %r47, %r32, 0x7FFFFF; shr.u32 %r48, %r28, 18; and.b32 %r48, %r48, 0x1FF; shl.b32 %r48, %r48, 23; or.b32 %r47, %r47, %r48;
    and.b32 %r48, %s11, 0xFFFF;
    shl.b32 %r49, %r35, 31;
    or.b32  %r48, %r48, %r49;
    st.global.v4.u32 [%rd14+64], {%r45, %r46, %r47, %r48};

    // Coarse Tile Binning Loop (ty0..ty1, tx0..tx1)
    mov.u32 %r50, %r41;           // ty
BIN_TY:
    setp.gt.u32 %p3, %r50, %r43;
    @%p3 bra BIN_NEXT;
    mov.u32 %r51, %r40;           // tx
BIN_TX:
    setp.gt.u32 %p3, %r51, %r42;
    @%p3 bra BIN_TY_NEXT;

    mad.lo.u32 %r52, %r50, %r5, %r51; // tile_id
    mul.wide.u32 %rd15, %r52, 4;
    add.u64 %rd15, %rd3, %rd15;
    atom.global.add.u32 %r53, [%rd15], 1; // slot = atomicAdd(tile_counts[tile_id], 1)
    setp.ge.u32 %p4, %r53, %r7;
    @%p4 bra BIN_TX_NEXT;

    mad.lo.u32 %r54, %r52, %r7, %r53;
    mul.wide.u32 %rd16, %r54, 4;
    add.u64 %rd16, %rd4, %rd16;
    st.global.u32 [%rd16], %r25;  // tile_bins[tile_id * max_tris + slot] = tid

    // First triangle in tile marks tile active (if !direct_2d)
    setp.eq.u32 %p4, %r53, 0;
    setp.eq.u32 %p5, %r18, 0;
    and.pred %p4, %p4, %p5;
    @!%p4 bra _PB_4;

        add.u32 %r55, %r13, 8;
        add.u32 %r55, %r55, %r52;
        mul.wide.u32 %rd17, %r55, 4;
        add.u64 %rd17, %rd3, %rd17;
        atom.global.exch.b32 %r56, [%rd17], 1;
        setp.eq.u32 %p6, %r56, 0;
        @!%p6 bra _PB_5;

            atom.global.add.u32 %r57, [%rd9+32], 1; // disp_cmds[8]
            mul.wide.u32 %rd18, %r57, 4;
            add.u64 %rd18, %rd7, %rd18;
            st.global.u32 [%rd18], %r52;
            setp.lt.u32 %p7, %r57, 312;
            @!%p7 bra _PB_6;

                add.u32 %r58, %r57, 1;
                atom.global.max.u32 %r59, [%rd9+17008], %r58; // SM_DC_PERS_TILE_IND = 4252
            
_PB_6:
        
_PB_5:
    
_PB_4:

BIN_TX_NEXT:
    add.u32 %r51, %r51, 1;
    bra BIN_TX;
BIN_TY_NEXT:
    add.u32 %r50, %r50, 1;
    bra BIN_TY;

BIN_NEXT:
    bar.sync 0;
    bra BIN_CHUNK_LOOP;

PHASE1_DONE:
    // ========================================================================
    // PHASE 2: HARDWARE-COHERENT SENSE-REVERSING GPU GRID BARRIER (~1.5 us!)
    //   ZERO Vulkan Pipeline Barrier! ZERO Command Processor Round-Trip!
    // ========================================================================
    bar.sync 0;
    setp.eq.u32 %p2, %r14, 0;
    @!%p2 bra GRID_BAR_DONE;

    ld.global.acquire.gpu.u32 %r58, [%rd10+4]; // old_gen = sync_ptr[1]
    fence.acq_rel.gpu;
    atom.global.add.u32 %r59, [%rd10], 1;      // old_arrive = atomicAdd(sync_ptr[0], 1)
    sub.u32 %r60, %r16, 1;                     // grid_x - 1
    setp.eq.u32 %p3, %r59, %r60;
    @!%p3 bra GRID_SPIN;

    // Last CTA resets arrive_cnt, bin_cursor, fine_cursor and bumps gen!
    st.global.u32 [%rd10],    0;  // arrive_cnt = 0
    st.global.u32 [%rd10+8],  0;  // bin_cursor = 0 (ready for next launch!)
    st.global.u32 [%rd10+12], 0;  // fine_cursor = 0 (ready for Phase 3!)
    fence.acq_rel.gpu;
    add.u32 %r58, %r58, 1;
    st.global.release.gpu.u32 [%rd10+4], %r58;
    bra GRID_BAR_DONE;

GRID_SPIN:
    ld.global.acquire.gpu.u32 %r61, [%rd10+4];
    setp.ne.u32 %p4, %r61, %r58;
    @%p4 bra GRID_BAR_DONE;
    nanosleep.u32 32;
    bra GRID_SPIN;

GRID_BAR_DONE:
    bar.sync 0;

    // ========================================================================
    // PHASE 3: GRID-PERSISTENT FINE RASTERIZER + FUSED DEPTH + REDUX HI-Z!
    // ========================================================================
    and.b32 %r23, %r14, 15;       // lx
    shr.u32 %r24, %r14, 4;        // ly
    shr.u32 %r25, %r14, 5;        // warp_id
    and.b32 %r26, %r14, 31;       // lane_id

    and.b32 %r27, %r10, 2048;     // direct_dep_w
    and.b32 %r28, %r10, 4096;     // direct_hiz_w
    and.b32 %r29, %r10, 1;        // late_z
    and.b32 %r30, %r9,  8;        // raw dtest
    setp.ne.u32 %p1, %r30, 0; setp.eq.u32 %p2, %r29, 0; and.pred %p1, %p1, %p2; // %p1 = dtest
    shr.u32 %r31, %r9, 4; and.b32 %r31, %r31, 7; // dop
    setp.eq.u32 %p2, %r31, 4; setp.eq.u32 %p3, %r31, 6; or.pred %p2, %p2, %p3;  // %p2 = greater_wins
    setp.eq.u32 %p3, %r31, 1; setp.eq.u32 %p4, %r31, 3; or.pred %p3, %p3, %p4; and.pred %p3, %p3, %p1; // %p3 = hiz_less
    and.pred %p4, %p2, %p1;       // %p4 = hiz_greater
    or.pred %p11, %p3, %p4;       // %p11 = hiz_any

    setp.ne.u32 %p5, %r18, 0;
    @%p5 mov.u32 %r32, %r17;
    @%p5 bra _PB_7;

        ld.global.u32 %r33, [%rd9+32]; // disp_cmds[8]
        min.u32 %r32, %r33, %r17;
    
_PB_7:
    setp.eq.u32 %p6, %r32, 0;
    @%p6 bra UBER_EXIT;

    ld.param.f32 %f1, [min_db];
    ld.param.f32 %f2, [max_db];
    and.b32 %r34, %r9, 262144;    // db_en

FINE_WS_LOOP:
    setp.eq.u32 %p6, %r14, 0;
    @!%p6 bra _PB_8;

        atom.global.add.u32 %r35, [%rd10+12], 1; // sync_ptr[3] = fine_cursor
        st.shared.u32 [s_work_idx], %r35;
    
_PB_8:
    bar.sync 0;
    ld.shared.u32 %r36, [s_work_idx];
    setp.ge.u32 %p6, %r36, %r32;
    @%p6 bra UBER_EXIT;

    setp.ne.u32 %p5, %r18, 0;
    @%p5 mov.u32 %r37, %r36;
    @%p5 bra _PB_9;

        mul.wide.u32 %rd11, %r36, 4;
        add.u64 %rd11, %rd7, %rd11;
        ld.global.nc.u32 %r37, [%rd11];
    
_PB_9:
    setp.ge.u32 %p6, %r37, %r17;
    @%p6 bra FINE_WS_NEXT;

    // tile_id = %r37
    div.u32 %r39, %r37, %r5;      // ty
    rem.u32 %r38, %r37, %r5;      // tx
    shl.b32 %r40, %r38, 4; add.u32 %r42, %r40, %r23; // px
    shl.b32 %r41, %r39, 4; add.u32 %r43, %r41, %r24; // py
    setp.lt.u32 %p7, %r42, %r3;
    setp.lt.u32 %p8, %r43, %r4;
    and.pred %p7, %p7, %p8;       // %p7 = in_bounds
    mad.lo.u32 %r44, %r43, %r3, %r42;
    selp.u32 %r44, %r44, 0, %p7;  // pidx

    mul.wide.u32 %rd11, %r37, 4;
    add.u64 %rd11, %rd3, %rd11;
    ld.global.u32 %r45, [%rd11];
    min.u32 %r45, %r45, %r7;      // total
    setp.eq.u32 %p8, %r45, 0;
    @%p8 bra FINE_CLR_CNT;

    cvt.rn.f32.u32 %f7, %r42; add.f32 %f7, %f7, 0f3F000000; // fx
    cvt.rn.f32.u32 %f8, %r43; add.f32 %f8, %f8, 0f3F000000; // fy
    mov.b32 %r46, %f8;
    redux.sync.min.u32 %r47, %r46, 0xffffffff;
    redux.sync.max.u32 %r48, %r46, 0xffffffff;
    mov.b32 %f9,  %r47;           // wy_lo
    mov.b32 %f10, %r48;           // wy_hi

    selp.f32 %f11, 0f3F800000, 0f00000000, %p2;
    mov.u64 %rd14, 0xFFFFFFFFFFFFFFFF;
    @!%p7 bra _PB_10;

        mul.wide.u32 %rd12, %r44, 4; add.u64 %rd12, %rd6, %rd12; ld.global.f32 %f11, [%rd12];
        mul.wide.u32 %rd13, %r44, 8; add.u64 %rd13, %rd5, %rd13; ld.global.u64 %rd14, [%rd13];
    
_PB_10:
    mov.u64 %rd15, %rd14;         // best
    mov.f32 %f13, %f11;           // best_d

    setp.eq.u32 %p9, %r34, 0;
    setp.ge.f32 %p10, %f11, %f1;
    setp.le.f32 %p12, %f11, %f2;
    and.pred %p10, %p10, %p12;
    or.pred %p9, %p9, %p10;
    and.pred %p9, %p9, %p7;       // %p9 = pixel_active

    mul.lo.u32 %r49, %r37, %r7;   // bin_base
    mov.u32 %r50, 0;              // base

UB_BATCH_LOOP:
    setp.ge.u32 %p10, %r50, %r45;
    @%p10 bra UB_BATCH_DONE;
    sub.u32 %r51, %r45, %r50;
    min.u32 %r51, %r51, 64;       // count

    setp.lt.u32 %p10, %r14, %r51;
    @!%p10 bra UB_AFTER_LOAD;

    add.u32 %r52, %r49, %r50; add.u32 %r52, %r52, %r14;
    mul.wide.u32 %rd12, %r52, 4; add.u64 %rd12, %rd4, %rd12;
    ld.global.nc.u32 %r53, [%rd12]; // tid

    mul.wide.u32 %rd13, %r53, 80; add.u64 %rd13, %rd2, %rd13;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13];
    ld.global.nc.v4.f32 {%f24, %f25, %f26, %f27}, [%rd13+16];
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd13+32];
    ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd13+48];
    ld.global.nc.u32    %r54,                     [%rd13+76];

    and.b32 %r55, %r54, 0xFFFF;
    cvt.rn.f32.u32 %f36, %r55;
    add.f32 %f37, %f35, 0f3F800000;
    add.f32 %f38, %f36, 0f3F800000;

    shl.b32 %r56, %r14, 4;
    mov.u32 %r57, s_bbox; add.u32 %r57, %r57, %r56; st.shared.v4.f32 [%r57], {%f33, %f34, %f37, %f38};
    mov.u32 %r57, s_zinv; add.u32 %r57, %r57, %r56; st.shared.v4.f32 [%r57], {%f22, %f26, %f30, %f32};

    // e0 (s1->s2)
    sub.f32 %f40, %f28, %f24; sub.f32 %f41, %f29, %f25;
    setp.lt.f32 %p12, %f25, %f29; setp.eq.f32 %p13, %f25, %f29; setp.lt.f32 %p14, %f24, %f28; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.f32 %f42, %f24, %f28, %p12; selp.f32 %f43, %f25, %f29, %p12;
    mov.u32 %r57, s_e0; add.u32 %r57, %r57, %r56; st.shared.v4.f32 [%r57], {%f42, %f43, %f40, %f41};
    setp.lt.f32 %p12, %f41, 0f00000000; setp.eq.f32 %p13, %f41, 0f00000000; setp.gt.f32 %p14, %f40, 0f00000000; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.u32 %r58, 0x20000000, 0, %p12;

    // e1 (s2->s0)
    sub.f32 %f40, %f20, %f28; sub.f32 %f41, %f21, %f29;
    setp.lt.f32 %p12, %f29, %f21; setp.eq.f32 %p13, %f29, %f21; setp.lt.f32 %p14, %f28, %f20; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.f32 %f42, %f28, %f20, %p12; selp.f32 %f43, %f29, %f21, %p12;
    mov.u32 %r57, s_e1; add.u32 %r57, %r57, %r56; st.shared.v4.f32 [%r57], {%f42, %f43, %f40, %f41};
    setp.lt.f32 %p12, %f41, 0f00000000; setp.eq.f32 %p13, %f41, 0f00000000; setp.gt.f32 %p14, %f40, 0f00000000; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.u32 %r59, 0x40000000, 0, %p12; or.b32 %r58, %r58, %r59;

    // e2 (s0->s1)
    sub.f32 %f40, %f24, %f20; sub.f32 %f41, %f25, %f21;
    setp.lt.f32 %p12, %f21, %f25; setp.eq.f32 %p13, %f21, %f25; setp.lt.f32 %p14, %f20, %f24; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.f32 %f42, %f20, %f24, %p12; selp.f32 %f43, %f21, %f25, %p12;
    mov.u32 %r57, s_e2; add.u32 %r57, %r57, %r56; st.shared.v4.f32 [%r57], {%f42, %f43, %f40, %f41};
    setp.lt.f32 %p12, %f41, 0f00000000; setp.eq.f32 %p13, %f41, 0f00000000; setp.gt.f32 %p14, %f40, 0f00000000; and.pred %p13, %p13, %p14; or.pred %p12, %p12, %p13;
    selp.u32 %r59, 0x80000000, 0, %p12; or.b32 %r58, %r58, %r59;

    and.b32 %r53, %r53, 0x1FFFFFFF; or.b32 %r58, %r58, %r53;
    shl.b32 %r56, %r14, 2; mov.u32 %r57, s_tid_tl; add.u32 %r57, %r57, %r56;
    st.shared.u32 [%r57], %r58;

UB_AFTER_LOAD:
    bar.sync 0;
    @!%p9 bra UB_NEXT_BATCH;

    mov.u32 %r52, 0;
UB_TRI_LOOP:
    setp.ge.u32 %p10, %r52, %r51;
    @%p10 bra UB_NEXT_BATCH;

    shl.b32 %r53, %r52, 4;
    mov.u32 %r54, s_bbox; add.u32 %r54, %r54, %r53;
    ld.shared.v4.f32 {%f44, %f45, %f46, %f47}, [%r54];
    setp.lt.f32 %p12, %f10, %f45; setp.gt.f32 %p13, %f9, %f47; or.pred %p12, %p12, %p13; @%p12 bra UB_NEXT_TRI;
    setp.lt.f32 %p12, %f7, %f44;  setp.gt.f32 %p13, %f7, %f46; or.pred %p12, %p12, %p13;
    setp.lt.f32 %p13, %f8, %f45;  or.pred %p12, %p12, %p13;
    setp.gt.f32 %p13, %f8, %f47;  or.pred %p12, %p12, %p13; @%p12 bra UB_NEXT_TRI;

    shl.b32 %r55, %r52, 2; mov.u32 %r56, s_tid_tl; add.u32 %r56, %r56, %r55; ld.shared.u32 %r57, [%r56];

    mov.u32 %r54, s_e0; add.u32 %r54, %r54, %r53; ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r54];
    sub.f32 %f52, %f8, %f49; sub.f32 %f53, %f7, %f48; mul.rn.f32 %f54, %f51, %f53; neg.f32 %f68, %f54; fma.rn.f32 %f68, %f51, %f53, %f68; neg.f32 %f54, %f54; fma.rn.f32 %f55, %f50, %f52, %f54; sub.rn.f32 %f55, %f55, %f68;
    and.b32 %r58, %r57, 0x20000000; setp.ne.u32 %p12, %r58, 0;
    setp.lt.f32 %p13, %f55, 0f00000000; setp.le.f32 %p14, %f55, 0f00000000;
    selp.u32 %r59, 1, 0, %p13; selp.u32 %r60, 1, 0, %p14; selp.u32 %r59, %r59, %r60, %p12; setp.ne.u32 %p13, %r59, 0; @%p13 bra UB_NEXT_TRI;

    mov.u32 %r54, s_e1; add.u32 %r54, %r54, %r53; ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r54];
    sub.f32 %f52, %f8, %f49; sub.f32 %f53, %f7, %f48; mul.rn.f32 %f54, %f51, %f53; neg.f32 %f68, %f54; fma.rn.f32 %f68, %f51, %f53, %f68; neg.f32 %f54, %f54; fma.rn.f32 %f56, %f50, %f52, %f54; sub.rn.f32 %f56, %f56, %f68;
    and.b32 %r58, %r57, 0x40000000; setp.ne.u32 %p12, %r58, 0;
    setp.lt.f32 %p13, %f56, 0f00000000; setp.le.f32 %p14, %f56, 0f00000000;
    selp.u32 %r59, 1, 0, %p13; selp.u32 %r60, 1, 0, %p14; selp.u32 %r59, %r59, %r60, %p12; setp.ne.u32 %p13, %r59, 0; @%p13 bra UB_NEXT_TRI;

    mov.u32 %r54, s_e2; add.u32 %r54, %r54, %r53; ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r54];
    sub.f32 %f52, %f8, %f49; sub.f32 %f53, %f7, %f48; mul.rn.f32 %f54, %f51, %f53; neg.f32 %f68, %f54; fma.rn.f32 %f68, %f51, %f53, %f68; neg.f32 %f54, %f54; fma.rn.f32 %f57, %f50, %f52, %f54; sub.rn.f32 %f57, %f57, %f68;
    and.b32 %r58, %r57, 0x80000000; setp.ne.u32 %p12, %r58, 0;
    setp.lt.f32 %p13, %f57, 0f00000000; setp.le.f32 %p14, %f57, 0f00000000;
    selp.u32 %r59, 1, 0, %p13; selp.u32 %r60, 1, 0, %p14; selp.u32 %r59, %r59, %r60, %p12; setp.ne.u32 %p13, %r59, 0; @%p13 bra UB_NEXT_TRI;

    mov.u32 %r54, s_zinv; add.u32 %r54, %r54, %r53; ld.shared.v4.f32 {%f48, %f49, %f50, %f51}, [%r54];
    )PTX" SM_PTX_INTERP_DEPTH("%f55", "%f56", "%f57", "%f48", "%f49", "%f50", "%f58") R"PTX(
    max.f32 %f58, %f58, 0f00000000; min.f32 %f58, %f58, 0f3F800000;

    @!%p3 bra _PB_11;

        setp.gt.f32 %p12, %f58, %f13; @%p12 bra UB_NEXT_TRI;
        setp.eq.u32 %p13, %r31, 1; setp.ge.f32 %p14, %f58, %f11; and.pred %p13, %p13, %p14; @%p13 bra UB_NEXT_TRI;
        bra UB_DEPTH_OK;
    
_PB_11:
    @!%p4 bra _PB_12;

        setp.lt.f32 %p12, %f58, %f13; @%p12 bra UB_NEXT_TRI;
        setp.eq.u32 %p13, %r31, 4; setp.le.f32 %p14, %f58, %f11; and.pred %p13, %p13, %p14; @%p13 bra UB_NEXT_TRI;
        bra UB_DEPTH_OK;
    
_PB_12:

UB_DEPTH_OK:
    and.b32 %r58, %r57, 0x1FFFFFFF;
    setp.eq.u32 %p12, %r31, 7; not.pred %p13, %p1; or.pred %p12, %p12, %p13;
    @!%p12 bra _PB_13;
 not.b32 %r59, %r58; bra UB_PACK; 
_PB_13:
    mov.b32 %r59, %f58; and.b32 %r59, %r59, 0x7FFFFFFF;
    sub.u32 %r60, 0x3F800000, %r59; selp.u32 %r59, %r60, %r59, %p2;
UB_PACK:
    mov.b64 %rd16, {%r58, %r59};
    setp.lt.u64 %p12, %rd16, %rd15;
    @!%p12 bra _PB_14;
 mov.u64 %rd15, %rd16; mov.f32 %f13, %f58; 
_PB_14:

UB_NEXT_TRI:
    add.u32 %r52, %r52, 1;
    bra UB_TRI_LOOP;

UB_NEXT_BATCH:
    bar.sync 0;
    add.u32 %r50, %r50, 64;
    bra UB_BATCH_LOOP;

UB_BATCH_DONE:
    setp.ne.u32 %p10, %r27, 0;
    @%p10 bra UB_FUSED_DEP;

    setp.ne.u64 %p12, %rd15, %rd14;
    and.pred %p12, %p12, %p7;
    @!%p12 bra _PB_15;

        mul.wide.u32 %rd12, %r44, 8; add.u64 %rd12, %rd5, %rd12;
        st.global.u64 [%rd12], %rd15;
    
_PB_15:
    bra FINE_CLR_CNT;

UB_FUSED_DEP:
    mov.f32 %f44, %f11;
    setp.ne.u64 %p12, %rd15, 0xFFFFFFFFFFFFFFFF;
    and.pred %p12, %p12, %p7;
    @!%p12 bra _PB_16;

        shr.u64 %rd16, %rd15, 32; cvt.u32.u64 %r52, %rd16;
        setp.le.u32 %p13, %r52, 0x3F800000;
        @!%p13 bra _PB_17;

            sub.u32 %r53, 0x3F800000, %r52; selp.u32 %r52, %r53, %r52, %p2;
            mov.b32 %f44, %r52;
            mul.wide.u32 %rd12, %r44, 4; add.u64 %rd12, %rd6, %rd12;
            st.global.f32 [%rd12], %f44;
        
_PB_17:
    
_PB_16:
    setp.eq.u32 %p12, %r28, 0;
    @%p12 bra FINE_CLR_CNT;
    mov.u32 %r52, 0x7F7FFFFF; mov.u32 %r53, 0;
    @!%p7 bra _PB_18;
 max.f32 %f45, %f44, 0f00000000; mov.b32 %r52, %f45; mov.b32 %r53, %f45; 
_PB_18:
    redux.sync.min.u32 %r54, %r52, 0xffffffff;
    redux.sync.max.u32 %r55, %r53, 0xffffffff;
    setp.eq.u32 %p13, %r26, 0;
    @!%p13 bra _PB_19;

        shl.b32 %r56, %r25, 2;
        mov.u32 %r57, s_wmin; add.u32 %r57, %r57, %r56; st.shared.u32 [%r57], %r54;
        mov.u32 %r57, s_wmax; add.u32 %r57, %r57, %r56; st.shared.u32 [%r57], %r55;
    
_PB_19:
    bar.sync 0;
    setp.lt.u32 %p13, %r14, 8;
    @!%p13 bra _PB_20;

        shl.b32 %r56, %r14, 2;
        mov.u32 %r57, s_wmin; add.u32 %r57, %r57, %r56; ld.shared.u32 %r58, [%r57];
        mov.u32 %r57, s_wmax; add.u32 %r57, %r57, %r56; ld.shared.u32 %r59, [%r57];
        redux.sync.min.u32 %r60, %r58, 0x000000ff;
        redux.sync.max.u32 %r61, %r59, 0x000000ff;
        setp.eq.u32 %p14, %r14, 0;
        @!%p14 bra _PB_21;

            mul.wide.u32 %rd12, %r37, 8; add.u64 %rd12, %rd8, %rd12;
            st.global.v2.u32 [%rd12], {%r60, %r61};
        
_PB_21:
    
_PB_20:

FINE_CLR_CNT:
    setp.eq.u32 %p10, %r14, 0;
    @!%p10 bra _PB_22;

        mul.wide.u32 %rd12, %r37, 4; add.u64 %rd12, %rd3, %rd12; st.global.u32 [%rd12], 0;
        setp.eq.u32 %p12, %r18, 0;
        @!%p12 bra _PB_23;

            add.u32 %r52, %r13, 8; add.u32 %r52, %r52, %r37;
            mul.wide.u32 %rd13, %r52, 4; add.u64 %rd13, %rd3, %rd13; st.global.u32 [%rd13], 0;
        
_PB_23:
    
_PB_22:

FINE_WS_NEXT:
    bar.sync 0;
    bra FINE_WS_LOOP;

UBER_EXIT:
    ret;
}
)PTX";

// --- Module F: Native Hopper Thread Block Cluster (4 SMs) + TMA + DSMEM Kernel (via libcuda cuLaunchKernelEx) ---
// Demonstrates true cross-SM Distributed Shared Memory (DSMEM) for 32x32 super-tile cooperative rasterization:
//   - CTA 0 issues ONE Hopper TMA bulk load (cp.async.bulk) of 64 TriSetup structs (5,120 B) into its SMEM
//   - Hardware Cluster Barrier (barrier.cluster.arrive/wait) synchronizes all 4 SMs in the Cluster
//   - CTAs 0, 1, 2, 3 (4 adjacent 16x16 tiles across 4 distinct SMs) read CTA 0's SMEM directly via
//     Hopper DSMEM (`mapa.shared::cluster.u32` + `ld.shared::cluster.v4.f32`) with ZERO L2/HBM3 replication!
static const char* kPtxClusterDsmem = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_cluster_dsmem_supertile(
    .param .u64 tris_ptr,
    .param .u64 out_checksum_ptr,
    .param .u32 n_tris
)
.reqntid 256, 1, 1
.reqnctapercluster 4, 1, 1
{
    .shared .align 128 .b8 smem_tris[5120]; // 64 x 80B TriSetup
    .shared .align 8   .b64 mbar;
    .reg .u64 %rd<8>;
    .reg .u32 %r<20>;
    .reg .f32 %f<16>;
    .reg .pred %p<8>;

    ld.param.u64 %rd1, [tris_ptr];
    ld.param.u64 %rd2, [out_checksum_ptr];
    ld.param.u32 %r1,  [n_tris];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %cluster_ctarank;     // 0..3 (which 16x16 quadrant in 32x32 super-tile)
    mov.u32 %r4, %cluster_nctarank;    // 4
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, smem_tris;
    mov.u32 %r7, mbar;

    // Init mbarrier on CTA 0
    setp.eq.u32 %p1, %r2, 0;
    @%p1 mbarrier.init.shared::cta.b64 [%r7], 1;
    bar.sync 0;

    // CTA 0 of every 4-SM Cluster performs ONE hardware TMA bulk load for all 4 SMs!
    min.u32 %r8, %r1, 64;
    mul.lo.u32 %r9, %r8, 80;           // bytes = min(n_tris, 64) * 80 (16B-aligned!)
    setp.eq.u32 %p2, %r3, 0;
    and.pred %p3, %p1, %p2;
    @%p3 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r7], %r9;
    @%p3 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r6], [%rd1], %r9, [%r7];

    @!%p2 bra SKIP_TMA_WAIT;
WAIT_TMA:
    mbarrier.try_wait.parity.shared::cta.b64 %p4, [%r7], 0;
    @!%p4 bra WAIT_TMA;
SKIP_TMA_WAIT:

    // Hardware Cluster Barrier across all 4 SMs!
    barrier.cluster.arrive;
    barrier.cluster.wait;

    // Map CTA 0's SMEM into this SM's DSMEM address space!
    mapa.shared::cluster.u32 %r10, %r6, 0;

    // Every thread across all 4 SMs reads TriSetup directly from CTA 0's SMEM via DSMEM!
    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
DSMEM_LOOP:
    setp.ge.u32 %p5, %r11, %r8;
    @%p5 bra DSMEM_DONE;
    mul.lo.u32 %r12, %r11, 80;
    add.u32 %r13, %r10, %r12;
    ld.shared::cluster.v4.f32 {%f2, %f3, %f4, %f5}, [%r13];
    add.f32 %f1, %f1, %f2;
    add.f32 %f1, %f1, %f3;
    add.u32 %r11, %r11, 1;
    bra DSMEM_LOOP;

DSMEM_DONE:
    // Store verification checksum + cluster size from lane 0 of each CTA
    @!%p1 bra _PB_1;

        mul.wide.u32 %rd3, %r5, 8;
        add.u64 %rd3, %rd2, %rd3;
        st.global.f32 [%rd3],   %f1;
        st.global.u32 [%rd3+4], %r4;
    
_PB_1:

    barrier.cluster.arrive;
    barrier.cluster.wait;
    ret;
}
)PTX";

// ============================================================================
// 2. CUDA DRIVER API HELPER TYPES (dlopen libcuda.so.1 — zero nvcc dependency!)
// ============================================================================
namespace {
using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = uint64_t;

struct CUlaunchAttribute_compat {
    int id;
    int pad;
    union {
        struct { unsigned int x, y, z; } clusterDim;
        uint64_t raw[2];
    } value;
};
struct CUlaunchConfig_compat {
    unsigned int gridDimX, gridDimY, gridDimZ;
    unsigned int blockDimX, blockDimY, blockDimZ;
    unsigned int sharedMemBytes;
    CUstream hStream;
    CUlaunchAttribute_compat* attrs;
    unsigned int numAttrs;
};

static bool compile_nvx_module(SmDevice* dev, const char* name, const char* ptx, VkCuModuleNVX* out_mod) {
    return sm_hopper_compile_ptx_module(dev, name, ptx, out_mod);
}

static bool get_nvx_fn(SmDevice* dev, VkCuModuleNVX mod, const char* fn_name, VkCuFunctionNVX* out_fn) {
    if (!mod || !dev->fn.CreateCuFunctionNVX) return false;
    VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr, mod, fn_name};
    VkResult r = dev->fn.CreateCuFunctionNVX(dev->real_dev, &fci, nullptr, out_fn);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[SmRast-Hopper] WARN: vkCreateCuFunctionNVX(%s) failed (%d)\n", fn_name, r);
        *out_fn = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

static void probe_libcuda_hopper(SmDevice* dev, SmHopperBackend& H) {
    void* dl = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!dl) return;
    H.libcuda_dl = dl;
    auto pInit = (CUresult(*)(unsigned))dlsym(dl, "cuInit");
    auto pDevCnt = (CUresult(*)(int*))dlsym(dl, "cuDeviceGetCount");
    auto pDevGet = (CUresult(*)(CUdevice*, int))dlsym(dl, "cuDeviceGet");
    auto pAttr = (CUresult(*)(int*, int, CUdevice))dlsym(dl, "cuDeviceGetAttribute");
    struct SmCuUuid { char bytes[16]; };
    auto pUuid = (CUresult(*)(SmCuUuid*, CUdevice))dlsym(dl, "cuDeviceGetUuid_v2");
    if (!pUuid) pUuid = (CUresult(*)(SmCuUuid*, CUdevice))dlsym(dl, "cuDeviceGetUuid");
    if (!pInit || !pDevCnt || !pDevGet || !pAttr) return;
    if (pInit(0) != 0) return;
    int cnt = 0;
    if (pDevCnt(&cnt) != 0 || cnt <= 0) return;
    bool have_vk_uuid = false;
    uint8_t vk_uuid[16] = {};
    if (dev && dev->pd && dev->pd->inst && dev->pd->inst->fn.GetPhysicalDeviceProperties2) {
        VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idp};
        dev->pd->inst->fn.GetPhysicalDeviceProperties2(dev->pd->real_pd, &p2);
        memcpy(vk_uuid, idp.deviceUUID, 16);
        have_vk_uuid = true;
    }
    CUdevice cdev = 0;
    bool matched = false;
    if (have_vk_uuid && pUuid) {
        for (int i = 0; i < cnt; ++i) {
            CUdevice cand = 0;
            SmCuUuid cu{};
            if (pDevGet(&cand, i) == 0 && pUuid(&cu, cand) == 0 && memcmp(cu.bytes, vk_uuid, 16) == 0) {
                cdev = cand;
                matched = true;
                break;
            }
        }
    } else if (cnt == 1) {
        matched = (pDevGet(&cdev, 0) == 0);
    }
    if (!matched) return;
    H.cu_device_idx = (int)cdev;
    int v = 0;
    if (pAttr(&v, 75 /* MAJOR */, cdev) == 0) H.cc_major = (uint32_t)v;
    if (pAttr(&v, 76 /* MINOR */, cdev) == 0) H.cc_minor = (uint32_t)v;
    if (pAttr(&v, 16 /* MULTIPROCESSOR_COUNT */, cdev) == 0 && v > 0) H.sm_count = (uint32_t)v;
    if (pAttr(&v, 97 /* MAX_SHARED_MEMORY_PER_BLOCK_OPTIN */, cdev) == 0 && v > 0) H.max_smem_optin = (uint32_t)v;
    if (pAttr(&v, 38 /* L2_CACHE_SIZE */, cdev) == 0 && v > 0) H.l2_cache_bytes = (uint32_t)v;
    if (pAttr(&v, 127 /* CLUSTER_LAUNCH */, cdev) == 0) H.has_cluster_launch = (v != 0);
}
} // namespace

// ============================================================================
// 3. LIFECYCLE: INIT & DESTROY
// ============================================================================

bool sm_hopper_init(SmDevice* dev) {
    auto& H = dev->hopper;

    const SmConfig& cfg = sm_config();
    if (!dev->pd || !dev->pd->profile.enable_hopper_ptx) {
        return false;
    }
    if (!dev->has_bda || !dev->fn.CreateCuModuleNVX || !dev->fn.CreateCuFunctionNVX || !dev->fn.CmdCuLaunchKernelNVX) {
        return false;
    }

    if (dev->pd) {
        const SmDeviceCapabilities& caps = dev->pd->caps;
        if (caps.cc_major > 0u) { H.cc_major = caps.cc_major; H.cc_minor = caps.cc_minor; }
        if (caps.sm_count > 0u) H.sm_count = caps.sm_count;
        if (caps.max_smem_optin > 0u) H.max_smem_optin = caps.max_smem_optin;
        if (caps.l2_cache_bytes > 0u) H.l2_cache_bytes = caps.l2_cache_bytes;
    }
    probe_libcuda_hopper(dev, H);
    // Require Hopper sm_90+ (fail closed when CC could not be matched, unless explicit SMRAST_HOPPER_PTX=1)
    if ((H.cc_major == 0 || H.cc_major < 9) && cfg.hopper_ptx != "1") {
        return false;
    }
    H.has_nvx_binary = true;
    H.uber_ctas = std::max(1u, H.sm_count); // 1 co-resident CTA/SM guaranteed deadlock-free on Hopper!
    if (cfg.hopper_uber_ctas >= 1u && cfg.hopper_uber_ctas <= H.sm_count * 2u) {
        H.uber_ctas = cfg.hopper_uber_ctas;
    }

    // Fine-grained toggles for A/B microbenchmarking
    if (cfg.hopper_no_clear) H.use_tma_clear   = false;
    if (cfg.hopper_no_hiz)   H.use_hiz_redux   = false;
    if (cfg.hopper_no_depth) H.use_depth_only  = false;
    if (cfg.hopper_no_fine)  H.use_dpx_fine    = false;
    if (cfg.hopper_no_copy)  H.use_tma_copy    = false;
    H.use_uber_kernel = (dev->pd != nullptr) && dev->pd->profile.hopper_use_uber_kernel;

    // 1. Bind 4 KB PURE DEVICE_LOCAL GPU-resident sync buffer (BDA) for L2-cached atomics & sense-reversing Grid Barrier!
    //    CRITICAL: Must NEVER use HOST_VISIBLE|HOST_COHERENT BAR1 memory (82x slower on GPU atomics: 27 us vs 2,234 us!).
    //    Reuse the zero-initialized tail 4 KB (words 64512..65535) of R.ind_disp_buf (256 KB pure DEVICE_LOCAL HBM3).
    if (dev->rast.slots[0].ind_disp_bda != 0) {
        H.sync_buf = VK_NULL_HANDLE;
        H.sync_mem = VK_NULL_HANDLE;
        H.sync_bda = dev->rast.slots[0].ind_disp_bda + 64512ULL * 4ULL;
    } else {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 4096,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_SHARING_MODE_EXCLUSIVE};
        if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &H.sync_buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, H.sync_buf, &mr);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size,
            sm_find_mem_type_prefer(dev->pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | hv, hv)};
        if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &H.sync_mem) != VK_SUCCESS) return false;
        if (dev->fn.BindBufferMemory(dev->real_dev, H.sync_buf, H.sync_mem, 0) != VK_SUCCESS) return false;
        void* p = nullptr;
        if (dev->fn.MapMemory(dev->real_dev, H.sync_mem, 0, 4096, 0, &p) == VK_SUCCESS && p) {
            memset(p, 0, 4096);
            dev->fn.UnmapMemory(dev->real_dev, H.sync_mem);
        }
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, H.sync_buf};
        H.sync_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
    }

    // 2. Compile Hopper PTX 8.2 (sm_90a) modules in parallel (with CUBIN disk cache & lazy mega-uber)
    auto t0 = std::chrono::steady_clock::now();
    std::atomic<bool> ok_mega_a{false}, ok_v17_a{false}, ok_stn_a{false}, ok_bin_a{false}, ok_fv17_a{false};
    {
        std::vector<std::thread> ths;
        ths.reserve(10u);
        ths.emplace_back([&]() {
            if (compile_nvx_module(dev, "tma_clear_copy", kPtxTmaClearAndCopy, &H.mod_tma_clear)) {
                get_nvx_fn(dev, H.mod_tma_clear, "hopper_tma_clear_u32", &H.fn_tma_clear_u32);
                get_nvx_fn(dev, H.mod_tma_clear, "hopper_tma_clear_u64", &H.fn_tma_clear_u64);
                get_nvx_fn(dev, H.mod_tma_clear, "hopper_tma_clear_16b", &H.fn_tma_clear_16b);
                get_nvx_fn(dev, H.mod_tma_clear, "hopper_bda_copy_buf",   &H.fn_bda_copy_buf);
                get_nvx_fn(dev, H.mod_tma_clear, "hopper_bda_copy_batch", &H.fn_bda_copy_batch);
            }
        });
        ths.emplace_back([&]() {
            if (compile_nvx_module(dev, "hiz_redux", kPtxHizRedux, &H.mod_hiz_redux))
                get_nvx_fn(dev, H.mod_hiz_redux, "hopper_tma_hiz_redux", &H.fn_hiz_redux);
        });
        ths.emplace_back([&]() {
            if (compile_nvx_module(dev, "depth_only", kPtxDepthOnly, &H.mod_depth_only))
                get_nvx_fn(dev, H.mod_depth_only, "hopper_dpx_depth_only", &H.fn_depth_only);
        });
        ths.emplace_back([&]() {
            if (compile_nvx_module(dev, "dpx_fine", kPtxDpxFine, &H.mod_dpx_fine))
                get_nvx_fn(dev, H.mod_dpx_fine, "hopper_dpx_fine", &H.fn_dpx_fine);
        });
        if (H.use_uber_kernel) {
            ths.emplace_back([&]() {
                if (compile_nvx_module(dev, "uber_bin_fine_hiz", kPtxUberBinFineHiz, &H.mod_uber_rast))
                    get_nvx_fn(dev, H.mod_uber_rast, "hopper_uber_bin_fine_hiz", &H.fn_uber_bin_fine);
            });
        }
        if (cfg.hopper_mega_uber && H.use_uber_kernel) {
            ths.emplace_back([&]() {
                ok_mega_a.store(sm_hopper_init_mega_uber(dev), std::memory_order_release);
                H.mega_uber_tried.store(true, std::memory_order_release);
            });
        }
        ths.emplace_back([&]() { ok_v17_a.store(sm_hopper_init_v17(dev), std::memory_order_release); });
        ths.emplace_back([&]() { ok_stn_a.store(sm_hopper_init_stencil(dev), std::memory_order_release); });
        ths.emplace_back([&]() { ok_bin_a.store(sm_hopper_init_bin(dev), std::memory_order_release); });
        ths.emplace_back([&]() { ok_fv17_a.store(sm_hopper_init_fine_v17(dev), std::memory_order_release); });
        for (auto& th : ths) th.join();
    }
    bool ok_mega = ok_mega_a.load(std::memory_order_acquire);
    bool ok_v17  = ok_v17_a.load(std::memory_order_acquire);
    bool ok_stn  = ok_stn_a.load(std::memory_order_acquire);
    bool ok_bin  = ok_bin_a.load(std::memory_order_acquire);
    bool ok_fv17 = ok_fv17_a.load(std::memory_order_acquire);
    bool ok_cluster = sm_hopper_cluster_init(dev);
    if (ok_cluster) {
        auto& S0 = dev->rast.slots[0];
        if (S0.tri_setup_mem && S0.tri_setup_mem_sz && !S0.tri_setup_cu_ptr) {
            sm_hopper_cluster_export_and_import_mem(dev, S0.tri_setup_mem, S0.tri_setup_mem_sz,
                                                    &S0.tri_setup_cu_ptr, &S0.tri_setup_cu_ext);
        }
        if (S0.vis_mem && S0.vis_mem_sz && !S0.vis_cu_ptr) {
            sm_hopper_cluster_export_and_import_mem(dev, S0.vis_mem, S0.vis_mem_sz,
                                                    &S0.vis_cu_ptr, &S0.vis_cu_ext);
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    H.ptx_jit_ms = ms;
    sm_write_icd_telemetry(dev);

    // Populate Multi-Queue Async Compute pool from H20's backend compute queues
    for (auto* sq : dev->queues) {
        if (sq && sq->real_q) H.async_queues.push_back(sq->real_q);
    }

    H.enabled = true;
    H.ready = (H.fn_tma_clear_u32 || H.fn_hiz_redux || H.fn_depth_only || H.fn_dpx_fine || H.fn_uber_bin_fine || H.fn_uber_mega_bf || ok_v17 || ok_stn || ok_bin || ok_fv17);
    if (H.ready && (cfg.prof || cfg.debug_caps || cfg.hopper_debug)) {
        fprintf(stderr,
                "[SmRast-Hopper] ACTIVE: sm_%u%u (%u SMs, %u KB SMEM, %u MB L2, Cluster=%d/%d, AsyncQ=%zu) | "
                "PTX 8.2 JIT %.1f ms (cubin=%u/%u) | TMA=%d HiZ=%d Dep=%d Fine=%d Uber(%u CTAs)=%d MegaUber=%d FusedIP=%d(1cta=%d) SubPaint=%d Paint64=%d/%d SmallStn=%d FineStn=%d DefLight=%d Bin=%d FineV17=%d\n",
                H.cc_major, H.cc_minor, H.sm_count, H.max_smem_optin / 1024u, H.l2_cache_bytes / (1024u * 1024u),
                (int)H.has_cluster_launch, (int)ok_cluster, H.async_queues.size(), ms, H.ptx_cubin_hits.load(), H.ptx_cubin_misses.load(),
                (int)(H.fn_tma_clear_u32 != VK_NULL_HANDLE),
                (int)(H.fn_hiz_redux != VK_NULL_HANDLE),
                (int)(H.fn_depth_only != VK_NULL_HANDLE),
                (int)(H.fn_dpx_fine != VK_NULL_HANDLE),
                H.uber_ctas,
                (int)(H.fn_uber_bin_fine != VK_NULL_HANDLE),
                (int)ok_mega,
                (int)(H.fn_fused_ip != VK_NULL_HANDLE),
                (int)(H.fn_fused_ip_1cta != VK_NULL_HANDLE),
                (int)(H.fn_painter_sub != VK_NULL_HANDLE),
                (int)(H.fn_painter64_bin != VK_NULL_HANDLE),
                (int)(H.fn_painter64_fine != VK_NULL_HANDLE),
                (int)(H.fn_small_stn != VK_NULL_HANDLE),
                (int)(H.fn_fine_stn != VK_NULL_HANDLE),
                (int)(H.fn_def_light != VK_NULL_HANDLE),
                (int)(H.fn_dpx_bin != VK_NULL_HANDLE),
                (int)(H.fn_dpx_fine_v17 != VK_NULL_HANDLE));
    }
    return H.ready;
}

void sm_hopper_print_stats(const SmHopperBackend& H) {
    if (!H.ready) return;
    fprintf(stderr,
            "[SmRast-Hopper-STATS] tma_clear=%llu tma_copy=%llu hiz_redux=%llu dep_only=%llu "
            "dpx_fine=%llu uber_bin_fine=%llu uber_mega=%llu cluster_dsmem=%llu fused_ip=%llu sub_paint=%llu small_stn=%llu fine_stn=%llu def_light=%llu dpx_bin=%llu fine_v17=%llu m5_cls=%llu clr_act=%llu\n",
            (unsigned long long)H.stats.tma_clears.load(),
            (unsigned long long)H.stats.tma_copies.load(),
            (unsigned long long)H.stats.hiz_redux.load(),
            (unsigned long long)H.stats.depth_only.load(),
            (unsigned long long)H.stats.dpx_fine.load(),
            (unsigned long long)H.stats.uber_bin_fine.load(),
            (unsigned long long)H.stats.uber_mega_bin_fine.load(),
            (unsigned long long)H.stats.cluster_dsmem.load(),
            (unsigned long long)H.stats.fused_indprep_idxscan.load(),
            (unsigned long long)H.stats.painter_subtile_fine.load(),
            (unsigned long long)H.stats.small_stencil_only.load(),
            (unsigned long long)H.stats.dpx_fine_stencil.load(),
            (unsigned long long)H.stats.def_light_fine.load(),
            (unsigned long long)H.stats.dpx_bin.load(),
            (unsigned long long)H.stats.dpx_fine_v17.load(),
            (unsigned long long)H.stats.m5_bin_cls.load(),
            (unsigned long long)H.stats.clear_act_tiles.load());
}

void sm_hopper_destroy(SmDevice* dev) {
    auto& H = dev->hopper;
    if (sm_config().hopper_debug || sm_config().prof) {
        sm_hopper_print_stats(H);
    }
    sm_hopper_destroy_fine_v17(dev);
    sm_hopper_destroy_bin(dev);
    sm_hopper_destroy_stencil(dev);
    sm_hopper_destroy_v17(dev);
    sm_hopper_destroy_mega_uber(dev);
    {
        auto& S0 = dev->rast.slots[0];
        if (S0.tri_setup_cu_ext || S0.tri_setup_cu_ptr) {
            sm_hopper_cluster_free_imported_mem(dev, S0.tri_setup_cu_ext, S0.tri_setup_cu_ptr);
            S0.tri_setup_cu_ext = nullptr; S0.tri_setup_cu_ptr = 0;
        }
        if (S0.vis_cu_ext || S0.vis_cu_ptr) {
            sm_hopper_cluster_free_imported_mem(dev, S0.vis_cu_ext, S0.vis_cu_ptr);
            S0.vis_cu_ext = nullptr; S0.vis_cu_ptr = 0;
        }
    }
    sm_hopper_cluster_destroy(dev);
    auto dfn = [&](VkCuFunctionNVX& f) {
        if (f && dev->fn.DestroyCuFunctionNVX) { dev->fn.DestroyCuFunctionNVX(dev->real_dev, f, nullptr); f = VK_NULL_HANDLE; }
    };
    auto dmod = [&](VkCuModuleNVX& m) {
        if (m && dev->fn.DestroyCuModuleNVX) { dev->fn.DestroyCuModuleNVX(dev->real_dev, m, nullptr); m = VK_NULL_HANDLE; }
    };
    dfn(H.fn_tma_clear_u32); dfn(H.fn_tma_clear_u64); dfn(H.fn_tma_clear_16b); dfn(H.fn_bda_copy_buf); dfn(H.fn_bda_copy_batch);
    dfn(H.fn_hiz_redux); dfn(H.fn_depth_only); dfn(H.fn_direct_ddo); dfn(H.fn_dpx_fine); dfn(H.fn_uber_bin_fine);
    dmod(H.mod_tma_clear); dmod(H.mod_hiz_redux); dmod(H.mod_depth_only); dmod(H.mod_dpx_fine); dmod(H.mod_uber_rast);
    if (H.sync_buf) { dev->fn.DestroyBuffer(dev->real_dev, H.sync_buf, nullptr); H.sync_buf = VK_NULL_HANDLE; }
    if (H.sync_mem) { dev->fn.FreeMemory(dev->real_dev, H.sync_mem, nullptr); H.sync_mem = VK_NULL_HANDLE; }
    // Intentionally keep libcuda.so.1 loaded for process lifetime so NVIDIA Vulkan driver teardown never sees an unloaded CUDA handle.
    if (H.cubin_ctx_retained && H.libcuda_dl && H.cu_device_idx >= 0) {
        auto pRel = (CUresult(*)(CUdevice))dlsym(H.libcuda_dl, "cuDevicePrimaryCtxRelease_v2");
        if (!pRel) pRel = (CUresult(*)(CUdevice))dlsym(H.libcuda_dl, "cuDevicePrimaryCtxRelease");
        if (pRel) pRel((CUdevice)H.cu_device_idx);
        H.cubin_ctx_retained = false;
        H.cubin_cu_ctx = nullptr;
    }
    H.libcuda_dl = nullptr;
    H.ready = false;
}

// ============================================================================
// 4. INLINE VK_NVX_BINARY_IMPORT DISPATCH WRAPPERS (ZERO DESCRIPTOR SETS!)
// ============================================================================

static inline void launch_tma_u32(SmCommandBuffer* scb, uint64_t bda, uint64_t bytes, uint32_t pat) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    uint32_t chunks = (uint32_t)((bytes + 4095ULL) / 4096ULL);
    uint32_t grid = std::max(1u, std::min(chunks, H.sm_count * 8u));
    const void* params[] = { &bda, &bytes, &pat };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_tma_clear_u32,
                         grid, 1, 1, 128, 1, 1, 0, 3, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
}

static inline void launch_tma_u64(SmCommandBuffer* scb, uint64_t bda, uint64_t bytes, uint32_t lo, uint32_t hi) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    uint32_t chunks = (uint32_t)((bytes + 4095ULL) / 4096ULL);
    uint32_t grid = std::max(1u, std::min(chunks, H.sm_count * 8u));
    const void* params[] = { &bda, &bytes, &lo, &hi };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_tma_clear_u64,
                         grid, 1, 1, 128, 1, 1, 0, 4, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
}

static inline void launch_tma_16b(SmCommandBuffer* scb, uint64_t bda, uint64_t bytes, const uint32_t p[4]) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    uint32_t chunks = (uint32_t)((bytes + 4095ULL) / 4096ULL);
    uint32_t grid = std::max(1u, std::min(chunks, H.sm_count * 8u));
    uint32_t p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    const void* params[] = { &bda, &bytes, &p0, &p1, &p2, &p3 };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_tma_clear_16b,
                         grid, 1, 1, 128, 1, 1, 0, 6, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
}

bool sm_hopper_try_clear(SmCommandBuffer* scb,
                         SmImage* const col_imgs[8],
                         SmImage* dep_img,
                         uint32_t W, uint32_t H_px,
                         uint32_t clear_mask,
                         const uint32_t clear_words[8][4],
                         float clear_depth,
                         uint32_t clear_stencil,
                         bool is_partial,
                         const uint32_t /*clear_rect*/[4]) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (!H.ready || !H.use_tma_clear || !H.fn_tma_clear_u32 || !H.fn_tma_clear_u64 || !H.fn_tma_clear_16b) return false;
    if (is_partial || W == 0 || H_px == 0) return false;

    // Verify all targeted buffers have valid 16B-aligned BDAs
    for (uint32_t i = 0; i < 8u; ++i) {
        if ((clear_mask & (1u << i)) && col_imgs[i]) {
            if (col_imgs[i]->attach_bda == 0 || (col_imgs[i]->attach_bda & 15ULL) != 0) return false;
        }
    }
    if ((clear_mask & 256u) && dep_img) {
        if (dep_img->attach_bda == 0 || (dep_img->attach_bda & 15ULL) != 0) return false;
        if (dep_img->hiz_buf && (dep_img->hiz_bda == 0 || (dep_img->hiz_bda & 15ULL) != 0)) return false;
    }
    auto& CS = dev->rast.slot(scb->cur_rast_slot);
    if ((clear_mask & 512u) && (CS.vis_bda == 0 || CS.tile_count_bda == 0)) return false;
    if ((clear_mask & 1024u) && dep_img && dep_img->stencil_buf && dep_img->stencil_bda == 0) return false;

    const uint32_t clr_tx = (W + 15u) / 16u;
    const uint32_t clr_ty = (H_px + 15u) / 16u;
    const uint64_t total_px = (uint64_t)W * (uint64_t)H_px;

    for (uint32_t i = 0; i < 8u; ++i) {
        if (!(clear_mask & (1u << i)) || !col_imgs[i]) continue;
        uint32_t bc = sm_format_bpp_code(col_imgs[i]->format);
        uint32_t bpp = sm_format_bpp(col_imgs[i]->format);
        uint64_t bytes = col_imgs[i]->linear_aliased
                         ? ((uint64_t)col_imgs[i]->row_pitch_bytes * H_px)
                         : (((total_px * bpp) + 3ULL) & ~3ULL);
        if (bc == 1u) {
            launch_tma_u64(scb, col_imgs[i]->attach_bda, bytes, clear_words[i][0], clear_words[i][1]);
        } else if (bc == 2u) {
            launch_tma_16b(scb, col_imgs[i]->attach_bda, bytes, clear_words[i]);
        } else {
            launch_tma_u32(scb, col_imgs[i]->attach_bda, bytes, clear_words[i][0]);
        }
    }
    if ((clear_mask & 256u) && dep_img) {
        uint32_t dbits = 0;
        memcpy(&dbits, &clear_depth, 4);
        launch_tma_u32(scb, dep_img->attach_bda, total_px * 4ULL, dbits);
        if (dep_img->hiz_buf && dep_img->hiz_bda) {
            launch_tma_u64(scb, dep_img->hiz_bda, (uint64_t)clr_tx * clr_ty * 8ULL, dbits, dbits);
        }
    }
    if (clear_mask & 512u) {
        launch_tma_u64(scb, CS.vis_bda, total_px * 8ULL, 0xFFFFFFFFu, 0xFFFFFFFFu);
        uint64_t tc_bytes = (uint64_t)(clr_tx * clr_ty * 2u + 8u) * 4ULL;
        launch_tma_u32(scb, CS.tile_count_bda, tc_bytes, 0u);
    }
    if ((clear_mask & 1024u) && dep_img && dep_img->stencil_buf && dep_img->stencil_bda) {
        launch_tma_u32(scb, dep_img->stencil_bda, total_px * 4ULL, clear_stencil & 0xFFu);
    }

    H.stats.tma_clears.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_clear_u32_range(SmCommandBuffer* scb,
                                   uint64_t dst_bda,
                                   uint64_t byte_size,
                                   uint32_t value) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (!H.ready || !H.use_tma_clear || !H.fn_tma_clear_u32) return false;
    if (dst_bda == 0 || (dst_bda & 15ULL) != 0 || byte_size == 0 || (byte_size & 3ULL) != 0) return false;
    launch_tma_u32(scb, dst_bda, byte_size, value);
    H.stats.tma_clears.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_bda_copy_buf(SmCommandBuffer* scb, uint64_t src_bda, uint64_t dst_bda, uint64_t byte_size) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (!H.ready || !H.use_tma_copy || !H.fn_bda_copy_buf) return false;
    if (src_bda == 0 || dst_bda == 0 || byte_size == 0) return false;
    const uint64_t align_or = src_bda | dst_bda | byte_size;
    const uint64_t n_items = ((align_or & 15ULL) == 0ULL) ? (byte_size >> 4u)
                           : (((align_or & 3ULL) == 0ULL) ? (byte_size >> 2u) : byte_size);
    const uint32_t max_g = std::max(1u, H.sm_count * 4u);
    const uint32_t grid = (uint32_t)std::max<uint64_t>(1ULL, std::min<uint64_t>((n_items + 255ULL) >> 8u, max_g));
    const void* params[] = { &src_bda, &dst_bda, &byte_size };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_bda_copy_buf,
                         grid, 1, 1, 256, 1, 1, 0, 3, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.tma_copies.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_bda_copy_batch(SmCommandBuffer* scb, uint64_t src_bda, uint64_t dst_bda,
                                  const VkBufferCopy* regions, uint32_t count) {
    static_assert(sizeof(VkBufferCopy) == 24u && offsetof(VkBufferCopy, srcOffset) == 0u &&
                  offsetof(VkBufferCopy, dstOffset) == 8u && offsetof(VkBufferCopy, size) == 16u,
                  "VkBufferCopy layout must match hopper_bda_copy_batch PTX (24 bytes)");
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    auto& R = dev->rast;
    if (!H.ready || !H.use_tma_copy || !H.fn_bda_copy_batch || !R.copy_desc_ptr || R.copy_desc_bda == 0ULL) return false;
    if (src_bda == 0ULL || dst_bda == 0ULL || !regions || count == 0u || count > (SmRasterEngine::MAX_COPY_DESCS >> 2u)) return false;
    const uint32_t base = sm_ring_alloc_range(dev, R.copy_desc_ring, count);
    memcpy(R.copy_desc_ptr + base, regions, (size_t)count * sizeof(VkBufferCopy));
    const uint64_t desc_bda = R.copy_desc_bda + (uint64_t)base * sizeof(VkBufferCopy);
    const uint32_t grid = (count + 7u) >> 3u;
    const void* params[] = { &src_bda, &dst_bda, &desc_bda, &count };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_bda_copy_batch,
                         grid, 1, 1, 256, 1, 1, 0, 4, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.tma_copies.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_hiz_update(SmCommandBuffer* scb,
                              uint64_t active_tiles_bda,
                              uint64_t depth_bda,
                              uint64_t hiz_bda,
                              uint64_t disp_cmds_bda,
                              uint64_t vis_bda,
                              uint32_t W, uint32_t H_px,
                              uint32_t tx, uint32_t ty,
                              uint32_t direct_2d_flags,
                              uint32_t ws_cursor,
                              uint32_t launch_wgs) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (!H.ready || !H.use_hiz_redux || !H.fn_hiz_redux) return false;
    if (depth_bda == 0 || hiz_bda == 0 || disp_cmds_bda == 0) return false;
    // Only intercept when we have a known grid count (direct_2d or persistent work-stealing!)
    bool is_d2d = (direct_2d_flags & 1u) != 0u;
    if (ws_cursor == 0 && !is_d2d) return false;
    if (ws_cursor != 0 && active_tiles_bda == 0 && !is_d2d) return false;

    const bool kPersEnvH = sm_config().persistent_wgs_explicit;
    uint32_t cap = kPersEnvH ? std::max(1u, launch_wgs) : std::max(launch_wgs, H.sm_count * 8u);
    uint32_t gx = (ws_cursor != 0) ? std::min<uint32_t>(cap, std::max<uint32_t>(1u, tx * ty)) : tx;
    uint32_t gy = (ws_cursor != 0) ? 1u : ty;
    const void* params[] = {
        &active_tiles_bda, &depth_bda, &hiz_bda, &disp_cmds_bda, &vis_bda,
        &W, &H_px, &tx, &direct_2d_flags, &ty, &ws_cursor
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_hiz_redux,
                         gx, gy, 1, 256, 1, 1, 0, 11, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.hiz_redux.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_depth_only(SmCommandBuffer* scb,
                              uint64_t tris_bda,
                              uint64_t vis_bda,
                              uint64_t depth_bda,
                              uint64_t active_tiles_bda,
                              uint64_t disp_cmds_bda,
                              uint32_t W, uint32_t H_px,
                              uint32_t depth_write,
                              uint32_t tx, uint32_t ty,
                              bool direct_2d,
                              uint32_t ws_cursor,
                              uint32_t launch_wgs) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (!H.ready || !H.use_depth_only || !H.fn_depth_only) return false;
    if ((depth_write & 6u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    if (tris_bda == 0 || vis_bda == 0 || depth_bda == 0 || disp_cmds_bda == 0) return false;
    if (ws_cursor == 0 && !direct_2d) return false;
    if (ws_cursor != 0 && active_tiles_bda == 0 && !direct_2d) return false;

    uint32_t tx_flags = tx | (direct_2d ? 0x80000000u : 0u);
    const bool kPersEnvD = sm_config().persistent_wgs_explicit;
    uint32_t cap = kPersEnvD ? std::max(1u, launch_wgs) : std::max(launch_wgs, H.sm_count * 8u);
    uint32_t gx = (ws_cursor != 0) ? std::min<uint32_t>(cap, std::max<uint32_t>(1u, tx * ty)) : tx;
    uint32_t gy = (ws_cursor != 0) ? 1u : ty;
    const void* params[] = {
        &tris_bda, &vis_bda, &depth_bda, &active_tiles_bda, &disp_cmds_bda,
        &W, &H_px, &depth_write, &tx_flags, &ty, &ws_cursor
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_depth_only,
                         gx, gy, 1, 256, 1, 1, 0, 11, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.depth_only.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_fine(SmCommandBuffer* scb,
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
                        uint32_t launch_wgs) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    if (!H.ready || !H.use_dpx_fine || !H.fn_dpx_fine) return false;
    if (tris_bda == 0 || tile_counts_bda == 0 || tile_bins_bda == 0 || vis_bda == 0 || depth_bda == 0 || disp_cmds_bda == 0)
        return false;
    // Guard: handle standard peel_mode==0, !MSAA, !small_tri_direct, !per_layer_nanite, !blend_order
    if ((flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x -> Vulkan fallback
    if ((flags & 65536u) != 0u) return false;     // small_tri_direct -> Vulkan fallback
    if ((flags2 & 131072u) != 0u) return false;   // per_layer_nanite -> Vulkan fallback
    if ((flags2 & 2u) != 0u) return false;        // blend_order -> Vulkan fallback
    bool is_d2d = (flags & 32768u) != 0u;
    bool use_ws = (flags2 & 4u) != 0u;
    if (!use_ws && !is_d2d) return false;         // indirect active-tile count requires ws or d2d
    if (use_ws && active_tiles_bda == 0 && !is_d2d) return false;
    if ((flags & 8192u) != 0u && tile_hiz_bda == 0) return false;
    if ((flags2 & 4096u) != 0u && tile_hiz_bda == 0) return false;

    uint32_t gx = use_ws ? std::max(1u, launch_wgs) : tx;
    uint32_t gy = use_ws ? 1u : ty;
    const void* params[] = {
        &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda,
        &active_tiles_bda, &tile_hiz_bda, &disp_cmds_bda,
        &W, &H_px, &tx, &max_tris_per_tile, &flags, &ty, &min_db, &max_db, &flags2, &meta_idx
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_dpx_fine,
                         gx, gy, 1, 256, 1, 1, 0, 18, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.dpx_fine.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm_hopper_try_uber_bin_fine_hiz(SmCommandBuffer* scb,
                                     uint64_t clip_verts_bda,
                                     uint64_t tris_bda,
                                     uint64_t tile_counts_bda,
                                     uint64_t tile_bins_bda,
                                     uint64_t vis_bda,
                                     uint64_t depth_bda,
                                     uint64_t active_tiles_bda,
                                     uint64_t tile_hiz_bda,
                                     uint64_t disp_cmds_bda,
                                     uint32_t total_tris,
                                     uint32_t vert_stride_vec4,
                                     uint32_t W, uint32_t H_px,
                                     uint32_t tx, uint32_t ty,
                                     uint32_t max_tris_per_tile,
                                     uint32_t bin_flags,
                                     uint32_t fine_flags,
                                     uint32_t fine_flags2,
                                     float vp_x, float vp_y, float vp_w, float vp_h,
                                     float vp_min_d, float vp_max_d,
                                     int32_t sc_x0, int32_t sc_y0, int32_t sc_x1, int32_t sc_y1,
                                     uint32_t tris_per_inst, uint32_t verts_per_inst,
                                     float min_db, float max_db,
                                     uint32_t meta_idx,
                                     uint64_t sync_bda) {
    auto* dev = scb->dev;
    auto& H = dev->hopper;
    uint64_t eff_sync_bda = sync_bda ? sync_bda : H.sync_bda;
    if (!H.ready || !H.use_uber_kernel || !H.fn_uber_bin_fine || eff_sync_bda == 0) return false;
    if (total_tris == 0 || clip_verts_bda == 0 || tris_bda == 0 || tile_counts_bda == 0 ||
        tile_bins_bda == 0 || vis_bda == 0 || depth_bda == 0 || active_tiles_bda == 0 || disp_cmds_bda == 0)
        return false;
    // Eligibility guards: standard TRIANGLE_LIST (topo == 0), no depth_bias, no fused_quad/small_tri_coop,
    // no user clip/cull distances, depth_op in {LESS, LEQUAL, GREATER, GEQUAL, ALWAYS} or !dtest
    uint32_t topo = (bin_flags >> 8u) & 7u;
    if (topo != 0u) return false;
    if (((bin_flags | fine_flags) & 0x30000000u) != 0u) return false; // MSAA 2x/4x -> Vulkan fallback
    if ((bin_flags & (4096u | 65536u | 131072u)) != 0u) return false;
    if ((fine_flags & 65536u) != 0u) return false;
    if ((fine_flags2 & (2u | 65536u)) != 0u) return false;
    if ((fine_flags2 & 4096u) != 0u && tile_hiz_bda == 0) return false;
    uint32_t dop = (fine_flags >> 4u) & 7u;
    bool dtest = ((fine_flags & 8u) != 0u) && ((fine_flags2 & 1u) == 0u);
    if (dtest && !(dop == 1u || dop == 3u || dop == 4u || dop == 6u || dop == 7u)) return false;

    uint32_t grid_ctas = H.uber_ctas;
    const void* params[] = {
        &clip_verts_bda, &tris_bda, &tile_counts_bda, &tile_bins_bda, &vis_bda, &depth_bda,
        &active_tiles_bda, &tile_hiz_bda, &disp_cmds_bda, &eff_sync_bda,
        &total_tris, &vert_stride_vec4, &W, &H_px, &tx, &ty, &max_tris_per_tile,
        &bin_flags, &fine_flags, &fine_flags2,
        &vp_x, &vp_y, &vp_w, &vp_h, &vp_min_d, &vp_max_d,
        &sc_x0, &sc_y0, &sc_x1, &sc_y1,
        &tris_per_inst, &verts_per_inst, &min_db, &max_db, &meta_idx
    };
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX, nullptr, H.fn_uber_bin_fine,
                         grid_ctas, 1, 1, 256, 1, 1, 0, 35, params, 0, nullptr};
    dev->fn.CmdCuLaunchKernelNVX(scb->real_cb, &li);
    H.stats.uber_bin_fine.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// ============================================================================
// 5. NATIVE HOPPER 4-SM THREAD BLOCK CLUSTER + TMA + DSMEM ENGINE (libcuda.so.1)
// ============================================================================

bool sm_hopper_run_cluster_dsmem_selftest(SmDevice* dev, double* out_us) {
    auto& H = dev->hopper;
    if (!H.libcuda_dl || !H.has_cluster_launch) return false;

    auto pInit      = (CUresult(*)(unsigned))dlsym(H.libcuda_dl, "cuInit");
    auto pDevGet    = (CUresult(*)(CUdevice*, int))dlsym(H.libcuda_dl, "cuDeviceGet");
    auto pRetainCtx = (CUresult(*)(CUcontext*, CUdevice))dlsym(H.libcuda_dl, "cuDevicePrimaryCtxRetain");
    auto pSetCtx    = (CUresult(*)(CUcontext))dlsym(H.libcuda_dl, "cuCtxSetCurrent");
    auto pModLoad   = (CUresult(*)(CUmodule*, const void*, unsigned, int*, void**))dlsym(H.libcuda_dl, "cuModuleLoadDataEx");
    auto pModGetFn  = (CUresult(*)(CUfunction*, CUmodule, const char*))dlsym(H.libcuda_dl, "cuModuleGetFunction");
    auto pMemAlloc  = (CUresult(*)(CUdeviceptr*, size_t))dlsym(H.libcuda_dl, "cuMemAlloc_v2");
    auto pMemFree   = (CUresult(*)(CUdeviceptr))dlsym(H.libcuda_dl, "cuMemFree_v2");
    auto pMemcpyH2D = (CUresult(*)(CUdeviceptr, const void*, size_t))dlsym(H.libcuda_dl, "cuMemcpyHtoD_v2");
    auto pMemcpyD2H = (CUresult(*)(void*, CUdeviceptr, size_t))dlsym(H.libcuda_dl, "cuMemcpyDtoH_v2");
    auto pLaunchEx  = (CUresult(*)(const CUlaunchConfig_compat*, CUfunction, void**, void**))dlsym(H.libcuda_dl, "cuLaunchKernelEx");
    auto pCtxSync   = (CUresult(*)())dlsym(H.libcuda_dl, "cuCtxSynchronize");
    auto pFuncAttr  = (CUresult(*)(CUfunction, int, int))dlsym(H.libcuda_dl, "cuFuncSetAttribute");
    if (!pInit || !pDevGet || !pRetainCtx || !pSetCtx || !pModLoad || !pModGetFn ||
        !pMemAlloc || !pMemFree || !pMemcpyH2D || !pMemcpyD2H || !pLaunchEx || !pCtxSync)
        return false;

    CUdevice cdev = 0;
    CUcontext ctx = nullptr;
    if (pInit(0) != 0 || pDevGet(&cdev, 0) != 0 || pRetainCtx(&ctx, cdev) != 0 || pSetCtx(ctx) != 0)
        return false;

    if (!H.cu_cluster_fn) {
        char errbuf[2048] = {0};
        int opts[2] = { 5, 6 };
        void* vals[2] = { errbuf, (void*)sizeof(errbuf) };
        if (pModLoad(&H.cu_cluster_mod, kPtxClusterDsmem, 2, opts, vals) != 0) {
            fprintf(stderr, "[SmRast-Hopper-Cluster] PTX JIT failed: %s\n", errbuf);
            return false;
        }
        if (pModGetFn(&H.cu_cluster_fn, H.cu_cluster_mod, "hopper_cluster_dsmem_supertile") != 0)
            return false;
        if (pFuncAttr) pFuncAttr(H.cu_cluster_fn, 9 /* CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED */, 1);
    }

    const uint32_t n_tris = 64;
    const uint32_t n_clusters = std::max(1u, H.sm_count / 4u); // e.g. 19 clusters x 4 SMs = 76 SMs on H20!
    const uint32_t n_ctas = n_clusters * 4u;
    std::vector<float> h_tris(n_tris * 20, 0.0f);
    double expected_sum = 0.0;
    for (uint32_t i = 0; i < n_tris; ++i) {
        h_tris[i * 20 + 0] = (float)(i + 1) * 0.25f;
        h_tris[i * 20 + 1] = (float)(i + 1) * 0.50f;
        expected_sum += (double)h_tris[i * 20 + 0] + (double)h_tris[i * 20 + 1];
    }

    CUdeviceptr d_tris = 0, d_out = 0;
    if (pMemAlloc(&d_tris, h_tris.size() * sizeof(float)) != 0) return false;
    if (pMemAlloc(&d_out, n_ctas * 8) != 0) { pMemFree(d_tris); return false; }
    pMemcpyH2D(d_tris, h_tris.data(), h_tris.size() * sizeof(float));

    CUlaunchAttribute_compat attr{};
    attr.id = 4; // CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    attr.value.clusterDim = { 4, 1, 1 };

    CUlaunchConfig_compat cfg{};
    cfg.gridDimX = n_ctas; cfg.gridDimY = 1; cfg.gridDimZ = 1;
    cfg.blockDimX = 256;   cfg.blockDimY = 1; cfg.blockDimZ = 1;
    cfg.sharedMemBytes = 0;
    cfg.hStream = nullptr;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    uint32_t nt = n_tris;
    void* args[] = { &d_tris, &d_out, &nt };

    // Warmup + timed 100 iterations
    int rc = pLaunchEx(&cfg, H.cu_cluster_fn, args, nullptr);
    pCtxSync();
    if (rc != 0) {
        pMemFree(d_tris); pMemFree(d_out);
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 100; ++it) {
        pLaunchEx(&cfg, H.cu_cluster_fn, args, nullptr);
    }
    pCtxSync();
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100.0;
    if (out_us) *out_us = us;

    struct OutPair { float sum; uint32_t nctarank; };
    std::vector<OutPair> h_out(n_ctas);
    pMemcpyD2H(h_out.data(), d_out, n_ctas * sizeof(OutPair));
    pMemFree(d_tris);
    pMemFree(d_out);

    bool ok = true;
    for (uint32_t i = 0; i < n_ctas; ++i) {
        if (h_out[i].nctarank != 4u || std::fabs((double)h_out[i].sum - expected_sum) > 1e-2) {
            fprintf(stderr, "[SmRast-Hopper-Cluster] MISMATCH CTA %u: sum=%.4f (want %.4f) nctarank=%u\n",
                    i, h_out[i].sum, expected_sum, h_out[i].nctarank);
            ok = false;
            break;
        }
    }
    if (ok) H.stats.cluster_dsmem.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

// Opt 16.1: Hopper sm_90a / Blackwell sm_90 60MB L2 Cache Policy & L2::256B Prefetch Expansion + Automatic Safe Fallback
static std::string sm_hopper_expand_l2_ptx(const char* raw_ptx, bool enable_l2, bool portable_sm90) {
    std::string out(raw_ptx);
    auto rep_all = [&](const char* tok, const char* val) {
        size_t tlen = strlen(tok), vlen = strlen(val), pos = 0;
        while ((pos = out.find(tok, pos)) != std::string::npos) {
            out.replace(pos, tlen, val);
            pos += vlen;
        }
    };
    if (portable_sm90) {
        rep_all(".target sm_90a", ".target sm_90");
    }
    if (enable_l2) {
        rep_all("/*L2_INIT*/",
                ".reg .u64 %rd_ef, %rd_el;\n"
                "    createpolicy.fractional.L2::evict_first.b64 %rd_ef, 1.0;\n"
                "    createpolicy.fractional.L2::evict_last.b64 %rd_el, 1.0;");
        rep_all("/*L2P_256*/", ".L2::cache_hint.L2::256B");
        rep_all("/*L2P*/",     ".L2::cache_hint");
        rep_all("/*EF*/",      ", %rd_ef");
        rep_all("/*EL*/",      ", %rd_el");
    } else {
        rep_all("/*L2_INIT*/", "");
        rep_all("/*L2P_256*/", "");
        rep_all("/*L2P*/",     "");
        rep_all("/*EF*/",      "");
        rep_all("/*EL*/",      "");
    }
    return out;
}

static bool sm_compile_ptx_to_cubin_ptxas(const char* ptx, size_t ptx_len,
                                          uint32_t cc_major, uint32_t cc_minor, bool is_arch_a,
                                          std::vector<uint8_t>& out_cubin) {
    static const std::string kPtxas = []() -> std::string {
        const char* cands[] = {"/usr/local/cuda/bin/ptxas", "/usr/bin/ptxas"};
        for (const char* c : cands) if (access(c, X_OK) == 0) return c;
        return {};
    }();
    if (kPtxas.empty()) return false;
    static std::atomic<uint64_t> g_seq{0u};
    const uint64_t seq = g_seq.fetch_add(1u);
    const std::string base = "/tmp/smrast_ptxas_" + std::to_string((int)getpid()) + "_" + std::to_string((unsigned long long)seq);
    const std::string in_p = base + ".ptx";
    const std::string out_p = base + ".cubin";
    if (!smrast::common::write_file_atomic(in_p, reinterpret_cast<const uint8_t*>(ptx), ptx_len, false)) return false;
    char arch[32];
    std::snprintf(arch, sizeof(arch), "-arch=sm_%u%u%s", cc_major, cc_minor, is_arch_a ? "a" : "");
    char a0[] = "ptxas"; char a1[] = "-O3"; char a3[] = "-o";
    char* argv[] = {a0, a1, arch, a3, const_cast<char*>(out_p.c_str()), const_cast<char*>(in_p.c_str()), nullptr};
    pid_t child = -1;
    bool ok = false;
    if (posix_spawn(&child, kPtxas.c_str(), nullptr, nullptr, argv, environ) == 0 && child > 0) {
        int st = 0;
        while (waitpid(child, &st, 0) < 0 && errno == EINTR) {}
        if (WIFEXITED(st) && WEXITSTATUS(st) == 0) {
            ok = smrast::common::read_file_bounded(out_p, 64u * 1024u * 1024u, out_cubin) &&
                 out_cubin.size() >= 4u && std::memcmp(out_cubin.data(), "\x7f" "ELF", 4) == 0;
        }
    }
    unlink(in_p.c_str());
    unlink(out_p.c_str());
    if (!ok) out_cubin.clear();
    return ok;
}

static bool sm_compile_ptx_to_cubin_culink(SmDevice* dev, const char* name,
                                           const char* ptx, size_t ptx_len,
                                           std::vector<uint8_t>& out_cubin) {
    auto& H = dev->hopper;
    void* dl = H.libcuda_dl;
    if (!dl || H.cu_device_idx < 0) return false;
    typedef void* CUlinkState;
    auto pRet = (CUresult(*)(CUcontext*, CUdevice))dlsym(dl, "cuDevicePrimaryCtxRetain");
    auto pSet = (CUresult(*)(CUcontext))dlsym(dl, "cuCtxSetCurrent");
    auto pCreate = (CUresult(*)(unsigned, int*, void**, CUlinkState*))dlsym(dl, "cuLinkCreate_v2");
    auto pAdd = (CUresult(*)(CUlinkState, int, void*, size_t, const char*, unsigned, int*, void**))dlsym(dl, "cuLinkAddData_v2");
    auto pComp = (CUresult(*)(CUlinkState, void**, size_t*))dlsym(dl, "cuLinkComplete");
    auto pDest = (CUresult(*)(CUlinkState))dlsym(dl, "cuLinkDestroy");
    if (!pRet || !pSet || !pCreate || !pAdd || !pComp || !pDest) return false;
    CUcontext ctx = nullptr;
    {
        std::lock_guard<std::mutex> lk(H.cubin_ctx_mtx);
        if (!H.cubin_cu_ctx) {
            if (pRet(&ctx, (CUdevice)H.cu_device_idx) != 0 || !ctx) return false;
            H.cubin_cu_ctx = ctx;
            H.cubin_ctx_retained = true;
        }
        ctx = (CUcontext)H.cubin_cu_ctx;
    }
    if (pSet(ctx) != 0) return false;
    int opts[1] = {8 /* CU_JIT_TARGET_FROM_CUCONTEXT */};
    void* vals[1] = {nullptr};
    CUlinkState ls = nullptr;
    if (pCreate(1u, opts, vals, &ls) != 0 || !ls) return false;
    bool ok = false;
    if (pAdd(ls, 1 /* CU_JIT_INPUT_PTX */, const_cast<char*>(ptx), ptx_len + 1u, name ? name : "mod.ptx", 0u, nullptr, nullptr) == 0) {
        void* img = nullptr;
        size_t sz = 0u;
        if (pComp(ls, &img, &sz) == 0 && img && sz >= 4u && sz <= 64u * 1024u * 1024u &&
            std::memcmp(img, "\x7f" "ELF", 4) == 0) {
            out_cubin.assign(static_cast<const uint8_t*>(img), static_cast<const uint8_t*>(img) + sz);
            ok = true;
        }
    }
    pDest(ls);
    return ok;
}

static std::string sm_hopper_drv_ver(const SmDevice* dev) {
    if (dev && dev->pd && dev->pd->caps.driver_ver.valid) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%u.%u.%u", dev->pd->caps.driver_ver.major,
                      dev->pd->caps.driver_ver.minor, dev->pd->caps.driver_ver.patch);
        return buf;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%x", (dev && dev->pd) ? dev->pd->caps.driver_version : 0u);
    return buf;
}

bool sm_hopper_compile_ptx_module(SmDevice* dev, const char* name, const char* raw_ptx, VkCuModuleNVX* out_mod) {
    if (!dev->fn.CreateCuModuleNVX) return false;
    auto& H = dev->hopper;
    const bool kNoHopperL2 = sm_config().no_hopper_l2;
    const bool has_l2_tok = (strstr(raw_ptx, "/*L2_INIT*/") != nullptr);
    // Keep .target sm_90a on Hopper (cc 9.x); rewrite to forward-compatible .target sm_90 on Blackwell+ (cc >= 10.x)!
    const bool portable_sm90 = (dev->pd != nullptr) && dev->pd->profile.hopper_portable_sm90;
    const bool is_arch_a = (!portable_sm90 && H.cc_major == 9u && H.cc_minor == 0u);
    const std::string drv_str = sm_hopper_drv_ver(dev);
    const auto cache_root = smrast::common::resolve_cache_root(sm_config().shader_cache_dir);
    auto try_once = [&](const char* ptx, bool l2_policy, bool log_err) -> bool {
        const size_t ptx_len = strlen(ptx);
        const std::string cubin_path = (H.cc_major >= 9u)
            ? smrast::common::make_ptx_cubin_path(cache_root.dir, name, ptx, ptx_len,
                                                  H.cc_major, H.cc_minor, is_arch_a, drv_str, portable_sm90, l2_policy)
            : std::string();
        if (!cubin_path.empty() && !H.cubin_disabled.load(std::memory_order_acquire)) {
            std::vector<uint8_t> cubin;
            if (smrast::common::read_file_bounded(cubin_path, 64u * 1024u * 1024u, cubin) &&
                cubin.size() >= 4u && std::memcmp(cubin.data(), "\x7f" "ELF", 4) == 0) {
                VkCuModuleCreateInfoNVX cmci{VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX, nullptr, cubin.size(), cubin.data()};
                if (dev->fn.CreateCuModuleNVX(dev->real_dev, &cmci, nullptr, out_mod) == VK_SUCCESS && *out_mod != VK_NULL_HANDLE) {
                    H.ptx_cubin_hits.fetch_add(1u, std::memory_order_relaxed);
                    return true;
                }
                unlink(cubin_path.c_str());
                *out_mod = VK_NULL_HANDLE;
            }
            cubin.clear();
            bool built = sm_compile_ptx_to_cubin_ptxas(ptx, ptx_len, H.cc_major, H.cc_minor, is_arch_a, cubin) ||
                         sm_compile_ptx_to_cubin_culink(dev, name, ptx, ptx_len, cubin);
            if (built) {
                VkCuModuleCreateInfoNVX cmci{VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX, nullptr, cubin.size(), cubin.data()};
                VkResult cr = dev->fn.CreateCuModuleNVX(dev->real_dev, &cmci, nullptr, out_mod);
                if (cr == VK_SUCCESS && *out_mod != VK_NULL_HANDLE) {
                    smrast::common::write_file_atomic(cubin_path, cubin.data(), cubin.size(), false);
                    H.ptx_cubin_misses.fetch_add(1u, std::memory_order_relaxed);
                    return true;
                }
                if (!H.cubin_disabled.exchange(true, std::memory_order_acq_rel) && sm_config().hopper_debug) {
                    fprintf(stderr, "[SmRast-Hopper] INFO: driver rejected CUBIN for %s (r=%d); using PTX text\n", name, (int)cr);
                }
                *out_mod = VK_NULL_HANDLE;
            }
        }
        VkCuModuleCreateInfoNVX mci{VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX, nullptr, ptx_len + 1u, ptx};
        VkResult r = dev->fn.CreateCuModuleNVX(dev->real_dev, &mci, nullptr, out_mod);
        if (r == VK_SUCCESS && *out_mod != VK_NULL_HANDLE) return true;
        if (log_err) {
            fprintf(stderr, "[SmRast-Hopper] CreateCuModuleNVX(%s) failed: %d\n", name, (int)r);
            if (dev->hopper.libcuda_dl) {
                auto pRet = (CUresult(*)(CUcontext*, CUdevice))dlsym(dev->hopper.libcuda_dl, "cuDevicePrimaryCtxRetain");
                auto pSet = (CUresult(*)(CUcontext))dlsym(dev->hopper.libcuda_dl, "cuCtxSetCurrent");
                auto pMod = (CUresult(*)(CUmodule*, const void*, unsigned, int*, void**))dlsym(dev->hopper.libcuda_dl, "cuModuleLoadDataEx");
                if (pRet && pSet && pMod) {
                    CUcontext c = nullptr; pRet(&c, 0); pSet(c);
                    char ebuf[4096] = {};
                    int opts[2] = {5, 6};
                    void* vals[2] = {ebuf, (void*)(uintptr_t)sizeof(ebuf)};
                    CUmodule m = nullptr;
                    pMod(&m, ptx, 2, opts, vals);
                    if (ebuf[0]) fprintf(stderr, "[SmRast-Hopper] ptxas(%s): %s\n", name, ebuf);
                }
            }
        }
        *out_mod = VK_NULL_HANDLE;
        return false;
    };
    if (!has_l2_tok) {
        if (!portable_sm90) return try_once(raw_ptx, false, true);
        std::string port_ptx = sm_hopper_expand_l2_ptx(raw_ptx, false, true);
        return try_once(port_ptx.c_str(), false, true);
    }
    if (!kNoHopperL2) {
        std::string l2_ptx = sm_hopper_expand_l2_ptx(raw_ptx, true, portable_sm90);
        if (try_once(l2_ptx.c_str(), true, false)) return true;
        fprintf(stderr, "[SmRast-Hopper] WARN: L2 cache policy compilation failed for %s, falling back to plain PTX\n", name);
    }
    std::string plain_ptx = sm_hopper_expand_l2_ptx(raw_ptx, false, portable_sm90);
    return try_once(plain_ptx.c_str(), false, true);
}
