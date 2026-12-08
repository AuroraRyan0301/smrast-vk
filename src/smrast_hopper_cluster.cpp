// smrast_hopper_cluster.cpp — Real VK_KHR_external_memory_fd + VK_KHR_external_semaphore_fd
// Native Hopper (sm_90a) 4-SM Thread Block Cluster + TMA + Cross-SM DSMEM Super-Tile Raster Engine
//
// Architecture:
//   - Zero-copy Vulkan -> CUDA buffer import via VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
//     (tri_setup_buf, vis_buf, depth attach_buf, tile_hiz_buf).
//   - Zero-CPU-stall GPU-to-GPU handoff via VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT:
//       Vulkan QueueSubmit(signals vk_to_cu_sem)
//       -> cuWaitExternalSemaphoresAsync(cu_stream)
//       -> cuLaunchKernelEx(clusterDim = {4, 1, 1})
//       -> cuSignalExternalSemaphoresAsync(cu_stream)
//       -> next Vulkan QueueSubmit(waits on cu_to_vk_sem).
//   - Each 4-SM Cluster owns one 32x32 Super-Tile (4 adjacent 16x16 tiles, 1 CTA/SM):
//       1. Cooperative 4-SM TMA (cp.async.bulk.shared::cluster.global) streams 256 TriSetups/chunk
//          (64 tris/CTA = 5,120 B per TMA transaction) straight from HBM3 into each CTA's SMEM.
//       2. Each CTA culls its 64 tris against the shared 32x32 Super-Tile AABB & builds canonical edges.
//       3. Hardware barrier.cluster.arrive/wait synchronizes all 4 SMs on-chip.
//       4. Each CTA reads surviving canonical edges from ALL 4 peer SMs via mapa.shared::cluster +
//          ld.shared::cluster.v4.f32 (DSMEM crossbar!) and rasterizes its 16x16 quadrant directly
//          into vis_buf (and optionally fused depth_buf + redux.sync tile_hiz_buf).
//     Result: ZERO tile_bins HBM3 traffic and 4x fewer TriSetup HBM3 reads!

#include "smrast_internal.h"
#include "smrast_hopper_ptx.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <dlfcn.h>
#include <unistd.h>
#include <algorithm>
#include <vector>

namespace {

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUexternalMemory = void*;
using CUexternalSemaphore = void*;
using CUdeviceptr = uint64_t;

// Exact CUDA Driver API ABI structs (frozen since CUDA 10.0, verified for CUDA 12.2 x86_64)
struct CUDA_EXTERNAL_MEMORY_HANDLE_DESC_compat {
    int type; // 1 = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD
    int pad0;
    union {
        int fd;
        struct { void* handle; const void* name; } win32;
        const void* nvSciBufObject;
    } handle;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_MEMORY_BUFFER_DESC_compat {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_compat {
    int type; // 1 = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD
    int pad0;
    union {
        int fd;
        struct { void* handle; const void* name; } win32;
        const void* nvSciSyncObj;
    } handle;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_compat {
    struct {
        struct { unsigned long long value; } fence;
        union { void* fence; unsigned long long reserved; } nvSciSync;
        struct { unsigned long long key; } keyedMutex;
        unsigned int reserved[12];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_compat {
    struct {
        struct { unsigned long long value; } fence;
        union { void* fence; unsigned long long reserved; } nvSciSync;
        struct { unsigned long long key; unsigned int timeoutMs; } keyedMutex;
        unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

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

struct CuClusterApi {
    CUresult (*Init)(unsigned) = nullptr;
    CUresult (*DeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*PrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*CtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*StreamCreate)(CUstream*, unsigned) = nullptr;
    CUresult (*StreamDestroy)(CUstream) = nullptr;
    CUresult (*ModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**) = nullptr;
    CUresult (*ModuleUnload)(CUmodule) = nullptr;
    CUresult (*ModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*FuncSetAttribute)(CUfunction, int, int) = nullptr;
    CUresult (*LaunchKernelEx)(const CUlaunchConfig_compat*, CUfunction, void**, void**) = nullptr;
    CUresult (*ImportExternalMemory)(CUexternalMemory*, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC_compat*) = nullptr;
    CUresult (*DestroyExternalMemory)(CUexternalMemory) = nullptr;
    CUresult (*ExternalMemoryGetMappedBuffer)(CUdeviceptr*, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_BUFFER_DESC_compat*) = nullptr;
    CUresult (*ImportExternalSemaphore)(CUexternalSemaphore*, const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_compat*) = nullptr;
    CUresult (*DestroyExternalSemaphore)(CUexternalSemaphore) = nullptr;
    CUresult (*WaitExternalSemaphoresAsync)(const CUexternalSemaphore*, const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_compat*, unsigned, CUstream) = nullptr;
    CUresult (*SignalExternalSemaphoresAsync)(const CUexternalSemaphore*, const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_compat*, unsigned, CUstream) = nullptr;
    CUresult (*MemFree)(CUdeviceptr) = nullptr;

    bool load(void* dl) {
        if (!dl) return false;
#define LSYM(field, name) field = reinterpret_cast<decltype(field)>(dlsym(dl, name))
        LSYM(Init, "cuInit");
        LSYM(DeviceGet, "cuDeviceGet");
        LSYM(PrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
        LSYM(CtxSetCurrent, "cuCtxSetCurrent");
        LSYM(StreamCreate, "cuStreamCreate");
        LSYM(StreamDestroy, "cuStreamDestroy_v2");
        if (!StreamDestroy) LSYM(StreamDestroy, "cuStreamDestroy");
        LSYM(ModuleLoadDataEx, "cuModuleLoadDataEx");
        LSYM(ModuleUnload, "cuModuleUnload");
        LSYM(ModuleGetFunction, "cuModuleGetFunction");
        LSYM(FuncSetAttribute, "cuFuncSetAttribute");
        LSYM(LaunchKernelEx, "cuLaunchKernelEx");
        LSYM(ImportExternalMemory, "cuImportExternalMemory");
        LSYM(DestroyExternalMemory, "cuDestroyExternalMemory");
        LSYM(ExternalMemoryGetMappedBuffer, "cuExternalMemoryGetMappedBuffer");
        LSYM(ImportExternalSemaphore, "cuImportExternalSemaphore");
        LSYM(DestroyExternalSemaphore, "cuDestroyExternalSemaphore");
        LSYM(WaitExternalSemaphoresAsync, "cuWaitExternalSemaphoresAsync");
        LSYM(SignalExternalSemaphoresAsync, "cuSignalExternalSemaphoresAsync");
        LSYM(MemFree, "cuMemFree_v2");
#undef LSYM
        return Init && DeviceGet && PrimaryCtxRetain && CtxSetCurrent && StreamCreate &&
               ModuleLoadDataEx && ModuleGetFunction && LaunchKernelEx &&
               ImportExternalMemory && DestroyExternalMemory && ExternalMemoryGetMappedBuffer &&
               ImportExternalSemaphore && DestroyExternalSemaphore &&
               WaitExternalSemaphoresAsync && SignalExternalSemaphoresAsync && MemFree;
    }
};

static CuClusterApi g_cu_api;

// ============================================================================
// Native Hopper sm_90a 4-SM Cluster + TMA + Cross-SM DSMEM Super-Tile Kernel
// ============================================================================
// Grid:  gridDimX = stx * sty * 4  (where stx = (tiles_x+1)/2, sty = (tiles_y+1)/2)
//        clusterDim = {4, 1, 1}, blockDim = {256, 1, 1}
// Rank mapping inside each 32x32 Super-Tile:
//   rank 0 -> tile (stx_i*2 + 0, sty_i*2 + 0)
//   rank 1 -> tile (stx_i*2 + 1, sty_i*2 + 0)
//   rank 2 -> tile (stx_i*2 + 0, sty_i*2 + 1)
//   rank 3 -> tile (stx_i*2 + 1, sty_i*2 + 1)
//
// Each chunk processes 256 TriSetups (64 per SM via 5,120B TMA bulk copy!).
// Surviving triangles overlapping the 32x32 Super-Tile are compacted into each SM's SMEM
// and broadcast across all 4 SMs via DSMEM (mapa.shared::cluster + ld.shared::cluster).
// ZERO tile_bins HBM3 round-trip!
static const char* kPtxClusterDsmemSuperTileRaster = R"PTX(
.version 8.2
.target sm_90a
.address_size 64

.visible .entry hopper_cluster_dsmem_supertile_bin_fine(
    .param .u64 tris_ptr,
    .param .u64 vis_ptr,
    .param .u64 depth_ptr,
    .param .u64 hiz_ptr,
    .param .u32 total_tris,
    .param .u32 width,
    .param .u32 height,
    .param .u32 tiles_x,
    .param .u32 tiles_y,
    .param .u32 flags,
    .param .u32 flags2,
    .param .f32 min_db,
    .param .f32 max_db
)
.reqntid 256, 1, 1
.reqnctapercluster 4, 1, 1
{
    // Shared memory layout (~11.5 KB/CTA -> high occupancy + full DSMEM sharing across 4 SMs!)
    .shared .align 16 .f32 s_raw[1280];     // 64 * 20 floats = 5,120 bytes (exact 16B multiple for TMA!)
    .shared .align 16 .f32 s_e0[256];       // 64 * vec4 (ax, ay, dx, dy)
    .shared .align 16 .f32 s_e1[256];
    .shared .align 16 .f32 s_e2[256];
    .shared .align 16 .f32 s_bbox[256];     // 64 * vec4 (minx, miny, maxx+1, maxy+1)
    .shared .align 16 .f32 s_zinv[256];     // 64 * vec4 (z0, z1, z2, inv_area)
    .shared .align 16 .u32 s_tid_tl[64];    // (tid & 0x1FFFFFFF) | (tl_mask << 29)
    .shared .align 8  .b64 s_mbar[1];
    .shared .align 16 .u32 s_wmin[8];
    .shared .align 16 .u32 s_wmax[8];
    .shared .align 4  .u32 s_surv_cnt;

    .reg .u64 %rd<16>;
    .reg .u32 %r<72>;
    .reg .f32 %f<58>;
    .reg .pred %p<24>;

    ld.param.u64 %rd1, [tris_ptr];
    ld.param.u64 %rd2, [vis_ptr];
    ld.param.u64 %rd3, [depth_ptr];
    ld.param.u64 %rd4, [hiz_ptr];

    ld.param.u32 %r1, [total_tris];
    ld.param.u32 %r2, [width];
    ld.param.u32 %r3, [height];
    ld.param.u32 %r4, [tiles_x];
    ld.param.u32 %r5, [tiles_y];
    ld.param.u32 %r6, [flags];
    ld.param.u32 %r7, [flags2];
    ld.param.f32 %f1, [min_db];
    ld.param.f32 %f2, [max_db];

    mov.u32 %r8,  %tid.x;             // local_tid 0..255
    and.b32 %r9,  %r8, 15;            // lx 0..15
    shr.u32 %r10, %r8, 4;             // ly 0..15
    shr.u32 %r11, %r8, 5;             // warp_id 0..7
    and.b32 %r12, %r8, 31;            // lane_id 0..31

    mov.u32 %r13, %cluster_ctarank;   // 0..3
    mov.u32 %r14, %clusterid.x;       // super-tile linear index 0..(stx*sty-1)
    add.u32 %r15, %r4, 1; shr.u32 %r15, %r15, 1; // stx = (tiles_x + 1) / 2
    rem.u32 %r16, %r14, %r15;         // st_ix
    div.u32 %r17, %r14, %r15;         // st_iy

    // Super-tile pixel bounds [st_x0, st_x1) x [st_y0, st_y1)
    shl.b32 %r18, %r16, 5;            // st_x0 = st_ix * 32
    shl.b32 %r19, %r17, 5;            // st_y0 = st_iy * 32
    add.u32 %r20, %r18, 32;           // st_x1
    add.u32 %r21, %r19, 32;           // st_y1
    cvt.rn.f32.u32 %f3, %r18;         // f_st_x0
    cvt.rn.f32.u32 %f4, %r19;         // f_st_y0
    cvt.rn.f32.u32 %f5, %r20;         // f_st_x1
    cvt.rn.f32.u32 %f6, %r21;         // f_st_y1

    // This CTA's 16x16 tile coordinates
    shl.b32 %r22, %r16, 1;
    and.b32 %r23, %r13, 1;
    add.u32 %r22, %r22, %r23;         // tile_x = st_ix*2 + (rank & 1)
    shl.b32 %r24, %r17, 1;
    shr.u32 %r25, %r13, 1;
    add.u32 %r24, %r24, %r25;         // tile_y = st_iy*2 + (rank >> 1)

    // This thread's pixel coordinate (px, py)
    shl.b32 %r26, %r22, 4; add.u32 %r26, %r26, %r9;  // px
    shl.b32 %r27, %r24, 4; add.u32 %r27, %r27, %r10; // py
    setp.lt.u32 %p1, %r26, %r2;
    setp.lt.u32 %p2, %r27, %r3;
    and.pred %p1, %p1, %p2;           // %p1 = in_bounds

    cvt.rn.f32.u32 %f7, %r26; add.f32 %f7, %f7, 0f3F000000; // fx = px + 0.5
    cvt.rn.f32.u32 %f8, %r27; add.f32 %f8, %f8, 0f3F000000; // fy = py + 0.5

    // Decode depth flags
    and.b32 %r28, %r7, 1;             // late_z
    and.b32 %r29, %r6, 8;             // raw dtest
    setp.ne.u32 %p2, %r29, 0;
    setp.eq.u32 %p3, %r28, 0;
    and.pred %p2, %p2, %p3;           // %p2 = dtest
    shr.u32 %r30, %r6, 4; and.b32 %r30, %r30, 7; // dop
    setp.eq.u32 %p3, %r30, 4;
    setp.eq.u32 %p4, %r30, 6;
    or.pred %p3, %p3, %p4;            // %p3 = greater_wins
    and.b32 %r31, %r6, 262144;        // db_en

    // Load initial depth & vis state for this pixel
    mov.f32 %f9, 0f3F800000;          // best_z = 1.0 (or 0.0 if greater_wins)
    @%p3 mov.f32 %f9, 0f00000000;
    mov.u32 %r32, 0xFFFFFFFF;         // best_tid = invalid
    mov.f32 %f10, 0f3F800000;         // orig_z
    @%p3 mov.f32 %f10, 0f00000000;
    mov.u32 %r33, 0;                  // updated = 0

    @!%p1 bra CL_INIT_DONE;
    mad.lo.u32 %r34, %r27, %r2, %r26; // pix_idx = py * W + px
    mul.wide.u32 %rd5, %r34, 4; add.u64 %rd5, %rd3, %rd5;
    ld.global.f32 %f10, [%rd5];       // orig_z = depth_buf[pix_idx]
    @%p2 mov.f32 %f9, %f10;           // if dtest: best_z = orig_z
    // Check existing vis_buf if not overwritten yet
    mul.wide.u32 %rd6, %r34, 8; add.u64 %rd6, %rd2, %rd6;
    ld.global.u64 %rd7, [%rd6];
    cvt.u32.u64 %r35, %rd7;           // existing vis_tid
    setp.ne.u32 %p5, %r35, 0xFFFFFFFF;
    @!%p5 bra CL_INIT_DONE;
    shr.u64 %rd8, %rd7, 32;
    cvt.u32.u64 %r36, %rd8;
    mov.b32 %f11, %r36;               // existing vis_z
    // If existing vis_buf already has a closer pixel, honor it
    setp.le.u32 %p6, %r36, 0x3F800000;
    @!%p6 bra CL_INIT_DONE;
    sub.u32 %r35, 0x3F800000, %r36;
    selp.u32 %r36, %r35, %r36, %p3;
    mov.b32 %f11, %r36;               // decoded existing vis_z
    cvt.u32.u64 %r35, %rd7;           // existing vis_tid
    setp.lt.f32 %p6, %f11, %f9;
    setp.gt.f32 %p7, %f11, %f9;
    @%p3 mov.pred %p6, %p7;
    @%p6 mov.f32 %f9, %f11;
    @%p6 mov.u32 %r32, %r35;
CL_INIT_DONE:
    // Depth bounds check on existing depth
    setp.ne.u32 %p8, %r31, 0;
    @!%p8 bra CL_DB_OK;
    setp.lt.f32 %p9, %f10, %f1;
    setp.gt.f32 %p10, %f10, %f2;
    or.pred %p9, %p9, %p10;
    @%p9 mov.pred %p1, 0;             // disable pixel if outside depth bounds
CL_DB_OK:

    // Initialize TMA mbarrier once (thread 0)
    mov.u32 %r37, s_mbar;
    mov.u32 %r38, s_raw;
    setp.eq.u32 %p5, %r8, 0;
    @%p5 mbarrier.init.shared::cta.b64 [%r37], 1;
    bar.sync 0;

    // Precompute SMEM base addresses for DSMEM mapping
    mov.u32 %r39, s_surv_cnt;
    mov.u32 %r40, s_bbox;
    mov.u32 %r41, s_e0;
    mov.u32 %r42, s_e1;
    mov.u32 %r43, s_e2;
    mov.u32 %r44, s_zinv;
    mov.u32 %r45, s_tid_tl;

    mov.u32 %r46, 0;                  // chunk_base = 0
    mov.u32 %r47, 0;                  // mbar_parity = 0

CL_CHUNK_LOOP:
    setp.ge.u32 %p5, %r46, %r1;
    @%p5 bra CL_CHUNKS_DONE;

    // Each CTA loads its 64-tri slice via Hopper TMA (cp.async.bulk)!
    shl.b32 %r48, %r13, 6;            // rank * 64
    add.u32 %r48, %r46, %r48;         // cta_tri_base = chunk_base + rank*64
    mov.u32 %r49, 0;                  // cta_ntris
    setp.lt.u32 %p6, %r48, %r1;
    @!%p6 bra CL_NO_TMA;
    sub.u32 %r49, %r1, %r48;
    min.u32 %r49, %r49, 64;           // cta_ntris = min(64, total_tris - cta_tri_base)

    setp.eq.u32 %p7, %r8, 0;
    @!%p7 bra CL_TMA_WAIT;
    st.shared.u32 [s_surv_cnt], 0;
    mul.lo.u32 %r50, %r49, 80;        // bytes = cta_ntris * 80 (always 16B multiple!)
    mul.wide.u32 %rd5, %r48, 80;
    add.u64 %rd5, %rd1, %rd5;
    mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r37], %r50;
    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r38], [%rd5], %r50, [%r37];
CL_TMA_WAIT:
    bar.sync 0;
CL_TMA_SPIN:
    mbarrier.try_wait.parity.shared::cta.b64 %p7, [%r37], %r47;
    @!%p7 bra CL_TMA_SPIN;
    xor.b32 %r47, %r47, 1;
    bra CL_BUILD_EDGES;

CL_NO_TMA:
    setp.eq.u32 %p7, %r8, 0;
    @%p7 st.shared.u32 [s_surv_cnt], 0;
    bar.sync 0;

CL_BUILD_EDGES:
    // Threads 0..63 test their triangle against the 32x32 Super-Tile AABB & compact into SMEM
    setp.lt.u32 %p6, %r8, %r49;
    @!%p6 bra CL_CLUSTER_SYNC_1;

    mul.lo.u32 %r50, %r8, 80;
    add.u32 %r51, %r38, %r50;
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%r51];     // x0, y0, z0, inv_w0
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%r51+16];  // x1, y1, z1, inv_w1
    ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%r51+32];  // x2, y2, z2, inv_w2
    ld.shared.f32    %f24,                     [%r51+48];  // inv_area

    setp.eq.f32 %p7, %f24, 0f00000000;
    @%p7 bra CL_CLUSTER_SYNC_1;

    // Triangle AABB
    min.f32 %f25, %f12, %f16; min.f32 %f25, %f25, %f20; // minx
    min.f32 %f26, %f13, %f17; min.f32 %f26, %f26, %f21; // miny
    max.f32 %f27, %f12, %f16; max.f32 %f27, %f27, %f20; // maxx
    max.f32 %f28, %f13, %f17; max.f32 %f28, %f28, %f21; // maxy
    add.f32 %f27, %f27, 0f3F800000;                     // maxx + 1
    add.f32 %f28, %f28, 0f3F800000;                     // maxy + 1

    // Reject if triangle does NOT overlap this 32x32 Super-Tile
    setp.le.f32 %p7, %f27, %f3; @%p7 bra CL_CLUSTER_SYNC_1; // maxx+1 <= st_x0
    setp.ge.f32 %p7, %f25, %f5; @%p7 bra CL_CLUSTER_SYNC_1; // minx >= st_x1
    setp.le.f32 %p7, %f28, %f4; @%p7 bra CL_CLUSTER_SYNC_1; // maxy+1 <= st_y0
    setp.ge.f32 %p7, %f26, %f6; @%p7 bra CL_CLUSTER_SYNC_1; // miny >= st_y1

    // Allocate slot in this CTA's SMEM survivor list
    atom.shared.add.u32 %r52, [s_surv_cnt], 1;
    shl.b32 %r53, %r52, 4; // slot * 16 bytes

    // Canonical watertight edges matching smrast_fine.comp / hopper_dpx_fine BIT-EXACTLY!
    // e0 = make_edge(s1, s2), top-left(s2 - s1): d0y < 0 || (d0y == 0 && d0x > 0)
    sub.f32 %f29, %f20, %f16; sub.f32 %f30, %f21, %f17; // d0x, d0y
    setp.lt.f32 %p8, %f17, %f21; setp.eq.f32 %p9, %f17, %f21; setp.lt.f32 %p10, %f16, %f20;
    and.pred %p9, %p9, %p10; or.pred %p8, %p8, %p9;
    selp.f32 %f35, %f16, %f20, %p8; selp.f32 %f36, %f17, %f21, %p8; // ax0, ay0
    add.u32 %r57, %r41, %r53; st.shared.v4.f32 [%r57], {%f35, %f36, %f29, %f30};
    setp.lt.f32 %p8, %f30, 0f00000000; setp.eq.f32 %p9, %f30, 0f00000000; setp.gt.f32 %p10, %f29, 0f00000000;
    and.pred %p9, %p9, %p10; or.pred %p8, %p8, %p9;
    selp.u32 %r54, 0x20000000, 0, %p8;

    // e1 = make_edge(s2, s0), top-left(s0 - s2)
    sub.f32 %f31, %f12, %f20; sub.f32 %f32, %f13, %f21; // d1x, d1y
    setp.lt.f32 %p8, %f21, %f13; setp.eq.f32 %p9, %f21, %f13; setp.lt.f32 %p10, %f20, %f12;
    and.pred %p9, %p9, %p10; or.pred %p8, %p8, %p9;
    selp.f32 %f35, %f20, %f12, %p8; selp.f32 %f36, %f21, %f13, %p8; // ax1, ay1
    add.u32 %r57, %r42, %r53; st.shared.v4.f32 [%r57], {%f35, %f36, %f31, %f32};
    setp.lt.f32 %p8, %f32, 0f00000000; setp.eq.f32 %p9, %f32, 0f00000000; setp.gt.f32 %p10, %f31, 0f00000000;
    and.pred %p9, %p9, %p10; or.pred %p8, %p8, %p9;
    selp.u32 %r55, 0x40000000, 0, %p8; or.b32 %r54, %r54, %r55;

    // e2 = make_edge(s0, s1), top-left(s1 - s0)
    sub.f32 %f33, %f16, %f12; sub.f32 %f34, %f17, %f13; // d2x, d2y
    setp.lt.f32 %p8, %f13, %f17; setp.eq.f32 %p9, %f13, %f17; setp.lt.f32 %p10, %f12, %f16;
    and.pred %p9, %p9, %p10; or.pred %p8, %p8, %p9;
    selp.f32 %f35, %f12, %f16, %p8; selp.f32 %f36, %f13, %f17, %p8; // ax2, ay2
    add.u32 %r57, %r43, %r53; st.shared.v4.f32 [%r57], {%f35, %f36, %f33, %f34};
    setp.lt.f32 %p8, %f34, 0f00000000; setp.eq.f32 %p9, %f34, 0f00000000; setp.gt.f32 %p10, %f33, 0f00000000;
    and.pred %p9, %p9, %p10; or.pred %p8, %p8, %p9;
    selp.u32 %r55, 0x80000000, 0, %p8; or.b32 %r54, %r54, %r55;

    add.u32 %r56, %r48, %r8;          // global tid = cta_tri_base + local_i
    and.b32 %r56, %r56, 0x1FFFFFFF;
    or.b32  %r56, %r56, %r54;

    add.u32 %r57, %r40, %r53; st.shared.v4.f32 [%r57], {%f25, %f26, %f27, %f28}; // bbox
    add.u32 %r57, %r44, %r53; st.shared.v4.f32 [%r57], {%f14, %f18, %f22, %f24}; // z0,z1,z2,inv_area
    shl.b32 %r58, %r52, 2;
    add.u32 %r57, %r45, %r58; st.shared.u32    [%r57], %r56;

CL_CLUSTER_SYNC_1:
    // Hardware 4-SM Cluster Barrier! Every SM's surviving triangles are now visible via DSMEM!
    barrier.cluster.arrive;
    barrier.cluster.wait;

    // Cross-SM DSMEM Rasterization Loop over all 4 peer SMs (rank 0, 1, 2, 3)!
    @!%p1 bra CL_CLUSTER_SYNC_2;

    mov.u32 %r59, 0; // peer_rank = 0..3
CL_PEER_LOOP:
    setp.ge.u32 %p6, %r59, 4;
    @%p6 bra CL_CLUSTER_SYNC_2;

    // Map peer SM's SMEM symbols into our DSMEM address space!
    mapa.shared::cluster.u32 %r60, %r39, %r59; // peer s_surv_cnt
    ld.shared::cluster.u32 %r61, [%r60];
    setp.eq.u32 %p6, %r61, 0;
    @%p6 bra CL_PEER_NEXT;

    mapa.shared::cluster.u32 %r62, %r40, %r59; // peer s_bbox
    mapa.shared::cluster.u32 %r63, %r41, %r59; // peer s_e0
    mapa.shared::cluster.u32 %r64, %r42, %r59; // peer s_e1
    mapa.shared::cluster.u32 %r65, %r43, %r59; // peer s_e2
    mapa.shared::cluster.u32 %r66, %r44, %r59; // peer s_zinv
    mapa.shared::cluster.u32 %r67, %r45, %r59; // peer s_tid_tl

    mov.u32 %r68, 0; // j = 0 .. peer_cnt-1
CL_TRI_LOOP:
    setp.ge.u32 %p6, %r68, %r61;
    @%p6 bra CL_PEER_NEXT;

    shl.b32 %r69, %r68, 4;
    add.u32 %r70, %r62, %r69;
    ld.shared::cluster.v4.f32 {%f25, %f26, %f27, %f28}, [%r70]; // peer bbox via DSMEM!
    setp.lt.f32 %p7, %f7, %f25; @%p7 bra CL_TRI_NEXT;
    setp.ge.f32 %p7, %f7, %f27; @%p7 bra CL_TRI_NEXT;
    setp.lt.f32 %p7, %f8, %f26; @%p7 bra CL_TRI_NEXT;
    setp.ge.f32 %p7, %f8, %f28; @%p7 bra CL_TRI_NEXT;

    // Load canonical edges & z from peer SM's SMEM via DSMEM!
    add.u32 %r70, %r63, %r69; ld.shared::cluster.v4.f32 {%f12, %f13, %f14, %f15}, [%r70]; // e0
    add.u32 %r70, %r64, %r69; ld.shared::cluster.v4.f32 {%f16, %f17, %f18, %f19}, [%r70]; // e1
    add.u32 %r70, %r65, %r69; ld.shared::cluster.v4.f32 {%f20, %f21, %f22, %f23}, [%r70]; // e2
    shl.b32 %r71, %r68, 2; add.u32 %r70, %r67, %r71;
    ld.shared::cluster.u32 %r56, [%r70]; // tid_tl

    // Evaluate e0 = dx0 * (fy - ay0) - dy0 * (fx - ax0) (exact Kahan 2-FMA)
    sub.f32 %f35, %f7, %f12; sub.f32 %f36, %f8, %f13;
    mul.rn.f32 %f37, %f15, %f35; neg.f32 %f56, %f37; fma.rn.f32 %f56, %f15, %f35, %f56; neg.f32 %f37, %f37; fma.rn.f32 %f38, %f14, %f36, %f37; sub.rn.f32 %f38, %f38, %f56; // e0
    and.b32 %r54, %r56, 0x20000000;
    setp.ne.u32 %p8, %r54, 0;
    setp.lt.f32 %p9, %f38, 0f00000000;
    setp.le.f32 %p10, %f38, 0f00000000;
    @!%p8 mov.pred %p9, %p10;
    @%p9 bra CL_TRI_NEXT;

    // Evaluate e1 = dx1 * (fy - ay1) - dy1 * (fx - ax1) (exact Kahan 2-FMA)
    sub.f32 %f35, %f7, %f16; sub.f32 %f36, %f8, %f17;
    mul.rn.f32 %f37, %f19, %f35; neg.f32 %f56, %f37; fma.rn.f32 %f56, %f19, %f35, %f56; neg.f32 %f37, %f37; fma.rn.f32 %f39, %f18, %f36, %f37; sub.rn.f32 %f39, %f39, %f56; // e1
    and.b32 %r54, %r56, 0x40000000;
    setp.ne.u32 %p8, %r54, 0;
    setp.lt.f32 %p9, %f39, 0f00000000;
    setp.le.f32 %p10, %f39, 0f00000000;
    @!%p8 mov.pred %p9, %p10;
    @%p9 bra CL_TRI_NEXT;

    // Evaluate e2 = dx2 * (fy - ay2) - dy2 * (fx - ax2) (exact Kahan 2-FMA)
    sub.f32 %f35, %f7, %f20; sub.f32 %f36, %f8, %f21;
    mul.rn.f32 %f37, %f23, %f35; neg.f32 %f56, %f37; fma.rn.f32 %f56, %f23, %f35, %f56; neg.f32 %f37, %f37; fma.rn.f32 %f40, %f22, %f36, %f37; sub.rn.f32 %f40, %f40, %f56; // e2
    and.b32 %r54, %r56, 0x80000000;
    setp.ne.u32 %p8, %r54, 0;
    setp.lt.f32 %p9, %f40, 0f00000000;
    setp.le.f32 %p10, %f40, 0f00000000;
    @!%p8 mov.pred %p9, %p10;
    @%p9 bra CL_TRI_NEXT;

    // Pixel inside triangle! Compute canonical interpolated depth pz = z0 + (z1-z0)*l1 + (z2-z0)*l2
    add.u32 %r70, %r66, %r69; ld.shared::cluster.v4.f32 {%f41, %f42, %f43, %f44}, [%r70]; // z0,z1,z2,inv_area
    mul.rn.f32 %f45, %f38, %f44; // l0
    mul.rn.f32 %f46, %f39, %f44; // l1
    sub.rn.f32 %f47, 0f3F800000, %f45; sub.rn.f32 %f47, %f47, %f46; // l2
    sub.rn.f32 %f42, %f42, %f41;
    sub.rn.f32 %f43, %f43, %f41;
    fma.rn.f32 %f48, %f46, %f42, %f41;
    fma.rn.f32 %f48, %f47, %f43, %f48;
    max.f32 %f48, %f48, 0f00000000;
    min.f32 %f48, %f48, 0f3F800000; // pz

    and.b32 %r55, %r56, 0x1FFFFFFF; // tid
    // Depth test: LESS(1), LEQUAL(3), GREATER(4), GEQUAL(6), ALWAYS(7) or !dtest
    @!%p2 bra CL_ACCEPT;
    setp.eq.u32 %p8, %r30, 7; @%p8 bra CL_ACCEPT;
    setp.eq.u32 %p8, %r30, 1;
    @%p8 setp.lt.f32 %p9, %f48, %f9;
    @%p8 bra CL_DTEST_CHECK;
    setp.eq.u32 %p8, %r30, 3;
    @%p8 setp.le.f32 %p9, %f48, %f9;
    @%p8 bra CL_DTEST_CHECK;
    setp.eq.u32 %p8, %r30, 4;
    @%p8 setp.gt.f32 %p9, %f48, %f9;
    @%p8 bra CL_DTEST_CHECK;
    setp.ge.f32 %p9, %f48, %f9; // GEQUAL(6)
CL_DTEST_CHECK:
    @!%p9 bra CL_TRI_NEXT;

CL_ACCEPT:
    mov.f32 %f9, %f48;
    mov.u32 %r32, %r55;
    mov.u32 %r33, 1;

CL_TRI_NEXT:
    add.u32 %r68, %r68, 1;
    bra CL_TRI_LOOP;

CL_PEER_NEXT:
    add.u32 %r59, %r59, 1;
    bra CL_PEER_LOOP;

CL_CLUSTER_SYNC_2:
    // Ensure all 4 SMs finish reading peer DSMEM before next TMA chunk overwrites SMEM!
    barrier.cluster.arrive;
    barrier.cluster.wait;
    add.u32 %r46, %r46, 256;
    bra CL_CHUNK_LOOP;

CL_CHUNKS_DONE:
    // Write final winning pixel to vis_buf (+ optional fused depth_buf & redux.sync Hi-Z!)
    and.b32 %r50, %r7, 2048;          // direct_dep_w
    and.b32 %r51, %r7, 4096;          // direct_hiz_w
    setp.ne.u32 %p11, %r50, 0;
    setp.ne.u32 %p12, %r51, 0;
    and.pred %p12, %p12, %p11;

    @!%p1 bra CL_HIZ_REDUX;
    setp.eq.u32 %p6, %r33, 0;
    @%p6 bra CL_HIZ_REDUX;

    mad.lo.u32 %r34, %r27, %r2, %r26;
    @%p11 bra CL_WRITE_DIRECT_DEP;

    // Pack uint64_t vis matching smrast_fine.comp:
    //   !dtest || dop==7 -> (~tid << 32) | tid
    //   greater_wins     -> ((0x3F800000 - depth_bits) << 32) | tid
    //   less/lequal      -> (depth_bits << 32) | tid
    setp.eq.u32 %p8, %r30, 7;
    not.pred %p9, %p2;
    or.pred %p8, %p8, %p9;
    mov.b32 %r52, %f9;
    and.b32 %r52, %r52, 0x7FFFFFFF;
    sub.u32 %r53, 0x3F800000, %r52;
    selp.u32 %r52, %r53, %r52, %p3;
    not.b32 %r54, %r32;
    selp.u32 %r52, %r54, %r52, %p8;
    mov.b64 %rd7, {%r32, %r52};
    mul.wide.u32 %rd6, %r34, 8; add.u64 %rd6, %rd2, %rd6;
    st.global.u64 [%rd6], %rd7;
    bra CL_HIZ_REDUX;

CL_WRITE_DIRECT_DEP:
    mul.wide.u32 %rd5, %r34, 4; add.u64 %rd5, %rd3, %rd5;
    st.global.f32 [%rd5], %f9;
    mov.f32 %f10, %f9;

CL_HIZ_REDUX:
    @!%p12 bra CL_EXIT;
    // Skip out-of-bounds tiles (when tiles_x or tiles_y is odd)
    setp.ge.u32 %p6, %r22, %r4; @%p6 bra CL_EXIT;
    setp.ge.u32 %p6, %r24, %r5; @%p6 bra CL_EXIT;

    // Hardware Hopper redux.sync.min/max.u32 tile Hi-Z update!
    mov.b32 %r53, %f10;
    selp.u32 %r54, %r53, 0x3F800000, %p1;
    selp.u32 %r55, %r53, 0x00000000, %p1;
    redux.sync.min.u32 %r56, %r54, 0xFFFFFFFF;
    redux.sync.max.u32 %r57, %r55, 0xFFFFFFFF;
    setp.eq.u32 %p7, %r12, 0;
    @!%p7 bra CL_HIZ_S2;
    shl.b32 %r58, %r11, 2;
    mov.u32 %r59, s_wmin; add.u32 %r59, %r59, %r58; st.shared.u32 [%r59], %r56;
    mov.u32 %r59, s_wmax; add.u32 %r59, %r59, %r58; st.shared.u32 [%r59], %r57;
CL_HIZ_S2:
    bar.sync 0;
    setp.eq.u32 %p7, %r8, 0;
    @!%p7 bra CL_EXIT;
    ld.shared.u32 %r56, [s_wmin+0];  ld.shared.u32 %r57, [s_wmax+0];
    ld.shared.u32 %r58, [s_wmin+4];  min.u32 %r56, %r56, %r58; ld.shared.u32 %r58, [s_wmax+4];  max.u32 %r57, %r57, %r58;
    ld.shared.u32 %r58, [s_wmin+8];  min.u32 %r56, %r56, %r58; ld.shared.u32 %r58, [s_wmax+8];  max.u32 %r57, %r57, %r58;
    ld.shared.u32 %r58, [s_wmin+12]; min.u32 %r56, %r56, %r58; ld.shared.u32 %r58, [s_wmax+12]; max.u32 %r57, %r57, %r58;
    ld.shared.u32 %r58, [s_wmin+16]; min.u32 %r56, %r56, %r58; ld.shared.u32 %r58, [s_wmax+16]; max.u32 %r57, %r57, %r58;
    ld.shared.u32 %r58, [s_wmin+20]; min.u32 %r56, %r56, %r58; ld.shared.u32 %r58, [s_wmax+20]; max.u32 %r57, %r57, %r58;
    ld.shared.u32 %r58, [s_wmin+24]; min.u32 %r56, %r56, %r58; ld.shared.u32 %r58, [s_wmax+24]; max.u32 %r57, %r57, %r58;
    ld.shared.u32 %r58, [s_wmin+28]; min.u32 %r56, %r56, %r58; ld.shared.u32 %r58, [s_wmax+28]; max.u32 %r57, %r57, %r58;

    mad.lo.u32 %r59, %r24, %r4, %r22; // tile_id = tile_y * tiles_x + tile_x
    mul.wide.u32 %rd8, %r59, 8; add.u64 %rd8, %rd4, %rd8;
    st.global.v2.u32 [%rd8], {%r56, %r57};

CL_EXIT:
    ret;
}
)PTX";

} // namespace

// ============================================================================
// Public Cluster + External Memory / Semaphore Lifecycle & Execution API
// ============================================================================

bool sm_hopper_cluster_init(SmDevice* dev) {
    auto& H = dev->hopper;
    if (!H.libcuda_dl || !H.has_cluster_launch || !H.has_ext_mem_fd || !H.has_ext_sem_fd) return false;
    if (!dev->fn.GetMemoryFdKHR || !dev->fn.GetSemaphoreFdKHR) return false;

    const char* cenv = getenv("SMRAST_HOPPER_CLUSTER");
    H.use_cluster_dsmem = (cenv && strcmp(cenv, "1") == 0);
    // Always initialize external semaphores + Cluster PTX when SMRAST_HOPPER_CLUSTER=1
    // (or when SMRAST_HOPPER_CLUSTER_INIT=1 for testing) so zero overhead when disabled.
    if (!H.use_cluster_dsmem && !getenv("SMRAST_HOPPER_CLUSTER_INIT")) return false;

    if (!g_cu_api.load(H.libcuda_dl)) return false;

    CUdevice cdev = 0;
    CUcontext ctx = nullptr;
    if (g_cu_api.Init(0) != 0 || g_cu_api.DeviceGet(&cdev, 0) != 0 ||
        g_cu_api.PrimaryCtxRetain(&ctx, cdev) != 0 || g_cu_api.CtxSetCurrent(ctx) != 0) {
        return false;
    }
    H.cu_ctx = ctx;

    // Create dedicated non-blocking CUDA stream for Vulkan-interlocked Cluster launches
    if (g_cu_api.StreamCreate(&H.cu_stream, 1 /* CU_STREAM_NON_BLOCKING */) != 0) {
        return false;
    }

    // JIT compile the 4-SM Cluster + TMA + Cross-SM DSMEM Super-Tile Rasterizer PTX!
    char errbuf[4096] = {0};
    int opts[2] = { 5, 6 };
    void* vals[2] = { errbuf, (void*)sizeof(errbuf) };
    if (g_cu_api.ModuleLoadDataEx(&H.cu_cluster_raster_mod, kPtxClusterDsmemSuperTileRaster, 2, opts, vals) != 0) {
        fprintf(stderr, "[SmRast-Hopper-Cluster] PTX JIT failed: %s\n", errbuf);
        return false;
    }
    if (g_cu_api.ModuleGetFunction(&H.cu_cluster_dsmem_fine_fn, H.cu_cluster_raster_mod,
                                   "hopper_cluster_dsmem_supertile_bin_fine") != 0) {
        return false;
    }
    if (g_cu_api.FuncSetAttribute) {
        g_cu_api.FuncSetAttribute(H.cu_cluster_dsmem_fine_fn, 9 /* NON_PORTABLE_CLUSTER_SIZE_ALLOWED */, 1);
    }

    // Create ring of exportable Vulkan binary semaphores <-> CUDA external semaphores (OPAQUE_FD)
    for (uint32_t i = 0; i < SmHopperBackend::CLUSTER_SEM_RING; ++i) {
        VkExportSemaphoreCreateInfo esci{
            VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, nullptr,
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT
        };
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &esci, 0};
        if (dev->fn.CreateSemaphore(dev->real_dev, &sci, nullptr, &H.vk_to_cu_sem[i]) != VK_SUCCESS ||
            dev->fn.CreateSemaphore(dev->real_dev, &sci, nullptr, &H.cu_to_vk_sem[i]) != VK_SUCCESS) {
            sm_hopper_cluster_destroy(dev);
            return false;
        }
        auto import_sem = [&](VkSemaphore vsem, void** out_cusem) -> bool {
            VkSemaphoreGetFdInfoKHR gfdi{
                VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR, nullptr, vsem,
                VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT
            };
            int fd = -1;
            if (dev->fn.GetSemaphoreFdKHR(dev->real_dev, &gfdi, &fd) != VK_SUCCESS || fd < 0) return false;
            CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_compat desc{};
            desc.type = 1; // CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD
            desc.handle.fd = fd;
            int rc = g_cu_api.ImportExternalSemaphore(out_cusem, &desc);
            if (rc != 0) {
                close(fd);
                return false;
            }
            return true;
        };
        if (!import_sem(H.vk_to_cu_sem[i], &H.cu_wait_ext_sem[i]) ||
            !import_sem(H.cu_to_vk_sem[i], &H.cu_sig_ext_sem[i])) {
            sm_hopper_cluster_destroy(dev);
            return false;
        }
    }

    H.cluster_ext_ready = true;
    if (getenv("SMRAST_HOPPER_DEBUG") || getenv("SMRAST_PROF")) {
        fprintf(stderr, "[SmRast-Hopper-Cluster] READY: 4-SM Cluster + TMA + Cross-SM DSMEM "
                        "(VK_KHR_external_memory_fd + VK_KHR_external_semaphore_fd, ring=%u)\n",
                SmHopperBackend::CLUSTER_SEM_RING);
    }
    return true;
}

void sm_hopper_cluster_destroy(SmDevice* dev) {
    auto& H = dev->hopper;
    if (H.cu_ctx && g_cu_api.CtxSetCurrent) {
        g_cu_api.CtxSetCurrent(H.cu_ctx);
    }
    for (uint32_t i = 0; i < SmHopperBackend::CLUSTER_SEM_RING; ++i) {
        if (H.cu_wait_ext_sem[i] && g_cu_api.DestroyExternalSemaphore) {
            g_cu_api.DestroyExternalSemaphore(H.cu_wait_ext_sem[i]);
            H.cu_wait_ext_sem[i] = nullptr;
        }
        if (H.cu_sig_ext_sem[i] && g_cu_api.DestroyExternalSemaphore) {
            g_cu_api.DestroyExternalSemaphore(H.cu_sig_ext_sem[i]);
            H.cu_sig_ext_sem[i] = nullptr;
        }
        if (H.vk_to_cu_sem[i] && dev->fn.DestroySemaphore) {
            dev->fn.DestroySemaphore(dev->real_dev, H.vk_to_cu_sem[i], nullptr);
            H.vk_to_cu_sem[i] = VK_NULL_HANDLE;
        }
        if (H.cu_to_vk_sem[i] && dev->fn.DestroySemaphore) {
            dev->fn.DestroySemaphore(dev->real_dev, H.cu_to_vk_sem[i], nullptr);
            H.cu_to_vk_sem[i] = VK_NULL_HANDLE;
        }
    }
    if (H.cu_cluster_raster_mod && g_cu_api.ModuleUnload) {
        g_cu_api.ModuleUnload(H.cu_cluster_raster_mod);
        H.cu_cluster_raster_mod = nullptr;
        H.cu_cluster_dsmem_fine_fn = nullptr;
    }
    if (H.cu_stream && g_cu_api.StreamDestroy) {
        g_cu_api.StreamDestroy(H.cu_stream);
        H.cu_stream = nullptr;
    }
    H.cluster_ext_ready = false;
}

bool sm_hopper_cluster_export_and_import_mem(SmDevice* dev, VkDeviceMemory mem, VkDeviceSize size,
                                             uint64_t* out_cu_ptr, void** out_cu_ext_mem) {
    if (!out_cu_ptr || !out_cu_ext_mem) return false;
    *out_cu_ptr = 0;
    *out_cu_ext_mem = nullptr;
    auto& H = dev->hopper;
    if (!H.has_ext_mem_fd || !dev->fn.GetMemoryFdKHR || !H.libcuda_dl) return false;
    if (!g_cu_api.ImportExternalMemory && !g_cu_api.load(H.libcuda_dl)) return false;

    if (!H.cu_ctx) {
        CUdevice cdev = 0;
        CUcontext ctx = nullptr;
        if (g_cu_api.Init(0) != 0 || g_cu_api.DeviceGet(&cdev, 0) != 0 ||
            g_cu_api.PrimaryCtxRetain(&ctx, cdev) != 0) return false;
        H.cu_ctx = ctx;
    }
    g_cu_api.CtxSetCurrent(H.cu_ctx);

    VkMemoryGetFdInfoKHR gfdi{
        VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, nullptr, mem,
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
    };
    int fd = -1;
    if (dev->fn.GetMemoryFdKHR(dev->real_dev, &gfdi, &fd) != VK_SUCCESS || fd < 0) return false;

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC_compat hdesc{};
    hdesc.type = 1; // CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD
    hdesc.handle.fd = fd;
    hdesc.size = (unsigned long long)size;

    CUexternalMemory ext_mem = nullptr;
    if (g_cu_api.ImportExternalMemory(&ext_mem, &hdesc) != 0) {
        close(fd);
        return false;
    }

    CUDA_EXTERNAL_MEMORY_BUFFER_DESC_compat bdesc{};
    bdesc.offset = 0;
    bdesc.size = (unsigned long long)size;
    bdesc.flags = 0;

    CUdeviceptr cu_ptr = 0;
    if (g_cu_api.ExternalMemoryGetMappedBuffer(&cu_ptr, ext_mem, &bdesc) != 0) {
        g_cu_api.DestroyExternalMemory(ext_mem);
        return false;
    }

    *out_cu_ptr = (uint64_t)cu_ptr;
    *out_cu_ext_mem = ext_mem;
    return true;
}

void sm_hopper_cluster_free_imported_mem(SmDevice* dev, void* cu_ext_mem, uint64_t cu_ptr) {
    auto& H = dev->hopper;
    if (H.cu_ctx && g_cu_api.CtxSetCurrent) g_cu_api.CtxSetCurrent(H.cu_ctx);
    if (cu_ptr && g_cu_api.MemFree) g_cu_api.MemFree((CUdeviceptr)cu_ptr);
    if (cu_ext_mem && g_cu_api.DestroyExternalMemory) g_cu_api.DestroyExternalMemory(cu_ext_mem);
}

bool sm_hopper_cluster_exec_supertile_bin_fine(SmDevice* dev,
                                               VkQueue real_q,
                                               VkCommandBuffer pre_cb,
                                               uint64_t cu_tris_ptr,
                                               uint64_t cu_vis_ptr,
                                               uint64_t cu_depth_ptr,
                                               uint64_t cu_hiz_ptr,
                                               uint32_t total_tris,
                                               uint32_t W, uint32_t H_px,
                                               uint32_t tx, uint32_t ty,
                                               uint32_t fine_flags,
                                               uint32_t fine_flags2,
                                               float min_db, float max_db,
                                               VkSemaphore* out_wait_sem,
                                               uint32_t in_wait_cnt,
                                               const VkSemaphore* in_wait_sems,
                                               const VkPipelineStageFlags* in_wait_stages) {
    auto& H = dev->hopper;
    if (!H.cluster_ext_ready || !H.cu_cluster_dsmem_fine_fn || !H.cu_stream) return false;
    if ((fine_flags & 0x30000000u) != 0u) return false; // MSAA 2x/4x uses portable GLSL
    if (total_tris == 0 || cu_tris_ptr == 0 || cu_vis_ptr == 0 || cu_depth_ptr == 0) return false;
    if ((fine_flags2 & 4096u) != 0u && cu_hiz_ptr == 0) return false;

    uint32_t slot = (H.cluster_sem_idx++) % SmHopperBackend::CLUSTER_SEM_RING;
    VkSemaphore vk_sig = H.vk_to_cu_sem[slot];
    VkSemaphore vk_wait = H.cu_to_vk_sem[slot];

    // 1. Submit Vulkan pre-work signaling the OPAQUE_FD external semaphore (zero CPU wait!)
    if (pre_cb != VK_NULL_HANDLE) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr,
                        in_wait_cnt, in_wait_sems, in_wait_stages,
                        1, &pre_cb, 1, &vk_sig};
        if (dev->fn.QueueSubmit(real_q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    }

    // 2. CUDA stream waits on Vulkan external semaphore -> launches 4-SM Cluster DSMEM kernel -> signals CUDA->VK semaphore
    g_cu_api.CtxSetCurrent(H.cu_ctx);

    if (pre_cb != VK_NULL_HANDLE) {
        CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_compat wp{};
        if (g_cu_api.WaitExternalSemaphoresAsync(&H.cu_wait_ext_sem[slot], &wp, 1, H.cu_stream) != 0)
            return false;
    }

    uint32_t stx = (tx + 1u) / 2u;
    uint32_t sty = (ty + 1u) / 2u;
    uint32_t num_clusters = std::max(1u, stx * sty);

    CUlaunchAttribute_compat attr{};
    attr.id = 4; // CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    attr.value.clusterDim = { 4, 1, 1 };

    CUlaunchConfig_compat cfg{};
    cfg.gridDimX = num_clusters * 4u;
    cfg.gridDimY = 1;
    cfg.gridDimZ = 1;
    cfg.blockDimX = 256;
    cfg.blockDimY = 1;
    cfg.blockDimZ = 1;
    cfg.sharedMemBytes = 0;
    cfg.hStream = H.cu_stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    uint64_t p_tris = cu_tris_ptr, p_vis = cu_vis_ptr, p_dep = cu_depth_ptr, p_hiz = cu_hiz_ptr;
    void* args[] = {
        &p_tris, &p_vis, &p_dep, &p_hiz,
        &total_tris, &W, &H_px, &tx, &ty,
        &fine_flags, &fine_flags2, &min_db, &max_db
    };
    if (g_cu_api.LaunchKernelEx(&cfg, H.cu_cluster_dsmem_fine_fn, args, nullptr) != 0) {
        return false;
    }

    CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_compat sp{};
    if (g_cu_api.SignalExternalSemaphoresAsync(&H.cu_sig_ext_sem[slot], &sp, 1, H.cu_stream) != 0) {
        return false;
    }

    if (out_wait_sem) *out_wait_sem = vk_wait;
    H.stats.cluster_dsmem.fetch_add(1, std::memory_order_relaxed);
    return true;
}
