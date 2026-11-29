# SmRast-VK v1.4 — Pure-Compute Vulkan 1.3 (+ Emulated 1.4) Software Rasterizer ICD with Nanite Deferred Multi-FS, Single-Pass Top-K Peeling & Full-ReBAR HBM3 Optimization

**SmRast-VK** is a drop-in **Khronos Vulkan 1.3 Wrapper ICD (`libvulkan_smrast.so`)** with **emulated Vulkan 1.4 (`VK_KHR_maintenance5` / `VK_KHR_maintenance6`)** that executes **all 5 classic Vulkan graphics shader stages (`VS` + `TCS` + `TES` + `GS` + `FS`)** and the full fixed-function rasterization/ROP pipeline **100% on compute-only datacenter GPU SMs** (`VK_QUEUE_COMPUTE_BIT`, e.g., NVIDIA H20/H100 `qf[2]` with **8 independent hardware queues + native sparse binding**), touching **zero hardware rasterizer, zero ROPs, and zero RT Cores** — while passing native GPU Compute Shaders, 96 GB HBM3 memory, DMA transfers, hardware GPU timestamps, and hardware Texture Mapping Units (TMUs) straight through to silicon.

---

## Why SmRast-VK?

Datacenter compute GPUs (**NVIDIA H20 / H100**, **AMD MI300X**) often ship with absent, disabled, or restricted fixed-function graphics/ROP pipelines (for example, `vkQueueSubmit` on hardware graphics queues hangs DMA on NVIDIA H20), forcing headless rendering and graphics workloads onto CPU Lavapipe (`llvmpipe`, 0.1–10 FPS on complex 3D scenes). Yet an H20 still exposes **78 Hopper SMs**, **96 GB HBM3 (4.0 TB/s)**, **128 GiB Full-ReBAR BAR1**, **60 MB L2**, **8 independent pure-compute hardware queues with sparse binding (`qf[2]`)**, **64-bit buffer atomics (`VK_KHR_shader_atomic_int64`)**, **1-cycle quad subgroup shuffles**, and **working hardware TMUs (`textureGrad`)**.

**SmRast-VK v1.4.0** combines **Correctness-First Dual-Pipeline Dispatch (`smrast_dispatch`) & Dynamic Cross-Vendor Capability Probing (`smrast_caps`)** with Hopper-class pure-compute throughput — **Nanite Deferred Multi-Material Concurrent Shading (up to 64 heterogeneous FS pipelines in 1 pass across Opaque, Alpha-Tested `discard;`, and Strict-Order `BlendPeel`)**, **Single-Pass Register Top-K Visibility Peeling**, **100% Pure-Compute Inline Reset & Pure-Compute Draw-End Barriers (zero `TRANSFER_BIT` WFI stalls)**, **Full-ReBAR HBM3 Ring Placement**, **Zero-Copy Linear-Aliased `D32_SFLOAT` Shadow Depth & `STORAGE_BIT` RTs**, and **CuRast L1/L2 Read-Before-Atomic Pre-Reject**:
- **Official Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2`, uncertified developer baseline on H20)**: **`16,432 / 16,432` (`100.00%` excl. `10` unavoidable spec/backend-driver NotSupported, `0` Failed, `0` Crashes, `0` Xids)** across **all 36 core modules (`16,442` total cases, `36/36` at `100.0%`, `0` solvable NS remaining)** — including **`12,288/12,288`** Stencil (`S8`/`D24S8`/`D32FS8`), **`1,780/1,780`** Depth (`D16`/`D24S8`/`D32F`/`D32FS8`), **`428/428`** Vertex Input (all single-attribute formats incl. `*_SRGB`, `f16vec*`/`storageInputOutput16`, `R64*`, `mat*`/`dmat*`), **`358/358`** Indirect Draw, **`298/298`** Blend + Dual-Source, **`289/289`** Primitives (`VK_EXT_line_rasterization` Rectangular/Bresenham/Smooth/Stippled) + Flatshading + Provoking Vertex (incl. XFB), **`256/256`** User Clip/Cull (`VS`/`TCS`/`TES`/`GS`/`FS`), **`136/136`** RenderPass Subpasses + Load/Store Op None (`D16_UNORM_S8_UINT`), **`132/132`** GLSL Derivatives, **`51/51`** Compute Basic (incl. dedicated compute-only `qf[1]` + secondary CB dispatch), **`16/16`** Geometry Basic, and **`15/15`** Dynamic Rendering — plus **`552 / 552` (`100.00%`)** on the 16-module `--quick` smoke suite; see [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md).
- **16-Material × 256-Draw 1080p Nanite Multi-FS (`test_v14_features`)**: **`0.87 ms/frame`** (**`1,143.6 FPS`**).
- **1,000-Draw 1080p Direct & Indirect Mega-Batch (`test_v07_features`)**: **`0.86–0.87 ms/frame`** (**`1,151–1,157 FPS`** / **`1.15 Mdraws/s`**).
- **512 Cross-Material × 16-Texture × 512 Push-Constant Mega-Batch (`test_v13_features`)**: **`0.42–0.92 ms/frame`** (**`1,087–2,380 FPS`**).
- **1M-Tri 1080p Cook-Torrance PBR (`smrast_stress_bench`)**: **`0.96–1.33 ms/frame`** (**`754–1,042 FPS`**, **`1.04 Gtris/s`**) — **`100×+`** faster than 48-Core CPU Lavapipe *(measured on shared H20 pod; background GPU contention can raise wall-clock latency)*.
- **Ultra-Dense 14,500–16,000-Draw Commercial DX11 Deferred Workload (NVIDIA H20)**:
  - **Pure H20 GPU Frame Time (TSG-free GPU timestamp X-Ray)**: slashed **`3.97×`** from **`121.18+ ms`** (`v1.3.0`) down to **`30.51 ms`** (`~32.8 FPS` pure GPU; **`39.94 ms`** raw single-frame `SUM` including shared-pod contention, with all `14,136` indirect 3D draws completing in **`16.32 ms`**)!
  - **Live Shared-Pod Wall-Clock (under continuous ~35% background SM TSG contention)**: doubled from **`125–151 ms` (`6.6–8.0 FPS`)** in `v1.3.0` to **`64.6 ms` (`15.48 FPS`)** in `v1.4.0` (`64.16 ms` X-Ray WALL, **97–98% SM util**, **1980 MHz** pinned)!
  - **Batching & Sync Efficiency**: `MegaBatch` count cut **`-75%`** (`415+` → `104–116`), `NonBatch(blend)` cut **`-94%`** (`306` → `17`), `SyncI2A` (`0.31 ms`), `Clear` (`0.14 ms`), `SyncA2I` (`1.02–1.34 ms`), **`16/16` conformance & differential suites passing (`0/16384` diff pixels vs Reference) with `0` compiler warnings and `0` GPU Xid faults**.

| Classic Reference | Technique Integrated in SmRast-VK v1.4 |
|---|---|
| **Unreal Nanite Deferred Visibility Shading** | **64-Material Heterogeneous Nanite Deferred Multi-FS** across **Opaque**, **Depth-Only Atomic `discard;` (`atomicMax`/`atomicMin`)**, **Layered 3-Slice Color `discard;`**, and **Strict-Order Multi-FS `BlendPeel`** (`emit_nanite_mat_tiles_k6` inline subgroup material classifier + unified `common_stride` + `kFineMask` state decoupling + `M` concurrent barrier-free Indirect FS dispatches + `1×` multi-layer `HiZUpdate+VisClear`) |
| **CUDARaster** (Laine & Karras, NVIDIA Research) | **GPU-Driven Capped Persistent Work-Stealing Threads** (`min(wgs, 312)` on `Mega-VS`/`Mega-Bin`, `min(wgs, 156)` on `Fine`, `DepthOnly`, `HiZUpdate`, and persistent `null_fs_stencil` light volumes), **Zero-Binning Cooperative Fast-Path (`≤ 24 tris`)**, **8-Bit Subpixel Snapping (`1/256 px`)**, **7-Plane Homogeneous Guard-Band Clipping** + **Unified 8-Float `gl_ClipDistance` / `gl_CullDistance` across `VS`/`TCS`/`TES`/`GS`/`FS`**, **Exact Triangle-vs-Tile Edge Trivial-Reject**, **64-Way Warp-Cooperative Large-Triangle Binning**, **Pre-Binning Coarse Hi-Z**, GPU **Active-Tile Compaction**, Depth Bias, Depth Bounds Test, `0x7FC0DEAD` NaN Primitive Restart, `VK_EXT_provoking_vertex`, `VK_EXT_transform_feedback`, and Adjacency / Lines / Points / PolygonMode `LINE`/`POINT` |
| **CuRast / compute_rasterizer** (Schütz) | Lock-free 64-bit `atomicMin` (`depth << 32 \| tri_id`) direct visibility-buffer fast-path (`bbox ≤ 128 px`) with **L1/L2 Read-Before-Atomic Pre-Reject** (`if (packed < vis_px[pidx])`), **lossless 31-bit IEEE-754 Reversed-Z encoding + NaN guard**, deterministic **Vulkan Painter's Order**, **Fused Single-Pass `Fine + DepthOnly + HiZ`**, and **Depth-Only Opaque Bucket Coalescing** |
| **cuRE / RetroWarp & Hopper Hardware Opts** | **Single-Pass Register Top-K Visibility Peeling (`peel_mode = 4/5`)** (replaces multi-pass peel loops & Mode-3 cleanup with in-register Top-2/3/6 sorting), **100% Pure-Compute Inline Reset (`0xFFFFFFF9u`/`0xFFFFFFFAu`) & Pure-Compute Draw-End Barriers**, **Full-ReBAR HBM3 (`DEVICE_LOCAL \| HOST_VISIBLE`) UBO/Meta Rings + `__builtin_ia32_sfence()`**, **Render-Pass Opaque-First / Discard-Second Reordering** (stencil-safe), **Zero-Copy Linear-Aliased `D32_SFLOAT` Depth & `STORAGE_BIT` Color RTs**, **Per-Triangle 2×2 Quad Derivatives**, and **Zero-Bin Inline-Setup Fused Quad FS** |
| **All-5-Stage SPIR-V → Compute Compiler** (`src/spirv_lower.cpp`) | Thread-local `SPIRV-Cross` + `libshaderc` + **Exact SSA `OpSampledImage` Basic-Block Sinker + Post-Sink `spirv-opt -O`**, **Bindless Array Lowering**, **Bounds-Checked Branchless BDA UBO (`sm_bda_rdK`)**, **Compute-Emulated `GS` & `TCS`/`TES`**, **Dynamic Compact `vert_stride_vec4` (`2..16`)**, **Dual-Source Blending (`SRC1_*`)**, **Color LogicOp (16 ops)**, **Late-Z `gl_FragDepth`**, **Warp-Aggregated GPU Occlusion Queries**, **Full Vulkan-Spec Stencil**, **33 Color RT Formats (`0..32`)**, and Multiview `gl_ViewIndex` |

---

## What's New in `v1.4.0`

### 1. Nanite Deferred Multi-Material Concurrent Shading (Opaque, `discard;`, and Strict-Order `BlendPeel`)
- **64-Material Heterogeneous Opaque Nanite Multi-FS (`shaders/smrast_fine.comp`, `src/spirv_lower.cpp`, `src/smrast_icd.cpp`)**:
  - Coalesces up to **`64` distinct Fragment Shader pipelines** and up to **`2,048` mixed Direct+Indirect draws** per pass across heterogeneous `vert_stride_vec4` (unified via `common_stride = max(stride)`) and heterogeneous `Bin`-only raster state (`cullMode`, `topology`, `depthBias`, decoupled via `kFineMask`).
  - `smrast_fine.comp` runs an inline 64-bit subgroup material-tile classifier (`emit_nanite_mat_tiles_k6`), writing per-material tile lists so all `M` materials execute **concurrently with zero barriers between them** (100% read-only `VisBuf` during shading) followed by **1 single `HiZUpdate` + inline `VisBuf` clear** — e.g., **64 PBR materials × 713 indirect draws @ 720p shaded in `1.25 ms`**, and **16 materials × 256 draws @ 1080p in `0.87 ms` (`1,143.6 FPS`)**.
- **Alpha-Tested `discard;` Nanite Multi-FS**:
  - **Depth-Only Shadow/Z-Prepass (`2048×2048` cascades)**: `Fine` `peel_mode = 4u` + `M` concurrent barrier-free FS passes writing lock-free hardware `atomicMax`/`atomicMin` directly onto `uint sm_depth_px[]` + `1× HiZUpdate` multi-layer `VisClear`.
  - **Color G-Buffer (`5-MRT`)**: Layered sentinel protocol (`0xFFFFFFFFFFFFFFFEul`) with CPU-shadowed `SmFsParamsUBO` (zero WC BAR1 readbacks) running `kDP` concurrent `M`-material layers with 2-cycle warp early-out (`if (!subgroupAny(active_px)) break;`).
- **Strict-Order Multi-FS `BlendPeel`**:
  - Coalesces consecutive heterogeneous alpha-blended decals/particles/UI (`blend_mats` + `blend_order`) into `Fine` `peel_mode = 5u` (sorting Top-2 or Top-6 hits in exact ascending API `tid` order), executing all `M` blended materials concurrently per layer `L = 0..kDP-1` with zero write-write races and strict painter's-order compositing (including blended `discard;` materials).

### 2. Single-Pass Register Top-K Visibility Peeling & Render-Pass Reordering
- **Single-Pass Register Top-K Peeling (`peel_mode = 4/5`)**: Replaces multi-iteration `Fine ↔ FS` peel ping-pong loops and `Mode 3` cleanup passes with in-register Top-2/3 (`discard;`) and Top-2/6 (`BlendPeel`) visibility slices written once by `Fine` and consumed in a single FS dispatch (cutting barriers from `8–13` down to `2`).
- **Render-Pass Opaque-First / Discard-Second Reordering + Depth-Only Coalescing**: Reorders depth-tested opaque/stencil-safe buckets ahead of `discard;` buckets (up to `128` buckets/RP) to maximize Pre-Binning Hi-Z rejection, and coalesces heterogeneous Depth-Only opaque shadow buckets into **1 single Fused `Fine+Depth+HiZ` MegaBatch** (up to `1,400` indirect shadow draws in `0.91 ms`).

### 3. Hopper H20 Hardware Exploitation (Full-ReBAR HBM3, Pure-Compute Pipeline, Zero-Copy Linear Aliasing)
- **Full-ReBAR HBM3 Placement & Barrier Elimination**: Places hot CPU→GPU `vs_ubo`, `fs_ubo`, `batch_push`, `bindless_mat`, and `mega_meta` rings in H20's `DEVICE_LOCAL | HOST_VISIBLE` Full-ReBAR HBM3 (`memoryTypes[4]`, `245–326 MB` BAR1) flushed with `__builtin_ia32_sfence()` before `vkQueueSubmit`.
- **100% Pure-Compute Inline Reset & Pure-Compute Draw-End Barriers**:
  - `smrast_indirect_prep.comp` Mode `0xFFFFFFF9u` / `0xFFFFFFFAu` replaces every `vkCmdUpdateBuffer` Copy-Engine handoff on Direct MegaBatches, NaniteMultiFS, and Single Draws with a 1-WG compute reset.
  - `emit_draw_end_barrier()` is now pure `COMPUTE → COMPUTE` (moving `COMPUTE → TRANSFER` barriers exclusively to DMA clears/resolves/syncs), eliminating **400+ cross-engine `TRANSFER_BIT` WFI pipeline drains per frame**.
- **Zero-Copy Linear-Aliased `D32_SFLOAT` Shadow Depth & `STORAGE_BIT` Color RTs**: Directly aliases dedicated `D32_SFLOAT` (`R32_SFLOAT` view) shadow maps and `STORAGE_BIT` compute-sampled color RTs to `attach_buf` (`SyncA2I` cut `4.05 ms → 1.02 ms`).
- **Persistent Work-Stealing Light Volumes & CuRast L1/L2 Pre-Reject**:
  - Upgraded `sm_build_null_fs_stencil_spv` to persistent work-stealing (`<= 156` WGs), raised zero-binning cooperative fast-path from `<= 8` to `<= 24` tris (covering 12-tri deferred light boxes and batched `BlendPeel` light volumes), doubled `Mega-VS`/`Mega-Bin` persistent WG cap to `312` (8 warps/SM), and added `if (packed < vis_px[pidx])` L1/L2 pre-reject before 64-bit `atomicMin` in `CuRast`.
  - Auto-resolves `SMRAST_SHADER_DIR` via `dladdr()` relative to `libvulkan_smrast.so` so apps work from any working directory with zero extra env vars.

### 4. Correctness-First Dual-Pipeline Dispatch, Cross-Vendor Capability Probing & Official VK-GL-CTS Verification
- **SPIR-V IR Fragment Semantic Analysis & Dual-Pipeline Dispatch (`include/smrast_dispatch.h`, `src/smrast_dispatch.cpp`)**: Statically inspects fragment SPIR-V word streams in `O(N)` for SSBO/image writes, atomics, interlocks, `discard;`, and `gl_FragDepth`. In `SMRAST_RASTER_PATH=auto` (default), side-effect and complex-state draws automatically route to the strict draw-order Reference Path (with 2×2 quad helper-invocation side-effect guarding) while provably safe draws execute on the full `v1.4.0` Optimized Path.
- **Dynamic GPU Capability Probing & Cross-Vendor Profiles (`include/smrast_caps.h`, `src/smrast_caps.cpp`)**: Eliminates hardcoded Hopper assumptions; dynamically selects dedicated or shared compute queues, probes wave size (Wave32/Wave64), 64-bit atomics, BDA, and Descriptor Indexing, and exposes runtime profiles (`SMRAST_PROFILE=auto|h20|h100|rtx|mi300x|rdna|generic`) plus degradation flags (`SMRAST_DISABLE_BINDLESS=1`, `SMRAST_RASTER_PATH=reference`).
- **Official Khronos `VK-GL-CTS` Fixes (`vulkan-cts-1.3.9.2`)**: Exact compute pack/unpack for `S8_UINT` / `D16_UNORM` / `D16_UNORM_S8_UINT` / `D24_UNORM` image-buffer copies and depth format remapping in `GetPhysicalDeviceImageFormatProperties/2`, stencil-before-depth ordering (`failOp != KEEP`), complete Vulkan vertex input formats (3-component 8/16-bit, `*_SRGB`, `storageInputOutput16` / `f16vec*`, `USCALED`/`SSCALED`, packed `A2R10G10B10`/`B10G11R11`, `R64*`, `mat*`/`dmat*`), full `VK_EXT_line_rasterization` / `VK_KHR_line_rasterization` (Rectangular, Bresenham, Smooth AA, static/dynamic `vkCmdSetLineStippleEXT/KHR`, cumulative `LINE_STRIP` stipple + Single-Pass Top-3 peeling), dedicated compute-only virtual queue family `qf[1]` + secondary CB compute dispatch/copy replay, Dynamic Rendering `RESUMING`/`SUSPENDING` + `LOAD_OP_NONE`/`STORE_OP_NONE`, and BDA sub-16B fixed-struct UBO bounds checking.

---

## Vulkan 1.3 Completeness & Feature Truthfulness Matrix

Every feature bit advertised by `SmRast-VK v1.4.0` is strictly audited against actual implementation and regression tests (`bench/test_v12_features.cpp [0]`):

| Category | Feature / Capability | Advertised Status | Implementation & Verification |
|---|---|---|---|
| **Graphics Shader Stages (All 5)** | Vertex (`VS`), Fragment (`FS`) | **`VK_TRUE`** | Compute-lowered (`src/spirv_lower.cpp`), dynamic `2..16` vec4 stride (`test_v04..v14`) |
| | Geometry (`GS` — all input/output topologies + instancing) | **`VK_TRUE`** | Compute Pass 1.5/1.6 (`sm_lower_geometry_spirv`), `test_v12_features [1]` |
| | Tessellation (`TCS` + GPU Patch Tessellator + `TES`) | **`VK_TRUE`** | Compute Pass 1.2/1.3 (`sm_lower_tess_ctrl/eval_spirv`), `test_v12_features [11]` |
| **Rasterization & Clipping** | 7-Plane Guard-Band Clipping, `depthClamp`, `VK_EXT_depth_clip_enable`, Depth Bias, Watertight Top-Left | **`VK_TRUE`** | `smrast_bin.comp` + `smrast_fine.comp` (`test_v05..v09`) |
| | `shaderClipDistance` & `shaderCullDistance` (combined up to 8 across `VS`/`TCS`/`TES`/`GS`/`FS`) | **`VK_TRUE`** | Unified packed 8-float slots + 16-vertex Sutherland-Hodgman clipper (`test_v12_features [7]`, `256/256` CTS) |
| | `fillModeNonSolid` (`LINE` / `POINT`), `wideLines`, `largePoints` (up to `2048 px`), `VK_EXT/KHR_line_rasterization` (Rectangular, Bresenham, Smooth AA, Stippled), Adjacency Topologies | **`VK_TRUE`** | `smrast_prim_bin.comp` + `smrast_bin.comp` + Single-Pass Top-3 stipple peel (`test_v06`, `test_v12_features [5]`, `211/211` CTS) |
| | `VK_EXT_provoking_vertex` (`provokingVertexLast`) & `VK_EXT_transform_feedback` | **`VK_TRUE`** | Strip/fan/adjacency parity + restart + XFB stream capture (`test_v12_features [6]`, `63/63` CTS) |
| **Depth, Stencil & Queries** | Lossless 31-bit Reversed-Z, 16-ULP Invariance, Early-Z, Hi-Z, Late-Z `gl_FragDepth`, Zero-Copy Linear `D32_SFLOAT` | **`VK_TRUE`** | `smrast_fine.comp` + lowered FS (`test_v11 [3]`, `test_v12 [8]`, `test_v14 [2B]`) |
| | `depthBounds` (static & dynamic) | **`VK_TRUE`** | `smrast_bin.comp`, `smrast_fine.comp`, lowered FS (`test_v12 [4]`) |
| | Full 8-bit Stencil (`failOp`/`depthFailOp`/`passOp`) + Persistent `null_fs_stencil` + Sampled Stencil SRV | **`VK_TRUE`** | Lowered FS + `sm_build_null_fs_stencil_spv` (`test_v05`, `test_v11 [2]`, `test_v14 [4]`) |
| | `occlusionQueryPrecise`, HW Timestamps, `VK_EXT_conditional_rendering` | **`VK_TRUE`** | Warp `subgroupBallot` GPU counters + GPU predicate (`test_v10 [5]`, `test_v12 [9]`) |
| **Color Blending & Formats** | 8 MRTs × **33 RT Formats (`0..32`)**, Separate RGB/Alpha Blend, `dualSrcBlend` (`SRC1_*`), `logicOp` (16 ops), Multi-FS `BlendPeel` | **`VK_TRUE`** | Lowered FS atomic/linear stores (`test_v04`, `test_v11 [1]`, `test_v12 [3, 10B]`, `test_v14 [3]`) |
| | `sampleRateShading` | **`VK_TRUE`** | Spec-exact at `1×` sample count (`sampleCounts = 1_BIT`, required by DXVK FL 11_0) |
| **Render Pass & Multi-View** | Dynamic Rendering, Multi-Subpass, Secondary CBs, Partial `vkCmdClearAttachments`, `VK_KHR_multiview` | **`VK_TRUE`** | Full state replay + per-view fan-out & layer sync (`test_v12 [10A, 10C]`) |
| **Compute, Memory & Sync** | Dual Virtual Queue Families (`qf[0]` Universal + `qf[1]` Dedicated Compute-Only over 8 HW Queues), `sparseBinding`, `storageInputOutput16`, Timeline Semaphores, Sync2, Bindless, Push/Mutable Descriptors, `maintenance5/6` | **`VK_TRUE`** | Native H20 `qf[2]` passthrough + ICD unwrapping (`test_v10`, `51/51` Compute CTS) |
| **Honestly Unimplemented** | `alphaToOne`, `pipelineStatisticsQuery`, `variableMultisampleRate`, `inheritedQueries`, `VK_EXT_conservative_rasterization`, `>1×` MSAA | **`VK_FALSE` / Omitted** | Explicitly clamped to `VK_FALSE` in `sm_sanitize_features()` and omitted from advertised extensions (`test_v12_features [0]`) — zero silent stubs |

---

## Architecture (`v1.4.0`)

> Layered ICD/Dispatch/Profile overview: **[ARCHITECTURE.md](ARCHITECTURE.md)** · Deep-dive GPU timestamp profiling, shader lowering notes, and engineering post-mortems: **[docs/ARCHITECTURE_AND_NOTES.md](docs/ARCHITECTURE_AND_NOTES.md)** · Official CTS baseline: **[docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md)**.

```
Unmodified Vulkan 1.3 App / DX12 Engine (vkd3d-proton 3.1.0) / DX11 Engine (DXVK 3.1.1)
        │  VK_ICD_FILENAMES=smrast_icd.json (auto-resolves shader dir via dladdr)
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│               SmRast-VK v1.4 Wrapper ICD (libvulkan_smrast.so)             │
│  • Virtual Queue Family 0: GRAPHICS|COMPUTE|TRANSFER|SPARSE_BINDING        │
│  • Virtual Queue Family 1: COMPUTE|TRANSFER (dedicated compute-only)       │
│  • Maps 8 independent hardware queues on H20 pure Compute qf[2]            │
│  • Full-ReBAR HBM3 UBO/Meta Rings + __builtin_ia32_sfence()                │
│  • RP Opaque-First / Discard-Second Reordering + Depth-Only Coalescing     │
│  • 64-Material Nanite Deferred Multi-FS (Opaque, discard;, & BlendPeel)    │
│  • Zero-Copy Linear-Aliased D32_SFLOAT Depth, STORAGE_BIT & G-Buffer RTs   │
└───────────────┬──────────────────────────────────────────┬─────────────────┘
                │ All 5 Graphics Shader Stages             │ Compute / DMA
                ▼                                          ▼
  ┌──────────────────────────────────────────────┐   ┌───────────────────┐
  │ In-Process SPIR-V -> Compute Compiler        │   │ Native H20 qf[2]  │
  │  • Exact SSA OpSampledImage Sinker + -O      │   │ 8x HW Queues,     │
  │  • Bindless Texture Array + Bounds-Checked   │   │ SparseBind, Sync2,│
  │    Branchless BDA UBO (sm_bda_rdK, 0 Xid 13) │   │ Timestamps & DMA  │
  │  • Per-Tri 2x2 Quad Derivatives + Single-Pass│   └───────────────────┘
  │    Top-K Peel + Atomic Depth & Layered FS    │
  │  • Lowered VS, TCS, TES, GS, Quad FS, StnFS  │
  └──────────────────────┬───────────────────────┘
                         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │ GPU-Driven Compute Rasterization Engine (H20 78 SMs / 96 GB HBM3)        │
  │  0. 100% Pure-Compute Inline Reset + Mega-IndPrep (0 CmdUpdateBuffer!)   │
  │  1. Persistent Zero-Copy Mega-VS (min(wgs,312), unified common_stride)   │
  │  1.2-1.6 (Optional) Compute TCS -> Patch Tess + TES / Compute GS         │
  │  2. Persistent Mega-Bin (min(wgs,312), 7-Plane + Hi-Z + CuRast L1/L2     │
  │     Pre-Reject + <=24-Tri Zero-Bin Coop Fast-Path; SKIPPED on Quad FS!)  │
  │  3. Persistent Fine (min(wgs,156)): Fused Fine+Depth+HiZ OR Single-Pass  │
  │     Top-K Peel (mode 4/5) + Inline 64-Bit Nanite Material Classifier     │
  │  4. M Concurrent Barrier-Free Indirect FS Dispatches (Opaque / Atomic    │
  │     Depth / Layered Discard / Strict-Order BlendPeel) + Pure C->C Barrier│
  │  5. Persistent Active-Tile Incremental Coarse Hi-Z + Multi-Layer VisClear│
  └──────────────────────────────────────────────────────────────────────────┘
                         │
                         ▼
   Fused-Sem Async DMA Ring + HOST_CACHED + AVX2 Swizzle + Overlapped MIT-SHM
```

---

## Live Empirical Benchmarks & Verification on NVIDIA H20

Tested live on **NVIDIA H20 (78 SMs, 96 GB HBM3 @ 4.0 TB/s, 128 GiB Full-ReBAR, Driver `535.161.08`)** running 100% on pure Compute Queue `qf[2]`:

### 1. Compute Rasterizer Throughput & Live Commercial AAA Performance (`v1.2 → v1.4.0`)

Measured on a shared H20 pod (with ~35% continuous background SM TSG contention) against **48-Core CPU Mesa Lavapipe (`llvmpipe`, LLVM 20.1.2 AVX2)**:

| Workload / Benchmark | 48-Core CPU Lavapipe | `v1.2.0` | `v1.3.0` | **`SmRast-VK v1.4.0` (H20 SMs)** | **Highlights** |
|---|---:|---:|---:|---:|---|
| **16-Mat × 256-Draw 1080p Nanite Multi-FS** (`test_v14_features`) | — | — | *(16 separate batches)* | **`1,143.6 FPS`** (**`0.87 ms`**) | 16 heterogeneous FS shaders in 1 concurrent pass |
| **1M-Tri 1080p Cook-Torrance PBR** (`smrast_stress_bench`) | 9.7–10.4 FPS (`96–103 ms`) | 1,424.3 FPS (`0.70 ms`) | 1,119–1,424 FPS (`0.70–0.89 ms`) | **`754–1,048 FPS`** (`0.95–1.33 ms`, **`1.04 Gtris/s`**) | **100×+** vs CPU *(shared H20)* |
| **1,000-Draw 1080p Direct & Indirect Mega-Batch** (`test_v07_features`) | — | 209.4 FPS (`4.78 ms`) | 1,078–1,087 FPS (`0.92 ms`) | **`1,151–1,157 FPS`** (**`0.86–0.87 ms`**, GPU `0.45–0.50 ms`) | **`5.5×` faster than `v1.2.0`**! |
| **512 Cross-Material × 16-Tex × 512-PC Mega-Batch** (`test_v13_features`) | — | *(512 separate batches)* | 1,490–2,560 FPS (`0.39–0.67 ms`) | **`1,087–2,380 FPS`** (**`0.42–0.92 ms`**) | Single Bindless+BDA Indirect Mega-Batch |
| **1,000-Draw 1080p Push-Constant / Dynamic-UBO** (`test_v08_features`) | — | 336–393 FPS (`2.55–2.97 ms`) | 456–461 FPS (`2.17 ms`) | **`1,112–1,171 FPS`** (**`0.85–0.90 ms`**) | **`2.5×` faster than `v1.3.0`**! |
| **Commercial AAA DX11 Engine — 3D 1M-Tri Deferred Scene** (`1280×720`) | 0.12 FPS (`8,400 ms`) | `84–86 FPS` | `84–108 FPS` | **`84–108 FPS`** | **`700×+`** vs CPU Lavapipe |
| **Commercial AAA DX11 Open-World — Ultra-Dense Deferred Scene** (`1280×720`, **`14,500–16,000` draws/f**, `135` RPs, `135` AppCS, `7` GS pipelines) | `<0.05 FPS` | `5.3–6.0 FPS` (`166–188 ms`) | `6.6–8.0 FPS` (`125–151 ms` wall / `121.2+ ms` pure GPU) | **`15.48 FPS` wall (`64.6 ms` shared pod) / `30.51 ms` TSG-free pure H20 GPU (`~32.8 FPS`)** | **`3.97×` faster pure GPU** (`121.2 → 30.51 ms`), **`2.0–2.3×` wall-clock**, `Mega(b)` **-75%**, **0 Xids**, pixel-perfect |

### 2. DirectX 12 (`vkd3d-proton 3.1.0`) & DirectX 11 (`DXVK 3.1.1`) End-to-End Rendering
- **DirectX 12 3D Lit Textured Cube + 2× MRT (`RGBA8` + `RGBA16F`) + Bindless `Texture2DArray` + Push-Descriptor Root CBV** (`bench/dx12_smrast_test.c`): **`DX12_VKD3D_TEST PASS`** (`screenshots/dx12_vkd3d_h20.png`).
- **DirectX 11 3-RT Deferred HDR PBR + `DrawIndexedInstancedIndirect`** (`bench/dx11_3d_mrt_test.c`): **`DEFERRED_MRT_PIXEL PASS`** (`screenshots/dx11_deferred_mrt_h20.png`).
- **Real-World Commercial 3A Engine Compatibility (Metrics Only)**:
  - **Commercial AAA DX11 Open-World Engines (Proton 11 + DXVK 3.1.1)**: **280+ production graphics pipelines (including 64-material Nanite Multi-FS G-Buffers, 4-cascade 2048×2048 shadow maps, Geometry Shader tile-culling, and Strict-Order Multi-FS BlendPeel decals/UI) compiled and rendered with 0 failures and 0 Xids**.
  - **Commercial AAA DX12 Engines (Proton 11 + vkd3d-proton 3.1.0, SM 6.6 / FL 12_2)**: **8,000+ production DX12 graphics pipelines compiled across 8 distinct modern engines with 0 shader lowering failures and 0 crashes**, running live at `30–60 FPS` (VSync-capped) and up to `287 FPS` (uncapped).

| DirectX 12 (`vkd3d-proton 3.1.0`) on H20 SMs | DirectX 11 Deferred HDR PBR (`DXVK 3.1.1`) | 1080p 1M-Tri PBR (`1,048–1,424 FPS` H20) | `vkcube` (`AVX2 MIT-SHM` WSI on H20) |
|---|---|---|---|
| ![DX12 vkd3d-proton H20](screenshots/dx12_vkd3d_h20.png) | ![DX11 Deferred MRT H20](screenshots/dx11_deferred_mrt_h20.png) | ![1M-Tri PBR H20](screenshots/pbr_1m_h20.png) | ![vkcube H20](screenshots/vkcube_h20.png) |

### 3. Conformance, Differential & Official Khronos `VK-GL-CTS` Verification (H20 `qf[2]`, `0` Compiler Warnings, `0` Xids)

#### A. Official Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2` / `deqp-vk`) Baseline — **[docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md)**
> **Disclaimer**: Uncertified developer baseline run using official Khronos `VK-GL-CTS` (`deqp-vk`, headless Vulkan target). Passing a subset of CTS cases does **not** constitute official Khronos Vulkan Conformance certification.

- **36-Module Extended Core Graphics & Compute Suite (`16,442` total cases)**: **`16,432` Passed · `0` Failed · `10` NotSupported · `0` Crashes/Timeouts · `100.00%` Pass Rate (excl. NotSupported)** (`36 / 36` modules at `100.0%`, `0` solvable NS remaining, `0` new GPU Xids).
  - **All 36 / 36 Modules at `100.0%` PASS**: Stencil `S8_UINT` / `D24S8` / `D32FS8` Full Matrices (**`12,288 / 12,288`**), Depth `D16` / `D24S8` / `D32F` / `D32FS8` Compare Ops (**`1,780 / 1,780`**), Vertex Input Single Attribute (**`428 / 428`**, 0 NS — incl. `*_SRGB`, `f16vec*`/`storageInputOutput16`, `R64*`, `mat*`/`dmat*`), Indirect Draw (**`358 / 358`**), Blend `RGBA8` / `RGBA16F` / Dual-Source `RGBA8` (**`298 / 298`**), Rasterization Primitives + Culling + Fill Rules + Flatshading + Provoking Vertex (**`337 / 337`**, incl. `211/211` `VK_EXT/KHR_line_rasterization`), Clipping User Clip/Cull (**`256 / 256`**), API Device Features2 (**`142 / 142`**), RenderPass Subpasses + Load/Store Op None (**`136 / 136`**, 0 NS — incl. `D16_UNORM_S8_UINT`), GLSL Derivatives & Binary Add (**`252 / 252`**), Compute Basic (**`51 / 51`**, 0 NS — incl. dedicated compute-only `qf[1]` + secondary CB dispatch), Tessellation Primitive Discard (**`44 / 44`**), Geometry Basic (**`16 / 16`**), Dynamic Rendering Basic+Resume (**`15 / 15`**), and Synchronization & Occlusion Queries (**`12 / 12`**).
  - **Only `10` Unavoidable Spec / Backend-Driver `NotSupported` Cases Remain**: `8` `non_strict` line cases (mutually exclusive with `strictLines = VK_TRUE`), `1` `api.buffer.basic.max_size` (Vulkan 1.3 `maintenance4` mandatory NS), and `1` `VK_KHR_shader_subgroup_rotate` (not supported by NVIDIA `535.161.08` backend driver).
- **16-Module Quick Smoke Suite (`--quick`, `553` cases)**: **`552 / 552` (`100.00%` excl. `1` NotSupported, `0` Failed, `0` Crashes)**.

#### B. Self-Hosted Regression & Differential Suite (`scripts/run_conformance_suite.sh`: **`16 / 16` PASS**)
- **Differential Pixel-Exact Verification (`0 / 16,384` diff pixels, `max_channel_diff == 0`)**: `SMRAST_RASTER_PATH=reference` vs `auto`, `optimized`, and `SMRAST_PROFILE=generic SMRAST_DISABLE_BINDLESS=1` (`bench/test_v14_correctness_and_portability`, incl. fragment SSBO atomic side-effect helper-invocation guarding).
- **`bench/test_v14_features`**: **`ALL 4/4 SmRast-VK v1.4.0 FEATURE TESTS PASSED!`** — `[1]` Heterogeneous Opaque Nanite Multi-FS (16 distinct FS pipelines × `vert_stride_vec4` 2/4/6 × `cullMode` NONE/BACK, `0/16` bad), `[2]` Alpha-Tested `discard;` Nanite Multi-FS (4-material Layered Color `discard;` + Opaque-First RP Reordering + Depth-Only Atomic `atomicMax` + Zero-Copy Linear-Aliased `D32_SFLOAT` → TMU SRV), `[3]` Strict-Order Multi-FS `BlendPeel` (6 interleaved blended FS pipelines incl. `discard;`), and `[4]` Persistent 12-Tri `null_fs_stencil` Volume + `STORAGE_BIT` Linear-Aliased RT + 16-Mat × 256-Draw 1080p Nanite Multi-FS Throughput (`0.87 ms` / `1,143.6 FPS`).
- **`bench/test_v13_features`**: **`ALL 4/4 SmRast-VK v1.3.0 FEATURE TESTS PASSED!`** — Per-Triangle 2×2 Quad Derivatives & 5-Layer Peel, Cross-Material Bindless+BDA Mega-Batching, GPU-Driven IndirectCount Persistent Work-Stealing, and Dedicated-Memory Linear-Aliased Transient G-Buffer.
- **`bench/test_v12_features`**: **`ALL 12 v1.2.0 FEATURE GROUPS PASSED 100%!`** — Feature Truthfulness Audit, Compute GS, 3-Layer Depth-Peeling `discard;`, LogicOp, Depth Bounds, Non-Solid PolygonMode, Provoking Vertex, Clip/Cull Distances, Late-Z `gl_FragDepth`, GPU OcclusionQuery + Conditional Rendering, Secondary CBs / Multi-Subpass / Multiview, and Compute Tessellation (`TCS`+`TES`).
- **`bench/test_v11_features` .. `bench/test_v04_features` / `bench/test_vk13_game_features` / `bench/smrast_stress_bench`**: **ALL PASS (`rc=0`, `0` Xids; 1080p 1M-Tri PBR `0.96 ms` / `1,042.1 FPS` / `1,037.32 Mtris/s` on H20)**.

---

## Build & Run

### Dependencies (Ubuntu 24.04 / Debian)
```bash
apt-get install -y g++ glslang-tools spirv-tools libspirv-cross-c-shared-dev libshaderc-dev libvulkan-dev libxcb1-dev libxcb-shm0-dev libx11-dev libxext-dev python3
```

### Build
```bash
bash build.sh
# or: make -j$(nproc)
```

### Run Any Vulkan App, Conformance Suite, Benchmark, or Official VK-GL-CTS
```bash
export VK_ICD_FILENAMES="$PWD/smrast_icd.json"
export VK_DRIVER_FILES="$PWD/smrast_icd.json"
# SMRAST_SHADER_DIR is auto-resolved relative to libvulkan_smrast.so via dladdr()
# Optional runtime controls:
#   SMRAST_RASTER_PATH=auto|reference|optimized
#   SMRAST_PROFILE=auto|h20|h100|rtx|mi300x|rdna|generic
#   SMRAST_DISABLE_BINDLESS=1 | SMRAST_DEBUG_CAPS=1 | SMRAST_DEBUG_DISPATCH=1
#   SMRAST_XRAY=1 (1-frame uncapped GPU timestamp profiler via: touch /tmp/smrast_xray.trigger)

# 1. Run full 16/16 regression + differential suite + 1M-tri stress benchmark
bash scripts/run_conformance_suite.sh

# 2. Run standalone 1080p 1M-tri Cook-Torrance PBR benchmark
./build/smrast_stress_bench --width 1920 --height 1080 --tris 1000000 --frames 25

# 3. Build & run official Khronos VK-GL-CTS (headless Vulkan target)
bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts vulkan-cts-1.3.9.2
bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md vulkan-cts-1.3.9.2
# (or pass --quick before the deqp-vk directory for the 16-module smoke check)

# 4. Run windowed Vulkan app via AVX2 MIT-SHM WSI
DISPLAY=:99 vkcube --width 800 --height 600 --c 60
```

---

## Roadmap, Contributing & License

- **Roadmap**: See **[ROADMAP.md](ROADMAP.md)** for Phase 2 (`texture`/`spirv_assembly`/`multiple_attributes` CTS expansion, modular shader compiler & disk cache, cross-vendor RTX/H100/MI300X verification) and Phase 3 (indexed VS shading cache, `VK_EXT_mesh_shader`, `VK_EXT_descriptor_buffer`, multi-queue async compute overlap, and zero-copy streaming).
- **Changelog & Contributing**: See **[CHANGELOG.md](CHANGELOG.md)** and **[CONTRIBUTING.md](CONTRIBUTING.md)**.
- **License**: Released under the **[MIT License](LICENSE)**.
