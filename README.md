# SmRast-VK v1.3 — Pure-Compute Vulkan 1.3 (+ Emulated 1.4) Software Rasterizer ICD with Bindless+BDA Mega-Batching & GPU-Driven Persistent Work-Stealing

**SmRast-VK** is a drop-in **Khronos Vulkan 1.3 Wrapper ICD (`libvulkan_smrast.so`)** with **emulated Vulkan 1.4 (`VK_KHR_maintenance5` / `VK_KHR_maintenance6`)** that executes **all 5 classic Vulkan graphics shader stages (`VS` + `TCS` + `TES` + `GS` + `FS`)** and the full fixed-function rasterization/ROP pipeline **100% on compute-only datacenter GPU SMs** (`VK_QUEUE_COMPUTE_BIT`, e.g., NVIDIA H20/H100 `qf[2]` with **8 independent hardware queues + native sparse binding**), touching **zero hardware rasterizer, zero ROPs, and zero RT Cores** — while passing native GPU Compute Shaders, 96 GB HBM3 memory, DMA transfers, hardware GPU timestamps, and hardware Texture Mapping Units (TMUs) straight through to silicon.

---

## Why SmRast-VK?

Datacenter Hopper GPUs (**NVIDIA H20 / H100**) and **AMD MI300X** disable or lack functioning hardware graphics/ROP pipelines (`vkQueueSubmit` on graphics queues hangs DMA on H20), forcing workloads onto CPU Lavapipe (`llvmpipe`, 0.1–10 FPS on complex 3D scenes). Yet an H20 still has **78 Hopper SMs**, **96 GB HBM3 (4 TB/s)**, **8 independent pure-compute hardware queues with sparse binding (`qf[2]`)**, **64-bit buffer atomics (`VK_KHR_shader_atomic_int64`)**, **1-cycle quad subgroup shuffles**, and **working hardware TMUs (`textureGrad`)**.

**SmRast-VK v1.3.0** brings **true cross-material Bindless + bounds-checked branchless BDA UBO Mega-Batching (up to 2,048 mixed Direct+Indirect draws/batch)**, **GPU-driven capped persistent work-stealing threads (`min(needed_wgs, 156)`)**, **fused single-pass `Fine + DepthOnly + HiZ`**, **dedicated-memory zero-copy linear-aliased transient G-Buffers**, and **per-triangle 2×2 quad derivatives + multi-layer back-to-front alpha-blend peeling**:
- **1,000-Draw 1080p Indirect Mega-Batch (`test_v07_features`)**: **`0.92–0.93 ms/frame`** (**`1,078–1,087 FPS`** / **`1.08 Mdraws/s`**) — **`5.1×` faster** than `v1.2.0` (`4.78 ms`)!
- **512 Cross-Material × 16-Texture × 512 Push-Constant Mega-Batch (`test_v13_features`)**: **`0.39–0.67 ms/frame`** (**`1,490–2,560 FPS`**).
- **1M-Tri 1080p Cook-Torrance PBR (`smrast_stress_bench`)**: **`0.70–0.89 ms/frame`** (**`1,119–1,424 FPS`**, **`1.11–1.42 Gtris/s`**) — **`115×–147×`** faster than 48-Core CPU Lavapipe.
- **Ultra-Dense 14,000–22,700-Draw Commercial DX11 Deferred Workload (shared H20)**: **`+33%–45%` higher live 3D FPS** on identical scenes (`5.3–6.0 FPS` → **`7.5–9.6 FPS`**, up to **`8.57 FPS` at 20,394 draws/frame**, peak **`13.9 FPS`**), **`4.3×` lower CPU recording cost** (`121.2 ms` → `27.9 ms`, `<1.5 ms` unoverlapped), **`Breaks(ind=0, push=0, rtds=0)`**, **pixel-perfect overlapping glyph/UI text**, and **`0` GPU Xid faults** across **12/12 passing regression suites** and live 3D runs.

| Classic Reference | Technique Integrated in SmRast-VK v1.3 |
|---|---|
| **CUDARaster** (Laine & Karras, NVIDIA Research) | **GPU-Driven Capped Persistent Work-Stealing Threads (`min(wgs, 156)`)** across `Mega-VS`, `Mega-Bin`, `Fine`, `DepthOnly` & `HiZUpdate`, **7-Plane Homogeneous Guard-Band Clipping** (`w>=1e-4`, `z>=0`, `w-z>=0`, `±4w` XY) + **Real `gl_ClipDistance[8]` / `gl_CullDistance[4]`**, **`VK_EXT_depth_clip_enable`**, **Exact Triangle-vs-Tile Edge Trivial-Reject**, **Uniform-State Fast-Path & WG-Uniform Binary-Search `Mega-Bin`**, **64-Way Warp-Cooperative Large-Triangle Binning**, **Pre-Binning Coarse Hi-Z**, GPU **Active-Tile Compaction**, Depth Bias, Depth Bounds Test, `0x7FC0DEAD` NaN Primitive Restart, `VK_EXT_provoking_vertex`, and Lines/Points/PolygonMode `LINE`/`POINT` |
| **CuRast / compute_rasterizer** (Schütz / Nanite-style) | Lock-free 64-bit `atomicMin` (`depth << 32 \| tri_id`) direct visibility-buffer fast-path expanded to **`bbox ≤ 128 px`** with **branchless precomputed canonical edges**, **lossless 31-bit IEEE-754 Reversed-Z encoding + NaN guard**, deterministic **Vulkan Painter's Order** `(uint64_t(~tid) << 32) \| tid`, **Fused Single-Pass `Fine + DepthOnly + HiZ`**, and zero binning traffic |
| **cuRE / RetroWarp** (Kenzel / Themaister) | **Cross-Material Bindless + Bounds-Checked Branchless BDA UBO + 16-bit Push-Constant Mega-Batching (≤ 2,048 mixed Direct+Indirect draws/batch)** with **Compute-Inline Reset in `Mega-IndPrep`**, **Zero-Copy `Mega-VS`**, **Per-Triangle 2×2 Quad Derivatives + Multi-Layer Back-to-Front Alpha-Blend Peeling** (2–6 layers for overlapping font/UI quads), **Adaptive 2/3-Layer `discard;` Depth-Peeling**, **Dedicated-Memory Zero-Copy Linear-Aliased Transient G-Buffers**, **Loader-Time Hi-Z Compaction**, **Warp-Uniform Y-Band Early-Out**, **16-ULP Cross-Pass Depth Invariance**, **Zero-Bin Inline-Setup Fused Quad FS**, watertight Top-Left Fill-Rule & 4-bit subpixel snapping, and quad-swizzled subgroup compute fragment shading |
| **All-5-Stage SPIR-V → Compute Compiler** (`src/spirv_lower.cpp`) | Thread-local `SPIRV-Cross` + `libshaderc` + **Exact SSA `OpSampledImage` Basic-Block Sinker + Post-Sink `spirv-opt -O`**, **Bindless `VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT` Array Lowering**, **Bounds-Checked Branchless BDA UBO (`sm_bda_rdK`)**, **Compute-Emulated Geometry (`GS`) & Tessellation (`TCS` + GPU Patch Tessellator + `TES`)**, **Dynamic Compact `vert_stride_vec4` (`2..16`)**, **Dual-Source Blending (`SRC1_*`)**, **Color LogicOp (all 16 ops)**, **Late-Z `gl_FragDepth`**, **Warp-Aggregated GPU Occlusion Queries (`subgroupBallot`)**, **Full Vulkan-Spec Stencil**, **33 Color RT Formats (`0..32`)**, `flat`/`noperspective`, and Multiview `gl_ViewIndex` |

---

## What's New in `v1.3.0`

### 1. Per-Triangle 2×2 Quad Derivatives & Multi-Layer Alpha-Blend Peeling (Font/UI Seam & Glyph-Overlap Fix)
- **Root Cause Fixed**: On dense font atlases and overlapping transparent UI quads, (a) naive 2×2 subgroup `dFdx/dFdy` differenced UV coordinates across adjacent triangles belonging to different glyph quads, triggering extreme mip-level spikes (`textureGrad` sampling coarse mipmaps / black atlas padding = vertical black slicing lines), and (b) single-winner VisBuf resolution dropped overlapping glyph kerning quads drawn in painter's order.
- **Solution (`src/spirv_lower.cpp`, `shaders/smrast_fine.comp`, `src/smrast_icd.cpp`)**:
  - **Per-Triangle Analytical Screen-Space Derivatives** in lowered Quad FS: checks whether horizontal/vertical 2×2 quad neighbors belong to the same `(draw_id, prim_id)`; whenever a neighbor crosses a triangle boundary, seamlessly switches to exact analytical triangle-plane derivatives (`dAttr/dx`, `dAttr/dy`) so glyph edges never spike mipmaps or bleed black atlas gutters.
  - **Multi-Layer Back-to-Front Alpha-Blend Peeling**: records up to **6 painter-ordered layers** (`!depthTest`, e.g., multi-layer 2D UI stacks) or **2 exact layers** (`depthTestEnable == true`, e.g., depth-tested HUD/subtitles/decals) per pixel and composites them strictly back-to-front in lowered FS, completely eliminating vertical black glyph cuts, shrinking, and misalignment.

### 2. True Cross-Material / Cross-Push-Constant Bindless + BDA Mega-Batching (≤ 2,048 Mixed Direct+Indirect Draws)
- **Cross-Material Bindless + Bounds-Checked Branchless BDA UBOs (`src/spirv_lower.cpp`, `src/smrast_icd.cpp`)**:
  - Coalesces up to **`2,048` heterogeneous draws** (mixing Direct + Indirect draws, different textures, different UBOs, and different 16-bit push constants) into a **single GPU Mega-Batch** (`Breaks(ind=0, push=0, rtds=0)`).
  - Rewrites per-draw `set=1` sampled textures into a single descriptor-indexed Bindless table (`SmBindlessMatEntry`) and per-draw `set=2` UBOs into `VK_KHR_buffer_device_address` pointers guarded by per-binding `ubo_cnt[8]` bounds via branchless `mix(vec4(0), p.d[min(_u, max(n,1u)-1u)], bvec4(_u < n))` — guaranteeing **0 MMU faults (`0` Xid 13)** even on DX11/DXVK over-declared `vec4 cb[4096]` constant buffers!
- **Compute-Inline Reset, Zero-Copy `Mega-VS` & Uniform-State `Mega-Bin` (`shaders/smrast_indirect_prep.comp`, `shaders/smrast_bin.comp`, `src/spirv_lower.cpp`)**:
  - `Mega-IndPrep` resets `tile_counts`, indirect dispatch headers, peel headers, and work-stealing cursors **inline on the Compute Engine**, eliminating ~2,000 `vkCmdUpdateBuffer` DMA transfers + `TRANSFER → COMPUTE` barriers per frame.
  - Eliminated a 256-byte `SmVsParamsData` per-thread register spill in `Mega-VS` (zero-copy direct `sm_vs_all[slot]` indexing + WG-uniform binary search) and added a **Uniform-State fast-path** (`flags2 bit 16`) in `Mega-Bin`.
  - Per-CB lock-free **Bindless Material MRU Cache** (`dev->ds_res_gen`) + compact 160B WC BAR copy cut CPU draw-recording overhead **`4.3×`** (`121.2 ms/f` → `27.9 ms/f`).

### 3. GPU-Driven Capped Persistent Work-Stealing Threads & Fused Single-Pass `Fine + DepthOnly + HiZ`
- **GPU-Driven Capped Persistent Indirect Launch (`min(needed_wgs, 156)`)**:
  - Instead of fixed-size persistent grids (which waste SMs on small/culled batches), `Mega-IndPrep` and `mark_tile_active` compute exact GPU-driven indirect dispatch counts capped at **`156` resident workgroups (`2 × 78` H20 SMs)** across `Mega-VS`, `Mega-Bin`, `Fine`, `DepthOnly`, and `HiZUpdate` (`SMRAST_PERS_MASK=0x0B` by default, keeping arbitrary user `QuadFS` shaders on exact `CmdDispatchIndirect` to guarantee zero TSG context-switch timeouts / **0 Xid 109**).
  - Launches **0 WGs** on GPU-culled batches, exact WGs on tiny batches, and saturates all 78 SMs with atomic work-stealing on large batches.
- **Fused Single-Pass `Fine + DepthOnly + HiZ` (`shaders/smrast_fine.comp`)**:
  - For depth-only shadow maps and Z-prepasses (up to 7,300+ draws/frame), `smrast_fine.comp` directly writes final `D32F` depth and updates the Coarse `Hi-Z` pyramid in-register in a single pass — eliminating separate `DepthOnly` + `HiZUpdate` dispatches, two GPU compute barriers, and full `VisBuf` HBM3 round-trips.

### 4. Render-Pass Transient Attachment Residency & Dedicated-Memory Zero-Copy Linear Aliasing
- **Safe Dedicated-Memory Linear-Aliased G-Buffers (`src/smrast_icd.cpp`)**:
  - Transparently upgrades dedicated-memory color G-Buffer allocations (including `UNORM`+`SRGB` mutable-format siblings and `LOAD_OP_LOAD` multi-pass chains) to directly-aliased linear `SSBO` backing when layout-compatible, skipping **`70+` `SyncI2A`/`SyncA2I` image↔buffer copies per frame** with bit-exact visual parity (`test_v13_features [4]`).

### Earlier Milestone (`v1.2.0`) Highlights Retained & Verified
- **All 5 Vulkan Graphics Shader Stages on Pure Compute SMs**: Compute-emulated Geometry Shaders (`GS`, Pass 1.5/1.6) and Tessellation Shaders (`TCS` + Fixed-Function GPU Patch Tessellator + `TES`, Pass 1.2/1.3).
- **Full Fixed-Function Vulkan 1.3 Parity & Strict Feature Truthfulness (`sm_sanitize_features()`)**: Color LogicOp (all 16 ops), Depth Bounds Test, PolygonMode `LINE`/`POINT`, `VK_EXT_provoking_vertex`, real `gl_ClipDistance[8]`/`gl_CullDistance[4]`, Late-Z `gl_FragDepth`, warp-aggregated GPU Occlusion Queries + `VK_EXT_conditional_rendering`, Secondary CBs, Multi-Subpass, Partial `vkCmdClearAttachments`, `VK_KHR_multiview`, Dual-Source Blending, and 33 Color RT Formats (`0..32`).

---

## Vulkan 1.3 Completeness & Feature Truthfulness Matrix (`v1.2.0`)

Every feature bit advertised by `SmRast-VK v1.2.0` is strictly audited against actual implementation and regression tests (`bench/test_v12_features.cpp [0]`):

| Category | Feature / Capability | Advertised Status | Implementation & Verification |
|---|---|---|---|
| **Graphics Shader Stages (All 5)** | Vertex (`VS`), Fragment (`FS`) | **`VK_TRUE`** | Compute-lowered (`src/spirv_lower.cpp`), dynamic `2..16` vec4 stride (`test_v04..v12`) |
| | Geometry (`GS` — all input/output topologies + instancing) | **`VK_TRUE`** | Compute Pass 1.5/1.6 (`sm_lower_geometry_spirv`), `test_v12_features [1]` + production tile-culling GS |
| | Tessellation (`TCS` + GPU Patch Tessellator + `TES`) | **`VK_TRUE`** | Compute Pass 1.2/1.3 (`sm_lower_tess_ctrl/eval_spirv`), `test_v12_features [11]` |
| **Rasterization & Clipping** | 7-Plane Guard-Band Clipping, `depthClamp`, `VK_EXT_depth_clip_enable`, Depth Bias, Watertight Top-Left | **`VK_TRUE`** | `smrast_bin.comp` + `smrast_fine.comp` (`test_v05..v09`) |
| | `shaderClipDistance` (8) & `shaderCullDistance` (4) | **`VK_TRUE`** | Homogeneous plane clipping & triangle culling (`test_v12_features [7]`) |
| | `fillModeNonSolid` (`LINE` / `POINT`), `wideLines`, `largePoints` | **`VK_TRUE`** | `smrast_prim_bin.comp` (`test_v06`, `test_v12_features [5]`) |
| | `VK_EXT_provoking_vertex` (`provokingVertexLast`) | **`VK_TRUE`** | Strip parity + restart + flat vertex index (`test_v12_features [6]`) |
| **Depth, Stencil & Queries** | Lossless 31-bit Reversed-Z, 16-ULP Invariance, Early-Z, Hi-Z, Late-Z `gl_FragDepth` | **`VK_TRUE`** | `smrast_fine.comp` + lowered FS (`test_v11 [3]`, `test_v12 [8]`) |
| | `depthBounds` (static & dynamic) | **`VK_TRUE`** | `smrast_bin.comp`, `smrast_fine.comp`, lowered FS (`test_v12 [4]`) |
| | Full 8-bit Stencil (`failOp`/`depthFailOp`/`passOp`) + Sampled Stencil SRV | **`VK_TRUE`** | Lowered FS + `sm_build_null_fs_stencil_spv` + shadow `R32_UINT` SRV (`test_v05`, `test_v11 [2]`) |
| | `occlusionQueryPrecise`, HW Timestamps, `VK_EXT_conditional_rendering` | **`VK_TRUE`** | Warp `subgroupBallot` GPU counters + GPU predicate (`test_v10 [5]`, `test_v12 [9]`) |
| **Color Blending & Formats** | 8 MRTs × **33 RT Formats (`0..32`)**, Separate RGB/Alpha Blend, `dualSrcBlend` (`SRC1_*`), `logicOp` (all 16 ops) | **`VK_TRUE`** | Lowered FS atomic/linear stores (`test_v04`, `test_v11 [1]`, `test_v12 [3, 10B]`) |
| | `sampleRateShading` | **`VK_TRUE`** | Spec-exact at `1×` sample count (`sampleCounts = 1_BIT`, required by DXVK FL 11_0) |
| **Render Pass & Multi-View** | Dynamic Rendering, Multi-Subpass, Secondary CBs, Partial `vkCmdClearAttachments`, `VK_KHR_multiview` | **`VK_TRUE`** | Full state replay + per-view fan-out & layer sync (`test_v12 [10A, 10C]`) |
| **Compute, Memory & Sync** | 8 Independent HW Queues (`qf[2]`), `sparseBinding`, Timeline Semaphores, Sync2, Bindless, Push/Mutable Descriptors, `maintenance5/6` | **`VK_TRUE`** | Native H20 `qf[2]` passthrough + ICD unwrapping (`test_v10`) |
| **Honestly Unimplemented** | `alphaToOne`, `pipelineStatisticsQuery`, `variableMultisampleRate`, `inheritedQueries`, `VK_EXT_transform_feedback`, `VK_EXT_conservative_rasterization`, `>1×` MSAA | **`VK_FALSE` / Omitted** | Explicitly clamped to `VK_FALSE` in `sm_sanitize_features()` and omitted from advertised extensions (`test_v12_features [0]`) — zero silent stubs |

---

## Architecture (`v1.3.0`)

> Deep-dive architecture, GPU timestamp profiling breakdown, multi-engine DX11/DX12 bug post-mortems, and engineering lessons are documented in **[docs/ARCHITECTURE_AND_NOTES.md](docs/ARCHITECTURE_AND_NOTES.md)**.

```
Unmodified Vulkan 1.3 App / DX12 Engine (vkd3d-proton 3.1.0) / DX11 Engine (DXVK 3.1.1)
        │  VK_ICD_FILENAMES=smrast_icd.json
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│               SmRast-VK v1.3 Wrapper ICD (libvulkan_smrast.so)             │
│  • Virtual Queue Family 0: GRAPHICS|COMPUTE|TRANSFER|SPARSE_BINDING        │
│  • Maps 8 independent hardware queues on H20 pure Compute qf[2]            │
│  • Strict Feature Truthfulness Audit (sm_sanitize_features)                │
│  • Cross-Material Bindless + BDA UBO + 16-bit PC Mega-Batcher (<=2048      │
│    mixed Direct+Indirect draws/batch; lock-free Bindless Material MRU)     │
│  • Dedicated-Memory Zero-Copy Linear-Aliased Transient G-Buffers (33 fmts) │
│  • Secondary CBs, Multi-Subpass, Multiview, Partial Clear, CondRendering   │
└───────────────┬──────────────────────────────────────────┬─────────────────┘
                │ All 5 Graphics Shader Stages             │ Compute / DMA
                ▼                                          ▼
  ┌──────────────────────────────────────────────┐   ┌───────────────────┐
  │ In-Process SPIR-V -> Compute Compiler        │   │ Native H20 qf[2]  │
  │  • Exact SSA OpSampledImage Sinker + -O      │   │ 8x HW Queues,     │
  │  • Bindless Texture Array + Bounds-Checked   │   │ SparseBind, Sync2,│
  │    Branchless BDA UBO (sm_bda_rdK, 0 Xid 13) │   │ Timestamps & DMA  │
  │  • Per-Tri 2x2 Quad Derivatives + Multi-Layer│   └───────────────────┘
  │    Alpha-Blend Peeling (2..6 painter layers) │
  │  • Lowered VS, TCS, TES, GS, and Quad FS     │
  └──────────────────────┬───────────────────────┘
                         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │ GPU-Driven Compute Rasterization Engine (H20 78 SMs / 96 GB HBM3)        │
  │  0. Compute-Inline Reset + GPU Indirect Slice Prep (smrast_indirect_prep)│
  │  1. Persistent Zero-Copy Mega-VS (capped min(wgs,156) indirect launch)   │
  │  1.2-1.6 (Optional) Compute TCS -> Patch Tess + TES / Compute GS         │
  │  2. Persistent Uniform-State Mega-Bin (min(wgs,156), 7-Plane + Hi-Z +    │
  │     128px CuRast + 31-bit Rev-Z + DepthBounds; SKIPPED on Quad FS!)      │
  │  3. Persistent Fine (min(wgs,156)): Fused Fine+DepthOnly+HiZ OR          │
  │     Adaptive 2/3-Layer discard; Peel OR 2/6-Layer Alpha-Blend Peel       │
  │  4. Exact Indirect Quad-Subgroup 8-MRT/Stencil/LogicOp/Late-Z/OccQuery FS│
  │  5. Persistent Active-Tile Incremental Coarse Hi-Z (skipped when fused)  │
  └──────────────────────────────────────────────────────────────────────────┘
                         │
                         ▼
   Fused-Sem Async DMA Ring + HOST_CACHED + AVX2 Swizzle + Overlapped MIT-SHM
```

---

## Live Empirical Benchmarks & Verification on NVIDIA H20

Tested live on **NVIDIA H20 (78 SMs, 96 GB HBM3, Driver `535.161.08`)** running 100% on pure Compute Queue `qf[2]` (with zero `SMRAST_BACKEND_ICD` override):

### 1. Compute Rasterizer Throughput & Live Commercial AAA Performance (`v1.1 → v1.3.0`)

Measured on a shared H20 pod against **48-Core CPU Mesa Lavapipe (`llvmpipe`, LLVM 20.1.2 AVX2)**:

| Workload / Benchmark | 48-Core CPU Lavapipe | `v1.1.0` | `v1.2.0` | **`SmRast-VK v1.3.0` (H20 SMs)** | **Highlights** |
|---|---:|---:|---:|---:|---|
| **1M-Tri 1080p Cook-Torrance PBR** (`smrast_stress_bench`) | 9.7–10.4 FPS (`96–103 ms`) | 1,276.8 FPS (`0.78 ms`) | 1,424.3 FPS (`0.70 ms`) | **`1,119–1,424 FPS`** (`0.70–0.89 ms`, **`1.11–1.42 Gtris/s`**) | **115×–147×** vs CPU *(shared H20)* |
| **1,000-Draw 1080p Indirect Mega-Batch** (`test_v07_features`) | — | — | 209.4 FPS (`4.78 ms`) | **`1,078–1,087 FPS`** (**`0.92–0.93 ms`**, CPU `0.32 ms`, GPU `0.60 ms`) | **`5.1×` faster than `v1.2.0`**! |
| **512 Cross-Material × 16-Tex × 512-PC Mega-Batch** (`test_v13_features`) | — | — | *(512 separate batches)* | **`1,490–2,560 FPS`** (**`0.39–0.67 ms`**) | Single Bindless+BDA Indirect Mega-Batch |
| **1,000-Draw 1080p Per-Draw Push-Constant** (`test_v06_features`) | — | 409.4 FPS (`2.44 ms`) | 336.2 FPS (`2.97 ms`) | **`461.4 FPS`** (**`2.17 ms`**, CPU `0.36 ms`, GPU `1.81 ms`) | **`+37%`** vs v1.2, **`26×`** vs v0.6 |
| **1,000-Draw 1080p Per-Draw Dynamic-UBO** (`test_v08_features`) | — | — | 392.6 FPS (`2.55 ms`) | **`456.1 FPS`** (**`2.19 ms`**) | **`+16%`** vs v1.2 |
| **Commercial AAA DX11 Engine — 3D 1M-Tri Deferred Scene** (`1280×720`, 5-MRT + Volumetric Fog + DoF) | 0.12 FPS (`8,400 ms`) | `85–108 FPS` | `84–86 FPS` | **`84–108 FPS`** | **`700×+`** vs CPU Lavapipe |
| **Commercial AAA DX11 Open-World — Ultra-Dense Deferred Scene** (`1280×720`, **`14,000–22,700` draws/frame**, `135` RPs, `135` AppCS, `7` active GS pipelines, shared H20) | `<0.05 FPS` | `3.3–4.6 FPS` (`16×16` GS grid) | `5.3–6.0 FPS` *(same scene, UI glyph slicing)* | **`7.4–9.6 FPS`** *(up to **`8.57 FPS`** @ `20,394` draws/f, peak **`13.91 FPS`**, CPU `<1.5 ms` unoverlapped)* | **`+33%–45%` faster** than v1.2 + **`4.3×` lower CPU cost** + **razor-sharp UI/font text** + **`0` Xids** |

### 2. DirectX 12 (`vkd3d-proton 3.1.0`) & DirectX 11 (`DXVK 3.1.1`) End-to-End Rendering
- **DirectX 12 3D Lit Textured Cube + 2× MRT (`RGBA8` + `RGBA16F`) + Bindless `Texture2DArray` + Push-Descriptor Root CBV** (`bench/dx12_smrast_test.c`): **`DX12_VKD3D_TEST PASS`** (`screenshots/dx12_vkd3d_h20.png`).
- **DirectX 11 3-RT Deferred HDR PBR + `DrawIndexedInstancedIndirect`** (`bench/dx11_3d_mrt_test.c`): **`DEFERRED_MRT_PIXEL PASS`** (`screenshots/dx11_deferred_mrt_h20.png`).
- **Real-World Commercial 3A Engine Compatibility (Metrics Only)**:
  - **Commercial AAA DX11 Open-World Engines (Proton 11 + DXVK 3.1.1)**: **280+ production graphics pipelines (including Geometry Shader tile-culling, Bindless+BDA cross-material Mega-Batching, and overlapping font-atlas UI) compiled and rendered with 0 failures and 0 Xids**.
  - **Commercial AAA DX12 Engines (Proton 11 + vkd3d-proton 3.1.0, SM 6.6 / FL 12_2)**: **8,000+ production DX12 graphics pipelines compiled across 8 distinct modern engines with 0 shader lowering failures and 0 crashes**, running live at `30–60 FPS` (VSync-capped) and up to `287 FPS` (uncapped).

| DirectX 12 (`vkd3d-proton 3.1.0`) on H20 SMs | DirectX 11 Deferred HDR PBR (`DXVK 3.1.1`) | 1080p 1M-Tri PBR (`1,424 FPS` H20) | `vkcube` (`AVX2 MIT-SHM` WSI on H20) |
|---|---|---|---|
| ![DX12 vkd3d-proton H20](screenshots/dx12_vkd3d_h20.png) | ![DX11 Deferred MRT H20](screenshots/dx11_deferred_mrt_h20.png) | ![1M-Tri PBR H20](screenshots/pbr_1m_h20.png) | ![vkcube H20](screenshots/vkcube_h20.png) |

### 3. Feature & Regression Suites (12/12 Passing with `rc=0` on H20 `qf[2]`, `0` Compiler Warnings, `0` Xids)
- **`bench/test_v13_features`**: **`ALL 4/4 SmRast-VK v1.3.0 FEATURE TESTS PASSED!`** — `[1]` Per-Triangle 2×2 Quad Derivatives & 5-Layer Overlapping Alpha-Blend Peeling (font-atlas seam & kerning verification), `[2]` Cross-Material Bindless + Bounds-Checked Branchless BDA UBO + Push-Constant Mega-Batching (512 draws × 16 textures + 512 PCs in a single Indirect Mega-Batch, `0.39–0.67 ms`), `[3]` GPU-Driven Capped Persistent Work-Stealing Threads (`min(wgs, 156)` across `Mega-VS`, `Mega-Bin`, `Fine`, `DepthOnly`, `HiZUpdate`), and `[4]` Dedicated-Memory Zero-Copy Linear-Aliased Transient G-Buffer (`UNORM`+`SRGB` sibling views + `LOAD_OP_LOAD` multi-pass verification).
- **`bench/test_v12_features`**: **`ALL 12 v1.2.0 FEATURE GROUPS PASSED 100%!`** — `[0]` Feature & Format Truthfulness Audit, `[1]` Compute Geometry Shaders (tile-culling + `uvec4` + `points → triangle_strip`), `[2]` 3-Layer GPU Depth-Peeling Batched `discard;`, `[3]` Color LogicOp (`XOR`), `[4]` Depth Bounds Test (`[0.4, 0.9]`), `[5]` PolygonMode `LINE` & `POINT`, `[6]` `VK_EXT_provoking_vertex` `LAST` + `TRIANGLE_STRIP`, `[7]` `gl_ClipDistance` & `gl_CullDistance`, `[8]` Late-Z `gl_FragDepth`, `[9]` Real GPU OcclusionQuery + `VK_EXT_conditional_rendering` (`q0=0, q1=2048`), `[10]` Secondary CBs + Multi-Subpass + Partial `vkCmdClearAttachments` + `R8G8B8A8_UINT` RT + `VK_KHR_multiview` (`layer0/layer1`), and `[11]` Compute-Emulated Tessellation Shaders (`VS+TCS+TES`, `triangles N=4`).
- **`bench/test_v11_features`**: **`V11_FEATURE_TEST PASS`** — Dual-Source Blending (`SRC1_*`), Stencil `depthFailOp=ZERO`, Lossless 31-bit Reversed-Z + 4-ULP Invariance + NaN Guard, `VK_FORMAT_R8_SNORM`, Stencil-Write Uber-Batching (`32` draws) & `40×22` `RGBA16F` Small-RT Blur Chain.
- **`bench/test_v10_features`**: **`V10_FEATURE_TEST PASS`** — Bare `gl_ClipDistance[8]` I/O + `OpSampledImage` Sinker + `spirv-opt`, 8-Queue Pool + Timeline Semaphores + Native `vkQueueBindSparse`, 64-bit `VkAccessFlags2`, `VK_KHR_dedicated_allocation`, HW Timestamps + real GPU Occlusion `occ0=0`, and 4-Thread Concurrent PSO Compile & `>2K` Resize Stress.
- **`bench/test_v09_features` .. `bench/test_v04_features` / `bench/test_vk13_game_features` / `bench/smrast_stress_bench`**: **ALL PASS (`rc=0`)**.

---

## Build & Run

### Dependencies (Ubuntu 24.04 / Debian)
```bash
apt-get install -y g++ glslang-tools spirv-tools libspirv-cross-c-shared-dev libshaderc-dev libvulkan-dev libxcb1-dev libxcb-shm0-dev libx11-dev libxext-dev
```

### Build
```bash
bash build.sh
# or: make -j8
```

### Run Any Vulkan App, DX11 (DXVK), or DX12 (vkd3d-proton) Workload on Pure Compute Queue
```bash
export VK_ICD_FILENAMES="$PWD/smrast_icd.json"
export VK_DRIVER_FILES="$PWD/smrast_icd.json"
export SMRAST_SHADER_DIR="$PWD/build"
# Optional: explicitly point to your GPU's native Vulkan ICD if not in standard ld.so paths
# export SMRAST_BACKEND_ICD=/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0
# export SMRAST_BACKEND_ICD=/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so
# Optional: enable Wine-safe 1-frame pass + vkCmdWriteTimestamp GPU X-Ray profiler (trigger: touch /tmp/smrast_xray.trigger)
# export SMRAST_XRAY=1

DISPLAY=:99 vkcube --width 800 --height 600 --c 60
./build/test_v13_features
./build/test_v12_features
./build/test_v11_features
./build/test_v10_features
./build/test_v09_features
./build/test_v08_features
./build/test_v07_features
./build/test_v06_features
./build/test_v05_features
./build/test_v04_features
./build/smrast_stress_bench 1920 1080 1000000 10
```

---

## Roadmap (`v1.4+`)

1. **Vertex-Reuse Indexed Shading Cache (`VS` Deduplication) & Mesh Shaders**: Shade unique index-buffer vertices once per meshlet/draw (`3×–5×` fewer VS invocations on high-poly instanced meshes) and add `VK_EXT_mesh_shader` compute lowering + `VK_EXT_descriptor_buffer` BDA lowering.
2. **Mega-Peel Single-Pass Alpha/Discard Visibility Compaction**: Replace multi-pass peel synchronization on dense alpha-tested foliage with in-tile shared-memory depth-sorted visibility lists (`2×–3×` faster `MegaPeel` passes).
3. **Zero-Copy Streaming Output & Cross-Vendor CDNA3 Parity**: Direct HBM3-to-NVENC / DMA-BUF hardware video encoding bridge and Wave64 verification on AMD MI300X (`RADV`/`AMDVLK`).
