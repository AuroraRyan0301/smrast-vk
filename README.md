# SMRast-VK — Pure-Compute Vulkan 1.3 (+ Emulated 1.4) Software Rasterizer ICD for Any Datacenter GPU

<p align="center">
  <a href="https://auroraryan0301.github.io/smrast-vk/"><strong>Project Page</strong></a> &nbsp;&middot;&nbsp;
  <a href="ARCHITECTURE.md"><strong>Architecture</strong></a> &nbsp;&middot;&nbsp;
  <a href="#next-up-pure-compute-software-ray-tracing"><strong>Next Up</strong></a>
</p>

<p align="center">
  <img src="docs/figures/teaser.jpg" alt="SMRast-VK: Real-time AAA 3D graphics running purely on datacenter GPU compute SMs with zero hardware rasterizers or ROPs" width="100%">
</p>

<p align="center">
  <em><strong>SMRast-VK</strong> is a general-purpose software rasterizer ICD that turns <strong>any compute-only datacenter GPU</strong> into a real-time Vulkan 1.3 / DX11 / DX12 engine for AAA games and 3D workloads &mdash; reaching <strong>~60 FPS in Assassin's Creed Unity</strong> (<code>58.4&ndash;67.9 FPS</code>, ~14,500 draws/frame, <code>0</code> shader-compile stutters) purely on GPU compute SMs with <strong>zero hardware rasterizers, zero ROPs, and zero RT cores</strong>.</em>
</p>

---

## Overview

Modern datacenter and AI GPUs pack massive compute throughput, multi-TB/s HBM memory, and hardware Texture Mapping Units (TMUs), yet frequently omit, fuse off, or restrict fixed-function graphics pipelines (rasterizers and ROPs). Historically, running Vulkan, DirectX 11 (via DXVK), or DirectX 12 (via vkd3d-proton) on those GPUs meant falling back to CPU software rasterizers like Lavapipe at `<0.05–10 FPS`.

**SMRast-VK** is a drop-in **Khronos Vulkan 1.3 Wrapper ICD (`libvulkan_smrast.so`)** with emulated Vulkan 1.4 (`VK_KHR_maintenance5` / `VK_KHR_maintenance6`). You point `VK_ICD_FILENAMES` at `smrast_icd.json` with zero application changes, and SMRast-VK lowers all five graphics shader stages (`VS`, `TCS`, `TES`, `GS`, `FS`) plus the entire fixed-function rasterization and blending pipeline onto standard `VK_QUEUE_COMPUTE_BIT` queues.

### Headline Results
- **Live *Assassin's Creed Unity* at ~60 FPS on Pure Compute SMs**: **`58.41 FPS`** 1,500-frame average (**`58.85 FPS`** steady, **`61.5–67.9 FPS`** peak) at `1280×720` (~14,500 draws/frame, 135 RenderPasses, 135 app Compute Shaders) on a solo NVIDIA H20 `qf[2]` pure-compute queue — **`GR Active 94.22%`**, **`0.21 ms/frame`** GPU idle bubbles, **`0` frozen seconds** (`≤ 50 ms` max frame hold via persistent `VkPipelineCache` + 4-thread async pre-compiler), **`0.00%`** hardware VTG/Pixel warps, `0` Xids — vs **`<0.05 FPS`** on 48-core CPU Lavapipe (**`1,000×+` faster**).
- **1M-Triangle 1080p Cook-Torrance PBR**: **`0.64 ms/frame`** (**`1,568 FPS`**, **`1.560 Gtris/s`** — **`150×+`** faster than 48-core CPU Lavapipe).
- **Lossless Transparency, 0-ULP Depth Invariance & Sub-1-LSB Parity vs Native Hardware Vulkan**: Verified locked-state per-pixel against native NVIDIA RTX PRO 5000 hardware Vulkan — ***Assassin's Creed Unity* `MeanRGB = 0.38–0.44 / 255`** (`Median = 0.0`, Hopper PTX vs portable GLSL `0.024 / 255`), **UE4 Deferred PBR 5-view suite `48.8–57.3 dB` PSNR** (`0.00–0.03% >16`, `0 px` temporal flicker), and **`6/6` lossless overdraw & 0-ULP Reverse-Z `VK_COMPARE_OP_EQUAL` parity** (`0 / 65,536` pixel diff, bit-identical hashes across Hopper PTX, portable Vulkan Compute, and native hardware Vulkan).
- **Official Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2`, uncertified developer baseline)**: **`16,432 / 16,432` (`100.00%`)** across all **36/36** core graphics & compute modules (`0` failed, `0` crashes, `10` unavoidable spec/backend-driver NotSupported), plus **`18 / 18`** self-hosted regression, audit-hardening & lossless differential test binaries passing on both Hopper PTX and portable Vulkan Compute.

---

## Design Philosophy

Rendering a modern AAA frame with ~15,000 draw calls on compute shaders is rarely limited by raw FLOPs — it is limited by **pipeline stalls, memory traffic, shader compilation hitches, and draw-call granularity**. SMRast-VK is built around five simple principles:

1. **Intercept Only What Is Missing**
   Datacenter GPUs already excel at Compute Shaders (`vkCmdDispatch`), HBM DMA transfers, hardware texture sampling (`TMUs`), and timeline synchronization. SMRast-VK passes all of those straight through to the underlying driver with zero overhead and emulates *only* the graphics pipeline (`vkCmdDraw*`, render passes, clipping, rasterization, depth/stencil, and ROP blending). Render targets use zero-copy linear-aliased buffers or direct `imageStore` writes so hardware TMUs sample them directly without redundant copies.

2. **Route Every Draw to the Right Lossless Fast Path**
   A single monolithic software rasterizer wastes 90% of the GPU on tiny or full-screen draws. Instead, SMRast-VK dynamically splits draws across specialized compute paths without sacrificing exactness:
   - **Full-screen / post-process quads (`≤ 6` verts)** run as a **single fused `VS+FS` compute dispatch** directly in workgroup shared memory — zero intermediate barriers and zero HBM triangle traffic (`32.8 µs/quad`).
   - **Micro-triangles (`bbox ≤ 32–128 px`)** bypass tile binning completely and rasterize directly into a 64-bit Visibility Buffer (`depth << 32 | tri_id`) using L1/L2 pre-reject and lock-free `atomicMin` (`CuRast`).
   - **Dense multi-material geometry, lossless transparency & deferred lighting** run through a **tile-binned 128-material Nanite Visibility Buffer** (`Bin → Fine → M concurrent barrier-free FS dispatches`), with **lossless sparse-tile overflow continuation** for `discard;` (`sp_discard` / `NaniteDiscard`) and heterogeneous `NaniteBlend` (fast Round-0 6-layer pass + exact overflow rounds, zero truncation at any depth complexity), **Mode 4 Tile-SRAM Fused Raster + Inline FS** for homogeneous alpha blending (256-thread SMEM Bitonic sort in strict API order, exact `2×2` quad `dFdx`/`dFdy`, and exact RGBA8/BGRA8 UNORM register ROP quantization with automatic `≤2048`-tri chunk splitting), worst-case-bounded **lossless coalesced multi-light deferred batches**, and zero-atomic `64×64` `Painter64` for small occlusion/fog targets.

3. **Eliminate False Stalls with a Multi-Slot Wave Engine**
   Naive software rasterizers flush and drain the entire GPU between every render pass. Games routinely render 4-cascade shadow atlases into four non-overlapping quadrants of the *same* `VkImage`; naive `VkImage`-level dependency tracking serializes them and leaves most SMs idle. SMRast-VK maintains a **20-slot self-contained `SmRasterSlot` ring** with exact `viewport ∩ scissor` rectangle and buffer byte-range conflict tracking, overlapping independent passes concurrently on a single compute queue (`WaveVS` + `WaveRT`) while splitting `Bin` CTAs across concurrent waves. On *Assassin's Creed Unity*, this drives GPU idle bubbles down to **`0.21 ms/frame`** (`94.22% GR Active`).

4. **Keep the CPU Ahead of the GPU & Eliminate Shader-Compile Stutters**
   At 60 FPS with 14,500 draws/frame, CPU recording and on-demand shader compilation quickly become the bottleneck. SMRast-VK combines **O(1) generation-ID resource tracking**, lock-free descriptor/material caches, and **`SmFastIndCache`** (**`93.3%`** indirect draw hit rate) with a **persistent on-disk native `VkPipelineCache`** and a **4-thread background async shader pre-compiler** that pre-warms base `VS`/`FS`, Persistent Mode 1 `FS`, and Mode 4 Fused Blend immediately on `vkCreateGraphicsPipelines` (with non-blocking fallback for optional fast-path variants) — cutting live gameplay compile hitches from `880–1,700 ms` down to **`0` frozen seconds** (`≤ 50 ms` max hold) while keeping CPU recording well ahead of GPU execution (~85 FPS CPU ceiling, 100% GPU-bound).

5. **Portable Across Any Datacenter GPU with 0-ULP Cross-Path Depth Invariance**
   At startup, `sm_probe_device_capabilities()` dynamically detects compute queue families, wave width (`Wave32`/`Wave64`), 64-bit atomics, Buffer Device Address (`BDA`), and descriptor indexing — running **100% standard portable Vulkan 1.3 Compute** across NVIDIA, AMD, and generic compute GPUs. On NVIDIA Hopper (`sm_90a`), an optional inline PTX 8.2 backend (`VK_NVX_binary_import`, zero `nvcc` build dependency) accelerates hot binning, fine rasterization, TMA bulk copies, and `redux.sync` / `match.any.sync` compaction over raw 64-bit BDA pointers. Pure-FP32 Markstein 2-step FMA Newton-Raphson `sm_rcp_rn`/`sm_div_rn` and canonical `roundEven`/`precise fma` sequences guarantee **0-ULP bit-exact depth invariance** across Hopper PTX, GLSL `small_tri_coop`, Fused Quad, and portable Vulkan Compute (`SMRAST_HOPPER_PTX=0`) — eliminating Early-Z prepass vs base-pass depth-reject artifacts under strict Reverse-Z `VK_COMPARE_OP_EQUAL`.

---

## Architecture

> For deep implementation details, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

### 1. Hybrid Wrapper ICD & Native Silicon Passthrough
SMRast-VK sits as a standard Vulkan ICD between the application (native Vulkan, DXVK, vkd3d-proton, or headless simulators) and the host GPU's compute-only queues. Graphics shader stages are compiled in-process (`SPIRV-Cross` + `libshaderc` + SSA `OpSampledImage` basic-block sinking + `spirv-opt -O`) into compute pipelines, while app Compute Shaders, TMU sampling, DMA, and Sync2 primitives run natively on silicon:

<p align="center">
  <img src="docs/figures/architecture_overview.png" alt="SMRast-VK System Architecture: Graphics-on-Compute Vulkan 1.3/1.4 Wrapper ICD" width="100%">
</p>

### 2. GPU-Driven Adaptive 3-Tier Compute Rasterization Pipeline
Each draw call is routed without CPU readback through the fastest provably exact compute path — 1-dispatch fused `VS+FS` quads, lock-free `CuRast` micro-triangles, or the tile-binned `VisBuf` + 128-material Nanite Deferred Multi-FS pipeline (backed by a GPU-driven BDA index-reuse scanner and lock-free L2 static index cache that cuts redundant vertex shading `3–6×`):

<p align="center">
  <img src="docs/figures/compute_raster_pipeline.png" alt="GPU-Driven Compute Rasterization and Adaptive 3-Tier Fast-Path Pipeline" width="100%">
</p>

### 3. Correctness-First Dual Dispatch & Portable Compute Backends
Before batching or optimizing any draw, SMRast-VK statically inspects the fragment SPIR-V IR in `O(N)` (`sm_analyze_fragment_spirv`) for storage writes, atomics, interlocks, `discard;`, and `gl_FragDepth`. Side-effect draws automatically route to the strict draw-order Reference Path (with 2×2 quad helper-invocation guarding), while safe draws run on the full Optimized Path — using the same differential parity guarantees across both portable Vulkan Compute and Hopper PTX backends:

<p align="center">
  <img src="docs/figures/dual_backend_and_dispatch.png" alt="Correctness-First Dual-Pipeline Dispatch and Cross-Vendor Compute Backends" width="100%">
</p>

---

## Performance & Verification

<p align="center">
  <img src="docs/figures/benchmarks_and_cts.png" alt="SMRast-VK v2.0 Pure-Compute Performance, Per-Pixel Parity, and Khronos VK-GL-CTS 16,432/16,432 Baseline" width="100%">
</p>

### 1. Benchmarks (Pure Compute Queue `qf[2]`, Zero Hardware Rasterizer / ROPs)

Measured on our primary datacenter testbed (**NVIDIA H20**, 78 SMs, 96 GB HBM3, pure-compute `qf[2]`) against **48-Core CPU Mesa Lavapipe (`llvmpipe`, LLVM 20.1.2 AVX2)**:

| Workload / Benchmark | 48-Core CPU Lavapipe | **SMRast-VK v2.0** | Speedup / Telemetry |
|---|---:|---:|---|
| ***Assassin's Creed Unity*** — Live Open-World Gameplay (`1280×720`, ~14,500 draws/f, 135 RPs, 135 AppCS, DXVK 3.1.1) | `<0.05 FPS` | **`58.41 FPS`** avg (**`58.85`** steady / **`61.5–67.9`** peak) | **`1,000×+`** · `GR Active 94.22%` · `0.21 ms/f` bubbles · `0` compile stutters · `0.00%` VTG/Pixel |
| **1M-Triangle 1080p Cook-Torrance PBR** (`smrast_stress_bench`) | `10.1 FPS` (`99 ms`) | **`1,568 FPS`** (**`0.64 ms/f`**, **`1.560 Gtris/s`**) | **`150×+`** vs 48-Core CPU Lavapipe |
| **16-Material × 256-Draw 1080p Nanite Multi-FS** (`test_v14_features`) | — | **`1,254 FPS`** (`0.80 ms/f`) | Barrier-free concurrent multi-material VisBuf |
| **1,000-Draw 1080p Direct & Indirect Mega-Batch** (`test_v07_features`) | — | **`1,153 FPS`** (`0.87–0.91 ms/f`, `1.15 Mdraws/s`) | GPU-driven `IndPrep` + BDA `IdxScan` |
| **100-MegaBatch 1080p Shadow / Z-Prepass** (`test_hopper_cuda`) | — | **`964.9 FPS`** (`1.04 ms/f`) | Single-pass `Fine+Depth+HiZ` + WaveRT |
| **120× 1080p Fullscreen Post-Process Quads** (`test_v15_features` 4A) | — | **`3.93 ms`** (`32.8 µs/quad`) | 1-dispatch fused `VS+FS` (`SM_FS_MODE=2/3`) |
| **Hopper TMA 64 MB HBM3 Bulk Copy / 4-SM Cluster DSMEM** | — | **`3,129 GB/s`** (`0.043 ms`) / **`8.60 µs`** | Inline `VK_NVX_binary_import` over 64-bit BDA |

### 2. Per-Pixel Parity vs Native Hardware Vulkan & Conformance
- **Locked-State Per-Pixel Comparison vs Native NVIDIA RTX PRO 5000 Hardware Vulkan**:
  - ***Assassin's Creed Unity* (DX11 `.gfxr` frame replay, `1280×720`)**: **`MeanRGB = 0.38–0.44 / 255`** (`Median = 0.0`, `p95 = 2.0`, `p99 = 5.0`, `>5 = 0.84%`); Hopper PTX (`PTX=1`) vs portable Vulkan Compute (`PTX=0`) **`MeanRGB = 0.024 / 255`**.
  - **Commercial UE4 Deferred PBR (5-view + 6-frame suite, `1600×900`, default `VS_BDA=ON`)**: **`51.06 dB`** PBR Plaza (`0.03% >16`), **`48.82 dB`** commercial buildings (`0.01% >16`, `107 px`), **`57.27 dB`** cross-pass PMC+MID (`0.00% >16`), **`38.12 dB` / `33.80 dB`** 301-building GIS city (remaining diff is real-time wind-swaying foliage), and **`0 px` (`max=0`)** 6-frame temporal flicker.
  - **Lossless Overdraw & 0-ULP Depth-Invariance Torture Suite (`bench/test_lossless_diff.cpp`, `6/6` PASS)**: deep multi-layer alpha-test, alpha-blend, deferred light overdraw, and `>2048`-tri non-opaque tiles match native RTX PRO 5000 hardware Vulkan at **`MeanRGB = 0.06–0.83 / 255`**; Reverse-Z `VK_COMPARE_OP_EQUAL` prepass invariance (`64`-tri Hopper PTX prepass vs `24`-tri GLSL `small_tri_coop` and `8`-tri Fused Quad) achieves **`max_err = 0, nonzero = 0 / 65,536`** with bit-identical output hashes across H20 `PTX=1`, H20 `PTX=0`, and native hardware Vulkan.
- **Official Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2`, uncertified developer baseline)** — **[docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md)**:
  - **`16,432 / 16,432` (`100.00%` excl. `10` unavoidable spec/backend-driver NotSupported)** across **36 / 36** core modules (`0` Failed, `0` Crashes, `0` Xids): Stencil `12,288/12,288`, Depth `1,780/1,780`, Vertex Input `428/428`, Indirect Draw `358/358`, Rasterization & Lines `337/337`, Blend & Dual-Source `298/298`, User Clip/Cull `256/256`, GLSL Ops & Derivatives `252/252`, RenderPass / Dynamic Rendering / GS / Tessellation / Compute `435/435`.
- **Self-Hosted Regression, Audit-Hardening & Differential Suite**: **`18 / 18`** test binaries passing on both `PTX=1` and `PTX=0` (incl. `test_audit_hardening` and `test_lossless_diff` + 8 pixel-exact cross-path differential checks), `0` compiler warnings (`-Wall -Wextra`), and **8,000+ production DX12 pipelines** verified across 8 modern engines via `vkd3d-proton`.

| 1080p 1M-Tri PBR (`1,568 FPS`) | DirectX 12 (`vkd3d-proton 3.1.0`) | DirectX 11 Deferred HDR PBR (`DXVK 3.1.1`) | Khronos `DamagedHelmet` PBR |
|---|---|---|---|
| ![1M-Tri PBR](screenshots/pbr_1m_h20.png) | ![DX12 vkd3d-proton](screenshots/dx12_vkd3d_h20.png) | ![DX11 Deferred MRT](screenshots/dx11_deferred_mrt_h20.png) | ![Khronos DamagedHelmet PBR](screenshots/damaged_helmet_pbr.jpg) |

| Interior · Khronos / Crytek `Sponza` | Exterior · Alpine Peaks & Glacial Lake | Flame · Blackbody Volumetric Fire | Volume · Nubis Clouds & God-Rays |
|---|---|---|---|
| ![Sponza Interior](screenshots/sponza_interior.jpg) | ![Alpine Sunset Exterior](screenshots/alpine_sunset_exterior.jpg) | ![Volumetric Fire](screenshots/volumetric_fire_plume.jpg) | ![Volumetric Clouds](screenshots/volumetric_clouds_godrays.jpg) |

---

## Vulkan 1.3 Feature Truthfulness Matrix

Every advertised Vulkan feature bit is audited against implementation and tests (`bench/test_v12_features.cpp`):

| Category | Capabilities | Status |
|---|---|---|
| **All 5 Graphics Shader Stages** | `VS`, `TCS`, `TES`, `GS` (all topologies + instancing), `FS` — dynamic `2..16` vec4 stride | **`VK_TRUE`** |
| **Rasterization & Clipping** | 7-plane guard-band clipping, `depthClamp`, depth bias, watertight top-left, 8-float `Clip/CullDistance` across all stages, `LINE`/`POINT` fill modes, `VK_EXT/KHR_line_rasterization` (Rectangular/Bresenham/Smooth/Stippled), `VK_EXT_provoking_vertex`, `VK_EXT_transform_feedback` | **`VK_TRUE`** |
| **Depth, Stencil & Queries** | Lossless 31-bit Reversed-Z, **0-ULP cross-path depth invariance** (Markstein pure-FP32 `sm_rcp_rn`/`sm_div_rn` + canonical `roundEven`/`precise fma`), exact equal-depth tie-breaking (`LEQUAL`/`GEQUAL`/`EQUAL`), Early-Z, Hi-Z, Late-Z `gl_FragDepth`, `depthBounds`, full 8-bit Stencil + sampled stencil SRV, `occlusionQueryPrecise`, HW timestamps, `VK_EXT_conditional_rendering` | **`VK_TRUE`** |
| **Color Blending & Formats** | 8 MRTs × **33 RT Formats** (incl. exact `B10G11R11_UFLOAT` subnormal/RTZ), separate RGB/Alpha blend, `dualSrcBlend`, `logicOp` (16 ops), **lossless** `sp_discard` & `NaniteBlend` (Round-0 + sparse-tile overflow continuation), **Mode 4 Tile-SRAM Fused Blend** (SMEM Bitonic sort + exact `2×2` quad derivatives + UNORM ROP quantization), subresource-aware `vkCmdBlitImage` (mipmaps/cubemaps/3D) | **`VK_TRUE`** |
| **Render Pass, Compute & Sync** | Dynamic Rendering (`RESUMING`/`SUSPENDING`/`LOAD_OP_NONE`), multi-subpass, secondary CBs, `VK_KHR_multiview`, virtual universal + compute-only queue families, persistent `VkPipelineCache` + 4-thread async pre-compiler, `sparseBinding`, `storageInputOutput16`, Timeline Semaphores, Sync2, 10-binding Bindless, Push/Mutable Descriptors, `maintenance5/6` | **`VK_TRUE`** |
| **Honestly Unimplemented** | `alphaToOne`, `pipelineStatisticsQuery`, `variableMultisampleRate`, `inheritedQueries`, `VK_EXT_conservative_rasterization`, `>1×` MSAA | **`VK_FALSE` / Omitted** |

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

### Run Any Vulkan / DX11 / DX12 App or Benchmark
```bash
export VK_ICD_FILENAMES="$PWD/smrast_icd.json"
export VK_DRIVER_FILES="$PWD/smrast_icd.json"
# SMRAST_SHADER_DIR is auto-resolved relative to libvulkan_smrast.so via dladdr()

# Optional runtime controls:
#   SMRAST_RASTER_PATH=auto|reference|optimized
#   SMRAST_PROFILE=auto|h20|h100|rtx|mi300x|rdna|generic
#   SMRAST_HOPPER_PTX=0       (force 100% portable Vulkan Compute on any GPU)
#   SMRAST_GPU_INDEX=0        (pin a single physical device on multi-GPU hosts)
#   SMRAST_ASYNC_DAG=1        (opt-in 8-queue per-lane timeline-semaphore Async DAG)
#   SMRAST_DISABLE_BINDLESS=1 | SMRAST_DEBUG_CAPS=1 | SMRAST_DEBUG_DISPATCH=1
#   SMRAST_XRAY=1             (1-frame GPU timestamp profiler via: touch /tmp/smrast_xray.trigger)

# 1. Run full regression, audit-hardening & differential suite
bash scripts/run_conformance_suite.sh

# 2. Run 1080p 1M-triangle Cook-Torrance PBR benchmark
./build/smrast_stress_bench --width 1920 --height 1080 --tris 1000000 --frames 25

# 3. Build & run official Khronos VK-GL-CTS (headless Vulkan target)
bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts vulkan-cts-1.3.9.2
bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md vulkan-cts-1.3.9.2

# 4. Run windowed Vulkan app via AVX2 MIT-SHM WSI
DISPLAY=:99 vkcube --width 800 --height 600 --c 60
```

---

## Next Up: Pure-Compute Software Ray Tracing

With pure-compute rasterization reaching 60 FPS on dense AAA games and sub-1-LSB parity against hardware Vulkan, the next major milestone is **Pure-Compute Software Ray Tracing** on compute-only datacenter GPUs (zero RT Cores required):
- **`VK_KHR_acceleration_structure`**: GPU-driven BLAS/TLAS BVH construction and refit (LBVH / PLOC / wide BVH) over 64-bit BDA.
- **`VK_KHR_ray_query`**: SPIR-V lowering of `OpRayQuery*` instructions into SMEM-assisted compute BVH traversal for inline RT shadows, reflections, and GI inside any graphics or compute shader.
- **`VK_KHR_ray_tracing_pipeline`**: Wavefront compute lowering of `RGEN` / `RMISS` / `RCHIT` / `RAHIT` / `RINT` stages and Shader Binding Tables (SBT), enabling full hybrid Software Rasterization + Software Ray Tracing on any datacenter GPU.

See **[ROADMAP.md](ROADMAP.md)** for full details.

---

## Documentation & License

- **Architecture & Verification**: [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md)
- **Roadmap & Contributing**: [ROADMAP.md](ROADMAP.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
- **License**: Released under the **[MIT License](LICENSE)**.
