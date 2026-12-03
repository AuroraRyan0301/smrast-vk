# SMRast-VK v2.0 — Pure-Compute Vulkan 1.3 (+ Emulated 1.4) Software Rasterizer ICD: Single-Queue Hopper CWD Multi-Slot Wave Engine, Nanite M=128, Lock-Free CPU FastIndCache & Hardware-Vulkan Per-Pixel Parity

<p align="center">
  <a href="https://auroraryan0301.github.io/smrast-vk/"><strong>Project Page</strong></a> &nbsp;&middot;&nbsp;
  <a href="ARCHITECTURE.md"><strong>Architecture</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/CTS_DASHBOARD.md"><strong>VK-GL-CTS Baseline (16,432/16,432)</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/ARCHITECTURE_AND_NOTES.md"><strong>Engineering Notes</strong></a>
</p>

<p align="center">
  <img src="docs/figures/teaser.jpg" alt="SMRast-VK: Real-time AAA 3D graphics running purely on datacenter Hopper GPU compute SMs with zero hardware rasterizers or ROPs" width="100%">
</p>

<p align="center">
  <em><strong>SMRast-VK</strong> turns compute-only datacenter GPUs (NVIDIA H20 / H100, AMD MI300X) into real-time Vulkan 1.3 / DX11 / DX12 graphics engines &mdash; executing all 5 shader stages and full rasterization/ROP purely on GPU compute SMs with zero hardware rasterizer or ROP usage.</em>
</p>

**SMRast-VK** is a drop-in **Khronos Vulkan 1.3 Wrapper ICD (`libvulkan_smrast.so`)** with **emulated Vulkan 1.4 (`VK_KHR_maintenance5` / `VK_KHR_maintenance6`)** that executes **all 5 classic Vulkan graphics shader stages (`VS` + `TCS` + `TES` + `GS` + `FS`)** and the full fixed-function rasterization/ROP pipeline **100% on compute-only datacenter GPU SMs** (`VK_QUEUE_COMPUTE_BIT`, e.g., NVIDIA H20/H100 `qf[2]` with **8 independent hardware queues + native sparse binding**), touching **zero hardware rasterizer, zero ROPs, and zero RT Cores** — while passing native GPU Compute Shaders, 96 GB HBM3 memory, DMA transfers, hardware GPU timestamps, and hardware Texture Mapping Units (TMUs) straight through to silicon.

---

## Why SMRast-VK?

Datacenter compute GPUs (**NVIDIA H20 / H100**, **AMD MI300X**) often ship with absent, disabled, or restricted fixed-function graphics/ROP pipelines (for example, `vkQueueSubmit` on hardware graphics queues hangs DMA on NVIDIA H20), forcing headless rendering and graphics workloads onto CPU Lavapipe (`llvmpipe`, 0.1–10 FPS on complex 3D scenes). Yet an H20 still exposes **78 Hopper SMs**, **96 GB HBM3 (4.0 TB/s)**, **128 GiB Full-ReBAR BAR1**, **60 MB L2**, **8 independent pure-compute hardware queues with sparse binding (`qf[2]`)**, **native Hopper `sm_90a` PTX 8.2 instructions (`TMA`, `DPX`, 1-cycle `redux.sync`, `match.any.sync`, Thread Block Clusters + Cross-SM DSMEM)** via `VK_NVX_binary_import`, **64-bit buffer atomics (`VK_KHR_shader_atomic_int64`)**, **1-cycle quad subgroup shuffles**, and **working hardware TMUs (`textureGrad`)**.

**SMRast-VK v2.0** ("Single-Queue Hopper CWD Multi-Slot Wave Engine, Nanite M=128, `SmFastIndCache` & Hardware-Vulkan Per-Pixel Parity") leaps from `v1.9.0`'s `33.2 FPS` to **~60 FPS live AAA open-world gameplay** purely on datacenter compute SMs, while achieving **sub-1-LSB per-pixel parity against native NVIDIA hardware Vulkan** across both DX11 AAA and UE4 Deferred PBR workloads:
- **Live Commercial AAA DX11 Open-World Gameplay (solo NVIDIA H20 `qf[2]` pure compute, `1280×720`, ~14,500 draws/f, `135` RPs, `135` AppCS, compiled-in defaults)**:
  - **`v1.9.0` `33.17 FPS` → `v2.0 Step 1` `41.18–41.9 FPS` → `v2.0 Step 4` `55.10 FPS` avg (`57.33` peak) → `v2.0 Step 5` `58.41 FPS` 1,500-frame avg (`58.85` steady / `61.51–67.7` peak)** — **`+76%` over `v1.9.0`** and **`1,000×+` over 48-Core CPU Lavapipe**.
  - **100 kHz `nsys` Hardware Telemetry (solo H20)**: **`GR Active 94.22%`**, **`SMs Active 56.30%`** (peak `95.9%`), **`SM Issue 16.61%`**, GPU idle bubbles (`≥ 30 µs`) slashed **`-96.5%`** down to **`0.21 ms/frame`**, **`0.00%` VTG/Pixel warps**, `0` NVRM Xids.
- **Hardware-Vulkan Per-Pixel Differential Parity (Native NVIDIA RTX PRO 5000 Hardware Vulkan vs `SMRast-VK v2.0`, default flags, zero workarounds)**:
  - **Commercial UE4 Deferred PBR 5-View + 6-Frame Suite (`1600×900`, `VS_BDA=ON`)**: **`51.06 dB`** (`0.03% >16`) on PBR Plaza, **`48.82 dB`** (`0.01% >16`, `107 px`) on real commercial buildings, **`57.27 dB`** (`0.00% >16`) on cross-pass PMC+MID+StaticMesh, **`38.12 dB` / `33.80 dB`** on a 301-building GIS city (remaining diff only real-time wind-swaying foliage), and **`0 px` (`max=0`)** 6-frame temporal flicker.
  - **Commercial AAA DX11 Locked-State `.gfxr` Frame Replay (`1280×720`)**: **`MeanRGB = 0.38–0.44 / 255`** (`Median = 0.0`, `p95 = 2.0`, `p99 = 5.0`, `>5 = 0.84%`; Hopper `PTX=1` vs portable GLSL `PTX=0` **`MeanRGB = 0.024 / 255`**).
- **Official Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2`, uncertified developer baseline on H20)**: **`16,432 / 16,432` (`100.00%` excl. `10` unavoidable spec/backend-driver NotSupported, `0` Failed, `0` Crashes, `0` new Xids)** across **all 36 core modules (`36/36` at `100.0%`)**, plus **`552 / 552` (`100.00%`)** on the 16-module `--quick` smoke suite; see [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md).
- **1M-Tri 1080p Cook-Torrance PBR (`smrast_stress_bench`)**: **`0.64 ms/frame`** (**`1,567.6 FPS`**, **`1.560 Gtris/s`** — **`150×+`** faster than 48-Core CPU Lavapipe) *(measured on H20; shared-pod contention scales wall-clock latency proportionally)*.
- **Hopper `sm_90a` Hardware Microbenchmarks (`bench/test_hopper_cuda`)**: TMA 64 MB async bulk copy **`0.043 ms` (`3,129.3 GB/s` effective HBM3 R+W)**, 4-SM Thread Block Cluster + TMA + Cross-SM DSMEM **`8.60 µs/launch`** (`76 CTAs / 19 Clusters`, exact checksum), and 100-MegaBatch 1080p Shadow/Z-Prepass **`1.04 ms` (`964.9 FPS`)**.
- **120× 1080p Fullscreen Post-Process `DrawQuad` (`test_v15_features` Bench 4A, `TRIANGLE_STRIP` + `primitiveRestartEnable=VK_TRUE`)**: **`3.93 ms`** (**`32.8 µs/quad`**) — **`4.02×` faster** than `v1.4.0`.
- **16-Material × 256-Draw 1080p Nanite Multi-FS (`test_v14_features`)**: **`0.80 ms/frame`** (**`1,254.4 FPS`**).
- **1,000-Draw 1080p Direct & Indirect Mega-Batch (`test_v07_features`)**: **`0.87–0.91 ms/frame`** (pure GPU **`0.40–0.52 ms`**, **`1,153.1 FPS`** / **`1.15 Mdraws/s`**).
- **512 Cross-Material × 16-Texture × 512 Push-Constant Mega-Batch (`test_v13_features`)**: **`0.42–0.92 ms/frame`** (**`1,087–2,380 FPS`**).
- **Self-Hosted Regression, Audit-Hardening, Differential & Portability Suite (`scripts/run_conformance_suite.sh`)**: **`33 / 33` PASS** across `PTX=1` (`16` + `test_hopper_cuda`) and `PTX=0` (`16` portable Vulkan Compute) on both NVIDIA Hopper H20 and RTX PRO 5000 Blackwell, `0` compiler warnings (`-Wall -Wextra`), and `0` GPU Xid faults.

| Classic Reference | Technique Integrated in SMRast-VK v2.0 |
|---|---|
| **Single-Queue Hopper CWD Multi-Slot Wave Engine & `SmFastIndCache`** (`v2.0`) | **20-Slot `SmRasterSlot` Ring + Lockstep `WaveVS` / Barrierless `WaveRT` (`FLUSH_ONE_WAVE`)**: overlaps all 4 cascade shadow maps (`3× N=4 + N=3 + N=2`) and cross-RP passes on a single Hopper CWD queue with `WAVE_SPLIT_CTAS=1` CTA partitioning, slashing GPU idle bubbles **`-96.5%` (`0.21 ms/f`)** and driving `GR Active` to **`94.22%`**; **`SmFastIndCache`** (`93.3%` indirect draw hit rate) + lock-free `SmImageView` bindless cache + `O(1)` generation-ID resource destruction cut CPU recording `2×` (`~16.2 → ~11.7 ms`, **~85 FPS CPU ceiling**); **Nanite `M=128`**, **`DeferredLight K=63`**, **6-layer `sp_discard`/`sp_bpeel`**, **zero-copy linear-aliased stencil (`SyncA2I -96.5%`)**, **direct `imageStore` quads (`SyncI2A -97.5%`)**, and **Hopper `Painter64` zero-atomic `64×64` rasterizer** |
| **Coalesced Deferred Lighting & VS BDA / 10-Binding Bindless** (`v1.9`) | **Hopper `sm_90a` PTX `hopper_deferred_light_fine`**: coalesces consecutive `(Stencil Mark A_p, Blended Shade B_p)` light volumes into 1 Mega-VS + 1 Bin + 1 in-register stencil Fine (`stn_ow_last` & commutative, tile-wide early-stencil skip, `18`/`31`-layer ordered `vis_buf` emit, single stencil writeback) + 1 Persistent `sp_bpeel` FS (`18` lights in `0.23 ms`); **VS BDA UBO** (`SmBindlessMatEntry` words `40..63`, `VsRuns -45%`, `GAP -25.5%`); **10-binding global bindless heap** (`texture3D`, `textureCube`, `textureCubeArray`, `samplerBuffer`/`usamplerBuffer`/`isamplerBuffer`, `Mega(b) -45%`); hybrid **`K <= 64` 1-CTA `FusedIP`**; opt-in **8-queue `qf[2]` Per-Lane Timeline-Semaphore Async Compute DAG** (`SMRAST_ASYNC_DAG=1`) |
| **NVIDIA Hopper `sm_90a` PTX 8.2 Hardware Engine** (`v1.7–v1.9`) | **15 Audit-Hardened Inline `VK_NVX_binary_import` PTX 8.2 Kernels over Raw 64-Bit BDA**: **TMA** async bulk clear/copy (`3,129 GB/s`), **4-SM Cluster + Cross-SM DSMEM** (`8.60 µs`), **DPX** `vmin2/vmax2` 4×16B vectorized `hopper_fused_indprep_idxscan` (+ zero-barrier `1cta` for `K <= 64`) + **2 MB L2 Static Index-Scan Cache** (with exact SPIR-V BDA write-flow invalidation), ultra-lean `1.8 KB SMEM` `8 CTAs/SM` `hopper_dpx_bin`, **1-cycle `redux.sync`** Hi-Z & tile compaction, specialized `hopper_dpx_fine` / `fine_v17` / `fine_sp` / `fine_bpeel` / `deferred_light_fine` / **16-way `4×4` split-warp `painter_subtile_fine`** / Mode-6 stencil kernels, and clean automatic Vulkan Compute fallback (`SMRAST_HOPPER_PTX=0`) |
| **1-Dispatch Fused `VS+FS` Fullscreen Quad Pipeline** (`v1.8`) | **Lazy `sm_lower_fused_vsfs_quad_spirv`**: fuses BDA vertex fetch (`0..2` VBs with exact OOB bounds guard), `VS` execution into workgroup SMEM (`sm_qv_smem`), inline triangle setup + Olano-Greer `w<=0` clip + SAT full-cover skip, read-only depth/stencil tests, and `FS` shading into **1 single compute dispatch** (`0` `VS(1,1,1)` bubbles, `0` intermediate barriers, `0` HBM3 `clip_verts`/`tris` traffic) with interprocedural VS side-effect rejection and unique `smv_*` SPIRV-Cross symbol prefixing |
| **Unreal Nanite Deferred Visibility Shading** | **64-Material Heterogeneous Nanite Deferred Multi-FS** across **Opaque**, **Depth-Only Atomic `discard;` (`atomicMax`/`atomicMin`)**, **Layered 3-Slice Color `discard;`**, and **Strict-Order Multi-FS `BlendPeel`** with **Per-Layer Active-Tile Compaction** (`emit_nanite_mat_tiles_k6_per_layer` + `32 MB` tile ring, skipping 70–90% empty Layer `1..5` tiles & HBM3 `vis_px` reads), unified `common_stride`, `kFineMask` state decoupling, `M` concurrent barrier-free Indirect FS dispatches, and `1×` multi-layer `HiZUpdate+VisClear` |
| **GPU-Driven Post-Transform Vertex Cache** (`v1.5`) | **Zero-CPU-Readback BDA Indexed VS Vertex Reuse (`shaders/smrast_idx_scan.comp` + `smrast_bin_bda.comp.spv`)**: fused single-draw reset+scan and parallel Mega-Batch/Nanite scan + 256-thread Hillis-Steele vertex compaction across `u8`/`u16`/`u32` indices, `firstIndex`, `vertexOffset`, instancing, and `primitiveRestartEnable`, cutting redundant VS invocations & `clip_vert_buf` HBM3 traffic `3–6×` (cleanly bypassed on non-BDA devices via dual-compiled `smrast_bin.comp.spv`) |
| **CUDARaster** (Laine & Karras, NVIDIA Research) | **GPU-Driven Capped Persistent Work-Stealing Threads** (`min(wgs, 312)` on `Mega-VS`/`Mega-Bin`, `min(wgs, 156)` on `Fine`, `DepthOnly`, `HiZUpdate`, and persistent `null_fs_stencil` light volumes), **Zero-Binning Cooperative Fast-Path (`≤ 24 tris`)**, **8-Bit Subpixel Snapping (`1/256 px`)**, **7-Plane Homogeneous Guard-Band Clipping** + **Unified 8-Float `gl_ClipDistance` / `gl_CullDistance` across `VS`/`TCS`/`TES`/`GS`/`FS`**, **Exact Triangle-vs-Tile Edge Trivial-Reject**, **64-Way Warp-Cooperative Large-Triangle Binning**, **Pre-Binning Coarse Hi-Z**, GPU **Active-Tile Compaction**, Depth Bias, Depth Bounds Test, `0x7FC0DEAD` NaN Primitive Restart, `VK_EXT_provoking_vertex`, `VK_EXT_transform_feedback`, and Adjacency / Lines / Points / PolygonMode `LINE`/`POINT` |
| **CuRast / compute_rasterizer** (Schütz) | Lock-free 64-bit `atomicMin` (`depth << 32 \| tri_id`) direct visibility-buffer fast-path (`bbox ≤ 128 px`) with **L1/L2 Read-Before-Atomic Pre-Reject** (`if (packed < vis_px[pidx])`), **lossless 31-bit IEEE-754 Reversed-Z encoding + NaN guard**, deterministic **Vulkan Painter's Order**, **Fused Single-Pass `Fine + DepthOnly + HiZ`**, and **Depth-Only Opaque Bucket Coalescing** |
| **cuRE / RetroWarp & Hopper Hardware Opts** | **SPIR-V Specialization-Constant 3-Mode FS (`SM_FS_MODE = 0/1/2`)** (zero extra `shaderc` compiles; lazy `fs_pers_pipe` & `fs_quad_pipe`), **Zero-Shared-Mem Precomputed-Edge Convex-Affine Fullscreen `DrawQuad` Fast-Path** (`TRIANGLE_LIST`/`STRIP`/`FAN` + `primRestart` + read-only Early-Z, `32.8 µs/quad`), **Compile-Time `depth_test`/`depth_write`/`depth_bounds` Pruning**, **Direct `uvec4[2]` Constant Indexing & Zero-Init Output PHI Elimination** (eradicates Hopper `3–7 KB` SMEM register spills), **Single-Pass Register Top-K Visibility Peeling (`peel_mode = 4/5`)**, **100% Pure-Compute Inline Reset & Draw-End Barriers**, **Full-ReBAR HBM3 Rings + `__builtin_ia32_sfence()`**, **RP Opaque-First / Discard-Second Reordering**, **Zero-Copy Linear-Aliased `D32_SFLOAT` & `STORAGE_BIT` RTs**, and **Per-Triangle 2×2 Quad Derivatives** |
| **All-5-Stage SPIR-V → Compute Compiler** (`src/spirv_lower.cpp`) | Thread-local `SPIRV-Cross` + `libshaderc` + **Exact SSA `OpSampledImage` Basic-Block Sinker + Post-Sink `spirv-opt -O`**, **Bindless Array Lowering**, **Bounds-Checked Branchless BDA UBO (`sm_bda_rdK`)**, **Compute-Emulated `GS` & `TCS`/`TES`**, **Dynamic Compact `vert_stride_vec4` (`2..16`)**, **Dual-Source Blending (`SRC1_*`)**, **Color LogicOp (16 ops)**, **Late-Z `gl_FragDepth`**, **Warp-Aggregated GPU Occlusion Queries**, **Full Vulkan-Spec Stencil**, **33 Color RT Formats (`0..32`)**, and Multiview `gl_ViewIndex` |

---

## What's New in `v2.0` (`33.2 → 58.4–67.7 FPS` + Per-Pixel Hardware-Vulkan Parity)

### 1. Step 1 — CPU Blackout Elimination (`32.3 → 41.9 FPS`), Hopper `Painter64` & Seqlock `idx_cache`
- **O(1) Generation-ID Resource Destruction & Lock-Free Recording (`ddb1da8`)**: Replaced `O(N)` `sm_DestroyBufferView` scans of unbounded `dev->ds_res_bindings` under `dev->mtx` with O(1) generation-ID live tracking (`live_{buf,iview,bview,samp}_id`), full `DescriptorPool`/`ResetDescriptorPool`/`FreeDescriptorSets` cleanup, single-lock batched `sm_UpdateDescriptorSets`, lock-free CAS `sm_alloc_ring_range`, and quad scissor tile-origin tightening — cutting dead GPU bubbles (`GR < 5%`) **`-83.5%` (`7.39 → 1.22 ms/f`)** and `>2 ms` blackouts **`-94.5%` (`6.18 → 0.34 ms/f`)**, jumping live AAA gameplay from **`32.3` to `41.18 FPS` (`+27.5%`)**.
- **Hopper `Painter64` & Exact SPIR-V BDA Write Classification (`13284d2`)**: Added zero-atomic 64-bit `8×8` sub-tile bitmask `hopper_painter64_bin` + 4-warp strict-descending early-exit `hopper_painter64_fine` (`-34%` on `64×64` occlusion/fog passes), exact SPIR-V BDA dataflow classification (`none`/`push-constant-only`/`general`) preventing DXVK push-constant helpers from invalidating static index slabs, and lock-free Seqlock 2-way L2 `idx_cache` (**`41.9 FPS`**).

### 2. Step 2–3 — Single-Queue Hopper CWD Multi-Slot Wave Engine, Occupancy Unlock & Zero-Copy Sync
- **Cross-RP Coalescing & Multi-Slot `SmRasterSlot` Wave Engine (`5eab640`, `0d4b31c`)**: Introduced an indirect-first multi-slot raster ring (`12–20` self-contained `SmRasterSlot`s) with lockstep Stage-1 `WaveVS` and barrierless Stage-2 `WaveRT` concurrency, exact unbounded SPIR-V reflected `fs_used_bindings`, dynamic UBO/SSBO/`VkBufferView` byte-range conflict tracking, and Vulkan 1.3 WAR dependency tracking (`war_xfer_synced`).
- **Occupancy Unlock (`624` CTAs), Zero-Copy Stencil & Direct `imageStore` Quads (`8214564`)**: Raised H20 persistent workgroups `156 → 312` (`4 CTAs/SM`) and `hopper_dpx_bin`/`hiz`/`depth_only`/TMA/`FusedIP` to **`624` CTAs (`8 CTAs/SM`, `100%` occupancy)**; added dedicated linear-aliased `R32_UINT` stencil images (`stencil_linear_aliased`, cutting `SyncA2I` **`-96.5%`**, `57 → 2.0/f`), direct `imageStore` (`shaderStorageImageWriteWithoutFormat`) in `vsfs_quad_fused` with lazy `SyncI2A` (`SyncI2A` **`-97.5%`**, `40 → 1.0/f`), `local_size_x=128` lowered VS, and lock-free 64-entry `SmMatCache`.

### 3. Step 4 — WaveRT 4-Cascade Shadow Concurrency, Bubble Eradication & PTX Inner-Loop Overhaul (`40.94 → 55.10 / 57.33 FPS`)
- **The `+14.2 FPS` (`+35–40%`) Leap (`7b5b605`)**:
  - **20-Slot Ring + `FLUSH_ONE_WAVE` FIFO WaveRT + `WAVE_SPLIT_CTAS=1`**: Spec-exact viewport/scissor clip intersection and partial-clear tile-bbox conflict checks unlocked **100% 4-cascade shadow concurrency** (`3× N=4 + N=3 + N=2` overlapping WaveRT jobs) while partitioning `Bin` CTAs across concurrent waves — slashing GPU idle bubbles (`≥ 30 µs`) **`-96.5%` down to `0.21 ms/frame`** and lifting `GR Active` to **`93.91%`** (`SMs Active 52.56%`, peak `95.9%`).
  - **Coalesced `DeferredLightBatch` (`N=31`) + Register-Accumulated `sp_bpeel` Blending + Lock-Free CPU Fast Paths**: Combined register-accumulated multi-layer blending, compiled-in optimal thresholds (`CURAST_MAX_PX=32`, `BIG_TRI_TILES=16`), single-lock `UpdateDescriptorSets` with recycled `SmDsMeta`/`SmBufViewMeta`, lock-free `SmImageView` bindless slot cache, and pointer-sorted `MegaVS`.
  - **Hopper PTX Inner-Loop Tightening & `OpGroupNonUniformUMin` Fix**: Upgraded `hopper_dpx_fine_v17` `BATCH=64 → 128` with 4-warp `ballot+popc` compaction (max 4 shared atomics vs 128, `-17` insns/tri across `fine_v17`/`fine_sp`/`fine_bpeel`), eliminated `div.u32` in `BIG_TLOOP`, stripped 2 KB dead SMEM & 29 insns/tri in `painter64_fine`, and fixed Hopper `sm_90` SPIR-V `OpGroupNonUniformUMin` (`subgroupMin(uint)`) codegen in `shaders/smrast_fine.comp` — jumping solo H20 AAA gameplay from **`40.94 FPS` to `55.10 FPS` mean / `57.33 FPS` peak**.

### 4. Step 5 — Nanite `M=128`, 6-Layer `BlendPeel`, `SmFastIndCache` 2× CPU Speedup & `DeferredLight K=63` (`55.10 → 58.41 / 61.51–67.7 FPS`)
- **Breaking the 60 FPS Barrier on Pure Compute SMs (`6f8985d`)**:
  - **`SmFastIndCache` (`93.3%` Indirect Draw Hit Rate)**: Slashed CPU CB recording **`~16.2 → ~11.7 ms`** (`draw 7.89 → 4.05 ms`, lifting CPU ceiling to ~85 FPS and making execution 100% GPU-bound with `WSI(gpu)=3.22 ms`).
  - **Nanite `M=128` + `DeferredLight K=63` + Silky 6-Layer `sp_bpeel`**: Doubled Nanite material table to `128`, widened `sm_sp_k` to 6-bit (`0..63`) with 60M-pixel Slot 0 `vis_buf` (coalescing up to 35+ lights per batch), upgraded `hopper_dpx_fine_sp` to `.minnctapersm 4` with `vote.sync.any.pred` empty-layer skip, and preserved artifact-free 6-layer volumetric transparency.
  - **PTX `match.any.sync.b32` Single-Tile Warp Aggregation & `FusedIP` Deferred UBO Writes**: Aggregated single-tile bin atomics per warp, rotated `BIG_TLOOP` tiles per CTA to eliminate L2 hotspots, and deferred `FusedIP` `vs_ubo` writes past `idx_cache` `fence.acq_rel.gpu` — reaching **`58.41 FPS` 1,500-frame mean (`58.85` steady, `61.51–67.7` peak)** with **`GR Active 94.22%`** and **`SMs Active 56.30%`**.

### 5. Hardware-Vulkan Per-Pixel Differential Parity (Native RTX PRO 5000 vs SMRast-VK, `7f6e4be` → `e88675f`)
- **UE4 Deferred PBR Fixes (`e88675f`)**:
  - **Depth-Only / Shadow-Only `VS_BDA` Dynamic UBO Fix**: Snapshotted `app_dsl_dyn_ubos` in `sm_CreatePipelineLayout` and populated `pend->pipe_dyn_ubos` unconditionally outside `if (fs_spv_ptr)` in `sm_CreateGraphicsPipelines`, eliminating ring-buffer offset-0 depth/shadow corruption and temporal blackouts (`03_crosspass_pmc` **`7.06 → 57.27 dB`**, 6-frame temporal flicker **`0 px`**).
  - **Subresource-Aware Pure-Compute `sm_CmdBlitImage` & Multi-Subresource Barriers**: Replaced hardcoded `(mip=0, layer=0)` blit syncs with full `mipLevel`/`baseArrayLayer`/`layerCount`/3D-slice support and a GPU-safe `blit_scratch_buf` for `si == di` self-blits (`RHIGenerateMips` cubemap mipmaps for UE4 `SkyLight`), plus strict `b_single_sub` layout transition handling in `sm_CmdPipelineBarrier`/`2` (`01_plaza_pbr` **`19.26 → 51.06 dB`**, `02_neon_real` **`12.36 → 48.82 dB`**).
- **DX11 AAA Replay & Multi-Layer Correctness Fixes (`7f6e4be`, `af0ea9e`, `74b0137`, `e88675f`)**:
  - Exact **`B10G11R11_UFLOAT_PACK32`** subnormal + hardware round-toward-zero (RTZ) encode/decode across GLSL and PTX; **6-layer `sp_discard`** in both GLSL and Hopper PTX; **exact Vulkan equal-depth tie-breaking** (bit-31 `~tid` tag for `LEQUAL`/`GEQUAL`/`EQUAL`); **`linear_aliased` `CmdCopyBufferToImage`** direct upload and **`vis_buf` capacity guards**; **WaveHiZ** cross-wave flush and `sm_clear_pass_attachments` ordering; **FIFO quarantine bindless heap recycling** (`SM_BINDLESS_MAX_TBUF` `4K → 16K`); and dynamic `NaniteDiscard` per-tile bin capacity (up to `16,384` tris/tile) — driving full-frame DX11 AAA replay error vs native NVIDIA hardware Vulkan down to **`MeanRGB = 0.38–0.44 / 255`** (`Median = 0.0`, `PTX=1` vs `PTX=0` **`0.024 / 255`**).

---

## Previous Milestone Highlights (`v1.9.0`)

### 1. Coalesced Deferred Lighting Engine & Hopper PTX `hopper_deferred_light_fine`
- **Multi-Light Stencil-Volume + Blended-Shade Coalescing (`src/smrast_hopper_stencil.cpp`, `src/smrast_icd.cpp`, `bench/test_v16_features.cpp`)**:
  - Coalesces consecutive `(Stencil-Volume Mark A_p, Blended Light-Shade B_p)` draw pairs into **one single pipeline**: `1 FusedIP_1cta → Mega-VS → 1 Hopper DPX Bin → 1 hopper_deferred_light_fine → 1 Persistent SM_FS_MODE=1 sp_bpeel FS`.
  - Evaluates both overwrite-max-`tid` (`stn_ow_last`) and commutative stencil marks **in-register per pixel** with tile-wide early-stencil skip, emits up to `18` (`720p`) / `31` (`5-bit sp_k`) overlapping light-shade layers into `vis_buf` in strict API draw order, writes back the final stencil byte once, and compacts surviving shade tiles (`test_v16_features [Test 5]`: 20 overlapping lights, `0`-pixel diff across `Reference`, `Hopper-PTX`, and `Vulkan-Compute`).
  - Live AAA deferred pass collapses up to **47 lights into 5 launches** (**`18` lights / `36` draws / `4,992` tris in `0.23 ms`**), cutting `Draw3D` **`-35.0%` time / `-75.9%` events** and `SMALL(<0.08ms) Draw3D` **`-89.4%` time / `-92.5%` micro-events** (`9.32 ms [227] → 0.99 ms [17]`).

### 2. VS BDA UBO Lowering & Expanded 10-Binding Global Bindless Heap
- **VS BDA UBO & Texel Buffer Bindless Lowering (`src/spirv_lower.cpp`, `src/smrast_raster_engine.cpp`, `src/smrast_icd.cpp`)**:
  - Packs up to 8 bounds-checked VS UBO 64-bit BDA pointers into `SmBindlessMatEntry` `words[40..63]` (zero struct growth, `256 B`) plus VS uniform texel buffers, shrinking per-frame `VsRuns` **`-45%` (`~615 → ~330`)**, `DeferredLightBatch(N=18)` VS runs **`36 → 2` (`-94%`)**, and CPU-GPU `GAP` **`-25.5%` (`15.87 → 11.83 ms / 2f`)** (opt-out via `SMRAST_NO_VS_BDA=1`).
  - Expands global `bindless_ds` to **10 bindings** (`texture2D`, `sampler2D`, `sampler`, `SmBlMatBuf`, `texture3D`, `textureCube`, `textureCubeArray`, `samplerBuffer`, `usamplerBuffer`, `isamplerBuffer`) with safe slot-0 dummy views and O(1) destruction invalidation — unlocking full `set 1` bindless coalescing on local cubemap/IBL & shadow-cubemap-array lights and cutting per-frame `Mega(b)` batches **`-45%` (`107 → 59`)**.

### 3. Hybrid 1-CTA `FusedIP` (`K <= 64`) & Per-Lane Multi-Queue Async Compute DAG
- **Zero-Grid-Barrier `hopper_fused_indprep_idxscan_1cta` (`src/smrast_hopper_v17.cpp`)**: Uses 1 thread/draw SMEM-fused reset + IndPrep + L2 index-cache probe + warp-ballot cold-miss DPX scan automatically on small `K <= 64` batches (`SMRAST_HOPPER_FIP_1CTA_MAX`), retaining 78-SM multi-CTA saturation for large `K > 64` MegaBatches.
- **8-Queue `qf[2]` Per-Lane Timeline-Semaphore Async Compute DAG (`src/smrast_icd.cpp`)**: Implements fork/join DAG scheduling backed by 8 independent per-lane timeline semaphores (`dag_lane_sem[0..7]`) guaranteeing strict monotonic signaling (`VUID-vkQueueSubmit2-value-03875`). Opt-in via `SMRAST_ASYNC_DAG=1` (single-queue Hopper CWD remains default for lowest intra-pass latency; verified `0`-hang / `0`-Xid / `26/26` PASS when enabled).

---

## Previous Milestone Highlights (`v1.8.0`)

### 1. Security & Correctness Audit-Hardening Merged Across Both Vulkan Compute & All Hopper `sm_90a` PTX 8.2 Kernels
- **Full Audit-Hardening Integration (`bench/test_audit_hardening.cpp`, `src/smrast_dispatch.cpp`, `src/smrast_icd.cpp`, `src/smrast_hopper_*.cpp`)**:
  - Merged `fix/audit-hardening` and ported all 6 high-risk correctness/safety invariants directly into all `v1.7` Hopper PTX 8.2 kernels (`hopper_dpx_bin`, `hopper_fused_indprep_idxscan`, `hopper_dpx_fine_v17`, `hopper_dpx_fine_sp`, `hopper_dpx_fine_bpeel`, `hopper_small_stencil_only`, `hopper_dpx_fine_stencil`): interprocedural SPIR-V pointer/side-effect analysis, `tri_id == 0xFFFFFFFFu` bounds-safe guarding, `max_elem` BDA index-buffer bounds guards, stencil-overwrite/write-mask preservation, descriptor lifetime & BDA safety, and `test_audit_hardening` regression checks passing under BOTH `SMRAST_HOPPER_PTX=1` and `SMRAST_HOPPER_PTX=0`.

### 2. True 1-Dispatch Fused `VS+FS` Fullscreen Quad Pipeline (`sm_lower_fused_vsfs_quad_spirv`)
- **Zero-Bubble Fullscreen Post-Processing (`src/spirv_lower.cpp`, `src/smrast_icd.cpp`, `include/smrast_internal.h`)**:
  - Lazily fuses eligible fullscreen/post-process quad pipelines (`0..2` VBs via bounds-checked 64-bit BDA `SmQuadVbU32`, `<= 6` non-indexed vertices, single instance) into **one single compute dispatch**: threads `0..vcount-1` run `VS` directly into workgroup SMEM (`sm_qv_smem`), `barrier()`, thread `0` runs inline triangle setup + Olano-Greer `w<=0` clipping + SAT full-cover skip, and all 256 threads shade directly from SMEM — completely eliminating `VS(1,1,1)` 77-SM idle bubbles, intermediate GPU barriers, `vs_ubo` PCIe writes, and HBM3 `clip_verts`/`tri_setup` traffic (`DrawQuad` cut **`-17.4%`**, `9.45 → 7.81 ms` across 239 quads, `99.99%` fullscreen quad hit rate).
  - Enforces full Vulkan spec safety: interprocedural VS side-effect rejection, VS image-read rejection, disjoint `(set, binding)` / push-constant / specialization-ID collision guards, unique `smv_*` SPIRV-Cross symbol prefixing, exact VB byte-extent OOB checks, and read-only depth + `passOp != KEEP` stencil quad inline support.

### 3. Hopper `sm_90a` PTX Binner ILP, 16-Way `4×4` Split-Warp Subtile Fine, 2 MB L2 Static Index-Scan Cache & Barrier Cleanup
- **Hopper PTX Binner (`src/smrast_hopper_bin.cpp`) & 16-Way Subtile Painter (`src/smrast_hopper_v17.cpp`)**:
  - Added pixel-center screen AABB tightening (`hopper_dpx_bin` + `shaders/smrast_bin.comp`), skipped dead 80 B `TriSetup` stores in CuRast depth-only MegaBatches, replaced 11-deep serial NaN/Inf chain with a 4-deep parallel binary `max.NaN.f32(abs)` tree, added fast-clip bypass skipping 38 post-clip ops on unclipped triangles, interleaved 4-way AABB + DPX `vmax`, hoisted CuRast `dz1/dz2` + predicated edge tests (preserving `64 regs / 8 CTAs/SM`, cutting `M.Bin+N.Bin` **`-14.7%`**), and upgraded `hopper_painter_subtile_fine` to 16-way `4×4` split-warp (`-45%` on `64×64` occlusion Fine).
- **Vulkan-Spec-Compliant 2 MB L2 Static Index-Scan Cache & Duplicate Barrier Elimination (`src/smrast_icd.cpp`)**:
  - Unlocked static index-scan caching on `80.25%` of indirect 3D draws via exact SPIR-V static type-flow BDA write-capability analysis (`OpTypePointer PhysicalStorageBuffer` + `OpStore`/`OpCopyMemory*`/mutating `OpAtomic*`) with full invalidation across SSBO/texel/XFB/transfer/BDA-write dispatches, and eliminated 5 redundant back-to-back `COMPUTE→COMPUTE` barriers on non-depth-writing MegaBatches (`Draw3D` `-0.55 ms`, pushing solo live AAA gameplay to **`38.65 FPS` Top-5 avg / `38.89 FPS` peak**, 2-frame pure GPU `SUM = 50.68 ms`).

---

## Previous Milestone Highlights (`v1.7.0`)

### 1. Native NVIDIA Hopper (`sm_90a`) PTX 8.2 Compute Backend (`VK_NVX_binary_import`, Raw 64-Bit BDA)
- **Zero-Glue Vulkan-Inline PTX Execution (`src/smrast_hopper_*.cpp`, `include/smrast_hopper_ptx.h`)**: Compiles 13 hand-tuned Hopper `sm_90a` PTX 8.2 modules at device startup via `vkCreateCuModuleNVX` (zero `nvcc` build dependency) and launches them directly inside the active `VkCommandBuffer` (`vkCmdCuLaunchKernelNVX`) with raw 64-bit Vulkan `VkDeviceAddress` pointers — eliminating descriptor binds, external-FD/semaphore switches, and cross-API synchronization while retaining automatic 100%-compatible portable Vulkan Compute fallback (`SMRAST_HOPPER_PTX=0`).
- **TMA Async Bulk Engine & 4-SM Cluster + Cross-SM DSMEM (`src/smrast_hopper_ptx.cpp`, `src/smrast_hopper_cluster.cpp`)**: Uses Hopper TMA (`cp.async.bulk.*`) for fast buffer/attachment clears & copies (**`3,129.3 GB/s`** effective HBM3 R+W in `test_hopper_cuda`), 1-cycle `redux.sync` for Hi-Z & multi-slice `vis_px` clear, and 4-SM Thread Block Clusters + Cross-SM DSMEM (`mapa.shared::cluster` / `ld.shared::cluster`, **`8.60 µs/launch`**).

### 2. Fused DPX `IndPrep+IdxScan`, 1.8 KB SMEM `8 CTAs/SM` `hopper_dpx_bin` & 7-Plane Fused-Quad Clip
- **`hopper_fused_indprep_idxscan` (`src/smrast_hopper_v17.cpp`)**: Fuses indirect draw preparation and BDA index scanning into 1 persistent launch (zero intermediate barrier), using 4× `ld.global.nc.v4.u32` + Hopper DPX `vmin2/vmax2` (`1,024` `u16` indices/warp/iter), pure `DEVICE_LOCAL` completion sync (`H.sync_bda`), and 2-barrier `shfl.sync` dual prefix compaction.
- **Ultra-Lean `hopper_dpx_bin` (`src/smrast_hopper_bin.cpp`)**: Compiles at `128` threads/CTA, `64` regs, **`1,872 B` SMEM**, **`8 CTAs/SM`** (`1,024` threads/SM, `>213 KB` L1 cache per SM), DPX 3-way `vmin/vmax` tile bounds, exact edge-vs-tile reject, CuRast micro-tri direct rasterization, `16-ULP EQUAL` Hi-Z, and a 128-way parallel inline `.local` ping-pong 7-plane clipper (zero fast-path `.local` touches, zero clip barriers) — cutting `M.Bin` **`-25.8%`** and `N.Bin` **`-31.0%`**, and pushing `smrast_stress_bench` to **`0.69 ms` (`1,454.8 FPS` / `1.448 Gtris/s`)**.
- **7-Plane Guard-Band Clipping in `sm_vs_emit_fused_quad` (`src/spirv_lower.cpp`)**: Guards `SM_FS_MODE=3` fused small-RT quads with exact 7-plane guard-band clipping (`0/57,344` pixel diffs).

### 3. Specialized Hopper Fine & Stencil Rasterizers (`dpx_fine`, `fine_v17`, `fine_sp`, `fine_bpeel`, `painter_subtile`, `stencil`)
- **Optimal Multi-Kernel Fine Dispatch (`src/smrast_hopper_ptx.cpp`, `src/smrast_hopper_fine_v17.cpp`, `src/smrast_hopper_v17.cpp`, `src/smrast_hopper_stencil.cpp`, `src/smrast_icd.cpp`)**:
  - `hopper_dpx_fine` (`62 regs, 0 B local, 4 CTAs/SM`): zero-atomic-contention `redux.sync` Y-band opaque rasterizer (`peel_mode==0`, Fused `Fine+DepthOnly+HiZ`) for shadows & Z-prepasses.
  - `hopper_dpx_fine_v17` (`BATCH=64, ~5 KB SMEM`): `8×4` sub-tile bitmask + 1-load `s_mb` + `s_tkey` pre-edge early-Z + Early-Stencil tile/pixel reject + 1-cycle `redux.sync.or` surviving-tile compaction + `small_tri_direct` + inline 64-material classifier (**`-22.4%`** on stencil-tested deferred lighting batches).
  - `hopper_dpx_fine_sp` (`peel_mode==4`, `s_tkey[128]` pre-edge depth-key early-reject): skips occluded alpha-test geometry before edge equations (**`-45%` to `-50%`** on dense multi-layer foliage passes).
  - `hopper_dpx_fine_bpeel` (`peel_mode==5`, `sp_blend k=2..6`, `BATCH=64, ~4.7 KB SMEM`): register-packed 32-bit ascending-`tid` Top-K with pre-edge `tid` rejection and 6-layer per-layer Nanite classification (**`-17.3%`** vs GLSL).
  - `hopper_painter_subtile_fine` (4-way `8×8` sub-tile split for `64×64` occlusion) + `hopper_small_stencil_only` & `hopper_dpx_fine_stencil` (Mode 6 Carmack & `stn_ow_last`, **`-36.3%`** on stencil-only volumes).

---

## Previous Milestone Highlights (`v1.6.0`)

### 1. Zero-Bubble Frame Execution (Pipelined WSI Present + 3-Bit Barrier Coalescer + Indirect VS Occupancy Fix)
- **Pipelined WSI Present (`src/smrast_wsi.cpp`)**: Overlaps frame `N` WSI readback with frame `N+1` command recording & GPU execution (cutting WSI GPU wait from `36.4–37.4 ms` down to **`7.1–9.9 ms`**).
- **3-Bit Dirty-State Barrier Coalescer & `emit_compute_ready_barrier` (`include/smrast_internal.h`, `src/smrast_icd.cpp`)**: Tracks `cb_xfer_dirty`, `cb_comp_for_comp`, and `cb_comp_for_xfer` independently, eliminating **~460 duplicate full-GPU barriers/frame** across MegaBatches, Nanite Multi-FS, Single Draws, and back-to-back independent `AppCS` dispatches while keeping Transfer consumers strictly synchronized.
- **Cross-Pipeline Canonical VS Cache, `(ind_prep_ds, sm_vs_run_less)` Sort & Indirect VS SM Occupancy Fix (`src/smrast_icd.cpp`)**: Shares compiled canonical VS compute pipelines/layouts across distinct graphics pipelines (`vs_layout_cache`/`vs_pipe_cache`), sorts runs to maximize VS wave coalescing, and raises indirect `M.VS`/`N.VS` min workgroups (`8u → 78u/32u`) to saturate all 78 SMs — cutting indirect VS time in half (`2.78 → 1.38 ms/f`).

### 2. 1-Pass Inline Stencil-Only Mode 6, Early-Stencil Tile Compaction & Direct L1/L2 Depth-Only
- **Mode 6 Inline Stencil-Only (`shaders/smrast_fine.comp`, `src/smrast_raster_engine.cpp`, `src/smrast_icd.cpp`)**: Adds binding 8 (`StencilBuf`) and 64 B push constants to `Fine` for zero-VisBuf, zero-FS-dispatch inline stencil rasterization supporting both commutative shadow volumes (Carmack's Reverse `INCR_WRAP`/`DECR_WRAP`) and non-commutative overwrite volumes (`stn_ow_last`: exact max-`tid` last-triangle semantics for `ALWAYS + REPLACE/ZERO` deferred light-volume marking).
- **Early-Stencil Tile Rejection & Compaction (`early_stn` / `compact_stn`)**: Rejects empty stencil tiles before `small_tri_direct` triangle loads and compacts active tiles for subsequent FS shading, skipping 80–95% of deferred light-volume shading work.
- **Effective Depth-Only (`eff_no_fs`), Direct L1/L2 Depth-Only (`direct_depth_only`), `SM_FS_MODE=3` Inline-Edge Quads & Reverse-Order `painter_only` Early-Cull**: Detects dummy FS on depth-only passes (`eff_no_fs`, audited for `writes_sample_mask` / side-effects / `discard;` / `gl_FragDepth`), rasterizes tiny-RT (`W*H <= 16384`) depth-only passes directly into L2-resident `depth_u32[]` inside `Bin`, runs `SM_FS_MODE == 3u` Zero-Bin Inline-Edge Fused-Quad FS with Olano-Greer `w <= 0` clipping on small RTs (`W*H <= 16384`), and adds reverse-order `painter_only` early-cull in `Fine` (`tid < tile_min_tid` before HBM3 `tris[tid]` loads — cutting `64×64` occlusion `Fine` **`-38.2%`**, `1.78 → 1.10 ms/f`).

### 3. Warp-Stealing `IdxScan`, `Bin` ALU/Store Deferral & `Fine` `BATCH=128` 2D `8×4` Sub-Tile Remapping
- **`shaders/smrast_idx_scan.comp`**: 1-Warp-Per-Draw work-stealing Mode 1 (`0` barriers, `0` shared mem), 2× `uint16` vectorized word loads in both Mode 0 & Mode 1, dynamic `seen_sent` primitive-restart elimination, and 2-barrier `subgroupInclusiveAdd` prefix compaction (skipping culled draw UBO stores).
- **`shaders/smrast_bin.comp`**: 2-load aligned `uint16` BDA fetches, early backface/degenerate cull before depth/edge setup, fast 1-tile Hi-Z before `make_edge`, deferred `tris[tid]` HBM3 writes on CuRast micro-triangles, exact 16-ULP `VK_COMPARE_OP_EQUAL` Pre-Bin/Fine Hi-Z, and zero-barrier `s_big_cnt == 0`.
- **`shaders/smrast_fine.comp`**: `BATCH = 128u` with `8×4` 2D sub-tile warp remapping (`s_sub[8][4]`), pre-resolved `s_mat_id[BATCH]` (eliminating per-pixel HBM3 `tris[]` reads in Nanite classify), empty `sp_peel` `vis_px` write skipping, and removal of redundant inter-batch Hi-Z tightening on `sp_discard`.

---

## Previous Milestone Highlights (`v1.5.0`)

### 1. GPU-Driven Indexed VS Vertex Reuse (Zero-CPU-Readback BDA Scanner)
- **`shaders/smrast_idx_scan.comp` + `smrast_bin_bda.comp.spv`**: Scans `u8`/`u16`/`u32` index buffers directly on the GPU via `VK_KHR_buffer_device_address` (BDA) across single draws (fused with single-draw metadata reset in 1 dispatch), Direct/Indirect Mega-Batches, and Nanite Multi-FS (parallel per-draw scan + 256-thread Hillis-Steele unique vertex compaction).
- Shades each unique vertex once (`indexed == 4u` direct compaction path in `src/spirv_lower.cpp`) while `smrast_bin_bda.comp` reconstructs exact topology, `firstIndex`, `vertexOffset`, instancing, `primitiveRestartEnable`, and `last_provoking_vertex` directly from the BDA index stream — eliminating `3–6×` redundant vertex shading & `clip_vert_buf` HBM3 bandwidth (`smrast_stress_bench`: `0.94 ms` → **`0.75 ms` / `1,336.1 FPS` / `1.330 Gtris/s`**).
- **100% Portable Non-BDA Fallback**: `smrast_bin.comp.spv` remains completely BDA-free; `smrast_bin_bda.comp.spv` and `smrast_idx_scan.comp.spv` load conditionally only when `dev->has_bda` is true (verified byte-exact under `SMRAST_DISABLE_BDA=1` and `SMRAST_NO_IDX_REUSE=1`).

### 2. Per-Layer Active-Tile Compaction for Layered `discard;` & `BlendPeel` Nanite Multi-FS
- **`shaders/smrast_fine.comp` (`emit_nanite_mat_tiles_k6_per_layer`), `shaders/smrast_indirect_prep.comp`, `src/smrast_raster_engine.cpp`, `src/smrast_icd.cpp`**:
  - Expands `active_tiles_buf` (`8 MB → 32 MB`) and adds per-layer indirect dispatch headers (`SM_DC_NANITE_LAY_BASE = 6144u`, zeroed in parallel by `smrast_indirect_prep.comp`).
  - `Fine` tracks per-layer 64-bit material bitmasks (`shared uint s_mlo[6], s_mhi[6]`, 2 barriers total) and emits compact per-layer active-tile lists so Layer `1..5` FS dispatches skip 70–90% empty screen tiles & HBM3 `vis_px` reads without any pixel divergence.

### 3. SPIR-V Specialization-Constant 3-Mode FS, Convex-Affine Fullscreen `DrawQuad` & Hopper SMEM Spill Elimination
- **3-Mode Zero-Recompile Specialization (`SM_FS_MODE_SPEC_ID = 1023u` in `src/spirv_lower.cpp` & `src/smrast_icd.cpp`)**:
  - Compiles each fragment shader once with `shaderc`, retaining `fs_comp_mod` for lazy zero-recompile `VkSpecializationInfo` pipeline creation:
    - **`SM_FS_MODE = 0`** (Non-Persistent Tile/VisBuf FS — default for Direct2D, Nanite Multi-FS, indirect dispatches): dead-code-eliminates `ws_loop`, `barrier()`, `sm_ws_idx`, and quad paths.
    - **`SM_FS_MODE = 1`** (Lazy Persistent Work-Stealing FS): created on demand only for persistent Mega-Batch / multi-pass peel draws.
    - **`SM_FS_MODE = 2`** (Lazy Dedicated Fused-Quad FS): dead-code-eliminates `ws_loop`, `barrier()`, `sm_vis_px`, `sm_active_tiles`, `mat_filter_id`, `peel`, `depth_write`, and `occ_query`.
- **Hopper Register & Shared-Memory Optimization**:
  - Replaced `sm_u4(uvec4[2], i)` value-copied arrays with direct constant-indexed fields (`sm_fs.rt_*[i>>2].xyzw`), guarded `sm_gl_ClipDistance[8]`/`sm_gl_CullDistance[8]` to shaders that actually read them, added compile-time `depth_test_en` / `depth_write_en` / `depth_bounds_en` hints, and zero-initialized scalar/vector FS outputs prior to `sm_user_fs_main()` to break loop-carried PHI spills across `barrier()` — cutting `qfs` from `48 regs / 3,088 B smem` down to **`31–32 regs / 4 B smem` (100% Hopper occupancy, 2,048 threads/SM)**.
- **Precomputed-Edge Convex-Affine Fullscreen `DrawQuad` (`shaders/smrast_bin.comp` + `SM_FS_MODE = 2`)**:
  - Precomputes canonical edges + top-left masks once in 1-WG `smrast_bin.comp` (`tris[17..32]`), detects both 1-triangle and convex affine 2-triangle fullscreen quads (`TRIANGLE_LIST`/`STRIP`/`FAN` + `primitiveRestartEnable=VK_TRUE`, guarded against scissor/`flat`/`gl_PrimitiveID`) to take a straight-line zero-loop zero-`subgroupQuadBroadcast` path (`qhdr.y == 1u`), and supports read-only Early-Z quads (`!depthWrite && !fsWritesDepth && !stencilTest`) — slashing `120× 1080p` post-process DrawQuads **`4.02×`** (`~15.80 ms` → **`3.93 ms` / `32.8 µs/quad`**).

---

## Previous Milestone Highlights (`v1.4.0`)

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

Every feature bit advertised by `SMRast-VK v1.4.0` is strictly audited against actual implementation and regression tests (`bench/test_v12_features.cpp [0]`):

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

## Architecture & Design Overview (`v2.0`)

> Layered ICD/Dispatch/Profile overview: **[ARCHITECTURE.md](ARCHITECTURE.md)** · Deep-dive GPU timestamp profiling, shader lowering notes, and engineering post-mortems: **[docs/ARCHITECTURE_AND_NOTES.md](docs/ARCHITECTURE_AND_NOTES.md)** · Official CTS baseline: **[docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md)**.

### 1. System-Level Hybrid ICD Architecture
SMRast-VK intercepts **only** the missing fixed-function graphics/rasterizer/ROP stages, lowering all 5 graphics shader stages (`VS`/`TCS`/`TES`/`GS`/`FS`) into compute dispatches while passing native Compute Shaders (`AppCS`), 96 GB HBM3 DMA transfers, hardware TMU sampling over zero-copy linear-aliased render targets, sparse binding, and Timeline/Sync2 primitives straight through to backend `VK_QUEUE_COMPUTE_BIT` queues:

<p align="center">
  <img src="docs/figures/architecture_overview.png" alt="SMRast-VK System Architecture: Graphics-on-Compute Vulkan 1.3/1.4 Wrapper ICD" width="100%">
</p>

### 2. GPU-Driven Compute Rasterization & Adaptive 3-Tier Fast-Path Pipeline
Rather than forcing every draw through a monolithic software rasterizer, SMRast-VK dynamically routes draws across three specialized compute execution paths to match real-world AAA frame workloads (post-process quads, dense micro-triangle geometry, and multi-material deferred G-buffers/transparency):

<p align="center">
  <img src="docs/figures/compute_raster_pipeline.png" alt="GPU-Driven Compute Rasterization and Adaptive 3-Tier Fast-Path Pipeline" width="100%">
</p>

- **Fast Path A — 1-Dispatch Fused `VS+FS` Quads (`sm_lower_fused_vsfs_quad_spirv`)**: Fuses fullscreen post-processing and UI quads (`≤ 6` verts) into **one single compute dispatch** with zero `VS(1,1,1)` bubbles, zero intermediate barriers, and zero HBM3 `clip_verts`/`tris` traffic (`32.8 µs/quad`).
- **Fast Path B — CuRast Lock-Free Micro-Triangles (`bbox ≤ 128 px`)**: Rasterizes small triangles directly into the 64-bit Visibility Buffer inside `hopper_dpx_bin` via L1/L2 pre-reject + lock-free `atomicMin(depth << 32 | tri_id)`, bypassing tile binning and `Fine` entirely (`1.560 Gtris/s`).
- **Main Pipeline C — Tile-Binned 64-Material Nanite Deferred Multi-FS & Top-K Peeling**: Combines a 2 MB L2 Static Index-Scan Cache (`3–6×` fewer VS invocations), ultra-lean `1.8 KB SMEM · 8 CTAs/SM` `hopper_dpx_bin`, `8×4` sub-tile `hopper_dpx_fine` with register Top-K peeling (`discard;` & strict-order `BlendPeel`), and `M` concurrent barrier-free indirect FS dispatches.

### 3. Correctness-First Dual-Pipeline Dispatch & Portable Compute Backends
Every draw call is statically analyzed in `O(N)` over its SPIR-V IR and pipeline state before routing, and hardware capabilities are dynamically probed so the same binary accelerates Hopper `sm_90a` inline PTX 8.2 while falling back cleanly to portable Vulkan Compute on RTX, MI300X, RDNA, and generic GPUs:

<p align="center">
  <img src="docs/figures/dual_backend_and_dispatch.png" alt="Correctness-First Dual-Pipeline Dispatch and Cross-Vendor Compute Backends" width="100%">
</p>

---

## Live Empirical Benchmarks & Verification on NVIDIA H20

Tested live on **NVIDIA H20 (78 SMs, 96 GB HBM3 @ 4.0 TB/s, 128 GiB Full-ReBAR, Driver `535.161.08`)** running 100% on pure Compute Queue `qf[2]`:

<p align="center">
  <img src="docs/figures/benchmarks_and_cts.png" alt="NVIDIA H20 Pure-Compute Performance Progression and Khronos VK-GL-CTS 16,432/16,432 Baseline" width="100%">
</p>

### 1. Compute Rasterizer Throughput & Live Commercial AAA Performance (`v1.5 → v2.0`)

Measured on **NVIDIA H20** (`qf[2]` pure compute; quiet-window offscreen peaks & clean solo live gameplay) against **48-Core CPU Mesa Lavapipe (`llvmpipe`, LLVM 20.1.2 AVX2)**:

| Workload / Benchmark | 48-Core CPU Lavapipe | `v1.6.0` | `v1.8.0` / `v1.9.0` | `v2.0 Step 4` | **`SMRast-VK v2.0 (Step 5)`** | **Highlights** |
|---|---:|---:|---:|---:|---:|---|
| **Commercial AAA DX11 Open-World — Solo H20 Live Gameplay** (`1280×720`, **`~14,500` draws/f**, `135` RPs, `135` AppCS) | `<0.05 FPS` | `30.1–30.5 FPS` | `31.30 → 33.17 FPS` (`36.7` peak) | `55.10 FPS` avg (`57.33` peak) | **`58.41 FPS` avg (`58.85` steady / `61.51–67.7` peak)** | **`+76%` vs `v1.9`**, **`GR Active 94.22%`**, **`0.21 ms/f` bubbles**, `0.00%` VTG/Pixel |
| **Commercial UE4 Deferred PBR — 5-View Per-Pixel Diff vs Native RTX PRO 5000** (`1600×900`, default `VS_BDA=ON`) | — | — | — | — | **`48.8–57.3 dB`** static (`0.00–0.03% >16`), **`0 px`** 6-frame flicker | 301-building GIS city **`38.12 dB`** (`0.54% >16`, foliage wind only) |
| **Commercial AAA DX11 Locked-State Replay vs Native RTX PRO 5000** (`1280×720`) | — | — | — | — | **`MeanRGB 0.38–0.44 / 255`** (`Median 0.0`, `p99 5.0`) | `PTX=1` vs `PTX=0` **`MeanRGB 0.024 / 255`** |
| **Commercial AAA DX11 Engine — 3D 1M-Tri Deferred Scene** (`1280×720`) | 0.12 FPS (`8,400 ms`) | `84–108 FPS` | `84–108 FPS` | `84–108 FPS` | **`84–108 FPS`** | **`700×+`** vs CPU Lavapipe |
| **1M-Tri 1080p Cook-Torrance PBR** (`smrast_stress_bench`) | 9.7–10.4 FPS (`96–103 ms`) | `0.75 ms` (`1,336 FPS`) | `0.64 ms` (`1,567.6 FPS`) | `0.64 ms` (`1,567.6 FPS`) | **`0.64 ms`** (**`1,567.6 FPS`**, **`1.560 Gtris/s`**) | **`150×+`** vs 48-Core CPU Lavapipe |
| **Hopper TMA 64 MB Bulk Copy / 4-SM Cluster / 100-MegaBatch Shadow** (`test_hopper_cuda`) | — | — | `3,129 GB/s` / `8.60 µs` / `5.58 ms` | `1.04 ms` (`964.9 FPS`) | **`3,129 GB/s` / `8.60 µs` / `1.04 ms` (`964.9 FPS`)** | **`5.37×`** faster 100-MegaBatch shadow vs `v1.9` |
| **120× 1080p Fullscreen Strip(PrimRestart) `DrawQuad`** (`test_v15_features` 4A) | — | `3.93 ms` | `3.93 ms` | `3.93 ms` | **`3.93 ms`** (**`32.8 µs/quad`**) | **`4.02×` faster** via SpecConst `SM_FS_MODE=2/3` & Fused `VS+FS` |
| **16-Mat × 256-Draw 1080p Nanite Multi-FS** (`test_v14_features`) | — | `0.83 ms` | `0.80 ms` (`1,254 FPS`) | `0.80 ms` | **`0.80 ms`** (**`1,254.4 FPS`**) | `hopper_dpx_bin` + `hopper_dpx_fine_v17` (`BATCH=128`) |
| **1,000-Draw 1080p Direct & Indirect Mega-Batch** (`test_v07_features`) | — | `0.87–0.91 ms` | `0.87–0.91 ms` | `0.87–0.91 ms` | **`0.87–0.91 ms`** (**`1,153.1 FPS`** / **`1.15 Mdraws/s`**) | **`5.5×` faster than `v1.2.0`** |
| **512 Cross-Material × 16-Tex × 512-PC Mega-Batch** (`test_v13_features`) | — | `0.42–0.92 ms` | `0.42–0.92 ms` | `0.42–0.92 ms` | **`0.42–0.92 ms`** (**`1,087–2,380 FPS`**) | Single Bindless+BDA Indirect Mega-Batch |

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

#### B. Self-Hosted Regression, Audit-Hardening & Differential Suite (`scripts/run_conformance_suite.sh`: **`26 / 26` PASS**)
- **Differential Pixel-Exact Verification (`0` diff pixels, `max_channel_diff == 0`)**: `SMRAST_RASTER_PATH=reference` vs `auto` (Hopper PTX 8.2), `optimized`, `SMRAST_HOPPER_PTX=0` (Vulkan Compute), `Hopper-PTX vs Vulkan-Compute`, and `SMRAST_PROFILE=generic SMRAST_DISABLE_BINDLESS=1` (`bench/test_v14_correctness_and_portability`, `0/16,384` diff pixels, incl. fragment SSBO atomic side-effect helper-invocation guarding), plus `v1.6+v1.9` Reference vs Auto, Hopper-PTX vs Vulkan-Compute, and Reference vs No-FastPaths (`bench/test_v16_features`, `0/90,112` diff pixels) — verified `26/26` PASS under both `SMRAST_HOPPER_PTX=1 SMRAST_ASYNC_DAG=1` and `SMRAST_HOPPER_PTX=0`.
- **`bench/test_hopper_cuda`**: **`ALL HOPPER CUDA/PTX HARDWARE TESTS PASSED!`** — 4-SM Cluster + TMA + Cross-SM DSMEM (`76 CTAs / 19 Clusters`, `8.60 µs/launch`, exact sum `1560.00`), 64 MB TMA async bulk copy (`0.043 ms` / `3,129.3 GB/s`), and 100-MegaBatch 1080p Shadow/Z-Prepass (`5.58 ms` / `179.2 FPS`, hash `0x788c4a80`).
- **`bench/test_v16_features`**: **`ALL 5/5 SMRast-VK FEATURE TESTS PASSED!`** — `[1]` Zero-Bin Inline-Edge `SM_FS_MODE=3` small quads (`W*H <= 16384`, `flat`+`gl_PrimitiveID`, Olano-Greer `w<=0` clip, scissor, read-only Early-Z), `[2]` `eff_no_fs` + Direct L1/L2 Depth-Only (`64×64`, `5.4K` tris, `LESS` & `GREATER`) + Reverse-Order `painter_only` early-cull (`512` tris across `>4` Fine `BATCH=128` batches), `[3]` 1-Pass Inline Stencil-Only Mode 6 (Carmack's Reverse + non-commutative `stn_ow_last`) & Early-Stencil Tile Compaction, `[4]` Back-to-back `AppCS` + Cross-Pipeline Canonical VS Cache + `EQUAL` 16-ULP Hi-Z + `seen_sent` dynamic primitive-restart elimination + `BATCH=128` `8×4` sub-tile Nanite Multi-FS (`sp_discard` + `sp_blend`), and `[5]` **`v1.9` Coalesced Deferred Lighting** (20 overlapping multi-layer stencil-mark + blended-shade light volumes, exact color + stencil hashes across `Reference` / `Hopper-PTX` / `Vulkan-Compute`).
- **`bench/test_v15_features`**: **`ALL 3/3 + Bench 4A SMRast-VK v1.5.0 FEATURE TESTS PASSED!`** — `[1]` GPU-Driven Indexed VS Vertex Reuse (`u32`+`u16`+`u8`+instancing+`firstIndex`+`vertexOffset`+Indirect Mega-Batch+`TRIANGLE_STRIP` restart, bit-exact hash `0x534f8c28` vs `NO_IDX_REUSE`/`REFERENCE`/`DISABLE_BDA`), `[2]` Per-Layer Nanite Multi-FS Active-Tile Compaction (3-layer `discard;` + 4-layer `BlendPeel`, bit-exact `0x73d17dc5`), `[3]` SpecConst Dedicated Fused-Quad FS (`TRIANGLE_STRIP` w/ `primRestart` + `TRIANGLE_FAN` + read-only Early-Z + overlapping draw-order, bit-exact `0x178dbbc5`), and `[Bench 4A]` 120× 1080p Fullscreen Strip(PrimRestart) DrawQuads (**`3.93 ms` / `32.8 µs/quad`**).
- **`bench/test_v14_features`**: **`ALL 4/4 SMRast-VK v1.4.0 FEATURE TESTS PASSED!`** — `[1]` Heterogeneous Opaque Nanite Multi-FS (16 distinct FS pipelines × `vert_stride_vec4` 2/4/6 × `cullMode` NONE/BACK, `0/16` bad), `[2]` Alpha-Tested `discard;` Nanite Multi-FS (4-material Layered Color `discard;` + Opaque-First RP Reordering + Depth-Only Atomic `atomicMax` + Zero-Copy Linear-Aliased `D32_SFLOAT` → TMU SRV), `[3]` Strict-Order Multi-FS `BlendPeel` (6 interleaved blended FS pipelines incl. `discard;`), and `[4]` Persistent 12-Tri `null_fs_stencil` Volume + `STORAGE_BIT` Linear-Aliased RT + 16-Mat × 256-Draw 1080p Nanite Multi-FS Throughput (**`0.83 ms` / `1,209.7 FPS`**).
- **`bench/test_v13_features`**: **`ALL 4/4 SMRast-VK v1.3.0 FEATURE TESTS PASSED!`** — Per-Triangle 2×2 Quad Derivatives & 5-Layer Peel, Cross-Material Bindless+BDA Mega-Batching, GPU-Driven IndirectCount Persistent Work-Stealing, and Dedicated-Memory Linear-Aliased Transient G-Buffer.
- **`bench/test_v12_features`**: **`ALL 12 v1.2.0 FEATURE GROUPS PASSED 100%!`** — Feature Truthfulness Audit, Compute GS, 3-Layer Depth-Peeling `discard;`, LogicOp, Depth Bounds, Non-Solid PolygonMode, Provoking Vertex, Clip/Cull Distances, Late-Z `gl_FragDepth`, GPU OcclusionQuery + Conditional Rendering, Secondary CBs / Multi-Subpass / Multiview, and Compute Tessellation (`TCS`+`TES`).
- **`bench/test_v11_features` .. `bench/test_v04_features` / `bench/test_vk13_game_features` / `bench/smrast_stress_bench`**: **ALL PASS (`rc=0`, `0` Xids; 1080p 1M-Tri PBR `0.75 ms` / `1,336.1 FPS` / `1.330 Gtris/s` on H20)**.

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
#   SMRAST_HOPPER_PTX=0 (disable native Hopper sm_90a PTX 8.2 backend, force portable Vulkan Compute)
#   SMRAST_GPU_INDEX=0 (pin a single physical device on multi-GPU hosts)
#   SMRAST_ASYNC_DAG=1 (opt-in 8-queue qf[2] per-lane timeline-semaphore Async Compute DAG)
#   SMRAST_NO_VS_BDA=1 | SMRAST_NO_LIGHT_COALESCE=1 | SMRAST_HOPPER_FIP_1CTA_MAX=64
#   SMRAST_DISABLE_BINDLESS=1 | SMRAST_DEBUG_CAPS=1 | SMRAST_DEBUG_DISPATCH=1
#   SMRAST_XRAY=1 (1-frame uncapped GPU timestamp profiler via: touch /tmp/smrast_xray.trigger)

# 1. Run full 26/26 regression, audit-hardening + differential suite + 1M-tri stress benchmark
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
