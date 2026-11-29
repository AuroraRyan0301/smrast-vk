# SmRast-VK Roadmap

## Phase 1: Open-Source Foundation & Correctness Baseline (Completed)
- [x] MIT License, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, GitHub Actions CI
- [x] Dynamic GPU Capability Probing & Cross-Vendor Backend Profiles (`smrast_caps`)
- [x] SPIR-V IR Fragment Semantic Analysis & Correctness-First Dual-Pipeline Dispatch (`smrast_dispatch`)
- [x] Automated Regression + Differential Testing Suite (`scripts/run_conformance_suite.sh`, `24/24` PASS, `0` pixel diff across Reference / Hopper-PTX / Vulkan-Compute / Generic profiles)
- [x] Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2`) headless build & 36-module (`16,442`-case) Conformance Dashboard (`docs/CTS_DASHBOARD.md`: **`16,432 / 16,432` = `100.00%`** excl. `10` unavoidable spec/backend-driver NotSupported, `0` Failed, `0` Crashes, `0` solvable NS remaining, verified with native Hopper `sm_90a` PTX 8.2 active)
- [x] Closed all 36 core CTS modules to `100.0%` AND cleared all `235` solvable `NotSupported` cases: Depth (`1,780/1,780`), Stencil (`12,288/12,288`), Blend + Dual-Source (`298/298`), Vertex Input Single (`428/428`, incl. `*_SRGB` & `storageInputOutput16`/FP16), Indirect Draw (`358/358`), Dynamic Rendering (`15/15`), RenderPass Subpasses + Load/Store Op None (`136/136`, incl. `D16_UNORM_S8_UINT`), Primitives (`211/211`, full `VK_EXT/KHR_line_rasterization`) + Flatshading (`15/15`) + Provoking Vertex / XFB (`63/63`), User Clip/Cull + `TCS`/`TES`/`GS` (`256/256`), Geometry Basic (`16/16`), Compute Basic (`51/51`, incl. dedicated compute-only `qf[1]` + secondary CB dispatch), and GLSL Derivatives (`132/132`)

## Phase 2: Expanded CTS Coverage, Modular Compiler & Cross-Vendor Verification (In Progress)
- [x] Close all 8 previously partial-pass CTS subsystems (`292` failures → **`0` failures**, `36/36` modules at `100.0%`) and clear all `235` solvable `NotSupported` cases (`245` NS → **`10` unavoidable spec/HW NS**) in `docs/CTS_DASHBOARD.md`:
  - Subpass `subpassInput`/`subpassLoad` lowering, subpass resolve attachments, `LOAD_OP_NONE`/`STORE_OP_NONE`, `D16_UNORM_S8_UINT` format property remapping, and Vulkan depth-write gate (`depthWriteEnable && depthTestEnable`)
  - 8-bit (`1/256 px`) subpixel snapping, `gl_PointSize` up to `2048`, deterministic line/point painter's order, adjacency topologies (`LINE_*_ADJ`, `TRI_*_ADJ`), `provokingVertexLast` across lines/adjacency, `VK_EXT_transform_feedback` (`SpvExecutionModeXfb = 11` + primitive-order XFB scatter), and full `VK_EXT_line_rasterization` / `VK_KHR_line_rasterization` (Rectangular, Bresenham, Smooth AA, static/dynamic `vkCmdSetLineStippleEXT/KHR`, cumulative `LINE_STRIP` stipple + Single-Pass Top-3 peeling)
  - Dedicated compute-only virtual queue family `qf[1]` + secondary CB `vkCmdDispatch`/`vkCmdDispatchIndirect`/`vkCmdCopyBuffer` replay, `*_SRGB` vertex inputs, and `storageInputOutput16` (`float16_t` / `f16vec*`) stage I/O lowering
  - Unified packed 8-float `gl_ClipDistance`/`gl_CullDistance` across `VS`/`TCS`/`TES`/`GS`/`Bin`/`PrimBin`/`FS`, combined `TES + GS` ping-pong pipeline, GS `gl_PrimitiveID` + restart-aware `gl_PrimitiveIDIn`, and base-offset varying interpolation for `fwidth` precision
- [ ] Expand `VK-GL-CTS` coverage into `texture`, `spirv_assembly`, and `pipeline.monolithic.vertex_input.multiple_attributes.*`
- [ ] Separate shader compiler pass pipeline & persistent disk shader cache; evaluate SPIRV-Tools IR-level lowering passes
- [ ] Verify full conformance suite on NVIDIA RTX (consumer), NVIDIA H100, and AMD RDNA / MI300X (Wave64)

## Phase 3: Ecosystem, Mesh Shaders & Async Compute
- [x] GPU-driven indexed VS vertex reuse cache (`shaders/smrast_idx_scan.comp` + `smrast_bin_bda.comp.spv`), per-layer Nanite Multi-FS active-tile compaction, and SPIR-V Specialization-Constant 3-mode FS (`v1.5.0`)
- [x] Zero-Bubble execution & draw-call compression (`v1.6.0`): pipelined WSI Present, 3-bit barrier coalescer + `emit_compute_ready_barrier`, 1-pass inline Stencil-Only Mode 6 (`stn_ow_last` + Carmack) & Early-Stencil tile compaction, Direct L1/L2 Depth-Only (`eff_no_fs`), `SM_FS_MODE=3` inline-edge small quads, reverse-order `painter_only` early-cull, 1-warp-per-draw `IdxScan` + dynamic `seen_sent` prim-restart elimination, `BATCH=128` `8×4` sub-tile `Fine` (`s_mat_id`), canonical VS cache + `VsSort`, and indirect VS SM occupancy fix (pushing dense 14.5K-draw AAA open-world 720p gameplay past `30+ FPS` on solo H20)
- [x] Native NVIDIA Hopper `sm_90a` CUDA/PTX 8.2 compute backend via `VK_NVX_binary_import` (`v1.7.0`): 13 inline PTX 8.2 kernels using raw 64-bit Vulkan BDA, TMA async bulk copy (`3,129 GB/s` HBM3), 4-SM Cluster + Cross-SM DSMEM (`8.60 µs`), DPX `vmin2/vmax2` vectorized `hopper_fused_indprep_idxscan`, 1.8 KB SMEM `8 CTAs/SM` `hopper_dpx_bin` with 128-way parallel inline clipper, `hopper_dpx_fine` / `fine_v17` / `fine_sp` (`s_tkey` pre-edge early-Z) / `fine_bpeel`, 4-way `8×8` sub-tile painter fine, and Mode 6 stencil kernels (pushing solo live 14.5K-draw AAA 720p gameplay to **`34.6–35.5 FPS`** and 1080p 1M-tri PBR to **`0.69 ms / 1,454.8 FPS / 1.448 Gtris/s`** with `16,432/16,432` CTS `100.00%`)
- [ ] `VK_EXT_mesh_shader` and `VK_EXT_descriptor_buffer` compute lowering
- [ ] Async Compute Queue overlap across multi-queue compute families (`qf[2]` 8× queues)
- [ ] Headless rendering & synthetic data generation (RGB / Depth / Instance ID) reference examples, zero-copy DMA-BUF/NVENC streaming, and Capture/Replay diagnostic tooling
- [ ] Upstream collaboration & RFCs with the Mesa / Vulkan open-source community
