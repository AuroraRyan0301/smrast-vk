# SMRast-VK Roadmap

## Completed Foundation (Current `main`)
- [x] **Full Vulkan 1.3 (+ Emulated 1.4) Pure-Compute Graphics ICD**: All 5 shader stages (`VS`, `TCS`, `TES`, `GS`, `FS`), dynamic capability probing & cross-vendor profiles (`smrast_caps`), correctness-first SPIR-V semantic dispatch (`smrast_dispatch`), and portable Vulkan 1.3 Compute + optional Hopper `sm_90a` PTX 8.2 backend (`VK_NVX_binary_import`).
- [x] **Multi-Slot Wave Engine & 60 FPS AAA Rasterization**: 20-slot `SmRasterSlot` ring with `viewport ∩ scissor` and byte-range conflict tracking (`94.22% GR Active`, `0.21 ms/f` bubbles), 1-dispatch fused `VS+FS` quads, lock-free `CuRast` micro-triangles, 128-material Nanite Visibility Buffer, GPU-driven BDA index-reuse cache, and `SmFastIndCache` (`93.3%` hit rate) — driving live *Assassin's Creed Unity* (`1280×720`, ~14,500 draws/f) to **`58.4–67.9 FPS`** purely on compute SMs and 1M-tri 1080p PBR to **`1,568 FPS` (`0.64 ms/f`)**.
- [x] **Stutter-Free Shader Compilation**: Persistent on-disk native `VkPipelineCache` + 4-thread background async shader pre-compiler (`0` frozen seconds, `≤ 50 ms` max frame hold in live gameplay).
- [x] **Lossless Transparency & Overdraw**: Sparse-tile overflow continuation for `sp_discard` & heterogeneous `NaniteBlend`, **Mode 4 Tile-SRAM Fused Raster + Inline FS** (256-thread SMEM Bitonic sort, exact `2×2` quad `dFdx`/`dFdy`, UNORM register ROP quantization, `≤2048`-tri chunk splitting), and worst-case-bounded lossless deferred light batching (`bench/test_lossless_diff.cpp` `6/6` PASS vs native NVIDIA RTX PRO 5000 hardware Vulkan).
- [x] **0-ULP Cross-Path Depth Invariance & Conformance**: Pure-FP32 Markstein `sm_rcp_rn`/`sm_div_rn` + canonical `roundEven`/`precise fma` delivering `0 / 65,536` pixel diff (`max_err=0`, bit-identical hashes across Hopper PTX, GLSL `small_tri_coop`, Fused Quad, and native hardware Vulkan under strict Reverse-Z `VK_COMPARE_OP_EQUAL`), **`16,432 / 16,432` (`100.00%`)** across 36/36 official Khronos `VK-GL-CTS` core modules ([docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md)), and **`18 / 18`** self-hosted test binaries passing on both `PTX=1` and `PTX=0`.

---

## Next Up: Pure-Compute Software Ray Tracing
- [ ] **`VK_KHR_acceleration_structure` (GPU BVH Builder & Refitter)**: Pure-compute BLAS/TLAS construction (LBVH / PLOC / wide BVH) and dynamic geometry refitting over 64-bit BDA buffers with zero RT Core dependencies.
- [ ] **`VK_KHR_ray_query` (Inline Ray Tracing Lowering)**: SPIR-V lowering of `OpRayQueryInitializeKHR` / `OpRayQueryProceedKHR` / `OpRayQueryGetIntersection*` into SMEM-assisted warp-coherent compute BVH traversal inside fragment, vertex, and compute shaders.
- [ ] **`VK_KHR_ray_tracing_pipeline` & Shader Binding Tables (SBT)**: Compute lowering of `RGEN` / `RMISS` / `RCHIT` / `RAHIT` / `RINT` stages via wavefront ray sorting + indirect dispatch (`vkCmdTraceRaysKHR` / `vkCmdTraceRaysIndirectKHR`).
- [ ] **Hybrid Software Rasterization + Software Ray Tracing**: End-to-end validation on modern AAA RT shadows, RT reflections, RTGI, and Khronos `dEQP-VK.ray_query.*` / `dEQP-VK.ray_tracing_pipeline.*` CTS modules across any compute-only datacenter GPU.

---

## Upcoming Coverage, Ecosystem & Cross-Vendor Expansion
- [ ] Expand `VK-GL-CTS` coverage into `texture`, `spirv_assembly`, and `pipeline.monolithic.vertex_input.multiple_attributes.*`.
- [ ] `VK_EXT_mesh_shader` and `VK_EXT_descriptor_buffer` compute lowering.
- [ ] Evaluate SPIRV-Tools IR-level lowering passes and verify full conformance suite across NVIDIA H100 and AMD RDNA / MI300X (Wave64).
- [ ] Cross-pass Async Compute overlap (shadow cascades / independent `AppCS` over multi-queue compute families).
- [ ] Headless rendering & synthetic data generation (RGB / Depth / Instance ID) reference examples, zero-copy DMA-BUF/NVENC streaming, and Capture/Replay diagnostic tooling.
- [ ] Upstream collaboration & RFCs with the Mesa / Vulkan open-source community.
