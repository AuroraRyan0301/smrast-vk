# SmRast-VK Roadmap

## Phase 1: Open-Source Foundation & Correctness Baseline (Completed)
- [x] MIT License, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, GitHub Actions CI
- [x] Dynamic GPU Capability Probing & Cross-Vendor Backend Profiles (`smrast_caps`)
- [x] SPIR-V IR Fragment Semantic Analysis & Correctness-First Dual-Pipeline Dispatch (`smrast_dispatch`)
- [x] Automated Regression + Differential Testing Suite (`scripts/run_conformance_suite.sh`, `16/16` PASS, `0` pixel diff vs Reference)
- [x] Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2`) headless build & 36-module (`16,442`-case) Conformance Dashboard (`docs/CTS_DASHBOARD.md`: **`16,197 / 16,197` = `100.00%`** excl. `245` NotSupported, `0` Failed, `0` Crashes)
- [x] Closed all 36 core CTS modules to `100.0%`: Depth (`1,780/1,780`), Stencil (`12,288/12,288`), Blend + Dual-Source (`298/298`), Vertex Input Single (`378/378`), Indirect Draw (`358/358`), Dynamic Rendering (`15/15`), RenderPass Subpasses + Load/Store Op None (`124/124`), Primitives + Flatshading + Provoking Vertex / XFB (`117/117`), User Clip/Cull + `TCS`/`TES`/`GS` (`256/256`), Geometry Basic (`16/16`), and GLSL Derivatives (`132/132`)

## Phase 2: Expanded CTS Coverage, Modular Compiler & Cross-Vendor Verification (In Progress)
- [x] Close all 8 previously partial-pass CTS subsystems in `docs/CTS_DASHBOARD.md` (`292` failures → **`0` failures**, `36/36` modules at `100.0%`):
  - Subpass `subpassInput`/`subpassLoad` lowering, subpass resolve attachments, `LOAD_OP_NONE`/`STORE_OP_NONE`, and Vulkan depth-write gate (`depthWriteEnable && depthTestEnable`)
  - 8-bit (`1/256 px`) subpixel snapping, `gl_PointSize` up to `2048`, deterministic line/point painter's order, adjacency topologies (`LINE_*_ADJ`, `TRI_*_ADJ`), `provokingVertexLast` across lines/adjacency, and `VK_EXT_transform_feedback` (`SpvExecutionModeXfb = 11` + primitive-order XFB scatter)
  - Unified packed 8-float `gl_ClipDistance`/`gl_CullDistance` across `VS`/`TCS`/`TES`/`GS`/`Bin`/`PrimBin`/`FS`, combined `TES + GS` ping-pong pipeline, GS `gl_PrimitiveID` + restart-aware `gl_PrimitiveIDIn`, and base-offset varying interpolation for `fwidth` precision
- [ ] Expand `VK-GL-CTS` coverage into `texture`, `spirv_assembly`, and `pipeline.monolithic.vertex_input.multiple_attributes.*`
- [ ] Separate shader compiler pass pipeline & persistent disk shader cache; evaluate SPIRV-Tools IR-level lowering passes
- [ ] Verify full conformance suite on NVIDIA RTX (consumer), NVIDIA H100, and AMD RDNA / MI300X (Wave64)

## Phase 3: Ecosystem, Mesh Shaders & Async Compute
- [ ] Vertex-reuse indexed shading cache (`VS` deduplication), `VK_EXT_mesh_shader`, and `VK_EXT_descriptor_buffer` compute lowering
- [ ] Async Compute Queue overlap across multi-queue compute families (`qf[2]` 8× queues)
- [ ] Headless rendering & synthetic data generation (RGB / Depth / Instance ID) reference examples, zero-copy DMA-BUF/NVENC streaming, and Capture/Replay diagnostic tooling
- [ ] Upstream collaboration & RFCs with the Mesa / Vulkan open-source community
