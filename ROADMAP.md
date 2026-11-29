# SmRast-VK Roadmap

## Phase 1: Open-Source Foundation & Correctness Baseline (Completed)
- [x] MIT License, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, GitHub Actions CI
- [x] Dynamic GPU Capability Probing & Cross-Vendor Backend Profiles (`smrast_caps`)
- [x] SPIR-V IR Fragment Semantic Analysis & Correctness-First Dual-Pipeline Dispatch (`smrast_dispatch`)
- [x] Automated Regression + Differential Testing Suite (`scripts/run_conformance_suite.sh`, `16/16` PASS, `0` pixel diff vs Reference)
- [x] Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2`) headless build & 36-module (`16,442`-case) Conformance Dashboard (`docs/CTS_DASHBOARD.md`: `15,905` Passed, `98.20%` excl. NotSupported, `0` Crashes)
- [x] Resolved Depth (`1,780/1,780`), Stencil (`12,288/12,288`), Blend + Dual-Source (`298/298`), Vertex Input Single (`378/378`), Indirect Draw (`358/358`), Dynamic Rendering (`15/15`), and BDA sub-16B UBO CTS failures

## Phase 2: Expanded CTS Closure, Modular Compiler & Cross-Vendor Verification (In Progress)
- [ ] Close remaining partial-pass CTS subsystems tracked in `docs/CTS_DASHBOARD.md`:
  - Subpass `input` attachments & `LOAD_OP_NONE`/`STORE_OP_NONE` resolve/aliasing edge cases
  - `rasterization.primitives.*` (wide/non-stipple edge coverage), `flatshading.*` subpixel slivers, `provoking_vertex.*` adjacency topologies
  - `clipping.user_defined.*` (`vert_tess` clip/cull propagation), `geometry.basic.primitive_id*`, and `fwidth` `vec4_highp` edge cases
- [ ] Expand `VK-GL-CTS` coverage into `texture`, `spirv_assembly`, and `pipeline.monolithic.vertex_input.multiple_attributes.*`
- [ ] Separate shader compiler pass pipeline & persistent disk shader cache; evaluate SPIRV-Tools IR-level lowering passes
- [ ] Verify full conformance suite on NVIDIA RTX (consumer), NVIDIA H100, and AMD RDNA / MI300X (Wave64)

## Phase 3: Ecosystem, Mesh Shaders & Async Compute
- [ ] Vertex-reuse indexed shading cache (`VS` deduplication), `VK_EXT_mesh_shader`, and `VK_EXT_descriptor_buffer` compute lowering
- [ ] Async Compute Queue overlap across multi-queue compute families (`qf[2]` 8× queues)
- [ ] Headless rendering & synthetic data generation (RGB / Depth / Instance ID) reference examples, zero-copy DMA-BUF/NVENC streaming, and Capture/Replay diagnostic tooling
- [ ] Upstream collaboration & RFCs with the Mesa / Vulkan open-source community
