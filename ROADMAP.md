# SmRast-VK Roadmap

## Phase 1: Open-Source Foundation & Correctness Baseline (In Progress)
- [x] MIT License, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, GitHub Actions CI
- [x] Dynamic GPU Capability Probing & Cross-Vendor Backend Profiles (`smrast_caps`)
- [x] SPIR-V IR Fragment Semantic Analysis & Correctness-First Dual-Pipeline Dispatch (`smrast_dispatch`)
- [x] Automated Regression + Differential Testing Suite (`scripts/run_conformance_suite.sh`)
- [x] Khronos `VK-GL-CTS` baseline integration (`scripts/setup_vk_cts.sh`, `scripts/run_vk_cts.sh`) & public Conformance Dashboard (`docs/CTS_DASHBOARD.md`)
- [ ] Expand `VK-GL-CTS` coverage across full `renderpass`, `texture`, `spirv_assembly`, and resolve remaining Stencil D24S8 known failures

## Phase 2: Modular Compiler & Cross-Vendor Verification
- [ ] Separate shader compiler pass pipeline & persistent disk shader cache
- [ ] Evaluate SPIRV-Tools IR-level lowering passes to reduce GLSL string transformations
- [ ] Verify full conformance suite on NVIDIA RTX (consumer), NVIDIA H100, and AMD RDNA / MI300X

## Phase 3: Ecosystem & Downstream Workloads
- [ ] Headless rendering & synthetic data generation (RGB / Depth / Instance ID) reference examples
- [ ] Capture / Replay diagnostic tooling for bug reports
- [ ] Upstream collaboration & RFCs with the Mesa / Vulkan open-source community
