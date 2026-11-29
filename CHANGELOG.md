# Changelog

## [1.4.0] - 2026-11-29
### Added — Correctness-First Architecture, Portability & Khronos VK-GL-CTS Verification
- **Dynamic GPU Capability Probing & Backend Profiles** (`include/smrast_caps.h`, `src/smrast_caps.cpp`): removes hardcoded H20 SM counts, queue family assumptions, and extension lists; dynamically detects wave size, 64-bit atomics, BDA, Descriptor Indexing, and vendor profiles (`nvidia-h20`, `nvidia-h100`, `nvidia-rtx`, `amd-mi300x`, `amd-rdna`, `generic`).
- **SPIR-V IR Semantic Analysis & Correctness-First Dual-Pipeline Dispatch** (`include/smrast_dispatch.h`, `src/smrast_dispatch.cpp`): inspects fragment SPIR-V binaries for SSBO/image writes, atomics, interlocks, `discard;`, and `gl_FragDepth` writes; routes side-effect and complex-state draws to the ordered Reference Path in `auto` mode while preserving full `v1.4.0` Nanite Multi-FS / Peeling / Mega-Batch acceleration on provably safe draws.
- **Official Khronos VK-GL-CTS Integration** (`scripts/setup_vk_cts.sh`, `scripts/run_vk_cts.sh`, `docs/CTS_DASHBOARD.md`): reproducible headless build & 36-module (`16,442`-case) Core Vulkan 1.3 Graphics & Compute suite plus `--quick` 16-module smoke suite (`vulkan-cts-1.3.9.2` / `deqp-vk`). H20 baseline: **`15,905 / 16,197` (`98.20%` excl. `245` NotSupported, `0` Crashes, `0` Xids)** across 36 modules (`28/36` at `100.0%`), and **`552 / 552` (`100.00%`)** on `--quick`.
- **Differential & Portability Conformance Suite** (`bench/test_v14_correctness_and_portability.cpp`, `scripts/run_conformance_suite.sh`): **`16 / 16` PASS**, verifying fragment SSBO atomic side-effect fidelity (helper invocation guarding) and byte-exact (`0/16384` diff pixels) parity across `reference`, `auto`, `optimized`, and `generic` (no-bindless) profiles.
- **Open-Source Governance & CI**: added `LICENSE` (MIT), `ARCHITECTURE.md`, `CONTRIBUTING.md`, `ROADMAP.md`, `CHANGELOG.md`, and `.github/workflows/ci.yml`.

### Added — Nanite Deferred Multi-FS, Single-Pass Peeling & Hopper H20 Performance (`v1.4.0`)
- **64-Material Heterogeneous Nanite Deferred Multi-FS** across Opaque, Depth-Only Atomic `discard;`, Layered Color `discard;`, and Strict-Order Multi-FS `BlendPeel` (`bench/test_v14_features.cpp`, `0.87 ms` / `1,143.6 FPS` @ 1080p).
- **Single-Pass Register Top-K Visibility Peeling (`peel_mode = 4/5`)** & Render-Pass Opaque-First / Discard-Second Reordering with Depth-Only Coalescing.
- **Full-ReBAR HBM3 Ring Placement**, **100% Pure-Compute Inline Reset (`0xFFFFFFF9u`/`0xFFFFFFFAu`) & Pure-Compute Draw-End Barriers**, **Zero-Copy Linear-Aliased `D32_SFLOAT` Shadow Depth & `STORAGE_BIT` Color RTs**, persistent work-stealing `null_fs_stencil`, and **CuRast L1/L2 Read-Before-Atomic Pre-Reject**.

### Fixed (Validated Directly Against Official Khronos VK-GL-CTS `vulkan-cts-1.3.9.2`)
- **Depth/Stencil Buffer-Image Exact Pack/Unpack & Sync** (`shaders/smrast_blit.comp`, `src/smrast_icd.cpp`): maps Depth/Stencil `aspectMask` to backend color storage and runs exact 1:1 compute pack/unpack for `S8_UINT` (1 B/px), `D16_UNORM` (2 B/px), and `D24_UNORM` (4 B/px) — raising all 4 Depth formats (`D16`/`D24S8`/`D32F`/`D32FS8`) to **`1,780 / 1,780` (`100.0%`)** and fixing 4-byte stride overflow in stencil readback.
- **Stencil-Before-Depth Ordering (`failOp != KEEP`)** (`src/smrast_icd.cpp`): routes pipelines with non-`KEEP` front/back stencil `failOp` through ordered stencil evaluation before Early-Z — raising full Stencil matrices (`S8_UINT`, `D24S8`, `D32FS8`) to **`12,288 / 12,288` (`100.0%`)**.
- **Complete Vulkan Vertex Attribute Formats, Matrix Columns & 64-Bit Inputs** (`src/spirv_lower.cpp`): added 3-component 8/16-bit, `USCALED`/`SSCALED`, `BGRA`/`ABGR`, `A2R10G10B10`/`A2B10G10R10`, `B10G11R11_UFLOAT`, `R64*` (`packDouble2x32`), and multi-column `mat*`/`dmat*` inputs — raising `vertex_input.single_attribute.*` from `41.8%` to **`378 / 378` (`100.0%`, 50 NotSupported)**.
- **Dynamic Rendering `RESUMING`/`SUSPENDING`, `LOAD_OP_NONE`/`STORE_OP_NONE` & Secondary CB Replay** (`include/smrast_internal.h`, `src/smrast_icd.cpp`): fixes null command buffer crashes and preserves suspended attachment state across `vkCmdBeginRendering`/`vkCmdEndRendering` — raising `dynamic_rendering.primary_cmd_buff.basic.*` from crash (`1/3`) to **`15 / 15` (`100.0%`)**.
- **BDA Sub-16-Byte Fixed-Struct UBO Bounds Check** (`src/smrast_icd.cpp`, `src/spirv_lower.cpp`): honors `sl.min_bytes` (`>= 4B`) instead of clamping to `16B` — raising `glsl.derivate.dfdx/dfdy.fbo_float.*` from `25%` to **`100.0%`** (`129/132` across all `fbo_float` derivative cases).
- **Helper Invocation Side-Effect Guarding** (`src/spirv_lower.cpp`): masks fragment SSBO/image/atomic side effects on 2×2 quad helper lanes per Vulkan spec.

## [1.3.0]
- Per-triangle quad derivatives, cross-material Bindless + BDA Mega-Batching, GPU-driven persistent work-stealing, and dedicated linear-aliased transient G-Buffers.

## [1.2.0]
- All-5-stage compute lowering (VS+TCS+TES+GS+FS), Vulkan 1.3 parity, and GPU depth-peeling uber-batcher.
