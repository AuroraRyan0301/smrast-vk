# Changelog

## [Unreleased] - feat/correctness-portability-architecture (v1.4.0-dev)
### Added
- **Dynamic GPU Capability Probing & Backend Profiles** (`include/smrast_caps.h`, `src/smrast_caps.cpp`): removes hardcoded H20 SM counts, queue family assumptions, and extension lists; dynamically detects wave size, 64-bit atomics, BDA, Descriptor Indexing, and vendor profiles (`nvidia-h20`, `nvidia-h100`, `nvidia-rtx`, `amd-mi300x`, `amd-rdna`, `generic`).
- **SPIR-V IR Semantic Analysis & Correctness-First Dual-Pipeline Dispatch** (`include/smrast_dispatch.h`, `src/smrast_dispatch.cpp`): analyzes fragment SPIR-V binaries for SSBO writes, image writes, atomics, interlocks, discard, and depth writes; automatically routes side-effect and complex-state draws to the ordered Reference Path while keeping provably safe draws on the Optimized Path.
- **Differential & Portability Verification** (`bench/test_v14_correctness_and_portability.cpp`, `scripts/run_conformance_suite.sh`): verifies fragment SSBO atomic side-effect fidelity and byte-exact parity between `reference`, `auto`, `optimized`, and `generic` (no-bindless) profiles.
- **Open-Source Infrastructure**: added `LICENSE` (MIT), `ARCHITECTURE.md`, `CONTRIBUTING.md`, `ROADMAP.md`, `CHANGELOG.md`, and `.github/workflows/ci.yml`.

## [1.3.0]
- Per-triangle quad derivatives, cross-material Bindless + BDA Mega-Batching, GPU-driven persistent work-stealing, and dedicated linear-aliased transient G-Buffers.

## [1.2.0]
- All-5-stage compute lowering (VS+TCS+TES+GS+FS), Vulkan 1.3 parity, and GPU depth-peeling uber-batcher.
