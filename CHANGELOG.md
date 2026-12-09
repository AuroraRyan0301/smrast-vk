# Changelog

Notable milestones and architectural changes in SMRast-VK.

## Unreleased (Architecture & Reliability Refactor)
- **Named Rasterizer Bitflags (`include/smrast_flags.h`)**: Replaced raw magic bitmasks (`fine_rflags & 8u`, `(fine_rflags >> 4u) & 7u`, `fine_dop_chk == 1|3|4|6`, etc.) with `constexpr` constants, `SmCompareOp` / `SmFinePeelMode` enums, inline predicates, and compile-time ABI `static_assert`s.
- **GPU Struct ABI Guards**: Added comprehensive `static_assert(sizeof/alignof/offsetof)` checks across all 12 CPU-GPU shared UBO/SSBO/BDA structs in `include/smrast_internal.h` and `include/smrast_rt.h`.
- **Unified Startup Configuration (`include/smrast_config.h`, `src/smrast_config.cpp`)**: Consolidated all `smrast_icd.cpp` environment variables into a single startup-parsed `SmConfig` struct with `SMRAST_DUMP_CONFIG=1` reporting and compile-time `SMRAST_ENABLE_INTERNAL_KNOBS` gating.
- **ICD Modularization & Pure Batch Planner**: Split `src/smrast_icd.cpp` into focused translation units (`smrast_descriptors.cpp`, `smrast_pipelines.cpp`, `smrast_batch_plan.cpp`, `smrast_batch.cpp`, `smrast_cmdbuf.cpp`) and hardened `VK_ERROR_*` propagation on allocation and pipeline compilation failures.
- **GPU-Free Unit Tests & Sanitizer CI**: Added `tests/test_unit.cpp` (vendored single-header `doctest`), `make test-unit`, `make test-unit-asan`, and an ASan/UBSan test job in `.github/workflows/ci.yml`.

## v4.1.1 (2026-12-09)
- **Linux 6.7+/7.0 Zero-Fault Dirty-Page Capture**: Auto-probed `UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN` over `ANON_MMAP` shadow buffers for non-cached `HOST_VISIBLE` upload heaps, with automatic fallback to `mprotect` write-watch on older kernels.
- **3-Thread Parallel Zstd Pool (`w=1+3`)**: Added asynchronous background pool chunk compression for `libVkLayer_SMRAST_calllog.so`.
- **True `1.000×` Virtual Clock Pacing**: Restored `SMRAST_VCLOCK_TSC=1` default in `libsmrast_vclock.so` to prevent inline `RDTSC` fast-forwarding in DX12 games.

## v4.1 (2026-12-09)
- **Native Multi-Queue `.smcl v4.1` Capture & Replay**: Added `SMCL_OP_CREATE_SEMAPHORE`, `SMCL_OP_HOST_SIGNAL_SEM`, `SMCL_OP_SUBMIT_MQ`, and `SMCL_OP_BIND_SPARSE_MQ` with 4 hardware queues on replay, deadlock-free bidirectional Timeline Semaphore WAR synchronization, and immediate pre-MQ zero-fill.
- **Zero-Stall Pipelined Replay**: Achieved `35.24 FPS` avg (`37.68 FPS` median) native multi-queue replay on RTX PRO 5000 (`61.96 dB` mean L-R1 vs `62.16 dB` R1-R2 hardware noise floor).

## v2.0 (2026-12-08)
- **Pure-Compute AAA Graphics Baseline**: Reached `58.41 FPS` avg on *Assassin's Creed Unity* (`1280×720`, NVIDIA H20 `qf[2]`), `1,568 FPS` on 1M-triangle 1080p PBR, and `16,432 / 16,432` Khronos `VK-GL-CTS 1.3.9.2` core graphics & compute tests.
- **Lossless Overdraw & 0-ULP Depth Invariance**: Added sparse-tile overflow continuation for `discard` and heterogeneous blending, Mode 4 Tile-SRAM fused blending, and Markstein pure-FP32 reciprocal/division for 0-ULP Reverse-Z `VK_COMPARE_OP_EQUAL` invariance across PTX and portable Vulkan Compute.
- **Software Ray Tracing**: Added pure-compute `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, and `VK_KHR_ray_tracing_pipeline` (`src/smrast_rt.cpp`).
