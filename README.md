# SMRast-VK

**SMRast-VK** (`v5.0.0`) is a Vulkan 1.3 (+ emulated Vulkan 1.4 `maintenance5`/`maintenance6`) wrapper ICD (`libvulkan_smrast.so`) that executes graphics pipelines (`VS`, `TCS`, `TES`, `GS`, `Task`/`Mesh`, `FS`, clipping, rasterization, depth/stencil, and ROP blending) on standard `VK_QUEUE_COMPUTE_BIT` queues, while passing application compute dispatches, texture sampling, transfers, and synchronization through to the underlying Vulkan driver. It also ships pure-compute software ray tracing (`src/smrast_rt.cpp`) and an ICD-agnostic, lossless multi-queue capture, offline replay, and GBuffer / Asset-MRT export stack (`.smcl`).

- **Architecture**: [ARCHITECTURE.md](ARCHITECTURE.md)
- **Conformance Dashboard** (`v5.x` `c7a6418` baseline, `16,433/16,433` 100.0%): [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md)
- **CallLog & Replay Notes** (`v3.0`–`v4.1` historical + `v5.0.0` note): [docs/SMCALLLOG_DX12_NOTES.md](docs/SMCALLLOG_DX12_NOTES.md)
- **SPIRV-Tools Direct IR RFC & Cross-Vendor Audit** (`AMD / Intel` + `VK_EXT_descriptor_buffer`): [docs/SPIRV_IR_LOWERING_AND_CROSS_VENDOR.md](docs/SPIRV_IR_LOWERING_AND_CROSS_VENDOR.md)
- **Changelog & Roadmap**: [CHANGELOG.md](CHANGELOG.md) · [ROADMAP.md](ROADMAP.md)
- **Contributing & CI**: [CONTRIBUTING.md](CONTRIBUTING.md)

<p align="center">
  <img src="docs/figures/teaser.jpg" alt="SMRast-VK rendering on pure-compute datacenter GPUs" width="100%">
</p>

---

## Architecture Overview

1. **Compute-Only Wrapper ICD & Modular SPIR-V Lowering**: Intercepts graphics pipelines (`src/smrast_icd.cpp` + 29 cohesive units under `src/icd/`) and lowers shaders (`src/spirv_lower.cpp` + `src/spirv/`, `SPIRV-Cross` + `libshaderc` + `spirv-opt`, lexer-based `glsl_rewriter` with zero `std::regex`, optional `SMRAST_VALIDATE_SPIRV=1`) into Vulkan compute pipelines. App compute dispatches, TMU texture sampling, DMA transfers, and timeline semaphores execute natively on the host driver.
2. **Adaptive Compute Rasterization & HW Parity**:
   - Full-screen quads (`<= 6` verts): single-dispatch fused `VS+FS` compute pass (`vsfs_quad_fused`).
   - Micro-triangles: direct 64-bit Visibility Buffer (`depth << 32 | tri_id`) via `atomicMin`.
   - General & multi-material geometry: specialized 16×16 tile binning (`smrast_bin`, `<= 124` VGPRs) with `WG.y` big-triangle striping, fine rasterization, 128-material deferred multi-FS visibility shading, sparse-tile overflow continuation for `discard` and alpha blending, and Mode 4 Tile-SRAM fused blending.
   - Tessellation, Mesh & ROP parity: 1:1 `CHWTessellator` with deterministic Vulkan patch order, `VK_EXT_mesh_shader` (`Task` + `Mesh` → `gs_vert_buf`), D24/D16 UNORM depth quantization, `NoPerspective` IPA RTZ, UNORM8 int8 CROP blend, FP16 2×2 linear box blit matching NVIDIA HW, 256 B per-draw FS push constants, and HelperLane guards for SSBO/BDA/nested atomic side effects.
3. **Dynamic Multi-Slot Wave Engine & ABI-Bucketed Cache**: Up to `SM_MAX_RASTER_SLOTS = 28` `SmRasterSlot` entries with VRAM-tiered auxiliary slot sizing, lazy `gs_vert_buf` growth, `MonotonicRing` + `RingRetirementTracker`, and `BarrierTracker`. Shader and pipeline caches use SHA-256 compiler-ABI-bucketed persistent paths (`SMRAST_SHADER_CACHE_DIR` → `$XDG_CACHE_HOME/smrast` → `$HOME/.cache/smrast` → `/tmp/smrast_cache`) with `flock` + `vkMergePipelineCaches` atomic merges, 2 GiB replay parity, `HostQuota`-scaled background compilation, and `--warmup-cache-only`.
4. **Portable Compute Default & Cross-GPU Probing**: Standard Vulkan 1.3 Compute is **enabled by default on all GPUs**. Optional NVIDIA Hopper `sm_90a` PTX 8.2 acceleration (`VK_NVX_binary_import`, `src/smrast_hopper_*.cpp`) is **opt-in via `SMRAST_HOPPER_PTX=1`** (with lazy init, parallel module creation, and CUBIN disk caching). Unified `HostQuota` (cgroup-aware), `vk_caps_probe`, UUID-matched `libcuda` CC detection, and `microprobe_v3` (`uvec4` compute-shader VRAM bandwidth probe) drive `SmBackendProfile` across GPUs.
5. **Software Ray Tracing**: Compute-based `VK_KHR_deferred_host_operations`, `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline`, and `VK_KHR_ray_tracing_maintenance1` (`src/smrast_rt.cpp`) with 64-entry TLAS/BLAS stacks and strict `MonotonicRing` overflow checks.
6. **Lossless Capture, Offline Replay & Farm Tooling**: Explicit Vulkan capture layer (`libVkLayer_SMRAST_calllog.so`) recording multi-queue `.smcl v4.3` traces (with `UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN`, touched-range, and write-watch dirty tracking, `SMRAST_REQUIRE_UFFD=1`, GOP32 `zstd --long`, and zero-Xvfb Headless WSI); standalone `build/smrast_replay` (`tools/smrast_replay.cpp` + `src/replay/`) with decoupled `q_readback`/`tap_rb_sem` GBuffer, Pre-UI, Instance-ID, and OpenEXR ZIPS Asset-MRT export (`SMAS02` zero-network mmap indexer); and `tools/smrast_farm_scheduler.py` (SQLite WAL lease scheduler with shared `--warmup-cache-only` and VRAM auto-cap).

<p align="center">
  <img src="docs/figures/architecture_overview.png" alt="SMRast-VK v5.x System Architecture (generated by scripts/generate_figures.py)" width="100%">
</p>

---

## Reproducible Benchmarks & Verification

### 1. Keyed 4-GPU Replay & Export Baselines (`v5.0.0` / `bench/baselines.json`, commit `731cf51`)

Recorded with `SMRAST_MQ_SYNC_FRAME=0`, `q_readback`/`tap_rb_sem` + `tap_dev_scratch[2]`, **default `PTX=0`**, and warm caches (`wuwa_gid`/`wuwa_sw_gid` warmed with `--dump-from 180`). Compare only against identical `(device_uuid, driver_version)` entries via `tools/smrast_perf_bench.py`.

> **Scope note**: `bench_range` entries are short warmed regression windows (11–26 frames), not full-game open-world averages. `RTX 6000D` and `RTX A400` entries were collected on a shared loaded host (`--workers 4/8` and `4`); `RTX PRO 5000` and `H20` used `--workers 16`. `H20` is compute-only (`535.161.08`, SW ICD, `max_cbs=32`, `ded_rb_q=0`).

| GPU (Driver) | ICD | Profile | Trace (`bench_range`) | Median ms (FPS) | Avg ms (FPS) | Full-Export Med ms (FPS) | Peak VRAM |
| --- | :---: | --- | --- | ---: | ---: | ---: | ---: |
| RTX PRO 5000 72GB (`595.99.02`) | HW | `acu_pure` | `acu_paris_1080p_tour` (`180-205`) | `1.96` (`511.4`) | `4.24` (`235.8`) | `1.97` (`507.1`) | `1.56 GiB` |
| RTX PRO 5000 72GB (`595.99.02`) | HW | `wuwa_pure` | `wuwa_solaris_world_tour` (`180-205`) | `3.56` (`281.2`) | `5.16` (`193.6`) | `3.79` (`263.9`) | `1.12 GiB` |
| RTX PRO 5000 72GB (`595.99.02`) | HW | `wuwa_gid` | `wuwa_solaris_world_tour` (`195-205`) | `3.44` (`290.3`) | `6.18` (`161.9`) | `4.25` (`235.5`) | `1.39 GiB` |
| RTX PRO 5000 72GB (`595.99.02`) | SW | `wuwa_sw_pure` | `wuwa_solaris_world_tour` (`180-205`) | `14.14` (`70.7`) | `18.58` (`53.8`) | `14.17` (`70.6`) | `10.68 GiB` |
| RTX PRO 5000 72GB (`595.99.02`) | HW | `acs_gid` | `acs_kyoto_v41_uffd_120_trimmed` (`1660-1685`) | `32.63` (`30.6`) | `33.21` (`30.1`) | `33.25` (`30.1`) | `5.20 GiB` |
| RTX PRO 5000 72GB (`595.99.02`) | HW | `acs_am_exr` | `acs_kyoto_v41_uffd_120_trimmed` (`1660-1685`) | `24.87` (`40.2`) | `25.75` (`38.8`) | `25.45` (`39.3`) | `5.01 GiB` |
| RTX 6000D (`595.91.07`) | HW | `wuwa_pure` | `wuwa_solaris_world_tour` (`180-205`) | `3.27` (`306.0`) | `5.52` (`181.1`) | `3.27` (`306.0`) | `1.03 GiB` |
| RTX 6000D (`595.91.07`) | HW | `wuwa_gid` | `wuwa_solaris_world_tour` (`195-205`) | `2.08` (`480.3`) | `3.93` (`254.3`) | `10.02` (`99.8`) | `1.31 GiB` |
| RTX 6000D (`595.91.07`) | HW | `acs_gid` | `acs_kyoto_v41_uffd_120_trimmed` (`1660-1685`) | `30.40` (`32.9`) | `32.66` (`30.6`) | `36.09` (`27.7`) | `5.11 GiB` |
| RTX A400 (`595.91.07`, Gen4×8) | HW | `wuwa_pure` | `wuwa_solaris_world_tour` (`180-205`) | `22.36` (`44.7`) | `26.20` (`38.2`) | `22.36` (`44.7`) | `1.01 GiB` |
| RTX A400 (`595.91.07`, Gen4×8) | HW | `wuwa_gid` | `wuwa_solaris_world_tour` (`195-205`) | `31.46` (`31.8`) | `38.00` (`26.3`) | `31.54` (`31.7`) | `1.16 GiB` |
| NVIDIA H20 (`535.161.08`, 78 SMs) | SW | `wuwa_sw_pure` | `wuwa_solaris_world_tour` (`180-205`) | `22.37` (`44.7`) | `27.59` (`36.2`) | `22.37` (`44.7`) | `15.15 GiB` |
| NVIDIA H20 (`535.161.08`, 78 SMs) | SW | `wuwa_sw_gid` | `wuwa_solaris_world_tour` (`195-205`) | `18.51` (`54.0`) | `31.55` (`31.7`) | `19.66` (`50.9`) | `15.44 GiB` |

### 2. Verification Gates (CPU CI & Real GPU)

- **GitHub Actions CI (`.github/workflows/ci.yml`, CPU-only `ubuntu-24.04`)**:
  - `56` doctest `TEST_CASE`s across `make test-unit` (with `spirv-val`), `make test-unit-asan` (ASan + UBSan), `make test-unit-tsan` (TSan), and `make test-unit-noknobs` (production build without internal knobs).
  - `make fuzz-smoke` (7,500-mutation ASan + UBSan fuzzing on SMCL / SMAS02 / SPIR-V) and `make test-fault-injection` (Category-5 fault injection, ASan + UBSan).
  - `python3 -m unittest tests/test_quality_report.py`, `python3 scripts/gen_vk_format_table.py --check`, and `make test-env-manifest` (`scripts/check_env_manifest.py`, 264 registered `SMRAST_*` variables, zero dead switches).
  - Full build verification via `make -j$(nproc) all`.
- **Real-GPU Regression Suites (run locally or via trusted-`main` `scripts/run_gpu_nightly.sh`)**:
  - `make test-hw-vs-sw-conformance`, `make test-spirv-exec-diff`, `./build/test_lossless_diff` (`6/6`), `make test-dirty-backends`, `make test-perf`, `make test-replay-export`, `make test-replay-export-games`, `make test-smcl-contract` (frozen SMCL v4 contract trace), `make test-vvl` (`VK_LAYER_KHRONOS_validation`), and `bash scripts/run_conformance_suite.sh`.
- **Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2`, `v5.x` `c7a6418`, 2026-12-21, NVIDIA RTX A400 R595.91.07, pure-compute SW ICD `PTX=0`)**: **`16,433 / 16,433` passing (`100.00%`)** across all 36 core modules (`9` spec/driver `NotSupported`, `0` failures, `0` crashes, `304.0s`). See [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md).
- **Historical Synthetic Baselines (`v2.0.0`, NVIDIA H20 `qf[2]`, with Hopper PTX)**:
  - **Synthetic (`v2.0.0`, H20 `qf[2]`, with Hopper PTX)**: 1M-tri 1080p PBR `0.64 ms/f` (`1,568 FPS`), 16-mat × 256-draw `0.80 ms/f` (`1,254 FPS`), 1,000-draw batch `0.87 ms/f` (`1,153 FPS`), 100-batch shadow prepass `1.04 ms/f` (`965 FPS`), 120× 1080p quads `3.93 ms`, *AC Unity* `1280×720` `58.4 FPS` avg (1,500 frames).

| 1080p 1M-Tri PBR | DirectX 12 (`vkd3d-proton`) | DirectX 11 Deferred MRT (`DXVK`) | Khronos `DamagedHelmet` |
|---|---|---|---|
| ![1M-Tri PBR](screenshots/pbr_1m_h20.png) | ![DX12 vkd3d-proton](screenshots/dx12_vkd3d_h20.png) | ![DX11 Deferred MRT](screenshots/dx11_deferred_mrt_h20.png) | ![Khronos DamagedHelmet](screenshots/damaged_helmet_pbr.jpg) |

---

## Vulkan 1.3 (+ 1.4 / Extensions) Feature Support

| Category | Status | Notes |
| --- | --- | --- |
| Graphics Stages (`VS`, `TCS`, `TES`, `GS`, `Task`/`Mesh`, `FS`) | `VK_TRUE` | Dynamic `2..16` vec4 varying stride; `CHWTessellator`; `VK_EXT_mesh_shader` (`GL_EXT_mesh_shader` / `GL_NV_mesh_shader`) |
| Rasterization & Clipping | `VK_TRUE` | Guard-band clipping, `depthClamp`, depth bias, `Clip/CullDistance`, `VK_EXT/KHR_line_rasterization`, `VK_EXT_provoking_vertex`, `VK_EXT_transform_feedback`, `VK_KHR_fragment_shading_rate` |
| Depth, Stencil & Queries | `VK_TRUE` | Reversed-Z, Early-Z, Hi-Z, Late-Z `gl_FragDepth`, D24/D16 UNORM quantization, `depthBounds`, 8-bit stencil, `occlusionQueryPrecise`, HW timestamps, `VK_EXT_conditional_rendering` |
| Color Blending & Formats | `VK_TRUE` | 8 MRTs × 33 formats (incl. integer `colorWriteMask` & `u64image`/`i64image`), separate RGB/Alpha blend, `dualSrcBlend`, `logicOp`, UNORM8 int8 CROP parity, lossless overflow continuation |
| Render Pass, Compute & Sync | `VK_TRUE` | Dynamic Rendering (incl. 16K attachmentless), multi-subpass, secondary CBs, multiview, Timeline Semaphores, Sync2, Bindless, Push/Mutable Descriptors, `maintenance5/6`, 256 B FS push constants |
| Software Ray Tracing | `VK_TRUE` | `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_tracing_maintenance1`, `VK_KHR_deferred_host_operations` (pure compute) |
| Unsupported Features | `VK_FALSE` | `alphaToOne`, `pipelineStatisticsQuery` (unless enabled), `variableMultisampleRate`, `inheritedQueries`, `>4×` MSAA |

---

## Build & Run

### Dependencies (Ubuntu 24.04 / Debian)
```bash
sudo apt-get install -y \
  build-essential glslang-tools spirv-tools libspirv-cross-c-shared-dev \
  libshaderc-dev libvulkan-dev libzstd1 libxcb1-dev libxcb-shm0-dev \
  libx11-dev libxext-dev python3
```

### Build & Tests
```bash
make -j$(nproc) libs    # 6 layered static libs: libsmrast_{trace,sync,spirv,tap,capture,replay}.a
make -j$(nproc) icd     # Core Vulkan ICD (build/libvulkan_smrast.so + build/*.comp.spv)
make -j$(nproc) tools   # Calllog layer, vclock, smrast_replay, trace compiler/verify/graph, indexers
make -j$(nproc) all     # Full build: libs + icd + tools + self-hosted benchmarks/tests

make test-unit          # GPU-free unit tests (56 doctest TEST_CASEs + spirv-val)
make test-unit-asan     # ASan + UBSan
make test-unit-tsan     # TSan
make test-unit-noknobs  # Production no-internal-knobs build
make test-env-manifest  # Verify tests/smrast_env_manifest.txt & zero dead SMRAST_* switches
```

### Core Libraries, ICD & Optional Tooling Boundary
- **Layered Static Libraries (`make libs`)**: `libsmrast_{trace,sync,spirv,tap,capture,replay}.a` plus the versioned C ABI (`include/smrast/c_api.h`, `src/c_api.cpp`).
- **Core ICD (`make icd`)**: `build/libvulkan_smrast.so` + compiled compute shaders (`build/*.comp.spv`). Self-contained graphics-on-compute Vulkan 1.3 ICD.
- **Optional Tools (`make tools`)**: `build/libVkLayer_SMRAST_calllog.so` (+ JSON manifest), `build/libsmrast_vclock.so`, `build/smrast_replay`, `build/smrast_trace_compile`, `build/smrast_compile_verify`, `build/smrast_trace_graph`, `build/smrast_index_forge`, and `build/smrast_smas02_bench` (plus Python drivers `tools/smrast_farm_scheduler.py`, `tools/smrast_perf_bench.py`, `tools/smrast_quality_report.py`, and `tools/smrast_catalog_export.py`).

### Run Applications with SMRast-VK
```bash
export VK_ICD_FILENAMES="$PWD/smrast_icd.json"
export VK_DRIVER_FILES="$PWD/smrast_icd.json"

# Common runtime controls (full registry: tests/smrast_env_manifest.txt; SMRAST_DUMP_CONFIG=1 prints active values):
#   SMRAST_RASTER_PATH=auto|reference|optimized
#   SMRAST_PROFILE=auto|h20|h100|rtx|mi300x|rdna|intel|generic
#   SMRAST_HOPPER_PTX=1            # Opt-in Hopper sm_90a PTX backend (disabled by default)
#   SMRAST_SHADER_CACHE_DIR=/path  # Persistent SHA-256 ABI-bucketed cache root
#   SMRAST_STRICT_NO_DROP=1        # Fail closed on dropped draws / TCS lowering failure
#   SMRAST_REQUIRE_UFFD=1          # Fail closed if capture falls back from UFFD_WP to write-watch
#   SMRAST_GPU_INDEX=0             # Select physical device on multi-GPU hosts
#   SMRAST_DUMP_CONFIG=1           # Print parsed startup SmConfig

# Offline replay: warm shared cache, then export RGB + GBuffer
./build/smrast_replay /path/to/trace --warmup-cache-only --pcache /path/to/cache.bin
./build/smrast_replay /path/to/trace --render /path/to/out --tap-dir /path/to/out \
  --tap-gbuf auto --tap-no-preview --pcache /path/to/cache.bin

# Run GPU regressions / validation:
make test-hw-vs-sw-conformance
make test-vvl
bash scripts/run_conformance_suite.sh
```

---

## License

Released under the [MIT License](LICENSE).
