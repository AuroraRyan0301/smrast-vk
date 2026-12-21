# SMRast-VK

**SMRast-VK** (`v5.0.0`) is a Vulkan 1.3 (+ emulated Vulkan 1.4 `maintenance5`/`maintenance6`) wrapper ICD (`libvulkan_smrast.so`) that executes graphics pipelines (`VS`, `TCS`, `TES`, `GS`, `Task`/`Mesh`, `FS`, clipping, rasterization, depth/stencil, and ROP blending) on standard `VK_QUEUE_COMPUTE_BIT` queues, while passing application compute dispatches, texture sampling, transfers, and synchronization through to the underlying Vulkan driver. It also ships pure-compute software ray tracing (`src/smrast_rt.cpp`) and an ICD-agnostic, lossless multi-queue capture, offline replay, and GBuffer / Asset-MRT export stack (`.smcl`).

- **Architecture**: [ARCHITECTURE.md](ARCHITECTURE.md)
- **Conformance Dashboard** (`16,433/16,433` 100.0%): [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md)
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

### 1. Performance Summary

Measured at `1920×1080` with warm shader/pipeline caches and default portable Vulkan Compute (`PTX=0`, unless noted). Hardware ICD figures reflect native pass-through replay/export throughput; Software ICD figures reflect pure-compute rasterization (`libvulkan_smrast.so`).

| Workload | Backend | GPU Tier | Replay Throughput | Full Export (RGB + GBuffer / ID) | Peak VRAM |
| --- | :---: | --- | ---: | ---: | ---: |
| Synthetic 1M-Tri PBR (1080p) | SW (PTX) | Compute-Only Datacenter GPU | `~1,560 FPS` (`0.64 ms/f`) | — | — |
| Synthetic 1,000-Draw Batch (1080p) | SW (PTX) | Compute-Only Datacenter GPU | `~1,150 FPS` (`0.87 ms/f`) | — | — |
| DX11 Deferred Scene A (1080p) | HW | High-End Workstation GPU | `~235–510 FPS` | `~500 FPS` med | `~1.6 GiB` |
| DX11 Deferred Scene B (1080p) | HW | High-End Workstation GPU | `~190–305 FPS` | `~100–265 FPS` med | `~1.1–1.4 GiB` |
| DX11 Deferred Scene B (1080p) | HW | Entry Workstation GPU | `~26–45 FPS` | `~32–45 FPS` med | `~1.0–1.2 GiB` |
| DX11 Deferred Scene B (1080p) | SW | High-End Workstation GPU | `~54–71 FPS` | `~71 FPS` med | `~10.7 GiB` |
| DX11 Deferred Scene B (1080p) | SW | Compute-Only Datacenter GPU | `~36–45 FPS` | `~45–51 FPS` med | `~15.2 GiB` |
| Heavy DX12 Deferred Scene (1080p) | HW | High-End Workstation GPU | `~30–40 FPS` | `~28–39 FPS` med | `~5.0–5.2 GiB` |

### 2. Verification Gates (CPU CI & Real GPU)

- **GitHub Actions CI (`.github/workflows/ci.yml`, CPU-only `ubuntu-24.04`)**:
  - Unit tests across `make test-unit` (with `spirv-val`), `make test-unit-asan` (ASan + UBSan), `make test-unit-tsan` (TSan), and `make test-unit-noknobs` (production build without internal knobs).
  - `make fuzz-smoke` (7,500-mutation ASan + UBSan fuzzing on SMCL / SMAS02 / SPIR-V) and `make test-fault-injection` (Category-5 fault injection, ASan + UBSan).
  - `python3 -m unittest tests/test_quality_report.py`, `python3 scripts/gen_vk_format_table.py --check`, and `make test-env-manifest` (`scripts/check_env_manifest.py`, zero dead switches).
  - Full build verification via `make -j$(nproc) all`.
- **Real-GPU Regression Suites**:
  - `make test-hw-vs-sw-conformance`, `make test-spirv-exec-diff`, `./build/test_lossless_diff`, `make test-dirty-backends`, `make test-perf`, `make test-replay-export`, `make test-smcl-contract` (frozen SMCL v4 contract trace), `make test-vvl` (`VK_LAYER_KHRONOS_validation`), and `bash scripts/run_conformance_suite.sh`.
- **Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2`, pure-compute SW ICD `PTX=0`)**: **`16,433 / 16,433` passing (`100.00%`)** across all 36 core modules (`9` spec/driver `NotSupported`, `0` failures, `0` crashes). See [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md).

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

make test-unit          # GPU-free unit tests (doctest + spirv-val)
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
