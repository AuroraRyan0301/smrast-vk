# SMRast-VK

**SMRast-VK** is a Vulkan 1.3 (+ emulated Vulkan 1.4 `maintenance5`/`maintenance6`) wrapper ICD (`libvulkan_smrast.so`) that executes graphics pipelines (`VS`, `TCS`, `TES`, `GS`, `FS`, clipping, rasterization, depth/stencil, and ROP blending) on standard `VK_QUEUE_COMPUTE_BIT` queues, while passing application compute dispatches, texture sampling, transfers, and synchronization through to the underlying Vulkan driver.

- **Architecture**: [ARCHITECTURE.md](ARCHITECTURE.md)
- **Conformance Dashboard**: [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md)
- **CallLog & Replay Notes**: [docs/SMCALLLOG_DX12_NOTES.md](docs/SMCALLLOG_DX12_NOTES.md)
- **Changelog & Roadmap**: [CHANGELOG.md](CHANGELOG.md) · [ROADMAP.md](ROADMAP.md)

<p align="center">
  <img src="docs/figures/teaser.jpg" alt="SMRast-VK rendering on pure-compute datacenter GPUs" width="100%">
</p>

---

## Architecture Overview

1. **Compute-Only Wrapper ICD**: Intercepts graphics pipelines and lowers shaders (`SPIRV-Cross` + `libshaderc` + `spirv-opt`) into Vulkan compute pipelines. App compute shaders (`vkCmdDispatch`), TMU texture sampling, DMA transfers, and timeline semaphores execute natively on the host driver.
2. **Adaptive Compute Rasterization**:
   - Full-screen quads (`<= 6` verts): single-dispatch fused `VS+FS` compute pass.
   - Micro-triangles: direct 64-bit Visibility Buffer (`depth << 32 | tri_id`) via `atomicMin`.
   - General & multi-material geometry: 16×16 tile binning, fine rasterization, 128-material deferred multi-FS visibility shading, sparse-tile overflow continuation for `discard` and alpha blending, and SMEM-sorted tile-fused blending.
3. **Multi-Slot Wave Scheduler & Async Pre-Compiler**: 20-slot `SmRasterSlot` ring with `viewport ∩ scissor` and buffer byte-range conflict tracking, paired with persistent `VkPipelineCache` and background shader pre-compilation.
4. **Portable Compute + Optional Hopper PTX**: Defaults to standard Vulkan 1.3 Compute (`SMRAST_HOPPER_PTX=0` forces portable mode on any GPU). On NVIDIA `sm_90a`, optional inline PTX (`VK_NVX_binary_import`) accelerates binning, fine rasterization, and bulk copies.
5. **Software Ray Tracing & CallLog Tooling**: Compute-based `VK_KHR_acceleration_structure` / `VK_KHR_ray_query` / `VK_KHR_ray_tracing_pipeline` (`src/smrast_rt.cpp`), plus lossless multi-queue Vulkan capture/replay (`libVkLayer_SMRAST_calllog.so`, `tools/smrast_replay.cpp`).

<p align="center">
  <img src="docs/figures/architecture_overview.png" alt="SMRast-VK Architecture" width="100%">
</p>

---

## Reproducible Benchmarks & Verification

### 1. Compute Rasterization (NVIDIA H20, 78 SMs, 96 GB HBM3, pure-compute `qf[2]`)

| Workload | Result | Command / Reference |
|---|---:|---|
| 1M-Triangle 1080p PBR (`smrast_stress_bench`) | `0.64 ms/frame` (`1,568 FPS`) | `./build/smrast_stress_bench --width 1920 --height 1080 --tris 1000000 --frames 25` |
| 16-Material × 256-Draw 1080p Multi-FS | `0.80 ms/frame` (`1,254 FPS`) | `./build/test_v14_features` |
| 1,000-Draw 1080p Direct & Indirect Batch | `0.87 ms/frame` (`1,153 FPS`) | `./build/test_v07_features` |
| 100-Batch 1080p Depth / Shadow Prepass | `1.04 ms/frame` (`965 FPS`) | `./build/test_hopper_cuda` |
| 120× 1080p Fullscreen Quads | `3.93 ms` (`32.8 µs/quad`) | `./build/test_v15_features` |
| *Assassin's Creed Unity* (DXVK 3.1.1, `1280×720`) | `58.4 FPS` avg (1,500 frames) | Solo H20 `qf[2]`; `MeanRGB = 0.38–0.44 / 255` vs RTX PRO 5000 HW Vulkan |

### 2. Conformance & Parity

- **Khronos `VK-GL-CTS` (`vulkan-cts-1.3.9.2`, developer baseline)**: `16,432 / 16,432` passing across 36 core graphics & compute modules (`10` spec/driver NotSupported, `0` failures). Details and reproduction commands in [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md).
- **Differential & Hardening Tests**: `bench/test_lossless_diff.cpp` (`6/6` overdraw & Reverse-Z `VK_COMPARE_OP_EQUAL` 0-ULP checks), `bench/test_audit_hardening.cpp`, and `bench/test_rt_sw.cpp`.
- **GPU-Free Unit Tests (CI)**: `make test-unit` (and `make test-unit-asan` with ASan + UBSan) exercises bitflag invariants, GPU struct ABI `static_assert`s, `SmConfig` parsing, and pure batch-planning decisions without requiring GPU hardware.

| 1080p 1M-Tri PBR | DirectX 12 (`vkd3d-proton`) | DirectX 11 Deferred MRT (`DXVK`) | Khronos `DamagedHelmet` |
|---|---|---|---|
| ![1M-Tri PBR](screenshots/pbr_1m_h20.png) | ![DX12 vkd3d-proton](screenshots/dx12_vkd3d_h20.png) | ![DX11 Deferred MRT](screenshots/dx11_deferred_mrt_h20.png) | ![Khronos DamagedHelmet](screenshots/damaged_helmet_pbr.jpg) |

---

## Vulkan 1.3 Feature Support

| Category | Status | Notes |
|---|---|---|
| Graphics Stages (`VS`, `TCS`, `TES`, `GS`, `FS`) | `VK_TRUE` | Dynamic `2..16` vec4 varying stride |
| Rasterization & Clipping | `VK_TRUE` | Guard-band clipping, `depthClamp`, depth bias, `Clip/CullDistance`, `VK_EXT/KHR_line_rasterization`, `VK_EXT_provoking_vertex`, `VK_EXT_transform_feedback` |
| Depth, Stencil & Queries | `VK_TRUE` | Reversed-Z, Early-Z, Hi-Z, Late-Z `gl_FragDepth`, `depthBounds`, 8-bit stencil, `occlusionQueryPrecise`, HW timestamps, `VK_EXT_conditional_rendering` |
| Color Blending & Formats | `VK_TRUE` | 8 MRTs × 33 formats, separate RGB/Alpha blend, `dualSrcBlend`, `logicOp`, lossless multi-layer `discard` & alpha-blend overflow |
| Render Pass, Compute & Sync | `VK_TRUE` | Dynamic Rendering, multi-subpass, secondary CBs, multiview, Timeline Semaphores, Sync2, Bindless, Push/Mutable Descriptors, `maintenance5/6` |
| Unsupported Features | `VK_FALSE` | `alphaToOne`, `pipelineStatisticsQuery` (unless enabled), `variableMultisampleRate`, `inheritedQueries`, `>4×` MSAA |

---

## Build & Run

### Dependencies (Ubuntu 24.04 / Debian)
```bash
sudo apt-get install -y \
  g++ glslang-tools spirv-tools libspirv-cross-c-shared-dev \
  libshaderc-dev libvulkan-dev libxcb1-dev libxcb-shm0-dev \
  libx11-dev libxext-dev python3
```

### Build & Unit Tests
```bash
make -j$(nproc) icd     # Core Vulkan ICD (build/libvulkan_smrast.so + build/*.comp.spv)
make -j$(nproc) tools   # Optional capture/replay/vclock tools (calllog layer, vclock, smrast_replay)
make -j$(nproc) all     # Full build: icd + tools + self-hosted benchmarks/tests
make test-unit          # GPU-free unit tests (doctest)
make test-unit-asan     # GPU-free unit tests with AddressSanitizer + UBSan
```

### Core ICD vs Optional Tooling Boundary
- **Core ICD (`make icd`)**: `build/libvulkan_smrast.so` + compiled compute shaders (`build/*.comp.spv`). Self-contained graphics-on-compute Vulkan 1.3 ICD with zero dependency on capture/replay or clock-virtualization libraries.
- **Optional Tools (`make tools`)**: Standalone utilities built separately for debugging and offline replay — `build/libVkLayer_SMRAST_calllog.so` (hardware/software-agnostic Vulkan call capture layer), `build/smrast_replay` (offline calllog replayer), and `build/libsmrast_vclock.so` (virtual clock/audio helper for deterministic offline recording).

### Run Applications with SMRast-VK
```bash
export VK_ICD_FILENAMES="$PWD/smrast_icd.json"
export VK_DRIVER_FILES="$PWD/smrast_icd.json"

# Common runtime controls (run with SMRAST_DUMP_CONFIG=1 to print active overrides):
#   SMRAST_RASTER_PATH=auto|reference|optimized
#   SMRAST_PROFILE=auto|h20|h100|rtx|mi300x|rdna|generic
#   SMRAST_HOPPER_PTX=0         # Force portable Vulkan 1.3 Compute
#   SMRAST_GPU_INDEX=0          # Select physical device on multi-GPU hosts
#   SMRAST_ASYNC_DAG=1          # Enable multi-lane timeline-semaphore Async DAG
#   SMRAST_DEBUG_CAPS=1 | SMRAST_DEBUG_DISPATCH=1 | SMRAST_DUMP_CONFIG=1

# Run self-hosted GPU regression suite:
bash scripts/run_conformance_suite.sh

# Run official Khronos VK-GL-CTS (headless):
bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts vulkan-cts-1.3.9.2
bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md vulkan-cts-1.3.9.2
```

---

## License

Released under the [MIT License](LICENSE).
