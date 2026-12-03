# Contributing to SMRast-VK

Thank you for your interest in contributing to SMRast-VK!

## Prerequisites (Ubuntu / Debian)

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential glslang-tools spirv-tools libvulkan-dev vulkan-tools \
  libspirv-cross-c-shared-dev libshaderc-dev \
  libxcb1-dev libxcb-shm0-dev libx11-dev libxext-dev python3
```

## Building

```bash
make -j$(nproc)
```

## Running the Conformance & Differential Test Suite

```bash
bash scripts/run_conformance_suite.sh
```

This runs:
1. All feature, audit-hardening, and regression tests (`test_v04_features` through `test_v16_features`, `test_v14_correctness_and_portability`, `test_vk13_game_features`, `test_hopper_cuda`, and `test_audit_hardening` under both `PTX=1` and `PTX=0`), plus `./build/test_lossless_diff` for lossless overdraw & 0-ULP depth-invariance validation.
2. **Differential tests** comparing `SMRAST_RASTER_PATH=reference` against `auto`, `optimized`, `SMRAST_HOPPER_PTX=0`, and `SMRAST_PROFILE=generic SMRAST_DISABLE_BINDLESS=1` pixel-by-pixel (`max_channel_diff == 0`).
3. The 1080p 1M-triangle PBR stress benchmark (`smrast_stress_bench`).

## Running Official Khronos VK-GL-CTS (`deqp-vk`)

```bash
# 1. Build official Khronos VK-GL-CTS (headless Vulkan target)
bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts vulkan-cts-1.3.9.2

# 2. Run the 36-module Core Graphics & Compute baseline (or pass --quick for the 16-module smoke check)
bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md vulkan-cts-1.3.9.2
```

See [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md) for the latest 36-module H20 baseline pass breakdown (`16,432/16,432`, `0` failures).

## Development Guidelines

- **Correctness before performance**: Any optimization that relaxes strict draw ordering or re-executes fragment shaders must be gated in `src/smrast_dispatch.cpp` and verified against `SMRAST_RASTER_PATH=reference`.
- **Portability**: Avoid hardcoding GPU vendor assumptions (SM counts, queue family indices, Hopper quirks). Add capability checks in `src/smrast_caps.cpp` instead.
- **Keep commits focused**: Prefer small, self-contained PRs with a corresponding regression or differential test.
