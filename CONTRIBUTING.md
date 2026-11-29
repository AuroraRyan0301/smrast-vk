# Contributing to SmRast-VK

Thank you for your interest in contributing to SmRast-VK!

## Prerequisites (Ubuntu / Debian)

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential glslang-tools libvulkan-dev vulkan-tools \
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
1. All feature and regression tests (`test_v04_features` through `test_v14_correctness_and_portability`, plus `test_vk13_game_features`).
2. **Differential tests** comparing `SMRAST_RASTER_PATH=reference` against `auto`, `optimized`, and `SMRAST_PROFILE=generic SMRAST_DISABLE_BINDLESS=1` pixel-by-pixel (`max_channel_diff == 0`).
3. The 1080p 1M-triangle PBR stress benchmark (`smrast_stress_bench`).

## Development Guidelines

- **Correctness before performance**: Any optimization that relaxes strict draw ordering or re-executes fragment shaders must be gated in `src/smrast_dispatch.cpp` and verified against `SMRAST_RASTER_PATH=reference`.
- **Portability**: Avoid hardcoding GPU vendor assumptions (SM counts, queue family indices, Hopper quirks). Add capability checks in `src/smrast_caps.cpp` instead.
- **Keep commits focused**: Prefer small, self-contained PRs with a corresponding regression or differential test.
