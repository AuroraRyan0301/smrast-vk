# Contributing to SMRast-VK

Thank you for your interest in contributing to SMRast-VK!

## Prerequisites (Ubuntu 24.04 / Debian)

Matches `.github/workflows/ci.yml`:

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  build-essential glslang-tools spirv-tools libvulkan-dev vulkan-tools \
  libspirv-cross-c-shared-dev libshaderc-dev libzstd1 \
  libxcb1-dev libxcb-shm0-dev libx11-dev libxext-dev python3
```

## Building

```bash
make -j$(nproc) all   # libs + icd + tools + bench
```

## Required CPU-Only Checks (Run in CI)

```bash
make test-unit
make test-unit-asan
make test-unit-tsan
make test-unit-noknobs
make fuzz-smoke
make test-fault-injection
python3 -m unittest tests/test_quality_report.py
python3 scripts/gen_vk_format_table.py --check
make test-env-manifest
```

## Real-GPU Verification Suites

GitHub Actions CI is **CPU-only** (`ubuntu-24.04`). Changes touching `src/icd/`, `src/spirv/`, `src/replay/`, `src/capture/`, `src/smrast_rt.cpp`, `src/smrast_hopper_*.cpp`, or `shaders/*.comp` should be verified on a real GPU (and note results in your PR description):

```bash
make test-hw-vs-sw-conformance
make test-spirv-exec-diff
./build/test_lossless_diff
make test-dirty-backends
make test-perf
make test-replay-export
make test-smcl-contract
make test-vvl                     # Requires VK_LAYER_KHRONOS_validation
bash scripts/run_conformance_suite.sh
```

For performance comparisons, use `tools/smrast_perf_bench.py` against `bench/baselines.json` on the same GPU UUID and driver version. Trusted `origin/main` is also verified on-host via `scripts/run_gpu_nightly.sh` (never run self-hosted GPU runners on untrusted PR code in a public repo).

## Running Official Khronos VK-GL-CTS (`deqp-vk`)

```bash
bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts vulkan-cts-1.3.9.2
bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md vulkan-cts-1.3.9.2
```

See [docs/CTS_DASHBOARD.md](docs/CTS_DASHBOARD.md) for the recorded `v1.9.0` 36-module H20 baseline (`16,432 / 16,432`, `0` failures).

## Pull Request & Branch Workflow

- `main` is protected: submit changes via a **Pull Request** from a feature branch (no direct pushes or force pushes to `main`).
- Keep PR branches **up to date with `main`** (strict status checks) and ensure CI passes before merging.
- Prefer small, focused commits with corresponding unit, differential, or conformance tests.

## Development Guidelines

- **Correctness before performance**: Gate any optimization that relaxes strict draw ordering or re-executes fragment shaders in `src/smrast_dispatch.cpp` and verify against `SMRAST_RASTER_PATH=reference` and native HW Vulkan.
- **Portable Vulkan 1.3 Compute first**: `SMRAST_HOPPER_PTX` defaults to **off** (`SMRAST_HOPPER_PTX=1` is opt-in). Land new features and optimizations on the portable GLSL/SPIR-V path first.
- **No hardcoded GPU assumptions**: Use `HostQuota`, `vk_caps_probe`, `microprobe_v3`, and `SmBackendProfile` (`include/smrast/common/`, `src/smrast_caps*.cpp`) instead of hardcoded SM counts or vendor/driver quirks.
- **No `std::regex` in `src/`**: Use `src/spirv/glsl_rewriter.cpp` or plain string scanning.
- **Register every `SMRAST_*` env var**: Update `tests/smrast_env_manifest.txt` and verify `make test-env-manifest` passes.
