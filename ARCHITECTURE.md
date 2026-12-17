# SMRast-VK Architecture (`v5.0.0`)

SMRast-VK is an open-source, portable **Graphics-on-Compute Vulkan ICD** that emulates the Vulkan 1.3 (+ emulated 1.4) graphics pipeline entirely on backend `VK_QUEUE_COMPUTE_BIT` queues, paired with pure-compute software ray tracing and an ICD-agnostic lossless Vulkan capture, offline replay, and multi-pass export stack.

## Layered System Overview

> **Note**: The three diagrams below are static snapshots from `2026-12-03` (`v2.0.0`). The ASCII diagram and sections beneath them reflect the current `v5.0.0` codebase layout.

![SMRast-VK System Architecture](docs/figures/architecture_overview.png)

![GPU-Driven Compute Rasterization Pipeline](docs/figures/compute_raster_pipeline.png)

![Dual-Pipeline Dispatch and Cross-Vendor Compute Backends](docs/figures/dual_backend_and_dispatch.png)

```text
Vulkan Applications / DXVK / vkd3d-proton / Headless Simulators
         │                                       │
         │ (optional explicit layer)             │
         ▼                                       │
┌──────────────────────────────────────┐         │
│ Capture Layer (libsmrast_capture.a)  │         │
│ src/smrast_calllog_layer.cpp +       │         │
│ src/capture/ (UFFD_WP/touched-range/ │         │
│ writewatch, .smcl v4.3, zstd, vclock)│         │
└──────────────────┬───────────────────┘         │
                   │ .smcl + SMAS02              │
                   ▼                             ▼
┌──────────────────────────────────────┐  ┌──────────────────────────────────────────┐
│ Offline Replay & Farm (smrast_replay)│  │ 1. Vulkan ICD Frontend                   │
│ libsmrast_{trace,sync,replay,tap}.a  │─▶│    src/smrast_icd.cpp + src/icd/ (29 TUs)│
│ tools/smrast_replay.cpp              │  │    MonotonicRing · BarrierTracker · WSI  │
│ tools/smrast_farm_scheduler.py       │  │    include/smrast/icd/ (11 headers)      │
└──────────────────────────────────────┘  └────────────────────┬─────────────────────┘
                                                               │
                                   ┌───────────────────────────┴──────────────────────┐
                                   ▼                                                  ▼
                    ┌─────────────────────────────────┐             ┌─────────────────────────────────┐
                    │ 2. Shader Compiler & IR         │             │ 3. Correctness-First Dispatch   │
                    │    libsmrast_spirv.a            │             │    src/smrast_dispatch.cpp      │
                    │    src/spirv_lower.cpp +        │             │    SPIR-V Semantic Analysis     │
                    │    src/spirv/ (glsl_rewriter,   │             │    Reference vs Optimized Path  │
                    │    CHWTessellator, Mesh, Mode4, │             │    0-ULP Markstein Depth Math   │
                    │    Asset-MRT, BDA taint)        │             │    Strict No-Drop Gate          │
                    │    SHA-256 ABI Cache + flock    │             └────────────────┬────────────────┘
                    │    HostQuota Async Precompiler  │                              │
                    └────────────────┬────────────────┘                              │
                                     └───────────────────────────┬───────────────────┘
                                                                 ▼
                    ┌─────────────────────────────────────────────────────────────────┐
                    │ 4. Compute Raster Engine & Software RT                          │
                    │    src/smrast_raster_engine.cpp, shaders/*.comp                 │
                    │    - Up to SM_MAX_RASTER_SLOTS = 28 (tiered aux + lazy gs_vert) │
                    │    - Reference Path: draw-order preserving, safe sync           │
                    │    - Optimized Path: Fused VS+FS Quads, CuRast, 128-Mat VisBuf, │
                    │      specialized smrast_bin (<=124 VGPR) + WG.y striping,       │
                    │      Mode 4 Tile-SRAM Fused Blend, Hi-Z, smrast_occ_fine.comp   │
                    │    - Opt-in Hopper PTX (src/smrast_hopper_*.cpp, default OFF)   │
                    │    - Software RT (src/smrast_rt.cpp: AS, RayQuery, RT Pipeline) │
                    └────────────────────────────────┬────────────────────────────────┘
                                                     ▼
                    ┌─────────────────────────────────────────────────────────────────┐
                    │ 5. Shared Probing, Quotas & Cache (include/smrast/common/)      │
                    │    host_quota.h · vk_caps_probe.h · vk_micro_probe.h (v3)       │
                    │    cache_key.h · checked_math.h · ts_interval.h                 │
                    │    src/smrast_caps.cpp · src/smrast_caps_profile.cpp            │
                    └─────────────────────────────────────────────────────────────────┘
```

## Module & Library Layout

Six layered static libraries (`make libs`) plus a versioned C ABI (`include/smrast/c_api.h`, `src/c_api.cpp`) keep capture, trace, synchronization, lowering, export, and replay decoupled:

| Library / Directory | Responsibility |
| --- | --- |
| `libsmrast_trace.a` (`src/trace/`) | Overflow-checked `trace_scanner`, canonical `wire_decoder`, and `frame_ir` for `.smcl` |
| `libsmrast_sync.a` (`src/sync/`) | Canonical `SyncGraph`, `RuntimeScheduler`, and `RetirementQueue` (multi-queue binary + timeline semaphores) |
| `libsmrast_spirv.a` (`src/spirv/`, `src/spirv_lower*.cpp`) | Stage-split lowering (`frag_lower_{header,opaque,shade,mode4,mode5_quad}`, `geom_lower_mesh`, `geom_tessellator` `CHWTessellator`, `glsl_rewriter`, `parser`, `asset_mrt_pass`, `taint_bda_pass`) |
| `libsmrast_tap.a` (`src/tap/`, `src/asset/`) | `VisibilityProvider`, `TapEpoch`, `TapOutputPipeline`, `AsyncTapWriter` (unified OpenEXR ZIPS pool), `SMAS02` mmap reader & `ResolverContext` |
| `libsmrast_capture.a` (`src/capture/`) | `calllog_state`, `dirty_backends` (`UFFD_WP_ASYNC + PAGEMAP_SCAN`, touched-range, write-watch), `frame_encoder`, and explicit-layer dispatch (`layer_*.cpp`) |
| `libsmrast_replay.a` (`src/replay/`) | `engine_{core,init,resources,sync}`, `exec_{descriptors,pipelines,resources,submit}`, `stream_executor`, `tap_driver`, `taint_driver`, `seccmd_recorder`, `checkpoint` (`SMCK02`), `vk_device_ctx`, `trace_verify`, `zstd_pool`, `image_io`, `cow_map.h` |
| `src/icd/` (29 TUs) | Decomposed ICD frontend: `icd_*`, `cmdbuf_*`, `draw_*`, `batch_*`, `desc_*`, `pipe_*`, `sync_*`, `barrier_tracker.cpp`, `ring_allocator.cpp` |

## Correctness-First Dual-Pipeline Dispatch

Every graphics draw call is evaluated by `sm_evaluate_draw_dispatch()` (`include/smrast_dispatch.h`, `src/smrast_dispatch.cpp`) using:
1. **Static SPIR-V IR Semantic Analysis** (`sm_analyze_fragment_spirv()`): inspects the fragment SPIR-V binary word stream in O(N) to detect `OpKill`/`OpDemoteToHelperInvocation`, `FragDepth` writes, `StorageBuffer` writes, `OpImageWrite`, `OpAtomic*`, and fragment invocation interlocks (with HelperLane guards for SSBO/BDA and nested atomic side effects).
2. **Graphics Pipeline State**: blending, logic ops, stencil ops, depth ordering, rasterizer discard, occlusion queries, and indirect draw metadata.
3. **Strict No-Drop Gate**: `SMRAST_STRICT_NO_DROP=1` (enabled by default during replay export and farm runs) turns dropped Mode-4 draws and TCS lowering failures into hard non-zero exits instead of log-only skips.

| Mode (`SMRAST_RASTER_PATH`) | Behavior |
| :--- | :--- |
| `auto` (default) | Correctness-first: routes fragment side-effects, interlocks, complex stencil, logic ops, and non-batchable draws to ordered paths (Reference / Mode 4); routes provably safe opaque/depth-ordered draws to the Optimized Path (Visibility Buffer + Mega-Batch + Hi-Z + Persistent Work-Stealing). |
| `reference` | Forces strict draw-order preserving single-draw execution with conservative barriers, disabling Mega-Batching, Hi-Z culling, and Persistent Work-Stealing. Used for debugging and differential testing. |
| `optimized` | Forces the aggressive optimized path for performance comparison and differential verification. |

## Dynamic Capability Probing & Cross-Vendor Profiles

Shared helpers in `include/smrast/common/` feed both the ICD (`src/smrast_caps.cpp`, `src/smrast_caps_profile.cpp`) and `smrast_replay`:
- **`host_quota.h`**: cgroup v1/v2-aware effective CPU count and RAM budget (sizes async shader compiler threads and replay worker/ring defaults).
- **`vk_caps_probe.h`**: queue family selection, subgroup size (Wave32 vs Wave64), BAR1/ReBAR, 64-bit atomics, BDA, descriptor indexing, push/mutable descriptors, SM count, and UUID-matched `libcuda` compute capability (`cc_major`/`cc_minor`).
- **`vk_micro_probe.h` (`microprobe_v3`)**: cached Category-2 runtime micro-probes including a `uvec4` compute-shader VRAM bandwidth probe (replacing single copy-engine probes that could not separate HBM3 from GDDR7) and `HOST_CACHED` readback gating. Bypassed automatically under Vulkan Validation Layers.
- **Portable Compute Default**: `SmBackendProfile::enable_hopper_ptx` defaults to `false`; set `SMRAST_HOPPER_PTX=1` to opt into the NVIDIA Hopper `sm_90a` PTX backend.
- **Key Overrides** (all 264 registered variables live in `tests/smrast_env_manifest.txt`, checked by `make test-env-manifest`):
  - `SMRAST_PROFILE=auto|h20|h100|rtx|mi300x|rdna|intel|generic`
  - `SMRAST_RASTER_PATH=auto|reference|optimized`
  - `SMRAST_HOPPER_PTX=1`
  - `SMRAST_SHADER_CACHE_DIR=<path>`
  - `SMRAST_STRICT_NO_DROP=1`, `SMRAST_REQUIRE_UFFD=1`
  - `SMRAST_DUMP_CONFIG=1`

## Shader & Pipeline Cache Architecture

Implemented in `include/smrast/common/cache_key.h`, `src/spirv_lower.cpp`, `src/icd/pipe_layouts_modes.cpp`, and `src/replay/engine_init.cpp`:
- **Root Resolution**: `SMRAST_SHADER_CACHE_DIR` → `$XDG_CACHE_HOME/smrast` → `$HOME/.cache/smrast` → `/tmp/smrast_cache` (flags `/tmp` and `/dev/shm` as ephemeral).
- **Automatic Content Bucketing**: replaces manual `v13n`/`v13l` cache names with build-generated `SMRAST_COMPILER_ABI_SRC_SHA` + `(vendor, cc, driver, pipelineCacheUUID)` buckets and sharded lowered-`.spv` keys.
- **Multi-Process Safe Persistence**: `flock` + `vkMergePipelineCaches` + atomic temporary-file `rename` prevents concurrent farm workers from overwriting each other's compiled pipelines; replay `--pcache` limit matches the ICD's 2 GiB cap, with periodic incremental flushes.
- **Compilation Scaling & Warmup**: async ICD compilation threads scale with `HostQuota` and defer modes 1/4/5 outside warmup. `smrast_replay --warmup-cache-only` performs a single-process parallel pipeline compile before launching farm workers, and `smrast_hopper_ptx.cpp` lazily initializes `uber_mega`, parallelizes PTX module creation, and caches compiled CUBINs on disk.

## Capture, Replay & Export Pipeline

- **Capture (`.smcl v4.3`)**: `libVkLayer_SMRAST_calllog.so` preserves `QueueKey`, binary + timeline semaphores, BDA opaque capture addresses, sparse bindings, mutable descriptor heaps, subgroup flags, and `VkApplicationInfo`. Dirty-page tracking auto-selects `UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN` (zero `SIGSEGV` faults on Linux 6.7+), touched-range, or write-watch (fail closed with `SMRAST_REQUIRE_UFFD=1`).
- **Replay & Sync**: `SyncGraph` + `RuntimeScheduler` replay multi-queue submissions with COW persistent maps (`cow_map.h`), shadow DS renaming, staged copy wave merging, `CmdWriteTimestamp` bubble telemetry, and oversized CB submit chunking (e.g., `max_cbs=32` on R535).
- **Decoupled Export (`TapEpoch`)**: Readbacks are decoupled onto `q_readback` / `tap_rb_sem` with `tap_dev_scratch[2]` and offloaded to `AsyncTapWriter` (unified OpenEXR ZIPS pool, previews off by default via `--tap-no-preview` / opt-in `--tap-preview`). Supports RGB, GBuffer, Pre-UI, Instance-ID, Auto-ROI, Player-Hide, and Track-B Asset-MRT provenance backed by read-only `mmap` `SMAS02` indexes.
- **Farm Scheduling**: `tools/smrast_farm_scheduler.py` uses a SQLite WAL lease store keyed by `sha256(trace_digest | checkpoint_digest | frame_range | backend_fingerprint)` with compare-and-swap heartbeats, poison-pill quarantine, shared warmup propagation, and VRAM auto-capping.
