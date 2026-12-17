# Changelog

Notable milestones and architectural changes in SMRast-VK.

> **Tagging note**: `v4.1` and `v4.1.1` were recorded here on `2026-12-09`–`10` without creating separate git tags. `v5.0.0` is the first annotated git tag after `v2.0.0` (`284` commits since `v2.0.0`, `181` commits since `8d2ef55`).

## Unreleased
- **Deferred `VkDescriptorSet` Recycling (`include/smrast/replay/ds_rename.h`, `src/replay/exec_descriptors.cpp`)**: Added `DsRecyclePool` (keyed by monotonic `dsl_gen`, gated on `retired_submit_seq` and post-`ResetCommandPool` `lane_cp_reset_val`, bounded to `4096/key` / `65536` total) to prevent unbounded `VkDescriptorPool` host RAM growth on long DX11/DXVK traces that reuse `dsid` across pool resets.
- **`--dump-frames` Ranges & Segment-End Flush (`include/smrast/replay/dump_frames.h`, `tools/smrast_replay.cpp`)**: Added inclusive `A-B` range parsing with strict validation, cached `dump_set_max` (`O(1)` per frame), and segment-end `flush_all_pending_tap_epochs()` + `tap_writer.flush_and_check()` so tail frames are never left queued across discontiguous gaps.

## v5.0.0 (2026-12-17)

### Architecture & Modularization
- **Six Layered Static Libraries & C ABI v1 (`0f2077c`, `68f6257`)**: Split monoliths into `libsmrast_{trace,sync,spirv,tap,capture,replay}.a` (`make libs`) with versioned `include/smrast/c_api.h` and `src/c_api.cpp`.
- **ICD, SPIR-V, Replay & Capture Decomposition (`3594ed1`, `1ff6c0b`, `d55e3fe`, `3322d8d`, `d58e5ad`, `c7928cc`)**: Split ICD internals into 29 units under `src/icd/` and 11 headers under `include/smrast/icd/`; split `spirv_lower_frag`/`geom` into `src/spirv/`; extracted `src/replay/` and `src/capture/` modules.
- **Monotonic Rings & Barrier Tracker (`99ec42b`, `fa01f8e`, `b7eff61`)**: Replaced raw modular ring cursors with `MonotonicRing`, `CbRingSlab`, and `RingRetirementTracker`; unified 17 scattered command-buffer barrier flags into `BarrierTracker`.
- **Zero-`std::regex` Lexer Rewriter (`fc648cb`)**: Replaced all `std::regex` calls in SPIR-V lowering with `src/spirv/glsl_rewriter.cpp`; added `nonuniformEXT`, M5 slice guard, and `SMRAST_VALIDATE_SPIRV`.

### Compute Rasterizer Correctness & HW Parity
- **Tessellation & Mesh (`f7386aa`, `96c9cca`, `d65cbd3`)**: Implemented 1:1 `CHWTessellator` with merged TCS/TES execution modes, deterministic Vulkan patch emission order, `UPPER_LEFT` default domain origin, and `has_dyn_topo` fix; `VK_EXT_mesh_shader` lowering in `src/spirv/geom_lower_mesh.cpp`.
- **Interpolation, Blit, Depth & Blend Parity (`0d66d17`, `c9cd0f2`, `d1cc2c0`)**: Matched NVIDIA HW `K=4` trunc + RNA FP16 2×2 linear box filter, `NoPerspective` IPA RTZ, UNORM8 int8 CROP blend, and D24/D16 UNORM depth quantization per Vulkan 28.10.
- **Side Effects, Push Constants & Bounds (`6db1de7`, `e00b9c8`, `29ff2a4`, `250ba96`, `675d71b`, `731cf51`)**: Expanded `SmWaveMatRec::fs_push_data` to 256 B with bounds checks; guarded SSBO/BDA and nested atomic side effects on HelperLanes; routed non-fill/1-tri side effects to Mode 4 and disabled indexed VS hole dedup when side-effecting; auto-grew direct tess/mesh buffers; expanded SMRast-RT TLAS/BLAS stacks to 64 and `rt_dispatch` to 2048 with strict `MonotonicRing` overflow checks; hardened nobind Mode-4 fallback; fixed `OpCopyLogical` BDA.
- **Dynamic Rendering & Formats (`ca99d5a`, `2bb40bb`, `71c111b`, `1899c09`)**: Added 16K attachmentless dynamic rendering, per-channel integer RT `colorWriteMask`, `u64image`/`i64image` (`r64ui`/`r64i`), and fixed indirect coalescing geometry truncation.
- **Strict No-Drop Gate (`30e5731`)**: Added `SMRAST_STRICT_NO_DROP=1` (opt-in globally; enabled by default for replay export and farm runs) to fail closed on dropped draws and TCS lowering failures.

### Shader Cache, Compilation & Compute Performance
- **Hopper PTX Opt-In by Default (`3a42ac3`, `d6463e8`, `4b06d02`)**: Disabled `sm_90a` PTX by default across all GPUs (opt-in via `SMRAST_HOPPER_PTX=1`); removed 3 zero-call dead PTX kernels (`tma_copy_buf`, `fine_sp`, `fine_bpeel`) and 4 dead flags; added lazy `uber_mega` init, parallel PTX module init, and CUBIN disk caching.
- **SHA-256 ABI-Bucketed Persistent Cache (`81d270c`, `e70e966`, `7423280`, `6174bb1`)**: Replaced manual `v13n`/`v13l` cache names with automatic `SMRAST_COMPILER_ABI_SRC_SHA` + device/driver/UUID buckets; added `flock` + `vkMergePipelineCaches` atomic save, incremental flush, and 2 GiB replay cap parity; scaled async compiler threads via `HostQuota` and deferred modes 1/4/5 outside warmup; added `smrast_replay --warmup-cache-only`.
- **Binning Occupancy & VRAM Right-Sizing (`5467dd6`, `a90485f`, `44f7550`)**: Specialized `smrast_bin` modes to cut VGPR pressure to `<= 124` (2× occupancy) and striped big triangles across `WG.y`; right-sized auxiliary raster slots (up to `SM_MAX_RASTER_SLOTS = 28`) and lazily grew `gs_vert_buf`.
- **Additional SW Fast Paths (`8816aaf`, `65d0671`, `882b98a`, `8bc3554`, `84abdbf`, `b64d0ad`)**: 1-pass layered stack, pass-through `gl_Layer` GS bypass, dedicated `smrast_occ_fine.comp`, `vsfs_quad_fused` clear folding and 2-tri depth write, and `O(|ref_ds_metas|)` `sm_DestroyImage` reverse index.

### Cross-GPU Probing, Capture, Replay & Export
- **Unified Probing & Profiles (`e78cd6d`, `c6c92da`, `73cb4ab`, `35fa36c`, `6e2d655`, `9dbd81a`)**: Added `HostQuota` (cgroup-aware), `vk_caps_probe`, UUID-matched `libcuda` CC detection, `microprobe_v3` `uvec4` compute-shader VRAM bandwidth probe, and unified BAR1/SMEM/PTX gates in `SmBackendProfile`; removed hardcoded `78u` SM counts.
- **Capture & Sync (`.smcl v4.3`) (`9b3186c`, `53d7a13`, `8f8863e`, `d3c7a33`, `30e5731`, `aa68976`)**: Preserved `QueueKey`, binary/timeline semaphores, and `SubmitIntent/Commit` with canonical Sync IR and `smrast_trace_graph`; added zero-Xvfb Headless WSI, touched-range dirty tracking with per-slab auto-selection, `SMRAST_REQUIRE_UFFD=1`, GOP32 `zstd --long` packing, and adaptive XOR `UPLOAD_BATCH`.
- **High-Throughput Replay & Export (`8f253e0`, `78e5fb0`, `4f1ee0d`, `b16c6fa`, `1ed24b1`, `ed914e4`, `e2e5fb1`)**: Unified ICD-agnostic GBuffer, Pre-UI, Instance-ID, Auto-ROI, Player-Hide, and Track-B Asset-MRT provenance export with `SMAS02` zero-network mmap reader; decoupled readbacks onto `q_readback`/`tap_rb_sem` + `tap_dev_scratch[2]`; added intrusive `cow_map.h` lazy freeze, unified `AsyncTapWriter` OpenEXR ZIPS pool, `CmdWriteTimestamp` bubble telemetry, oversized CB submit chunking, and `--workers` / `--mem-budget-mb` controls.
- **Farm Scheduler & Checkpoints (`bfcc5bf`, `d2f0097`, `3b7b98e`, `6291ecd`)**: Added `tools/smrast_farm_scheduler.py` (SQLite WAL lease store, poison-pill quarantine, shared `--warmup-cache-only`, persistent cache env propagation, VRAM auto-cap, `peak_vram_used_bytes`), `SMCK02` checkpoints, and offline trace compiler/verifier tools (`smrast_trace_compile`, `smrast_compile_verify`).

### Verification, CI & Governance
- **Expanded CPU CI & Gates (`cdc525c`, `30a6e29`, `0857eb0`)**: 56 doctest `TEST_CASE`s across `test-unit`, `test-unit-asan`, `test-unit-tsan`, and `test-unit-noknobs`; 7,500-mutation ASan+UBSan `fuzz-smoke`; Cat-5 `test-fault-injection`; `gen_vk_format_table.py --check`; `scripts/check_env_manifest.py` dead-switch gate (264 registered `SMRAST_*` vars).
- **Real-GPU & VVL Verification (`d1a134b`, `b260004`, `32c3f93`, `4e5e3af`, `f870fb6`, `48b586a`)**: Resolved 6 Vulkan validation errors and added `make test-vvl`; added frozen SMCL v4 contract trace (`make test-smcl-contract`), fail-closed `make test-replay-export`, `make test-hw-vs-sw-conformance`, keyed 13-entry 4-GPU `bench/baselines.json` + `tools/smrast_perf_bench.py`, and trusted-`main` `scripts/run_gpu_nightly.sh` cron runner.

### Known Issues (Post-`v5.0.0`)
- Long DX11/DXVK traces (>100k frames) can grow `smrast_replay` host RAM unboundedly because `exec_descriptors.cpp` allocates a fresh `VkDescriptorSet` on every `SMCL_OP_ALLOC_DS` without recycling sets across pool resets.
- `--dump-frames` with discontiguous segment gaps leaves the last ~3 inflight frames queued until the next dumped frame unless flushed at segment end.
- `docs/CTS_DASHBOARD.md` remains at the `v1.9.0` (`e77d6ec`) baseline pending re-run on `v5.0.0`.
- NVIDIA H20 running driver `535.161.08` remains constrained by disabled `LINEAR+STORAGE`, BAR1/HVV, lack of PDL, and slow PTX JIT (mitigated by `PTX=0` default).

---

## v4.1.1 (2026-12-09)
- **Linux 6.7+/7.0 Zero-Fault Dirty-Page Capture**: Auto-probed `UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN` over `ANON_MMAP` shadow buffers for non-cached `HOST_VISIBLE` upload heaps, with automatic fallback to `mprotect` write-watch on older kernels.
- **3-Thread Parallel Zstd Pool (`w=1+3`)**: Added asynchronous background pool chunk compression for `libVkLayer_SMRAST_calllog.so`.
- **True `1.000×` Virtual Clock Pacing**: Restored `SMRAST_VCLOCK_TSC=1` default in `libsmrast_vclock.so` to prevent inline `RDTSC` fast-forwarding in DX12 games.
- **Architecture & Reliability Prep (`8d2ef55`)**: Named rasterizer bitflags (`include/smrast_flags.h`), GPU struct ABI `static_assert`s, unified `SmConfig` (`include/smrast_config.h`, `SMRAST_DUMP_CONFIG=1`), initial ICD split, and `tests/test_unit.cpp` (`doctest`) with ASan/UBSan CI.

## v4.1 (2026-12-09)
- **Native Multi-Queue `.smcl v4.1` Capture & Replay**: Added `SMCL_OP_CREATE_SEMAPHORE`, `SMCL_OP_HOST_SIGNAL_SEM`, `SMCL_OP_SUBMIT_MQ`, and `SMCL_OP_BIND_SPARSE_MQ` with 4 hardware queues on replay, deadlock-free bidirectional Timeline Semaphore WAR synchronization, and immediate pre-MQ zero-fill.
- **Zero-Stall Pipelined Replay**: Achieved `35.24 FPS` avg (`37.68 FPS` median) native multi-queue replay on RTX PRO 5000 (`61.96 dB` mean L-R1 vs `62.16 dB` R1-R2 hardware noise floor).

## v2.0 (2026-12-08)
- **Pure-Compute AAA Graphics Baseline**: Reached `58.41 FPS` avg on *Assassin's Creed Unity* (`1280×720`, NVIDIA H20 `qf[2]`), `1,568 FPS` on 1M-triangle 1080p PBR, and `16,432 / 16,432` Khronos `VK-GL-CTS 1.3.9.2` core graphics & compute tests.
- **Lossless Overdraw & 0-ULP Depth Invariance**: Added sparse-tile overflow continuation for `discard` and heterogeneous blending, Mode 4 Tile-SRAM fused blending, and Markstein pure-FP32 reciprocal/division for 0-ULP Reverse-Z `VK_COMPARE_OP_EQUAL` invariance across PTX and portable Vulkan Compute.
- **Software Ray Tracing**: Added pure-compute `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, and `VK_KHR_ray_tracing_pipeline` (`src/smrast_rt.cpp`).
