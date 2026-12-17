# SmCallLog v3.0 DX12 Capture, Offline Replay & 3-Way Verification Notes

> **`v5.0.0` note (`2026-12-17`)**: The `v3.0`, `v4.0`, and `v4.1` sections and measurements below are preserved verbatim for history. In `v5.0.0`, the trace format advanced to `.smcl v4.3`, `tools/smrast_replay.cpp` delegates to `src/replay/*.cpp`, explicit-layer internals live in `src/capture/*.cpp`, multi-line mesh built-in block stripping lives in `src/spirv/geom_lower_mesh.cpp` (`skip_builtin_blk`, zero `std::regex`), and `SMRAST_HOPPER_PTX` is now **disabled by default** across all GPUs (opt-in via `SMRAST_HOPPER_PTX=1`). See [README.md](../README.md), [ARCHITECTURE.md](../ARCHITECTURE.md), and [CHANGELOG.md](../CHANGELOG.md) for current details.

## 1. Overview

`SmCallLog v3.0` replaces GFXReconstruct (`.gfxr`) for high-complexity DX12 (`vkd3d-proton`) workloads such as **Assassin's Creed Shadows (1581 Kyoto)**, enabling compact, lossless Vulkan API stream recording directly inside `libvulkan_smrast.so` and standalone offline cross-ICD / cross-GPU replay via `tools/smrast_replay --render`.

Compared to `.gfxr`, `SmCallLog v3.0` captures pre-lowering Vulkan API commands + content-addressed binary blobs (`pool/`, Zstd-compressed) with per-frame `mem_shadows` XOR deltas. A full **1,480-frame** 1581 Kyoto session (`acs_kyoto`, 149,358 CB submits, 283,130 draws, 277,146 dispatches, 33.86M `CopyDescriptorSets`, 12,243 pipelines) compresses to **3.25 GB** on disk (`DecodeErrors = 0`, `PoolMissing = 0`), compared to >6.5 GB for a single 45-frame `.gfxr` trim.

---

## 2. DX12 (`vkd3d-proton`) 1:1 Engineering Architecture

1. **Exact BDA VA Preservation (`VK_KHR_buffer_device_address` Capture/Replay)**:
   - Captures opaque capture address (`vkGetBufferDeviceAddress` / `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT`) for every BDA-enabled `VkBuffer` and `VkDeviceMemory`.
   - Replays on both Native NVIDIA Vulkan ICD and SmRast-VK with `bda_exact=569/569, bda_reloc=0` (with fallback relocation table support when cross-driver VA space collides).
2. **Sparse Memory Binding (`vkQueueBindSparse`)**:
   - Records and replays full buffer, opaque image, and tiled image sparse bindings (`sparse_binds=89/89, sparse_fail=0`).
3. **Mutable Descriptor Heaps (`VK_EXT_mutable_descriptor_type`) & Bindless Copy Storms**:
   - Preserves `VkMutableDescriptorTypeCreateInfoEXT` descriptor type lists on `vkCreateDescriptorSetLayout` and `vkCreateDescriptorPool`, plus `VkDescriptorSetLayoutBindingFlagsCreateInfo` (UPDATE_AFTER_BIND / VARIABLE_DESCRIPTOR_COUNT) and fast batched `vkUpdateDescriptorSets` (`33.86M` `CopyDescriptorSets` replayed at zero loss).
4. **Cross-ICD Placed-Resource Isolation & Deterministic Zero-Clear**:
   - Handles DX12 Placed Resources whose image memory requirements or tiling layouts differ across ICDs/GPUs (e.g., Native RTX Blackwell `595` vs SmRast Compute Rasterizer on RTX Blackwell vs Real NVIDIA H20 `535`) via dedicated backing isolation when overlapping ranges conflict (`img_fb(ovl=24534, err=0)`), paired with deterministic zero-initialization for newly allocated heaps.
5. **Vulkan-Spec Exact `CrBarrierGuard` (`tools/smrast_replay.cpp`)**:
   - Per the Vulkan specification (`VK_EXT_conditional_rendering`), pipeline barriers execute unconditionally regardless of active conditional rendering. Wrapping `BARRIER` records with `vkCmdEndConditionalRenderingEXT` / `vkCmdBeginConditionalRenderingEXT` is 100% spec-equivalent and eliminates an NVIDIA Blackwell `595.99.02` command-processor deadlock when a barrier immediately follows a conditional `vkCmdDispatch`.
6. **Multi-Line Built-In Mesh Interface Block Lowering (`src/spirv_lower.cpp`)**:
   - Older `libspirv-cross` versions (such as H20's system library) emit multi-line `out gl_MeshPerVertexEXT { ... } gl_MeshVerticesEXT[];` and `gl_MeshPerPrimitiveEXT` blocks. Adding multi-line block stripping (`re_builtin_blk` / `skip_builtin_blk`) achieved **0 `shaderc` errors** across all 1,382 compiled pipelines (Mesh + Task + Tessellation + VS/FS + Compute) on Real NVIDIA H20.
7. **Live Capture Stability Flags**:
   - For live `ACShadows.exe` (`vkd3d-proton`) recording, set `SMRAST_SINGLE_QUEUE=1` (deterministic single-queue ordering matching `smrast_replay`) and `SMRAST_NO_ASYNC_COMPILE=1` (lazy on-demand compilation avoids compiling 11,000+ unused pipelines eagerly).
   - On RTX Blackwell (`sm_120`), run `libvulkan_smrast.so` with `SMRAST_HOPPER_PTX=0`; on Real NVIDIA H20 (`sm_90`), Hopper PTX runs natively.

---

## 3. Verified 3-Way Benchmark Results

Targets:
- **`RTX_NATIVE_HW (GT)`**: `LC0` GPU 0 — Native NVIDIA RTX PRO 5000 Blackwell Vulkan ICD (`595.99.02`)
- **`RTX_SMRAST`**: `LC0` GPU 0 — `libvulkan_smrast.so` (`SMRAST_HOPPER_PTX=0`, `SMRAST_NO_ASYNC_COMPILE=1`)
- **`H20_SMRAST`**: `v2v_1125` GPU 0 — Real NVIDIA H20 (`535`, pure-compute Hopper PTX, `SMRAST_NO_ASYNC_COMPILE=1`)

All 6 spots achieved `0` replay errors and 5/5 evaluated frames per target (`90` full-resolution PNGs verified pixel-by-pixel and visually via 4-panel proof grids):

| Game | Spot | Frames | RTX HW (GT) FPS | RTX SmRast FPS | H20 SmRast FPS | RTX SmRast vs GT (PSNR / SSIM / MAE) | H20 SmRast vs GT (PSNR / SSIM / MAE) | H20 vs RTX SmRast (PSNR / SSIM) |
|---|---|---:|---:|---:|---:|---|---|---|
| Assassin's Creed Unity (DX11, `.gfxr`) | `acu_spot1_paris_street` | 45 | 69.75 (14.3ms) | 14.57 (68.6ms) | 12.10 (82.7ms) | 55.81 dB / 0.9995 / 0.09 | 48.28 dB* / 0.9746 / 1.69 | 60.01 dB / 0.9751 |
| Assassin's Creed Unity (DX11, `.gfxr`) | `acu_spot2_paris_plaza` | 45 | 80.67 (12.4ms) | 15.45 (64.7ms) | 14.46 (69.2ms) | 50.97 dB / 0.9994 / 0.10 | 50.97 dB / 0.9994 / 0.10 | 82.86 dB / 1.0000 |
| Assassin's Creed Unity (DX11, `.gfxr`) | `acu_spot3_paris_motion` | 45 | 71.62 (14.0ms) | 15.01 (66.6ms) | 10.38 (96.3ms) | 52.85 dB / 0.9984 / 0.15 | 52.90 dB / 0.9984 / 0.15 | 90.57 dB / 1.0000 |
| Assassin's Creed Shadows (DX12, `SmCallLog v3.0`) | `acs_spot1_kyoto_honnoji_gate` | 36 | 29.72 (33.6ms) | 7.67 (130.4ms) | 7.07 (141.5ms) | 33.19 dB / 0.9482 / 1.75 | 33.20 dB / 0.9483 / 1.75 | 49.17 dB / 0.9960 |
| Assassin's Creed Shadows (DX12, `SmCallLog v3.0`) | `acs_spot2_kyoto_courtyard` | 14 | 27.06 (37.0ms) | 8.40 (119.1ms) | 7.07 (141.5ms) | 46.27 dB / 0.9853 / 0.53 | 46.26 dB / 0.9853 / 0.53 | 64.13 dB / 0.9992 |
| Assassin's Creed Shadows (DX12, `SmCallLog v3.0`) | `acs_spot3_kyoto_yasuke` | 12 | 29.55 (33.8ms) | 9.17 (109.0ms) | 7.85 (127.4ms) | 48.95 dB / 0.9949 / 0.27 | 48.95 dB / 0.9949 / 0.27 | 65.86 dB / 0.9998 |

\* On `acu_spot1_paris_street`, H20 steady-state frames `f12/f23/f34/f45` reach **54.81–55.66 dB / SSIM 0.9994–0.9995** vs GT (**64.22–77.51 dB / SSIM 0.9999–1.0000** vs RTX SmRast); only trimmed `.gfxr` frame 1 shows a cross-device `-m rebind` initial state warmup delta (`20.13 dB`).
- Across `acs_spot2_kyoto_courtyard` (`f1459..f1468`) and `acs_spot3_kyoto_yasuke` (`f1470..f1480`), Real H20 achieves **48.09–49.90 dB (SSIM 0.9938–0.9963)** against Native RTX HW and **63.94–69.02 dB (99.24%–99.70% bit-identical pixels)** against RTX SmRast, at **84%–92%** of RTX PRO 5000 SmRast throughput.

---

## 4. SmCallLog v4.0 — Hardware+Software Explicit Layer, Full RT, FastCDC, Virtual Clock & Audio

`SmCallLog v4.0` completes both v3.0 TODOs (FastCDC chunking + `VkQueryPool`) and elevates capture to an ICD-agnostic Vulkan Explicit Layer (`build/libVkLayer_SMRAST_calllog.so` + `build/VkLayer_SMRAST_calllog.json`) that captures identically on **Native RTX HW (`nvidia_icd.json`)**, **RTX SmRast (`smrast_icd.json`)**, and **Real NVIDIA H20 SmRast (`v2v_1125`)** with zero visual quality stripping (full 1080p High + RTGI, no `nodxr`).

### 4.1 Key v4.0 Engineering Upgrades
1. **Standalone Hardware+Software Vulkan Explicit Layer (`src/smrast_calllog_layer.cpp`)**:
   - Intercepts all Vulkan 1.3 + DX12 (`vkd3d-proton`) creation, binding, submission, and command APIs cleanly on any ICD.
   - Filters only 23 vendor-opaque binary/heap/NVX/`VK_KHR_maintenance10` extensions in `vkEnumerateDeviceExtensionProperties` so `vkd3d-proton` uses portable Vulkan 1.3 semantics with zero visual loss.
   - **Multi-queue timeline-semaphore topological ordering**: tracks `vkCreateSemaphore` / `vkSignalSemaphore` / `vkQueueBindSparse` / `vkQueueSubmit2` across Graphics (`fam=0`), Transfer (`fam=1`), and Async Compute (`fam=2`) using immutable `SmClCbRef` snapshots (`{h0, h1, raw_len, draws, dispatches}`) with lock released strictly before driver calls (deadlock-free).
   - **DX12 Split Barriers (`vkCmdWaitEvents` / `vkCmdWaitEvents2` / `vkCmdWaitEvents2KHR`)**: records split-barrier `VkDependencyInfo` layout transitions and memory/cache flushes as `SmSecCmd::BARRIER`.
   - **Full Dynamic State & `pNext` Preservation**: `VkRenderingFragmentShadingRateAttachmentInfoKHR`, `VkDepthBiasRepresentationInfoEXT`, `VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR`, EDS2/EDS3 (`SET_RAST_SAMPLES`, `SET_PATCH_CP`), and `VkQueryPool` (`CREATE/RESET/BEGIN/END/COPY_RESULTS/WRITE_TS/WRITE_TS2`).
2. **Full Ray Tracing v4.0 (`AS`, `RT Pipeline`, `SBT`, `RayQuery`, `Micromap`)**:
   - Records and replays `vkCreateAccelerationStructureKHR`, `vkCmdBuildAccelerationStructures[Indirect]KHR`, `vkCmdCopyAccelerationStructureKHR`, `vkCreateRayTracingPipelinesKHR`, `vkGetRayTracingShaderGroupHandlesKHR` (automatic 32-byte cross-ICD SBT handle substitution), `vkCmdTraceRays[Indirect/Indirect2]KHR`, `OpRayQuery*`, and `VK_EXT_opacity_micromap`.
   - Cross-ICD software-RT scratch buffer (`ensure_rt_scratch`) prevents scratch overrun when replaying HW-captured AS builds on SmRast.
3. **Fast Dirty-Page Tracking & FastCDC Chunked Pool (`src/smrast_calllog.cpp`)**:
   - `mprotect` Write-Watch (`SIGSEGV` asymmetric RW-lock) + SSE4.1 `MOVNTDQA` streaming readback for `DEVICE_LOCAL` WC BAR1 slabs.
   - FastCDC rolling Gear hash (`SMCL_OP_POOL_CHUNKS_REF = 0x62`, 16 KB min / 64 KB avg / 256 KB max) deduplicates large staging uploads regardless of ring-buffer packing offsets, with extension-scoped `pool_seen_key(h, ext)` preventing cross-extension collisions (`PoolMissing=0, mem_wmiss=0`).
4. **Deterministic Replay & Cross-ICD Portability (`tools/smrast_replay.cpp`)**:
   - Zero-initializes all newly allocated `DEVICE_LOCAL` heaps (`CmdFillBuffer(0)`) and app-dedicated `DEVICE_LOCAL` images (`CmdClearColor/DepthStencilImage`) to match DX12/WDDM zero-page guarantees.
   - Cross-ICD BAR1 heap fallback (`DEVICE_LOCAL|HOST_VISIBLE` → `HOST_VISIBLE|HOST_COHERENT` preserving BDA flags) and `SMRAST_REPLAY_DED_IMG=1` option for cross-ICD placed-image layout isolation (`SMRAST_REPLAY_DED_IMG=0` default preserves 1:1 placed-heap aliasing on same-ICD replay).
5. **True 1.000× `120.000 fps` Full-Stack Virtual Clock & Frame-Locked 48 kHz Stereo Audio (`src/smrast_vclock_audio.cpp`)**:
   - `LD_PRELOAD` `build/libsmrast_vclock.so` locks **every** wall-clock channel visible to Windows/Proton AAA engines simultaneously to exact `1 / vfps` (`8.333333 ms/frame` @ `120 fps`):
     - `QueryPerformanceCounter`: `clock_gettime(CLOCK_MONOTONIC_RAW | CLOCK_MONOTONIC_COARSE)` from `ntdll.so` (with `WINE_DISABLE_QPC_TSC=1`); intentionally leaves `CLOCK_MONOTONIC (1)` untouched so Wine `fsync_wait_objects` / `linux_wait_objs` Linux `futex` absolute timeouts never spin-timeout (`qpc` drops 306×).
     - `NtQuerySystemTime` / `RtlGetSystemTimePrecise`: `clock_gettime(CLOCK_REALTIME)` + `gettimeofday` from `ntdll.so`.
     - `KUSER_SHARED_DATA @ 0x7ffe0000` (`GetTickCount64`, `InterruptTime`, `SystemTime`): atomically remapped on arm to a private `memfd` (`PROT_READ` at `0x7ffe0000`, `PROT_READ|PROT_WRITE` internally) updated at exact `wineserver::set_current_time` byte offsets (`+0x000/+0x008/+0x014/+0x320`).
     - Inline CPU `RDTSC` / `RDTSCP`: armed lazily on first locked Present via `tgkill` across all game threads (`/proc/self/task/*`) using `prctl(PR_SET_TSC, PR_TSC_SIGSEGV)` + `sigaction(SIGSEGV)` chaining (above Write-Watch & Wine SEH), returning lock-free frequency-calibrated virtual TSC for Windows PE code (`rip < 0x700000000000`).
     - **Wwise / WASAPI Audio Master Clock (`winepulse.so`)**: intercepts `pa_context_rttime_new` / `pa_context_rttime_restart` alongside `pa_rtclock_now` and `pa_stream_*`, gating `winepulse.so`'s 10 ms `pa_streams_timer_cb` (`NtSetEvent` + `pulse_get_position`) to exact virtual time (`50.000` ticks per `60` frames = `0.500000 s`) and draining exact `48000 / 120 = 400.000` stereo `f32le` samples/frame into `<dir>/audio.pcm` + `audio.json`.

### 4.2 Deterministic Live-vs-Replay Root-Cause Fixes (`SmCallLog v4.0.1`)

An exhaustive binary/G-Buffer/SPIR-V SSA audit of Assassin's Creed Shadows Kyoto (`1080p High + RTGI`) eliminated **6 deterministic `Live != Replay` bugs**, raising Kyoto `Live vs R1` from `54.82 dB` (with missing foliage tufts and main temple roof albedo tint diff) to **`71.01 dB` median / `71.91 dB` mean** (exceeding the same-GPU `R1 vs R2` mean of `71.20 dB`, with **0** missing geometry and **14/21** frames having `0` pixels with `|Live - R1| >= 10/255`):

1. **x86-64 TSO Write-Watch Race (`src/smrast_calllog.cpp`)**:
   - `harvest_ww_slab_locked` cleared `dirty_bm` via `exchange(0)` before calling `mprotect(PROT_READ)` while concurrent host writers could set a page writable and bypass the fault handler (permanently dropping subsequent 4 KB staging/BDA updates), and `harvest_softdirty_all_locked` cleared `clear_refs` after scanning.
   - Fixed with a `seq_cst` Dekker handshake (`ww_harvest_in_progress` / `in_sigsegv`), fail-safe `mprotect(PROT_READ)` enforcement, and clear-before-scan soft-dirty ordering.
2. **Multi-Queue Timeline Ordering & `LOCKSTEP=2` Linearizability (`src/smrast_calllog_layer.cpp`, `src/smrast_calllog.cpp`)**:
   - Added `SMRAST_CALLLOG_SINGLE_QUEUE=1` (exposing 1 queue family / 1 queue) and `SMRAST_CALLLOG_LOCKSTEP=2` (per-submit linearizability).
   - Parked `vkQueueBindSparse` via `PendingSubmit::raw_ops` (`sm_calllog_serialize_bind_sparse` / `sm_calllog_emit_raw_ops`) when timeline waits are unsatisfied; held `dd->submit_mtx` across `QueueSubmit/QueueBindSparse + QueueWaitIdle` whenever `lockstep_submit && !any_parked_now && pending_submits.empty()`; serialized `vkUpdateDescriptorSets` (`UPDATE_AFTER_BIND`) and `vkDestroyBuffer/Image/ImageView` with `dd->submit_mtx` under `LOCKSTEP=2`; and harvested dirty pages on unpark while restricting `vkQueuePresentKHR` forced drains to stale orphans (`>= 4` frames). Eliminates the intermittent courtyard 3D grass clump race.
3. **Descriptor Write Dedup Removal (`src/smrast_calllog.cpp`)**:
   - Permanently removed `ds_write_hashes` skip logic in `sm_calllog_on_update_ds` so bindless/mutable descriptor rewrites never drop state updates (`0.0 GB` disk overhead).
4. **Shader Stage Subgroup Flags & `requiredSubgroupSize` Preservation (`src/smrast_calllog.cpp`, `tools/smrast_replay.cpp`)**:
   - Backwards-compatibly serialized `VkPipelineShaderStageCreateInfo::flags` (`ALLOW_VARYING_SUBGROUP_SIZE_BIT` / `REQUIRE_FULL_SUBGROUPS_BIT`) and `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo::requiredSubgroupSize` in bits 1–2 (`0x02`/`0x04`) of each stage's `ext_mask` across Graphics, Compute, and Ray Tracing pipelines (`--verify` backwards-compatible on v3.0 traces).
5. **Exact `VkApplicationInfo` Driver Compiler Profile Replay (`include/smrast_calllog.h`, `src/smrast_calllog.cpp`, `src/smrast_calllog_layer.cpp`, `tools/smrast_replay.cpp`)**:
   - Binary G-Buffer comparison + SPIR-V SSA ablation on `f1380` temple roof (`3c72c9e490dd6b8b12f82037249b41ce`) proved `RT[0]/RT[1]/RT[4]` were 100.000% bit-exact (`0 / 16,000` diffs), while `RT[2]` albedo differed solely because `smrast_replay` passed `"smrast"` instead of `"vkd3d"` in `VkApplicationInfo::pEngineName`, disabling NVIDIA's `vkd3d` IEEE-754 float/FMA contraction profile and flipping `hi - lo` between `+0.0` and `-0.0` (`+Inf` vs `-Inf` on division by zero).
   - Fixed by capturing `VkApplicationInfo` per `VkInstance` in `InstData`, writing `<dir>/app_info.json` from `hk_CreateDevice` & `hk_CreateSwapchainKHR` (avoiding overwrite by Proton's dummy DXGI probe instance), and loading it in `smrast_replay` before `vkCreateInstance`. Dropped `RT[2]` roof diff to `mean = 0.0000, max = 0` (100% bit-exact) and lifted temple roof `Live vs R1` from `49.87 dB` to `71.01–73.84 dB`.

### 4.3 Verified v4.0 Benchmarks & Determinism Analysis

- **Gate A — Same-Backend Native RTX HW Fidelity (`acs_kyoto_v4_120_exact`, 1,606 frames, 1080p High + RTGI, `LOCKSTEP=2` + `SINGLE_QUEUE=1`)**:
  - Integrity (`--verify`): `Frames=1606 (GOPs=5, Presents=1606)`, `DecodeErrors=0`, `PoolMissing=0`, `Sparse=148`, `CopyDS=55,457,148`, `SyncStats: parked=0 sparse_parked=0 forced_drains=0 rem=0`, `AppInfo: app='ACShadows.exe' (v0) engine='vkd3d' (v12591104) api=0x403000`.
  - 1581 Kyoto 3D (`21` sampled frames across `f1400..f1600`, covering temple courtyard, guards/carriage, Yasuke close-up, courtyard crowd, courtyard ladies + 3D grass, and gate bowing scene):
    - **`Live vs R1`**: median **`71.01 dB`**, mean **`71.91 dB`**, min **`50.70 dB`** (stochastic drifting cherry-blossom petal on `f1520`), max **`86.22 dB`** (`14/21` frames have `0` pixels with `|L-R1| >= 10/255`, `max = 4..9/255`).
    - **`R1 vs R2`**: median **`75.20 dB`**, mean **`71.20 dB`**, min **`44.56 dB`**, max **`100.75 dB`**.
    - Zero missing grass/foliage and zero temple roof albedo diff (`15x|L-R1|` visually pitch-black across all 6 scenes).
  - **Root-cause of residual `R1 vs R2` floor on Blackwell HW**: Scanning all 5,877 SPIR-V shaders in AC Shadows found **276 shaders with integer atomics** (`223` `OpAtomicIAdd`, `107` `OpAtomicOr`, `32` `OpAtomicUMax`, `12` `OpAtomicUMin`, `4` `OpAtomicExchange`, `4` `OpAtomicCompareExchange`, `0` `OpReadClockKHR`). Direct hardware micro-benchmark (`atomicAdd(cnt, 1u)`) on idle RTX PRO 5000 Blackwell proved non-deterministic warp/SM atomic ordering even across identical back-to-back launches (`1` workgroup / 2 warps: `100%` order swap; `256` workgroups: `97.66%` R1≠R2, `42.97%` R2≠R3), manifesting strictly in sparse wind-blown particles/petals.
- **Gate B & C — Bidirectional RTX HW ↔ RTX SmRast ↔ Real H20 SmRast Verification**:
  - **Active Ray Tracing (`test_rt_sw`, `BUILD_AS` + `RayQuery`)**: Identical live render hash `3790ce270b897ae5` on Native RTX HW (`5012 MRays/s`) and Real H20 SmRast (`3645.8 MRays/s` post-fix).
    - Recorded on Native RTX HW → replayed on Native RTX HW (`as=4, bda_exact=22, sub_fail=0`), RTX SmRast (`as=4, bda_exact=18, sub_fail=0`), and **Real H20 SmRast** (`as=4, bda_exact=18, sub_fail=0`).
    - Recorded directly on **Real H20 SmRast** (`LOCKSTEP=2`, `app_info.json` captured) → replayed on Real H20 SmRast (`as=4, bda_exact=18, bda_reloc=0, pipe_fail=0, sub_fail=0`) and cross-replayed back on **Native RTX HW** (`as=4, bda_exact=22, sub_fail=0`).
  - **Vulkan 1.3 Dynamic Rendering (`test_vk13_game_features`)**: Recorded directly on Real H20 SmRast → replayed cleanly on both Real H20 SmRast and Native RTX HW (`pipes=2/2, sub_fail=0`).
  - **Real AAA DX12 Kyoto (`acs_kyoto`, 1,392 frames, `pipes=1,313`)**: Replayed with `smrast_replay v4.0.1` on **Real H20 SmRast** vs **Native RTX HW (`SMRAST_REPLAY_DED_IMG=1`)** → **`42.27 dB` (`MAE = 0.70 / 255`, `bda_exact=559, bda_reloc=0, pipe_fail=0, sub_fail=0`)**, backwards-compatible across v3.0 & v4.0 traces.
- **Gate D — True 1.000× `1080p High + RTGI + 120.000 fps` + Frame-Locked 48 kHz Stereo Audio (`acs_kyoto_v4_120_exact`, 2,010 frames)**:
  - Integrity (`--verify` & R1): `Frames=2010 (GOPs=6, Presents=2010)`, `DecodeErrors=0`, `PoolMissing=0`, `bda_exact=815/815 (bda_reloc=0)`, `sparse_binds=106/106 (sparse_fail=0)`, `pipe_fail=0`, `miss_h=0`, `mem_wmiss=0`, `sub_fail=0`, `img_fb=0`, `SyncStats: parked=0 sparse_parked=0 forced_drains=0 rem=0`.
  - 600 consecutive audio-locked Kyoto frames (`f1409..f2008` = exact `5.000000 s` @ `120.000 fps`): `pa_streams_timer_cb` fired **450 times across 540 frames** (`50.000` 10 ms ticks per 60 frames = exact `1.000000×` speed!), consecutive-frame pixel MAD `med = 1.687, p95 = 1.993, max = 2.894` (`0` jumps/cuts across all 600 frames), audio `240,000` samples (`5.000 s` @ `48 kHz`, `rms = 0.01281, peak = 0.11485`).
  - Fidelity across 30 sampled frames (`f1420..f2000`): `Live vs R1` median `56.08 dB` / mean `56.85 dB` (`52.05–78.06 dB`) vs `R1 vs R2` median `56.06 dB` / mean `56.80 dB` (`51.93–78.02 dB`) — `L-R1` exceeds `R1-R2` on every metric with zero missing geometry and zero roof diff.
  - Exported MP4 (`1920x1080`, `h264`, `120/1 fps`, `600 frames`, `5.000000 s`, `aac 48000 Hz stereo`, `5.000000 s`, `0.000 s` A/V drift).

---

## 5. v4.1 Native Multi-Queue 1:1, Zero-Stall Pipelined Replay & Capture Acceleration

### 5.1 Replay Architecture: Beating Native RTX Live FPS (`smrast_replay.cpp`)

Baseline `smrast_replay` (`22.07 FPS` on `acs_kyoto_v4_120_exact`) stalled the GPU ~137 times/frame via per-CB `vkQueueSubmit + vkQueueWaitIdle`. Replacing that with a zero-stall pipelined engine lifted replay strictly above native RTX Live FPS (`~22.8 FPS` RTGI / `27.1–29.7 FPS` nodxr):

1. **4-Thread Lookahead Prefetcher & Shared Blob Cache**: Pre-decompresses `.smcl.zst` frames and `pool/*.cb` / `.chk` blobs (`6`-frame window, thread-local reusable `ZSTD_DCtx*`, 512 MB cap per cache) → **`io_wait = 0.01 ms/f`**.
2. **Zero-VA-Shift Inline `vkCmdUpdateBuffer` Streaming**: Reuses existing full-heap `TRANSFER_DST` buffers (`mem_full_buf_id`) or zero-VRAM-alloc alias buffers for 4-byte-aligned GPU-side updates (flushing at 4 MB cap), avoiding extra `VkDeviceMemory` allocations that previously shifted NVIDIA's GPU VA allocator (`bda_exact=899, bda_reloc=0, bda_cr_fb=0`).
3. **3-Slot Pipelined Frame Pools + Zero-Alloc Hot Paths**: `FrameSlot[3]` (`VK_COMMAND_POOL_CREATE_TRANSIENT_BIT` + `VkFence` + deferred destroys), flattened scratch vectors in `SMCL_OP_UPDATE_DS`, hoisted `SmSecCmd` in `record_cb_blob_into`, 8-byte `uint64_t` XOR deltas, in-stream `vkCmdResetQueryPool`, and `--sync` strict fallback.
4. **Result (Single-Queue v4.0.1 `acs_kyoto_v4_120_exact`, `f1400-2000`, warm pcache)**: **`46.13 FPS`** (`avg=21.68 ms`, `median=20.50 ms = 48.8 FPS`, `2.09×` baseline, `~1.6–2.0×` Live RTX; `L-R1 = 61.18 dB`).

### 5.2 Native Multi-Queue 1:1 Capture & Replay (`.smcl v4.1`, `SINGLE_QUEUE=0`)

Eliminated the `SMRAST_CALLLOG_SINGLE_QUEUE=1` and `LOCKSTEP=2` capture requirements while preserving 100% backwards compatibility with v3.0/v4.0 traces and single-family backends (Real H20 SmRast):

1. **`.smcl v4.1` Opcodes (`include/smrast_calllog.h`, `src/smrast_calllog.cpp`, `src/smrast_calllog_layer.cpp`)**:
   - Added `SMCL_OP_CREATE_SEMAPHORE (0x6B)`, `SMCL_OP_HOST_SIGNAL_SEM (0x6C)`, `SMCL_OP_SUBMIT_MQ (0x6D)`, `SMCL_OP_BIND_SPARSE_MQ (0x6E)`, and `SMCL_DESTROY_SEM (15)`.
   - Exposes real hardware Graphics (`slot=0`), Transfer (`slot=1`), and Async Compute (`slot=2`) queues natively whenever `SINGLE_QUEUE=0` (`SMRAST_CALLLOG_MQ=1` default), unlocking `dd->submit_mtx` before driver `QueueSubmit/QueueSubmit2/QueueBindSparse` (`parked=0, sparse_parked=0, forced_drains=0`).
2. **Capture Acceleration (`src/smrast_calllog.cpp`, `src/smrast_vclock_audio.cpp`)**:
   - Default `zstd` level `1` (overridable via `SMRAST_CALLLOG_ZSTD_LEVEL`) + off-thread `access()` dedup check in `writer_loop`.
   - Fixed `g_atomic_locked` in `vclock_step_present()` so `SMRAST_VCLOCK_TSC=0` (new default, eliminating ~18k `RDTSC` `SIGSEGV`s/frame) retains exact `50.000` 10 ms PulseAudio timer ticks per 60 frames (`1.000000×` speed).
   - Kyoto 1080p120 capture throughput increased `+47%` (`5.24 → 7.70 FPS`, 628 Kyoto frames in `81.55 s` even with `LIVE_DUMP=every:20`).
3. **Deadlock-Free Multi-Queue Replay & WAR Sync Fixes (`tools/smrast_replay.cpp`)**:
   - Requests up to 4 hardware queues on `qf_idx` (`q_slots[0]=Gfx`, `q_slots[1]=Xfer`, `q_slots[2]=Comp`, `q_slots[3]=Upload`, wrapping `% num_hw_queues` on single-queue backends) with `vkQueueSubmit2` + Timeline Semaphores.
   - **Bidirectional WAR-Free DAG Tracker**: Tracks per-lane `lane_done_sem[0..2]` and resolved Timeline Semaphore reachability (`unresolved_dag` / `resolve_dag()`), so `q_slots[3]` (`flush_mq_uploads` & `submit_mq_upload_cmd`) waits on all resolved prior readers across `q_slots[0..2]` on the GPU (zero CPU wait, deadlock-free under wait-before-signal). Eliminated `f2100` WAR-induced sky/bloom drift (`MAD` dropped `14×–21×`, `50.34 → 59.77 dB`).
   - **Pre-MQ Zero-Fill & Resource Lifetime Fixes**: Zero-fills new `DEVICE_LOCAL` allocations / dedicated images immediately on `q_slots[3]` and drains any pre-MQ `slots[cur_slot].cbs` on first `SMCL_OP_SUBMIT_MQ`; waits on all resolved MQ lanes before `exec_destroys` in `retire_slot` and `drain_all_gpu`. Eliminated the deterministic `f1900` black-vine bug (`53.75 → 72.30 dB`, `>16: 0.0321% → 0.0000%`, `max=4`) and fixed darkened v3.0 H20 `acs_kyoto f1390` (`mean: 13.29 → 38.67`).

### 5.3 Verified v4.1 Multi-Queue Benchmarks & Regressions

- **Native RTX PRO 5000 Multi-Queue Kyoto (`acs_kyoto_v41_mq_120`, 2,144 frames, `SINGLE_QUEUE=0, LOCKSTEP=1, TSC=0`)**:
  - `--verify` (2,125 frames): `DecodeErrors=0, PoolMissing=0, CB_Submits=288,510, Sparse=147, Destroys=55,871`.
  - **Warm-pcache Native MQ Replay FPS (`f1520-2120`, 601 frames)**: **`34.26 FPS`** (`avg=29.19 ms`, `median=27.56 ms = 36.29 FPS`, `io_wait=0.01 ms, mem=5.52 ms, ds=3.11 ms, cb_rec=4.79 ms, submit=3.07 ms, gpu_wait=8.95 ms`, `hw_queues=4, sync2=1, mq=17,296, bda_exact=899, bda_reloc=0, bda_cr_fb=0, sub_fail=0`) — strictly exceeds native RTX Live FPS (`~22.8 FPS` RTGI / `27.1–29.7 FPS` nodxr).
  - **10-Frame Kyoto Fidelity (`f1540..f2100`)**: **`MEAN L-R1 = 66.41 dB`** vs `MEAN R1-R2 = 65.72 dB` (`f1540: 73.23 dB`, `f1720: 75.44 dB`, `f1780: 79.59 dB`, `f1840: 82.17 dB`, `f1900: 72.30 dB [max=4]`, `f2020: 68.52 dB`, `f2100: 59.77 dB [p99=0.0]`).
- **Real H20 SmRast Regression (`v2v_1125`, `libvulkan_smrast.so`)**:
  - `test_rt_sw` captured in native MQ v4.1 (`mq=1, sq=0`): `PASS`, `512x512 avg=0.122–0.141 ms (3705–4288 MRays/s), hash=3790ce270b897ae5`, graceful fallback to `dirty=auto(writewatch)` on older kernels.
  - v3.0 `acs_kyoto` (`f1390`, 1,392 frames, `pipes=1,313`): `1280x720 mean=38.67`, `bda_exact=559, bda_reloc=0, bda_cr_fb=0, pipe_fail=0, sub_fail=0, hw_queues=4, sync2=1`.
- **Linux 6.7+/7.0 Zero-Fault `UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN` Capture + True 1.000× `120.000 fps` (`acs_kyoto_v41_uffd_120`, 2,205 frames, `SINGLE_QUEUE=0, LOCKSTEP=0, TSC=1`)**:
  - Non-cached `HOST_VISIBLE` upload heaps use an `ANON_MMAP` shadow buffer registered with `UFFD_FEATURE_WP_ASYNC`; `PAGEMAP_SCAN` (`PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC`) harvests dirty pages with zero `SIGSEGV` faults and flushes dirty ranges to the NVIDIA mapping prior to `QueueSubmit` (`1.49 ms` / 3,000 dirty pages). Pool compression parallelized across 3 dedicated `zstd` threads (`w=1+3`).
  - Restored `SMRAST_VCLOCK_TSC=1` default (fixing 3.35× cutscene fast-forward when `TSC=0`): 630 Kyoto 3D frames (`f1575..f2205`) captured in `78.05 s` (**`8.07 FPS`**, `+54%` over prior `5.24 FPS` with `TSC=1`), exact `50.000` PA ticks/60 frames, smooth `1.000×` motion.
  - `--verify` (2,185 frames): `DecodeErrors=0, PoolMissing=0`; **Warm-pcache Native MQ Replay FPS (`f1580-2180`)**: **`35.24 FPS`** (`avg=28.38 ms`, `median=26.54 ms = 37.68 FPS`, `drains=4`, `staging=10.08 MB/f`, `bda_exact=829, bda_reloc=0, sub_fail=0`).
  - **10-Frame Fidelity (`f1600..f2140`)**: **`MEAN L-R1 = 61.96 dB`** vs `MEAN R1-R2 = 62.16 dB` (`f1600: 99.99 dB`, `f1660: 72.08 dB`, `f1720: 59.82 dB`, `f1780: 58.31 dB`, zero outliers).
