# SmCallLog v3.0 DX12 Capture, Offline Replay & 3-Way Verification Notes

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
5. **120.000 fps Virtual Clock & Frame-Locked 48 kHz Stereo Audio (`src/smrast_vclock_audio.cpp`)**:
   - `LD_PRELOAD` `build/libsmrast_vclock.so` hooks `clock_gettime@@GLIBC_2.17` (scoped strictly to `ntdll.so` callers with `WINE_DISABLE_QPC_TSC=1`, armed on demand via `SMRAST_VCLOCK_ARM_FILE`) and `libpulse.so.0` (`@@PULSE_0`) playback stream pacing, draining exact `48000 / 120 = 400.000` stereo `f32le` samples per frame into `<dir>/audio.pcm` + `audio.json`.

### 4.2 Verified v4.0 Benchmarks & Determinism Analysis

- **Gate A — Same-Backend Native RTX HW Fidelity (`acs_kyoto_v4_120_exact`, 1,968 frames, 1080p High + RTGI)**:
  - Integrity (`--verify`): `DecodeErrors=0`, `PoolMissing=0`, `bda_exact=921/921 (bda_reloc=0)`, `sparse_binds=155/155 (sparse_fail=0)`, `pipe_fail=0`, `sub_fail=0`, `miss_h=0`, `mem_wmiss=0`, `img_fb=0`, `v4(chunks=281508, as=2, qops=35830)`.
  - 2D Menu / Transition frames (`f1000 / f1400 / f1500`): **`R1 vs R2 = inf dB` (`max=0`, 100.0% bit-exact)**; `Live vs R1 = 84.66–inf dB`.
  - 1581 Kyoto 3D (`39` sampled frames `f1580..f1960` on idle GPU 0): `Live vs R1` median `54.82 dB` (up to `71.80 dB`), `R1 vs R2` median `58.95 dB` (up to `80.42 dB`), with `>=20`-delta pixels = `0` across 140+ Kyoto frames (`f1630, f1650..f1740, f1840..f1870`).
  - **Root-cause of residual `R1 vs R2` floor on Blackwell HW**: Scanning all 5,877 SPIR-V shaders in AC Shadows found **276 shaders with integer atomics** (`223` `OpAtomicIAdd`, `107` `OpAtomicOr`, `32` `OpAtomicUMax`, `12` `OpAtomicUMin`, `4` `OpAtomicExchange`, `4` `OpAtomicCompareExchange`, `0` `OpReadClockKHR`). Direct hardware micro-benchmark (`atomicAdd(cnt, 1u)`) on idle RTX PRO 5000 Blackwell proved non-deterministic warp/SM atomic ordering even across identical back-to-back launches (`1` workgroup / 2 warps: `100%` order swap; `256` workgroups: `97.66%` R1≠R2, `42.97%` R2≠R3), manifesting strictly in non-commutative alpha-blended Animus pillars (`f1500`) and single world-space-locked procedural ground scatter pebbles/grass tufts baked at cell load (`f1750..f1790`).
- **Gate B & C — Bidirectional RTX HW ↔ RTX SmRast ↔ Real H20 SmRast Verification**:
  - **Active Ray Tracing (`test_rt_sw`, `BUILD_AS` + `RayQuery`)**: Identical live render hash `3790ce270b897ae5` on Native RTX HW (`5012 MRays/s`) and Real H20 SmRast (`1190 MRays/s`).
    - Recorded on Native RTX HW → replayed on Native RTX HW (`as=4, bda_exact=22, sub_fail=0`), RTX SmRast (`as=4, bda_exact=18, sub_fail=0`), and **Real H20 SmRast** (`as=4, bda_exact=18, sub_fail=0`).
    - Recorded directly on **Real H20 SmRast** → replayed on Real H20 SmRast (`as=4, bda_exact=18, sub_fail=0`) and cross-replayed back on **Native RTX HW** (`as=4, bda_exact=22, sub_fail=0`).
  - **Vulkan 1.3 Dynamic Rendering (`test_vk13_game_features`)**: Recorded directly on Real H20 SmRast → replayed cleanly on both Real H20 SmRast and Native RTX HW (`pipes=2/2, sub_fail=0`).
  - **Real AAA DX12 Kyoto (`acs_kyoto`, 1,392 frames, `pipes=1,313`)**: Replayed with `smrast_replay v4.0` on **Real H20 SmRast** vs **Native RTX HW (`SMRAST_REPLAY_DED_IMG=1`)** → **`42.27 dB` (`MAE = 0.70 / 255`, `bda_exact=559, bda_reloc=0, pipe_fail=0, sub_fail=0`)**.
- **Gate D — 1080p High + RTGI + `120.000 fps` + Frame-Locked 48 kHz Stereo Audio**:
  - 384 locked Kyoto frames (`f1582..f1965`): `dt_ns = [8333333..8333334]` (`mean = 8333333.33 ns` = exact `120.000000 fps`), `aud_cnt = 400` samples/frame on 100% of frames (`rms = 0.02024`, `peak = 0.26740`).
  - Exported 360-frame MP4 (`1920x1080`, `h264`, `120/1 fps`, `3.000000 s`, `aac 48000 Hz stereo`, smooth monotonic motion with zero frame-pacing jitter).
