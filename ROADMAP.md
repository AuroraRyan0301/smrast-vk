# SMRast-VK Roadmap

## Completed Foundation (`v5.0.0`)
- [x] **Full Vulkan 1.3 (+ Emulated 1.4) Pure-Compute Graphics ICD**: `VS`, `TCS`, `TES`, `GS`, `Task`/`Mesh` (`VK_EXT_mesh_shader`), and `FS`; 1:1 `CHWTessellator` with deterministic Vulkan patch order; `VK_KHR_fragment_shading_rate` & Bucket A raster/query/blend extensions; zero-`std::regex` `glsl_rewriter`.
- [x] **Pure-Compute Software Ray Tracing**: `VK_KHR_acceleration_structure` (GPU BVH build/refit), `VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_tracing_maintenance1`, and `VK_KHR_deferred_host_operations` (`src/smrast_rt.cpp`) with 64-entry stacks and strict `MonotonicRing` overflow checks.
- [x] **Portable Compute Default & Opt-In Hopper PTX**: Standard Vulkan 1.3 Compute is default on all GPUs (`SMRAST_HOPPER_PTX=1` opts into `sm_90a` PTX 8.2); dead PTX kernels/flags removed; lazy `uber_mega`, parallel init, and CUBIN disk cache added.
- [x] **Multi-Slot Wave Engine & Compute Perf**: Dynamic up to `SM_MAX_RASTER_SLOTS = 28` with VRAM-tiered aux slot sizing & lazy `gs_vert_buf`; specialized `smrast_bin` (`<= 124` VGPRs) + `WG.y` big-triangle striping; fused `VS+FS` quads, `CuRast`, 128-material VisBuf, Mode 4 Tile-SRAM fused blending, and `smrast_occ_fine.comp`.
- [x] **HW Parity & Lossless Overdraw**: Markstein 0-ULP Reverse-Z depth invariance, D24/D16 UNORM quantization, FP16 2×2 blit, `NoPerspective` IPA RTZ, UNORM8 int8 CROP blend, 256 B FS push constants, HelperLane SSBO/BDA/nested-atomic guards, and `SMRAST_STRICT_NO_DROP=1`.
- [x] **ABI-Bucketed Persistent Cache & Warmup**: SHA-256 compiler-ABI-bucketed cache paths, `flock` + `vkMergePipelineCaches` atomic merges, 2 GiB replay parity, `HostQuota`-scaled async pre-compiler, and `smrast_replay --warmup-cache-only`.
- [x] **Cross-GPU Probing & Modular Architecture**: 6 layered static libs (`libsmrast_{trace,sync,spirv,tap,capture,replay}.a`) + C ABI v1, `src/icd/` (29 TUs), `HostQuota`, `vk_caps_probe`, `microprobe_v3` compute VRAM bandwidth probe, and `SmBackendProfile`.
- [x] **Lossless Capture, Replay, Export & Farm**: Explicit layer `.smcl v4.3` (`UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN`, touched-range, write-watch, `SMRAST_REQUIRE_UFFD=1`, zero-Xvfb Headless WSI, GOP32 `zstd --long`), decoupled `q_readback` RGB / GBuffer / Pre-UI / Instance-ID / OpenEXR ZIPS Asset-MRT export (`SMAS02`), and `tools/smrast_farm_scheduler.py` (SQLite WAL leases + VRAM auto-cap).
- [x] **Verification & Governance**: 56-case unit/ASan/UBSan/TSan/`noknobs` CI, 7,500-mutation fuzz smoke, Cat-5 fault injection, `check_env_manifest.py` (264 vars), `make test-vvl`, frozen SMCL v4 contract trace, keyed 4-GPU `bench/baselines.json`, and trusted-`main` `scripts/run_gpu_nightly.sh`.

---

## Next Up (Post-`v5.0.0`)
- [ ] **Replay Long-Trace & Segment-Boundary Fixes**: Deferred `VkDescriptorSet` recycling in `src/replay/exec_descriptors.cpp` for long (>100k-frame) DX11/DXVK traces, explicit tap/present tail flush across discontiguous `--dump-frames` gaps, and `A-B` range syntax for `--dump-frames`.
- [ ] **Mode 4 VGPR Pressure & Remaining SW Bubbles**: Reduce Mode 4 translucent shader register footprint (currently 255 regs/thread in heavy scenes) and shrink remaining small-draw SW serialization bubbles.
- [ ] **Fresh `VK-GL-CTS` Run & Expanded Coverage**: Re-run the 36-module `VK-GL-CTS` baseline on `v5.0.0` (currently `v1.9.0`, `16,432 / 16,432`), and expand into `texture`, `spirv_assembly`, `ray_query`, and `ray_tracing_pipeline`.
- [ ] **Hopper PTX Lifecycle & H20 Host Stack**: Decide whether to keep frozen or remove `src/smrast_hopper_*.cpp` once Mode 4 & cache optimizations settle; validate on newer H20 host drivers/kernels beyond `535.161.08` (`LINEAR+STORAGE`, BAR1/HVV, PDL, fast JIT).
- [ ] **Cross-Vendor & Extension Expansion**: `VK_EXT_descriptor_buffer` compute lowering; full conformance verification on AMD RDNA / MI300X (Wave64) and Intel GPUs; evaluate SPIRV-Tools IR-level lowering passes.
- [ ] **Codebase Simplification**: Continue decomposing remaining large files (`src/replay/tap_driver.cpp`, `src/spirv/parser.cpp`, `src/capture/calllog_state.cpp`, `src/smrast_rt.cpp`, `src/replay/seccmd_recorder.cpp`) and prune obsolete internal `SMRAST_*` knobs.
- [ ] **Diagram Refresh**: Regenerate `docs/figures/*.png` to reflect the `v5.0.0` modular layout.
- [ ] **Upstream Collaboration**: RFCs and interop work with the Mesa / Vulkan open-source community.
