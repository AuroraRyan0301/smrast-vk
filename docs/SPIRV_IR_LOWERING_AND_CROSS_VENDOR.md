# SmRast-VK: SPIRV-Tools Direct IR Lowering RFC & Cross-Vendor (AMD / Intel) Audit

**Baseline**: `SmRast-VK v5.x` (`main @ cc415b6` + `VK_EXT_descriptor_buffer` support)  
**Date**: 2026-12-21  
**Status**: Engineering RFC & Source-Verified Audit (honest silicon coverage disclosure included)

---

## 1. Executive Summary

This document captures two long-tail architectural investigations for SmRast-VK v5.x:

1. **SPIRV-Tools Direct IR Lowering RFC (§2)**: Quantifies the real CPU cost of the current `SPIRV-Cross -> GLSL text -> libshaderc` shader lowering pipeline (`19,347` LOC across `src/spirv*` and `include/smrast_spirv*.h`), shows empirically that **`libshaderc` reparsing/optimizing the injected compute harness accounts for 99.8% (`54.93 ms` of `55.04 ms`)** of cold FS lowering time while `SPIRV-Cross` is only `0.112 ms` (`0.2%`), and defines a phased, low-risk migration path using **pre-compiled SPIR-V compute harnesses + binary SPIR-V body transforms + `libSPIRV-Tools-link` / `libSPIRV-Tools-opt`**.
2. **Cross-Vendor AMD (CDNA / RDNA) & Intel Arc Audit (§3)**: Audits every compute shader in `shaders/*.comp` (24 kernels), every GLSL lowering emitter in `src/spirv*`, and `src/smrast_caps_profile.cpp` against AMD Wave64/Wave32 and Intel Xe Wave8/16/32 architectural limits (subgroups, shared memory, 64-bit atomics, and NVIDIA-only extensions). **Important transparency note**: the active validation cluster contains NVIDIA GPUs only (RTX 6000D, RTX PRO 5000, RTX A400, H20); **zero live AMD or Intel GPUs were available to run conformance on real silicon**, so §3 lists exact static/code-level readiness and concrete silicon bring-up gates rather than claiming verified non-NVIDIA conformance.

---

## 2. SPIRV-Tools Direct IR Lowering RFC

### 2.1 Current Pipeline & Empirical Cost Breakdown

SmRast-VK currently combines two lowering paradigms across `19,347` lines of code:

- **Direct binary SPIR-V passes (already in production)**:
  - `src/spirv/parser.cpp` (`1,135` LOC), `parser_analysis.cpp` (`1,451` LOC), `parser_wave.cpp` (`1,330` LOC)
  - `src/spirv/asset_mrt_pass.cpp` (`871` LOC): injects Asset/Group/DrawID MRT outputs directly in binary SPIR-V.
  - `src/spirv/taint_bda_pass.cpp` (`1,335` LOC): BDA taint analysis/rewriting directly in binary SPIR-V.
  - `src/smrast_rt_rq.cpp`: lowers `SPV_KHR_ray_query` directly in binary SPIR-V.
  - `sm_lower_msaa_image_to_1x`, `sm_lower_op_copy_logical_spirv`, `sm_lower_wave_a4_spirv`.
- **Text round-trip lowering (VS / TCS / TES / GS / Task / Mesh / FS -> Compute)**:
  - `src/spirv_lower.cpp` (`2,250` LOC), `src/spirv_lower_geom.cpp` (`1,574` LOC), `src/spirv_lower_frag.cpp` (`630` LOC)
  - `src/spirv/glsl_rewriter.cpp` (`2,053` LOC), `frag_lower_{header,shade,mode4,mode5_quad,opaque}.cpp` (`4,708` LOC), `geom_{lower_mesh,tessellator}.cpp` (`1,255` LOC)
  - Flow: `App SPIR-V` -> `SPIRV-Cross (C API)` -> GLSL 460 text -> string-based AST/token rewrites + injected compute rasterizer/blender harness -> `libshaderc` (`glslang` + `SPIRV-Opt`) -> Compute SPIR-V.

#### Measured Stage Breakdown (Uncached, `SMRAST_NO_SHADER_CACHE=1`, Builder x86_64, `N=20` average)

Measured on a representative 3-texture PBR fragment shader with `discard` and 2 MRT outputs (`in = 441` SPIR-V words; `spirv-tools 2025.1~rc1`, `libshaderc 2023.8`, `glslang 15.1.0`):

| Stage | Output Size | Mean Latency | Share / Notes |
| --- | ---: | ---: | --- |
| `SPIRV-Cross` decompile to GLSL 460 | ~1.2 KB text | `0.112 ms` | `0.2%` of total FS Mode-0 lowering |
| `libshaderc` on original unmodified FS GLSL | `441 words` | `1.526 ms` | Baseline small-shader compile |
| **Full `sm_lower_fragment_spirv` (Mode 0)** | **`124,935 words`** | **`55.041 ms`** | **`99.8%` (`54.93 ms`) spent in `libshaderc` parsing & optimizing the ~283x expanded GLSL harness** |
| Direct binary IR: `sm_spirv_patch_fs_append_asset_mrt` | `~490 words` | `0.0199 ms` | **2,765x faster** than text round-trip |
| Direct binary IR: `sm_lower_wave_a4_spirv` | `441 words` | `0.0013 ms` | **42,300x faster** than text round-trip |
| `spvtools::SpirvTools::Validate` on lowered Mode 0 | `124,935 words` | `185.300 ms` | Validation cost scales superlinearly with harness bloat |

#### Key Takeaway

The primary CPU bottleneck of cold lowering is **not `SPIRV-Cross` (`0.112 ms`)** — it is re-parsing and re-optimizing tens of thousands of lines of invariant GLSL compute-harness boilerplate inside `libshaderc` for **every single game pipeline**, inflating a 441-word game shader into `124,935` SPIR-V words before the NVIDIA/Mesa driver even sees it. Text-level rewriting in `glsl_rewriter.cpp` (`2,053` LOC) also creates edge-case fragility (e.g., SPIRV-Cross identifier renaming collisions, nested helper-lane atomic guards, `OpCopyLogical` workarounds, and `gl_BuiltIn_*` leak bugs).

### 2.2 Proposed Direct SPIR-V IR Architecture (Pre-Compiled Harness + Binary Body Transform + `spirv-link`)

All required libraries are already packaged on cluster Ubuntu 24.04 hosts (`libSPIRV-Tools.a`, `libSPIRV-Tools-opt.a`, `libSPIRV-Tools-link.a`, `/usr/include/spirv-tools/{libspirv,linker,optimizer}.hpp`). Rather than a high-risk big-bang rewrite of all 19.3k LOC, SmRast should adopt a **two-part modular SPIR-V IR architecture**:

```text
Build time (once per SmRast ABI):
  harness_fs_{m0,m4,m5}.glsl ──glslang + spirv-opt──▶ pre-optimized harness .spv (Import Linkage: sm_user_fs)

Runtime (per unique game shader):
  App SPIR-V (441..5,000 words)
    ├── 1. Binary SPIR-V Body Transform (~0.05-0.3 ms):
    │      - Change ExecutionModel -> Linkage library function `sm_user_fs(...)`
    │      - Rewrite OpVariable Input/Output/BuiltIn -> function params / private globals
    │      - Rewrite OpKill / OpDemoteToHelperInvocation -> set `sm_discarded = true; return;`
    │      - Rewrite OpImageSampleImplicitLod -> OpImageSampleExplicitLod using quad-subgroup `sm_dFdx/sm_dFdy`
    │      - Guard writable SSBO/Image/Atomic/BDA stores with `!sm_gl_HelperInvocation` directly on SSA instructions
    │      - Rewrite DescriptorSet/Binding decorations (preserving VK_EXT_descriptor_buffer compatibility)
    ├── 2. `spvtools::Link` (`libSPIRV-Tools-link.a`):
    │      - Splice transformed app function into pre-compiled harness `.spv`
    └── 3. Targeted `spvtools::Optimizer` pass pipeline (NOT full -O on harness):
           - `CreateInlineExhaustivePass` (inline `sm_user_fs` into harness callsite)
           - `CreateEliminateDeadFunctionsPass` + `CreateDeadBranchElimPass` + `CreateLocalAccessChainConvertPass`
           - Dead-strip unused MRT/blend/MSAA branches via specialization constants
```

#### Expected Impact

| Dimension | Current (`SPIRV-Cross -> GLSL -> shaderc`) | Proposed (`Binary Transform + Pre-Compiled Harness + spirv-link`) |
| --- | --- | --- |
| Cold CPU lowering per FS | `~55 ms` (small FS) to `200-800 ms` (UE5/Anvil uber-FS) | Est. `2-8 ms` (**5-15x faster**); zero GLSL re-lexing/re-parsing of harness |
| Text-rewrite fragility | High (`glsl_rewriter.cpp` token heuristics on SPIRV-Cross output) | Eliminated for SSA stores/atomics/builtins (exact SPIR-V opcode matching) |
| Lowered SPIR-V size | `~125K` words per Mode-0 FS | Est. `15K-40K` words via dead-branch specialization prior to driver OCG |
| Driver OCG compile speed | Slow on large modules (especially R535) | Faster driver SASS compilation & smaller `pcache` footprint |

### 2.3 Phased Migration Plan & Risk Assessment

| Milestone | Scope | Effort | Risk | Gate |
| --- | --- | --- | --- | --- |
| **M1** | Pre-compile invariant VS harness + direct binary IR VS lowering (`Input` attribute fetch + `gl_Position`/varying export) | ~2 wks | Low | `test_hw_vs_sw_conformance` 17/17 + `test_spirv_exec_diff` 20/20 + WuWa/ACU 0-diff |
| **M2** | Direct binary IR `OpKill`/`OpDemoteToHelperInvocation` + SSA helper-lane side-effect guard (replaces `guard_side_effect_stmts` text pass) | ~1.5 wks | Medium | `fs-ssbo-nested-atomic-guard` + `desc-buffer-gfx-ubo-sampled` 0-diff |
| **M3** | Pre-compiled FS Mode-0 / Mode-5 opaque harness + `spvtools::Link` for standard textures/UBOs/SSBOs (fallback to text path on rare extensions) | ~3 wks | Medium | Full 36-module `VK-GL-CTS 1.3.9.2` (`16,433/16,433`) + 4-game SW parity |
| **M4** | Direct IR implicit-derivative lowering (`OpImageSampleImplicitLod`, `OpDPdx/y`, `OpImageQueryLod`) via quad subgroup intrinsics | ~2 wks | High | Mipmap/anisotropic CTS + WuWa/Mingmo texture LOD PSNR parity |
| **M5** | Mode-4 translucent/blend/interlock + bindless descriptor-heap IR pass | ~2 wks | High | ACU Mode-4 + `nobind-mode4` + `unorm8-int8-blend` 0-diff |
| **M6** | TCS / TES / GS / Task / Mesh direct IR + retire `SPIRV-Cross` & `libshaderc` runtime dependency | ~2-3 wks | Medium | `tess-domain-origin` + `mesh-high-prim-budget` + ACS/Mingmo full sweep |

**Recommendation**: Because Phase 1-2 persistent content-hashed shader caching + `--warmup-cache-only` already amortizes steady-state cold compile to near zero, prioritize **M1 + M2** first (highest correctness/maintainability win per week) and gate **M3-M6** behind an opt-in `SMRAST_DIRECT_SPIRV_IR=1` A/B path until 100% of the 36-module CTS passes on the direct IR backend.

---

## 3. Cross-Vendor Audit: AMD (CDNA / RDNA) & Intel Arc

### 3.1 Verification Honesty Statement

> **Silicon Coverage Disclosure**: All live conformance tests (`VK-GL-CTS 1.3.9.2` 16,433/16,433, 17-case `test_hw_vs_sw_conformance`, 4-game replay) have been executed exclusively on **NVIDIA GPUs** (RTX 6000D `cc=12.0`, RTX PRO 5000 `cc=12.0`, RTX A400 `cc=8.6`, H20 `cc=9.0`). **No live AMD or Intel GPUs are currently present in this cluster.** Everything below is derived from static source inspection of `shaders/*.comp`, `src/spirv*`, `src/icd/*`, and `src/smrast_caps_profile.cpp`, and represents concrete bring-up readiness rather than silicon-verified conformance.

### 3.2 Compute Kernel Audit (`shaders/*.comp`, 24 Kernels)

#### Shared Memory (LDS / SLM) Footprint vs. Vendor Hardware Limits

| Shader | Local Size | Static Shared Mem | AMD RDNA/CDNA (`64 KiB`) | Intel Arc Xe (`32 KiB`) | NVIDIA (`48-227 KiB`) |
| --- | --- | ---: | --- | --- | --- |
| `shaders/smrast_fine.comp` | `16x16` (`256`) | **`29,228 B` (`28.54 KiB`)** | Fits (2 WGs/CU) | **Fits with `3.46 KiB` margin (1 WG/subslice; watch driver spill)** | Fits |
| `shaders/smrast_occ_fine.comp` | `16x16` (`256`) | `13,716 B` (`13.39 KiB`) | Fits (4 WGs/CU) | Fits (2 WGs/subslice) | Fits |
| `shaders/smrast_mdi_compact.comp` | `256` | `3,856 B` (`3.77 KiB`) | Fits | Fits | Fits |
| `shaders/smrast_bin.comp` | `256` | `3,120 B` (`3.05 KiB`) | Fits | Fits | Fits |
| `shaders/smrast_indirect_prep.comp` | `64` | `2,056 B` (`2.01 KiB`) | Fits | Fits | Fits |
| `shaders/smrast_idx_scan.comp` | `256` | `1,412 B` (`1.38 KiB`) | Fits | Fits | Fits |
| `shaders/smrast_hiz_update.comp` | `16x16` | `260 B` (`0.25 KiB`) | Fits | Fits | Fits |
| Remaining 17 kernels | varies | `0 B` | Fits | Fits | Fits |

- **Finding (Positive)**: Zero kernels exceed the Vulkan 1.0 `32 KiB` minimum `maxComputeSharedMemorySize`. However, `smrast_fine.comp` (`28.54 KiB`, driven largely by `shared uint s_m7_tmp[4096]` = `16 KiB`) leaves only `3.46 KiB` headroom on Intel Arc's `32 KiB` SLM; any future `BATCH > 128` increase would break Intel Arc compilation unless guarded by specialization constants.

#### Subgroup / Wave-Size Audit (Wave64 on AMD CDNA, Wave32/64 on RDNA, Wave8/16/32 on Intel Xe)

| Kernel / Emitter | Subgroup Ops Used | Wave32 | Wave64 (MI300X / RDNA) | Wave8/16 (Intel Xe) | Verdict |
| --- | --- | --- | --- | --- | --- |
| `shaders/smrast_fine.comp` | `subgroupOr`, `subgroupElect`, `subgroupMin/Max`, `subgroupAdd/ExclusiveAdd`, `subgroupAny`, `subgroupBallotBitCount(subgroupBallot(...))` | 8 subgroups (`<=32`) | 4 subgroups (`<=32`) | 32 subgroups @ SIMD8 (`<=32`, exact bound!) | **Portable** (`s_warp_zmin[32]`, `s_m7_wsum[32]` sized for up to 32 subgroups; `s_sub[8][4]` indexed by 2D sub-tile coords, not `gl_SubgroupID`) |
| `shaders/smrast_idx_scan.comp` | Uses `gl_SubgroupSize`, `gl_SubgroupID`, `gl_SubgroupInvocationID` dynamically | Portable | Portable | Verify `s_wmin[]` size if SIMD8 (`256/8 = 32` slots) | **Verify `s_wmin` array bound >= 32** |
| `shaders/smrast_mdi_compact.comp` | Uses `gl_SubgroupSize`, `uvec4 bal = subgroupBallot(act_k)` | Portable | Portable (check `.x/.y` handling!) | Portable | **Audit `bal.x` vs `bal.xy` for Wave64** |
| `shaders/smrast_occ_fine.comp` | `subgroupBallotBitCount(subgroupBallot(hit))` | Portable | Portable | Portable | **Portable** |
| `src/spirv/frag_lower_header.cpp` | `subgroupQuadBroadcast`, `subgroupQuadSwapHorizontal/Vertical` (`GL_KHR_shader_subgroup_quad`) | Portable | Portable (requires `VK_SUBGROUP_FEATURE_QUAD_BIT` in Compute!) | Portable (requires `VK_SUBGROUP_FEATURE_QUAD_BIT` in Compute!) | **Requires compute-stage Quad subgroup support** |

### 3.3 Concrete Cross-Vendor Gaps Found in Source

1. **Unconditional `GL_NV_compute_shader_derivatives` in Mesh/Task Lowering (`src/spirv/geom_lower_mesh.cpp:103, 272`)**:
   - Currently emits `#extension GL_NV_compute_shader_derivatives : require` whenever `deriv_mode != 0u`.
   - **Impact**: Fails compilation on AMD RADV/AMDVLK and Intel ANV, which expose `VK_KHR_compute_shader_derivatives` (`GL_KHR_compute_shader_derivatives`), not the legacy NV extension.
   - **Fix**: Emit `GL_KHR_compute_shader_derivatives` when backend supports `VK_KHR_compute_shader_derivatives`, falling back to `GL_NV_compute_shader_derivatives` only on NVIDIA drivers lacking the KHR extension.
2. **Hardcoded `SPV_KHR_* -> SPV_NV_*` Rewrite in `src/spirv/parser_wave.cpp:591, 595`**:
   - Rewrites `SPV_KHR_compute_shader_derivatives -> SPV_NV_compute_shader_derivatives` and `SPV_KHR_cooperative_matrix -> SPV_NV_cooperative_matrix`.
   - **Impact**: Must remain strictly gated by `SM_A4_LOWER_*` mask bitfields driven by backend extension presence (`icd_device.cpp`) so AMD/Intel devices supporting the KHR extensions natively are never rewritten to NV extensions.
3. **Missing Dedicated `INTEL_ARC` Profile in `src/smrast_caps_profile.cpp:434-455`**:
   - `sm_classify_vendor` classifies `vendor_id == 0x8086u` as `SmVendorClass::INTEL_ARC`, and `sm_decode_driver_version` decodes Intel Windows/Mesa versions, **but the `switch (eff_vc)` in `sm_build_backend_profile` has no `case SmVendorClass::INTEL_ARC:`** and falls through to `apply_generic()` (`persistent_wgs = 64` fallback).
   - **Fix**: Add explicit `apply_intel_arc()` with Xe-appropriate `persistent_wgs` scaling, explicit `max_compute_shared_mem <= 32 KiB` guard, and `VK_EXT_subgroup_size_control` (`requiredSubgroupSize = 16` or `32`) to prevent SIMD8 from hitting `s_warp_*[32]` bounds.
4. **64-bit Buffer Atomics Dependency (`GL_EXT_shader_atomic_int64`)**:
   - `smrast_fine.comp` (11 uses), `smrast_bin.comp` (8 uses), `smrast_mdi_compact.comp` (9 uses), and `smrast_rt_*.comp` rely on `shaderBufferInt64Atomics` (used for 64-bit depth+tri_id VisBuf `atomicMin`/`atomicMax`).
   - **Vendor support**: Supported on AMD RDNA2/3/4 (RADV/Mesa 23+) and CDNA (MI210/MI300X), and Intel Arc Alchemist/Battlemage (ANV/Mesa 23+); **NOT supported on older RDNA1 / pre-Xe Gen11 iGPUs**. `sm_probe_device_capabilities` already probes `has_int64_atomics`, and non-int64-atomic devices should fail-closed with a clear diagnostic rather than silently misrendering.
5. **NVIDIA-Only PTX Subsystem (`src/smrast_hopper_*.cpp`)**:
   - Already safely disabled by default (`PTX=0`, `3a42ac3`) and gated by `vendor_id == 0x10DEu && cc_major >= 9u`; **0 lines execute on AMD or Intel**.
6. **Linear+STORAGE Coherence Probe & `VK_EXT_descriptor_buffer`**:
   - The runtime Linear+STORAGE probe (`smrast_raster_engine.cpp`) is vendor-agnostic and safely falls back to `OPTIMAL` + `SyncA2I` if a driver's linear image layout does not alias raw `STORAGE_BUFFER` reads/writes (e.g., DCC/CCS compression on AMD/Intel).
   - The newly implemented `VK_EXT_descriptor_buffer` path (`src/icd/desc_buffer.cpp`) queries all descriptor sizes and `descriptorBufferOffsetAlignment` dynamically via `VkPhysicalDeviceDescriptorBufferPropertiesEXT` and reserves 1 binding slot (`sm_clamp_desc_buf_max_bindings`), making it structurally portable to AMD RADV and Intel ANV (`descriptorBuffer` supported in Mesa 24+).

### 3.4 Concrete Bring-Up Checklist (When AMD / Intel Silicon Becomes Available)

1. **Gate 1 (Capabilities & MicroProbe)**: Verify `smrast_replay --mfr-json` reports `amd-cdna` / `amd-rdna` / `intel-arc`, `subgroup_size`, `has_int64_atomics=1`, `VK_SUBGROUP_FEATURE_QUAD_BIT`, and `maxComputeSharedMemorySize >= 32768`.
2. **Gate 2 (Core Correctness)**: Run `SMRAST_RING_STRICT=1 ./build/test_hw_vs_sw_conformance` (all 17 cases, including `desc-buffer-gfx-ubo-sampled`, `mesh-high-prim-budget`, `tess-domain-origin`), `test_spirv_exec_diff` (`20/20`), `test_lossless_diff` (`6/6`), `test_rt_sw`, and `make test-vvl` (`0` VVL errors).
3. **Gate 3 (Full CTS)**: Run `scripts/run_vk_cts.sh extended` (36 modules, target `100.00%` pass / `0` crash) with `VK_EXT_subgroup_size_control` enforcing Wave32/Wave64 on AMD and Wave16/Wave32 on Intel.
4. **Gate 4 (Driver-Specific Quirks)**: Validate RADV/ANV `Linear+STORAGE` probe result (DCC/CCS interaction), `pcache` merge via `vkMergePipelineCaches`, and `SMRAST_DIRECT_SPIRV_IR` parity.
