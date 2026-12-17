# Khronos VK-GL-CTS Conformance Baseline Dashboard

> **Status**: Uncertified developer baseline run using official Khronos `VK-GL-CTS` (`deqp-vk`). Passing a subset of CTS cases does **not** constitute official Khronos Vulkan Conformance certification. Both 100%-passing modules and known partial-pass subsystems are reported transparently below.

> **`v5.0.0` note (`2026-12-17`)**: The results below are from **`v1.9.0` (`e77d6ec`, 2026-11-30)** on NVIDIA H20 and have not yet been re-run on `v5.0.0`; numbers are preserved verbatim pending a fresh run.

## Environment Metadata

| Field | Value |
| :--- | :--- |
| **CTS Version** | `vulkan-cts-1.3.9.2` (official Khronos `VK-GL-CTS`) |
| **Suite Scope** | `extended` (36 core modules, `16,442` total cases, `713.3s`) |
| **SmRast-VK Commit** | `v1.9.0` (`e77d6ec` — Hopper `sm_90a` PTX 8.2 backend + 1-dispatch fused `VS+FS` quads + L2 index-scan cache + VS BDA & 10-binding bindless heap + coalesced deferred lighting PTX + hybrid 1-CTA `FusedIP` + per-lane async DAG, zero-regression 36-module `16,432/16,432` validation) |
| **GPU** | `NVIDIA H20` |
| **NVIDIA Driver** | `535.161.08` |
| **Raster Path Mode** | `auto` (Hopper PTX 8.2 + Fused `VS+FS` Quads + VS BDA + 10-Binding Bindless + Deferred Lighting Coalescing active) |
| **Run Date** | `2026-11-30 08:28 UTC` |

## Module Baseline Summary

**Aggregate**: `16,432` Passed · `0` Failed · `10` NotSupported · `0` Crashes/Timeouts · **Pass Rate (excl. NotSupported): 100.00%**

> **Coverage Composition Disclosure (Important)**: Total CTS case counts are heavily weighted by combinatorial state-matrix modules and should **not** be equated directly to full Vulkan specification breadth:
> - **Stencil state-matrix modules (3 modules)**: `12,288` passed (`74.8%` of total passed cases — `4,096` each for `S8_UINT`, `D24_UNORM_S8_UINT`, `D32_SFLOAT_S8_UINT`).
> - **Non-Stencil modules (33 modules)**: `4,144` passed (`25.2%` of total passed cases — depth compare ops `1,780`, vertex input `428`, indirect draw `358`, blend `298`, clipping `256`, rasterization `337`, GLSL/derivatives `252`, API/renderpass/dynamic rendering/GS/tess/compute/sync `435`).
> - **Areas requiring broader future CTS expansion**: complex SPIR-V control-flow & memory-model stress, multi-queue concurrent synchronization, resource lifetime edge cases, and complex descriptor-set/BDA combinations. Targeted hardening coverage for these high-risk areas is tracked alongside CTS in [`bench/test_audit_hardening.cpp`](../bench/test_audit_hardening.cpp) (run via `scripts/run_conformance_suite.sh`).

| Module | CTS Pattern | Total | Pass | Fail | NotSupported | Crash | Pass Rate | Time | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| API Info (Core & Ext) | `dEQP-VK.api.info.extension_core_versions.*` | 1 | 1 | 0 | 0 | 0 | 100.0% | 2.8s |  |
| API Device Features2 (All) | `dEQP-VK.api.info.get_physical_device_properties2.features.*` | 143 | 142 | 0 | 1 | 0 | 100.0% | 12.0s |  |
| API Buffer Creation | `dEQP-VK.api.buffer.basic.*` | 3 | 2 | 0 | 1 | 0 | 100.0% | 3.0s |  |
| API Command Buffers | `dEQP-VK.api.command_buffers.allocate_*` | 4 | 4 | 0 | 0 | 0 | 100.0% | 3.3s |  |
| API Copy & Blit (Buffer) | `dEQP-VK.api.copy_and_blit.core.buffer_to_buffer.*` | 4 | 4 | 0 | 0 | 0 | 100.0% | 2.8s |  |
| Draw (Simple & Instanced) | `dEQP-VK.draw.renderpass.simple_draw.*` | 4 | 4 | 0 | 0 | 0 | 100.0% | 3.3s |  |
| Draw (Indirect Draw All) | `dEQP-VK.draw.renderpass.indirect_draw.*` | 358 | 358 | 0 | 0 | 0 | 100.0% | 12.5s |  |
| Draw (Dynamic Rendering Simple) | `dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.simple_draw.*` | 4 | 4 | 0 | 0 | 0 | 100.0% | 2.8s |  |
| Dynamic Rendering (Basic+Resume) | `dEQP-VK.dynamic_rendering.primary_cmd_buff.basic.*` | 15 | 15 | 0 | 0 | 0 | 100.0% | 8.3s |  |
| RenderPass (RGBA8 Subpasses) | `dEQP-VK.renderpass.dedicated_allocation.formats.r8g8b8a8_unorm.*` | 81 | 81 | 0 | 0 | 0 | 100.0% | 7.3s |  |
| RenderPass (Load/Store Op None) | `dEQP-VK.renderpass.suballocation.load_store_op_none.*` | 55 | 55 | 0 | 0 | 0 | 100.0% | 5.5s |  |
| Pipeline (Vertex Input All Single) | `dEQP-VK.pipeline.monolithic.vertex_input.single_attribute.*` | 428 | 428 | 0 | 0 | 0 | 100.0% | 28.5s |  |
| Pipeline (Blend RGBA8 All) | `dEQP-VK.pipeline.monolithic.blend.format.r8g8b8a8_unorm.states.*` | 100 | 100 | 0 | 0 | 0 | 100.0% | 8.0s |  |
| Pipeline (Blend RGBA16F All) | `dEQP-VK.pipeline.monolithic.blend.format.r16g16b16a16_sfloat.states.*` | 100 | 100 | 0 | 0 | 0 | 100.0% | 8.0s |  |
| Pipeline (Blend Dual-Source RGBA8) | `dEQP-VK.pipeline.monolithic.blend.dual_source.format.r8g8b8a8_unorm.*` | 98 | 98 | 0 | 0 | 0 | 100.0% | 13.5s |  |
| Pipeline (Depth D16_UNORM All) | `dEQP-VK.pipeline.monolithic.depth.format.d16_unorm.compare_ops.*` | 445 | 445 | 0 | 0 | 0 | 100.0% | 16.3s |  |
| Pipeline (Depth D24S8 All) | `dEQP-VK.pipeline.monolithic.depth.format.d24_unorm_s8_uint.compare_ops.*` | 445 | 445 | 0 | 0 | 0 | 100.0% | 15.8s |  |
| Pipeline (Depth D32_SFLOAT All) | `dEQP-VK.pipeline.monolithic.depth.format.d32_sfloat.compare_ops.*` | 445 | 445 | 0 | 0 | 0 | 100.0% | 15.5s |  |
| Pipeline (Depth D32FS8 All) | `dEQP-VK.pipeline.monolithic.depth.format.d32_sfloat_s8_uint.compare_ops.*` | 445 | 445 | 0 | 0 | 0 | 100.0% | 18.8s |  |
| Pipeline (Stencil S8_UINT Full) | `dEQP-VK.pipeline.monolithic.stencil.format.s8_uint.states.*` | 4096 | 4096 | 0 | 0 | 0 | 100.0% | 166.1s |  |
| Pipeline (Stencil D24S8 Full) | `dEQP-VK.pipeline.monolithic.stencil.format.d24_unorm_s8_uint.states.*` | 4096 | 4096 | 0 | 0 | 0 | 100.0% | 131.2s |  |
| Pipeline (Stencil D32FS8 Full) | `dEQP-VK.pipeline.monolithic.stencil.format.d32_sfloat_s8_uint.states.*` | 4096 | 4096 | 0 | 0 | 0 | 100.0% | 131.3s |  |
| Rasterization (Fill Rules) | `dEQP-VK.rasterization.fill_rules.*` | 5 | 5 | 0 | 0 | 0 | 100.0% | 4.0s |  |
| Rasterization (Culling) | `dEQP-VK.rasterization.culling.*` | 43 | 43 | 0 | 0 | 0 | 100.0% | 4.0s |  |
| Rasterization (Primitives) | `dEQP-VK.rasterization.primitives.*` | 219 | 211 | 0 | 8 | 0 | 100.0% | 14.0s |  |
| Rasterization (Flatshading) | `dEQP-VK.rasterization.flatshading.*` | 15 | 15 | 0 | 0 | 0 | 100.0% | 4.0s |  |
| Rasterization (Provoking Vertex) | `dEQP-VK.rasterization.provoking_vertex.*` | 63 | 63 | 0 | 0 | 0 | 100.0% | 4.0s |  |
| Clipping (User Clip/Cull Dist) | `dEQP-VK.clipping.user_defined.*` | 256 | 256 | 0 | 0 | 0 | 100.0% | 12.3s |  |
| Geometry Shaders (Basic) | `dEQP-VK.geometry.basic.*` | 16 | 16 | 0 | 0 | 0 | 100.0% | 4.8s |  |
| Tessellation (Primitive Discard) | `dEQP-VK.tessellation.primitive_discard.*` | 44 | 44 | 0 | 0 | 0 | 100.0% | 5.0s |  |
| GLSL (Binary Add Operators) | `dEQP-VK.glsl.operator.binary_operator.add.*` | 120 | 120 | 0 | 0 | 0 | 100.0% | 11.8s |  |
| GLSL (Derivatives dFdx/dFdy/fw) | `dEQP-VK.glsl.derivate.*.fbo_float.*` | 132 | 132 | 0 | 0 | 0 | 100.0% | 10.5s |  |
| Query Pool (Occlusion Basic) | `dEQP-VK.query_pool.occlusion_query.basic_*` | 2 | 2 | 0 | 0 | 0 | 100.0% | 3.0s |  |
| Synchronization (Smoke+Barriers) | `dEQP-VK.synchronization.smoke.*` | 3 | 3 | 0 | 0 | 0 | 100.0% | 7.8s |  |
| Synchronization (Sem+Copy) | `dEQP-VK.synchronization.op.single_queue.binary_semaphore.write_clear_color_image_read_copy_image_to_buffer*` | 7 | 7 | 0 | 0 | 0 | 100.0% | 2.8s |  |
| Compute Shaders (Basic All) | `dEQP-VK.compute.pipeline.basic.*` | 51 | 51 | 0 | 0 | 0 | 100.0% | 9.3s |  |

## Sampled Known Failures & Open Work Items

Up to 3 representative failing cases per non-100% module are listed below for transparent engineering triage:

No failures or crashes observed in the evaluated slices.

### Remaining 10 Unavoidable Spec / Backend-Driver `NotSupported` Cases (`0` Solvable NS Remaining)

All `235` previously solvable `NotSupported` cases (`D16_UNORM_S8_UINT`, dedicated compute-only queue family `qf[1]`, `*_SRGB` & `storageInputOutput16`/FP16 vertex attributes, and full `VK_EXT_line_rasterization` / `VK_KHR_line_rasterization`) now **PASS (`16,432 / 16,432`)**. The only `10` remaining `NotSupported` results are mandated by the Vulkan 1.3 specification or backend hardware/driver capability limits:

- **`8` in `dEQP-VK.rasterization.primitives.*` (`non_strict`)**: Vulkan specification mutual exclusion — `SmRast-VK` reports `limits.strictLines = VK_TRUE`.
- **`1` in `dEQP-VK.api.buffer.basic.max_size`**: Vulkan 1.3 (`VK_KHR_maintenance4`) mandates `NotSupported` when allocation size exceeds `maxBufferSize`.
- **`1` in `dEQP-VK.api.info.get_physical_device_properties2.features.*`**: `VK_KHR_shader_subgroup_rotate` is not exposed by the underlying NVIDIA `535.161.08` compute backend driver.

## Reproducing This Dashboard

```bash
# 1. Build official Khronos VK-GL-CTS (headless Vulkan target)
bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts vulkan-cts-1.3.9.2

# 2. Run the full 36-module Core Graphics & Compute suite (or pass --quick for the 16-module smoke check)
bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md vulkan-cts-1.3.9.2
```
