# Khronos VK-GL-CTS Conformance Baseline Dashboard

> **Status**: Uncertified developer baseline run using official Khronos `VK-GL-CTS` (`deqp-vk`). Passing a subset of CTS cases does **not** constitute official Khronos Vulkan Conformance certification.

## Environment Metadata

| Field | Value |
| :--- | :--- |
| **CTS Version** | `vulkan-cts-1.3.9.2` (official Khronos `VK-GL-CTS`) |
| **SmRast-VK Branch** | `feat/correctness-portability-architecture` |
| **GPU** | `NVIDIA H20` |
| **NVIDIA Driver** | `535.161.08` |
| **Raster Path Mode** | `auto` |
| **Run Date** | `2026-11-29 08:34 UTC` |

## Module Baseline Summary

**Aggregate**: `549` Passed · `3` Failed · `1` NotSupported · `0` Crashes/Timeouts · **Pass Rate (excl. NotSupported): 99.5%**

| Module | CTS Pattern | Total | Pass | Fail | NotSupported | Crash/Timeout | Time | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| API Info (Core & Ext) | `dEQP-VK.api.info.extension_core_versions.*` | 1 | 1 | 0 | 0 | 0 | 0.9s |  |
| API Device Features2 | `dEQP-VK.api.info.get_physical_device_properties2.features.core` | 1 | 1 | 0 | 0 | 0 | 1.0s |  |
| API Buffer Creation | `dEQP-VK.api.buffer.basic.*` | 3 | 2 | 0 | 1 | 0 | 1.2s | `max_size_sparse` NotSupported |
| API Command Buffers | `dEQP-VK.api.command_buffers.allocate_*` | 4 | 4 | 0 | 0 | 0 | 1.2s |  |
| API Copy & Blit (Buffer) | `dEQP-VK.api.copy_and_blit.core.buffer_to_buffer.*` | 4 | 4 | 0 | 0 | 0 | 0.8s |  |
| Draw (Simple & Instanced) | `dEQP-VK.draw.renderpass.simple_draw.*` | 4 | 4 | 0 | 0 | 0 | 0.9s |  |
| Rasterization (Points) | `dEQP-VK.rasterization.primitives.stride_zero.*` | 3 | 3 | 0 | 0 | 0 | 0.9s |  |
| Rasterization (Culling) | `dEQP-VK.rasterization.culling.*` | 43 | 43 | 0 | 0 | 0 | 1.6s |  |
| Pipeline (Blend RGBA8) | `dEQP-VK.pipeline.monolithic.blend.format.r8g8b8a8_unorm.states.color_1mca_1mca_*` | 2 | 2 | 0 | 0 | 0 | 1.1s |  |
| Pipeline (Depth Triangles) | `dEQP-VK.pipeline.monolithic.depth.format.d32_sfloat.compare_ops.triangle_list_always_*` | 18 | 18 | 0 | 0 | 0 | 1.4s | Fixed from 0/18 via depth `CopyImageToBuffer` aspect fix |
| Pipeline (Depth All) | `dEQP-VK.pipeline.monolithic.depth.format.d32_sfloat.compare_ops.*` | 445 | 445 | 0 | 0 | 0 | 13.0s | Fixed from 0/445 via depth `CopyImageToBuffer` aspect fix |
| Pipeline (Stencil D24S8) | `dEQP-VK.pipeline.monolithic.stencil.format.d24_unorm_s8_uint.states.fail_decc.pass_decc.dfail_decc.*` | 8 | 5 | 3 | 0 | 0 | 1.4s | See Known Failures below |
| Shader Execution (GLSL) | `dEQP-VK.glsl.operator.binary_operator.add.mediump_float*` | 8 | 8 | 0 | 0 | 0 | 1.4s |  |
| Synchronization (Fences) | `dEQP-VK.synchronization.smoke.fences*` | 1 | 1 | 0 | 0 | 0 | 1.2s |  |
| Synchronization (Barriers) | `dEQP-VK.synchronization.op.single_queue.binary_semaphore.write_clear_color_image_read_copy_image_to_buffer*` | 7 | 7 | 0 | 0 | 0 | 0.9s |  |
| Compute Shaders (Basic) | `dEQP-VK.compute.pipeline.basic.empty_shader*` | 1 | 1 | 0 | 0 | 0 | 0.9s |  |

## Known Failures & Diagnostics

| Module | Case / Pattern | Status | Notes |
| :--- | :--- | :--- | :--- |
| Pipeline (Stencil D24S8) | `dEQP-VK.pipeline.monolithic.stencil.format.d24_unorm_s8_uint.states.fail_decc.pass_decc.dfail_decc.comp_less` | `Fail` | Image mismatch on decrement-clamp stencil op with `LESS` compare |
| Pipeline (Stencil D24S8) | `dEQP-VK.pipeline.monolithic.stencil.format.d24_unorm_s8_uint.states.fail_decc.pass_decc.dfail_decc.comp_less_or_equal` | `Fail` | Image mismatch on decrement-clamp stencil op with `LESS_OR_EQUAL` compare |
| Pipeline (Stencil D24S8) | `dEQP-VK.pipeline.monolithic.stencil.format.d24_unorm_s8_uint.states.fail_decc.pass_decc.dfail_decc.comp_always` | `Fail` | Image mismatch on decrement-clamp stencil op with `ALWAYS` compare |

## Reproducing This Dashboard

```bash
# 1. Build official Khronos VK-GL-CTS (headless Vulkan target)
bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts vulkan-cts-1.3.9.2

# 2. Run the 16-module baseline and regenerate docs/CTS_DASHBOARD.md
bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md vulkan-cts-1.3.9.2
```
