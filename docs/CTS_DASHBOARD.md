# Khronos VK-GL-CTS Conformance Baseline Dashboard

> **Status**: Uncertified developer baseline run using official Khronos `VK-GL-CTS` (`deqp-vk`). Passing a subset of CTS cases does **not** constitute official Khronos Vulkan Conformance certification. Both 100%-passing modules and known partial-pass subsystems are reported transparently below.

## Environment Metadata

| Field | Value |
| :--- | :--- |
| **CTS Version** | `vulkan-cts-1.3.9.2` (official Khronos `VK-GL-CTS`) |
| **Suite Scope** | `extended` (36 core modules, `16,442` total cases, `499.7s`) |
| **SmRast-VK Commit** | `main (v1.4.0)` |
| **GPU** | `NVIDIA H20` |
| **NVIDIA Driver** | `535.161.08` |
| **Raster Path Mode** | `auto` |
| **Run Date** | `2026-11-29 09:36 UTC` |

## Module Baseline Summary

**Aggregate**: `15,905` Passed · `292` Failed · `245` NotSupported · `0` Crashes/Timeouts · **Pass Rate (excl. NotSupported): 98.20%**

| Module | CTS Pattern | Total | Pass | Fail | NotSupported | Crash | Pass Rate | Time | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| API Info (Core & Ext) | `dEQP-VK.api.info.extension_core_versions.*` | 1 | 1 | 0 | 0 | 0 | 100.0% | 1.0s |  |
| API Device Features2 (All) | `dEQP-VK.api.info.get_physical_device_properties2.features.*` | 143 | 142 | 0 | 1 | 0 | 100.0% | 3.5s |  |
| API Buffer Creation | `dEQP-VK.api.buffer.basic.*` | 3 | 2 | 0 | 1 | 0 | 100.0% | 1.3s |  |
| API Command Buffers | `dEQP-VK.api.command_buffers.allocate_*` | 4 | 4 | 0 | 0 | 0 | 100.0% | 1.3s |  |
| API Copy & Blit (Buffer) | `dEQP-VK.api.copy_and_blit.core.buffer_to_buffer.*` | 4 | 4 | 0 | 0 | 0 | 100.0% | 1.0s |  |
| Draw (Simple & Instanced) | `dEQP-VK.draw.renderpass.simple_draw.*` | 4 | 4 | 0 | 0 | 0 | 100.0% | 1.5s |  |
| Draw (Indirect Draw All) | `dEQP-VK.draw.renderpass.indirect_draw.*` | 358 | 358 | 0 | 0 | 0 | 100.0% | 10.8s |  |
| Draw (Dynamic Rendering Simple) | `dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.simple_draw.*` | 4 | 4 | 0 | 0 | 0 | 100.0% | 1.0s |  |
| Dynamic Rendering (Basic+Resume) | `dEQP-VK.dynamic_rendering.primary_cmd_buff.basic.*` | 15 | 15 | 0 | 0 | 0 | 100.0% | 3.0s |  |
| RenderPass (RGBA8 Subpasses) | `dEQP-VK.renderpass.dedicated_allocation.formats.r8g8b8a8_unorm.*` | 81 | 45 | 36 | 0 | 0 | 55.6% | 2.5s |  |
| RenderPass (Load/Store Op None) | `dEQP-VK.renderpass.suballocation.load_store_op_none.*` | 55 | 34 | 9 | 12 | 0 | 79.1% | 2.0s |  |
| Pipeline (Vertex Input All Single) | `dEQP-VK.pipeline.monolithic.vertex_input.single_attribute.*` | 428 | 378 | 0 | 50 | 0 | 100.0% | 7.0s |  |
| Pipeline (Blend RGBA8 All) | `dEQP-VK.pipeline.monolithic.blend.format.r8g8b8a8_unorm.states.*` | 100 | 100 | 0 | 0 | 0 | 100.0% | 3.3s |  |
| Pipeline (Blend RGBA16F All) | `dEQP-VK.pipeline.monolithic.blend.format.r16g16b16a16_sfloat.states.*` | 100 | 100 | 0 | 0 | 0 | 100.0% | 6.5s |  |
| Pipeline (Blend Dual-Source RGBA8) | `dEQP-VK.pipeline.monolithic.blend.dual_source.format.r8g8b8a8_unorm.*` | 98 | 98 | 0 | 0 | 0 | 100.0% | 3.5s |  |
| Pipeline (Depth D16_UNORM All) | `dEQP-VK.pipeline.monolithic.depth.format.d16_unorm.compare_ops.*` | 445 | 445 | 0 | 0 | 0 | 100.0% | 12.5s |  |
| Pipeline (Depth D24S8 All) | `dEQP-VK.pipeline.monolithic.depth.format.d24_unorm_s8_uint.compare_ops.*` | 445 | 445 | 0 | 0 | 0 | 100.0% | 13.0s |  |
| Pipeline (Depth D32_SFLOAT All) | `dEQP-VK.pipeline.monolithic.depth.format.d32_sfloat.compare_ops.*` | 445 | 445 | 0 | 0 | 0 | 100.0% | 12.5s |  |
| Pipeline (Depth D32FS8 All) | `dEQP-VK.pipeline.monolithic.depth.format.d32_sfloat_s8_uint.compare_ops.*` | 445 | 445 | 0 | 0 | 0 | 100.0% | 19.3s |  |
| Pipeline (Stencil S8_UINT Full) | `dEQP-VK.pipeline.monolithic.stencil.format.s8_uint.states.*` | 4096 | 4096 | 0 | 0 | 0 | 100.0% | 111.5s |  |
| Pipeline (Stencil D24S8 Full) | `dEQP-VK.pipeline.monolithic.stencil.format.d24_unorm_s8_uint.states.*` | 4096 | 4096 | 0 | 0 | 0 | 100.0% | 122.8s |  |
| Pipeline (Stencil D32FS8 Full) | `dEQP-VK.pipeline.monolithic.stencil.format.d32_sfloat_s8_uint.states.*` | 4096 | 4096 | 0 | 0 | 0 | 100.0% | 118.5s |  |
| Rasterization (Fill Rules) | `dEQP-VK.rasterization.fill_rules.*` | 5 | 5 | 0 | 0 | 0 | 100.0% | 3.0s |  |
| Rasterization (Culling) | `dEQP-VK.rasterization.culling.*` | 43 | 43 | 0 | 0 | 0 | 100.0% | 4.3s |  |
| Rasterization (Primitives) | `dEQP-VK.rasterization.primitives.*` | 219 | 19 | 20 | 180 | 0 | 48.7% | 3.8s |  |
| Rasterization (Flatshading) | `dEQP-VK.rasterization.flatshading.*` | 15 | 4 | 11 | 0 | 0 | 26.7% | 2.3s |  |
| Rasterization (Provoking Vertex) | `dEQP-VK.rasterization.provoking_vertex.*` | 63 | 20 | 43 | 0 | 0 | 31.7% | 1.8s |  |
| Clipping (User Clip/Cull Dist) | `dEQP-VK.clipping.user_defined.*` | 256 | 88 | 168 | 0 | 0 | 34.4% | 4.8s |  |
| Geometry Shaders (Basic) | `dEQP-VK.geometry.basic.*` | 16 | 14 | 2 | 0 | 0 | 87.5% | 3.0s |  |
| Tessellation (Primitive Discard) | `dEQP-VK.tessellation.primitive_discard.*` | 44 | 44 | 0 | 0 | 0 | 100.0% | 2.8s |  |
| GLSL (Binary Add Operators) | `dEQP-VK.glsl.operator.binary_operator.add.*` | 120 | 120 | 0 | 0 | 0 | 100.0% | 4.3s |  |
| GLSL (Derivatives dFdx/dFdy/fw) | `dEQP-VK.glsl.derivate.*.fbo_float.*` | 132 | 129 | 3 | 0 | 0 | 97.7% | 3.5s |  |
| Query Pool (Occlusion Basic) | `dEQP-VK.query_pool.occlusion_query.basic_*` | 2 | 2 | 0 | 0 | 0 | 100.0% | 1.0s |  |
| Synchronization (Smoke+Barriers) | `dEQP-VK.synchronization.smoke.*` | 3 | 3 | 0 | 0 | 0 | 100.0% | 2.5s |  |
| Synchronization (Sem+Copy) | `dEQP-VK.synchronization.op.single_queue.binary_semaphore.write_clear_color_image_read_copy_image_to_buffer*` | 7 | 7 | 0 | 0 | 0 | 100.0% | 1.5s |  |
| Compute Shaders (Basic All) | `dEQP-VK.compute.pipeline.basic.*` | 51 | 50 | 0 | 1 | 0 | 100.0% | 2.3s |  |

## Sampled Known Failures & Open Work Items

Up to 3 representative failing cases per non-100% module are listed below for transparent engineering triage:

| Module | Representative Case / Pattern | Status |
| :--- | :--- | :--- |
| RenderPass (RGBA8 Subpasses) | `dEQP-VK.renderpass.dedicated_allocation.formats.r8g8b8a8_unorm.input.clear.store.draw` | `Fail` |
| RenderPass (RGBA8 Subpasses) | `dEQP-VK.renderpass.dedicated_allocation.formats.r8g8b8a8_unorm.input.clear.store.self_dep_draw` | `Fail` |
| RenderPass (RGBA8 Subpasses) | `dEQP-VK.renderpass.dedicated_allocation.formats.r8g8b8a8_unorm.input.clear.store.clear_draw` | `Fail` |
| RenderPass (Load/Store Op None) | `dEQP-VK.renderpass.suballocation.load_store_op_none.color_load_op_load_store_op_none` | `Fail` |
| RenderPass (Load/Store Op None) | `dEQP-VK.renderpass.suballocation.load_store_op_none.color_load_op_none_store_op_dontcare` | `Fail` |
| RenderPass (Load/Store Op None) | `dEQP-VK.renderpass.suballocation.load_store_op_none.color_load_op_none_store_op_none_resolve` | `Fail` |
| Rasterization (Primitives) | `dEQP-VK.rasterization.primitives.no_stipple.triangles` | `Fail` |
| Rasterization (Primitives) | `dEQP-VK.rasterization.primitives.no_stipple.triangle_strip` | `Fail` |
| Rasterization (Primitives) | `dEQP-VK.rasterization.primitives.no_stipple.triangle_fan` | `Fail` |
| Rasterization (Flatshading) | `dEQP-VK.rasterization.flatshading.triangles` | `Fail` |
| Rasterization (Flatshading) | `dEQP-VK.rasterization.flatshading.triangle_strip` | `Fail` |
| Rasterization (Flatshading) | `dEQP-VK.rasterization.flatshading.triangle_fan` | `Fail` |
| Rasterization (Provoking Vertex) | `dEQP-VK.rasterization.provoking_vertex.draw.default.triangle_list_with_adjacency` | `Fail` |
| Rasterization (Provoking Vertex) | `dEQP-VK.rasterization.provoking_vertex.draw.default.triangle_strip_with_adjacency` | `Fail` |
| Rasterization (Provoking Vertex) | `dEQP-VK.rasterization.provoking_vertex.draw.first.triangle_list_with_adjacency` | `Fail` |
| Clipping (User Clip/Cull Dist) | `dEQP-VK.clipping.user_defined.clip_distance.vert_tess.1` | `Fail` |
| Clipping (User Clip/Cull Dist) | `dEQP-VK.clipping.user_defined.clip_distance.vert_tess.1_fragmentshader_read` | `Fail` |
| Clipping (User Clip/Cull Dist) | `dEQP-VK.clipping.user_defined.clip_distance.vert_tess.2` | `Fail` |
| Geometry Shaders (Basic) | `dEQP-VK.geometry.basic.primitive_id_in_restarted` | `Fail` |
| Geometry Shaders (Basic) | `dEQP-VK.geometry.basic.primitive_id` | `Fail` |
| GLSL (Derivatives dFdx/dFdy/fw) | `dEQP-VK.glsl.derivate.fwidth.fbo_float.vec4_highp` | `Fail` |
| GLSL (Derivatives dFdx/dFdy/fw) | `dEQP-VK.glsl.derivate.fwidthfine.fbo_float.vec4_highp` | `Fail` |
| GLSL (Derivatives dFdx/dFdy/fw) | `dEQP-VK.glsl.derivate.fwidthcoarse.fbo_float.vec4_highp` | `Fail` |

## Reproducing This Dashboard

```bash
# 1. Build official Khronos VK-GL-CTS (headless Vulkan target)
bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts vulkan-cts-1.3.9.2

# 2. Run the full 36-module Core Graphics & Compute suite (or pass --quick for the 16-module smoke check)
bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md vulkan-cts-1.3.9.2
```
