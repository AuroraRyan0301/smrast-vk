# SMRast-VK Architecture

SMRast-VK is an open-source, portable **Graphics-on-Compute Vulkan ICD** that emulates the Vulkan 1.3 (+ emulated 1.4) graphics pipeline entirely on backend `VK_QUEUE_COMPUTE_BIT` queues, targeting any compute-only datacenter GPU (e.g., NVIDIA H20/H100, AMD MI300X) as well as standard desktop GPUs for development and differential testing.

## Layered System Overview

![SMRast-VK System Architecture](docs/figures/architecture_overview.png)

![GPU-Driven Compute Rasterization Pipeline](docs/figures/compute_raster_pipeline.png)

![Dual-Pipeline Dispatch and Cross-Vendor Compute Backends](docs/figures/dual_backend_and_dispatch.png)

```text
Vulkan Applications / DXVK / VKD3D / Headless Simulators
                          │
                          ▼
┌──────────────────────────────────────────────────────────┐
│ 1. Vulkan ICD Frontend (src/smrast_icd.cpp, wsi.cpp)     │
│    API Dispatch · Object Lifecycle · WSI · Sync          │
└─────────────────────────┬────────────────────────────────┘
                          │
        ┌─────────────────┴─────────────────┐
        ▼                                   ▼
┌──────────────────────────────┐  ┌────────────────────────────────┐
│ 2. Shader Compiler & IR      │  │ 3. Correctness-First Dispatch  │
│    (src/spirv_lower.cpp)     │  │    (src/smrast_dispatch.cpp)   │
│    VS/TCS/TES/GS/FS -> CS    │  │    SPIR-V Semantic Analysis    │
│    Persistent VkPipelineCache│  │    Reference vs Optimized Path │
│    4-Thread Async Precompile │  │    0-ULP Markstein Depth Math  │
└──────────────┬───────────────┘  └───────────────┬────────────────┘
               └─────────────────┬────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────┐
│ 4. Compute Raster Engine (src/smrast_raster_engine.cpp,  │
│    shaders/*.comp, src/smrast_hopper_*.cpp)              │
│    - 20-Slot Multi-Pass Wave Engine (WaveVS + WaveRT)    │
│    - Reference Path: Draw-order preserving, safe sync    │
│    - Optimized Path: Fused VS+FS Quads, CuRast, 128-Mat  │
│      Nanite VisBuf, Lossless Overflow Peel, Mode 4       │
│      Tile-SRAM Fused Blend, Hi-Z, Bindless+BDA MegaBatch │
└─────────────────────────┬────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────┐
│ 5. Capability Probing & Backend Profiles                 │
│    (src/smrast_caps.cpp)                                 │
│    Dynamic Queue / Wave / Extension / Feature Detection  │
│    Profiles: H20 · H100 · RTX · MI300X · RDNA · Generic  │
└──────────────────────────────────────────────────────────┘
```

## Correctness-First Dual-Pipeline Dispatch

Every graphics draw call is evaluated by `sm_evaluate_draw_dispatch()` (`include/smrast_dispatch.h`, `src/smrast_dispatch.cpp`) using:
1. **Static SPIR-V IR Semantic Analysis** (`sm_analyze_fragment_spirv()`): inspects the fragment SPIR-V binary word stream in O(N) to detect `OpKill`/`OpDemoteToHelperInvocation`, `FragDepth` writes, `StorageBuffer` writes, `OpImageWrite`, `OpAtomic*`, and fragment invocation interlocks.
2. **Graphics Pipeline State**: blending, logic ops, stencil ops, depth ordering, rasterizer discard, occlusion queries, and indirect draw metadata.

| Mode (`SMRAST_RASTER_PATH`) | Behavior |
| :--- | :--- |
| `auto` (default) | Correctness-first: routes fragment side-effects, interlocks, complex stencil, logic ops, and non-batchable draws to the ordered Reference Path; routes provably safe opaque/depth-ordered draws to the Optimized Path (Visibility Buffer + Mega-Batch + Hi-Z + Persistent Work-Stealing). |
| `reference` | Forces strict draw-order preserving single-draw execution with conservative barriers, disabling Mega-Batching, Hi-Z culling, and Persistent Work-Stealing. Used for debugging and as the ground truth for differential testing. |
| `optimized` | Forces the aggressive optimized path for performance comparison and differential verification. |

## Dynamic Capability Probing & Cross-Vendor Profiles

`sm_probe_device_capabilities()` and `sm_build_backend_profile()` (`include/smrast_caps.h`, `src/smrast_caps.cpp`) eliminate hardcoded Hopper/H20 assumptions:
- Dynamically selects a dedicated `VK_QUEUE_COMPUTE_BIT` queue family, falling back to shared `GRAPHICS|COMPUTE` queue families on consumer GPUs.
- Probes subgroup/wave size (Wave32 vs Wave64), 64-bit buffer atomics, Buffer Device Address, Descriptor Indexing, Push Descriptors, and Robustness2 before requesting extensions or enabling fast paths.
- Supports runtime overrides for cross-GPU development and degradation testing:
  - `SMRAST_PROFILE=auto|h20|h100|rtx|mi300x|rdna|generic`
  - `SMRAST_RASTER_PATH=auto|reference|optimized`
  - `SMRAST_PERSISTENT_WGS=<16..1024>`
  - `SMRAST_DISABLE_BINDLESS=1`, `SMRAST_DISABLE_BDA=1`, `SMRAST_DISABLE_LINEAR_ALIAS=1`, `SMRAST_NO_PERSISTENT=1`
  - `SMRAST_DEBUG_CAPS=1`, `SMRAST_DEBUG_DISPATCH=1`
