// smrast_internal.h — Umbrella header for SmRast-VK ICD internal definitions
// Focused sub-headers live under include/smrast/icd/.
#pragma once
// smrast_internal.h — SmRast-VK v0.3: Vulkan 1.3 Graphics-on-Compute Wrapper ICD for H20 / H100 / MI300X
// Runs 100% on backend VK_QUEUE_COMPUTE_BIT (zero hardware rasterizer, ROP, or RT Core touched!)
// Features: CUDARaster 16x16 binning + CuRast 64-bit atomic VisBuf + cuRE/RetroWarp shared-mem fine rasterizer,
//           MRT (up to 4 Color Attachments + HDR RGBA16F/R11G11B10F/R32F/RGBA32F), GPU-Driven DrawIndirect,
//           Sutherland-Hodgman Near-Plane Clipper, In-Process libshaderc Lowering, Zero-Copy MIT-SHM WSI!

#ifndef VK_USE_PLATFORM_XCB_KHR
#define VK_USE_PLATFORM_XCB_KHR
#endif
#ifndef VK_USE_PLATFORM_XLIB_KHR
#define VK_USE_PLATFORM_XLIB_KHR
#endif
#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>
#include <xcb/shm.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "smrast_flags.h"
#include "smrast_config.h"
#include "smrast/icd/ring_allocator.h"
#include "smrast/icd/barrier_tracker.h"
#include "smrast_batch_plan.h"
#include "smrast_caps.h"
#include "smrast_dispatch.h"
#include "smrast_spirv_ir.h"
#include "smrast_hopper_ptx.h"
#include "smrast_rt.h"

#include "smrast/icd/constants.h"
#include "smrast/icd/backend_fns.h"
#include "smrast/icd/handles.h"
#include "smrast/icd/pipeline.h"
#include "smrast/icd/ubo_structs.h"
#include "smrast/icd/raster_engine.h"
#include "smrast/icd/device.h"
#include "smrast/icd/command_buffer.h"
#include "smrast/icd/lower_meta.h"
