// smrast_icd.cpp — SmRast-VK: Complete Vulkan 1.3 Graphics-on-Compute Wrapper ICD for H20 / H100 / MI300X
// Drop-in ICD (VK_ICD_FILENAMES=smrast_icd.json) that executes 100% of graphics rendering via
// GPU Compute Shaders on the backend's pure VK_QUEUE_COMPUTE_BIT queue (qf[2] on NVIDIA H20),
// while passing Compute Shaders, HBM3 Memory, Buffers, Hardware Textures/Samplers, and DMA straight through!

#include "smrast_internal.h"
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>

bool g_sm_prof_en = false;
bool g_sm_diag_en = false;
SmProfCounters g_sm_prof;
static inline uint64_t sm_prof_now_us() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

static std::atomic<uint32_t> g_sm_trace_cnt{0};
std::atomic<int> g_sm_xray_frames{0};
static bool g_sm_xray_env = false;
static bool g_sm_xray_quiet = false;
static std::atomic<uint32_t> g_sm_comp_pipe_seq{0};

// Lightweight on-demand GPU Timestamp Profiler (active ONLY when SMRAST_XRAY=1 + trigger file!)
struct SmXrayGpuEvt {
    uint32_t q0 = 0, q1 = 0;
    uint8_t  cat = 0; // 0=Draw3D, 1=DrawInd, 2=DrawQuad, 3=AppCS, 4=SyncA2I, 5=SyncI2A, 6=Clear, 7=SubStage
    char     desc[112] = {0};
};
struct SmXrayGpuState {
    std::mutex mtx;
    VkQueryPool qp = VK_NULL_HANDLE;
    VkDevice qp_dev = VK_NULL_HANDLE;
    PFN_vkCreateQueryPool       pfnCreateQP = nullptr;
    PFN_vkCmdResetQueryPool     pfnResetQP = nullptr;
    PFN_vkCmdWriteTimestamp     pfnWriteTS = nullptr;
    PFN_vkGetQueryPoolResults   pfnGetQPR = nullptr;
    uint32_t next_q = 0;
    size_t   dump_start_evt = 0;
    static constexpr uint32_t MAX_Q = 16384;
    std::vector<SmXrayGpuEvt> evts;
};
static SmXrayGpuState g_xray_gpu;

static void sm_xray_gpu_ensure(SmDevice* dev) {
    if (g_xray_gpu.qp && g_xray_gpu.qp_dev == dev->real_dev) return;
    auto gdpa = dev->pd->inst->fn.GetDeviceProcAddr;
    g_xray_gpu.pfnCreateQP = (PFN_vkCreateQueryPool)gdpa(dev->real_dev, "vkCreateQueryPool");
    g_xray_gpu.pfnResetQP  = (PFN_vkCmdResetQueryPool)gdpa(dev->real_dev, "vkCmdResetQueryPool");
    g_xray_gpu.pfnWriteTS  = (PFN_vkCmdWriteTimestamp)gdpa(dev->real_dev, "vkCmdWriteTimestamp");
    g_xray_gpu.pfnGetQPR   = (PFN_vkGetQueryPoolResults)gdpa(dev->real_dev, "vkGetQueryPoolResults");
    if (!g_xray_gpu.pfnCreateQP || !g_xray_gpu.pfnResetQP || !g_xray_gpu.pfnWriteTS || !g_xray_gpu.pfnGetQPR) return;
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, SmXrayGpuState::MAX_Q, 0};
    if (g_xray_gpu.pfnCreateQP(dev->real_dev, &qci, nullptr, &g_xray_gpu.qp) == VK_SUCCESS) {
        g_xray_gpu.qp_dev = dev->real_dev;
        g_xray_gpu.next_q = 0;
        g_xray_gpu.evts.clear();
    }
}

struct SmXrayGpuScope {
    SmCommandBuffer* scb = nullptr;
    uint32_t q1 = UINT32_MAX;
    SmXrayGpuScope(SmCommandBuffer* cb, uint8_t cat, const char* fmt, ...) {
        if (!cb || g_sm_xray_frames.load(std::memory_order_relaxed) <= 0) return;
        std::lock_guard<std::mutex> lk(g_xray_gpu.mtx);
        sm_xray_gpu_ensure(cb->dev);
        if (!g_xray_gpu.qp || g_xray_gpu.next_q + 2 > SmXrayGpuState::MAX_Q) return;
        uint32_t q0 = g_xray_gpu.next_q;
        g_xray_gpu.next_q += 2;
        SmXrayGpuEvt ev{}; ev.q0 = q0; ev.q1 = q0 + 1; ev.cat = cat;
        va_list ap; va_start(ap, fmt); vsnprintf(ev.desc, sizeof(ev.desc), fmt, ap); va_end(ap);
        g_xray_gpu.evts.push_back(ev);
        g_xray_gpu.pfnResetQP(cb->real_cb, g_xray_gpu.qp, q0, 2);
        g_xray_gpu.pfnWriteTS(cb->real_cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_xray_gpu.qp, q0);
        scb = cb; q1 = q0 + 1;
    }
    ~SmXrayGpuScope() {
        if (scb && q1 != UINT32_MAX && g_xray_gpu.pfnWriteTS && g_xray_gpu.qp) {
            g_xray_gpu.pfnWriteTS(scb->real_cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_xray_gpu.qp, q1);
        }
    }
};

static void sm_xray_gpu_dump(SmDevice* dev, bool final_frame = true) {
    std::lock_guard<std::mutex> lk(g_xray_gpu.mtx);
    if (!g_xray_gpu.qp || g_xray_gpu.next_q == 0 || g_xray_gpu.dump_start_evt >= g_xray_gpu.evts.size()) return;
    const size_t e0 = 0;
    const size_t e1 = g_xray_gpu.evts.size();
    if (!final_frame) return; // wait until final captured frame so pipelined CBs from frame 1..2 are 100% executed!
    std::vector<uint64_t> res(g_xray_gpu.next_q * 2, 0);
    VkResult r = g_xray_gpu.pfnGetQPR(dev->real_dev, g_xray_gpu.qp, 0, g_xray_gpu.next_q,
                                      res.size() * sizeof(uint64_t), res.data(), 16,
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    double ns_per_tick = dev->pd->props.limits.timestampPeriod > 0.0f ? (double)dev->pd->props.limits.timestampPeriod : 1.0;
    double cat_ms[8] = {0}, small_ms[8] = {0};
    int    cat_cnt[8] = {0}, small_cnt[8] = {0};
    double sub_ms[12] = {0}; int sub_cnt[12] = {0};
    static const char* kSubNames[12] = {"IndPrep","IdxScan","VS","Bin","Fine","FS","DepthOnly","HiZ","FusedIP","Q.VS","Q.FS","OtherSub"};
    uint64_t t_min = UINT64_MAX, t_max = 0;
    for (size_t i = e0; i < e1; ++i) {
        const auto& ev = g_xray_gpu.evts[i];
        if (res[ev.q0 * 2 + 1] == 0 || res[ev.q1 * 2 + 1] == 0) continue;
        uint64_t t0 = res[ev.q0 * 2], t1 = res[ev.q1 * 2];
        if (ev.cat < 7) {
            if (t0 < t_min) t_min = t0;
            if (t1 > t_max) t_max = t1;
        }
    }
    fprintf(stderr, "[SmXRay-GPU] === GPU TIMESTAMP BREAKDOWN (r=%d, evts=%zu..%zu, period=%.2fns) ===\n",
            (int)r, e0, e1, ns_per_tick);
    for (size_t i = e0; i < e1; ++i) {
        const auto& ev = g_xray_gpu.evts[i];
        uint64_t a0 = res[ev.q0 * 2 + 1], a1 = res[ev.q1 * 2 + 1];
        if (a0 == 0 || a1 == 0) continue;
        uint64_t t0 = res[ev.q0 * 2], t1 = res[ev.q1 * 2];
        double ms = (t1 >= t0) ? ((double)(t1 - t0) * ns_per_tick / 1e6) : 0.0;
        if (ev.cat < 8) {
            cat_ms[ev.cat] += ms; cat_cnt[ev.cat]++;
            if (ms < 0.08) { small_ms[ev.cat] += ms; small_cnt[ev.cat]++; }
        }
        if (ev.cat == 7) {
            int si = 11;
            if (strstr(ev.desc, "FusedIP")) si = 8;
            else if (strstr(ev.desc, "Q.VS(")) si = 9;
            else if (strstr(ev.desc, "Q.FS(")) si = 10;
            else if (strstr(ev.desc, "IndPrep")) si = 0;
            else if (strstr(ev.desc, "IdxScan")) si = 1;
            else if (strstr(ev.desc, ".VS(") || strstr(ev.desc, "-> VS(")) si = 2;
            else if (strstr(ev.desc, ".Bin(") || strstr(ev.desc, "-> Bin(")) si = 3;
            else if (strstr(ev.desc, ".Fine(") || strstr(ev.desc, "-> Fine(")) si = 4;
            else if (strstr(ev.desc, ".FS(") || strstr(ev.desc, "-> FS(")) si = 5;
            else if (strstr(ev.desc, "DepthOnly") || strstr(ev.desc, "DepOnly")) si = 6;
            else if (strstr(ev.desc, "HiZ")) si = 7;
            sub_ms[si] += ms; sub_cnt[si]++;
        }
        if (ms >= 0.08 || (ev.cat == 7 && ms >= 0.05)) {
            double r0 = (t0 >= t_min && t_min != UINT64_MAX) ? ((double)(t0 - t_min) * ns_per_tick / 1e6) : 0.0;
            double r1 = (t1 >= t_min && t_min != UINT64_MAX) ? ((double)(t1 - t_min) * ns_per_tick / 1e6) : 0.0;
            fprintf(stderr, "[SmXRay-GPU] #%03zu %6.2f ms [%5.2f..%5.2f] | %s\n", i - e0, ms, r0, r1, ev.desc);
        }
    }
    double sum_top = cat_ms[0] + cat_ms[1] + cat_ms[2] + cat_ms[3] + cat_ms[4] + cat_ms[5] + cat_ms[6];
    double wall_ms = (t_max >= t_min && t_min != UINT64_MAX) ? ((double)(t_max - t_min) * ns_per_tick / 1e6) : 0.0;
    fprintf(stderr, "[SmXRay-GPU] TOTALS: Draw3D=%.2fms(%d) DrawInd=%.2fms(%d) DrawQuad=%.2fms(%d) AppCS=%.2fms(%d) SyncA2I=%.2fms(%d) SyncI2A=%.2fms(%d) Clear=%.2fms(%d) | SUM=%.2fms WALL=%.2fms GAP=%.2fms\n",
            cat_ms[0], cat_cnt[0], cat_ms[1], cat_cnt[1], cat_ms[2], cat_cnt[2],
            cat_ms[3], cat_cnt[3], cat_ms[4], cat_cnt[4], cat_ms[5], cat_cnt[5], cat_ms[6], cat_cnt[6],
            sum_top, wall_ms, std::max(0.0, wall_ms - sum_top));
    fprintf(stderr, "[SmXRay-GPU] SMALL(<0.08ms): Draw3D=%.2fms(%d) DrawInd=%.2fms(%d) DrawQuad=%.2fms(%d) AppCS=%.2fms(%d) SyncA2I=%.2fms(%d) SyncI2A=%.2fms(%d) Clear=%.2fms(%d)\n",
            small_ms[0], small_cnt[0], small_ms[1], small_cnt[1], small_ms[2], small_cnt[2],
            small_ms[3], small_cnt[3], small_ms[4], small_cnt[4], small_ms[5], small_cnt[5], small_ms[6], small_cnt[6]);
    if (cat_cnt[7] > 0) {
        fprintf(stderr, "[SmXRay-GPU] SUBSTAGES:");
        for (int s = 0; s < 12; ++s) if (sub_cnt[s] > 0) fprintf(stderr, " %s=%.2fms(%d)", kSubNames[s], sub_ms[s], sub_cnt[s]);
        fprintf(stderr, "\n");
    }
    fflush(stderr);
    g_xray_gpu.dump_start_evt = e1;
    if (final_frame) {
        g_xray_gpu.next_q = 0;
        g_xray_gpu.dump_start_evt = 0;
        g_xray_gpu.evts.clear();
    }
}
static bool sm_trace_on() {
    static int en = -1;
    if (en < 0) en = getenv("SMRAST_TRACE") ? 1 : 0;
    return en != 0 && g_sm_trace_cnt.load(std::memory_order_relaxed) < 600;
}
#define SM_TRACE(fmt, ...) do { if (sm_trace_on()) { uint32_t _i = g_sm_trace_cnt.fetch_add(1); fprintf(stderr, "[SmTrace#%03u] " fmt "\n", _i, ##__VA_ARGS__); fflush(stderr); } } while (0)
#define SM_XRAY(fmt, ...) do { if (!g_sm_xray_quiet && g_sm_xray_frames.load(std::memory_order_relaxed) > 0) { fprintf(stderr, "[SmXRay] " fmt "\n", ##__VA_ARGS__); } } while (0)
static inline bool sm_graph_dump_active() {
    static const bool kEn = (getenv("SMRAST_DUMP_GRAPH") != nullptr);
    return kEn && g_sm_xray_frames.load(std::memory_order_relaxed) == 1;
}
#define SM_GRAPH(fmt, ...) do { if (sm_graph_dump_active()) { fprintf(stderr, "[SmGraph] " fmt "\n", ##__VA_ARGS__); } } while (0)

#define SM_EXPORT extern "C" __attribute__((visibility("default")))

// Helper to pack/unpack non-dispatchable pointers safely across 64-bit Vulkan handles
template<typename T, typename H> static inline T* from_h(H h) { return reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(h)); }
template<typename H, typename T> static inline H to_h(T* p)   { return reinterpret_cast<H>(p); }

static uint32_t sanitize_stage_mask(VkPipelineStageFlags m) {
    // VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT is valid and REQUIRED on compute queues for vkCmdDispatchIndirect!
    // Also OR COMPUTE_SHADER_BIT because SmRast executes vkCmdDrawIndirect via compute shader ind_prep.
    const uint32_t gfx = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
                         VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT |
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT;
    uint32_t out = m & ~gfx;
    if (m & (gfx | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT)) out |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (m & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) out |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    if (out == 0) out = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    return out;
}

static VkPipelineStageFlags2 sanitize_stage_mask2(VkPipelineStageFlags2 m) {
    const VkPipelineStageFlags2 gfx =
        VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
        VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
        VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
        VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
    VkPipelineStageFlags2 out = m & ~gfx;
    if (m & (gfx | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)) out |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    if (m & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) out |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    if (out == 0) out = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    return out;
}

static VkAccessFlags sanitize_access_mask(VkAccessFlags m) {
    // Preserve VK_ACCESS_INDIRECT_COMMAND_READ_BIT for hardware vkCmdDispatchIndirect on qf[2],
    // while also exposing SHADER_READ for compute-emulated DrawIndirect (ind_prep) & conditional rendering!
    const VkAccessFlags gfx = VK_ACCESS_INDEX_READ_BIT |
                              VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INPUT_ATTACHMENT_READ_BIT |
                              VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                              VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
    VkAccessFlags out = m & ~gfx;
    if (m & gfx) out |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    if (m & VK_ACCESS_INDIRECT_COMMAND_READ_BIT) out |= VK_ACCESS_SHADER_READ_BIT;
    return out;
}

static VkAccessFlags sanitize_access_mask2(VkAccessFlags2 m) {
    // Preserve high 64-bit sync2 access flags (bits 32..34) that truncate to 0 if cast directly to VkAccessFlags!
    VkAccessFlags out = sanitize_access_mask((VkAccessFlags)(m & 0xFFFFFFFFULL));
    if (m & (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT))
        out |= VK_ACCESS_SHADER_READ_BIT;
    if (m & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)
        out |= VK_ACCESS_SHADER_WRITE_BIT;
    return out;
}

static VkImageLayout sanitize_layout(VkImageLayout l) {
    switch (l) {
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT:
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
            return VK_IMAGE_LAYOUT_GENERAL;
        default:
            return l;
    }
}

static uint32_t pack_clear_color(const VkClearColorValue& c, VkFormat fmt) {
    float r = std::clamp(c.float32[0], 0.0f, 1.0f);
    float g = std::clamp(c.float32[1], 0.0f, 1.0f);
    float b = std::clamp(c.float32[2], 0.0f, 1.0f);
    float a = std::clamp(c.float32[3], 0.0f, 1.0f);
    bool bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    uint32_t ur = (uint32_t)(r * 255.0f + 0.5f);
    uint32_t ug = (uint32_t)(g * 255.0f + 0.5f);
    uint32_t ub = (uint32_t)(b * 255.0f + 0.5f);
    uint32_t ua = (uint32_t)(a * 255.0f + 0.5f);
    return bgra ? (ub | (ug << 8) | (ur << 16) | (ua << 24))
                : (ur | (ug << 8) | (ub << 16) | (ua << 24));
}

// =============================================================================
// Instance & PhysicalDevice API
// =============================================================================
static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceExtensionProperties(
        const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProps) {
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    static const VkExtensionProperties exts[] = {
        { VK_KHR_SURFACE_EXTENSION_NAME, 25 },
        { VK_KHR_XCB_SURFACE_EXTENSION_NAME, 6 },
        { VK_KHR_XLIB_SURFACE_EXTENSION_NAME, 6 },
        { VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, 2 },
        { VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_FENCE_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_DEVICE_GROUP_CREATION_EXTENSION_NAME, 1 },
        { VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME, 4 },
        { VK_EXT_DEBUG_UTILS_EXTENSION_NAME, 2 },
    };
    const uint32_t n = sizeof(exts) / sizeof(exts[0]);
    if (!pProps) { *pCount = n; return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, n);
    memcpy(pProps, exts, copy * sizeof(VkExtensionProperties));
    *pCount = copy;
    return (copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceVersion(uint32_t* pApiVersion) {
    *pApiVersion = VK_API_VERSION_1_3;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateInstance(
        const VkInstanceCreateInfo* pCreateInfo, const VkAllocationCallbacks*, VkInstance* pInstance) {
    if (getenv("SMRAST_XRAY")) {
        g_sm_xray_env = true;
        g_sm_xray_quiet = (getenv("SMRAST_XRAY_QUIET") != nullptr);
    }
    if (getenv("SMRAST_PROF")) {
        g_sm_prof_en = true;
    }
    if (getenv("SMRAST_DIAG")) {
        g_sm_diag_en = true;
        g_sm_prof_en = true;
    }
    const char* backend_path = getenv("SMRAST_BACKEND_ICD");
    void* dl = nullptr;
    if (backend_path && backend_path[0]) {
        dl = dlopen(backend_path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    } else {
        static const char* kCandidates[] = {
            "libGLX_nvidia.so.0",
            "/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0",
            "/usr/lib64/libGLX_nvidia.so.0",
            "libvulkan_radeon.so",
            "/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so",
        };
        for (const char* cand : kCandidates) {
            dl = dlopen(cand, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
            if (dl) { backend_path = cand; break; }
        }
    }
    if (!dl) {
        fprintf(stderr, "[SmRast] ERROR: failed to load backend Vulkan ICD (set SMRAST_BACKEND_ICD=/path/to/backend_icd.so): %s\n", dlerror());
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto gipa = (PFN_vkGetInstanceProcAddr)dlsym(dl, "vk_icdGetInstanceProcAddr");
    if (!gipa) gipa = (PFN_vkGetInstanceProcAddr)dlsym(dl, "vkGetInstanceProcAddr");
    if (!gipa) return VK_ERROR_INITIALIZATION_FAILED;

    auto create_inst = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!create_inst) return VK_ERROR_INITIALIZATION_FAILED;

    // Create headless compute-only backend instance (strip WSI surface extensions so backend never touches X11!)
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "SmRastBackend", 1, "SmRast", 1, VK_API_VERSION_1_3};
    if (pCreateInfo && pCreateInfo->pApplicationInfo) {
        ai = *pCreateInfo->pApplicationInfo;
        if (ai.apiVersion < VK_API_VERSION_1_3) ai.apiVersion = VK_API_VERSION_1_3;
    }
    VkInstanceCreateInfo bci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VkInstance real_inst = VK_NULL_HANDLE;
    VkResult r = create_inst(&bci, nullptr, &real_inst);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[SmRast] ERROR: backend vkCreateInstance failed: %d\n", r);
        return r;
    }

    auto* inst = new SmInstance();
    set_loader_magic_value(inst);
    inst->backend_dl = dl;
    inst->real_inst = real_inst;
    inst->fn.gipa = gipa;
#define LOAD_I(name) inst->fn.name = (PFN_vk##name)gipa(real_inst, "vk" #name)
    LOAD_I(DestroyInstance);
    LOAD_I(EnumeratePhysicalDevices);
    LOAD_I(GetPhysicalDeviceProperties);
    LOAD_I(GetPhysicalDeviceProperties2);
    LOAD_I(GetPhysicalDeviceFeatures);
    LOAD_I(GetPhysicalDeviceFeatures2);
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties2);
    LOAD_I(GetPhysicalDeviceMemoryProperties);
    LOAD_I(GetPhysicalDeviceMemoryProperties2);
    LOAD_I(GetPhysicalDeviceFormatProperties);
    LOAD_I(GetPhysicalDeviceFormatProperties2);
    LOAD_I(GetPhysicalDeviceImageFormatProperties);
    LOAD_I(EnumerateDeviceExtensionProperties);
    LOAD_I(CreateDevice);
    LOAD_I(GetDeviceProcAddr);
#undef LOAD_I

    uint32_t nd = 0;
    inst->fn.EnumeratePhysicalDevices(real_inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> rpds(nd);
    inst->fn.EnumeratePhysicalDevices(real_inst, &nd, rpds.data());
    for (VkPhysicalDevice rpd : rpds) {
        auto* spd = new SmPhysicalDevice();
        set_loader_magic_value(spd);
        spd->inst = inst;
        spd->real_pd = rpd;
        inst->fn.GetPhysicalDeviceProperties(rpd, &spd->props);
        inst->fn.GetPhysicalDeviceMemoryProperties(rpd, &spd->mem_props);

        // Dynamic GPU capability probing & cross-vendor Backend Profile (removes H20 hardcoding!)
        spd->caps = sm_probe_device_capabilities(inst, rpd, spd->props);
        spd->profile = sm_build_backend_profile(spd->caps);
        spd->backend_compute_qf = spd->caps.compute_qf;
        spd->backend_compute_qcount = spd->caps.compute_qcount;
        spd->backend_has_sparse = spd->caps.has_sparse_binding;

        // Disable DEVICE_LOCAL|HOST_VISIBLE (BAR1/HVV) CPU mapping only on Hopper datacenter GPUs where BAR1 page-faults!
        if (spd->profile.disable_bar1_hvv) {
            for (uint32_t mt = 0; mt < spd->mem_props.memoryTypeCount; ++mt) {
                VkMemoryPropertyFlags& pf = spd->mem_props.memoryTypes[mt].propertyFlags;
                if ((pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                    pf = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                }
            }
        }

        char new_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
        snprintf(new_name, sizeof(new_name), "%.200s (SmRast-VK Compute Rasterizer)", spd->props.deviceName);
        strncpy(spd->props.deviceName, new_name, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1);
        spd->props.deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1] = 0;
        fprintf(stderr, "[SmRast] Initialized on %s (backend %s compute qf=%u queues=%u sparse=%d path=%s)\n",
                spd->props.deviceName,
                spd->caps.compute_qf_is_dedicated ? "pure" : "shared",
                spd->backend_compute_qf,
                std::min(spd->backend_compute_qcount, 8u),
                spd->backend_has_sparse ? 1 : 0,
                sm_raster_path_mode_name(sm_get_raster_path_mode()));
        sm_log_device_capabilities(spd->caps, spd->profile, getenv("SMRAST_DEBUG_CAPS") != nullptr);
        inst->phys_devs.push_back(spd);
    }

    *pInstance = reinterpret_cast<VkInstance>(inst);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL sm_DestroyInstance(VkInstance instance, const VkAllocationCallbacks*) {
    auto* inst = reinterpret_cast<SmInstance*>(instance);
    if (!inst) return;
    for (auto* pd : inst->phys_devs) delete pd;
    if (inst->fn.DestroyInstance && inst->real_inst) inst->fn.DestroyInstance(inst->real_inst, nullptr);
    delete inst;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumeratePhysicalDevices(
        VkInstance instance, uint32_t* pCount, VkPhysicalDevice* pDevices) {
    auto* inst = reinterpret_cast<SmInstance*>(instance);
    uint32_t n = (uint32_t)inst->phys_devs.size();
    if (!pDevices) { *pCount = n; return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, n);
    for (uint32_t i = 0; i < copy; ++i) pDevices[i] = reinterpret_cast<VkPhysicalDevice>(inst->phys_devs[i]);
    *pCount = copy;
    return (copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceProperties(VkPhysicalDevice pd, VkPhysicalDeviceProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    *p = spd->props;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceProperties2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceProperties2(spd->real_pd, p);
    p->properties = spd->props;
    for (auto* next = reinterpret_cast<VkBaseOutStructure*>(p->pNext); next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR) {
            auto* m5 = reinterpret_cast<VkPhysicalDeviceMaintenance5PropertiesKHR*>(next);
            m5->earlyFragmentMultisampleCoverageAfterSampleCounting = VK_FALSE;
            m5->earlyFragmentSampleMaskTestBeforeSampleCounting = VK_FALSE;
            m5->depthStencilSwizzleOneSupport = VK_TRUE;
            m5->polygonModePointSize = VK_TRUE;
            m5->nonStrictSinglePixelWideLinesUseParallelogram = VK_FALSE;
            m5->nonStrictWideLinesUseParallelogram = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR) {
            auto* m6 = reinterpret_cast<VkPhysicalDeviceMaintenance6PropertiesKHR*>(next);
            m6->blockTexelViewCompatibleMultipleLayers = VK_TRUE;
            m6->maxCombinedImageSamplerDescriptorCount = 1;
            m6->fragmentShadingRateClampCombinerInputs = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR) {
            auto* pdp = reinterpret_cast<VkPhysicalDevicePushDescriptorPropertiesKHR*>(next);
            if (pdp->maxPushDescriptors == 0) pdp->maxPushDescriptors = 32;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT) {
            auto* tfp = reinterpret_cast<VkPhysicalDeviceTransformFeedbackPropertiesEXT*>(next);
            tfp->maxTransformFeedbackStreams = 4;
            tfp->maxTransformFeedbackBuffers = 4;
            tfp->maxTransformFeedbackBufferSize = (1ULL << 30);
            tfp->maxTransformFeedbackStreamDataSize = 512;
            tfp->maxTransformFeedbackBufferDataSize = 512;
            tfp->maxTransformFeedbackBufferDataStride = 512;
            tfp->transformFeedbackQueries = VK_TRUE;
            tfp->transformFeedbackStreamsLinesTriangles = VK_TRUE;
            tfp->transformFeedbackRasterizationStreamSelect = VK_TRUE;
            tfp->transformFeedbackDraw = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_EXT) {
            reinterpret_cast<VkPhysicalDeviceLineRasterizationPropertiesEXT*>(next)->lineSubPixelPrecisionBits = 8u;
        }
    }
}

static void sm_sanitize_sparse_features(const SmPhysicalDevice* spd, VkPhysicalDeviceFeatures* f) {
    if (!spd->backend_has_sparse) {
        f->sparseBinding = VK_FALSE;
        f->sparseResidencyBuffer = VK_FALSE;
        f->sparseResidencyImage2D = VK_FALSE;
        f->sparseResidencyImage3D = VK_FALSE;
        f->sparseResidency2Samples = VK_FALSE;
        f->sparseResidency4Samples = VK_FALSE;
        f->sparseResidency8Samples = VK_FALSE;
        f->sparseResidency16Samples = VK_FALSE;
        f->sparseResidencyAliased = VK_FALSE;
    }
}

static void sm_sanitize_features(const SmPhysicalDevice* spd, VkPhysicalDeviceFeatures* f) {
    sm_sanitize_sparse_features(spd, f);
    // Truthful advertisement of genuinely implemented SmRast-VK v1.2 Compute Rasterizer features:
    f->geometryShader                  = VK_TRUE;
    f->dualSrcBlend                    = VK_TRUE;
    f->independentBlend                = VK_TRUE;
    f->logicOp                         = VK_TRUE;
    f->depthClamp                      = VK_TRUE;
    f->depthBiasClamp                  = VK_TRUE;
    f->depthBounds                     = VK_TRUE;
    f->fillModeNonSolid                = VK_TRUE;
    f->wideLines                       = VK_TRUE;
    f->largePoints                     = VK_TRUE;
    f->multiDrawIndirect               = VK_TRUE;
    f->drawIndirectFirstInstance       = VK_TRUE;
    f->multiViewport                   = VK_TRUE;
    f->shaderClipDistance              = VK_TRUE;
    f->shaderCullDistance              = VK_TRUE;
    f->occlusionQueryPrecise           = VK_TRUE;
    f->fragmentStoresAndAtomics        = VK_TRUE;
    f->vertexPipelineStoresAndAtomics  = VK_TRUE;
    f->fullDrawIndexUint32             = VK_TRUE;
    f->imageCubeArray                  = VK_TRUE;
    f->sampleRateShading               = VK_TRUE;  // 100% exact at 1x sample count (gl_SampleID/Position/MaskIn lowered)
    f->tessellationShader              = VK_TRUE;  // v1.2 Compute-Emulated TCS + Fixed-Function GPU Patch Tessellator + TES!
    // Radical honesty: unimplemented hardware-rasterizer-only features MUST report VK_FALSE!
    f->alphaToOne                      = VK_FALSE;
    f->pipelineStatisticsQuery         = VK_FALSE;
    f->variableMultisampleRate         = VK_FALSE;
    f->inheritedQueries                = VK_FALSE;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFeatures(VkPhysicalDevice pd, VkPhysicalDeviceFeatures* f) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceFeatures(spd->real_pd, f);
    sm_sanitize_features(spd, f);
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFeatures2(VkPhysicalDevice pd, VkPhysicalDeviceFeatures2* f) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceFeatures2(spd->real_pd, f);
    sm_sanitize_features(spd, &f->features);
    for (auto* next = reinterpret_cast<VkBaseOutStructure*>(f->pNext); next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) {
            auto* v11 = reinterpret_cast<VkPhysicalDeviceVulkan11Features*>(next);
            v11->multiview = VK_TRUE;
            v11->multiviewGeometryShader = VK_TRUE;
            v11->multiviewTessellationShader = VK_TRUE;
            v11->storageInputOutput16 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES) {
            reinterpret_cast<VkPhysicalDevice16BitStorageFeatures*>(next)->storageInputOutput16 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES) {
            auto* mv = reinterpret_cast<VkPhysicalDeviceMultiviewFeatures*>(next);
            mv->multiview = VK_TRUE;
            mv->multiviewGeometryShader = VK_TRUE;
            mv->multiviewTessellationShader = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT) {
            auto* pv = reinterpret_cast<VkPhysicalDeviceProvokingVertexFeaturesEXT*>(next);
            pv->provokingVertexLast = VK_TRUE;
            pv->transformFeedbackPreservesProvokingVertex = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT) {
            auto* tf = reinterpret_cast<VkPhysicalDeviceTransformFeedbackFeaturesEXT*>(next);
            tf->transformFeedback = VK_TRUE;
            tf->geometryStreams = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT) {
            auto* cr = reinterpret_cast<VkPhysicalDeviceConditionalRenderingFeaturesEXT*>(next);
            cr->conditionalRendering = VK_TRUE;
            cr->inheritedConditionalRendering = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceDepthClipEnableFeaturesEXT*>(next)->depthClipEnable = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceMaintenance5FeaturesKHR*>(next)->maintenance5 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceMaintenance6FeaturesKHR*>(next)->maintenance6 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceExtendedDynamicStateFeaturesEXT*>(next)->extendedDynamicState = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT) {
            auto* eds2 = reinterpret_cast<VkPhysicalDeviceExtendedDynamicState2FeaturesEXT*>(next);
            eds2->extendedDynamicState2 = VK_TRUE;
            eds2->extendedDynamicState2LogicOp = VK_FALSE;
            eds2->extendedDynamicState2PatchControlPoints = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceIndexTypeUint8FeaturesEXT*>(next)->indexTypeUint8 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT*>(next)->dynamicRenderingUnusedAttachments = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT) {
            auto* lr = reinterpret_cast<VkPhysicalDeviceLineRasterizationFeaturesEXT*>(next);
            lr->rectangularLines         = VK_TRUE;
            lr->bresenhamLines           = VK_TRUE;
            lr->smoothLines              = VK_TRUE;
            lr->stippledRectangularLines = VK_TRUE;
            lr->stippledBresenhamLines   = VK_TRUE;
            lr->stippledSmoothLines      = VK_TRUE;
        }
    }
}

static inline bool is_depth_format(VkFormat f) {
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
           f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_X8_D24_UNORM_PACK32 ||
           f == VK_FORMAT_S8_UINT;
}
static inline bool is_stencil_format(VkFormat f) {
    return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
           f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_S8_UINT;
}

static inline uint32_t sm_virtual_qf_count(const SmPhysicalDevice* spd) {
    return (spd->backend_compute_qcount >= 2u) ? 2u : 1u;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceQueueFamilyProperties(
        VkPhysicalDevice pd, uint32_t* pCount, VkQueueFamilyProperties* pProps) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    // Expose virtual queue families backed by independent hardware compute queues:
    //   qf[0]: GRAPHICS | COMPUTE | TRANSFER [| SPARSE_BINDING]
    //   qf[1]: COMPUTE | TRANSFER (dedicated compute-only family when backend_compute_qcount >= 2)
    uint32_t nqf = sm_virtual_qf_count(spd);
    if (!pProps) { *pCount = nqf; return; }
    uint32_t total_q = std::max(1u, std::min(spd->backend_compute_qcount, 8u));
    uint32_t q0_cnt  = (nqf == 2u) ? std::max(1u, total_q / 2u) : total_q;
    uint32_t q1_cnt  = (nqf == 2u) ? std::max(1u, total_q - q0_cnt) : 0u;
    uint32_t copy = std::min(*pCount, nqf);
    if (copy >= 1u) {
        pProps[0].queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT |
                               (spd->backend_has_sparse ? (VkQueueFlags)VK_QUEUE_SPARSE_BINDING_BIT : (VkQueueFlags)0);
        pProps[0].queueCount = q0_cnt;
        pProps[0].timestampValidBits = 64;
        pProps[0].minImageTransferGranularity = {1, 1, 1};
    }
    if (copy >= 2u) {
        pProps[1].queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        pProps[1].queueCount = q1_cnt;
        pProps[1].timestampValidBits = 64;
        pProps[1].minImageTransferGranularity = {1, 1, 1};
    }
    *pCount = copy;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceQueueFamilyProperties2(
        VkPhysicalDevice pd, uint32_t* pCount, VkQueueFamilyProperties2* pProps) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    uint32_t nqf = sm_virtual_qf_count(spd);
    if (!pProps) { *pCount = nqf; return; }
    VkQueueFamilyProperties tmp[2]{};
    uint32_t copy = std::min(*pCount, nqf);
    uint32_t tmp_n = copy;
    sm_GetPhysicalDeviceQueueFamilyProperties(pd, &tmp_n, tmp);
    for (uint32_t i = 0; i < tmp_n; ++i) {
        pProps[i].queueFamilyProperties = tmp[i];
    }
    *pCount = tmp_n;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMemoryProperties(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties* m) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    *m = spd->mem_props;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties2* m) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceMemoryProperties2(spd->real_pd, m);
    m->memoryProperties = spd->mem_props;
}

static inline bool sm_format_is_srgb_vertex(VkFormat f) {
    return f == VK_FORMAT_R8_SRGB || f == VK_FORMAT_R8G8_SRGB ||
           f == VK_FORMAT_R8G8B8_SRGB || f == VK_FORMAT_B8G8R8_SRGB ||
           f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_B8G8R8A8_SRGB ||
           f == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFormatProperties(VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceFormatProperties(spd->real_pd, fmt, p);
    // Truthfully gate COLOR_ATTACHMENT_BIT on actually implemented RT formats (all 33!) and BLEND on non-integer formats!
    p->optimalTilingFeatures &= ~(VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
    if (sm_format_is_supported_color_rt(fmt)) {
        p->optimalTilingFeatures |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        if (!sm_format_is_integer(fmt))
            p->optimalTilingFeatures |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
    }
    p->optimalTilingFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D16_UNORM ||
        fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || fmt == VK_FORMAT_D16_UNORM_S8_UINT ||
        fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_S8_UINT)
        p->optimalTilingFeatures |= VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (sm_format_is_srgb_vertex(fmt))
        p->bufferFeatures |= VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties2* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    if (spd->inst->fn.GetPhysicalDeviceFormatProperties2) {
        spd->inst->fn.GetPhysicalDeviceFormatProperties2(spd->real_pd, fmt, p);
    } else {
        spd->inst->fn.GetPhysicalDeviceFormatProperties(spd->real_pd, fmt, &p->formatProperties);
    }
    p->formatProperties.optimalTilingFeatures &= ~(VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
    VkFormatFeatureFlags extra = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                 VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT |
                                 VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (sm_format_is_supported_color_rt(fmt)) {
        extra |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        if (!sm_format_is_integer(fmt))
            extra |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    }
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D16_UNORM ||
        fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || fmt == VK_FORMAT_D16_UNORM_S8_UINT ||
        fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_S8_UINT)
        extra |= VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    p->formatProperties.optimalTilingFeatures |= extra;
    if (sm_format_is_srgb_vertex(fmt))
        p->formatProperties.bufferFeatures |= VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    for (auto* next = reinterpret_cast<VkBaseOutStructure*>(p->pNext); next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3) {
            auto* fp3 = reinterpret_cast<VkFormatProperties3*>(next);
            fp3->optimalTilingFeatures &= ~((VkFormatFeatureFlags2)VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
            fp3->optimalTilingFeatures |= (VkFormatFeatureFlags2)extra | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
            if (sm_format_is_srgb_vertex(fmt))
                fp3->bufferFeatures |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;
        }
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceImageFormatProperties(
        VkPhysicalDevice pd, VkFormat fmt, VkImageType type, VkImageTiling tiling,
        VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    VkImageUsageFlags bu = (usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
                         | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) bu |= VK_IMAGE_USAGE_SAMPLED_BIT;
    VkFormat bfmt = fmt;
    VkImageCreateFlags bflags = flags;
    if (is_depth_format(fmt)) {
        bfmt = (fmt == VK_FORMAT_S8_UINT) ? VK_FORMAT_R8_UINT : VK_FORMAT_R32_SFLOAT;
        bflags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }
    return spd->inst->fn.GetPhysicalDeviceImageFormatProperties(spd->real_pd, bfmt, type, tiling, bu, bflags, p);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceImageFormatProperties2(
        VkPhysicalDevice pd, const VkPhysicalDeviceImageFormatInfo2* info, VkImageFormatProperties2* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    VkPhysicalDeviceImageFormatInfo2 bi = *info;
    bi.usage = (bi.usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
             | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (info->usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) bi.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (is_depth_format(bi.format)) {
        bi.format = (bi.format == VK_FORMAT_S8_UINT) ? VK_FORMAT_R8_UINT : VK_FORMAT_R32_SFLOAT;
        bi.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }
    auto fn = (PFN_vkGetPhysicalDeviceImageFormatProperties2)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceImageFormatProperties2");
    if (fn) return fn(spd->real_pd, &bi, p);
    return sm_GetPhysicalDeviceImageFormatProperties(pd, bi.format, bi.type, bi.tiling, bi.usage, bi.flags, &p->imageFormatProperties);
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceSparseImageFormatProperties(
        VkPhysicalDevice pd, VkFormat fmt, VkImageType type, VkSampleCountFlagBits samples,
        VkImageUsageFlags usage, VkImageTiling tiling, uint32_t* count, VkSparseImageFormatProperties* props) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceSparseImageFormatProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceSparseImageFormatProperties");
    if (fn) { fn(spd->real_pd, fmt, type, samples, usage, tiling, count, props); return; }
    *count = 0;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceSparseImageFormatProperties2(
        VkPhysicalDevice pd, const VkPhysicalDeviceSparseImageFormatInfo2* info, uint32_t* count, VkSparseImageFormatProperties2* props) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceSparseImageFormatProperties2)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceSparseImageFormatProperties2");
    if (fn) { fn(spd->real_pd, info, count, props); return; }
    *count = 0;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumeratePhysicalDeviceGroups(
        VkInstance instance, uint32_t* pCount, VkPhysicalDeviceGroupProperties* pProps) {
    auto* inst = reinterpret_cast<SmInstance*>(instance);
    uint32_t n = (uint32_t)inst->phys_devs.size();
    if (!pProps) { *pCount = n; return VK_SUCCESS; }
    uint32_t c = std::min(*pCount, n);
    for (uint32_t i = 0; i < c; ++i) {
        pProps[i].sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
        pProps[i].physicalDeviceCount = 1;
        pProps[i].physicalDevices[0] = reinterpret_cast<VkPhysicalDevice>(inst->phys_devs[i]);
        pProps[i].subsetAllocation = VK_FALSE;
    }
    *pCount = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalBufferProperties(
        VkPhysicalDevice pd, const VkPhysicalDeviceExternalBufferInfo* info, VkExternalBufferProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceExternalBufferProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceExternalBufferProperties");
    if (fn) fn(spd->real_pd, info, p);
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalFenceProperties(
        VkPhysicalDevice pd, const VkPhysicalDeviceExternalFenceInfo* info, VkExternalFenceProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceExternalFenceProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceExternalFenceProperties");
    if (fn) fn(spd->real_pd, info, p);
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalSemaphoreProperties(
        VkPhysicalDevice pd, const VkPhysicalDeviceExternalSemaphoreInfo* info, VkExternalSemaphoreProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceExternalSemaphoreProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceExternalSemaphoreProperties");
    if (fn) fn(spd->real_pd, info, p);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceToolProperties(
        VkPhysicalDevice, uint32_t* pCount, VkPhysicalDeviceToolProperties*) {
    *pCount = 0;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceLayerProperties(uint32_t* pCount, VkLayerProperties*) {
    *pCount = 0;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateDeviceLayerProperties(VkPhysicalDevice, uint32_t* pCount, VkLayerProperties*) {
    *pCount = 0;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateDeviceExtensionProperties(
        VkPhysicalDevice pd, const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProps) {
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    uint32_t bn = 0;
    spd->inst->fn.EnumerateDeviceExtensionProperties(spd->real_pd, nullptr, &bn, nullptr);
    std::vector<VkExtensionProperties> raw_exts(bn);
    spd->inst->fn.EnumerateDeviceExtensionProperties(spd->real_pd, nullptr, &bn, raw_exts.data());
    // Strict allowlist of device extensions fully supported or emulated by SmRast-VK (prevents null fn ptr calls!)
    auto is_allowed = [](const char* n) {
        static const char* kAllow[] = {
            "VK_KHR_swapchain",
            "VK_KHR_swapchain_mutable_format",
            "VK_KHR_load_store_op_none",
            "VK_KHR_maintenance1", "VK_KHR_maintenance2", "VK_KHR_maintenance3", "VK_KHR_maintenance4",
            "VK_KHR_maintenance5", "VK_KHR_maintenance6",
            "VK_KHR_push_descriptor",
            "VK_KHR_shader_atomic_int64",
            "VK_KHR_shader_float16_int8",
            "VK_KHR_16bit_storage",
            "VK_KHR_8bit_storage",
            "VK_KHR_shader_subgroup_extended_types",
            "VK_KHR_shader_subgroup_uniform_control_flow",
            "VK_KHR_shader_integer_dot_product",
            "VK_KHR_shader_non_semantic_info",
            "VK_KHR_shader_terminate_invocation",
            "VK_KHR_shader_clock",
            "VK_KHR_workgroup_memory_explicit_layout",
            "VK_KHR_format_feature_flags2",
            "VK_KHR_dynamic_rendering",
            "VK_KHR_synchronization2",
            "VK_KHR_create_renderpass2",
            "VK_KHR_timeline_semaphore",
            "VK_KHR_buffer_device_address",
            "VK_KHR_descriptor_update_template",
            "VK_KHR_copy_commands2",
            "VK_KHR_draw_indirect_count",
            "VK_KHR_get_memory_requirements2",
            "VK_KHR_bind_memory2",
            "VK_KHR_dedicated_allocation",
            "VK_KHR_sampler_mirror_clamp_to_edge",
            "VK_KHR_image_format_list",
            "VK_KHR_driver_properties",
            "VK_KHR_shader_float_controls",
            "VK_KHR_spirv_1_4",
            "VK_KHR_shader_draw_parameters",
            "VK_KHR_storage_buffer_storage_class",
            "VK_KHR_uniform_buffer_standard_layout",
            "VK_KHR_vulkan_memory_model",
            "VK_KHR_separate_depth_stencil_layouts",
            "VK_KHR_imageless_framebuffer",
            "VK_KHR_depth_stencil_resolve",
            "VK_KHR_zero_initialize_workgroup_memory",
            "VK_EXT_descriptor_indexing",
            "VK_EXT_index_type_uint8",
            "VK_EXT_mutable_descriptor_type",
            "VK_EXT_shader_subgroup_ballot",
            "VK_EXT_shader_subgroup_vote",
            "VK_EXT_conditional_rendering",
            "VK_EXT_transform_feedback",
            "VK_EXT_border_color_swizzle",
            "VK_EXT_image_2d_view_of_3d",
            "VK_EXT_image_view_min_lod",
            "VK_EXT_texel_buffer_alignment",
            "VK_EXT_robustness2",
            "VK_EXT_extended_dynamic_state",
            "VK_EXT_extended_dynamic_state2",
            "VK_EXT_vertex_attribute_divisor",
            "VK_EXT_custom_border_color",
            "VK_EXT_depth_clip_enable",
            "VK_EXT_memory_budget",
            "VK_EXT_scalar_block_layout",
            "VK_EXT_sampler_filter_minmax",
            "VK_EXT_shader_viewport_index_layer",
            "VK_EXT_host_query_reset",
            "VK_EXT_subgroup_size_control",
            "VK_EXT_inline_uniform_block",
            "VK_EXT_pipeline_creation_cache_control",
            "VK_EXT_shader_demote_to_helper_invocation",
            "VK_EXT_dynamic_rendering_unused_attachments",
            "VK_EXT_4444_formats",
            "VK_EXT_shader_image_atomic_int64",
            "VK_EXT_shader_atomic_float",
            "VK_NV_compute_shader_derivatives",
            "VK_EXT_image_robustness",
            "VK_EXT_image_sliced_view_of_3d",
            "VK_EXT_non_seamless_cube_map",
            "VK_EXT_load_store_op_none",
            "VK_EXT_separate_stencil_usage",
            "VK_EXT_primitive_topology_list_restart",
            "VK_EXT_depth_clip_control",
            "VK_EXT_depth_range_unrestricted",
            "VK_EXT_depth_clamp_zero_one",
            "VK_EXT_provoking_vertex",
            "VK_EXT_attachment_feedback_loop_layout",
            "VK_EXT_pipeline_creation_feedback",
            "VK_EXT_private_data",
            "VK_EXT_tooling_info",
            "VK_EXT_pci_bus_info",
            "VK_KHR_relaxed_block_layout",
            "VK_KHR_variable_pointers",
            "VK_KHR_multiview",
            "VK_KHR_device_group",
        };
        for (const char* a : kAllow) if (strcmp(n, a) == 0) return true;
        return false;
    };
    std::vector<VkExtensionProperties> exts;
    exts.reserve(64);
    bool has_sc = false, has_scm = false, has_lson = false, has_m5 = false, has_m6 = false, has_drua = false;
    bool has_lr_ext = false, has_lr_khr = false;
    for (const auto& e : raw_exts) {
        if (!is_allowed(e.extensionName)) continue;
        if (strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) has_sc = true;
        if (strcmp(e.extensionName, "VK_KHR_swapchain_mutable_format") == 0) has_scm = true;
        if (strcmp(e.extensionName, "VK_KHR_load_store_op_none") == 0) has_lson = true;
        if (strcmp(e.extensionName, VK_KHR_MAINTENANCE_5_EXTENSION_NAME) == 0) has_m5 = true;
        if (strcmp(e.extensionName, VK_KHR_MAINTENANCE_6_EXTENSION_NAME) == 0) has_m6 = true;
        if (strcmp(e.extensionName, "VK_EXT_dynamic_rendering_unused_attachments") == 0) has_drua = true;
        if (strcmp(e.extensionName, "VK_EXT_line_rasterization") == 0) has_lr_ext = true;
        if (strcmp(e.extensionName, "VK_KHR_line_rasterization") == 0) has_lr_khr = true;
        exts.push_back(e);
    }
    auto add_ext = [&](const char* name, uint32_t ver) {
        VkExtensionProperties ep{};
        strncpy(ep.extensionName, name, VK_MAX_EXTENSION_NAME_SIZE - 1);
        ep.specVersion = ver;
        exts.push_back(ep);
    };
    if (!has_sc)     add_ext(VK_KHR_SWAPCHAIN_EXTENSION_NAME, 70);
    if (!has_scm)    add_ext("VK_KHR_swapchain_mutable_format", 1);
    if (!has_lson)   add_ext("VK_KHR_load_store_op_none", 1);
    if (!has_m5)     add_ext(VK_KHR_MAINTENANCE_5_EXTENSION_NAME, 1);
    if (!has_m6)     add_ext(VK_KHR_MAINTENANCE_6_EXTENSION_NAME, 1);
    if (!has_drua)   add_ext("VK_EXT_dynamic_rendering_unused_attachments", 1);
    if (!has_lr_ext) add_ext("VK_EXT_line_rasterization", 1);
    if (!has_lr_khr) add_ext("VK_KHR_line_rasterization", 1);
    if (!pProps) { *pCount = (uint32_t)exts.size(); return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, (uint32_t)exts.size());
    memcpy(pProps, exts.data(), copy * sizeof(VkExtensionProperties));
    *pCount = copy;
    return (copy < exts.size()) ? VK_INCOMPLETE : VK_SUCCESS;
}

// =============================================================================
// Device Creation (Maps ALL work to H20 Pure Compute Queue qf[2] + Int64 Atomics!)
// =============================================================================
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDevice(
        VkPhysicalDevice pd, const VkDeviceCreateInfo* pCreateInfo, const VkAllocationCallbacks*, VkDevice* pDevice) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    uint32_t max_q = std::max(1u, std::min(spd->backend_compute_qcount, 8u));
    uint32_t req_qf[2] = {0u, 0u};
    if (pCreateInfo && pCreateInfo->pQueueCreateInfos) {
        for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; ++i) {
            uint32_t qfi = pCreateInfo->pQueueCreateInfos[i].queueFamilyIndex;
            uint32_t qc  = pCreateInfo->pQueueCreateInfos[i].queueCount;
            if (qfi < 2u) req_qf[qfi] = std::max(req_qf[qfi], qc);
        }
    }
    if (req_qf[0] == 0u && req_qf[1] == 0u) req_qf[0] = 1u;
    static const bool kNoMultiQueue = (getenv("SMRAST_NO_MULTI_QUEUE") != nullptr);
    uint32_t app_q = std::max(1u, std::min(req_qf[0] + req_qf[1], max_q));
    uint32_t n_queues = kNoMultiQueue ? app_q : max_q;
    float prios[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, spd->backend_compute_qf, n_queues, prios};

    // Enable shaderInt64 + shaderBufferInt64Atomics on backend device for CuRast 64-bit Visibility Buffer!
    // Walk app's pNext chain (DXVK/vkd3d pass VkPhysicalDeviceFeatures2 + Vulkan11/12/13 + EXT features) safely!
    VkPhysicalDeviceRobustness2FeaturesEXT r2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
    r2.robustBufferAccess2 = VK_TRUE;
    r2.robustImageAccess2 = VK_TRUE;
    r2.nullDescriptor = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &r2};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f11};
    f12.shaderBufferInt64Atomics = VK_TRUE;
    f12.timelineSemaphore = VK_TRUE;
    f12.descriptorIndexing = VK_TRUE;
    f12.shaderUniformBufferArrayNonUniformIndexing = VK_TRUE;
    f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    f12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 qf2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q12};
    if (spd->inst->fn.GetPhysicalDeviceFeatures2)
        spd->inst->fn.GetPhysicalDeviceFeatures2(spd->real_pd, &qf2);
    const bool tbuf_bl_ok = (q12.shaderUniformTexelBufferArrayNonUniformIndexing == VK_TRUE &&
                             q12.descriptorBindingUniformTexelBufferUpdateAfterBind == VK_TRUE);
    f12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    f12.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
    f12.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
    if (tbuf_bl_ok) {
        f12.shaderUniformTexelBufferArrayNonUniformIndexing = VK_TRUE;
        f12.descriptorBindingUniformTexelBufferUpdateAfterBind = VK_TRUE;
    }
    f12.descriptorBindingPartiallyBound = VK_TRUE;
    f12.runtimeDescriptorArray = VK_TRUE;
    f12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f12};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceCustomBorderColorFeaturesEXT cbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT vad{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT};
    VkPhysicalDeviceDepthClipEnableFeaturesEXT dce{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT};
    VkPhysicalDeviceTransformFeedbackFeaturesEXT tfb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};
    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mdt{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT};
    VkPhysicalDeviceBorderColorSwizzleFeaturesEXT bcs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT};
    VkPhysicalDeviceImage2DViewOf3DFeaturesEXT i2d3d{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT};
    VkPhysicalDeviceImageViewMinLodFeaturesEXT ivml{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT};
    VkPhysicalDeviceConditionalRenderingFeaturesEXT crf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
    VkPhysicalDeviceIndexTypeUint8FeaturesEXT iu8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT};
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT sia64{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT saf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesNV csd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV};
    VkPhysicalDeviceShaderClockFeaturesKHR sclk{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wmel{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR ssucf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR};
    VkPhysicalDevice4444FormatsFeaturesEXT f4444{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT};
    VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT tba{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT};
    VkPhysicalDeviceDepthClipControlFeaturesEXT dcc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceDepthClampZeroOneFeaturesEXT dczo{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT};
    VkPhysicalDeviceProvokingVertexFeaturesEXT pv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT};
    VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT nscm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT};
    VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT isv3d{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT};
    VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT afll{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT};
    VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT ptlr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT eds1{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT eds2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
    void* tail_next = &r2;
    auto chain_tail = [&](void* s) {
        reinterpret_cast<VkBaseOutStructure*>(s)->pNext = nullptr;
        reinterpret_cast<VkBaseOutStructure*>(tail_next)->pNext = reinterpret_cast<VkBaseOutStructure*>(s);
        tail_next = s;
    };
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13};
    if (pCreateInfo && pCreateInfo->pEnabledFeatures) f2.features = *pCreateInfo->pEnabledFeatures;
    if (pCreateInfo && pCreateInfo->pNext) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
                f2.features = reinterpret_cast<const VkPhysicalDeviceFeatures2*>(n)->features;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) {
                f11 = *reinterpret_cast<const VkPhysicalDeviceVulkan11Features*>(n);
                if (f11.storageInputOutput16) f12.shaderFloat16 = VK_TRUE;
                f11.storageInputOutput16 = VK_FALSE; // emulated in lowered compute shaders; backend compute driver may not advertise it
                f11.pNext = &r2;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
                f12 = *reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(n);
                f12.pNext = &f11;
                f12.shaderBufferInt64Atomics = VK_TRUE;
                f12.timelineSemaphore = VK_TRUE;
                f12.descriptorIndexing = VK_TRUE;
                f12.shaderUniformBufferArrayNonUniformIndexing = VK_TRUE;
                f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
                f12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                f12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                f12.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
                f12.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                f12.descriptorBindingPartiallyBound = VK_TRUE;
                f12.runtimeDescriptorArray = VK_TRUE;
                f12.bufferDeviceAddress = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) {
                f13 = *reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(n);
                f13.pNext = &f12;
                f13.dynamicRendering = VK_TRUE;
                f13.synchronization2 = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES) {
                const auto* di = reinterpret_cast<const VkPhysicalDeviceDescriptorIndexingFeatures*>(n);
                f12.descriptorIndexing = VK_TRUE;
                if (di->shaderInputAttachmentArrayDynamicIndexing) f12.shaderInputAttachmentArrayDynamicIndexing = VK_TRUE;
                if (di->shaderUniformTexelBufferArrayDynamicIndexing) f12.shaderUniformTexelBufferArrayDynamicIndexing = VK_TRUE;
                if (di->shaderStorageTexelBufferArrayDynamicIndexing) f12.shaderStorageTexelBufferArrayDynamicIndexing = VK_TRUE;
                if (di->shaderUniformBufferArrayNonUniformIndexing) f12.shaderUniformBufferArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderSampledImageArrayNonUniformIndexing) f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderStorageBufferArrayNonUniformIndexing) f12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderStorageImageArrayNonUniformIndexing) f12.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderInputAttachmentArrayNonUniformIndexing) f12.shaderInputAttachmentArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderUniformTexelBufferArrayNonUniformIndexing) f12.shaderUniformTexelBufferArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderStorageTexelBufferArrayNonUniformIndexing) f12.shaderStorageTexelBufferArrayNonUniformIndexing = VK_TRUE;
                if (di->descriptorBindingUniformBufferUpdateAfterBind) f12.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingSampledImageUpdateAfterBind) f12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingStorageImageUpdateAfterBind) f12.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingStorageBufferUpdateAfterBind) f12.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingUniformTexelBufferUpdateAfterBind) f12.descriptorBindingUniformTexelBufferUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingStorageTexelBufferUpdateAfterBind) f12.descriptorBindingStorageTexelBufferUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingUpdateUnusedWhilePending) f12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
                if (di->descriptorBindingPartiallyBound) f12.descriptorBindingPartiallyBound = VK_TRUE;
                if (di->descriptorBindingVariableDescriptorCount) f12.descriptorBindingVariableDescriptorCount = VK_TRUE;
                if (di->runtimeDescriptorArray) f12.runtimeDescriptorArray = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) {
                const auto* bda = reinterpret_cast<const VkPhysicalDeviceBufferDeviceAddressFeatures*>(n);
                if (bda->bufferDeviceAddress) f12.bufferDeviceAddress = VK_TRUE;
                if (bda->bufferDeviceAddressCaptureReplay) f12.bufferDeviceAddressCaptureReplay = VK_TRUE;
                if (bda->bufferDeviceAddressMultiDevice) f12.bufferDeviceAddressMultiDevice = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES) {
                const auto* sa = reinterpret_cast<const VkPhysicalDeviceShaderAtomicInt64Features*>(n);
                if (sa->shaderBufferInt64Atomics) f12.shaderBufferInt64Atomics = VK_TRUE;
                if (sa->shaderSharedInt64Atomics) f12.shaderSharedInt64Atomics = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceShaderDrawParametersFeatures*>(n)->shaderDrawParameters)
                    f11.shaderDrawParameters = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceMaintenance4Features*>(n)->maintenance4)
                    f13.maintenance4 = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
                f12.timelineSemaphore = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceScalarBlockLayoutFeatures*>(n)->scalarBlockLayout) f12.scalarBlockLayout = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceShaderFloat16Int8Features*>(n);
                if (s->shaderFloat16) f12.shaderFloat16 = VK_TRUE;
                if (s->shaderInt8) f12.shaderInt8 = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDevice16BitStorageFeatures*>(n);
                if (s->storageBuffer16BitAccess) f11.storageBuffer16BitAccess = VK_TRUE;
                if (s->uniformAndStorageBuffer16BitAccess) f11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
                if (s->storagePushConstant16) f11.storagePushConstant16 = VK_TRUE;
                if (s->storageInputOutput16) f12.shaderFloat16 = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDevice8BitStorageFeatures*>(n);
                if (s->storageBuffer8BitAccess) f12.storageBuffer8BitAccess = VK_TRUE;
                if (s->uniformAndStorageBuffer8BitAccess) f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
                if (s->storagePushConstant8) f12.storagePushConstant8 = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures*>(n)->shaderSubgroupExtendedTypes)
                    f12.shaderSubgroupExtendedTypes = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceUniformBufferStandardLayoutFeatures*>(n)->uniformBufferStandardLayout)
                    f12.uniformBufferStandardLayout = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceVulkanMemoryModelFeatures*>(n);
                if (s->vulkanMemoryModel) f12.vulkanMemoryModel = VK_TRUE;
                if (s->vulkanMemoryModelDeviceScope) f12.vulkanMemoryModelDeviceScope = VK_TRUE;
                if (s->vulkanMemoryModelAvailabilityVisibilityChains) f12.vulkanMemoryModelAvailabilityVisibilityChains = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceHostQueryResetFeatures*>(n)->hostQueryReset) f12.hostQueryReset = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures*>(n)->separateDepthStencilLayouts)
                    f12.separateDepthStencilLayouts = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceImagelessFramebufferFeatures*>(n)->imagelessFramebuffer)
                    f12.imagelessFramebuffer = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures*>(n)->shaderDemoteToHelperInvocation)
                    f13.shaderDemoteToHelperInvocation = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceShaderTerminateInvocationFeatures*>(n)->shaderTerminateInvocation)
                    f13.shaderTerminateInvocation = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceSubgroupSizeControlFeatures*>(n);
                if (s->subgroupSizeControl) f13.subgroupSizeControl = VK_TRUE;
                if (s->computeFullSubgroups) f13.computeFullSubgroups = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceInlineUniformBlockFeatures*>(n);
                if (s->inlineUniformBlock) f13.inlineUniformBlock = VK_TRUE;
                if (s->descriptorBindingInlineUniformBlockUpdateAfterBind) f13.descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceShaderIntegerDotProductFeatures*>(n)->shaderIntegerDotProduct)
                    f13.shaderIntegerDotProduct = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures*>(n)->shaderZeroInitializeWorkgroupMemory)
                    f13.shaderZeroInitializeWorkgroupMemory = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceImageRobustnessFeatures*>(n)->robustImageAccess)
                    f13.robustImageAccess = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDevicePipelineCreationCacheControlFeatures*>(n)->pipelineCreationCacheControl)
                    f13.pipelineCreationCacheControl = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDevicePrivateDataFeatures*>(n)->privateData)
                    f13.privateData = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceVariablePointersFeatures*>(n);
                if (s->variablePointersStorageBuffer) f11.variablePointersStorageBuffer = VK_TRUE;
                if (s->variablePointers) f11.variablePointers = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceMultiviewFeatures*>(n);
                if (s->multiview) f11.multiview = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT) {
                cbc = *reinterpret_cast<const VkPhysicalDeviceCustomBorderColorFeaturesEXT*>(n); chain_tail(&cbc);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT) {
                vad = *reinterpret_cast<const VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT*>(n); chain_tail(&vad);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT) {
                dce = *reinterpret_cast<const VkPhysicalDeviceDepthClipEnableFeaturesEXT*>(n); chain_tail(&dce);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT) {
                tfb = *reinterpret_cast<const VkPhysicalDeviceTransformFeedbackFeaturesEXT*>(n); chain_tail(&tfb);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT) {
                mdt = *reinterpret_cast<const VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT*>(n); chain_tail(&mdt);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT) {
                bcs = *reinterpret_cast<const VkPhysicalDeviceBorderColorSwizzleFeaturesEXT*>(n); chain_tail(&bcs);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT) {
                i2d3d = *reinterpret_cast<const VkPhysicalDeviceImage2DViewOf3DFeaturesEXT*>(n); chain_tail(&i2d3d);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT) {
                ivml = *reinterpret_cast<const VkPhysicalDeviceImageViewMinLodFeaturesEXT*>(n); chain_tail(&ivml);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT) {
                crf = *reinterpret_cast<const VkPhysicalDeviceConditionalRenderingFeaturesEXT*>(n); chain_tail(&crf);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT) {
                iu8 = *reinterpret_cast<const VkPhysicalDeviceIndexTypeUint8FeaturesEXT*>(n); chain_tail(&iu8);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT) {
                sia64 = *reinterpret_cast<const VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT*>(n); chain_tail(&sia64);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT) {
                saf = *reinterpret_cast<const VkPhysicalDeviceShaderAtomicFloatFeaturesEXT*>(n); chain_tail(&saf);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV) {
                csd = *reinterpret_cast<const VkPhysicalDeviceComputeShaderDerivativesFeaturesNV*>(n); chain_tail(&csd);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR) {
                sclk = *reinterpret_cast<const VkPhysicalDeviceShaderClockFeaturesKHR*>(n); chain_tail(&sclk);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR) {
                wmel = *reinterpret_cast<const VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR*>(n); chain_tail(&wmel);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR) {
                ssucf = *reinterpret_cast<const VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR*>(n); chain_tail(&ssucf);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT) {
                f4444 = *reinterpret_cast<const VkPhysicalDevice4444FormatsFeaturesEXT*>(n); chain_tail(&f4444);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT) {
                tba = *reinterpret_cast<const VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT*>(n); chain_tail(&tba);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT) {
                dcc = *reinterpret_cast<const VkPhysicalDeviceDepthClipControlFeaturesEXT*>(n); chain_tail(&dcc);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT) {
                dczo = *reinterpret_cast<const VkPhysicalDeviceDepthClampZeroOneFeaturesEXT*>(n); chain_tail(&dczo);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT) {
                pv = *reinterpret_cast<const VkPhysicalDeviceProvokingVertexFeaturesEXT*>(n); chain_tail(&pv);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT) {
                nscm = *reinterpret_cast<const VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT*>(n); chain_tail(&nscm);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT) {
                isv3d = *reinterpret_cast<const VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT*>(n); chain_tail(&isv3d);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT) {
                afll = *reinterpret_cast<const VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT*>(n); chain_tail(&afll);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT) {
                ptlr = *reinterpret_cast<const VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT*>(n); chain_tail(&ptlr);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT) {
                eds1 = *reinterpret_cast<const VkPhysicalDeviceExtendedDynamicStateFeaturesEXT*>(n); chain_tail(&eds1);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT) {
                eds2 = *reinterpret_cast<const VkPhysicalDeviceExtendedDynamicState2FeaturesEXT*>(n); chain_tail(&eds2);
            } else if (n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT) {
                fprintf(stderr, "[SmRast] NOTE: CreateDevice unhandled pNext sType=%u\n", (unsigned)n->sType);
            }
        }
    }
    f2.features.shaderInt64 = VK_TRUE;
    f2.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
    if (qf2.features.imageCubeArray) f2.features.imageCubeArray = VK_TRUE;
    sm_sanitize_sparse_features(spd, &f2.features);

    std::vector<const char*> bexts;
    if (spd->caps.supports_extension(VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME))
        bexts.push_back(VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME);
    bool has_r2 = false, has_pd = false;
    if (pCreateInfo) {
        for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
            const char* e = pCreateInfo->ppEnabledExtensionNames[i];
            if (strcmp(e, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, "VK_KHR_swapchain_mutable_format") == 0) continue;
            if (strcmp(e, VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, "VK_KHR_load_store_op_none") == 0) continue;
            if (strcmp(e, VK_KHR_MAINTENANCE_5_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_MAINTENANCE_6_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, "VK_EXT_dynamic_rendering_unused_attachments") == 0) continue;
            if (strcmp(e, "VK_EXT_line_rasterization") == 0) continue;
            if (strcmp(e, "VK_KHR_line_rasterization") == 0) continue;
            if (strcmp(e, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME) == 0) has_r2 = true;
            if (strcmp(e, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) has_pd = true;
            bexts.push_back(e);
        }
    }
    if (!has_r2 && spd->caps.has_robustness2) bexts.push_back(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
    if (!has_pd && spd->caps.has_push_descriptor) bexts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    auto maybe_add_bext = [&](const char* name) -> bool {
        for (const char* e : bexts) if (strcmp(e, name) == 0) return true;
        if (spd->caps.supports_extension(name)) { bexts.push_back(name); return true; }
        return false;
    };
    maybe_add_bext(VK_NVX_BINARY_IMPORT_EXTENSION_NAME);
    bool want_ext_mem = maybe_add_bext(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME) &&
                        maybe_add_bext(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    bool want_ext_sem = maybe_add_bext(VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME) &&
                        maybe_add_bext(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);

    VkDeviceCreateInfo bdci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci, 0, nullptr,
                            (uint32_t)bexts.size(), bexts.data(), nullptr};
    VkDevice rdev = VK_NULL_HANDLE;
    VkResult r = spd->inst->fn.CreateDevice(spd->real_pd, &bdci, nullptr, &rdev);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[SmRast] ERROR: backend vkCreateDevice(qf=%u) failed: %d\n", spd->backend_compute_qf, r);
        return r;
    }

    auto* dev = new SmDevice();
    set_loader_magic_value(dev);
    dev->pd = spd;
    dev->real_dev = rdev;
    auto gdpa = spd->inst->fn.GetDeviceProcAddr;
#define LOAD_D(name) dev->fn.name = (PFN_vk##name)gdpa(rdev, "vk" #name)
    LOAD_D(DestroyDevice); LOAD_D(GetDeviceQueue); LOAD_D(DeviceWaitIdle);
    LOAD_D(QueueSubmit); LOAD_D(QueueSubmit2); LOAD_D(QueueBindSparse); LOAD_D(QueueWaitIdle);
    if (!dev->fn.QueueSubmit2) dev->fn.QueueSubmit2 = (PFN_vkQueueSubmit2)gdpa(rdev, "vkQueueSubmit2KHR");
    LOAD_D(AllocateMemory); LOAD_D(FreeMemory); LOAD_D(MapMemory); LOAD_D(UnmapMemory);
    LOAD_D(FlushMappedMemoryRanges); LOAD_D(InvalidateMappedMemoryRanges);
    LOAD_D(CreateBuffer); LOAD_D(DestroyBuffer); LOAD_D(GetBufferMemoryRequirements); LOAD_D(BindBufferMemory);
    LOAD_D(CreateImage); LOAD_D(DestroyImage); LOAD_D(GetImageMemoryRequirements); LOAD_D(BindImageMemory); LOAD_D(GetImageSubresourceLayout);
    LOAD_D(CreateImageView); LOAD_D(DestroyImageView); LOAD_D(CreateSampler); LOAD_D(DestroySampler);
    LOAD_D(CreateShaderModule); LOAD_D(DestroyShaderModule);
    LOAD_D(CreateDescriptorSetLayout); LOAD_D(DestroyDescriptorSetLayout);
    LOAD_D(CreatePipelineLayout); LOAD_D(DestroyPipelineLayout);
    LOAD_D(CreateComputePipelines); LOAD_D(DestroyPipeline);
    LOAD_D(CreatePipelineCache); LOAD_D(DestroyPipelineCache); LOAD_D(GetPipelineCacheData);
    LOAD_D(CreateDescriptorPool); LOAD_D(DestroyDescriptorPool); LOAD_D(ResetDescriptorPool);
    LOAD_D(AllocateDescriptorSets); LOAD_D(FreeDescriptorSets); LOAD_D(UpdateDescriptorSets);
    LOAD_D(CreateCommandPool); LOAD_D(DestroyCommandPool); LOAD_D(ResetCommandPool);
    LOAD_D(AllocateCommandBuffers); LOAD_D(FreeCommandBuffers);
    LOAD_D(BeginCommandBuffer); LOAD_D(EndCommandBuffer); LOAD_D(ResetCommandBuffer);
    LOAD_D(CreateFence); LOAD_D(DestroyFence); LOAD_D(ResetFences); LOAD_D(GetFenceStatus); LOAD_D(WaitForFences);
    LOAD_D(CreateSemaphore); LOAD_D(DestroySemaphore);
    LOAD_D(GetSemaphoreCounterValue);
    if (!dev->fn.GetSemaphoreCounterValue) dev->fn.GetSemaphoreCounterValue = (PFN_vkGetSemaphoreCounterValue)gdpa(rdev, "vkGetSemaphoreCounterValueKHR");
    LOAD_D(WaitSemaphores);
    if (!dev->fn.WaitSemaphores) dev->fn.WaitSemaphores = (PFN_vkWaitSemaphores)gdpa(rdev, "vkWaitSemaphoresKHR");
    LOAD_D(SignalSemaphore);
    if (!dev->fn.SignalSemaphore) dev->fn.SignalSemaphore = (PFN_vkSignalSemaphore)gdpa(rdev, "vkSignalSemaphoreKHR");
    LOAD_D(CreateEvent); LOAD_D(DestroyEvent); LOAD_D(GetEventStatus); LOAD_D(SetEvent); LOAD_D(ResetEvent);
    LOAD_D(CreateQueryPool); LOAD_D(CreateBufferView); LOAD_D(DestroyBufferView);
    LOAD_D(CmdBindPipeline); LOAD_D(CmdBindDescriptorSets); LOAD_D(CmdPushConstants);
    LOAD_D(CmdPushDescriptorSetKHR);
    LOAD_D(CmdDispatch); LOAD_D(CmdDispatchIndirect);
    LOAD_D(CmdCopyBuffer); LOAD_D(CmdCopyImage); LOAD_D(CmdCopyBufferToImage); LOAD_D(CmdCopyImageToBuffer);
    LOAD_D(CmdFillBuffer); LOAD_D(CmdUpdateBuffer); LOAD_D(CmdClearColorImage); LOAD_D(CmdPipelineBarrier);
    LOAD_D(GetBufferDeviceAddress);
    if (!dev->fn.GetBufferDeviceAddress) dev->fn.GetBufferDeviceAddress = (PFN_vkGetBufferDeviceAddress)gdpa(rdev, "vkGetBufferDeviceAddressKHR");
    LOAD_D(CreateCuModuleNVX); LOAD_D(DestroyCuModuleNVX);
    LOAD_D(CreateCuFunctionNVX); LOAD_D(DestroyCuFunctionNVX);
    LOAD_D(CmdCuLaunchKernelNVX);
    LOAD_D(GetMemoryFdKHR);
    LOAD_D(GetSemaphoreFdKHR);
    dev->hopper.has_ext_mem_fd = want_ext_mem && (dev->fn.GetMemoryFdKHR != nullptr);
    dev->hopper.has_ext_sem_fd = want_ext_sem && (dev->fn.GetSemaphoreFdKHR != nullptr);
    dev->has_bda = (dev->fn.GetBufferDeviceAddress != nullptr) && spd->profile.enable_bda;
    dev->has_tbuf_bindless = tbuf_bl_ok && spd->profile.enable_bindless && (dev->fn.CreateBufferView != nullptr);
#undef LOAD_D

    dev->queues.reserve(n_queues);
    for (uint32_t qi = 0; qi < n_queues; ++qi) {
        auto* sq = new SmQueue();
        set_loader_magic_value(sq);
        sq->dev = dev;
        sq->q_idx = qi;
        dev->fn.GetDeviceQueue(rdev, spd->backend_compute_qf, qi, &sq->real_q);
        dev->queues.push_back(sq);
    }
    uint32_t q_cursor = 0;
    for (uint32_t f = 0; f < 2u; ++f) {
        for (uint32_t k = 0; k < req_qf[f]; ++k) {
            uint32_t idx = (q_cursor < n_queues) ? q_cursor++ : (k % n_queues);
            dev->qf_queues[f].push_back(dev->queues[idx]);
        }
    }
    dev->main_queue = !dev->qf_queues[0].empty() ? dev->qf_queues[0][0] : dev->queues[0];
    // v1.9 Reserve remaining dedicated backend compute queues (qf[2] q[q_cursor..n_queues-1]) for internal Multi-Queue Async Compute DAG!
    for (uint32_t qi = q_cursor; qi < n_queues; ++qi) {
        dev->dag_async_queues.push_back(dev->queues[qi]);
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        dev->dag_lane_sem[i] = VK_NULL_HANDLE;
        dev->dag_lane_seq[i].store(0ULL, std::memory_order_relaxed);
    }
    if (!dev->dag_async_queues.empty() && dev->fn.QueueSubmit2 != nullptr) {
        uint32_t num_lanes = 1u + (uint32_t)std::min<size_t>(dev->dag_async_queues.size(), 7u);
        VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &stci, 0};
        bool ok_sems = true;
        for (uint32_t L = 0; L < num_lanes; ++L) {
            if (dev->fn.CreateSemaphore(dev->real_dev, &sci, nullptr, &dev->dag_lane_sem[L]) != VK_SUCCESS) {
                ok_sems = false;
                break;
            }
        }
        if (!ok_sems) {
            for (uint32_t L = 0; L < 8u; ++L) {
                if (dev->dag_lane_sem[L]) {
                    dev->fn.DestroySemaphore(dev->real_dev, dev->dag_lane_sem[L], nullptr);
                    dev->dag_lane_sem[L] = VK_NULL_HANDLE;
                }
            }
            dev->dag_async_queues.clear();
        }
    }

    VkDescriptorSetLayoutCreateInfo edci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr};
    dev->fn.CreateDescriptorSetLayout(dev->real_dev, &edci, nullptr, &dev->empty_dsl);

    if (!sm_init_raster_engine(dev)) {
        fprintf(stderr, "[SmRast] ERROR: sm_init_raster_engine failed!\n");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    *pDevice = reinterpret_cast<VkDevice>(dev);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL sm_DestroyDevice(VkDevice device, const VkAllocationCallbacks*) {
    auto* dev = reinterpret_cast<SmDevice*>(device);
    if (!dev) return;
    if (getenv("SMRAST_DEBUG_DISPATCH") != nullptr) {
        fprintf(stderr,
                "[SmRast][DispatchSummary] mode=%s opt=%llu ref=%llu (forced_ref=%llu side_fx=%llu interlock=%llu blend=%llu stencil=%llu frag_depth=%llu other=%llu)\n",
                sm_raster_path_mode_name(sm_get_raster_path_mode()),
                (unsigned long long)g_sm_prof.dispatch_optimized.load(),
                (unsigned long long)g_sm_prof.dispatch_reference.load(),
                (unsigned long long)g_sm_prof.fb_forced_ref.load(),
                (unsigned long long)g_sm_prof.fb_side_effects.load(),
                (unsigned long long)g_sm_prof.fb_interlock.load(),
                (unsigned long long)g_sm_prof.fb_blend.load(),
                (unsigned long long)g_sm_prof.fb_stencil.load(),
                (unsigned long long)g_sm_prof.fb_frag_depth.load(),
                (unsigned long long)g_sm_prof.fb_other.load());
    }
    for (auto& kv : dev->vs_pipe_cache) {
        if (kv.second) dev->fn.DestroyPipeline(dev->real_dev, kv.second, nullptr);
    }
    dev->vs_pipe_cache.clear();
    for (auto& kv : dev->vs_quad_pipe_cache) {
        if (kv.second) dev->fn.DestroyPipeline(dev->real_dev, kv.second, nullptr);
    }
    dev->vs_quad_pipe_cache.clear();
    for (auto& kv : dev->vs_layout_cache) {
        if (kv.second) dev->fn.DestroyPipelineLayout(dev->real_dev, kv.second, nullptr);
    }
    dev->vs_layout_cache.clear();
    if (dev->empty_dsl) {
        dev->fn.DestroyDescriptorSetLayout(dev->real_dev, dev->empty_dsl, nullptr);
        dev->empty_dsl = VK_NULL_HANDLE;
    }
    sm_destroy_raster_engine(dev);
    for (uint32_t L = 0; L < 8u; ++L) {
        if (dev->dag_lane_sem[L]) {
            dev->fn.DestroySemaphore(dev->real_dev, dev->dag_lane_sem[L], nullptr);
            dev->dag_lane_sem[L] = VK_NULL_HANDLE;
        }
    }
    dev->dag_async_queues.clear();
    dev->fn.DestroyDevice(dev->real_dev, nullptr);
    for (auto* sq : dev->queues) delete sq;
    dev->queues.clear();
    dev->main_queue = nullptr;
    delete dev;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue) {
    auto* dev = reinterpret_cast<SmDevice*>(device);
    SmQueue* sq = dev->main_queue;
    if (queueFamilyIndex < 2u && !dev->qf_queues[queueFamilyIndex].empty()) {
        const auto& qv = dev->qf_queues[queueFamilyIndex];
        sq = qv[queueIndex % qv.size()];
    } else if (!dev->queues.empty()) {
        sq = dev->queues[queueIndex % dev->queues.size()];
    }
    *pQueue = reinterpret_cast<VkQueue>(sq);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_DeviceWaitIdle(VkDevice device) {
    auto* dev = reinterpret_cast<SmDevice*>(device);
    return dev->fn.DeviceWaitIdle(dev->real_dev);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_QueueWaitIdle(VkQueue queue) {
    auto* q = reinterpret_cast<SmQueue*>(queue);
    std::lock_guard<std::mutex> qlk(q->mtx);
    return q->dev->fn.QueueWaitIdle(q->real_q);
}

// v1.9 Multi-Queue Async Compute DAG Submission Engine (H20 8x qf[2] + Hardware Timeline Semaphore!)
static VkResult sm_dag_execute_submit2(SmQueue* q, uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
    SmDevice* dev = q->dev;
    constexpr uint32_t MAX_DAG_LANES = 8u;
    const uint32_t num_lanes = 1u + (uint32_t)std::min<size_t>(dev->dag_async_queues.size(), MAX_DAG_LANES - 1u);
    std::lock_guard<std::mutex> dlk(dev->dag_submit_mtx);

    std::vector<VkSubmitInfo2> lane_subs[MAX_DAG_LANES];
    std::deque<std::vector<VkSemaphoreSubmitInfo>> all_waits, all_sigs;
    std::deque<VkCommandBufferSubmitInfo> all_cbs;

    for (uint32_t si = 0; si < count; ++si) {
        const auto& S = submits[si];
        std::vector<VkSemaphoreSubmitInfo> app_waits, app_sigs;
        if (S.waitSemaphoreInfoCount > 0 && S.pWaitSemaphoreInfos) {
            app_waits.assign(S.pWaitSemaphoreInfos, S.pWaitSemaphoreInfos + S.waitSemaphoreInfoCount);
            for (auto& ws : app_waits) ws.stageMask = sanitize_stage_mask2(ws.stageMask);
        }
        if (S.signalSemaphoreInfoCount > 0 && S.pSignalSemaphoreInfos) {
            app_sigs.assign(S.pSignalSemaphoreInfos, S.pSignalSemaphoreInfos + S.signalSemaphoreInfoCount);
            for (auto& ss : app_sigs) ss.stageMask = sanitize_stage_mask2(ss.stageMask);
        }
        if (S.commandBufferInfoCount == 0u || !S.pCommandBufferInfos) {
            all_waits.push_back(std::move(app_waits));
            all_sigs.push_back(std::move(app_sigs));
            const auto& wv = all_waits.back();
            const auto& sv = all_sigs.back();
            lane_subs[0].push_back(VkSubmitInfo2{
                VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, S.flags,
                (uint32_t)wv.size(), wv.empty() ? nullptr : wv.data(),
                0u, nullptr,
                (uint32_t)sv.size(), sv.empty() ? nullptr : sv.data()
            });
            continue;
        }
        for (uint32_t ci = 0; ci < S.commandBufferInfoCount; ++ci) {
            auto* scb = reinterpret_cast<SmCommandBuffer*>(S.pCommandBufferInfos[ci].commandBuffer);
            const bool is_first_cb = (ci == 0u);
            const bool is_last_cb  = (ci + 1u == S.commandBufferInfoCount);
            const uint32_t dmask   = S.pCommandBufferInfos[ci].deviceMask;
            if (scb->dag_segs.empty()) {
                all_waits.emplace_back();
                all_sigs.emplace_back();
                if (is_first_cb) all_waits.back() = app_waits;
                if (is_last_cb)  all_sigs.back()  = app_sigs;
                all_cbs.push_back(VkCommandBufferSubmitInfo{
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, scb->real_cb, dmask
                });
                const auto& wv = all_waits.back();
                const auto& sv = all_sigs.back();
                lane_subs[0].push_back(VkSubmitInfo2{
                    VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, S.flags,
                    (uint32_t)wv.size(), wv.empty() ? nullptr : wv.data(),
                    1u, &all_cbs.back(),
                    (uint32_t)sv.size(), sv.empty() ? nullptr : sv.data()
                });
                continue;
            }
            const uint32_t M = (uint32_t)scb->dag_segs.size();
            const uint32_t N = M + 1u;
            std::vector<SmDagSeg> segs(N);
            for (uint32_t k = 0; k < M; ++k) {
                segs[k] = scb->dag_segs[k];
                if (segs[k].lane >= num_lanes) segs[k].lane = 0u;
            }
            segs[M].cb = scb->real_cb;
            segs[M].lane = 0u;
            segs[M].pred_cnt = scb->dag_cur_pred_cnt;
            for (uint32_t p = 0; p < scb->dag_cur_pred_cnt && p < 8u; ++p) segs[M].preds[p] = scb->dag_cur_preds[p];

            std::vector<uint8_t> need_sig(N, 0u);
            for (uint32_t k = 0; k < N; ++k) {
                for (uint32_t pi = 0; pi < segs[k].pred_cnt && pi < 8u; ++pi) {
                    uint32_t p = segs[k].preds[pi];
                    if (p < k && segs[p].lane != segs[k].lane) need_sig[p] = 1u;
                }
            }
            std::vector<uint64_t> tv(N, 0ULL);
            for (uint32_t k = 0; k < N; ++k) {
                if (need_sig[k]) {
                    const uint32_t Lk = segs[k].lane;
                    tv[k] = dev->dag_lane_seq[Lk].fetch_add(1, std::memory_order_relaxed) + 1ULL;
                }
            }
            for (uint32_t k = 0; k < N; ++k) {
                const uint32_t L = segs[k].lane;
                all_waits.emplace_back();
                auto& wv = all_waits.back();
                if (is_first_cb && k == 0u && !app_waits.empty())
                    wv.insert(wv.end(), app_waits.begin(), app_waits.end());
                for (uint32_t pi = 0; pi < segs[k].pred_cnt && pi < 8u; ++pi) {
                    uint32_t p = segs[k].preds[pi];
                    if (p < k && segs[p].lane != L && tv[p] != 0ULL) {
                        wv.push_back(VkSemaphoreSubmitInfo{
                            VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                            dev->dag_lane_sem[segs[p].lane], tv[p],
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            0u
                        });
                    }
                }
                all_sigs.emplace_back();
                auto& sv = all_sigs.back();
                if (need_sig[k] && tv[k] != 0ULL) {
                    sv.push_back(VkSemaphoreSubmitInfo{
                        VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                        dev->dag_lane_sem[L], tv[k],
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        0u
                    });
                }
                if (is_last_cb && k == M && !app_sigs.empty())
                    sv.insert(sv.end(), app_sigs.begin(), app_sigs.end());
                all_cbs.push_back(VkCommandBufferSubmitInfo{
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, segs[k].cb, dmask
                });
                lane_subs[L].push_back(VkSubmitInfo2{
                    VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, S.flags,
                    (uint32_t)wv.size(), wv.empty() ? nullptr : wv.data(),
                    1u, &all_cbs.back(),
                    (uint32_t)sv.size(), sv.empty() ? nullptr : sv.data()
                });
            }
        }
    }

    VkResult r = VK_SUCCESS;
    {
        std::lock_guard<std::mutex> qlk(q->mtx);
        r = dev->fn.QueueSubmit2(q->real_q, (uint32_t)lane_subs[0].size(),
                                 lane_subs[0].empty() ? nullptr : lane_subs[0].data(), fence);
    }
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[SmRast] ERROR: DAG QueueSubmit2(lane=0, n=%zu) failed: %d\n", lane_subs[0].size(), (int)r);
        return r;
    }
    for (uint32_t L = 1u; L < num_lanes; ++L) {
        if (lane_subs[L].empty()) continue;
        SmQueue* aq = dev->dag_async_queues[L - 1u];
        std::lock_guard<std::mutex> aqlk(aq->mtx);
        VkResult ar = dev->fn.QueueSubmit2(aq->real_q, (uint32_t)lane_subs[L].size(), lane_subs[L].data(), VK_NULL_HANDLE);
        if (ar != VK_SUCCESS) {
            fprintf(stderr, "[SmRast] ERROR: DAG QueueSubmit2(lane=%u, n=%zu) failed: %d\n", L, lane_subs[L].size(), (int)ar);
            return ar;
        }
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_QueueSubmit(
        VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_sfence(); // Flush CPU Write-Combining buffers to HBM3 BAR1 before GPU doorbell!
#endif
    auto* q = reinterpret_cast<SmQueue*>(queue);
    if (sm_graph_dump_active()) {
        for (uint32_t i = 0; i < submitCount; ++i) {
            fprintf(stderr, "[SmGraph] SUBMIT1(sub=%u/%u ncb=%u wait=%u sig=%u fence=%p cbs=",
                    i, submitCount, pSubmits[i].commandBufferCount, pSubmits[i].waitSemaphoreCount,
                    pSubmits[i].signalSemaphoreCount, (void*)fence);
            for (uint32_t j = 0; j < pSubmits[i].commandBufferCount; ++j)
                fprintf(stderr, "%s%p", j ? "," : "", (void*)pSubmits[i].pCommandBuffers[j]);
            fprintf(stderr, ")\n");
        }
    }
    bool has_cluster_segs = false;
    bool has_dag_segs = false;
    for (uint32_t i = 0; i < submitCount; ++i) {
        for (uint32_t j = 0; j < pSubmits[i].commandBufferCount; ++j) {
            auto* scb = reinterpret_cast<SmCommandBuffer*>(pSubmits[i].pCommandBuffers[j]);
            if (!scb->cluster_segs.empty()) has_cluster_segs = true;
            if (!scb->dag_segs.empty())     has_dag_segs = true;
        }
    }
    if (has_dag_segs && !has_cluster_segs && q->dev->fn.QueueSubmit2 != nullptr) {
        std::vector<VkSubmitInfo2> s2(submitCount);
        std::deque<std::vector<VkSemaphoreSubmitInfo>> ws2, ss2;
        std::deque<std::vector<VkCommandBufferSubmitInfo>> cb2;
        for (uint32_t i = 0; i < submitCount; ++i) {
            const auto& S = pSubmits[i];
            const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(S.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                    break;
                }
            }
            ws2.emplace_back();
            for (uint32_t w = 0; w < S.waitSemaphoreCount; ++w) {
                uint64_t val = (tsi && w < tsi->waitSemaphoreValueCount && tsi->pWaitSemaphoreValues) ? tsi->pWaitSemaphoreValues[w] : 0ULL;
                VkPipelineStageFlags2 st = S.pWaitDstStageMask ? sanitize_stage_mask2((VkPipelineStageFlags2)S.pWaitDstStageMask[w]) : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                ws2.back().push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, S.pWaitSemaphores[w], val, st, 0u});
            }
            cb2.emplace_back();
            for (uint32_t c = 0; c < S.commandBufferCount; ++c)
                cb2.back().push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, S.pCommandBuffers[c], 0u});
            ss2.emplace_back();
            for (uint32_t s = 0; s < S.signalSemaphoreCount; ++s) {
                uint64_t val = (tsi && s < tsi->signalSemaphoreValueCount && tsi->pSignalSemaphoreValues) ? tsi->pSignalSemaphoreValues[s] : 0ULL;
                ss2.back().push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, S.pSignalSemaphores[s], val, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0u});
            }
            s2[i] = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0u,
                     (uint32_t)ws2.back().size(), ws2.back().empty() ? nullptr : ws2.back().data(),
                     (uint32_t)cb2.back().size(), cb2.back().empty() ? nullptr : cb2.back().data(),
                     (uint32_t)ss2.back().size(), ss2.back().empty() ? nullptr : ss2.back().data()};
        }
        VkResult r = sm_dag_execute_submit2(q, submitCount, s2.data(), fence);
        if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
        return r;
    }
    if (has_cluster_segs) {
        std::lock_guard<std::mutex> qlk(q->mtx);
        VkResult r = VK_SUCCESS;
        for (uint32_t i = 0; i < submitCount; ++i) {
            const auto& S = pSubmits[i];
            std::vector<VkSemaphore> cur_waits(S.pWaitSemaphores, S.pWaitSemaphores + S.waitSemaphoreCount);
            std::vector<VkPipelineStageFlags> cur_stages;
            cur_stages.reserve(S.waitSemaphoreCount);
            for (uint32_t w = 0; w < S.waitSemaphoreCount; ++w)
                cur_stages.push_back(S.pWaitDstStageMask ? sanitize_stage_mask(S.pWaitDstStageMask[w]) : (VkPipelineStageFlags)VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            for (uint32_t j = 0; j < S.commandBufferCount; ++j) {
                auto* scb = reinterpret_cast<SmCommandBuffer*>(S.pCommandBuffers[j]);
                for (const auto& seg : scb->cluster_segs) {
                    VkSemaphore cu_done = VK_NULL_HANDLE;
                    if (!sm_hopper_cluster_exec_supertile_bin_fine(
                            q->dev, q->real_q, seg.pre_cb,
                            seg.cu_tris_ptr, seg.cu_vis_ptr, seg.cu_depth_ptr, seg.cu_hiz_ptr,
                            seg.total_tris, seg.W, seg.H, seg.tx, seg.ty,
                            seg.fine_flags, seg.fine_flags2, seg.min_db, seg.max_db,
                            &cu_done, (uint32_t)cur_waits.size(),
                            cur_waits.empty() ? nullptr : cur_waits.data(),
                            cur_stages.empty() ? nullptr : cur_stages.data())) {
                        return VK_ERROR_DEVICE_LOST;
                    }
                    cur_waits.clear(); cur_stages.clear();
                    if (cu_done != VK_NULL_HANDLE) {
                        cur_waits.push_back(cu_done);
                        cur_stages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    }
                }
                bool is_last_cb = (j + 1u == S.commandBufferCount);
                bool is_last_sub = (i + 1u == submitCount);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr,
                                (uint32_t)cur_waits.size(),
                                cur_waits.empty() ? nullptr : cur_waits.data(),
                                cur_stages.empty() ? nullptr : cur_stages.data(),
                                1, &scb->real_cb,
                                is_last_cb ? S.signalSemaphoreCount : 0u,
                                is_last_cb ? S.pSignalSemaphores : nullptr};
                r = q->dev->fn.QueueSubmit(q->real_q, 1, &si, (is_last_cb && is_last_sub) ? fence : VK_NULL_HANDLE);
                if (r != VK_SUCCESS) return r;
                cur_waits.clear(); cur_stages.clear();
            }
            if (S.commandBufferCount == 0u) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr,
                                (uint32_t)cur_waits.size(),
                                cur_waits.empty() ? nullptr : cur_waits.data(),
                                cur_stages.empty() ? nullptr : cur_stages.data(),
                                0, nullptr, S.signalSemaphoreCount, S.pSignalSemaphores};
                r = q->dev->fn.QueueSubmit(q->real_q, 1, &si, (i + 1u == submitCount) ? fence : VK_NULL_HANDLE);
                if (r != VK_SUCCESS) return r;
            }
        }
        if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
        return r;
    }
    std::vector<VkSubmitInfo> mod(submitCount);
    std::vector<std::vector<VkCommandBuffer>> cbs(submitCount);
    std::vector<std::vector<VkPipelineStageFlags>> stages(submitCount);
    for (uint32_t i = 0; i < submitCount; ++i) {
        mod[i] = pSubmits[i];
        cbs[i].resize(pSubmits[i].commandBufferCount);
        for (uint32_t j = 0; j < pSubmits[i].commandBufferCount; ++j)
            cbs[i][j] = reinterpret_cast<SmCommandBuffer*>(pSubmits[i].pCommandBuffers[j])->real_cb;
        mod[i].pCommandBuffers = cbs[i].data();
        if (pSubmits[i].waitSemaphoreCount && pSubmits[i].pWaitDstStageMask) {
            stages[i].resize(pSubmits[i].waitSemaphoreCount);
            for (uint32_t j = 0; j < pSubmits[i].waitSemaphoreCount; ++j)
                stages[i][j] = sanitize_stage_mask(pSubmits[i].pWaitDstStageMask[j]);
            mod[i].pWaitDstStageMask = stages[i].data();
        }
    }
    VkResult r;
    {
        std::lock_guard<std::mutex> qlk(q->mtx);
        r = q->dev->fn.QueueSubmit(q->real_q, submitCount, mod.data(), fence);
    }
    if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
    SM_TRACE("QueueSubmit(n=%u, fence=%p) -> %d", submitCount, (void*)fence, (int)r);
    if (r != VK_SUCCESS) fprintf(stderr, "[SmRast] ERROR: QueueSubmit returned %d\n", (int)r);
    return r;
}

// =============================================================================
// Memory, Buffer, Image, ImageView, Sampler (Native H20 HBM3 + TMUs!)
// =============================================================================
static inline uint32_t sm_next_idx_cache_epoch(SmDevice* dev) {
    uint32_t g = dev->idx_cache_epoch.fetch_add(1, std::memory_order_relaxed);
    if (g == 0u) g = dev->idx_cache_epoch.fetch_add(1, std::memory_order_relaxed);
    return g;
}
static void emit_compute_barrier(SmCommandBuffer* scb);
static inline void sm_disable_idx_cache(SmBuffer* sb, const char* /*why*/ = nullptr, VkDeviceSize /*off*/ = 0, VkDeviceSize /*rng*/ = 0);
static inline void sm_bump_idx_cache_gen(SmDevice* dev, SmBuffer* sb, SmCommandBuffer* /*scb*/ = nullptr) {
    if (sb && sb->idx_cache_eligible.load(std::memory_order_relaxed)) {
        sb->idx_cache_gen.store(sm_next_idx_cache_epoch(dev), std::memory_order_release);
    }
}
static inline void sm_disable_idx_cache(SmBuffer* sb, const char* /*why*/, VkDeviceSize /*off*/, VkDeviceSize /*rng*/) {
    if (sb && sb->idx_cache_eligible.exchange(false, std::memory_order_acq_rel)) {
        sb->idx_cache_gen.store(0u, std::memory_order_release);
    }
}
static inline void sm_record_mem_props(SmDevice* dev, const VkMemoryAllocateInfo* a, VkDeviceMemory m) {
    if (!dev || !dev->pd || !a || m == VK_NULL_HANDLE) return;
    if (a->memoryTypeIndex < dev->pd->mem_props.memoryTypeCount) {
        VkMemoryPropertyFlags pf = dev->pd->mem_props.memoryTypes[a->memoryTypeIndex].propertyFlags;
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->mem_props_map[m] = pf;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_AllocateMemory(VkDevice d, const VkMemoryAllocateInfo* a, const VkAllocationCallbacks* c, VkDeviceMemory* m) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!a) return dev->fn.AllocateMemory(dev->real_dev, a, c, m);
    if (!a->pNext) {
        if (!dev->has_bda) {
            VkResult r = dev->fn.AllocateMemory(dev->real_dev, a, c, m);
            if (r == VK_SUCCESS && m) sm_record_mem_props(dev, a, *m);
            return r;
        }
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryAllocateInfo mai = *a;
        mai.pNext = &afi;
        if (mai.allocationSize > 0 && (mai.allocationSize & 0xFFFFULL) != 0)
            mai.allocationSize = (mai.allocationSize + 0xFFFFULL) & ~0xFFFFULL;
        VkResult r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
        if (r == VK_SUCCESS && m) sm_record_mem_props(dev, a, *m);
        return r;
    }
    // Unwrap VkMemoryDedicatedAllocateInfo (SmImage*/SmBuffer* -> real Vulkan handle, and omit for linear_aliased
    // images whose VkDeviceMemory is private/dedicated!) and ensure BDA flag is set on non-import allocations.
    bool has_dedicated = false;
    bool has_bda = false;
    bool has_imp = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) {
            has_dedicated = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) {
            if (reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(n)->flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)
                has_bda = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
            has_imp = true;
        }
    }
    VkMemoryAllocateInfo mai = *a;
    VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    VkMemoryPriorityAllocateInfoEXT prio{VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT};
    VkMemoryOpaqueCaptureAddressAllocateInfo oca{VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO};
    VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    bool use_dai = false, use_afi = false, use_prio = false, use_oca = false, use_exp = false, use_imp = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) {
            dai = *reinterpret_cast<const VkMemoryDedicatedAllocateInfo*>(n);
            dai.pNext = nullptr;
            bool skip_dai = false;
            if (dai.image != VK_NULL_HANDLE) {
                auto* si = from_h<SmImage>(dai.image);
                if (si && si->linear_aliased) {
                    skip_dai = true;
                } else {
                    dai.image = si ? si->real_img : VK_NULL_HANDLE;
                }
            }
            if (dai.buffer != VK_NULL_HANDLE) {
                auto* sb = from_h<SmBuffer>(dai.buffer);
                dai.buffer = sb ? sb->real_buf : VK_NULL_HANDLE;
            }
            if (!skip_dai && (dai.image != VK_NULL_HANDLE || dai.buffer != VK_NULL_HANDLE)) use_dai = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) {
            afi = *reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(n); afi.pNext = nullptr; use_afi = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT) {
            prio = *reinterpret_cast<const VkMemoryPriorityAllocateInfoEXT*>(n); prio.pNext = nullptr; use_prio = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO) {
            oca = *reinterpret_cast<const VkMemoryOpaqueCaptureAddressAllocateInfo*>(n); oca.pNext = nullptr; use_oca = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO) {
            exp = *reinterpret_cast<const VkExportMemoryAllocateInfo*>(n); exp.pNext = nullptr; use_exp = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
            imp = *reinterpret_cast<const VkImportMemoryFdInfoKHR*>(n); imp.pNext = nullptr; use_imp = true;
        }
    }
    if (dev->has_bda && !has_imp && !(use_dai && dai.image != VK_NULL_HANDLE)) {
        afi.flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        use_afi = true;
        has_bda = true;
    }
    if (has_bda && !has_dedicated && !use_dai && mai.allocationSize > 0 && (mai.allocationSize & 0xFFFFULL) != 0) {
        mai.allocationSize = (mai.allocationSize + 0xFFFFULL) & ~0xFFFFULL;
    }
    mai.pNext = nullptr;
    auto link_m = [&](void* s) {
        reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(mai.pNext));
        mai.pNext = s;
    };
    if (use_dai)  link_m(&dai);
    if (use_afi)  link_m(&afi);
    if (use_prio) link_m(&prio);
    if (use_oca)  link_m(&oca);
    if (use_exp)  link_m(&exp);
    if (use_imp)  link_m(&imp);
    VkResult r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    if (r == VK_SUCCESS && m) sm_record_mem_props(dev, a, *m);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL sm_FreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* c) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (m != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->mem_props_map.erase(m);
        if (!dev->bda_queried_ranges.empty()) {
            dev->bda_queried_ranges.erase(
                std::remove_if(dev->bda_queried_ranges.begin(), dev->bda_queried_ranges.end(),
                               [m](const SmDevice::SmMemRange& r) { return r.mem == m; }),
                dev->bda_queried_ranges.end());
        }
    }
    dev->fn.FreeMemory(dev->real_dev, m, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_MapMemory(VkDevice d, VkDeviceMemory m, VkDeviceSize o, VkDeviceSize s, VkMemoryMapFlags f, void** p) {
    return reinterpret_cast<SmDevice*>(d)->fn.MapMemory(reinterpret_cast<SmDevice*>(d)->real_dev, m, o, s, f, p);
}
static VKAPI_ATTR void VKAPI_CALL sm_UnmapMemory(VkDevice d, VkDeviceMemory m) {
    reinterpret_cast<SmDevice*>(d)->fn.UnmapMemory(reinterpret_cast<SmDevice*>(d)->real_dev, m);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_FlushMappedMemoryRanges(VkDevice d, uint32_t n, const VkMappedMemoryRange* r) {
    return reinterpret_cast<SmDevice*>(d)->fn.FlushMappedMemoryRanges(reinterpret_cast<SmDevice*>(d)->real_dev, n, r);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_InvalidateMappedMemoryRanges(VkDevice d, uint32_t n, const VkMappedMemoryRange* r) {
    return reinterpret_cast<SmDevice*>(d)->fn.InvalidateMappedMemoryRanges(reinterpret_cast<SmDevice*>(d)->real_dev, n, r);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateBuffer(VkDevice d, const VkBufferCreateInfo* ci, const VkAllocationCallbacks*, VkBuffer* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkBufferCreateInfo bci = *ci;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            bci.usage |= (VkBufferUsageFlags)reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n)->usage;
            if (bci.pNext == n) bci.pNext = n->pNext;
            else bci.pNext = nullptr;
        }
    }
    VkBufferUsageFlags app_usage = bci.usage;
    // Every vertex/index/uniform buffer must also be readable as a STORAGE_BUFFER (+ BDA for Bindless UBO Mega-Batching!)
    bci.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (dev->has_bda) bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    // Pad physical VkBuffer size to 16-byte alignment (while preserving logical sb->size = ci->size)
    // so 32-bit BDA fetches of 8-bit/16-bit index buffers (e.g. 6-byte u16 or 3-byte u8 buffers) can NEVER read OOB!
    if (bci.size > 0 && bci.size <= (UINT64_MAX - 15ULL)) {
        VkDeviceSize padded = (bci.size + 15ULL) & ~15ULL;
        VkDeviceSize max_bsz = dev->pd->props.limits.maxStorageBufferRange;
        if (max_bsz == 0 || padded <= max_bsz || bci.size < 4096ULL) bci.size = padded;
    }
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bci.queueFamilyIndexCount = 0; bci.pQueueFamilyIndices = nullptr;
    VkBuffer rb = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &rb);
    if (r != VK_SUCCESS) return r;
    auto* sb = new SmBuffer();
    sb->real_buf = rb;
    sb->size = ci->size;
    sb->usage = bci.usage;
    sb->bda_addr = 0;
    sb->app_usage = app_usage;
    sb->res_id = dev->next_res_id.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->live_buf_id[rb] = sb->res_id;
    }
    *out = to_h<VkBuffer>(sb);
    return VK_SUCCESS;
}
static inline void sm_invalidate_ds_caches(SmDevice* dev) {
    std::lock_guard<std::mutex> lk(dev->mtx);
    dev->rast.vs_ds_cache.clear();
    dev->rast.gs_ds_cache.clear();
    dev->rast.fs_ds_cache.clear();
    dev->rast.bin_ds_cache.clear();
    dev->rast.fine_ds_cache.clear();
    dev->rast.dep_ds_cache.clear();
    dev->rast.hiz_ds_cache.clear();
    dev->rast.ind_prep_ds_cache.clear();
    dev->rast.ds_cache_gen.fetch_add(1, std::memory_order_release);
}
static inline uint64_t sm_hash_bufs(const VkBuffer* b, uint32_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t v = (uint64_t)(uintptr_t)b[i];
        h ^= v; h *= 1099511628211ULL;
        h ^= (v >> 32); h *= 1099511628211ULL;
    }
    return h;
}
static inline uint64_t sm_ds_bind_key(VkDescriptorSet ds, uint32_t binding) {
    return ((uint64_t)(uintptr_t)ds * 11400714819323198485ULL) ^ ((uint64_t)binding * 0x9E3779B97F4A7C15ULL);
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks*) {
    if (!b) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(b);
    sm_invalidate_ds_caches(dev);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        // v2.0 O(1) resource invalidation (zero O(N) scan of ds_res_bindings / ds_dyn_ubo_bindings / buf_view_map!)
        dev->live_buf_id.erase(sb->real_buf);
        for (VkBufferView bv : sb->live_bviews) {
            dev->buf_view_map.erase(bv);
            dev->buf_view_kind.erase(bv);
            dev->live_bview_id.erase(bv);
        }
        sb->live_bviews.clear();
        dev->idx_cache_bufs.erase(std::remove(dev->idx_cache_bufs.begin(), dev->idx_cache_bufs.end(), sb), dev->idx_cache_bufs.end());
        dev->ds_res_gen.fetch_add(1, std::memory_order_release);
        dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
    }
    dev->fn.DestroyBuffer(dev->real_dev, sb->real_buf, nullptr);
    delete sb;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetBufferMemoryRequirements(VkDevice d, VkBuffer b, VkMemoryRequirements* mr) {
    reinterpret_cast<SmDevice*>(d)->fn.GetBufferMemoryRequirements(reinterpret_cast<SmDevice*>(d)->real_dev, from_h<SmBuffer>(b)->real_buf, mr);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_BindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(b);
    VkResult r = dev->fn.BindBufferMemory(dev->real_dev, sb->real_buf, m, o);
    if (r == VK_SUCCESS) {
        if (dev->has_bda && (sb->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sb->real_buf};
            sb->bda_addr = dev->fn.GetBufferDeviceAddress(dev->real_dev, &ai);
        }
        sb->bound_mem = m;
        sb->bound_off = o;
        sb->idx_cache_eligible.store(false, std::memory_order_relaxed);
        sb->idx_cache_gen.store(0u, std::memory_order_relaxed);
        // Any non-HOST_VISIBLE DEVICE_LOCAL buffer with INDEX_BUFFER_BIT starts eligible; runtime hooks
        // immediately disable caching on SSBO/storage-texel/XFB bindings and track exact memory-range BDA aliasing
        // so non-BDA static index buffers stay 100% L2-hot in the lock-free Seqlock index-scan cache!
        if ((sb->app_usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) != 0 && m != VK_NULL_HANDLE) {
            VkMemoryPropertyFlags pf = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            bool aliased_bda = sb->app_bda_queried.load(std::memory_order_acquire);
            {
                std::lock_guard<std::mutex> lk(dev->mtx);
                auto it = dev->mem_props_map.find(m);
                if (it != dev->mem_props_map.end()) pf = it->second;
                if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
                    const VkDeviceSize s0 = o, e0 = o + sb->size;
                    for (const auto& rr : dev->bda_queried_ranges) {
                        if (rr.mem == m && rr.start < e0 && s0 < rr.end) { aliased_bda = true; break; }
                    }
                    if (std::find(dev->idx_cache_bufs.begin(), dev->idx_cache_bufs.end(), sb) == dev->idx_cache_bufs.end())
                        dev->idx_cache_bufs.push_back(sb);
                }
            }
            if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
                if (aliased_bda) {
                    sb->app_bda_queried.store(true, std::memory_order_release);
                    dev->idx_cache_any_bda_queried.store(true, std::memory_order_release);
                }
                sb->idx_cache_gen.store(sm_next_idx_cache_epoch(dev), std::memory_order_release);
                sb->idx_cache_eligible.store(true, std::memory_order_release);
            }
        }
    }
    return r;
}

static VkFormatFeatureFlags sm_get_linear_fmt_feats(SmDevice* dev, VkFormat fmt) {
    uint32_t k = (uint32_t)fmt;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = dev->linear_fmt_feats.find(k);
        if (it != dev->linear_fmt_feats.end()) return it->second;
    }
    VkFormatProperties fp{};
    if (dev->pd && dev->pd->inst && dev->pd->inst->fn.GetPhysicalDeviceFormatProperties)
        dev->pd->inst->fn.GetPhysicalDeviceFormatProperties(dev->pd->real_pd, fmt, &fp);
    std::lock_guard<std::mutex> lk(dev->mtx);
    dev->linear_fmt_feats[k] = fp.linearTilingFeatures;
    return fp.linearTilingFeatures;
}

static bool sm_can_linear_alias(SmDevice* dev, const VkImageCreateInfo* ci) {
    // v1.3 Safe Dedicated-Memory Zero-Copy Linear-Aliasing (ENABLED BY DEFAULT!):
    //   Backed by a private SmRast-owned VkDeviceMemory (ZERO OPTIMAL images in that allocation ->
    //   0% bufferImageGranularity L2 PTE corruption even when app uses suballocated heaps!),
    //   and permanently resident in VK_IMAGE_LAYOUT_GENERAL -> ZERO SyncA2I, ZERO SyncI2A, ZERO layout transitions!
    static const bool kEnableLinearAlias = (getenv("SMRAST_NO_LINEAR_ALIAS") == nullptr);
    if (!kEnableLinearAlias || !ci) return false;
    auto reject = [&](const char* why) -> bool {
        if (g_sm_diag_en && (ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && ci->extent.width >= 64) {
            static std::atomic<int> diag_rt_cnt{0};
            if (diag_rt_cnt.fetch_add(1, std::memory_order_relaxed) < 40) {
                fprintf(stderr, "[SmRast-DIAG-RT] REJECT(%s): %ux%u fmt=%d mips=%u lay=%u samp=%u usage=0x%x flags=0x%x til=%d\n",
                        why, ci->extent.width, ci->extent.height, (int)ci->format, ci->mipLevels, ci->arrayLayers,
                        (unsigned)ci->samples, (unsigned)ci->usage, (unsigned)ci->flags, (int)ci->tiling);
                fflush(stderr);
            }
        }
        return false;
    };
    bool is_dep = is_depth_format(ci->format);
    if (is_dep) {
        static const bool kEnableDepthLin = (getenv("SMRAST_NO_DEPTH_ALIAS") == nullptr);
        if (!kEnableDepthLin || (ci->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0) return false;
        if (ci->samples != VK_SAMPLE_COUNT_1_BIT || ci->imageType != VK_IMAGE_TYPE_2D ||
            ci->mipLevels != 1 || ci->arrayLayers != 1 || ci->extent.depth != 1 ||
            ci->extent.width < 64 || ci->extent.height < 64 || ci->tiling != VK_IMAGE_TILING_OPTIMAL) return false;
        if ((ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                          VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT |
                          VK_IMAGE_CREATE_ALIAS_BIT)) != 0) return false;
        if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) return false;
        VkFormatFeatureFlags lf = sm_get_linear_fmt_feats(dev, VK_FORMAT_R32_SFLOAT);
        VkFormatFeatureFlags req_lf = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        return (lf & req_lf) == req_lf;
    }
    if ((ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) return false;
    if (ci->imageType != VK_IMAGE_TYPE_2D || ci->mipLevels != 1 || ci->arrayLayers != 1 || ci->extent.depth != 1) return reject("dims_mip_lay");
    if (ci->samples != VK_SAMPLE_COUNT_1_BIT) {
        // v1.6 Tight-pitch 1x-emulated MSAA RTs (real_img is already 1x!): linear-alias when row pitch has 0 padding!
        uint32_t bpp_ms = sm_format_exact_bpp(ci->format);
        if (bpp_ms == 0 || ((ci->extent.width * bpp_ms) & 255u) != 0u) return reject("msaa");
    }
    if (ci->extent.width < 4 || ci->extent.height < 4) return false;
    if (ci->tiling != VK_IMAGE_TILING_OPTIMAL) return reject("tiling");
    if ((ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT |
                      VK_IMAGE_CREATE_ALIAS_BIT)) != 0) return reject("flags");
    if (sm_format_bpp(ci->format) != sm_format_exact_bpp(ci->format)) return reject("bpp");
    VkFormatFeatureFlags lf = sm_get_linear_fmt_feats(dev, ci->format);
    VkFormatFeatureFlags req_lf = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) req_lf |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if ((lf & req_lf) != req_lf) return reject((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) ? "storage_lin" : "lin_feats");
    // If MUTABLE_FORMAT_BIT with format list (e.g. DXVK _TYPELESS UNORM/SRGB G-Buffers), verify all view formats support LINEAR sampling + identical bpp
    if (ci->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) {
        uint32_t base_bpp = sm_format_exact_bpp(ci->format);
        VkFormatFeatureFlags mreq = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) mreq |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                const auto* fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(n);
                for (uint32_t i = 0; i < fl->viewFormatCount && fl->pViewFormats; ++i) {
                    VkFormat vf = fl->pViewFormats[i];
                    if (sm_format_exact_bpp(vf) != base_bpp) return reject("mut_bpp");
                    if ((sm_get_linear_fmt_feats(dev, vf) & mreq) != mreq) return reject("mut_feats");
                }
            }
        }
    }
    if (g_sm_diag_en) {
        static std::atomic<int> diag_ok_cnt{0};
        if (diag_ok_cnt.fetch_add(1, std::memory_order_relaxed) < 40) {
            fprintf(stderr, "[SmRast-DIAG-RT] ACCEPT: %ux%u fmt=%d usage=0x%x flags=0x%x\n",
                    ci->extent.width, ci->extent.height, (int)ci->format, (unsigned)ci->usage, (unsigned)ci->flags);
            fflush(stderr);
        }
    }
    return true;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateImage(VkDevice d, const VkImageCreateInfo* ci, const VkAllocationCallbacks*, VkImage* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkImageCreateInfo ici = *ci;
    bool depth = is_depth_format(ci->format);
    bool stencil = is_stencil_format(ci->format);
    // Strip GRAPHICS attachment bits & MSAA samples when creating real H20 image; add transfer bits for clean Compute interop!
    ici.usage = (ci->usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
              | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (ci->usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    if (depth) {
        // Store depth in real H20 image as R32_SFLOAT if sampled/transfer, and linear attach_buf for rasterizer
        ici.format = VK_FORMAT_R32_SFLOAT;
        ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ici.pNext = nullptr; // avoid VkImageFormatListCreateInfo format mismatch with R32_SFLOAT
        ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    }
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.queueFamilyIndexCount = 0; ici.pQueueFamilyIndices = nullptr;

    // v1.3 Safe Dedicated-Memory Zero-Copy Linear-Aliased Color G-Buffer Fast-Path:
    //   Back LINEAR real_img + attach_buf on a private dedicated SmRast-owned VkDeviceMemory
    //   (ZERO OPTIMAL images share this memory -> 0% bufferImageGranularity PTE hazard!),
    //   and keep permanently resident in VK_IMAGE_LAYOUT_GENERAL -> ZERO SyncA2I & ZERO SyncI2A copies!
    VkImage ri = VK_NULL_HANDLE;
    VkBuffer alias_buf = VK_NULL_HANDLE;
    VkDeviceMemory alias_priv_mem = VK_NULL_HANDLE;
    VkDeviceSize alias_priv_sz = 0;
    bool alias_exported_fd = false;
    bool linear_aliased = false;
    uint32_t row_stride_px = 0;
    VkDeviceSize row_pitch_bytes = 0;

    if (dev->pd->profile.enable_linear_aliasing && sm_can_linear_alias(dev, ci)) {
            bool want_dep_exp = depth && dev->hopper.has_ext_mem_fd &&
                                (getenv("SMRAST_HOPPER_CLUSTER") != nullptr || getenv("SMRAST_HOPPER_CLUSTER_INIT") != nullptr);
            VkExternalMemoryImageCreateInfo emici{
                VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, nullptr,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            };
            VkImageCreateInfo lci = ici;
            lci.tiling = VK_IMAGE_TILING_LINEAR;
            lci.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
            lci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (want_dep_exp) { emici.pNext = lci.pNext; lci.pNext = &emici; }
            VkImage limg = VK_NULL_HANDLE;
            if (dev->fn.CreateImage(dev->real_dev, &lci, nullptr, &limg) == VK_SUCCESS) {
                VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
                VkSubresourceLayout sl{};
                dev->fn.GetImageSubresourceLayout(dev->real_dev, limg, &sub, &sl);
                VkMemoryRequirements imr{};
                dev->fn.GetImageMemoryRequirements(dev->real_dev, limg, &imr);
                uint32_t bpp = depth ? 4u : sm_format_bpp(ci->format);
                bool pitch_ok = depth ? (sl.rowPitch == (VkDeviceSize)ci->extent.width * 4u)
                                      : (sl.rowPitch >= (VkDeviceSize)ci->extent.width * bpp);
                if (sl.offset == 0 && pitch_ok &&
                    (sl.rowPitch % bpp) == 0 && (sl.rowPitch % 4) == 0 &&
                    sl.rowPitch * ci->extent.height <= imr.size) {
                    VkDeviceSize bsz = std::max<VkDeviceSize>(256, std::max(imr.size, sl.rowPitch * ci->extent.height));
                    VkBufferUsageFlags lbuf_u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    if (dev->has_bda) lbuf_u |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                    VkExternalMemoryBufferCreateInfo embci{
                        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr,
                        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                    };
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, want_dep_exp ? &embci : nullptr, 0, bsz,
                        lbuf_u,
                        VK_SHARING_MODE_EXCLUSIVE};
                    VkBuffer lbuf = VK_NULL_HANDLE;
                    if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &lbuf) == VK_SUCCESS) {
                        VkMemoryRequirements bmr{};
                        dev->fn.GetBufferMemoryRequirements(dev->real_dev, lbuf, &bmr);
                        uint32_t common_bits = imr.memoryTypeBits & bmr.memoryTypeBits;
                        VkDeviceSize alloc_sz = std::max(imr.size, bmr.size);
                        VkDeviceMemory pmem = VK_NULL_HANDLE;
                        if (common_bits != 0) {
                            VkExportMemoryAllocateInfo pemai{
                                VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, nullptr,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                            };
                            VkMemoryAllocateFlagsInfo pafi{
                                VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                                want_dep_exp ? (void*)&pemai : nullptr,
                                VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0
                            };
                            void* pmai_next = dev->has_bda ? (void*)&pafi : (want_dep_exp ? (void*)&pemai : nullptr);
                            VkMemoryAllocateInfo pmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, pmai_next, alloc_sz,
                                sm_find_mem_type(dev->pd, common_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                            if (dev->fn.AllocateMemory(dev->real_dev, &pmai, nullptr, &pmem) == VK_SUCCESS) {
                                if (dev->fn.BindImageMemory(dev->real_dev, limg, pmem, 0) == VK_SUCCESS &&
                                    dev->fn.BindBufferMemory(dev->real_dev, lbuf, pmem, 0) == VK_SUCCESS) {
                                    ri = limg;
                                    alias_buf = lbuf;
                                    alias_priv_mem = pmem;
                                    alias_priv_sz = alloc_sz;
                                    alias_exported_fd = want_dep_exp;
                                    linear_aliased = true;
                                    row_pitch_bytes = sl.rowPitch;
                                    row_stride_px = (uint32_t)(sl.rowPitch / bpp);
                                } else {
                                    dev->fn.FreeMemory(dev->real_dev, pmem, nullptr);
                                    dev->fn.DestroyBuffer(dev->real_dev, lbuf, nullptr);
                                    dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                                }
                            } else {
                                dev->fn.DestroyBuffer(dev->real_dev, lbuf, nullptr);
                                dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                            }
                        } else {
                            dev->fn.DestroyBuffer(dev->real_dev, lbuf, nullptr);
                            dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                        }
                    } else {
                        dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                    }
                } else {
                    dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                }
            }
    }

    if (ri == VK_NULL_HANDLE) {
        VkResult r = dev->fn.CreateImage(dev->real_dev, &ici, nullptr, &ri);
        if (r != VK_SUCCESS) return r;
    }
    auto* si = new SmImage();
    si->real_img = ri;
    si->image_type = ci->imageType;
    si->format = ci->format;
    si->extent = ci->extent;
    si->mip_levels = ci->mipLevels;
    si->array_layers = ci->arrayLayers;
    si->usage = ci->usage;
    si->samples = ci->samples;
    si->is_depth = depth;
    si->has_stencil = stencil;
    si->is_aliased = ((ci->flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0);
    if (linear_aliased) {
        si->linear_aliased = true;
        si->row_pitch_bytes = row_pitch_bytes;
        si->row_stride_px = row_stride_px;
        si->attach_buf = alias_buf;
        si->attach_mem = VK_NULL_HANDLE;
        if (dev->has_bda && dev->fn.GetBufferDeviceAddress && alias_buf) {
            VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, alias_buf};
            si->attach_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
        }
        si->real_img_mem = alias_priv_mem;
        if (alias_exported_fd && dev->hopper.cluster_ext_ready) {
            sm_hopper_cluster_export_and_import_mem(dev, alias_priv_mem, alias_priv_sz,
                                                    &si->attach_cu_ptr, &si->attach_cu_ext);
        }
        si->attach_dirty = true;
        si->attach_mip = 0;
        si->attach_layer = 0;
        si->real_img_dirty_external = false;
        if (depth) sm_ensure_image_attach_buf(dev, si); // allocates hiz_buf while keeping alias_buf!
    }
    if (ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->storage_images.push_back(si);
    }
    if (!linear_aliased && (ci->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))) {
        sm_ensure_image_attach_buf(dev, si);
        if (stencil) sm_ensure_image_stencil_buf(dev, si);
    }
    SM_TRACE("CreateImage(%ux%u mips=%u lay=%u fmt=%d usage=0x%x til=%d alias=%d stride=%u)",
             ci->extent.width, ci->extent.height, ci->mipLevels, ci->arrayLayers,
             (int)ci->format, (unsigned)ci->usage, (int)ci->tiling, (int)linear_aliased, row_stride_px);
    *out = to_h<VkImage>(si);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyImage(VkDevice d, VkImage i, const VkAllocationCallbacks*) {
    if (!i) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        if (si->usage & VK_IMAGE_USAGE_STORAGE_BIT) {
            auto& v = dev->storage_images;
            v.erase(std::remove(v.begin(), v.end(), si), v.end());
        }
        for (auto& kv : dev->ds_bound_imgs) {
            auto& v = kv.second;
            v.erase(std::remove(v.begin(), v.end(), si), v.end());
        }
    }
    if (si->attach_buf || si->hiz_buf || si->stencil_buf) sm_invalidate_ds_caches(dev);
    if (si->attach_cu_ext || si->attach_cu_ptr) {
        sm_hopper_cluster_free_imported_mem(dev, si->attach_cu_ext, si->attach_cu_ptr);
        si->attach_cu_ext = nullptr; si->attach_cu_ptr = 0;
    }
    if (si->hiz_cu_ext || si->hiz_cu_ptr) {
        sm_hopper_cluster_free_imported_mem(dev, si->hiz_cu_ext, si->hiz_cu_ptr);
        si->hiz_cu_ext = nullptr; si->hiz_cu_ptr = 0;
    }
    if (si->attach_buf)       { dev->fn.DestroyBuffer(dev->real_dev, si->attach_buf, nullptr);  if (si->attach_mem) dev->fn.FreeMemory(dev->real_dev, si->attach_mem, nullptr); }
    if (si->hiz_buf)          { dev->fn.DestroyBuffer(dev->real_dev, si->hiz_buf, nullptr);     dev->fn.FreeMemory(dev->real_dev, si->hiz_mem, nullptr); }
    if (si->stencil_buf)      { dev->fn.DestroyBuffer(dev->real_dev, si->stencil_buf, nullptr); dev->fn.FreeMemory(dev->real_dev, si->stencil_mem, nullptr); }
    if (si->real_stencil_img) { dev->fn.DestroyImage(dev->real_dev, si->real_stencil_img, nullptr); dev->fn.FreeMemory(dev->real_dev, si->real_stencil_mem, nullptr); }
    if (si->host_buf)         { dev->fn.DestroyBuffer(dev->real_dev, si->host_buf, nullptr);    dev->fn.FreeMemory(dev->real_dev, si->host_mem, nullptr); }
    if (si->real_img)         dev->fn.DestroyImage(dev->real_dev, si->real_img, nullptr);
    if (si->real_img_mem)     dev->fn.FreeMemory(dev->real_dev, si->real_img_mem, nullptr);
    delete si;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetImageMemoryRequirements(VkDevice d, VkImage i, VkMemoryRequirements* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    dev->fn.GetImageMemoryRequirements(dev->real_dev, si->real_img, mr);
    if (si->linear_aliased && si->attach_buf) {
        VkMemoryRequirements bmr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, si->attach_buf, &bmr);
        if (bmr.size > mr->size) mr->size = bmr.size;
        if (bmr.alignment > mr->alignment) mr->alignment = bmr.alignment;
        if (mr->memoryTypeBits & bmr.memoryTypeBits) mr->memoryTypeBits &= bmr.memoryTypeBits;
    }
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_BindImageMemory(VkDevice d, VkImage i, VkDeviceMemory m, VkDeviceSize o) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    // v1.3 Safe Dedicated-Memory Linear-Aliasing: real_img & attach_buf are ALREADY bound to private si->real_img_mem!
    if (si->linear_aliased && si->real_img_mem != VK_NULL_HANDLE) {
        return VK_SUCCESS;
    }
    VkResult r = dev->fn.BindImageMemory(dev->real_dev, si->real_img, m, o);
    if (r == VK_SUCCESS && si->linear_aliased && si->attach_buf) {
        r = dev->fn.BindBufferMemory(dev->real_dev, si->attach_buf, m, o);
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetImageSubresourceLayout(VkDevice d, VkImage i, const VkImageSubresource* sr, VkSubresourceLayout* l) {
    reinterpret_cast<SmDevice*>(d)->fn.GetImageSubresourceLayout(reinterpret_cast<SmDevice*>(d)->real_dev, from_h<SmImage>(i)->real_img, sr, l);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateImageView(VkDevice d, const VkImageViewCreateInfo* ci, const VkAllocationCallbacks*, VkImageView* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(ci->image);
    VkImageViewCreateInfo ivci = *ci;
    ivci.image = si->real_img;
    // Sanitize VkImageViewUsageCreateInfo (strip COLOR_ATTACHMENT/DEPTH_STENCIL_ATTACHMENT bits stripped from real_img!)
    VkImageViewUsageCreateInfo san_ivu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    VkImageViewMinLodCreateInfoEXT san_minlod{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
    VkImageViewSlicedCreateInfoEXT san_sliced{VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT};
    bool has_ivu = false, has_minlod = false, has_sliced = false;
    if (ci->pNext) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO) {
                san_ivu = *reinterpret_cast<const VkImageViewUsageCreateInfo*>(n);
                san_ivu.pNext = nullptr;
                bool had_inp = (san_ivu.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) != 0;
                san_ivu.usage &= ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
                if (had_inp) san_ivu.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
                if (san_ivu.usage == 0) san_ivu.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                has_ivu = true;
            } else if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT) {
                san_minlod = *reinterpret_cast<const VkImageViewMinLodCreateInfoEXT*>(n);
                san_minlod.pNext = nullptr;
                has_minlod = true;
            } else if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT) {
                san_sliced = *reinterpret_cast<const VkImageViewSlicedCreateInfoEXT*>(n);
                san_sliced.pNext = nullptr;
                has_sliced = true;
            }
        }
        if (has_ivu) {
            ivci.pNext = nullptr;
            auto link = [&](void* s) {
                reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(ivci.pNext));
                ivci.pNext = s;
            };
            link(&san_ivu);
            if (has_minlod) link(&san_minlod);
            if (has_sliced) link(&san_sliced);
        }
    }
    bool is_stn_view = false;
    if (si->has_stencil &&
        (ci->subresourceRange.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) &&
        !(ci->subresourceRange.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        // Sampled Stencil Aspect SRV -> route to companion R32_UINT shadow VkImage (preserves ivci.components swizzle!)
        sm_ensure_image_stencil_buf(dev, si);
        if (si->real_stencil_img != VK_NULL_HANDLE) {
            ivci.image = si->real_stencil_img;
            ivci.format = VK_FORMAT_R32_UINT;
            ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            ivci.pNext = nullptr;
            is_stn_view = true;
        }
    } else if (si->is_depth) {
        ivci.format = VK_FORMAT_R32_SFLOAT;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.pNext = nullptr;
    }
    VkImageView rv = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateImageView(dev->real_dev, &ivci, nullptr, &rv);
    if (r != VK_SUCCESS) return r;
    auto* sv = new SmImageView{rv, si, ci->format,
                               ci->subresourceRange.baseMipLevel, ci->subresourceRange.levelCount,
                               ci->subresourceRange.baseArrayLayer, ci->subresourceRange.layerCount,
                               is_stn_view,
                               has_sliced ? san_sliced.sliceOffset : 0u,
                               has_sliced ? san_sliced.sliceCount : 1u,
                               ci->components, ci->viewType,
                               dev->next_res_id.fetch_add(1, std::memory_order_relaxed)};
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->live_iview_id[rv] = sv->res_id;
    }
    *out = to_h<VkImageView>(sv);
    return VK_SUCCESS;
}
static uint32_t sm_bindless_reg_tex(SmDevice* dev, VkImageView view, VkSampler samp, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view || !samp) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)(uintptr_t)samp * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto it = dev->rast.bl_tex_map.find(k);
    if (it != dev->rast.bl_tex_map.end()) return it->second;
    if (dev->rast.bl_tex_next >= SM_BINDLESS_MAX_TEX) return 0u;
    uint32_t slot = dev->rast.bl_tex_next++;
    VkDescriptorImageInfo di{samp, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           0, slot, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_tex_map[k] = slot;
    dev->rast.bl_tex_view_keys[view].push_back(k);
    dev->rast.bl_tex_samp_keys[samp].push_back(k);
    return slot;
}
static uint32_t sm_bindless_reg_img(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto it = dev->rast.bl_img_map.find(k);
    if (it != dev->rast.bl_img_map.end()) return it->second;
    if (dev->rast.bl_img_next >= SM_BINDLESS_MAX_IMG) return 0u;
    uint32_t slot = dev->rast.bl_img_next++;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           1, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_img_map[k] = slot;
    dev->rast.bl_img_view_keys[view].push_back(k);
    return slot;
}
static uint32_t sm_bindless_reg_img3d(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto it = dev->rast.bl_img3d_map.find(k);
    if (it != dev->rast.bl_img3d_map.end()) return it->second;
    if (dev->rast.bl_img3d_next >= SM_BINDLESS_MAX_IMG3D) return 0u;
    uint32_t slot = dev->rast.bl_img3d_next++;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           4, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_img3d_map[k] = slot;
    dev->rast.bl_img3d_view_keys[view].push_back(k);
    return slot;
}
static uint32_t sm_bindless_reg_cube(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto it = dev->rast.bl_cube_map.find(k);
    if (it != dev->rast.bl_cube_map.end()) return it->second;
    if (dev->rast.bl_cube_next >= SM_BINDLESS_MAX_CUBE) return 0u;
    uint32_t slot = dev->rast.bl_cube_next++;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           5, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_cube_map[k] = slot;
    dev->rast.bl_cube_view_keys[view].push_back(k);
    return slot;
}
static uint32_t sm_bindless_reg_cubearr(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto it = dev->rast.bl_cubearr_map.find(k);
    if (it != dev->rast.bl_cubearr_map.end()) return it->second;
    if (dev->rast.bl_cubearr_next >= SM_BINDLESS_MAX_CUBEARR) return 0u;
    uint32_t slot = dev->rast.bl_cubearr_next++;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           6, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_cubearr_map[k] = slot;
    dev->rast.bl_cubearr_view_keys[view].push_back(k);
    return slot;
}
static uint32_t sm_bindless_reg_samp(SmDevice* dev, VkSampler samp) {
    if (!dev->rast.has_bindless || !samp) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto it = dev->rast.bl_samp_map.find(samp);
    if (it != dev->rast.bl_samp_map.end()) return it->second;
    if (dev->rast.bl_samp_next >= SM_BINDLESS_MAX_SAMP) return 0u;
    uint32_t slot = dev->rast.bl_samp_next++;
    VkDescriptorImageInfo di{samp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           2, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_samp_map[samp] = slot;
    return slot;
}
static inline uint8_t sm_format_tbuf_kind(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_B8G8R8A8_UINT: case VK_FORMAT_A8B8G8R8_UINT_PACK32:
        case VK_FORMAT_A2R10G10B10_UINT_PACK32: case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_R16_UINT: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R64_UINT: case VK_FORMAT_R64G64_UINT: case VK_FORMAT_R64G64B64_UINT: case VK_FORMAT_R64G64B64A64_UINT:
            return 1u;
        case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_B8G8R8A8_SINT: case VK_FORMAT_A8B8G8R8_SINT_PACK32:
        case VK_FORMAT_A2R10G10B10_SINT_PACK32: case VK_FORMAT_A2B10G10R10_SINT_PACK32:
        case VK_FORMAT_R16_SINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32A32_SINT:
        case VK_FORMAT_R64_SINT: case VK_FORMAT_R64G64_SINT: case VK_FORMAT_R64G64B64_SINT: case VK_FORMAT_R64G64B64A64_SINT:
            return 2u;
        default:
            return 0u;
    }
}
static uint32_t sm_bindless_reg_tbuf(SmDevice* dev, VkBufferView bv, uint8_t& out_kind) {
    out_kind = 0u;
    if (!dev->rast.has_bindless_tbuf || !bv) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto kit = dev->buf_view_kind.find(bv);
    uint8_t kind = (kit != dev->buf_view_kind.end()) ? kit->second : 0u;
    if (kind > 2u) kind = 0u;
    out_kind = kind;
    auto it = dev->rast.bl_tbuf_map[kind].find(bv);
    if (it != dev->rast.bl_tbuf_map[kind].end()) return it->second;
    if (dev->rast.bl_tbuf_next[kind] >= SM_BINDLESS_MAX_TBUF) return 0u;
    uint32_t slot = dev->rast.bl_tbuf_next[kind]++;
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           7u + (uint32_t)kind, slot, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, nullptr, nullptr, &bv};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_tbuf_map[kind][bv] = slot;
    return slot;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks*) {
    if (!v) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sv = from_h<SmImageView>(v);
    if (dev->rast.has_bindless && sv->real_view) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto iit = dev->rast.bl_img_view_keys.find(sv->real_view);
        if (iit != dev->rast.bl_img_view_keys.end()) {
            for (uint64_t k : iit->second) dev->rast.bl_img_map.erase(k);
            dev->rast.bl_img_view_keys.erase(iit);
        }
        auto i3it = dev->rast.bl_img3d_view_keys.find(sv->real_view);
        if (i3it != dev->rast.bl_img3d_view_keys.end()) {
            for (uint64_t k : i3it->second) dev->rast.bl_img3d_map.erase(k);
            dev->rast.bl_img3d_view_keys.erase(i3it);
        }
        auto icit = dev->rast.bl_cube_view_keys.find(sv->real_view);
        if (icit != dev->rast.bl_cube_view_keys.end()) {
            for (uint64_t k : icit->second) dev->rast.bl_cube_map.erase(k);
            dev->rast.bl_cube_view_keys.erase(icit);
        }
        auto icait = dev->rast.bl_cubearr_view_keys.find(sv->real_view);
        if (icait != dev->rast.bl_cubearr_view_keys.end()) {
            for (uint64_t k : icait->second) dev->rast.bl_cubearr_map.erase(k);
            dev->rast.bl_cubearr_view_keys.erase(icait);
        }
        auto vit = dev->rast.bl_tex_view_keys.find(sv->real_view);
        if (vit != dev->rast.bl_tex_view_keys.end()) {
            for (uint64_t k : vit->second) dev->rast.bl_tex_map.erase(k);
            dev->rast.bl_tex_view_keys.erase(vit);
        }
        // v2.0 O(1) invalidation (zero O(N) scan of ds_res_bindings!)
        dev->live_iview_id.erase(sv->real_view);
        dev->ds_res_gen.fetch_add(1, std::memory_order_release);
    }
    dev->fn.DestroyImageView(dev->real_dev, sv->real_view, nullptr);
    delete sv;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSampler(VkDevice d, const VkSamplerCreateInfo* ci, const VkAllocationCallbacks* a, VkSampler* s) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkResult r = dev->fn.CreateSampler(dev->real_dev, ci, a, s);
    if (r == VK_SUCCESS && s && *s != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->live_samp_id[*s] = dev->next_res_id.fetch_add(1, std::memory_order_relaxed);
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroySampler(VkDevice d, VkSampler s, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (s) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->live_samp_id.erase(s);
        if (dev->rast.has_bindless) {
            dev->rast.bl_samp_map.erase(s);
            auto sit = dev->rast.bl_tex_samp_keys.find(s);
            if (sit != dev->rast.bl_tex_samp_keys.end()) {
                for (uint64_t k : sit->second) dev->rast.bl_tex_map.erase(k);
                dev->rast.bl_tex_samp_keys.erase(sit);
            }
            dev->ds_res_gen.fetch_add(1, std::memory_order_release);
        }
    }
    dev->fn.DestroySampler(dev->real_dev, s, a);
}

// =============================================================================
// Shaders, DescriptorSets, RenderPass, Framebuffer, PipelineLayouts, Pipelines
// =============================================================================
// Exact SPIR-V static type analysis: returns true ONLY if the module both declares
// OpCapability PhysicalStorageBufferAddresses (5347) AND executes a memory write
// (OpStore / OpCopyMemory* / mutating OpAtomic*) through a PhysicalStorageBuffer (5349) pointer!
static inline uint8_t sm_spirv_bda_write_mode(const uint32_t* w, size_t byte_sz) {
    if (!w || byte_sz < 20u || w[0] != 0x07230203u) return 0u;
    size_t nw = byte_sz / 4u;
    uint32_t bound = w[3];
    bool has_cap = false;
    for (size_t pos = 5u; pos < nw; ) {
        uint32_t hdr = w[pos];
        uint32_t wc = hdr >> 16u;
        uint32_t op = hdr & 0xFFFFu;
        if (wc == 0u || pos + wc > nw) break;
        if (op == 17u /* OpCapability */) {
            if (wc >= 2u && w[pos + 1u] == 5347u /* PhysicalStorageBufferAddresses */) {
                has_cap = true;
                break;
            }
        } else if (op != 10u && op != 11u && op != 14u && op != 15u && op != 16u) {
            break;
        }
        pos += wc;
    }
    if (!has_cap) return 0u;
    if (bound == 0u || bound > 4194304u) return 2u; // conservative fallback on huge/malformed bound
    constexpr uint8_t F_PSB_TYPE  = 1u << 0;
    constexpr uint8_t F_PSB_VAL   = 1u << 1;
    constexpr uint8_t F_PUSH_PTR  = 1u << 2;
    constexpr uint8_t F_LOCAL_VAR = 1u << 3;
    constexpr uint8_t F_HAS_PUSH  = 1u << 4;
    constexpr uint8_t F_EXT_MEM   = 1u << 5;
    std::vector<uint8_t> fl(bound, 0u);
    std::vector<uint32_t> local_root(bound, 0u);
    bool any_psb_type = false;
    for (size_t pos = 5u; pos < nw; ) {
        uint32_t hdr = w[pos], wc = hdr >> 16u, op = hdr & 0xFFFFu;
        if (wc == 0u || pos + wc > nw) break;
        if ((op == 32u /* OpTypePointer */ || op == 39u /* OpTypeForwardPointer */) && wc >= 3u) {
            uint32_t tid = w[pos + 1u];
            if (w[pos + 2u] == 5349u && tid < bound) { fl[tid] |= F_PSB_TYPE; any_psb_type = true; }
        } else if (op == 59u /* OpVariable */ && wc >= 4u) {
            uint32_t rt = w[pos + 1u], rid = w[pos + 2u], sc = w[pos + 3u];
            if (rid < bound) {
                if (rt < bound && (fl[rt] & F_PSB_TYPE)) fl[rid] |= F_PSB_VAL;
                if (sc == 9u /* PushConstant */) fl[rid] |= (F_PUSH_PTR | F_HAS_PUSH);
                else if (sc == 6u /* Private */ || sc == 7u /* Function */) { fl[rid] |= F_LOCAL_VAR; local_root[rid] = rid; }
                else if (sc == 0u || sc == 2u || sc == 4u || sc == 5u || sc == 11u || sc == 12u || sc == 5349u) fl[rid] |= F_EXT_MEM;
            }
        }
        pos += wc;
    }
    if (!any_psb_type) return 0u;
    for (int iter = 0; iter < 6; ++iter) {
        bool changed = false;
        auto upd = [&](uint32_t id, uint8_t bits) {
            if (id < bound && (fl[id] & bits) != bits) { fl[id] |= bits; changed = true; }
        };
        for (size_t pos = 5u; pos < nw; ) {
            uint32_t hdr = w[pos], wc = hdr >> 16u, op = hdr & 0xFFFFu;
            if (wc == 0u || pos + wc > nw) break;
            switch (op) {
                case 61u: /* OpLoad */
                    if (wc >= 4u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u], ptr = w[pos + 3u];
                        if (rid < bound && ptr < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            uint8_t pf = fl[ptr];
                            if (pf & F_PUSH_PTR) nf |= F_HAS_PUSH;
                            if (pf & F_LOCAL_VAR) {
                                nf |= (pf & (F_HAS_PUSH | F_EXT_MEM));
                                uint32_t lr = local_root[ptr];
                                if (lr < bound) nf |= (fl[lr] & (F_HAS_PUSH | F_EXT_MEM));
                            }
                            if (pf & (F_EXT_MEM | F_PSB_VAL)) nf |= F_EXT_MEM;
                            upd(rid, nf);
                        }
                    }
                    break;
                case 62u: /* OpStore */
                    if (wc >= 3u) {
                        uint32_t dst = w[pos + 1u], src = w[pos + 2u];
                        if (dst < bound && src < bound && (fl[dst] & F_LOCAL_VAR)) {
                            uint8_t sf = fl[src] & (F_HAS_PUSH | F_EXT_MEM);
                            upd(dst, sf);
                            if (local_root[dst] < bound) upd(local_root[dst], sf);
                        }
                    }
                    break;
                case 65u: case 66u: case 67u: case 70u: /* Op*AccessChain */
                    if (wc >= 4u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u], base = w[pos + 3u];
                        if (rid < bound && base < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            nf |= (fl[base] & (F_PUSH_PTR | F_LOCAL_VAR | F_HAS_PUSH | F_EXT_MEM));
                            if (local_root[base] && local_root[rid] != local_root[base]) { local_root[rid] = local_root[base]; changed = true; }
                            for (size_t k = 4u; k < wc; ++k) if (w[pos + k] < bound && (fl[w[pos + k]] & F_EXT_MEM)) nf |= F_EXT_MEM;
                            upd(rid, nf);
                        }
                    }
                    break;
                case 81u: case 83u: case 113u: case 114u: case 117u: case 120u: case 124u:
                    if (wc >= 4u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u], src = w[pos + 3u];
                        if (rid < bound && src < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            nf |= (fl[src] & (F_HAS_PUSH | F_EXT_MEM));
                            upd(rid, nf);
                        }
                    }
                    break;
                case 79u: /* OpVectorShuffle */
                    if (wc >= 5u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u], s0 = w[pos + 3u], s1 = w[pos + 4u];
                        if (rid < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            if (s0 < bound) nf |= (fl[s0] & (F_HAS_PUSH | F_EXT_MEM));
                            if (s1 < bound) nf |= (fl[s1] & (F_HAS_PUSH | F_EXT_MEM));
                            upd(rid, nf);
                        }
                    }
                    break;
                case 80u: case 82u: case 128u: case 130u: case 132u: case 169u:
                case 194u: case 195u: case 196u: case 197u: case 198u: case 199u:
                    if (wc >= 4u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u];
                        if (rid < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            for (size_t k = 3u; k < wc; ++k) if (w[pos + k] < bound) nf |= (fl[w[pos + k]] & (F_HAS_PUSH | F_EXT_MEM));
                            upd(rid, nf);
                        }
                    }
                    break;
                case 245u: /* OpPhi */
                    if (wc >= 5u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u];
                        if (rid < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            for (size_t k = 3u; k + 1u < wc; k += 2u) if (w[pos + k] < bound) nf |= (fl[w[pos + k]] & (F_HAS_PUSH | F_EXT_MEM));
                            upd(rid, nf);
                        }
                    }
                    break;
                case 1u: case 46u: case 55u: case 57u:
                    if (wc >= 3u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u];
                        if (rid < bound) {
                            uint8_t nf = F_EXT_MEM | ((rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u);
                            upd(rid, nf);
                        }
                    }
                    break;
                default:
                    if (wc >= 3u && op != 32u && op != 39u && op != 59u && op != 71u && op != 72u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u];
                        if (rt < bound && rid < bound && (fl[rt] & F_PSB_TYPE)) upd(rid, F_PSB_VAL | F_EXT_MEM);
                    }
                    break;
            }
            pos += wc;
        }
        if (!changed) break;
    }
    bool any_write = false, any_non_push = false;
    for (size_t pos = 5u; pos < nw; ) {
        uint32_t hdr = w[pos], wc = hdr >> 16u, op = hdr & 0xFFFFu;
        if (wc == 0u || pos + wc > nw) break;
        uint32_t tgt = bound;
        switch (op) {
            case 62u: case 63u: case 64u: case 228u: case 319u:
                if (wc >= 2u) tgt = w[pos + 1u];
                break;
            case 229u: case 230u: case 231u: case 232u: case 233u: case 234u: case 235u:
            case 236u: case 237u: case 238u: case 239u: case 240u: case 241u: case 242u:
            case 318u: case 5614u: case 5615u: case 6035u:
                if (wc >= 4u) tgt = w[pos + 3u];
                break;
            default: break;
        }
        if (tgt < bound && (fl[tgt] & F_PSB_VAL)) {
            any_write = true;
            if ((fl[tgt] & F_EXT_MEM) != 0u || (fl[tgt] & F_HAS_PUSH) == 0u) any_non_push = true;
        }
        pos += wc;
    }
    return !any_write ? 0u : (any_non_push ? 2u : 1u);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo* ci, const VkAllocationCallbacks*, VkShaderModule* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkShaderModule rm = VK_NULL_HANDLE;
    dev->fn.CreateShaderModule(dev->real_dev, ci, nullptr, &rm);
    auto* sm = new SmShaderModule();
    sm->real_mod = rm;
    sm->spirv.assign(ci->pCode, ci->pCode + ci->codeSize / 4);
    sm->bda_write_mode = sm_spirv_bda_write_mode(ci->pCode, ci->codeSize);
    *out = to_h<VkShaderModule>(sm);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyShaderModule(VkDevice d, VkShaderModule m, const VkAllocationCallbacks*) {
    if (!m) return;
    auto* sm = from_h<SmShaderModule>(m);
    if (sm->real_mod) reinterpret_cast<SmDevice*>(d)->fn.DestroyShaderModule(reinterpret_cast<SmDevice*>(d)->real_dev, sm->real_mod, nullptr);
    delete sm;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, const VkAllocationCallbacks*, VkDescriptorSetLayout* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    // Allow every descriptor binding (UBO, SSBO, Sampler) to be accessed from COMPUTE stage too!
    std::vector<VkDescriptorSetLayoutBinding> b(ci->bindingCount);
    uint32_t dyn_cnt = 0;
    std::vector<std::pair<uint32_t, VkDescriptorSetLayoutBinding>> dyn_sorted;
    // Track bindings whose UBO array descriptors are promoted to STORAGE_BUFFER to bypass Hopper GPCCLIENT_GCC faults
    const VkMutableDescriptorTypeCreateInfoEXT* mut_ci = nullptr;
    const VkDescriptorSetLayoutBindingFlagsCreateInfo* bf_ci = nullptr;
    for (const auto* pn = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); pn; pn = pn->pNext) {
        if (pn->sType == VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT)
            mut_ci = reinterpret_cast<const VkMutableDescriptorTypeCreateInfoEXT*>(pn);
        else if (pn->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO)
            bf_ci = reinterpret_cast<const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(pn);
    }
    std::vector<uint32_t> promo_bindings;
    for (uint32_t i = 0; i < ci->bindingCount; ++i) {
        b[i] = ci->pBindings[i];
        b[i].stageFlags = (VkShaderStageFlags)VK_SHADER_STAGE_COMPUTE_BIT;
        if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        }
        bool is_var_cnt = (bf_ci && i < bf_ci->bindingCount &&
                           (bf_ci->pBindingFlags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0);
        if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
            bool has_ubo = false, has_ssbo = false;
            if (mut_ci && i < mut_ci->mutableDescriptorTypeListCount) {
                const auto& ml = mut_ci->pMutableDescriptorTypeLists[i];
                for (uint32_t t = 0; t < ml.descriptorTypeCount; ++t) {
                    if (ml.pDescriptorTypes[t] == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) has_ubo = true;
                    else if (ml.pDescriptorTypes[t] == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) has_ssbo = true;
                }
            }
            if (has_ubo && has_ssbo) promo_bindings.push_back(b[i].binding);
        } else if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && (b[i].descriptorCount > 1u || is_var_cnt)) {
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            promo_bindings.push_back(b[i].binding);
        }
        if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
            b[i].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
            dyn_cnt += b[i].descriptorCount;
            dyn_sorted.push_back({b[i].binding, b[i]});
        }
    }
    std::sort(dyn_sorted.begin(), dyn_sorted.end(), [](const auto& a, const auto& c) { return a.first < c.first; });
    std::vector<SmDynUboDesc> dyn_ubos;
    uint32_t dslot = 0;
    for (const auto& kv : dyn_sorted) {
        if (kv.second.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && kv.second.descriptorCount == 1) {
            dyn_ubos.push_back({0u, kv.second.binding, dslot});
        }
        dslot += kv.second.descriptorCount;
    }
    VkDescriptorSetLayoutCreateInfo mci = *ci;
    mci.pBindings = b.data();
    VkResult r = dev->fn.CreateDescriptorSetLayout(dev->real_dev, &mci, nullptr, out);
    if (r == VK_SUCCESS && *out) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->dsl_id_map[*out] = dev->dsl_id_seq++;
        dev->dsl_dyn_counts[*out] = dyn_cnt;
        if (!dyn_ubos.empty()) dev->dsl_dyn_ubos[*out] = std::move(dyn_ubos);
        if (!promo_bindings.empty()) dev->ubo_arr_dsl_bindings[*out] = std::move(promo_bindings);
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout l, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->dsl_id_map.erase(l);
        dev->dsl_dyn_counts.erase(l);
        dev->dsl_dyn_ubos.erase(l);
        dev->ubo_arr_dsl_bindings.erase(l);
    }
    dev->fn.DestroyDescriptorSetLayout(dev->real_dev, l, a);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDescriptorPool(VkDevice d, const VkDescriptorPoolCreateInfo* ci, const VkAllocationCallbacks* a, VkDescriptorPool* p) {
    // Ensure pools sized for non-mutable UBO arrays also have STORAGE_BUFFER capacity,
    // and map INPUT_ATTACHMENT capacity to SAMPLED_IMAGE for compute subpassLoad() lowering!
    std::vector<VkDescriptorPoolSize> ps;
    VkDescriptorPoolCreateInfo mci = *ci;
    uint32_t extra_sb = 0, extra_si = 0;
    bool has_inp = false;
    for (uint32_t i = 0; i < ci->poolSizeCount; ++i) {
        if (ci->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && ci->pPoolSizes[i].descriptorCount > 1u)
            extra_sb += ci->pPoolSizes[i].descriptorCount;
        if (ci->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
            extra_si += ci->pPoolSizes[i].descriptorCount;
            has_inp = true;
        }
    }
    if (extra_sb > 0 || has_inp) {
        for (uint32_t i = 0; i < ci->poolSizeCount; ++i) {
            if (ci->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) continue;
            ps.push_back(ci->pPoolSizes[i]);
        }
        if (extra_sb > 0) {
            bool merged = false;
            for (auto& s : ps) {
                if (s.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) { s.descriptorCount += extra_sb; merged = true; break; }
            }
            if (!merged) ps.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, extra_sb});
        }
        if (extra_si > 0) {
            bool merged = false;
            for (auto& s : ps) {
                if (s.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) { s.descriptorCount += extra_si; merged = true; break; }
            }
            if (!merged) ps.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, extra_si});
        }
        mci.poolSizeCount = (uint32_t)ps.size();
        mci.pPoolSizes = ps.data();
    }
    return reinterpret_cast<SmDevice*>(d)->fn.CreateDescriptorPool(reinterpret_cast<SmDevice*>(d)->real_dev, &mci, a, p);
}
static inline void sm_cleanup_ds_locked(SmDevice* dev, VkDescriptorSet ds) {
    dev->ubo_arr_set_bindings.erase(ds);
    dev->ds_bound_imgs.erase(ds);
    auto rit = dev->ds_to_res_keys.find(ds);
    if (rit != dev->ds_to_res_keys.end()) {
        for (uint64_t k : rit->second) dev->ds_res_bindings.erase(k);
        dev->ds_to_res_keys.erase(rit);
    }
    auto dit = dev->ds_to_dyn_keys.find(ds);
    if (dit != dev->ds_to_dyn_keys.end()) {
        for (uint64_t k : dit->second) dev->ds_dyn_ubo_bindings.erase(k);
        dev->ds_to_dyn_keys.erase(dit);
    }
}
static inline void sm_record_ds_res_locked(SmDevice* dev, VkDescriptorSet ds, uint32_t binding, const SmDsResourceRec& rec) {
    uint64_t key = sm_ds_bind_key(ds, binding);
    auto [it, inserted] = dev->ds_res_bindings.insert_or_assign(key, rec);
    (void)it;
    if (inserted) dev->ds_to_res_keys[ds].push_back(key);
}
static inline void sm_record_ds_dyn_locked(SmDevice* dev, VkDescriptorSet ds, uint32_t binding, const SmDsBufBinding& rec) {
    uint64_t key = sm_ds_bind_key(ds, binding);
    auto [it, inserted] = dev->ds_dyn_ubo_bindings.insert_or_assign(key, rec);
    (void)it;
    if (inserted) dev->ds_to_dyn_keys[ds].push_back(key);
}
static inline bool sm_res_rec_alive_locked(const SmDevice* dev, const SmDsResourceRec& r) {
    if (r.real_bview != VK_NULL_HANDLE) {
        auto it = dev->live_bview_id.find(r.real_bview);
        return it != dev->live_bview_id.end() && it->second == r.res_id;
    }
    if (r.real_view != VK_NULL_HANDLE) {
        auto it = dev->live_iview_id.find(r.real_view);
        return it != dev->live_iview_id.end() && it->second == r.res_id;
    }
    if (r.real_buf != VK_NULL_HANDLE) {
        auto it = dev->live_buf_id.find(r.real_buf);
        return it != dev->live_buf_id.end() && it->second == r.res_id;
    }
    if (r.real_samp != VK_NULL_HANDLE) {
        auto it = dev->live_samp_id.find(r.real_samp);
        return it != dev->live_samp_id.end() && it->second == r.res_id;
    }
    return true;
}

static VKAPI_ATTR void VKAPI_CALL sm_DestroyDescriptorPool(VkDevice d, VkDescriptorPool p, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto pit = dev->pool_alloc_sets.find(p);
        if (pit != dev->pool_alloc_sets.end()) {
            for (VkDescriptorSet ds : pit->second) sm_cleanup_ds_locked(dev, ds);
            dev->pool_alloc_sets.erase(pit);
            dev->ds_res_gen.fetch_add(1, std::memory_order_release);
            dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
        }
        auto it = dev->pool_ubo_arr_sets.find(p);
        if (it != dev->pool_ubo_arr_sets.end()) {
            for (VkDescriptorSet ds : it->second) dev->ubo_arr_set_bindings.erase(ds);
            dev->pool_ubo_arr_sets.erase(it);
        }
        dev->has_ubo_arr_sets.store(!dev->ubo_arr_set_bindings.empty(), std::memory_order_release);
    }
    dev->fn.DestroyDescriptorPool(dev->real_dev, p, a);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_ResetDescriptorPool(VkDevice d, VkDescriptorPool p, VkDescriptorPoolResetFlags f) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto pit = dev->pool_alloc_sets.find(p);
        if (pit != dev->pool_alloc_sets.end()) {
            for (VkDescriptorSet ds : pit->second) sm_cleanup_ds_locked(dev, ds);
            pit->second.clear();
            dev->ds_res_gen.fetch_add(1, std::memory_order_release);
            dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
        }
        auto it = dev->pool_ubo_arr_sets.find(p);
        if (it != dev->pool_ubo_arr_sets.end()) {
            for (VkDescriptorSet ds : it->second) dev->ubo_arr_set_bindings.erase(ds);
            it->second.clear();
        }
        dev->has_ubo_arr_sets.store(!dev->ubo_arr_set_bindings.empty(), std::memory_order_release);
    }
    return dev->fn.ResetDescriptorPool(dev->real_dev, p, f);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_AllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo* ai, VkDescriptorSet* s) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkResult r = dev->fn.AllocateDescriptorSets(dev->real_dev, ai, s);
    if (r == VK_SUCCESS && ai && s) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto& pset = dev->pool_alloc_sets[ai->descriptorPool];
        for (uint32_t i = 0; i < ai->descriptorSetCount; ++i) {
            pset.insert(s[i]);
            auto it = dev->ubo_arr_dsl_bindings.find(ai->pSetLayouts[i]);
            if (it != dev->ubo_arr_dsl_bindings.end()) {
                dev->ubo_arr_set_bindings[s[i]] = it->second;
                dev->pool_ubo_arr_sets[ai->descriptorPool].push_back(s[i]);
                dev->has_ubo_arr_sets.store(true, std::memory_order_release);
            }
        }
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_FreeDescriptorSets(VkDevice d, VkDescriptorPool p, uint32_t n, const VkDescriptorSet* s) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (s && n > 0) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto pit = dev->pool_alloc_sets.find(p);
        for (uint32_t i = 0; i < n; ++i) {
            sm_cleanup_ds_locked(dev, s[i]);
            if (pit != dev->pool_alloc_sets.end()) pit->second.erase(s[i]);
        }
        dev->has_ubo_arr_sets.store(!dev->ubo_arr_set_bindings.empty(), std::memory_order_release);
        dev->ds_res_gen.fetch_add(1, std::memory_order_release);
        dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
    }
    return dev->fn.FreeDescriptorSets(dev->real_dev, p, n, s);
}
static VKAPI_ATTR void VKAPI_CALL sm_UpdateDescriptorSets(VkDevice d, uint32_t wc, const VkWriteDescriptorSet* ws, uint32_t cc, const VkCopyDescriptorSet* cs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    const bool any_ubo_arr = dev->has_ubo_arr_sets.load(std::memory_order_acquire);
    // Helper: check if (dstSet, dstBinding) is a promoted bindless/mutable UBO array -> STORAGE_BUFFER
    auto is_promoted_ubo_binding = [&](VkDescriptorSet ds, uint32_t b) -> bool {
        if (!any_ubo_arr) return false;
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = dev->ubo_arr_set_bindings.find(ds);
        if (it == dev->ubo_arr_set_bindings.end()) return false;
        for (uint32_t pb : it->second) if (pb == b) return true;
        return false;
    };
    // Fast zero-heap-allocation path for common DXVK descriptor updates (<=32 writes, descriptorCount<=1)!
    bool fast_ok = (wc <= 32u);
    for (uint32_t i = 0; fast_ok && i < wc; ++i) {
        if (ws[i].descriptorCount > 1u) fast_ok = false;
    }
    if (fast_ok) {
        VkWriteDescriptorSet mws[32];
        VkDescriptorBufferInfo bis[32];
        VkDescriptorImageInfo  iis[32];
        SmImage* touched[32];
        VkDescriptorSet touched_ds[32];
        uint32_t ntouched = 0;
        struct PendingDyn { VkDescriptorSet ds; uint32_t binding; SmDsBufBinding rec; };
        struct PendingRes { VkDescriptorSet ds; uint32_t binding; SmDsResourceRec rec; bool need_bview_id; bool need_samp_id; };
        PendingDyn pend_dyn[32];
        PendingRes pend_res[32];
        uint32_t npend_dyn = 0, npend_res = 0;
        for (uint32_t i = 0; i < wc; ++i) {
            mws[i] = ws[i];
            bool was_promoted_ubo = false;
            if (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
                is_promoted_ubo_binding(mws[i].dstSet, mws[i].dstBinding)) {
                mws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                was_promoted_ubo = true;
            }
            bool was_input_att = (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
            if (was_input_att) mws[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            VkDescriptorType dt = mws[i].descriptorType;
            bool is_buf = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                           dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
            bool is_img = (dt == VK_DESCRIPTOR_TYPE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                           dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                           dt == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
            if (is_buf && mws[i].pBufferInfo && mws[i].descriptorCount == 1u) {
                bis[i] = mws[i].pBufferInfo[0];
                uint64_t bda = 0, rid = 0;
                VkDeviceSize bsz = 0;
                if (bis[i].buffer) {
                    auto* sb = from_h<SmBuffer>(bis[i].buffer);
                    if (!was_promoted_ubo &&
                        (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                        sm_disable_idx_cache(sb, "ssbo", bis[i].offset, bis[i].range);
                    }
                    bis[i].buffer = sb->real_buf;
                    bda = sb->bda_addr;
                    bsz = sb->size;
                    rid = sb->res_id;
                } else {
                    bis[i].buffer = VK_NULL_HANDLE; bis[i].offset = 0; bis[i].range = VK_WHOLE_SIZE;
                }
                if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && mws[i].dstArrayElement == 0u && bis[i].buffer != VK_NULL_HANDLE) {
                    pend_dyn[npend_dyn++] = {mws[i].dstSet, mws[i].dstBinding, {bis[i].buffer, bis[i].offset, rid}};
                }
                if (dev->rast.has_bindless && mws[i].dstArrayElement == 0u &&
                    (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_buf = bis[i].buffer; rec.bda_addr = bda;
                    rec.base_off = bis[i].offset; rec.range = bis[i].range; rec.buf_size = bsz;
                    rec.res_id = rid;
                    pend_res[npend_res++] = {mws[i].dstSet, mws[i].dstBinding, rec, false, false};
                }
                mws[i].pBufferInfo = &bis[i];
            } else if (is_img && mws[i].pImageInfo && mws[i].descriptorCount == 1u) {
                iis[i] = mws[i].pImageInfo[0];
                bool is_lin = false;
                bool is_2d_view = true;
                bool is_3d_view = false;
                bool is_cube_view = false;
                bool is_cubearr_view = false;
                uint64_t iv_rid = 0;
                if (dt != VK_DESCRIPTOR_TYPE_SAMPLER) {
                    if (iis[i].imageView) {
                        auto* iv = from_h<SmImageView>(iis[i].imageView);
                        is_2d_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D);
                        is_3d_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_3D);
                        is_cube_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE);
                        is_cubearr_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
                        iv_rid = iv->res_id;
                        if (iv->image) {
                            iv->image->ever_bound_in_ds = true;
                            is_lin = iv->image->linear_aliased;
                            touched[ntouched] = iv->image;
                            touched_ds[ntouched] = mws[i].dstSet;
                            ntouched++;
                        }
                        iis[i].imageView = iv->real_view;
                    }
                    iis[i].imageLayout = (is_lin || was_input_att) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(iis[i].imageLayout);
                }
                if (dev->rast.has_bindless && mws[i].dstArrayElement == 0u &&
                    (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                     dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                     dt == VK_DESCRIPTOR_TYPE_SAMPLER)) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_view = iis[i].imageView; rec.real_samp = iis[i].sampler; rec.layout = iis[i].imageLayout;
                    rec.res_id = iv_rid;
                    if (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && is_2d_view)
                        rec.bl_tex_idx = sm_bindless_reg_tex(dev, iis[i].imageView, iis[i].sampler, iis[i].imageLayout);
                    else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2d_view)
                        rec.bl_img_idx = sm_bindless_reg_img(dev, iis[i].imageView, iis[i].imageLayout);
                    else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_3d_view)
                        rec.bl_img3d_idx = sm_bindless_reg_img3d(dev, iis[i].imageView, iis[i].imageLayout);
                    else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cube_view)
                        rec.bl_cube_idx = sm_bindless_reg_cube(dev, iis[i].imageView, iis[i].imageLayout);
                    else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cubearr_view)
                        rec.bl_cubearr_idx = sm_bindless_reg_cubearr(dev, iis[i].imageView, iis[i].imageLayout);
                    else if (dt == VK_DESCRIPTOR_TYPE_SAMPLER)
                        rec.bl_samp_idx = sm_bindless_reg_samp(dev, iis[i].sampler);
                    pend_res[npend_res++] = {mws[i].dstSet, mws[i].dstBinding, rec, false, (dt == VK_DESCRIPTOR_TYPE_SAMPLER && iis[i].sampler != VK_NULL_HANDLE)};
                }
                mws[i].pImageInfo = &iis[i];
            } else if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount == 1u) {
                VkBufferView bv = mws[i].pTexelBufferView[0];
                if (dev->rast.has_bindless_tbuf && mws[i].dstArrayElement == 0u) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_bview = bv;
                    if (bv != VK_NULL_HANDLE) rec.bl_tbuf_idx = sm_bindless_reg_tbuf(dev, bv, rec.bl_tbuf_kind);
                    pend_res[npend_res++] = {mws[i].dstSet, mws[i].dstBinding, rec, (bv != VK_NULL_HANDLE), false};
                }
            } else if (dt == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount == 1u) {
                VkBufferView bv = mws[i].pTexelBufferView[0];
                if (bv != VK_NULL_HANDLE) {
                    SmBuffer* sb = nullptr;
                    {
                        std::lock_guard<std::mutex> lk(dev->mtx);
                        auto it = dev->buf_view_map.find(bv);
                        if (it != dev->buf_view_map.end()) sb = it->second;
                    }
                    if (sb) sm_disable_idx_cache(sb, "stex");
                }
            }
        }
        if (npend_dyn > 0 || npend_res > 0 || ntouched > 0 || (cc > 0 && cs && dev->rast.has_bindless)) {
            std::lock_guard<std::mutex> lk(dev->mtx);
            for (uint32_t k = 0; k < npend_dyn; ++k) {
                sm_record_ds_dyn_locked(dev, pend_dyn[k].ds, pend_dyn[k].binding, pend_dyn[k].rec);
            }
            for (uint32_t k = 0; k < npend_res; ++k) {
                auto& pr = pend_res[k];
                if (pr.need_bview_id) {
                    auto it = dev->live_bview_id.find(pr.rec.real_bview);
                    pr.rec.res_id = (it != dev->live_bview_id.end()) ? it->second : 0ULL;
                } else if (pr.need_samp_id) {
                    auto it = dev->live_samp_id.find(pr.rec.real_samp);
                    pr.rec.res_id = (it != dev->live_samp_id.end()) ? it->second : 0ULL;
                }
                sm_record_ds_res_locked(dev, pr.ds, pr.binding, pr.rec);
            }
            for (uint32_t k = 0; k < ntouched; ++k) {
                auto& dst = dev->ds_bound_imgs[touched_ds[k]];
                if (std::find(dst.begin(), dst.end(), touched[k]) == dst.end()) dst.push_back(touched[k]);
            }
            if (cc > 0 && cs && dev->rast.has_bindless) {
                for (uint32_t c = 0; c < cc; ++c) {
                    if (cs[c].srcArrayElement == 0u && cs[c].dstArrayElement == 0u && cs[c].descriptorCount == 1u) {
                        auto it = dev->ds_res_bindings.find(sm_ds_bind_key(cs[c].srcSet, cs[c].srcBinding));
                        if (it != dev->ds_res_bindings.end())
                            sm_record_ds_res_locked(dev, cs[c].dstSet, cs[c].dstBinding, it->second);
                        auto dit = dev->ds_dyn_ubo_bindings.find(sm_ds_bind_key(cs[c].srcSet, cs[c].srcBinding));
                        if (dit != dev->ds_dyn_ubo_bindings.end())
                            sm_record_ds_dyn_locked(dev, cs[c].dstSet, cs[c].dstBinding, dit->second);
                    }
                }
            }
        }
        if (npend_res > 0 || cc > 0) dev->ds_res_gen.fetch_add(1, std::memory_order_release);
        if (npend_dyn > 0 || cc > 0) dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
        dev->fn.UpdateDescriptorSets(dev->real_dev, wc, mws, cc, cs);
        return;
    }

    std::vector<VkWriteDescriptorSet> mws(ws, ws + wc);
    std::vector<std::vector<VkDescriptorBufferInfo>> bis(wc);
    std::vector<std::vector<VkDescriptorImageInfo>> iis(wc);
    bool any_dyn_wr = false, any_res_wr = false;
    for (uint32_t i = 0; i < wc; ++i) {
        bool was_promoted_ubo = false;
        if (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
            is_promoted_ubo_binding(mws[i].dstSet, mws[i].dstBinding)) {
            mws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            was_promoted_ubo = true;
        }
        bool was_input_att = (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        if (was_input_att) mws[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        VkDescriptorType dt = mws[i].descriptorType;
        bool is_buf = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                       dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
        bool is_img = (dt == VK_DESCRIPTOR_TYPE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                       dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                       dt == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        if (is_buf && mws[i].pBufferInfo && mws[i].descriptorCount > 0) {
            bis[i].assign(mws[i].pBufferInfo, mws[i].pBufferInfo + mws[i].descriptorCount);
            uint64_t bda0 = 0, rid0 = 0;
            VkDeviceSize bsz0 = 0;
            for (size_t k = 0; k < bis[i].size(); ++k) {
                auto& bi = bis[i][k];
                if (bi.buffer) {
                    auto* sb = from_h<SmBuffer>(bi.buffer);
                    if (!was_promoted_ubo &&
                        (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                        sm_disable_idx_cache(sb, "ssbo", bi.offset, bi.range);
                    }
                    if (k == 0) { bda0 = sb->bda_addr; bsz0 = sb->size; rid0 = sb->res_id; }
                    bi.buffer = sb->real_buf;
                } else { bi.buffer = VK_NULL_HANDLE; bi.offset = 0; bi.range = VK_WHOLE_SIZE; }
            }
            if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && mws[i].dstArrayElement == 0u && bis[i][0].buffer != VK_NULL_HANDLE) {
                std::lock_guard<std::mutex> lk(dev->mtx);
                sm_record_ds_dyn_locked(dev, mws[i].dstSet, mws[i].dstBinding, {bis[i][0].buffer, bis[i][0].offset, rid0});
                any_dyn_wr = true;
            }
            if (dev->rast.has_bindless && mws[i].dstArrayElement == 0u && mws[i].descriptorCount == 1u &&
                (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)) {
                SmDsResourceRec rec{};
                rec.type = dt; rec.real_buf = bis[i][0].buffer; rec.bda_addr = bda0;
                rec.base_off = bis[i][0].offset; rec.range = bis[i][0].range; rec.buf_size = bsz0;
                rec.res_id = rid0;
                std::lock_guard<std::mutex> lk(dev->mtx);
                sm_record_ds_res_locked(dev, mws[i].dstSet, mws[i].dstBinding, rec);
                any_res_wr = true;
            }
            mws[i].pBufferInfo = bis[i].data();
        }
        if (is_img && mws[i].pImageInfo && mws[i].descriptorCount > 0) {
            iis[i].assign(mws[i].pImageInfo, mws[i].pImageInfo + mws[i].descriptorCount);
            std::vector<SmImage*> touched;
            bool is_2d_view0 = true;
            bool is_3d_view0 = false;
            bool is_cube_view0 = false;
            bool is_cubearr_view0 = false;
            uint64_t iv_rid0 = 0;
            for (size_t idx_ii = 0; idx_ii < iis[i].size(); ++idx_ii) {
                auto& ii = iis[i][idx_ii];
                if (dt != VK_DESCRIPTOR_TYPE_SAMPLER) {
                    bool is_lin = false;
                    if (ii.imageView) {
                        auto* iv = from_h<SmImageView>(ii.imageView);
                        if (idx_ii == 0) {
                            is_2d_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D);
                            is_3d_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_3D);
                            is_cube_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE);
                            is_cubearr_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
                            iv_rid0 = iv->res_id;
                        }
                        if (iv->image) {
                            iv->image->ever_bound_in_ds = true;
                            is_lin = iv->image->linear_aliased;
                            touched.push_back(iv->image);
                        }
                        ii.imageView = iv->real_view;
                    }
                    ii.imageLayout = (is_lin || was_input_att) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(ii.imageLayout);
                }
            }
            if (dev->rast.has_bindless && mws[i].dstArrayElement == 0u && mws[i].descriptorCount == 1u &&
                (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_SAMPLER)) {
                SmDsResourceRec rec{};
                rec.type = dt; rec.real_view = iis[i][0].imageView; rec.real_samp = iis[i][0].sampler; rec.layout = iis[i][0].imageLayout;
                rec.res_id = iv_rid0;
                if (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && is_2d_view0)
                    rec.bl_tex_idx = sm_bindless_reg_tex(dev, iis[i][0].imageView, iis[i][0].sampler, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2d_view0)
                    rec.bl_img_idx = sm_bindless_reg_img(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_3d_view0)
                    rec.bl_img3d_idx = sm_bindless_reg_img3d(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cube_view0)
                    rec.bl_cube_idx = sm_bindless_reg_cube(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cubearr_view0)
                    rec.bl_cubearr_idx = sm_bindless_reg_cubearr(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLER)
                    rec.bl_samp_idx = sm_bindless_reg_samp(dev, iis[i][0].sampler);
                std::lock_guard<std::mutex> lk(dev->mtx);
                if (dt == VK_DESCRIPTOR_TYPE_SAMPLER && iis[i][0].sampler != VK_NULL_HANDLE) {
                    auto sit = dev->live_samp_id.find(iis[i][0].sampler);
                    rec.res_id = (sit != dev->live_samp_id.end()) ? sit->second : 0ULL;
                }
                sm_record_ds_res_locked(dev, mws[i].dstSet, mws[i].dstBinding, rec);
                any_res_wr = true;
            }
            if (!touched.empty()) {
                std::lock_guard<std::mutex> lk(dev->mtx);
                auto& dst = dev->ds_bound_imgs[mws[i].dstSet];
                for (SmImage* img : touched) {
                    if (std::find(dst.begin(), dst.end(), img) == dst.end()) dst.push_back(img);
                }
            }
            mws[i].pImageInfo = iis[i].data();
        }
        if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount == 1u &&
            dev->rast.has_bindless_tbuf && mws[i].dstArrayElement == 0u) {
            VkBufferView bv = mws[i].pTexelBufferView[0];
            SmDsResourceRec rec{};
            rec.type = dt; rec.real_bview = bv;
            if (bv != VK_NULL_HANDLE) rec.bl_tbuf_idx = sm_bindless_reg_tbuf(dev, bv, rec.bl_tbuf_kind);
            std::lock_guard<std::mutex> lk(dev->mtx);
            if (bv != VK_NULL_HANDLE) {
                auto bit = dev->live_bview_id.find(bv);
                rec.res_id = (bit != dev->live_bview_id.end()) ? bit->second : 0ULL;
            }
            sm_record_ds_res_locked(dev, mws[i].dstSet, mws[i].dstBinding, rec);
            any_res_wr = true;
        }
        if (dt == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount > 0) {
            for (uint32_t k = 0; k < mws[i].descriptorCount; ++k) {
                VkBufferView bv = mws[i].pTexelBufferView[k];
                if (bv != VK_NULL_HANDLE) {
                    SmBuffer* sb = nullptr;
                    {
                        std::lock_guard<std::mutex> lk(dev->mtx);
                        auto it = dev->buf_view_map.find(bv);
                        if (it != dev->buf_view_map.end()) sb = it->second;
                    }
                    if (sb) sm_disable_idx_cache(sb, "stex");
                }
            }
        }
    }
    if (cc > 0 && cs && dev->rast.has_bindless) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        for (uint32_t c = 0; c < cc; ++c) {
            if (cs[c].srcArrayElement == 0u && cs[c].dstArrayElement == 0u && cs[c].descriptorCount == 1u) {
                auto it = dev->ds_res_bindings.find(sm_ds_bind_key(cs[c].srcSet, cs[c].srcBinding));
                if (it != dev->ds_res_bindings.end()) {
                    sm_record_ds_res_locked(dev, cs[c].dstSet, cs[c].dstBinding, it->second);
                    any_res_wr = true;
                }
                auto dit = dev->ds_dyn_ubo_bindings.find(sm_ds_bind_key(cs[c].srcSet, cs[c].srcBinding));
                if (dit != dev->ds_dyn_ubo_bindings.end()) {
                    sm_record_ds_dyn_locked(dev, cs[c].dstSet, cs[c].dstBinding, dit->second);
                    any_dyn_wr = true;
                }
            }
        }
    }
    if (any_res_wr && dev->rast.has_bindless) dev->ds_res_gen.fetch_add(1, std::memory_order_release);
    if (any_dyn_wr) dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
    dev->fn.UpdateDescriptorSets(dev->real_dev, wc, mws.data(), cc, cs);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo* ci, const VkAllocationCallbacks*, VkPipelineLayout* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* pl = new SmPipelineLayout();
    pl->app_dsls.assign(ci->pSetLayouts, ci->pSetLayouts + ci->setLayoutCount);
    pl->sm_set_index = ci->setLayoutCount;
    if (ci->pushConstantRangeCount > 0 && ci->pPushConstantRanges) {
        uint32_t min_off = UINT32_MAX, max_end = 0;
        for (uint32_t i = 0; i < ci->pushConstantRangeCount; ++i) {
            uint32_t o = ci->pPushConstantRanges[i].offset;
            uint32_t e = o + ci->pPushConstantRanges[i].size;
            if (o < min_off) min_off = o;
            if (e > max_end) max_end = e;
        }
        if (max_end > min_off) {
            pl->push_ranges.push_back({VK_SHADER_STAGE_COMPUTE_BIT, min_off, max_end - min_off});
        }
    }

    // 1. Real layout for native compute shaders
    VkPipelineLayoutCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)pl->app_dsls.size(), pl->app_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    dev->fn.CreatePipelineLayout(dev->real_dev, &rci, nullptr, &pl->real_layout);

    // 2. Extended VS, GS & FS layouts appending SmRast internal descriptor set at set = sm_set_index!
    auto vs_dsls = pl->app_dsls; vs_dsls.push_back(dev->rast.vs_int_dsl);
    if (dev->rast.has_bindless && dev->rast.bindless_dsl && pl->sm_set_index < 15u)
        vs_dsls.push_back(dev->rast.bindless_dsl);
    VkPipelineLayoutCreateInfo vci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)vs_dsls.size(), vs_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    dev->fn.CreatePipelineLayout(dev->real_dev, &vci, nullptr, &pl->sm_vs_layout);

    auto gs_dsls = pl->app_dsls; gs_dsls.push_back(dev->rast.gs_int_dsl);
    VkPipelineLayoutCreateInfo gci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)gs_dsls.size(), gs_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    dev->fn.CreatePipelineLayout(dev->real_dev, &gci, nullptr, &pl->sm_gs_layout);

    auto fs_dsls = pl->app_dsls; fs_dsls.push_back(dev->rast.fs_int_dsl);
    if (dev->rast.has_bindless && dev->rast.bindless_dsl && pl->sm_set_index < 15u)
        fs_dsls.push_back(dev->rast.bindless_dsl);
    VkPipelineLayoutCreateInfo fci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)fs_dsls.size(), fs_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    dev->fn.CreatePipelineLayout(dev->real_dev, &fci, nullptr, &pl->sm_fs_layout);

    *out = to_h<VkPipelineLayout>(pl);
    return VK_SUCCESS;
}
static void sm_release_pipeline_layout(SmDevice* dev, SmPipelineLayout* pl) {
    if (!pl) return;
    if (pl->ref_cnt.fetch_sub(1, std::memory_order_acq_rel) != 1u) return;
    if (pl->real_layout)  dev->fn.DestroyPipelineLayout(dev->real_dev, pl->real_layout, nullptr);
    if (pl->sm_vs_layout) dev->fn.DestroyPipelineLayout(dev->real_dev, pl->sm_vs_layout, nullptr);
    if (pl->sm_gs_layout) dev->fn.DestroyPipelineLayout(dev->real_dev, pl->sm_gs_layout, nullptr);
    if (pl->sm_fs_layout) dev->fn.DestroyPipelineLayout(dev->real_dev, pl->sm_fs_layout, nullptr);
    delete pl;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyPipelineLayout(VkDevice d, VkPipelineLayout l, const VkAllocationCallbacks*) {
    if (!l) return;
    sm_release_pipeline_layout(reinterpret_cast<SmDevice*>(d), from_h<SmPipelineLayout>(l));
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateRenderPass(VkDevice, const VkRenderPassCreateInfo* ci, const VkAllocationCallbacks*, VkRenderPass* out) {
    auto* rp = new SmRenderPass();
    rp->attachments.assign(ci->pAttachments, ci->pAttachments + ci->attachmentCount);
    const VkRenderPassMultiviewCreateInfo* mv = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO) {
            mv = reinterpret_cast<const VkRenderPassMultiviewCreateInfo*>(n);
            break;
        }
    }
    rp->subpasses.resize(ci->subpassCount);
    for (uint32_t s = 0; s < ci->subpassCount; ++s) {
        const auto& sp = ci->pSubpasses[s];
        auto& dst = rp->subpasses[s];
        dst.color_attach_count = std::min(sp.colorAttachmentCount, SM_MAX_MRT);
        for (uint32_t i = 0; i < dst.color_attach_count; ++i) {
            if (sp.pColorAttachments && sp.pColorAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.color_attach_idxs[i] = (int)sp.pColorAttachments[i].attachment;
            if (sp.pResolveAttachments && sp.pResolveAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.resolve_attach_idxs[i] = (int)sp.pResolveAttachments[i].attachment;
        }
        if (sp.pDepthStencilAttachment && sp.pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED)
            dst.depth_attach_idx = (int)sp.pDepthStencilAttachment->attachment;
        for (uint32_t i = 0; i < sp.inputAttachmentCount && sp.pInputAttachments; ++i) {
            if (sp.pInputAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.input_attach_idxs.push_back((int)sp.pInputAttachments[i].attachment);
        }
        if (mv && s < mv->subpassCount && mv->pViewMasks) dst.view_mask = mv->pViewMasks[s];
    }
    if (!rp->subpasses.empty()) {
        rp->color_attach_count = rp->subpasses[0].color_attach_count;
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) rp->color_attach_idxs[i] = rp->subpasses[0].color_attach_idxs[i];
        rp->depth_attach_idx = rp->subpasses[0].depth_attach_idx;
    }
    *out = to_h<VkRenderPass>(rp);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyRenderPass(VkDevice, VkRenderPass rp, const VkAllocationCallbacks*) {
    if (rp) delete from_h<SmRenderPass>(rp);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateFramebuffer(VkDevice, const VkFramebufferCreateInfo* ci, const VkAllocationCallbacks*, VkFramebuffer* out) {
    auto* fb = new SmFramebuffer();
    fb->rp = from_h<SmRenderPass>(ci->renderPass);
    fb->width = ci->width;
    fb->height = ci->height;
    if (ci->pAttachments) {
        for (uint32_t i = 0; i < ci->attachmentCount; ++i)
            fb->attachments.push_back(from_h<SmImageView>(ci->pAttachments[i]));
    }
    *out = to_h<VkFramebuffer>(fb);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyFramebuffer(VkDevice, VkFramebuffer fb, const VkAllocationCallbacks*) {
    if (fb) delete from_h<SmFramebuffer>(fb);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreatePipelineCache(VkDevice d, const VkPipelineCacheCreateInfo* ci, const VkAllocationCallbacks* a, VkPipelineCache* p) {
    return reinterpret_cast<SmDevice*>(d)->fn.CreatePipelineCache(reinterpret_cast<SmDevice*>(d)->real_dev, ci, a, p);
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyPipelineCache(VkDevice d, VkPipelineCache p, const VkAllocationCallbacks* a) {
    reinterpret_cast<SmDevice*>(d)->fn.DestroyPipelineCache(reinterpret_cast<SmDevice*>(d)->real_dev, p, a);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPipelineCacheData(VkDevice d, VkPipelineCache p, size_t* s, void* data) {
    return reinterpret_cast<SmDevice*>(d)->fn.GetPipelineCacheData(reinterpret_cast<SmDevice*>(d)->real_dev, p, s, data);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateComputePipelines(
        VkDevice d, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo* cis,
        const VkAllocationCallbacks*, VkPipeline* outs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    for (uint32_t i = 0; i < count; ++i) outs[i] = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < count; ++i) {
        VkComputePipelineCreateInfo m = cis[i];
        VkShaderModule tmp_sm = VK_NULL_HANDLE;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        bool has_req_sg = false;
        bool spv_sanitized = false;
        uint8_t comp_bda_mode = 0u;
        if (cis[i].stage.module != VK_NULL_HANDLE) {
            auto* smm = from_h<SmShaderModule>(cis[i].stage.module);
            comp_bda_mode = smm->bda_write_mode;
            if (!smm->spirv.empty()) {
                std::vector<uint32_t> patched = smm->spirv;
                bool p_mod = sm_promote_ubo_array_to_ssbo(patched);
                if (sm_lower_msaa_image_to_1x(patched)) p_mod = true;
                if (sm_sanitize_divergent_workgroup_barrier(patched)) { p_mod = true; spv_sanitized = true; }
                if (p_mod) {
                    VkShaderModuleCreateInfo pci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                                 patched.size() * 4, patched.data()};
                    if (dev->fn.CreateShaderModule(dev->real_dev, &pci, nullptr, &tmp_sm) == VK_SUCCESS) {
                        m.stage.module = tmp_sm;
                    } else {
                        m.stage.module = smm->real_mod;
                    }
                } else {
                    m.stage.module = smm->real_mod;
                }
            } else {
                m.stage.module = smm->real_mod;
            }
        } else {
            // VK_KHR_maintenance5 inline VkShaderModuleCreateInfo in stage.pNext (preserve required subgroup size!)
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(cis[i].stage.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                    const auto* sci = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
                    comp_bda_mode = std::max(comp_bda_mode, sm_spirv_bda_write_mode(sci->pCode, sci->codeSize));
                    if (sci->pCode && sci->codeSize >= 20 && (sci->codeSize % 4) == 0) {
                        std::vector<uint32_t> patched(sci->pCode, sci->pCode + (sci->codeSize / 4));
                        bool p_mod = sm_promote_ubo_array_to_ssbo(patched);
                        if (sm_lower_msaa_image_to_1x(patched)) p_mod = true;
                        if (sm_sanitize_divergent_workgroup_barrier(patched)) { p_mod = true; spv_sanitized = true; }
                        if (p_mod) {
                            VkShaderModuleCreateInfo pci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, sci->flags,
                                                         patched.size() * 4, patched.data()};
                            dev->fn.CreateShaderModule(dev->real_dev, &pci, nullptr, &tmp_sm);
                        } else {
                            dev->fn.CreateShaderModule(dev->real_dev, sci, nullptr, &tmp_sm);
                        }
                    } else {
                        dev->fn.CreateShaderModule(dev->real_dev, sci, nullptr, &tmp_sm);
                    }
                    m.stage.module = tmp_sm;
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) {
                    req_sg = *reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(n);
                    req_sg.pNext = nullptr;
                    has_req_sg = true;
                }
            }
            m.stage.pNext = has_req_sg ? (const void*)&req_sg : nullptr;
        }
        m.layout = from_h<SmPipelineLayout>(cis[i].layout)->real_layout;
        if (m.basePipelineHandle != VK_NULL_HANDLE) {
            m.basePipelineHandle = from_h<SmPipeline>(m.basePipelineHandle)->real_compute_pipe;
        }
        VkPipeline rp = VK_NULL_HANDLE;
        VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, spv_sanitized ? VK_NULL_HANDLE : cache, 1, &m, nullptr, &rp);
        if (tmp_sm) dev->fn.DestroyShaderModule(dev->real_dev, tmp_sm, nullptr);
        if (r != VK_SUCCESS) return r;
        auto* sp = new SmPipeline();
        sp->is_compute = true;
        sp->bda_write_mode = comp_bda_mode;
        sp->seq_id = g_sm_comp_pipe_seq.fetch_add(1, std::memory_order_relaxed);
        sp->real_compute_pipe = rp;
        sp->layout = from_h<SmPipelineLayout>(cis[i].layout);
        if (sp->layout) sp->layout->ref_cnt.fetch_add(1, std::memory_order_relaxed);
        outs[i] = to_h<VkPipeline>(sp);
    }
    return VK_SUCCESS;
}

// v1.5 Specialization-Constant FS Mode Helper (0=Non-Persistent Tile/VisBuf, 1=Persistent WS, 2=Dedicated Fused-Quad)
static VkResult sm_create_fs_mode_pipe(SmDevice* dev, VkShaderModule mod, VkPipelineLayout layout,
                                       const VkSpecializationInfo* user_spec, uint32_t mode, VkPipeline* out_pipe) {
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint8_t> data;
    if (user_spec && user_spec->mapEntryCount > 0 && user_spec->pMapEntries)
        entries.assign(user_spec->pMapEntries, user_spec->pMapEntries + user_spec->mapEntryCount);
    if (user_spec && user_spec->dataSize > 0 && user_spec->pData) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(user_spec->pData);
        data.assign(p, p + user_spec->dataSize);
    }
    while (data.size() & 3u) data.push_back(0u);
    uint32_t off = (uint32_t)data.size();
    data.resize(off + sizeof(uint32_t));
    memcpy(data.data() + off, &mode, sizeof(uint32_t));
    entries.push_back({SM_FS_MODE_SPEC_ID, off, sizeof(uint32_t)});
    VkSpecializationInfo si{(uint32_t)entries.size(), entries.data(), data.size(), data.data()};
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", &si},
        layout, VK_NULL_HANDLE, -1};
    return dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, out_pipe);
}

static VkPipeline sm_get_fs_mode_pipe(SmDevice* dev, SmPipeline* sp, uint32_t mode) {
    if (!sp) return VK_NULL_HANDLE;
    if (mode == 0u || sp->fs_comp_mod == VK_NULL_HANDLE) return sp->fs_comp_pipe;
    VkPipeline* slot = (mode == 3u) ? &sp->fs_quad_inline_pipe
                     : ((mode == 2u) ? &sp->fs_quad_pipe : &sp->fs_pers_pipe);
    VkPipeline p = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (p != VK_NULL_HANDLE) return p;
    std::lock_guard<std::mutex> lk(sp->compile_mtx);
    p = *slot;
    if (p != VK_NULL_HANDLE) return p;
    if (sp->fs_comp_mod == VK_NULL_HANDLE) return sp->fs_comp_pipe;
    VkPipeline built = VK_NULL_HANDLE;
    if (sm_create_fs_mode_pipe(dev, sp->fs_comp_mod, sp->layout->sm_fs_layout, sp->fs_spec_copy.ptr(), mode, &built) == VK_SUCCESS && built != VK_NULL_HANDLE) {
        __atomic_store_n(slot, built, __ATOMIC_RELEASE);
        return built;
    }
    return sp->fs_comp_pipe;
}

// v1.7 Lazy Specialization-Constant Zero-Bin VS-Fused Quad Pipeline (SM_VS_QUAD_FUSE=1)
static VkPipeline sm_get_vs_quad_fuse_pipe(SmDevice* dev, SmPipeline* sp) {
    if (!sp || !sp->vs_comp_pipe) return VK_NULL_HANDLE;
    VkPipeline p = __atomic_load_n(&sp->vs_quad_fuse_pipe, __ATOMIC_ACQUIRE);
    if (p != VK_NULL_HANDLE) return p;
    std::lock_guard<std::mutex> lk(sp->compile_mtx);
    p = sp->vs_quad_fuse_pipe;
    if (p != VK_NULL_HANDLE) return p;
    if (sp->vs_pipe_cached) {
        std::lock_guard<std::mutex> dlk(dev->mtx);
        auto it = dev->vs_quad_pipe_cache.find(sp->vs_comp_pipe);
        if (it != dev->vs_quad_pipe_cache.end() && it->second != VK_NULL_HANDLE) {
            sp->vs_quad_fuse_cached = true;
            __atomic_store_n(&sp->vs_quad_fuse_pipe, it->second, __ATOMIC_RELEASE);
            sp->vs_comp_spv.clear(); sp->vs_comp_spv.shrink_to_fit();
            return it->second;
        }
    }
    if (sp->vs_comp_spv.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  sp->vs_comp_spv.size() * 4u, sp->vs_comp_spv.data()};
    VkShaderModule csm = VK_NULL_HANDLE;
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm) != VK_SUCCESS || csm == VK_NULL_HANDLE)
        return VK_NULL_HANDLE;
    const VkSpecializationInfo* user_spec = sp->vs_spec_copy.ptr();
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint8_t> data;
    if (user_spec && user_spec->mapEntryCount > 0 && user_spec->pMapEntries)
        entries.assign(user_spec->pMapEntries, user_spec->pMapEntries + user_spec->mapEntryCount);
    if (user_spec && user_spec->dataSize > 0 && user_spec->pData) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(user_spec->pData);
        data.assign(ptr, ptr + user_spec->dataSize);
    }
    while (data.size() & 3u) data.push_back(0u);
    uint32_t off = (uint32_t)data.size();
    uint32_t one = 1u;
    data.resize(off + sizeof(uint32_t));
    memcpy(data.data() + off, &one, sizeof(uint32_t));
    entries.push_back({SM_VS_QUAD_FUSE_SPEC_ID, off, sizeof(uint32_t)});
    VkSpecializationInfo si{(uint32_t)entries.size(), entries.data(), data.size(), data.data()};
    VkPipelineLayout use_pl = sp->vs_canon_layout ? sp->vs_canon_layout : sp->layout->sm_vs_layout;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", &si},
        use_pl, VK_NULL_HANDLE, -1};
    VkPipeline built = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &built);
    dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
    if (r != VK_SUCCESS || built == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    if (sp->vs_pipe_cached) {
        std::lock_guard<std::mutex> dlk(dev->mtx);
        auto [it, ins] = dev->vs_quad_pipe_cache.emplace(sp->vs_comp_pipe, built);
        if (!ins) {
            dev->fn.DestroyPipeline(dev->real_dev, built, nullptr);
            built = it->second;
        }
        sp->vs_quad_fuse_cached = true;
    }
    __atomic_store_n(&sp->vs_quad_fuse_pipe, built, __ATOMIC_RELEASE);
    sp->vs_comp_spv.clear(); sp->vs_comp_spv.shrink_to_fit();
    return built;
}

// v1.8 Lazy True 1-Dispatch Fused VS+FS Quad Pipeline (Zero VS Dispatch, Zero VS->FS Barrier, Zero HBM3 ClipVerts!)
static VkPipeline sm_get_vsfs_quad_pipe(SmDevice* dev, SmPipeline* sp) {
    if (!sp || !sp->vs_comp_pipe || !sp->fs_comp_pipe) return VK_NULL_HANDLE;
    static const VkPipeline kUnfusible = reinterpret_cast<VkPipeline>((uintptr_t)1);
    VkPipeline p = __atomic_load_n(&sp->vsfs_quad_pipe, __ATOMIC_ACQUIRE);
    if (p == kUnfusible) return VK_NULL_HANDLE;
    if (p != VK_NULL_HANDLE) return p;
    std::lock_guard<std::mutex> lk(sp->compile_mtx);
    p = sp->vsfs_quad_pipe;
    if (p == kUnfusible) return VK_NULL_HANDLE;
    if (p != VK_NULL_HANDLE) return p;
    auto reject = [&]() -> VkPipeline {
        sp->vs_orig_spv.clear(); sp->vs_orig_spv.shrink_to_fit();
        sp->fs_orig_spv.clear(); sp->fs_orig_spv.shrink_to_fit();
        __atomic_store_n(&sp->vsfs_quad_pipe, kUnfusible, __ATOMIC_RELEASE);
        return VK_NULL_HANDLE;
    };
    if (sp->vs_orig_spv.empty() || sp->fs_orig_spv.empty() || !sp->layout || !sp->layout->sm_fs_layout)
        return reject();
    // Merge VS & FS specialization constants if present (reject on constantID collision)
    std::vector<VkSpecializationMapEntry> merged_entries;
    std::vector<uint8_t> merged_data;
    VkSpecializationInfo merged_si{};
    const VkSpecializationInfo* spec_ptr = nullptr;
    const VkSpecializationInfo* vsp = sp->vs_spec_copy.ptr();
    const VkSpecializationInfo* fsp = sp->fs_spec_copy.ptr();
    if (vsp && fsp) {
        for (uint32_t i = 0; i < vsp->mapEntryCount; ++i)
            for (uint32_t j = 0; j < fsp->mapEntryCount; ++j)
                if (vsp->pMapEntries[i].constantID == fsp->pMapEntries[j].constantID)
                    return reject();
        if (vsp->mapEntryCount > 0 && vsp->pMapEntries)
            merged_entries.assign(vsp->pMapEntries, vsp->pMapEntries + vsp->mapEntryCount);
        if (vsp->dataSize > 0 && vsp->pData) {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(vsp->pData);
            merged_data.assign(ptr, ptr + vsp->dataSize);
        }
        while (merged_data.size() & 3u) merged_data.push_back(0u);
        uint32_t fbase = (uint32_t)merged_data.size();
        if (fsp->mapEntryCount > 0 && fsp->pMapEntries) {
            for (uint32_t j = 0; j < fsp->mapEntryCount; ++j) {
                VkSpecializationMapEntry e = fsp->pMapEntries[j];
                e.offset += fbase;
                merged_entries.push_back(e);
            }
        }
        if (fsp->dataSize > 0 && fsp->pData) {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(fsp->pData);
            merged_data.insert(merged_data.end(), ptr, ptr + fsp->dataSize);
        }
        merged_si = {(uint32_t)merged_entries.size(), merged_entries.data(), merged_data.size(), merged_data.data()};
        spec_ptr = &merged_si;
    } else if (vsp) {
        spec_ptr = vsp;
    } else if (fsp) {
        spec_ptr = fsp;
    }
    std::vector<uint32_t> comp_spv;
    std::string err;
    SmFusedVsQuadMeta fmeta{};
    if (!sm_lower_fused_vsfs_quad_spirv(sp->vs_orig_spv, sp->fs_orig_spv, sp->vtx_input,
                                        sp->layout->sm_set_index, sp->fs_hints_copy,
                                        comp_spv, err, &fmeta)) {
        return reject();
    }
    if (fmeta.vb_count > 0u && !dev->has_bda) return reject();
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  comp_spv.size() * 4u, comp_spv.data()};
    VkShaderModule csm = VK_NULL_HANDLE;
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm) != VK_SUCCESS || csm == VK_NULL_HANDLE)
        return reject();
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", spec_ptr},
        sp->layout->sm_fs_layout, VK_NULL_HANDLE, -1};
    VkPipeline built = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &built);
    dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
    if (r != VK_SUCCESS || built == VK_NULL_HANDLE) return reject();
    sp->vsfs_vb_count = fmeta.vb_count;
    sp->vsfs_vb_binds[0] = fmeta.vb_binds[0];
    sp->vsfs_vb_binds[1] = fmeta.vb_binds[1];
    sp->vsfs_vb_min_elem_bytes[0] = fmeta.vb_min_elem_bytes[0];
    sp->vsfs_vb_min_elem_bytes[1] = fmeta.vb_min_elem_bytes[1];
    sp->vsfs_stride_vec4 = fmeta.stride_vec4;
    sp->vs_orig_spv.clear(); sp->vs_orig_spv.shrink_to_fit();
    sp->fs_orig_spv.clear(); sp->fs_orig_spv.shrink_to_fit();
    __atomic_store_n(&sp->vsfs_quad_pipe, built, __ATOMIC_RELEASE);
    return built;
}

static void sm_ensure_gfx_pipe_compiled(SmDevice* dev, SmPipeline* sp) {
    if (!sp || sp->is_compute || sp->gfx_compiled.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> clk(sp->compile_mtx);
    if (sp->gfx_compiled.load(std::memory_order_relaxed) || !sp->pending) return;
    int old_cancel = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
    struct CancelRestore { int st; ~CancelRestore() { pthread_setcancelstate(st, nullptr); } } _cr{old_cancel};

    SmPendingGfxCompile& P = *sp->pending;
    const std::vector<uint32_t>* vs_spv_ptr  = P.vs_spv.empty()  ? nullptr : &P.vs_spv;
    const std::vector<uint32_t>* tcs_spv_ptr = P.tcs_spv.empty() ? nullptr : &P.tcs_spv;
    const std::vector<uint32_t>* tes_spv_ptr = P.tes_spv.empty() ? nullptr : &P.tes_spv;
    const std::vector<uint32_t>* gs_spv_ptr  = P.gs_spv.empty()  ? nullptr : &P.gs_spv;
    const std::vector<uint32_t>* fs_spv_ptr  = P.fs_spv.empty()  ? nullptr : &P.fs_spv;
    const VkSpecializationInfo* vs_spec  = P.vs_spec.ptr();
    const VkSpecializationInfo* tcs_spec = P.tcs_spec.ptr();
    const VkSpecializationInfo* tes_spec = P.tes_spec.ptr();
    const VkSpecializationInfo* gs_spec  = P.gs_spec.ptr();
    const VkSpecializationInfo* fs_spec  = P.fs_spec.ptr();

    bool ok = true;
    SmVsLowerMeta vs_meta{};
    SmTessCtrlLowerMeta tcs_meta{};
    SmTessEvalLowerMeta tes_meta{};
    SmGsLowerMeta gs_meta{};
    uint32_t fs_stride = 2u;
    if (vs_spv_ptr) {
        std::vector<uint32_t> vs_comp_spv;
        std::string err;
        static const bool kNoVsBda = (getenv("SMRAST_NO_VS_BDA") != nullptr);
        static const bool kNoVsTbuf = (getenv("SMRAST_NO_VS_TBUF") != nullptr);
        bool enable_vs_bda = !kNoVsBda && dev->has_bda && dev->rast.has_bindless &&
                             (sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE);
        bool enable_vs_tbuf = !kNoVsTbuf && enable_vs_bda && dev->rast.has_bindless_tbuf;
        if (!sm_lower_vertex_spirv(*vs_spv_ptr, sp->vtx_input, vs_spec, sp->layout->sm_set_index, vs_comp_spv, err, &vs_meta,
                                   P.pipe_dyn_ubos.empty() ? nullptr : &P.pipe_dyn_ubos, enable_vs_bda, enable_vs_tbuf)) {
            fprintf(stderr, "[SmRast] VS lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->vs_writes_point_size   = vs_meta.writes_point_size;
            sp->vs_writes_clip_dist    = vs_meta.writes_clip_dist;
            sp->vs_writes_cull_dist    = vs_meta.writes_cull_dist;
            sp->vs_clip_count          = vs_meta.clip_count;
            sp->vs_cull_count          = vs_meta.cull_count;
            sp->vs_stage_clip_count    = vs_meta.writes_clip_dist ? vs_meta.clip_count : 0u;
            sp->vs_out_stride_vec4     = vs_meta.stride_vec4;
            sp->vs_uses_push_constants = vs_meta.uses_push_constants;
            sp->vs_batched_push_ok     = vs_meta.batched_push_ok;
            sp->vs_batched_dyn_ubo_ok  = vs_meta.batched_dyn_ubo_ok;
            sp->vs_dyn_ubo_set         = vs_meta.dyn_ubo_set;
            sp->vs_dyn_ubo_binding     = vs_meta.dyn_ubo_binding;
            sp->vs_dyn_ubo_slot        = vs_meta.dyn_ubo_slot;
            sp->vs_used_set_mask       = vs_meta.used_set_mask;
            sp->vs_bindless_ok         = vs_meta.vs_bindless_ok;
            sp->vs_uses_bindless_heap  = vs_meta.vs_uses_bindless_heap;
            sp->vs_bindless_set_mask   = vs_meta.vs_bindless_set_mask;
            sp->vs_bindless_slots      = std::move(vs_meta.vs_bindless_slots);
            // v1.6 Cross-Pipeline Canonical VS Layout + VS Pipeline Cache (collapses 64 material VS pipes -> 1 Mega-VS run!)
            VkPipelineLayout use_vs_layout = sp->layout->sm_vs_layout;
            SmVsPipeKey vp_key{};
            bool can_dedup_vs = (dev->empty_dsl != VK_NULL_HANDLE);
            if (can_dedup_vs) {
                SmVsLayoutKey lk_key{};
                lk_key.sm_set_index = sp->layout->sm_set_index;
                lk_key.uses_bindless_heap = (vs_meta.vs_uses_bindless_heap && dev->rast.has_bindless && dev->rast.bindless_dsl != VK_NULL_HANDLE && sp->layout->sm_set_index < 15u);
                if (vs_meta.uses_push_constants && !sp->layout->push_ranges.empty()) {
                    lk_key.push_off  = sp->layout->push_ranges[0].offset;
                    lk_key.push_size = sp->layout->push_ranges[0].size;
                }
                lk_key.dsl_ids.resize(sp->layout->app_dsls.size(), 0ULL);
                std::vector<VkDescriptorSetLayout> canon_dsls(sp->layout->app_dsls.size() + 1u);
                {
                    std::lock_guard<std::mutex> lk(dev->mtx);
                    for (size_t s = 0; s < sp->layout->app_dsls.size(); ++s) {
                        bool used = (s < 32u) && ((vs_meta.used_set_mask & (1u << s)) != 0u);
                        if (used && sp->layout->app_dsls[s] != VK_NULL_HANDLE) {
                            auto it = dev->dsl_id_map.find(sp->layout->app_dsls[s]);
                            lk_key.dsl_ids[s] = (it != dev->dsl_id_map.end()) ? it->second : ((uint64_t)(uintptr_t)sp->layout->app_dsls[s] | (1ULL << 63u));
                            canon_dsls[s] = sp->layout->app_dsls[s];
                        } else {
                            lk_key.dsl_ids[s] = 0ULL;
                            canon_dsls[s] = dev->empty_dsl;
                        }
                    }
                    canon_dsls[sp->layout->app_dsls.size()] = dev->rast.vs_int_dsl;
                    if (lk_key.uses_bindless_heap) canon_dsls.push_back(dev->rast.bindless_dsl);
                    auto lit = dev->vs_layout_cache.find(lk_key);
                    if (lit != dev->vs_layout_cache.end()) {
                        use_vs_layout = lit->second;
                    } else {
                        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, lk_key.push_off, lk_key.push_size};
                        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                            (uint32_t)canon_dsls.size(), canon_dsls.data(),
                            lk_key.push_size > 0 ? 1u : 0u, lk_key.push_size > 0 ? &pr : nullptr};
                        VkPipelineLayout new_pl = VK_NULL_HANDLE;
                        if (dev->fn.CreatePipelineLayout(dev->real_dev, &lci, nullptr, &new_pl) == VK_SUCCESS && new_pl != VK_NULL_HANDLE) {
                            dev->vs_layout_cache.emplace(std::move(lk_key), new_pl);
                            use_vs_layout = new_pl;
                        } else {
                            can_dedup_vs = false;
                        }
                    }
                }
                if (can_dedup_vs) {
                    sp->vs_canon_layout = use_vs_layout;
                    vp_key.layout = use_vs_layout;
                    vp_key.spv = vs_comp_spv;
                    if (vs_spec && vs_spec->mapEntryCount > 0 && vs_spec->pMapEntries) {
                        size_t mb = vs_spec->mapEntryCount * sizeof(VkSpecializationMapEntry);
                        vp_key.spec_blob.resize(mb + vs_spec->dataSize);
                        memcpy(vp_key.spec_blob.data(), vs_spec->pMapEntries, mb);
                        if (vs_spec->dataSize > 0 && vs_spec->pData)
                            memcpy(vp_key.spec_blob.data() + mb, vs_spec->pData, vs_spec->dataSize);
                    }
                    std::lock_guard<std::mutex> lk(dev->mtx);
                    auto pit = dev->vs_pipe_cache.find(vp_key);
                    if (pit != dev->vs_pipe_cache.end()) {
                        sp->vs_comp_pipe = pit->second;
                        sp->vs_pipe_cached = true;
                        dev->vs_pipe_cache_hits++;
                    }
                }
            }
            if (!sp->vs_comp_pipe) {
                VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs_comp_spv.size()*4, vs_comp_spv.data()};
                VkShaderModule csm = VK_NULL_HANDLE;
                dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
                VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", vs_spec},
                    use_vs_layout, VK_NULL_HANDLE, -1};
                VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &sp->vs_comp_pipe);
                dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
                if (r != VK_SUCCESS) {
                    fprintf(stderr, "[SmRast] VS CreateComputePipelines failed: %d\n", r);
                    ok = false;
                } else if (can_dedup_vs && sp->vs_comp_pipe) {
                    std::lock_guard<std::mutex> lk(dev->mtx);
                    auto [it, inserted] = dev->vs_pipe_cache.emplace(std::move(vp_key), sp->vs_comp_pipe);
                    if (!inserted) {
                        dev->fn.DestroyPipeline(dev->real_dev, sp->vs_comp_pipe, nullptr);
                        sp->vs_comp_pipe = it->second;
                        dev->vs_pipe_cache_hits++;
                    }
                    sp->vs_pipe_cached = true;
                }
            }
            if (ok && sp->vs_comp_pipe) {
                sp->vs_comp_spv = std::move(vs_comp_spv);
                sp->vs_spec_copy.assign(vs_spec);
            }
        }
    }
    if (ok && tcs_spv_ptr) {
        std::vector<uint32_t> tcs_comp_spv;
        std::string err;
        if (!sm_lower_tess_ctrl_spirv(*tcs_spv_ptr, tcs_spec, sp->layout->sm_set_index, tcs_comp_spv, err, &tcs_meta)) {
            fprintf(stderr, "[SmRast] TCS lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->has_tcs               = true;
            sp->tcs_out_cp            = tcs_meta.out_cp;
            sp->tcs_vert_stride_vec4  = tcs_meta.out_stride_vec4;
            sp->tcs_patch_stride_vec4 = tcs_meta.patch_stride_vec4;
            sp->tcs_clip_count        = tcs_meta.writes_clip_dist ? tcs_meta.clip_count : 0u;
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, tcs_comp_spv.size()*4, tcs_comp_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", tcs_spec},
                sp->layout->sm_gs_layout, VK_NULL_HANDLE, -1};
            VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &sp->tcs_comp_pipe);
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            if (r != VK_SUCCESS) { fprintf(stderr, "[SmRast] TCS CreateComputePipelines failed: %d\n", r); ok = false; }
        }
    }
    if (ok && tes_spv_ptr) {
        std::vector<uint32_t> tes_comp_spv;
        std::string err;
        if (!sm_lower_tess_eval_spirv(*tes_spv_ptr, tes_spec, sp->layout->sm_set_index, tes_comp_spv, err, &tes_meta)) {
            fprintf(stderr, "[SmRast] TES lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->has_tess             = true;
            sp->tes_domain           = tes_meta.domain;
            sp->tes_spacing          = tes_meta.spacing;
            sp->tes_ccw              = tes_meta.ccw;
            sp->tes_point_mode       = tes_meta.point_mode;
            sp->tes_out_topo         = tes_meta.out_topo;
            sp->tes_out_stride_vec4  = tes_meta.out_stride_vec4;
            sp->tes_writes_clip_dist = tes_meta.writes_clip_dist;
            sp->tes_clip_count       = tes_meta.clip_count;
            sp->vs_writes_point_size = tes_meta.writes_point_size;
            sp->vs_writes_clip_dist  = tes_meta.writes_clip_dist;
            sp->vs_writes_cull_dist  = tes_meta.writes_cull_dist;
            sp->vs_clip_count        = tes_meta.clip_count;
            sp->vs_cull_count        = tes_meta.cull_count;
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, tes_comp_spv.size()*4, tes_comp_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", tes_spec},
                sp->layout->sm_gs_layout, VK_NULL_HANDLE, -1};
            VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &sp->tes_comp_pipe);
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            if (r != VK_SUCCESS) { fprintf(stderr, "[SmRast] TES CreateComputePipelines failed: %d\n", r); ok = false; }
        }
    }
    if (ok && gs_spv_ptr) {
        std::vector<uint32_t> gs_comp_spv;
        std::string err;
        if (!sm_lower_geometry_spirv(*gs_spv_ptr, gs_spec, sp->layout->sm_set_index, gs_comp_spv, err, &gs_meta)) {
            fprintf(stderr, "[SmRast] GS lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->has_gs               = true;
            sp->gs_in_verts          = gs_meta.in_verts;
            sp->gs_out_topo          = gs_meta.out_topo;
            sp->gs_invocations       = gs_meta.invocations;
            sp->gs_max_verts         = gs_meta.max_verts;
            sp->gs_writes_prim_id    = gs_meta.writes_prim_id;
            sp->vs_writes_point_size = gs_meta.writes_point_size;
            sp->vs_writes_clip_dist  = gs_meta.writes_clip_dist;
            sp->vs_writes_cull_dist  = gs_meta.writes_cull_dist;
            sp->vs_clip_count        = gs_meta.clip_count;
            sp->vs_cull_count        = gs_meta.cull_count;
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, gs_comp_spv.size()*4, gs_comp_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", gs_spec},
                sp->layout->sm_gs_layout, VK_NULL_HANDLE, -1};
            VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &sp->gs_comp_pipe);
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            if (r != VK_SUCCESS) { fprintf(stderr, "[SmRast] GS CreateComputePipelines failed: %d\n", r); ok = false; }
        }
    }
    const std::vector<uint32_t>* xfb_spv = gs_spv_ptr ? gs_spv_ptr : (tes_spv_ptr ? tes_spv_ptr : vs_spv_ptr);
    if (ok && xfb_spv) {
        sp->has_xfb = sm_reflect_xfb_spirv(*xfb_spv, sp->xfb_attrs, sp->xfb_strides);
    }
    if (ok && fs_spv_ptr) {
        sp->fs_sem = sm_analyze_fragment_spirv(*fs_spv_ptr);
        SmDynUboDesc batched_du{0, 0, 0xFFFFFFFFu};
        SmFsBindlessMeta bl_meta{};
        bool want_bindless = (dev->rast.has_bindless && dev->has_bda && dev->pd->profile.enable_bindless &&
                              sp->layout->sm_set_index < 15u && !sp->fs_sem.has_side_effects());
        P.fs_hints.enable_tbuf = (want_bindless && dev->rast.has_bindless_tbuf && getenv("SMRAST_NO_VS_TBUF") == nullptr);
        std::vector<uint32_t> fs_comp_spv;
        std::string err;
        if (!sm_lower_fragment_spirv(*fs_spv_ptr, fs_spec, sp->layout->sm_set_index, P.fs_hints, fs_comp_spv, err,
                                     &sp->fs_uses_push_constants, &sp->fs_has_discard, &sp->fs_writes_depth,
                                     P.pipe_dyn_ubos.empty() ? nullptr : &P.pipe_dyn_ubos,
                                     &sp->fs_batched_push_ok, &batched_du, &fs_stride,
                                     want_bindless, &bl_meta, &sp->fs_uses_flat_or_primid)) {
            fprintf(stderr, "[SmRast] FS lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->fs_has_discard          = sp->fs_has_discard || sp->fs_sem.has_discard;
            sp->fs_writes_depth         = sp->fs_writes_depth || sp->fs_sem.writes_depth;
            sp->fs_sem.has_discard      = sp->fs_has_discard;
            sp->fs_sem.writes_depth     = sp->fs_writes_depth;
            sp->fs_has_discard_or_depth = sp->fs_has_discard || sp->fs_writes_depth;
            sp->fs_bindless_ok          = bl_meta.bindless_ok;
            sp->fs_used_set_mask        = bl_meta.used_set_mask;
            sp->fs_bindless_set_mask    = bl_meta.bindless_set_mask;
            sp->fs_bindless_slots       = std::move(bl_meta.slots);
            if (batched_du.dyn_slot != 0xFFFFFFFFu) {
                sp->fs_batched_dyn_ubo_ok = true;
                sp->fs_dyn_ubo_set     = batched_du.set;
                sp->fs_dyn_ubo_binding = batched_du.binding;
                sp->fs_dyn_ubo_slot    = batched_du.dyn_slot;
            }
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_comp_spv.size()*4, fs_comp_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkResult r = sm_create_fs_mode_pipe(dev, csm, sp->layout->sm_fs_layout, fs_spec, 0u, &sp->fs_comp_pipe);
            if (r != VK_SUCCESS) {
                dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
                fprintf(stderr, "[SmRast] FS CreateComputePipelines failed: %d\n", r);
                ok = false;
            } else {
                sp->fs_comp_mod = csm;
                sp->fs_spec_copy.assign(fs_spec);
            }
        }
    } else if (ok && !fs_spv_ptr && (sp->stencil_test || P.has_dyn_stencil)) {
        std::vector<uint32_t> stn_spv;
        std::string err;
        if (sm_build_null_fs_stencil_spv(sp->layout->sm_set_index, stn_spv, err)) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, stn_spv.size()*4, stn_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", nullptr},
                sp->layout->sm_fs_layout, VK_NULL_HANDLE, -1};
            dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &sp->fs_comp_pipe);
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            sp->is_null_fs_stencil = true;
        }
    }
    if (ok) {
        uint32_t pre_fs_stride = sp->has_gs ? gs_meta.out_stride_vec4 : (sp->has_tess ? tes_meta.out_stride_vec4 : vs_meta.stride_vec4);
        bool force_full = (sp->vs_writes_point_size || sp->vs_writes_clip_dist || sp->vs_writes_cull_dist ||
                           sp->line_stipple_enable || sp->line_rast_mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT);
        sp->vert_stride_vec4 = force_full
                               ? SM_VERT_STRIDE_VEC4
                               : std::min<uint32_t>(SM_VERT_STRIDE_VEC4, std::max<uint32_t>(2u, std::max(pre_fs_stride, fs_stride)));
        if (!sp->has_gs && !sp->has_tess) sp->vs_out_stride_vec4 = sp->vert_stride_vec4;
        if (vs_spv_ptr && fs_spv_ptr && !sp->has_gs && !sp->has_tess && !sp->fs_sem.has_side_effects() && !sp->is_null_fs_stencil) {
            sp->vs_orig_spv   = std::move(P.vs_spv);
            sp->fs_orig_spv   = std::move(P.fs_spv);
            sp->fs_hints_copy = P.fs_hints;
        }
    }
    if (!ok) {
        if (sp->vs_comp_pipe && !sp->vs_pipe_cached) dev->fn.DestroyPipeline(dev->real_dev, sp->vs_comp_pipe, nullptr);
        sp->vs_comp_pipe = VK_NULL_HANDLE;
        sp->vs_pipe_cached = false;
        if (sp->vs_quad_fuse_pipe && !sp->vs_quad_fuse_cached) dev->fn.DestroyPipeline(dev->real_dev, sp->vs_quad_fuse_pipe, nullptr);
        sp->vs_quad_fuse_pipe = VK_NULL_HANDLE;
        sp->vs_quad_fuse_cached = false;
        sp->vs_comp_spv.clear();
        if (sp->vsfs_quad_pipe && sp->vsfs_quad_pipe != reinterpret_cast<VkPipeline>((uintptr_t)1))
            dev->fn.DestroyPipeline(dev->real_dev, sp->vsfs_quad_pipe, nullptr);
        sp->vsfs_quad_pipe = VK_NULL_HANDLE;
        sp->vs_orig_spv.clear();
        sp->fs_orig_spv.clear();
        if (sp->tcs_comp_pipe) { dev->fn.DestroyPipeline(dev->real_dev, sp->tcs_comp_pipe, nullptr); sp->tcs_comp_pipe = VK_NULL_HANDLE; }
        if (sp->tes_comp_pipe) { dev->fn.DestroyPipeline(dev->real_dev, sp->tes_comp_pipe, nullptr); sp->tes_comp_pipe = VK_NULL_HANDLE; }
        if (sp->gs_comp_pipe)  { dev->fn.DestroyPipeline(dev->real_dev, sp->gs_comp_pipe, nullptr);  sp->gs_comp_pipe = VK_NULL_HANDLE; }
        if (sp->fs_comp_pipe)  { dev->fn.DestroyPipeline(dev->real_dev, sp->fs_comp_pipe, nullptr);  sp->fs_comp_pipe = VK_NULL_HANDLE; }
        if (sp->fs_pers_pipe)  { dev->fn.DestroyPipeline(dev->real_dev, sp->fs_pers_pipe, nullptr);  sp->fs_pers_pipe = VK_NULL_HANDLE; }
        if (sp->fs_quad_pipe)        { dev->fn.DestroyPipeline(dev->real_dev, sp->fs_quad_pipe, nullptr);        sp->fs_quad_pipe = VK_NULL_HANDLE; }
        if (sp->fs_quad_inline_pipe) { dev->fn.DestroyPipeline(dev->real_dev, sp->fs_quad_inline_pipe, nullptr); sp->fs_quad_inline_pipe = VK_NULL_HANDLE; }
        if (sp->fs_comp_mod)         { dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_comp_mod, nullptr);     sp->fs_comp_mod = VK_NULL_HANDLE; }
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->failed_gfx_pipes++;
    } else {
        uint32_t seq = 0;
        {
            std::lock_guard<std::mutex> lk(dev->mtx);
            seq = dev->compiled_gfx_pipes++;
        }
        sp->seq_id = seq;
        if (seq < 15 || (seq % 10) == 0 || sp->has_gs || sp->has_tess) {
            fprintf(stderr, "[SmRast] Compiled Graphics Pipeline #%u -> H20 Compute VS%s%s+Bin+Fine+%s OK!\n",
                    seq, sp->has_tess ? (sp->has_tcs ? "+TCS+TES" : "+TES") : "", sp->has_gs ? "+GS" : "",
                    fs_spv_ptr ? "QuadFS" : "DepthOnly");
        }
    }
    sp->pending.reset();
    sp->gfx_compiled.store(true, std::memory_order_release);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateGraphicsPipelines(
        VkDevice d, VkPipelineCache, uint32_t count, const VkGraphicsPipelineCreateInfo* cis,
        const VkAllocationCallbacks*, VkPipeline* outs) {
    int old_cancel = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
    struct CancelRestore { int st; ~CancelRestore() { pthread_setcancelstate(st, nullptr); } } _cr{old_cancel};
    auto* dev = reinterpret_cast<SmDevice*>(d);
    for (uint32_t i = 0; i < count; ++i) {
        const auto& gci = cis[i];
        auto* sp = new SmPipeline();
        sp->is_compute = false;
        sp->layout = from_h<SmPipelineLayout>(gci.layout);
        if (sp->layout) sp->layout->ref_cnt.fetch_add(1, std::memory_order_relaxed);

        if (gci.pVertexInputState) {
            sp->vtx_input.bindings.assign(gci.pVertexInputState->pVertexBindingDescriptions,
                                          gci.pVertexInputState->pVertexBindingDescriptions + gci.pVertexInputState->vertexBindingDescriptionCount);
            sp->vtx_input.attrs.assign(gci.pVertexInputState->pVertexAttributeDescriptions,
                                       gci.pVertexInputState->pVertexAttributeDescriptions + gci.pVertexInputState->vertexAttributeDescriptionCount);
            for (const auto& bd : sp->vtx_input.bindings) {
                if (bd.binding < SM_MAX_VTX_BINDINGS) {
                    sp->vtx_binding_strides[bd.binding] = bd.stride;
                    if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
                        sp->vtx_inst_rate_mask |= (1u << bd.binding);
                }
            }
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pVertexInputState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT) {
                    const auto* dci = reinterpret_cast<const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(n);
                    for (uint32_t di = 0; di < dci->vertexBindingDivisorCount && dci->pVertexBindingDivisors; ++di) {
                        uint32_t b = dci->pVertexBindingDivisors[di].binding;
                        if (b < SM_MAX_VTX_BINDINGS) sp->vtx_input.divisors[b] = dci->pVertexBindingDivisors[di].divisor;
                    }
                }
            }
        }
        if (gci.pInputAssemblyState) {
            sp->topology     = gci.pInputAssemblyState->topology;
            sp->prim_restart = (gci.pInputAssemblyState->primitiveRestartEnable == VK_TRUE);
        }
        if (gci.pTessellationState && gci.pTessellationState->patchControlPoints > 0) {
            sp->patch_control_points = std::clamp(gci.pTessellationState->patchControlPoints, 1u, 32u);
        }
        if (gci.pRasterizationState) {
            sp->polygon_mode       = gci.pRasterizationState->polygonMode;
            sp->cull_mode          = gci.pRasterizationState->cullMode;
            sp->front_face         = gci.pRasterizationState->frontFace;
            sp->line_width         = std::max(1.0f, gci.pRasterizationState->lineWidth);
            sp->depth_clamp        = (gci.pRasterizationState->depthClampEnable == VK_TRUE);
            sp->depth_clip         = !sp->depth_clamp;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pRasterizationState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT) {
                    sp->depth_clip = (reinterpret_cast<const VkPipelineRasterizationDepthClipStateCreateInfoEXT*>(n)->depthClipEnable == VK_TRUE);
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT) {
                    auto pm = reinterpret_cast<const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(n)->provokingVertexMode;
                    sp->last_provoking_vertex = (pm == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT) {
                    const auto* ls = reinterpret_cast<const VkPipelineRasterizationLineStateCreateInfoEXT*>(n);
                    sp->line_rast_mode      = ls->lineRasterizationMode;
                    sp->line_stipple_enable = (ls->stippledLineEnable == VK_TRUE);
                    if (sp->line_stipple_enable) {
                        sp->line_stipple_factor  = std::clamp(ls->lineStippleFactor, 1u, 256u);
                        sp->line_stipple_pattern = ls->lineStipplePattern;
                    } else {
                        sp->line_stipple_factor  = 1u;
                        sp->line_stipple_pattern = 0xFFFFu;
                    }
                }
            }
            sp->rasterizer_discard = (gci.pRasterizationState->rasterizerDiscardEnable == VK_TRUE);
            sp->depth_bias_enable  = (gci.pRasterizationState->depthBiasEnable == VK_TRUE);
            sp->depth_bias_const   = gci.pRasterizationState->depthBiasConstantFactor;
            sp->depth_bias_clamp   = gci.pRasterizationState->depthBiasClamp;
            sp->depth_bias_slope   = gci.pRasterizationState->depthBiasSlopeFactor;
        }
        if (gci.pDepthStencilState) {
            sp->depth_test        = (gci.pDepthStencilState->depthTestEnable == VK_TRUE);
            sp->depth_write       = (gci.pDepthStencilState->depthWriteEnable == VK_TRUE);
            sp->depth_op          = gci.pDepthStencilState->depthCompareOp;
            sp->depth_bounds_test = (gci.pDepthStencilState->depthBoundsTestEnable == VK_TRUE);
            sp->min_depth_bounds  = gci.pDepthStencilState->minDepthBounds;
            sp->max_depth_bounds  = gci.pDepthStencilState->maxDepthBounds;
            sp->stencil_test      = (gci.pDepthStencilState->stencilTestEnable == VK_TRUE);
            sp->stencil_front     = gci.pDepthStencilState->front;
            sp->stencil_back      = gci.pDepthStencilState->back;
        }
        bool has_dyn_stencil = false;
        uint32_t dyn_mask = 0u;
        if (gci.pDynamicState && gci.pDynamicState->pDynamicStates) {
            for (uint32_t ds_i = 0; ds_i < gci.pDynamicState->dynamicStateCount; ++ds_i) {
                switch (gci.pDynamicState->pDynamicStates[ds_i]) {
                    case VK_DYNAMIC_STATE_VIEWPORT:
                    case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT:             dyn_mask |= (1u << 0u);  break;
                    case VK_DYNAMIC_STATE_SCISSOR:
                    case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT:              dyn_mask |= (1u << 1u);  break;
                    case VK_DYNAMIC_STATE_LINE_WIDTH:                      dyn_mask |= (1u << 2u);  break;
                    case VK_DYNAMIC_STATE_DEPTH_BIAS:                      dyn_mask |= (1u << 3u);  break;
                    case VK_DYNAMIC_STATE_BLEND_CONSTANTS:                 dyn_mask |= (1u << 4u);  break;
                    case VK_DYNAMIC_STATE_DEPTH_BOUNDS:                    dyn_mask |= (1u << 5u);  break;
                    case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:            dyn_mask |= (1u << 6u);  break;
                    case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:              dyn_mask |= (1u << 7u);  break;
                    case VK_DYNAMIC_STATE_STENCIL_REFERENCE:               dyn_mask |= (1u << 8u);  break;
                    case VK_DYNAMIC_STATE_CULL_MODE:                       dyn_mask |= (1u << 9u);  break;
                    case VK_DYNAMIC_STATE_FRONT_FACE:                      dyn_mask |= (1u << 10u); break;
                    case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:              dyn_mask |= (1u << 11u); break;
                    case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE:     dyn_mask |= (1u << 12u); break;
                    case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE:               dyn_mask |= (1u << 13u); break;
                    case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE:              dyn_mask |= (1u << 14u); break;
                    case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP:                dyn_mask |= (1u << 15u); break;
                    case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE:        dyn_mask |= (1u << 16u); break;
                    case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE:             dyn_mask |= (1u << 17u); has_dyn_stencil = true; break;
                    case VK_DYNAMIC_STATE_STENCIL_OP:                      dyn_mask |= (1u << 18u); has_dyn_stencil = true; break;
                    case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE:       dyn_mask |= (1u << 19u); break;
                    case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE:               dyn_mask |= (1u << 20u); break;
                    case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE:        dyn_mask |= (1u << 21u); break;
                    case VK_DYNAMIC_STATE_LINE_STIPPLE_EXT:                dyn_mask |= (1u << 22u); break;
                    default: break;
                }
            }
        }
        sp->dyn_state_mask = dyn_mask;
        if (gci.pColorBlendState) {
            sp->logic_op_enable = (gci.pColorBlendState->logicOpEnable == VK_TRUE);
            sp->logic_op        = gci.pColorBlendState->logicOp;
            for (int k = 0; k < 4; ++k) sp->blend_constants[k] = gci.pColorBlendState->blendConstants[k];
            if (gci.pColorBlendState->attachmentCount > 0 && gci.pColorBlendState->pAttachments) {
                uint32_t nb = std::min(gci.pColorBlendState->attachmentCount, SM_MAX_MRT);
                for (uint32_t b = 0; b < nb; ++b) {
                    const auto& cb = gci.pColorBlendState->pAttachments[b];
                    sp->blend_enable[b]     = (cb.blendEnable == VK_TRUE);
                    sp->src_color_blend[b]  = cb.srcColorBlendFactor;
                    sp->dst_color_blend[b]  = cb.dstColorBlendFactor;
                    sp->color_blend_op[b]   = cb.colorBlendOp;
                    sp->src_alpha_blend[b]  = cb.srcAlphaBlendFactor;
                    sp->dst_alpha_blend[b]  = cb.dstAlphaBlendFactor;
                    sp->alpha_blend_op[b]   = cb.alphaBlendOp;
                    sp->color_write_mask[b] = cb.colorWriteMask;
                }
            }
        }
        if (gci.pViewportState) {
            if (gci.pViewportState->viewportCount > 0 && gci.pViewportState->pViewports) {
                sp->has_static_vp = true; sp->static_vp = gci.pViewportState->pViewports[0];
            }
            if (gci.pViewportState->scissorCount > 0 && gci.pViewportState->pScissors) {
                sp->has_static_scissor = true; sp->static_scissor = gci.pViewportState->pScissors[0];
            }
        }

        // Automatically lower Vertex, Tessellation (TCS/TES), Geometry & Fragment SPIR-V -> H20 Compute Shaders!
        SmShaderModule *vs_mod = nullptr, *tcs_mod = nullptr, *tes_mod = nullptr, *gs_mod = nullptr, *fs_mod = nullptr;
        std::vector<uint32_t> vs_inline_spv, tcs_inline_spv, tes_inline_spv, gs_inline_spv, fs_inline_spv;
        const VkSpecializationInfo *vs_spec = nullptr, *tcs_spec = nullptr, *tes_spec = nullptr, *gs_spec = nullptr, *fs_spec = nullptr;
        uint8_t gfx_bda_mode = 0u;
        for (uint32_t s = 0; s < gci.stageCount; ++s) {
            auto extract_inline = [&](const void* pNext, std::vector<uint32_t>& dst) {
                for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(pNext); n; n = n->pNext) {
                    if (n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                        const auto* smci = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
                        gfx_bda_mode = std::max(gfx_bda_mode, sm_spirv_bda_write_mode(smci->pCode, smci->codeSize));
                        if (smci->pCode && smci->codeSize >= 4)
                            dst.assign(smci->pCode, smci->pCode + smci->codeSize / 4);
                        return;
                    }
                }
            };
            if (gci.pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) vs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, vs_inline_spv);
                vs_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) tcs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, tcs_inline_spv);
                tcs_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) tes_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, tes_inline_spv);
                tes_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_GEOMETRY_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) gs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, gs_inline_spv);
                gs_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) fs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, fs_inline_spv);
                fs_spec = gci.pStages[s].pSpecializationInfo;
            }
        }
        sp->bda_write_mode = std::max({gfx_bda_mode,
                                       vs_mod  ? vs_mod->bda_write_mode  : (uint8_t)0u,
                                       tcs_mod ? tcs_mod->bda_write_mode : (uint8_t)0u,
                                       tes_mod ? tes_mod->bda_write_mode : (uint8_t)0u,
                                       gs_mod  ? gs_mod->bda_write_mode  : (uint8_t)0u,
                                       fs_mod  ? fs_mod->bda_write_mode  : (uint8_t)0u});
        const std::vector<uint32_t>* vs_spv_ptr  = vs_mod  ? &vs_mod->spirv  : (!vs_inline_spv.empty()  ? &vs_inline_spv  : nullptr);
        const std::vector<uint32_t>* tcs_spv_ptr = tcs_mod ? &tcs_mod->spirv : (!tcs_inline_spv.empty() ? &tcs_inline_spv : nullptr);
        const std::vector<uint32_t>* tes_spv_ptr = tes_mod ? &tes_mod->spirv : (!tes_inline_spv.empty() ? &tes_inline_spv : nullptr);
        const std::vector<uint32_t>* gs_spv_ptr  = gs_mod  ? &gs_mod->spirv  : (!gs_inline_spv.empty()  ? &gs_inline_spv  : nullptr);
        const std::vector<uint32_t>* fs_spv_ptr  = fs_mod  ? &fs_mod->spirv  : (!fs_inline_spv.empty()  ? &fs_inline_spv  : nullptr);

        auto pend = std::make_unique<SmPendingGfxCompile>();
        if (vs_spv_ptr)  pend->vs_spv  = *vs_spv_ptr;
        if (tcs_spv_ptr) pend->tcs_spv = *tcs_spv_ptr;
        if (tes_spv_ptr) pend->tes_spv = *tes_spv_ptr;
        if (gs_spv_ptr)  pend->gs_spv  = *gs_spv_ptr;
        if (fs_spv_ptr)  pend->fs_spv  = *fs_spv_ptr;
        pend->vs_spec.assign(vs_spec);
        pend->tcs_spec.assign(tcs_spec);
        pend->tes_spec.assign(tes_spec);
        pend->gs_spec.assign(gs_spec);
        pend->fs_spec.assign(fs_spec);
        pend->has_dyn_stencil = has_dyn_stencil;
        if (fs_spv_ptr) {
            pend->fs_hints.stencil_en      = sp->stencil_test || has_dyn_stencil;
            pend->fs_hints.depth_test_en   = sp->depth_test || ((dyn_mask & (1u << 13u)) != 0u);
            pend->fs_hints.depth_write_en  = (sp->depth_write && sp->depth_test) || ((dyn_mask & ((1u << 13u) | (1u << 14u))) != 0u);
            pend->fs_hints.depth_bounds_en = sp->depth_bounds_test || ((dyn_mask & (1u << 16u)) != 0u);
            pend->fs_hints.logic_op_en     = sp->logic_op_enable;
            pend->fs_hints.line_stipple = sp->line_stipple_enable;
            pend->fs_hints.line_smooth  = (sp->line_rast_mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT);
            pend->fs_hints.logic_op    = (uint32_t)sp->logic_op;
            for (uint32_t b = 0; b < SM_MAX_MRT; ++b) {
                pend->fs_hints.blend_en[b]   = sp->blend_enable[b];
                pend->fs_hints.write_mask[b] = sp->color_write_mask[b];
            }
            if (gci.renderPass != VK_NULL_HANDLE) {
                auto* rp = from_h<SmRenderPass>(gci.renderPass);
                const SmSubpassDesc* spd_sp = (gci.subpass < rp->subpasses.size()) ? &rp->subpasses[gci.subpass] : nullptr;
                uint32_t nc = spd_sp ? spd_sp->color_attach_count : rp->color_attach_count;
                for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) {
                    int idx = spd_sp ? spd_sp->color_attach_idxs[r] : rp->color_attach_idxs[r];
                    if (idx >= 0 && idx < (int)rp->attachments.size() && rp->attachments[idx].format != VK_FORMAT_UNDEFINED)
                        pend->fs_hints.rt_fmt[r] = (int)sm_format_code(rp->attachments[idx].format);
                }
            } else if (gci.pNext) {
                for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pNext); n; n = n->pNext) {
                    if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
                        const auto* prci = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(n);
                        for (uint32_t r = 0; r < prci->colorAttachmentCount && r < SM_MAX_MRT; ++r) {
                            if (prci->pColorAttachmentFormats && prci->pColorAttachmentFormats[r] != VK_FORMAT_UNDEFINED)
                                pend->fs_hints.rt_fmt[r] = (int)sm_format_code(prci->pColorAttachmentFormats[r]);
                        }
                    }
                }
            }
            std::lock_guard<std::mutex> lk(dev->mtx);
            for (uint32_t s = 0; s < sp->layout->app_dsls.size(); ++s) {
                auto it = dev->dsl_dyn_ubos.find(sp->layout->app_dsls[s]);
                if (it != dev->dsl_dyn_ubos.end()) {
                    for (auto du : it->second) { du.set = s; pend->pipe_dyn_ubos.push_back(du); }
                }
            }
        }
        sp->pending = std::move(pend);
        sp->gfx_compiled.store(false, std::memory_order_release);
        static const bool kEagerPipe = (getenv("SMRAST_EAGER_PIPE") != nullptr);
        if (kEagerPipe) sm_ensure_gfx_pipe_compiled(dev, sp);
        outs[i] = to_h<VkPipeline>(sp);
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL sm_DestroyPipeline(VkDevice d, VkPipeline p, const VkAllocationCallbacks*) {
    if (!p) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sp = from_h<SmPipeline>(p);
    if (sp->real_compute_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->real_compute_pipe, nullptr);
    if (sp->vs_comp_pipe && !sp->vs_pipe_cached) dev->fn.DestroyPipeline(dev->real_dev, sp->vs_comp_pipe, nullptr);
    if (sp->vs_quad_fuse_pipe && !sp->vs_quad_fuse_cached) dev->fn.DestroyPipeline(dev->real_dev, sp->vs_quad_fuse_pipe, nullptr);
    if (sp->tcs_comp_pipe)     dev->fn.DestroyPipeline(dev->real_dev, sp->tcs_comp_pipe, nullptr);
    if (sp->tes_comp_pipe)     dev->fn.DestroyPipeline(dev->real_dev, sp->tes_comp_pipe, nullptr);
    if (sp->gs_comp_pipe)      dev->fn.DestroyPipeline(dev->real_dev, sp->gs_comp_pipe, nullptr);
    if (sp->fs_comp_pipe)      dev->fn.DestroyPipeline(dev->real_dev, sp->fs_comp_pipe, nullptr);
    if (sp->fs_pers_pipe)      dev->fn.DestroyPipeline(dev->real_dev, sp->fs_pers_pipe, nullptr);
    if (sp->fs_quad_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_quad_pipe, nullptr);
    if (sp->fs_quad_inline_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_quad_inline_pipe, nullptr);
    if (sp->vsfs_quad_pipe && sp->vsfs_quad_pipe != reinterpret_cast<VkPipeline>((uintptr_t)1))
        dev->fn.DestroyPipeline(dev->real_dev, sp->vsfs_quad_pipe, nullptr);
    if (sp->fs_comp_mod)         dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_comp_mod, nullptr);
    if (sp->layout)            sm_release_pipeline_layout(dev, sp->layout);
    delete sp;
}

// =============================================================================
// Command Pools, Command Buffers, Sync, Barriers & GPU Compute Rasterization!
// =============================================================================
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateCommandPool(VkDevice d, const VkCommandPoolCreateInfo* ci, const VkAllocationCallbacks* a, VkCommandPool* p) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkCommandPoolCreateInfo m = *ci;
    m.queueFamilyIndex = dev->pd->backend_compute_qf;
    return dev->fn.CreateCommandPool(dev->real_dev, &m, a, p);
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyCommandPool(VkDevice d, VkCommandPool p, const VkAllocationCallbacks* a) {
    reinterpret_cast<SmDevice*>(d)->fn.DestroyCommandPool(reinterpret_cast<SmDevice*>(d)->real_dev, p, a);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_ResetCommandPool(VkDevice d, VkCommandPool p, VkCommandPoolResetFlags f) {
    return reinterpret_cast<SmDevice*>(d)->fn.ResetCommandPool(reinterpret_cast<SmDevice*>(d)->real_dev, p, f);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_AllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo* ai, VkCommandBuffer* outs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    bool is_sec = (ai->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    std::vector<VkCommandBuffer> rcbs(ai->commandBufferCount, VK_NULL_HANDLE);
    if (!is_sec) {
        VkResult r = dev->fn.AllocateCommandBuffers(dev->real_dev, ai, rcbs.data());
        if (r != VK_SUCCESS) return r;
    }
    for (uint32_t i = 0; i < ai->commandBufferCount; ++i) {
        auto* scb = new SmCommandBuffer();
        set_loader_magic_value(scb);
        scb->dev = dev;
        scb->real_cb = rcbs[i];
        scb->owner_real_pool = ai->commandPool;
        scb->is_secondary = is_sec;
        outs[i] = reinterpret_cast<VkCommandBuffer>(scb);
    }
    return VK_SUCCESS;
}
static void sm_release_cb_cluster_extras(SmCommandBuffer* scb) {
    if (!scb->extra_real_cbs.empty() && scb->owner_real_pool != VK_NULL_HANDLE) {
        scb->dev->fn.FreeCommandBuffers(scb->dev->real_dev, scb->owner_real_pool,
                                        (uint32_t)scb->extra_real_cbs.size(), scb->extra_real_cbs.data());
        scb->extra_real_cbs.clear();
    }
    scb->cluster_segs.clear();
    scb->dag_segs.clear();
    scb->dag_cur_pred_cnt = 0;
}
static VKAPI_ATTR void VKAPI_CALL sm_FreeCommandBuffers(VkDevice d, VkCommandPool p, uint32_t n, const VkCommandBuffer* cbs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    std::vector<VkCommandBuffer> rcbs;
    rcbs.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        auto* scb = reinterpret_cast<SmCommandBuffer*>(cbs[i]);
        sm_release_cb_cluster_extras(scb);
        if (scb->real_cb != VK_NULL_HANDLE) rcbs.push_back(scb->real_cb);
        delete scb;
    }
    if (!rcbs.empty()) dev->fn.FreeCommandBuffers(dev->real_dev, p, (uint32_t)rcbs.size(), rcbs.data());
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_release_cb_cluster_extras(scb);
    scb->one_time_submit = (bi != nullptr && (bi->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) != 0);
    scb->sec_cmds.clear();
    scb->in_render_pass = false;
    scb->in_dyn_rendering = false;
    scb->cur_subpass = 0;
    scb->cur_view_mask = 0;
    scb->cur_view_index = 0;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) { scb->dyn_col_imgs[i] = nullptr; scb->dyn_col_views[i] = nullptr; scb->dyn_res_imgs[i] = nullptr; }
    scb->dyn_col_count = 0;
    scb->dyn_dep_img = nullptr;
    scb->dyn_dep_view = nullptr;
    scb->cur_gfx_pipe = nullptr;
    scb->cur_comp_pipe = nullptr;
    scb->has_vp = false;
    scb->has_scissor = false;
    scb->cur_vp_count = 1;
    scb->cur_sc_count = 1;
    scb->has_dyn_cull = false;
    scb->has_dyn_front_face = false;
    scb->has_dyn_topo = false;
    scb->has_dyn_depth_test = false;
    scb->has_dyn_depth_write = false;
    scb->has_dyn_depth_op = false;
    scb->has_dyn_depth_bounds_en = false;
    scb->has_dyn_depth_bounds = false;
    scb->has_dyn_depth_bias = false;
    scb->has_dyn_depth_bias_en = false;
    scb->has_dyn_rast_discard = false;
    scb->has_dyn_prim_restart = false;
    scb->has_dyn_line_width = false;
    scb->has_dyn_line_stipple = false;
    scb->has_dyn_blend_const = false;
    scb->has_dyn_stencil_test = false;
    scb->active_occ_qp = nullptr;
    scb->active_occ_idx = 0;
    scb->active_xfb_qp = nullptr;
    scb->active_xfb_idx = 0;
    scb->cond_render_active = false;
    scb->cond_render_buf = nullptr;
    scb->cond_render_off = 0;
    scb->cond_render_inverted = false;
    scb->xfb_active = false;
    for (int b = 0; b < 4; ++b) { scb->xfb_bufs[b] = nullptr; scb->xfb_offs[b] = 0; scb->xfb_sizes[b] = 0; }
    for (int f = 0; f < 2; ++f) {
        scb->has_dyn_stencil_op[f] = false;
        scb->has_dyn_stencil_ref[f] = false;
        scb->has_dyn_stencil_cmask[f] = false;
        scb->has_dyn_stencil_wmask[f] = false;
    }
    scb->gfx_set_mask = 0;
    memset(scb->gfx_dyn_counts, 0, sizeof(scb->gfx_dyn_counts));
    memset(scb->has_dyn_vtx_stride, 0, sizeof(scb->has_dyn_vtx_stride));
    memset(scb->vtx_bufs, 0, sizeof(scb->vtx_bufs));
    memset(scb->vtx_offsets, 0, sizeof(scb->vtx_offsets));
    scb->idx_buf = nullptr;
    scb->idx_offset = 0;
    scb->push_size = 0;
    scb->comp_set_mask = 0;
    memset(scb->comp_dyn_counts, 0, sizeof(scb->comp_dyn_counts));
    scb->comp_push_size = 0;
    scb->comp_state_dirty = false;
    for (int s = 0; s < 16; ++s) {
        scb->gfx_push_descs[s].active = false; scb->gfx_push_descs[s].layout = VK_NULL_HANDLE;
        scb->gfx_push_descs[s].writes.clear(); scb->gfx_push_descs[s].bufs.clear();
        scb->gfx_push_descs[s].imgs.clear();   scb->gfx_push_descs[s].bvs.clear(); scb->gfx_push_descs[s].recs.clear();
        scb->comp_push_descs[s].active = false; scb->comp_push_descs[s].layout = VK_NULL_HANDLE;
        scb->comp_push_descs[s].writes.clear(); scb->comp_push_descs[s].bufs.clear();
        scb->comp_push_descs[s].imgs.clear();   scb->comp_push_descs[s].bvs.clear(); scb->comp_push_descs[s].recs.clear();
    }
    scb->batch.active = false;
    scb->batch.draws.clear();
    scb->rp_buckets.clear();
    scb->rp_pool_key = 0;
    scb->rp_pool_reorderable = false;
    scb->rp_pool_draws = 0;
    scb->blend_mats.clear();
    scb->blend_order.clear();
    scb->blend_pool_key = 0;
    scb->blend_accum_verts = 0;
    scb->blend_accum_tris = 0;
    scb->blend_any_ind = false;
    scb->light_batch.active = false;
    scb->light_batch.has_pending_mark = false;
    scb->light_batch.pairs.clear();
    scb->light_batch.accum_verts = 0;
    scb->light_batch.accum_tris = 0;
    scb->pending_syncs.clear();
    scb->mat_mru_gen = 0;
    scb->dyn_ubo_mru_gen = 0;
    scb->cb_comp_for_comp = true;
    scb->cb_comp_for_xfer = true;
    scb->cb_xfer_dirty    = true;
    scb->cur_rast_slot    = 0u;
    if (scb->is_secondary) return VK_SUCCESS;
    if (!scb->is_recording) {
        scb->is_recording = true;
        scb->dev->recording_cbs.fetch_add(1, std::memory_order_relaxed);
    }
    return scb->dev->fn.BeginCommandBuffer(scb->real_cb, bi);
}
static void sm_flush_draw_batch(SmCommandBuffer* scb, bool rotate_slot = true);
static void sm_flush_pending_syncs(SmCommandBuffer* scb, SmImage* only_img = nullptr);
static inline void sm_advance_rast_slot(SmCommandBuffer* scb) {
    if (!scb || scb->dev->rast.num_slots <= 1u) return;
    if (scb->batch.active || scb->light_batch.active || !scb->blend_mats.empty()) return;
    for (const auto& bk : scb->rp_buckets) if (bk.active) return;
    scb->cur_rast_slot = scb->dev->rast.slot_cursor.fetch_add(1, std::memory_order_relaxed) % scb->dev->rast.num_slots;
}
static void emit_compute_barrier(SmCommandBuffer* scb);
static inline void sm_cb_mark_comp(SmCommandBuffer* scb) {
    scb->cb_comp_for_comp = true;
    scb->cb_comp_for_xfer = true;
}
static inline void sm_cb_mark_xfer(SmCommandBuffer* scb) {
    scb->cb_xfer_dirty = true;
}
static inline void sm_ensure_slot_vis_ready(SmCommandBuffer* scb, uint32_t W, uint32_t H, uint32_t slot_idx) {
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(slot_idx);
    if (W > S.cur_w || H > S.cur_h || S.vis_buf == VK_NULL_HANDLE) {
        sm_ensure_vis_size(dev, W, H, slot_idx);
    }
    bool need_vis_init = false;
    if (!S.vis_inited) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        if (!S.vis_inited) {
            S.vis_inited = true;
            need_vis_init = true;
        }
    }
    if (need_vis_init) {
        dev->fn.CmdFillBuffer(scb->real_cb, S.vis_buf, 0, VK_WHOLE_SIZE, 0xFFFFFFFFu);
        dev->fn.CmdFillBuffer(scb->real_cb, S.tile_count_buf, 0, VK_WHOLE_SIZE, 0u);
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_EndCommandBuffer(VkCommandBuffer cb) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) return VK_SUCCESS;
    sm_flush_draw_batch(scb);
    sm_flush_pending_syncs(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    if (scb->is_recording) {
        scb->is_recording = false;
        scb->dev->recording_cbs.fetch_sub(1, std::memory_order_relaxed);
    }
    if (scb->has_gfx_rp) {
        scb->has_gfx_rp = false;
        scb->dev->recording_gfx_cbs.fetch_sub(1, std::memory_order_relaxed);
    }
    return scb->dev->fn.EndCommandBuffer(scb->real_cb);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_ResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags f) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_release_cb_cluster_extras(scb);
    scb->sec_cmds.clear();
    scb->light_batch.active = false;
    scb->light_batch.has_pending_mark = false;
    scb->light_batch.pairs.clear();
    scb->light_batch.accum_verts = 0;
    scb->light_batch.accum_tris = 0;
    scb->cur_rast_slot = 0u;
    if (scb->is_recording) {
        scb->is_recording = false;
        scb->dev->recording_cbs.fetch_sub(1, std::memory_order_relaxed);
    }
    if (scb->has_gfx_rp) {
        scb->has_gfx_rp = false;
        scb->dev->recording_gfx_cbs.fetch_sub(1, std::memory_order_relaxed);
    }
    if (scb->is_secondary) return VK_SUCCESS;
    return scb->dev->fn.ResetCommandBuffer(scb->real_cb, f);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateFence(VkDevice d, const VkFenceCreateInfo* ci, const VkAllocationCallbacks* a, VkFence* f) {
    return reinterpret_cast<SmDevice*>(d)->fn.CreateFence(reinterpret_cast<SmDevice*>(d)->real_dev, ci, a, f);
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyFence(VkDevice d, VkFence f, const VkAllocationCallbacks* a) {
    reinterpret_cast<SmDevice*>(d)->fn.DestroyFence(reinterpret_cast<SmDevice*>(d)->real_dev, f, a);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_ResetFences(VkDevice d, uint32_t n, const VkFence* f) {
    return reinterpret_cast<SmDevice*>(d)->fn.ResetFences(reinterpret_cast<SmDevice*>(d)->real_dev, n, f);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetFenceStatus(VkDevice d, VkFence f) {
    return reinterpret_cast<SmDevice*>(d)->fn.GetFenceStatus(reinterpret_cast<SmDevice*>(d)->real_dev, f);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_WaitForFences(VkDevice d, uint32_t n, const VkFence* f, VkBool32 all, uint64_t t) {
    SM_TRACE("WaitForFences(n=%u, timeout=%llu) enter", n, (unsigned long long)t);
    uint64_t t0 = g_sm_prof_en ? sm_prof_now_us() : 0;
    VkResult r = reinterpret_cast<SmDevice*>(d)->fn.WaitForFences(reinterpret_cast<SmDevice*>(d)->real_dev, n, f, all, t);
    if (g_sm_prof_en) g_sm_prof.wait_fences_us.fetch_add(sm_prof_now_us() - t0, std::memory_order_relaxed);
    SM_TRACE("WaitForFences -> %d", (int)r);
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSemaphore(VkDevice d, const VkSemaphoreCreateInfo* ci, const VkAllocationCallbacks* a, VkSemaphore* s) {
    return reinterpret_cast<SmDevice*>(d)->fn.CreateSemaphore(reinterpret_cast<SmDevice*>(d)->real_dev, ci, a, s);
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroySemaphore(VkDevice d, VkSemaphore s, const VkAllocationCallbacks* a) {
    reinterpret_cast<SmDevice*>(d)->fn.DestroySemaphore(reinterpret_cast<SmDevice*>(d)->real_dev, s, a);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetSemaphoreCounterValue(VkDevice d, VkSemaphore s, uint64_t* v) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.GetSemaphoreCounterValue) {
        fprintf(stderr, "[SmRast] ERROR: vkGetSemaphoreCounterValue unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return dev->fn.GetSemaphoreCounterValue(dev->real_dev, s, v);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo* wi, uint64_t t) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.WaitSemaphores) {
        fprintf(stderr, "[SmRast] ERROR: vkWaitSemaphores unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    SM_TRACE("WaitSemaphores(n=%u, val0=%llu, timeout=%llu) enter", wi ? wi->semaphoreCount : 0, (wi && wi->semaphoreCount && wi->pValues) ? (unsigned long long)wi->pValues[0] : 0ull, (unsigned long long)t);
    uint64_t t0 = g_sm_prof_en ? sm_prof_now_us() : 0;
    VkResult r = dev->fn.WaitSemaphores(dev->real_dev, wi, t);
    if (g_sm_prof_en) g_sm_prof.wait_sems_us.fetch_add(sm_prof_now_us() - t0, std::memory_order_relaxed);
    SM_TRACE("WaitSemaphores -> %d", (int)r);
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_SignalSemaphore(VkDevice d, const VkSemaphoreSignalInfo* si) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.SignalSemaphore) {
        fprintf(stderr, "[SmRast] ERROR: vkSignalSemaphore unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return dev->fn.SignalSemaphore(dev->real_dev, si);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateEvent(VkDevice d, const VkEventCreateInfo* ci, const VkAllocationCallbacks* a, VkEvent* e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.CreateEvent) {
        fprintf(stderr, "[SmRast] ERROR: vkCreateEvent unsupported by backend device!\n");
        if (e) *e = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return dev->fn.CreateEvent(dev->real_dev, ci, a, e);
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyEvent(VkDevice d, VkEvent e, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (dev->fn.DestroyEvent) dev->fn.DestroyEvent(dev->real_dev, e, a);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetEventStatus(VkDevice d, VkEvent e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.GetEventStatus) {
        fprintf(stderr, "[SmRast] ERROR: vkGetEventStatus unsupported by backend device!\n");
        return VK_ERROR_DEVICE_LOST;
    }
    return dev->fn.GetEventStatus(dev->real_dev, e);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_SetEvent(VkDevice d, VkEvent e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.SetEvent) {
        fprintf(stderr, "[SmRast] ERROR: vkSetEvent unsupported by backend device!\n");
        return VK_ERROR_DEVICE_LOST;
    }
    return dev->fn.SetEvent(dev->real_dev, e);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_ResetEvent(VkDevice d, VkEvent e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.ResetEvent) {
        fprintf(stderr, "[SmRast] ERROR: vkResetEvent unsupported by backend device!\n");
        return VK_ERROR_DEVICE_LOST;
    }
    return dev->fn.ResetEvent(dev->real_dev, e);
}
static void emit_compute_barrier(SmCommandBuffer* scb);
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateQueryPool(VkDevice d, const VkQueryPoolCreateInfo* ci, const VkAllocationCallbacks* a, VkQueryPool* qp) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.CreateQueryPool) {
        fprintf(stderr, "[SmRast] ERROR: vkCreateQueryPool unsupported by backend device!\n");
        if (qp) *qp = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkQueryPoolCreateInfo m = *ci;
    if (m.queryType != VK_QUERY_TYPE_TIMESTAMP) {
        m.queryType = VK_QUERY_TYPE_TIMESTAMP;
        m.pipelineStatistics = 0;
    }
    VkQueryPool rqp = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateQueryPool(dev->real_dev, &m, a, &rqp);
    if (r != VK_SUCCESS) return r;
    auto* sqp = new SmQueryPool();
    sqp->real_qp = rqp;
    sqp->orig_type = ci->queryType;
    sqp->query_count = ci->queryCount;
    if ((ci->queryType == VK_QUERY_TYPE_OCCLUSION || ci->queryType == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) && ci->queryCount > 0) {
        uint32_t stride_bytes = (ci->queryType == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) ? 8u : 4u;
        VkDeviceSize bsz = std::max<VkDeviceSize>(256, (VkDeviceSize)ci->queryCount * stride_bytes);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_SHARING_MODE_EXCLUSIVE};
        if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &sqp->occ_buf) == VK_SUCCESS) {
            VkMemoryRequirements mr{};
            dev->fn.GetBufferMemoryRequirements(dev->real_dev, sqp->occ_buf, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                sm_find_mem_type(dev->pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &sqp->occ_mem) == VK_SUCCESS) {
                dev->fn.BindBufferMemory(dev->real_dev, sqp->occ_buf, sqp->occ_mem, 0);
                void* p = nullptr;
                if (dev->fn.MapMemory(dev->real_dev, sqp->occ_mem, 0, bsz, 0, &p) == VK_SUCCESS && p) {
                    sqp->occ_ptr = reinterpret_cast<uint32_t*>(p);
                    memset(sqp->occ_ptr, 0, (size_t)bsz);
                }
            }
        }
    }
    *qp = to_h<VkQueryPool>(sqp);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyQueryPool(VkDevice d, VkQueryPool qp, const VkAllocationCallbacks* a) {
    if (!qp) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sqp = from_h<SmQueryPool>(qp);
    auto fn = (PFN_vkDestroyQueryPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkDestroyQueryPool");
    if (fn && sqp->real_qp) fn(dev->real_dev, sqp->real_qp, a);
    if (sqp->occ_buf) {
        sm_invalidate_ds_caches(dev);
        dev->fn.DestroyBuffer(dev->real_dev, sqp->occ_buf, nullptr);
    }
    if (sqp->occ_mem) dev->fn.FreeMemory(dev->real_dev, sqp->occ_mem, nullptr);
    delete sqp;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetQueryPoolResults(VkDevice d, VkQueryPool qp, uint32_t firstQuery, uint32_t count, size_t sz, void* data, VkDeviceSize stride, VkQueryResultFlags fl) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sqp = qp ? from_h<SmQueryPool>(qp) : nullptr;
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_TIMESTAMP && sqp->real_qp) {
        auto fn = (PFN_vkGetQueryPoolResults)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetQueryPoolResults");
        if (fn) return fn(dev->real_dev, sqp->real_qp, firstQuery, count, sz, data, stride, fl);
    }
    if (!data || sz == 0) return VK_SUCCESS;
    memset(data, 0, sz);
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT && sqp->occ_ptr) {
        if (fl & VK_QUERY_RESULT_WAIT_BIT) dev->fn.DeviceWaitIdle(dev->real_dev);
        bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
        bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        size_t elem = is64 ? 8 : 4;
        size_t st = stride ? (size_t)stride : (with_avail ? elem * 3 : elem * 2);
        uint8_t* dst = reinterpret_cast<uint8_t*>(data);
        for (uint32_t i = 0; i < count; ++i) {
            size_t off = (size_t)i * st;
            uint32_t qidx = firstQuery + i;
            uint64_t v0 = (qidx < sqp->query_count) ? (uint64_t)sqp->occ_ptr[qidx * 2u + 0u] : 0ULL;
            uint64_t v1 = (qidx < sqp->query_count) ? (uint64_t)sqp->occ_ptr[qidx * 2u + 1u] : 0ULL;
            if (off + elem * 2 <= sz) {
                if (is64) { memcpy(dst + off, &v0, 8); memcpy(dst + off + 8, &v1, 8); }
                else      { uint32_t a = (uint32_t)v0, b = (uint32_t)v1; memcpy(dst + off, &a, 4); memcpy(dst + off + 4, &b, 4); }
            }
            if (with_avail && off + elem * 3 <= sz) {
                if (is64) { uint64_t av = 1; memcpy(dst + off + 16, &av, 8); }
                else      { uint32_t av = 1; memcpy(dst + off + 8, &av, 4); }
            }
        }
        return VK_SUCCESS;
    }
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_OCCLUSION && sqp->occ_ptr) {
        if (fl & VK_QUERY_RESULT_WAIT_BIT) dev->fn.DeviceWaitIdle(dev->real_dev);
        bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
        bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        size_t elem = is64 ? 8 : 4;
        size_t st = stride ? (size_t)stride : (with_avail ? elem * 2 : elem);
        uint8_t* dst = reinterpret_cast<uint8_t*>(data);
        for (uint32_t i = 0; i < count; ++i) {
            size_t off = (size_t)i * st;
            uint32_t qidx = firstQuery + i;
            uint64_t v = (qidx < sqp->query_count) ? (uint64_t)sqp->occ_ptr[qidx] : 0ULL;
            if (off + elem <= sz) {
                if (is64) { memcpy(dst + off, &v, 8); }
                else      { uint32_t v32 = (uint32_t)v; memcpy(dst + off, &v32, 4); }
            }
            if (with_avail && off + elem * 2 <= sz) {
                if (is64) { uint64_t av = 1; memcpy(dst + off + 8, &av, 8); }
                else      { uint32_t av = 1; memcpy(dst + off + 4, &av, 4); }
            }
        }
        return VK_SUCCESS;
    }
    static std::atomic<uint64_t> g_ts{1000000};
    bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
    bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    size_t elem = is64 ? 8 : 4;
    size_t st = stride ? (size_t)stride : (with_avail ? elem * 2 : elem);
    uint8_t* dst = reinterpret_cast<uint8_t*>(data);
    for (uint32_t i = 0; i < count; ++i) {
        size_t off = (size_t)i * st;
        uint64_t v = (sqp && sqp->orig_type == VK_QUERY_TYPE_TIMESTAMP) ? g_ts.fetch_add(1000) : 0ULL;
        if (off + elem <= sz) {
            if (is64) { memcpy(dst + off, &v, 8); }
            else      { uint32_t val = (uint32_t)v; memcpy(dst + off, &val, 4); }
        }
        if (with_avail && off + elem * 2 <= sz) {
            if (is64) { uint64_t av = 1; memcpy(dst + off + 8, &av, 8); }
            else      { uint32_t av = 1; memcpy(dst + off + 4, &av, 4); }
        }
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_ResetQueryPool(VkDevice d, VkQueryPool qp, uint32_t f, uint32_t c) {
    if (!qp) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->occ_ptr && f < sqp->query_count) {
        uint32_t n = std::min(c, sqp->query_count - f);
        uint32_t words = (sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) ? 2u : 1u;
        memset(sqp->occ_ptr + f * words, 0, (size_t)n * words * 4u);
    }
    auto fn = (PFN_vkResetQueryPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkResetQueryPool");
    if (fn && sqp->real_qp) fn(dev->real_dev, sqp->real_qp, f, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateBufferView(VkDevice d, const VkBufferViewCreateInfo* ci, const VkAllocationCallbacks* a, VkBufferView* bv) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.CreateBufferView) {
        fprintf(stderr, "[SmRast] ERROR: vkCreateBufferView unsupported by backend device!\n");
        if (bv) *bv = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    auto* sb = from_h<SmBuffer>(ci->buffer);
    VkBufferViewCreateInfo m = *ci;
    m.buffer = sb->real_buf;
    VkResult r = dev->fn.CreateBufferView(dev->real_dev, &m, a, bv);
    if (r == VK_SUCCESS && bv && *bv != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->buf_view_map[*bv] = sb;
        dev->buf_view_kind[*bv] = sm_format_tbuf_kind(ci->format);
        dev->live_bview_id[*bv] = dev->next_res_id.fetch_add(1, std::memory_order_relaxed);
        sb->live_bviews.push_back(*bv);
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyBufferView(VkDevice d, VkBufferView bv, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (bv != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto bit = dev->buf_view_map.find(bv);
        if (bit != dev->buf_view_map.end()) {
            SmBuffer* sb = bit->second;
            if (sb && !sb->live_bviews.empty()) {
                auto& v = sb->live_bviews;
                v.erase(std::remove(v.begin(), v.end(), bv), v.end());
            }
            dev->buf_view_map.erase(bit);
        }
        dev->buf_view_kind.erase(bv);
        dev->live_bview_id.erase(bv);
        // v2.0 O(1) invalidation: ZERO O(N) scan of ds_res_bindings (eliminates 6.2ms/frame dxvk-queue GPU blackout!)
        if (dev->rast.has_bindless_tbuf) {
            bool was_reg = false;
            for (int k = 0; k < 3; ++k) {
                if (dev->rast.bl_tbuf_map[k].erase(bv) > 0) was_reg = true;
            }
            if (was_reg) {
                dev->ds_res_gen.fetch_add(1, std::memory_order_release);
            }
        }
    }
    if (dev->fn.DestroyBufferView) {
        dev->fn.DestroyBufferView(dev->real_dev, bv, a);
    } else {
        auto fn = (PFN_vkDestroyBufferView)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkDestroyBufferView");
        if (fn) fn(dev->real_dev, bv, a);
    }
}
static VKAPI_ATTR VkDeviceAddress VKAPI_CALL sm_GetBufferDeviceAddress(VkDevice d, const VkBufferDeviceAddressInfo* info) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(info->buffer);
    sb->app_bda_queried.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        bool affects_ib = ((sb->app_usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) != 0);
        if (sb->bound_mem != VK_NULL_HANDLE && sb->size > 0) {
            const VkDeviceSize s0 = sb->bound_off, e0 = sb->bound_off + sb->size;
            dev->bda_queried_ranges.push_back({sb->bound_mem, s0, e0});
            for (SmBuffer* ib : dev->idx_cache_bufs) {
                if (!ib) continue;
                if (ib == sb || (ib->bound_mem == sb->bound_mem && ib->bound_off < e0 && s0 < ib->bound_off + ib->size)) {
                    ib->app_bda_queried.store(true, std::memory_order_release);
                    affects_ib = true;
                }
            }
        }
        if (affects_ib) dev->idx_cache_any_bda_queried.store(true, std::memory_order_release);
    }
    VkBufferDeviceAddressInfo m = *info;
    m.buffer = sb->real_buf;
    if (dev->fn.GetBufferDeviceAddress) return dev->fn.GetBufferDeviceAddress(dev->real_dev, &m);
    auto fn = (PFN_vkGetBufferDeviceAddress)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetBufferDeviceAddress");
    return fn ? fn(dev->real_dev, &m) : 0;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDescriptorUpdateTemplate(VkDevice, const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks*, VkDescriptorUpdateTemplate* out) {
    auto* t = new SmDescriptorUpdateTemplate();
    if (ci) {
        t->bind_point = ci->pipelineBindPoint;
        if (ci->descriptorUpdateEntryCount > 0 && ci->pDescriptorUpdateEntries) {
            t->entries.assign(ci->pDescriptorUpdateEntries, ci->pDescriptorUpdateEntries + ci->descriptorUpdateEntryCount);
        }
    }
    *out = to_h<VkDescriptorUpdateTemplate>(t);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyDescriptorUpdateTemplate(VkDevice, VkDescriptorUpdateTemplate t, const VkAllocationCallbacks*) {
    if (t) delete from_h<SmDescriptorUpdateTemplate>(t);
}
static VKAPI_ATTR void VKAPI_CALL sm_UpdateDescriptorSetWithTemplate(VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tmpl, const void* data) {
    if (!tmpl || !data) return;
    auto* t = from_h<SmDescriptorUpdateTemplate>(tmpl);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(data);
    const size_t ne = t->entries.size();
    bool fast_ok = (ne <= 32u);
    for (size_t i = 0; fast_ok && i < ne; ++i) {
        if (t->entries[i].descriptorCount > 1u) fast_ok = false;
    }
    if (fast_ok) {
        VkWriteDescriptorSet writes[32];
        VkDescriptorBufferInfo bufs[32];
        VkDescriptorImageInfo  imgs[32];
        VkBufferView           bvs[32];
        uint32_t nw = 0;
        for (size_t i = 0; i < ne; ++i) {
            const auto& e = t->entries[i];
            if (e.descriptorCount == 0) continue;
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = ds; w.dstBinding = e.dstBinding; w.dstArrayElement = e.dstArrayElement;
            w.descriptorCount = 1u; w.descriptorType = e.descriptorType;
            switch (e.descriptorType) {
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
                    bufs[nw] = *reinterpret_cast<const VkDescriptorBufferInfo*>(base + e.offset);
                    w.pBufferInfo = &bufs[nw]; writes[nw++] = w; break;
                case VK_DESCRIPTOR_TYPE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
                case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                    imgs[nw] = *reinterpret_cast<const VkDescriptorImageInfo*>(base + e.offset);
                    w.pImageInfo = &imgs[nw]; writes[nw++] = w; break;
                case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                    bvs[nw] = *reinterpret_cast<const VkBufferView*>(base + e.offset);
                    w.pTexelBufferView = &bvs[nw]; writes[nw++] = w; break;
                default: break;
            }
        }
        if (nw > 0) sm_UpdateDescriptorSets(d, nw, writes, 0, nullptr);
        return;
    }

    std::vector<VkWriteDescriptorSet> writes;
    std::vector<std::vector<VkDescriptorBufferInfo>> bufs(ne);
    std::vector<std::vector<VkDescriptorImageInfo>>  imgs(ne);
    std::vector<std::vector<VkBufferView>>           bvs(ne);
    writes.reserve(ne);
    for (size_t i = 0; i < ne; ++i) {
        const auto& e = t->entries[i];
        if (e.descriptorCount == 0) continue;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds;
        w.dstBinding = e.dstBinding;
        w.dstArrayElement = e.dstArrayElement;
        w.descriptorCount = e.descriptorCount;
        w.descriptorType = e.descriptorType;
        switch (e.descriptorType) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
                bufs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k) {
                    const auto* src = reinterpret_cast<const VkDescriptorBufferInfo*>(base + e.offset + k * e.stride);
                    bufs[i][k] = *src;
                }
                w.pBufferInfo = bufs[i].data();
                writes.push_back(w);
                break;
            }
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
                imgs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k) {
                    const auto* src = reinterpret_cast<const VkDescriptorImageInfo*>(base + e.offset + k * e.stride);
                    imgs[i][k] = *src;
                }
                w.pImageInfo = imgs[i].data();
                writes.push_back(w);
                break;
            }
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
                bvs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k) {
                    const auto* src = reinterpret_cast<const VkBufferView*>(base + e.offset + k * e.stride);
                    bvs[i][k] = *src;
                }
                w.pTexelBufferView = bvs[i].data();
                writes.push_back(w);
                break;
            }
            default: break;
        }
    }
    if (!writes.empty()) sm_UpdateDescriptorSets(d, (uint32_t)writes.size(), writes.data(), 0, nullptr);
}
static VkPipelineStageFlagBits sanitize_ts_stage(VkPipelineStageFlagBits s) {
    if (s == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) return VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (s == VK_PIPELINE_STAGE_TRANSFER_BIT) return VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (s == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) return VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    return VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
}
static VkPipelineStageFlags2 sanitize_ts_stage2(VkPipelineStageFlags2 s) {
    if (s == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT || s == VK_PIPELINE_STAGE_2_NONE) return VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    if (s & (VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT))
        return VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    if (s & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    return VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdResetQueryPool(VkCommandBuffer cb, VkQueryPool qp, uint32_t firstQuery, uint32_t queryCount) {
    if (!qp || queryCount == 0) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sqp = from_h<SmQueryPool>(qp);
    if ((sqp->orig_type == VK_QUERY_TYPE_OCCLUSION || sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) && sqp->occ_buf && firstQuery < sqp->query_count) {
        sm_flush_draw_batch(scb);
        uint32_t n = std::min(queryCount, sqp->query_count - firstQuery);
        uint32_t bpe = (sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) ? 8u : 4u;
        scb->dev->fn.CmdFillBuffer(scb->real_cb, sqp->occ_buf, (VkDeviceSize)firstQuery * bpe, (VkDeviceSize)n * bpe, 0u);
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }
    if (!sqp->real_qp) return;
    auto fn = (PFN_vkCmdResetQueryPool)scb->dev->pd->inst->fn.GetDeviceProcAddr(scb->dev->real_dev, "vkCmdResetQueryPool");
    if (fn) fn(scb->real_cb, sqp->real_qp, firstQuery, queryCount);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBeginQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, VkQueryControlFlags flags) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BEGIN_Q; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = query; c.u[1] = flags;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!qp) return;
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_occ_qp = sqp;
        scb->active_occ_idx = query;
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdEndQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t query) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::END_Q; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = query;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!qp) return;
    auto* sqp = from_h<SmQueryPool>(qp);
    if (scb->active_occ_qp == sqp) {
        sm_flush_draw_batch(scb);
        scb->active_occ_qp = nullptr;
        scb->active_occ_idx = 0;
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits stage, VkQueryPool qp, uint32_t query) {
    if (!qp) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sqp = from_h<SmQueryPool>(qp);
    if (!sqp->real_qp) return;
    auto fn = (PFN_vkCmdWriteTimestamp)scb->dev->pd->inst->fn.GetDeviceProcAddr(scb->dev->real_dev, "vkCmdWriteTimestamp");
    if (fn) fn(scb->real_cb, sanitize_ts_stage(stage), sqp->real_qp, query);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdWriteTimestamp2(VkCommandBuffer cb, VkPipelineStageFlags2 stage, VkQueryPool qp, uint32_t query) {
    if (!qp) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sqp = from_h<SmQueryPool>(qp);
    if (!sqp->real_qp) return;
    auto fn2 = (PFN_vkCmdWriteTimestamp2)scb->dev->pd->inst->fn.GetDeviceProcAddr(scb->dev->real_dev, "vkCmdWriteTimestamp2");
    if (!fn2) fn2 = (PFN_vkCmdWriteTimestamp2)scb->dev->pd->inst->fn.GetDeviceProcAddr(scb->dev->real_dev, "vkCmdWriteTimestamp2KHR");
    if (fn2) {
        fn2(scb->real_cb, sanitize_ts_stage2(stage), sqp->real_qp, query);
    } else {
        auto fn = (PFN_vkCmdWriteTimestamp)scb->dev->pd->inst->fn.GetDeviceProcAddr(scb->dev->real_dev, "vkCmdWriteTimestamp");
        if (fn) fn(scb->real_cb, sanitize_ts_stage((VkPipelineStageFlagBits)(stage & 0xFFFFFFFFu)), sqp->real_qp, query);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyQueryPoolResults(
        VkCommandBuffer cb, VkQueryPool qp, uint32_t firstQuery, uint32_t queryCount,
        VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize stride, VkQueryResultFlags flags) {
    if (!qp || !dstBuffer || queryCount == 0) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sqp = from_h<SmQueryPool>(qp);
    auto* dst = from_h<SmBuffer>(dstBuffer);
    if (!dst || !dst->real_buf) return;
    sm_bump_idx_cache_gen(scb->dev, dst);
    if (sqp->orig_type == VK_QUERY_TYPE_TIMESTAMP && sqp->real_qp) {
        auto fn = (PFN_vkCmdCopyQueryPoolResults)scb->dev->pd->inst->fn.GetDeviceProcAddr(scb->dev->real_dev, "vkCmdCopyQueryPoolResults");
        if (fn) {
            fn(scb->real_cb, sqp->real_qp, firstQuery, queryCount, dst->real_buf, dstOffset, stride, flags);
            return;
        }
    }
    bool is64 = (flags & VK_QUERY_RESULT_64_BIT) != 0;
    bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    VkDeviceSize elem = is64 ? 8 : 4;
    VkDeviceSize st = stride ? stride : (with_avail ? elem * 2 : elem);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION && sqp->occ_buf && firstQuery < sqp->query_count) {
        sm_flush_draw_batch(scb);
        emit_compute_barrier(scb);
        uint32_t n = std::min(queryCount, sqp->query_count - firstQuery);
        if (!is64 && !with_avail && st == 4u) {
            VkBufferCopy bc{(VkDeviceSize)firstQuery * 4u, dstOffset, (VkDeviceSize)n * 4u};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, sqp->occ_buf, dst->real_buf, 1, &bc);
            sm_cb_mark_xfer(scb);
        } else {
            VkDeviceSize total = (VkDeviceSize)n * st;
            if ((dstOffset % 4) == 0 && total >= 4) {
                scb->dev->fn.CmdFillBuffer(scb->real_cb, dst->real_buf, dstOffset, (total + 3) & ~3ULL, 0u);
                sm_cb_mark_xfer(scb);
            }
            emit_compute_barrier(scb);
            std::vector<VkBufferCopy> bcs(n);
            for (uint32_t i = 0; i < n; ++i)
                bcs[i] = {(VkDeviceSize)(firstQuery + i) * 4u, dstOffset + (VkDeviceSize)i * st, 4u};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, sqp->occ_buf, dst->real_buf, n, bcs.data());
            if (with_avail) {
                uint64_t one64 = 1ULL; uint32_t one32 = 1u;
                for (uint32_t i = 0; i < n; ++i)
                    scb->dev->fn.CmdUpdateBuffer(scb->real_cb, dst->real_buf, dstOffset + (VkDeviceSize)i * st + elem, elem, is64 ? (const void*)&one64 : (const void*)&one32);
            }
            sm_cb_mark_xfer(scb);
        }
        emit_compute_barrier(scb);
        return;
    }
    VkDeviceSize total = (VkDeviceSize)queryCount * st;
    if (total > 0 && total <= 65536 && (dstOffset % 4) == 0 && (total % 4) == 0) {
        std::vector<uint8_t> tmp((size_t)total, 0);
        for (uint32_t i = 0; i < queryCount; ++i) {
            size_t off = (size_t)i * (size_t)st;
            if (with_avail && off + elem * 2 <= tmp.size()) {
                if (is64) { uint64_t av = 1; memcpy(tmp.data() + off + 8, &av, 8); }
                else      { uint32_t av = 1; memcpy(tmp.data() + off + 4, &av, 4); }
            }
        }
        scb->dev->fn.CmdUpdateBuffer(scb->real_cb, dst->real_buf, dstOffset, total, tmp.data());
        sm_cb_mark_xfer(scb);
    } else if (total >= 4 && (dstOffset % 4) == 0) {
        scb->dev->fn.CmdFillBuffer(scb->real_cb, dst->real_buf, dstOffset, (total + 3) & ~3ULL, 0u);
        sm_cb_mark_xfer(scb);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBuffer(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImage(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageCopy*);
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBufferToImage(VkCommandBuffer, VkBuffer, VkImage, VkImageLayout, uint32_t, const VkBufferImageCopy*);
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImageToBuffer(VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t, const VkBufferImageCopy*);
static VKAPI_ATTR void VKAPI_CALL sm_CmdBlitImage(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageBlit*, VkFilter);
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBuffer2(VkCommandBuffer cb, const VkCopyBufferInfo2* ci) {
    std::vector<VkBufferCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i) r[i] = {ci->pRegions[i].srcOffset, ci->pRegions[i].dstOffset, ci->pRegions[i].size};
    sm_CmdCopyBuffer(cb, ci->srcBuffer, ci->dstBuffer, ci->regionCount, r.data());
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImage2(VkCommandBuffer cb, const VkCopyImageInfo2* ci) {
    std::vector<VkImageCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].srcSubresource, ci->pRegions[i].srcOffset, ci->pRegions[i].dstSubresource, ci->pRegions[i].dstOffset, ci->pRegions[i].extent};
    sm_CmdCopyImage(cb, ci->srcImage, ci->srcImageLayout, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data());
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBufferToImage2(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* ci) {
    std::vector<VkBufferImageCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].bufferOffset, ci->pRegions[i].bufferRowLength, ci->pRegions[i].bufferImageHeight,
                ci->pRegions[i].imageSubresource, ci->pRegions[i].imageOffset, ci->pRegions[i].imageExtent};
    sm_CmdCopyBufferToImage(cb, ci->srcBuffer, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data());
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImageToBuffer2(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* ci) {
    std::vector<VkBufferImageCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].bufferOffset, ci->pRegions[i].bufferRowLength, ci->pRegions[i].bufferImageHeight,
                ci->pRegions[i].imageSubresource, ci->pRegions[i].imageOffset, ci->pRegions[i].imageExtent};
    sm_CmdCopyImageToBuffer(cb, ci->srcImage, ci->srcImageLayout, ci->dstBuffer, ci->regionCount, r.data());
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBlitImage2(VkCommandBuffer cb, const VkBlitImageInfo2* ci) {
    std::vector<VkImageBlit> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i) {
        r[i].srcSubresource = ci->pRegions[i].srcSubresource;
        r[i].srcOffsets[0] = ci->pRegions[i].srcOffsets[0]; r[i].srcOffsets[1] = ci->pRegions[i].srcOffsets[1];
        r[i].dstSubresource = ci->pRegions[i].dstSubresource;
        r[i].dstOffsets[0] = ci->pRegions[i].dstOffsets[0]; r[i].dstOffsets[1] = ci->pRegions[i].dstOffsets[1];
    }
    sm_CmdBlitImage(cb, ci->srcImage, ci->srcImageLayout, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data(), ci->filter);
}
static void sm_begin_pass_clear_mrt(SmCommandBuffer* scb, SmImage* col_imgs[SM_MAX_MRT], SmImage* dep_img,
                                    uint32_t W, uint32_t H, uint32_t clear_mask,
                                    const uint32_t clear_words[SM_MAX_MRT][4], float clear_depth, uint32_t clear_stencil = 0u,
                                    const uint32_t clear_rect[4] = nullptr);
static void sm_sync_attach_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip = 0, uint32_t layer = 0);
static void pack_clear_words(const VkClearColorValue& cv, VkFormat fmt, uint32_t out[4]);

static void sm_execute_draw_core(SmCommandBuffer* scb, uint32_t vert_or_idx_count, uint32_t instance_count,
                                 uint32_t first_vert_or_idx, int32_t vertex_offset, uint32_t first_instance,
                                 bool indexed, SmBuffer* indirect_buf, VkDeviceSize indirect_offset,
                                 SmBuffer* count_buf = nullptr, VkDeviceSize count_offset = 0, uint32_t draw_idx = 0);

static VKAPI_ATTR void VKAPI_CALL sm_CmdResolveImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageResolve* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* si = from_h<SmImage>(s);
    auto* di = from_h<SmImage>(d);
    if (!si || !di) return;
    if (si->attach_buf) {
        sm_ensure_image_attach_buf(scb->dev, di);
        uint32_t si_st = si->linear_aliased ? si->row_stride_px : si->extent.width;
        uint32_t di_st = di->linear_aliased ? di->row_stride_px : di->extent.width;
        uint32_t bpp = si->is_depth ? 4u : sm_format_bpp(si->format);
        VkDeviceSize sz = si->linear_aliased ? (si->row_pitch_bytes * si->extent.height)
                                             : ((VkDeviceSize)std::min(si->extent.width, di->extent.width) * std::min(si->extent.height, di->extent.height) * bpp);
        if (sz > 0 && si_st == di_st && si->format == di->format && si->extent.width == di->extent.width && si->extent.height == di->extent.height) {
            emit_compute_barrier(scb);
            VkBufferCopy bc{0, 0, sz};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, di->attach_buf, 1, &bc);
            sm_cb_mark_xfer(scb);
            sm_sync_attach_to_image(scb, di, dl);
            return;
        }
    }
    if (si->real_img && di->real_img && n > 0 && r) {
        VkImageCopy ic{r[0].srcSubresource, r[0].srcOffset, r[0].dstSubresource, r[0].dstOffset, r[0].extent};
        scb->dev->fn.CmdCopyImage(scb->real_cb, si->real_img, sanitize_layout(sl), di->real_img, sanitize_layout(dl), 1, &ic);
        sm_cb_mark_xfer(scb);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdResolveImage2(VkCommandBuffer cb, const VkResolveImageInfo2* ci) {
    if (!ci || ci->regionCount == 0) return;
    std::vector<VkImageResolve> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].srcSubresource, ci->pRegions[i].srcOffset, ci->pRegions[i].dstSubresource, ci->pRegions[i].dstOffset, ci->pRegions[i].extent};
    sm_CmdResolveImage(cb, ci->srcImage, ci->srcImageLayout, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data());
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdClearAttachments(VkCommandBuffer cb, uint32_t attachmentCount, const VkClearAttachment* pAttachments, uint32_t rectCount, const VkClearRect* pRects) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!pAttachments || attachmentCount == 0 || !pRects || rectCount == 0) return;
    if (scb->is_secondary) {
        SmSecCmd c{};
        c.type = SmSecCmd::CLEAR_ATT;
        c.u[0] = attachmentCount;
        c.u[1] = rectCount;
        size_t a_bytes = attachmentCount * sizeof(VkClearAttachment);
        size_t r_bytes = rectCount * sizeof(VkClearRect);
        c.blob.resize(a_bytes + r_bytes);
        memcpy(c.blob.data(), pAttachments, a_bytes);
        memcpy(c.blob.data() + a_bytes, pRects, r_bytes);
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_draw_batch(scb);
    SmImage* col_imgs[SM_MAX_MRT] = {nullptr};
    SmImage* dep_img = nullptr;
    uint32_t W = 0, H = 0;
    if (scb->in_dyn_rendering) {
        for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) col_imgs[i] = scb->dyn_col_imgs[i];
        dep_img = scb->dyn_dep_img; W = scb->dyn_w; H = scb->dyn_h;
    } else if (scb->cur_rp && scb->cur_fb) {
        W = scb->cur_fb->width; H = scb->cur_fb->height;
        const SmSubpassDesc* spd = (scb->cur_subpass < scb->cur_rp->subpasses.size()) ? &scb->cur_rp->subpasses[scb->cur_subpass] : nullptr;
        uint32_t nc = spd ? spd->color_attach_count : scb->cur_rp->color_attach_count;
        for (uint32_t i = 0; i < nc && i < SM_MAX_MRT; ++i) {
            int idx = spd ? spd->color_attach_idxs[i] : scb->cur_rp->color_attach_idxs[i];
            if (idx >= 0 && idx < (int)scb->cur_fb->attachments.size()) col_imgs[i] = scb->cur_fb->attachments[idx]->image;
        }
        int didx = spd ? spd->depth_attach_idx : scb->cur_rp->depth_attach_idx;
        if (didx >= 0 && didx < (int)scb->cur_fb->attachments.size())
            dep_img = scb->cur_fb->attachments[didx]->image;
    } else return;
    if (W == 0 || H == 0) return;

    uint32_t clear_mask = 0;
    uint32_t clear_words[SM_MAX_MRT][4] = {{0}};
    float clear_depth = 1.0f;
    uint32_t clear_stencil = 0u;
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        const auto& a = pAttachments[i];
        if ((a.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) && a.colorAttachment < SM_MAX_MRT && col_imgs[a.colorAttachment]) {
            clear_mask |= (1u << a.colorAttachment);
            pack_clear_words(a.clearValue.color, col_imgs[a.colorAttachment]->format, clear_words[a.colorAttachment]);
        }
        if ((a.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) && dep_img) {
            clear_mask |= 256u;
            clear_depth = a.clearValue.depthStencil.depth;
        }
        if ((a.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) && dep_img && dep_img->has_stencil) {
            clear_mask |= 1024u;
            clear_stencil = a.clearValue.depthStencil.stencil & 0xFFu;
        }
    }
    if (!clear_mask) return;
    if (rectCount == 0 || !pRects) {
        sm_begin_pass_clear_mrt(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, nullptr);
        return;
    }
    for (uint32_t r = 0; r < rectCount; ++r) {
        int32_t x0 = std::max(0, pRects[r].rect.offset.x);
        int32_t y0 = std::max(0, pRects[r].rect.offset.y);
        int32_t x1 = std::min((int32_t)W, pRects[r].rect.offset.x + (int32_t)pRects[r].rect.extent.width);
        int32_t y1 = std::min((int32_t)H, pRects[r].rect.offset.y + (int32_t)pRects[r].rect.extent.height);
        if (x1 <= x0 || y1 <= y0) continue;
        uint32_t crect[4] = {(uint32_t)x0, (uint32_t)y0, (uint32_t)x1, (uint32_t)y1};
        bool full = (x0 == 0 && y0 == 0 && x1 == (int32_t)W && y1 == (int32_t)H);
        sm_begin_pass_clear_mrt(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, full ? nullptr : crect);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirect(VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t);
static VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexedIndirect(VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t);
static VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirectCount(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkBuffer countBuf, VkDeviceSize countOff, uint32_t maxDrawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sb = from_h<SmBuffer>(buf);
    auto* ctb = from_h<SmBuffer>(countBuf);
    uint32_t st = stride ? stride : sizeof(VkDrawIndirectCommand);
    uint32_t n = std::min(maxDrawCount, 2048u);
    for (uint32_t i = 0; i < n; ++i)
        sm_execute_draw_core(scb, 0, 1, 0, 0, 0, false, sb, off + (VkDeviceSize)i * st, ctb, countOff, i);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexedIndirectCount(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkBuffer countBuf, VkDeviceSize countOff, uint32_t maxDrawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sb = from_h<SmBuffer>(buf);
    auto* ctb = from_h<SmBuffer>(countBuf);
    uint32_t st = stride ? stride : sizeof(VkDrawIndexedIndirectCommand);
    uint32_t n = std::min(maxDrawCount, 2048u);
    for (uint32_t i = 0; i < n; ++i)
        sm_execute_draw_core(scb, 0, 1, 0, 0, 0, true, sb, off + (VkDeviceSize)i * st, ctb, countOff, i);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdPipelineBarrier(
        VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags,
        uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*,
        uint32_t, const VkImageMemoryBarrier*);
static VKAPI_ATTR void VKAPI_CALL sm_CmdPipelineBarrier2(VkCommandBuffer, const VkDependencyInfo*);
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetEvent(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags stage) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    sm_flush_pending_syncs(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    auto* dev = scb->dev;
    auto fn = (PFN_vkCmdSetEvent)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkCmdSetEvent");
    if (fn) fn(scb->real_cb, ev, sanitize_stage_mask(stage));
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdResetEvent(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags stage) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* dev = scb->dev;
    auto fn = (PFN_vkCmdResetEvent)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkCmdResetEvent");
    if (fn) fn(scb->real_cb, ev, sanitize_stage_mask(stage));
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdWaitEvents(
        VkCommandBuffer cb, uint32_t, const VkEvent*, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
        uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
        uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    if (mbc > 0 || bbc > 0 || ibc > 0) {
        sm_CmdPipelineBarrier(cb, srcS, dstS, 0, mbc, mbs, bbc, bbs, ibc, ibs);
    } else {
        sm_flush_pending_syncs(scb);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
        scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetEvent2(VkCommandBuffer cb, VkEvent ev, const VkDependencyInfo* di) {
    if (di) sm_CmdPipelineBarrier2(cb, di);
    sm_CmdSetEvent(cb, ev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdResetEvent2(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags2) {
    sm_CmdResetEvent(cb, ev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdWaitEvents2(VkCommandBuffer cb, uint32_t eventCount, const VkEvent*, const VkDependencyInfo* pDependencyInfos) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    if (pDependencyInfos && eventCount > 0) {
        for (uint32_t i = 0; i < eventCount; ++i)
            sm_CmdPipelineBarrier2(cb, &pDependencyInfos[i]);
    } else {
        sm_flush_pending_syncs(scb);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
        scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBeginQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, VkQueryControlFlags flags, uint32_t) {
    if (!qp) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION) {
        sm_CmdBeginQuery(cb, qp, query, flags);
    } else if (sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_xfb_qp = sqp;
        scb->active_xfb_idx = query;
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdEndQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, uint32_t) {
    if (!qp) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION) {
        sm_CmdEndQuery(cb, qp, query);
    } else if (sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
        sm_flush_draw_batch(scb);
        if (scb->active_xfb_qp == sqp && scb->active_xfb_idx == query) scb->active_xfb_qp = nullptr;
    }
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_MergePipelineCaches(VkDevice, VkPipelineCache, uint32_t, const VkPipelineCache*) { return VK_SUCCESS; }
static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceMemoryCommitment(VkDevice, VkDeviceMemory, VkDeviceSize* pBytes) { if (pBytes) *pBytes = 0; }
static VKAPI_ATTR void VKAPI_CALL sm_GetRenderAreaGranularity(VkDevice, VkRenderPass, VkExtent2D* g) { if (g) *g = {16, 16}; }
static VKAPI_ATTR void VKAPI_CALL sm_GetImageSparseMemoryRequirements(VkDevice d, VkImage i, uint32_t* c, VkSparseImageMemoryRequirements* r) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    auto fn = (PFN_vkGetImageSparseMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetImageSparseMemoryRequirements");
    if (fn && si && si->real_img) { fn(dev->real_dev, si->real_img, c, r); return; }
    if (c) *c = 0;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetImageSparseMemoryRequirements2(VkDevice d, const VkImageSparseMemoryRequirementsInfo2* info, uint32_t* c, VkSparseImageMemoryRequirements2* r) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetImageSparseMemoryRequirements2)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetImageSparseMemoryRequirements2");
    if (fn && info && info->image) {
        auto* si = from_h<SmImage>(info->image);
        if (si && si->real_img) {
            VkImageSparseMemoryRequirementsInfo2 m = *info;
            m.image = si->real_img;
            fn(dev->real_dev, &m, c, r);
            return;
        }
    }
    if (c) *c = 0;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_QueueBindSparse(VkQueue q, uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo, VkFence fence) {
    auto* sq = reinterpret_cast<SmQueue*>(q);
    auto* dev = sq->dev;
    if (dev->fn.QueueBindSparse) {
        std::vector<VkBindSparseInfo> mod(bindInfoCount);
        std::vector<std::vector<VkSparseBufferMemoryBindInfo>> bbinds(bindInfoCount);
        std::vector<std::vector<VkSparseImageOpaqueMemoryBindInfo>> obinds(bindInfoCount);
        std::vector<std::vector<VkSparseImageMemoryBindInfo>> ibinds(bindInfoCount);
        for (uint32_t i = 0; i < bindInfoCount; ++i) {
            mod[i] = pBindInfo[i];
            if (pBindInfo[i].bufferBindCount > 0 && pBindInfo[i].pBufferBinds) {
                bbinds[i].assign(pBindInfo[i].pBufferBinds, pBindInfo[i].pBufferBinds + pBindInfo[i].bufferBindCount);
                for (auto& b : bbinds[i]) { if (b.buffer) b.buffer = from_h<SmBuffer>(b.buffer)->real_buf; }
                mod[i].pBufferBinds = bbinds[i].data();
            }
            if (pBindInfo[i].imageOpaqueBindCount > 0 && pBindInfo[i].pImageOpaqueBinds) {
                obinds[i].assign(pBindInfo[i].pImageOpaqueBinds, pBindInfo[i].pImageOpaqueBinds + pBindInfo[i].imageOpaqueBindCount);
                for (auto& o : obinds[i]) { if (o.image) o.image = from_h<SmImage>(o.image)->real_img; }
                mod[i].pImageOpaqueBinds = obinds[i].data();
            }
            if (pBindInfo[i].imageBindCount > 0 && pBindInfo[i].pImageBinds) {
                ibinds[i].assign(pBindInfo[i].pImageBinds, pBindInfo[i].pImageBinds + pBindInfo[i].imageBindCount);
                for (auto& im : ibinds[i]) { if (im.image) im.image = from_h<SmImage>(im.image)->real_img; }
                mod[i].pImageBinds = ibinds[i].data();
            }
        }
        std::lock_guard<std::mutex> qlk(sq->mtx);
        return dev->fn.QueueBindSparse(sq->real_q, bindInfoCount, bindInfoCount ? mod.data() : nullptr, fence);
    }
    if (fence != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> qlk(sq->mtx);
        dev->fn.QueueSubmit(sq->real_q, 0, nullptr, fence);
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_SetDebugUtilsObjectNameEXT(VkDevice, const VkDebugUtilsObjectNameInfoEXT*) { return VK_SUCCESS; }
static VKAPI_ATTR VkResult VKAPI_CALL sm_SetDebugUtilsObjectTagEXT(VkDevice, const VkDebugUtilsObjectTagInfoEXT*) { return VK_SUCCESS; }
static VKAPI_ATTR void VKAPI_CALL sm_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer, const VkDebugUtilsLabelEXT*) {}
static VKAPI_ATTR void VKAPI_CALL sm_CmdEndDebugUtilsLabelEXT(VkCommandBuffer) {}
static VKAPI_ATTR void VKAPI_CALL sm_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer, const VkDebugUtilsLabelEXT*) {}
static VKAPI_ATTR void VKAPI_CALL sm_QueueBeginDebugUtilsLabelEXT(VkQueue, const VkDebugUtilsLabelEXT*) {}
static VKAPI_ATTR void VKAPI_CALL sm_QueueEndDebugUtilsLabelEXT(VkQueue) {}
static VKAPI_ATTR void VKAPI_CALL sm_QueueInsertDebugUtilsLabelEXT(VkQueue, const VkDebugUtilsLabelEXT*) {}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDebugUtilsMessengerEXT(VkInstance, const VkDebugUtilsMessengerCreateInfoEXT*, const VkAllocationCallbacks*, VkDebugUtilsMessengerEXT* m) {
    if (m) *m = (VkDebugUtilsMessengerEXT)(uintptr_t)0xDEADBEEF;
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyDebugUtilsMessengerEXT(VkInstance, VkDebugUtilsMessengerEXT, const VkAllocationCallbacks*) {}
static VKAPI_ATTR void VKAPI_CALL sm_SubmitDebugUtilsMessageEXT(VkInstance, VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT*) {}
static void sm_replay_secondary_cb(SmCommandBuffer* primary, SmCommandBuffer* sec);
static VKAPI_ATTR void VKAPI_CALL sm_CmdExecuteCommands(VkCommandBuffer cb, uint32_t count, const VkCommandBuffer* pSecondary) {
    auto* primary = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!primary || !pSecondary || count == 0) return;
    for (uint32_t i = 0; i < count; ++i) {
        auto* sec = reinterpret_cast<SmCommandBuffer*>(pSecondary[i]);
        if (sec && sec->is_secondary) sm_replay_secondary_cb(primary, sec);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceBufferMemoryRequirements(VkDevice d, const VkDeviceBufferMemoryRequirements* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceBufferMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceBufferMemoryRequirements");
    VkBufferCreateInfo bci = *info->pCreateInfo;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(bci.pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            bci.usage |= (VkBufferUsageFlags)reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n)->usage;
            if (bci.pNext == n) bci.pNext = n->pNext;
            else bci.pNext = nullptr;
        }
    }
    bci.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE; bci.queueFamilyIndexCount = 0; bci.pQueueFamilyIndices = nullptr;
    VkDeviceBufferMemoryRequirements m = *info; m.pCreateInfo = &bci;
    if (fn) fn(dev->real_dev, &m, mr);
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageMemoryRequirements(VkDevice d, const VkDeviceImageMemoryRequirements* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceImageMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceImageMemoryRequirements");
    VkImageCreateInfo ici = *info->pCreateInfo;
    ici.usage = (ici.usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT))
              | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    if (is_depth_format(ici.format)) { ici.format = VK_FORMAT_R32_SFLOAT; ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT; ici.pNext = nullptr; ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT; }
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.queueFamilyIndexCount = 0; ici.pQueueFamilyIndices = nullptr;
    bool alias = dev->pd->profile.enable_linear_aliasing && sm_can_linear_alias(dev, info->pCreateInfo);
    if (alias) {
        ici.tiling = VK_IMAGE_TILING_LINEAR;
        ici.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    VkDeviceImageMemoryRequirements m = *info; m.pCreateInfo = &ici;
    if (fn) fn(dev->real_dev, &m, mr);
    if (alias && mr) {
        // Match sm_CreateImage + sm_GetImageMemoryRequirements (combine with aliased storage buffer requirements!)
        uint32_t bpp = sm_format_bpp(info->pCreateInfo->format);
        VkDeviceSize bsz = std::max<VkDeviceSize>(256, std::max(mr->memoryRequirements.size,
            (VkDeviceSize)info->pCreateInfo->extent.width * info->pCreateInfo->extent.height * bpp));
        auto bfn = (PFN_vkGetDeviceBufferMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceBufferMemoryRequirements");
        if (bfn) {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_SHARING_MODE_EXCLUSIVE};
            VkDeviceBufferMemoryRequirements bmri{VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, nullptr, &bci};
            VkMemoryRequirements2 bmr{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
            bfn(dev->real_dev, &bmri, &bmr);
            if (bmr.memoryRequirements.size > mr->memoryRequirements.size) mr->memoryRequirements.size = bmr.memoryRequirements.size;
            if (bmr.memoryRequirements.alignment > mr->memoryRequirements.alignment) mr->memoryRequirements.alignment = bmr.memoryRequirements.alignment;
            if (mr->memoryRequirements.memoryTypeBits & bmr.memoryRequirements.memoryTypeBits)
                mr->memoryRequirements.memoryTypeBits &= bmr.memoryRequirements.memoryTypeBits;
        }
        for (auto* n = reinterpret_cast<VkBaseOutStructure*>(mr->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
                auto* dr = reinterpret_cast<VkMemoryDedicatedRequirements*>(n);
                dr->prefersDedicatedAllocation = VK_FALSE;
                dr->requiresDedicatedAllocation = VK_FALSE;
            }
        }
    }
}

static void emit_compute_barrier(SmCommandBuffer* scb) {
    if (!scb->cb_comp_for_comp && !scb->cb_comp_for_xfer && !scb->cb_xfer_dirty) return;
    VkPipelineStageFlags src_s =
        ((scb->cb_comp_for_comp || scb->cb_comp_for_xfer) ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : (VkPipelineStageFlags)0u) |
        (scb->cb_xfer_dirty ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT : (VkPipelineStageFlags)0u);
    VkAccessFlags src_a =
        ((scb->cb_comp_for_comp || scb->cb_comp_for_xfer) ? (VkAccessFlags)VK_ACCESS_SHADER_WRITE_BIT : (VkAccessFlags)0u) |
        (scb->cb_xfer_dirty ? (VkAccessFlags)VK_ACCESS_TRANSFER_WRITE_BIT : (VkAccessFlags)0u);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       src_a,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        src_s,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    scb->cb_comp_for_xfer = false;
    scb->cb_xfer_dirty    = false;
}
static void emit_pure_compute_barrier(SmCommandBuffer* scb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    scb->cb_comp_for_xfer = true;
}
static void emit_bin_to_indirect_barrier(SmCommandBuffer* scb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    scb->cb_comp_for_xfer = true;
}
static void emit_compute_ready_barrier(SmCommandBuffer* scb) {
    // v1.6: Only emit a barrier if prior TRANSFER writes or un-flushed COMPUTE writes haven't been made visible
    // to COMPUTE! Preserves cb_comp_for_xfer=true (avoiding ~450 duplicate full barriers/frame after emit_draw_end_barrier!).
    if (scb->cb_xfer_dirty) emit_compute_barrier(scb);
    else if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
}
static void emit_draw_end_barrier(SmCommandBuffer* scb) {
    // v1.4e/v1.6: Pure Compute-to-Compute barrier! Marks compute writes visible to COMPUTE (including TMU reads
    // of linear_aliased images), while preserving cb_comp_for_xfer=true so Transfer consumers emit COMPUTE->TRANSFER!
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    scb->cb_comp_for_xfer = true;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}
static uint32_t f32_to_uf11_host(float v) {
    if (!(v > 0.0f)) return 0u;
    uint32_t u; memcpy(&u, &v, 4);
    uint32_t e = (u >> 23) & 255u;
    if (e < 112u) return 0u;
    if (e >= 143u) return 0x7BFu;
    return ((e - 112u) << 6) | ((u >> 17) & 63u);
}
static uint32_t f32_to_uf10_host(float v) {
    if (!(v > 0.0f)) return 0u;
    uint32_t u; memcpy(&u, &v, 4);
    uint32_t e = (u >> 23) & 255u;
    if (e < 112u) return 0u;
    if (e >= 143u) return 0x3DFu;
    return ((e - 112u) << 5) | ((u >> 18) & 31u);
}
static void pack_clear_words(const VkClearColorValue& cv, VkFormat fmt, uint32_t out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0;
    uint32_t fc = sm_format_code(fmt);
    const float* f = cv.float32;
    auto cl01 = [](float x){ return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); };
    auto cl11 = [](float x){ return x < -1.f ? -1.f : (x > 1.f ? 1.f : x); };
    auto sn8  = [&](float x){ return (uint32_t)(uint8_t)(int8_t)(cl11(x) * 127.f); };
    auto un16 = [&](float x){ return (uint32_t)(uint16_t)(cl01(x) * 65535.f + 0.5f); };
    auto sn16 = [&](float x){ return (uint32_t)(uint16_t)(int16_t)(cl11(x) * 32767.f); };

    if (fc == 4u) { // RGBA16F
        out[0] = (uint32_t)f32_to_f16(f[0]) | ((uint32_t)f32_to_f16(f[1]) << 16);
        out[1] = (uint32_t)f32_to_f16(f[2]) | ((uint32_t)f32_to_f16(f[3]) << 16);
    } else if (fc == 5u) { // R11G11B10F
        out[0] = f32_to_uf11_host(f[0]) | (f32_to_uf11_host(f[1]) << 11) | (f32_to_uf10_host(f[2]) << 22);
    } else if (fc == 6u) { // R32F
        memcpy(&out[0], &f[0], 4);
    } else if (fc == 7u) { // RG16F
        out[0] = (uint32_t)f32_to_f16(f[0]) | ((uint32_t)f32_to_f16(f[1]) << 16);
    } else if (fc == 8u) { // RGBA32F
        memcpy(out, f, 16);
    } else if (fc == 10u) { // RG32F
        memcpy(out, f, 8);
    } else if (fc == 11u) { // R32_UINT / R32_SINT
        out[0] = cv.uint32[0];
    } else if (fc == 9u) { // RGB10A2
        out[0] = (uint32_t)(cl01(f[0])*1023.f+0.5f) | ((uint32_t)(cl01(f[1])*1023.f+0.5f)<<10)
               | ((uint32_t)(cl01(f[2])*1023.f+0.5f)<<20) | ((uint32_t)(cl01(f[3])*3.f+0.5f)<<30);
    } else if (fc == 12u) { // RGBA8_SNORM
        out[0] = sn8(f[0]) | (sn8(f[1]) << 8) | (sn8(f[2]) << 16) | (sn8(f[3]) << 24);
    } else if (fc == 13u) { // RG16_UNORM
        out[0] = un16(f[0]) | (un16(f[1]) << 16);
    } else if (fc == 14u) { // RG16_SNORM
        out[0] = sn16(f[0]) | (sn16(f[1]) << 16);
    } else if (fc == 15u) { // RGBA16_UNORM
        out[0] = un16(f[0]) | (un16(f[1]) << 16);
        out[1] = un16(f[2]) | (un16(f[3]) << 16);
    } else if (fc == 16u) { // RGBA16_SNORM
        out[0] = sn16(f[0]) | (sn16(f[1]) << 16);
        out[1] = sn16(f[2]) | (sn16(f[3]) << 16);
    } else if (fc == 17u) { // R8_UNORM / R8_UINT (replicate 1B x 4)
        uint32_t b = (fmt == VK_FORMAT_R8_UINT || fmt == VK_FORMAT_R8_SINT)
                     ? (cv.uint32[0] & 0xFFu) : ((uint32_t)(cl01(f[0]) * 255.f + 0.5f) & 0xFFu);
        out[0] = b | (b << 8) | (b << 16) | (b << 24);
    } else if (fc == 21u) { // R8_SNORM (replicate 1B x 4)
        uint32_t b = sn8(f[0]) & 0xFFu;
        out[0] = b | (b << 8) | (b << 16) | (b << 24);
    } else if (fc == 18u) { // RG8_UNORM (replicate 2B x 2)
        uint32_t w = ((uint32_t)(cl01(f[0])*255.f+0.5f) & 0xFFu) | (((uint32_t)(cl01(f[1])*255.f+0.5f) & 0xFFu) << 8);
        out[0] = w | (w << 16);
    } else if (fc == 22u) { // RG8_SNORM (replicate 2B x 2)
        uint32_t w = (sn8(f[0]) & 0xFFu) | ((sn8(f[1]) & 0xFFu) << 8);
        out[0] = w | (w << 16);
    } else if (fc == 19u) { // R16_SFLOAT (replicate 2B x 2)
        uint32_t w = (uint32_t)f32_to_f16(f[0]);
        out[0] = w | (w << 16);
    } else if (fc == 20u) { // R16_UNORM / R16_UINT (replicate 2B x 2)
        uint32_t w = (fmt == VK_FORMAT_R16_UINT || fmt == VK_FORMAT_R16_SINT)
                     ? (cv.uint32[0] & 0xFFFFu) : un16(f[0]);
        out[0] = w | (w << 16);
    } else if (fc == 23u) { // R16_SNORM (replicate 2B x 2)
        uint32_t w = sn16(f[0]) & 0xFFFFu;
        out[0] = w | (w << 16);
    } else if (fc == 24u) { // RG8_UINT / SINT (replicate 2B x 2)
        uint32_t w = (cv.uint32[0] & 0xFFu) | ((cv.uint32[1] & 0xFFu) << 8);
        out[0] = w | (w << 16);
    } else if (fc == 25u) { // RGBA8_UINT / SINT
        out[0] = (cv.uint32[0]&0xFFu)|((cv.uint32[1]&0xFFu)<<8)|((cv.uint32[2]&0xFFu)<<16)|((cv.uint32[3]&0xFFu)<<24);
    } else if (fc == 26u) { // RG16_UINT / SINT
        out[0] = (cv.uint32[0]&0xFFFFu)|((cv.uint32[1]&0xFFFFu)<<16);
    } else if (fc == 27u) { // RGBA16_UINT / SINT
        out[0] = (cv.uint32[0]&0xFFFFu)|((cv.uint32[1]&0xFFFFu)<<16);
        out[1] = (cv.uint32[2]&0xFFFFu)|((cv.uint32[3]&0xFFFFu)<<16);
    } else if (fc == 28u) { // RG32_UINT / SINT
        out[0] = cv.uint32[0]; out[1] = cv.uint32[1];
    } else if (fc == 29u) { // RGBA32_UINT / SINT
        memcpy(out, cv.uint32, 16);
    } else if (fc == 30u) { // A2B10G10R10_UINT
        out[0] = (cv.uint32[0]&1023u)|((cv.uint32[1]&1023u)<<10)|((cv.uint32[2]&1023u)<<20)|((cv.uint32[3]&3u)<<30);
    } else if (fc == 31u) { // R5G6B5_UNORM (replicate 2B x 2)
        uint32_t w = ((uint32_t)(cl01(f[0])*31.f+0.5f)<<11)|((uint32_t)(cl01(f[1])*63.f+0.5f)<<5)|((uint32_t)(cl01(f[2])*31.f+0.5f));
        out[0] = w | (w << 16);
    } else if (fc == 32u) { // R4G4B4A4_UNORM (replicate 2B x 2)
        uint32_t w = ((uint32_t)(cl01(f[0])*15.f+0.5f)<<12)|((uint32_t)(cl01(f[1])*15.f+0.5f)<<8)|((uint32_t)(cl01(f[2])*15.f+0.5f)<<4)|((uint32_t)(cl01(f[3])*15.f+0.5f));
        out[0] = w | (w << 16);
    } else {
        out[0] = pack_clear_color(cv, fmt);
    }
}

// =============================================================================
// Core RenderPass / Dynamic Rendering (8x MRT + 33 Formats + 8-bit Stencil!)
// =============================================================================
static void sm_begin_pass_clear_mrt(SmCommandBuffer* scb, SmImage* col_imgs[SM_MAX_MRT], SmImage* dep_img,
                                    uint32_t W, uint32_t H, uint32_t clear_mask,
                                    const uint32_t clear_words[SM_MAX_MRT][4], float clear_depth, uint32_t clear_stencil,
                                    const uint32_t clear_rect[4]) {
    auto* dev = scb->dev;
    const uint32_t rslot = scb->cur_rast_slot;
    sm_ensure_slot_vis_ready(scb, W, H, rslot);
    auto& S = dev->rast.slot(rslot);
    bool is_partial = (clear_rect != nullptr && clear_rect[2] > clear_rect[0] && clear_rect[3] > clear_rect[1]);
    SM_GRAPH("RP_BEGIN(cb=%p slot=%u %ux%u clr=0x%x dep=%p(lay=%d/%u mip=%d lin=%d) col0=%p(lay=%d/%u mip=%d lin=%d))",
             (void*)scb, rslot, W, H, clear_mask,
             (void*)dep_img, dep_img ? dep_img->attach_layer : -1, dep_img ? dep_img->array_layers : 0u,
             dep_img ? dep_img->attach_mip : -1, dep_img ? (int)dep_img->linear_aliased : 0,
             (void*)col_imgs[0], col_imgs[0] ? col_imgs[0]->attach_layer : -1, col_imgs[0] ? col_imgs[0]->array_layers : 0u,
             col_imgs[0] ? col_imgs[0]->attach_mip : -1, col_imgs[0] ? (int)col_imgs[0]->linear_aliased : 0);
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
        if (col_imgs[i]) {
            sm_ensure_image_attach_buf(dev, col_imgs[i]);
            if (clear_mask & (1u << i)) {
                col_imgs[i]->attach_dirty = true;
                scb->pass_wrote_col[i] = true;
            }
        }
    }
    uint32_t clr_tx = (W + 15u) / 16u;
    uint32_t clr_ty = (H + 15u) / 16u;
    if (dep_img) {
        sm_ensure_image_attach_buf(dev, dep_img);
        if (dep_img->has_stencil) sm_ensure_image_stencil_buf(dev, dep_img);
        if (clear_mask & 256u) {
            dep_img->attach_dirty = true;
            scb->pass_wrote_dep = true;
            if (is_partial) {
                dep_img->hiz_valid = false;
            } else if (dep_img->hiz_buf) {
                dep_img->hiz_valid = true;
                dep_img->hiz_has_occluders = false;
                dep_img->hiz_tx = clr_tx;
                dep_img->hiz_ty = clr_ty;
            }
        }
        if (clear_mask & 1024u) { dep_img->stencil_dirty = true; scb->pass_wrote_stn = true; }
    }

    if (g_sm_prof_en) g_sm_prof.rp_begins.fetch_add(1, std::memory_order_relaxed);
    if (clear_mask == 0u) {
        if (g_sm_prof_en) g_sm_prof.rp_skip_clears.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (g_sm_prof_en) g_sm_prof.rp_clears.fetch_add(1, std::memory_order_relaxed);
    SmXrayGpuScope _xg_clr(scb, 6, "Clear(%ux%u mask=0x%x)", W, H, clear_mask);

    bool can_dma_clear = (!is_partial && (clear_mask & 512u) == 0u);
    if (can_dma_clear) {
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            if (!(clear_mask & (1u << i)) || !col_imgs[i]) continue;
            uint32_t bc = sm_format_bpp_code(col_imgs[i]->format);
            if (bc == 1u && clear_words[i][0] != clear_words[i][1]) { can_dma_clear = false; break; }
            if (bc == 2u && (clear_words[i][0] != clear_words[i][1] || clear_words[i][0] != clear_words[i][2] || clear_words[i][0] != clear_words[i][3])) { can_dma_clear = false; break; }
            if (bc == 3u || bc == 4u) {
                uint32_t w = clear_words[i][0];
                if (bc == 3u && w != 0u) { can_dma_clear = false; break; }
                if (bc == 4u && (w & 0xFFFFu) != (w >> 16u)) { can_dma_clear = false; break; }
            }
        }
    }
    if (can_dma_clear) {
        emit_compute_barrier(scb);
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            if ((clear_mask & (1u << i)) && col_imgs[i] && col_imgs[i]->attach_buf) {
                VkDeviceSize bpp = sm_format_bpp(col_imgs[i]->format);
                VkDeviceSize fsz = col_imgs[i]->linear_aliased
                                   ? (col_imgs[i]->row_pitch_bytes * H)
                                   : (((VkDeviceSize)W * H * bpp + 3ULL) & ~3ULL);
                dev->fn.CmdFillBuffer(scb->real_cb, col_imgs[i]->attach_buf, 0, fsz, clear_words[i][0]);
            }
        }
        if ((clear_mask & 256u) && dep_img && dep_img->attach_buf) {
            uint32_t dbits = 0u; memcpy(&dbits, &clear_depth, 4);
            dev->fn.CmdFillBuffer(scb->real_cb, dep_img->attach_buf, 0, (VkDeviceSize)W * H * 4ULL, dbits);
            if (dep_img->hiz_buf)
                dev->fn.CmdFillBuffer(scb->real_cb, dep_img->hiz_buf, 0, (VkDeviceSize)clr_tx * clr_ty * 8ULL, dbits);
        }
        if ((clear_mask & 1024u) && dep_img && dep_img->stencil_buf) {
            dev->fn.CmdFillBuffer(scb->real_cb, dep_img->stencil_buf, 0, (VkDeviceSize)W * H * 4ULL, clear_stencil & 0xFFu);
        }
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
        return;
    }

    // Hopper TMA Async Bulk Clear Fast-Path (zero descriptor sets, 4TB/s HBM3 TMA bulk stores!)
    if (sm_hopper_try_clear(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, is_partial, clear_rect)) {
        sm_cb_mark_comp(scb);
        emit_compute_barrier(scb);
        return;
    }

    uint32_t cslot = 0;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        cslot = dev->rast.clear_cursor % SmRasterEngine::MAX_AUX_SLOTS;
        dev->rast.clear_cursor++;

        auto* cubo = reinterpret_cast<SmClearUBO*>((uint8_t*)dev->rast.clr_ubo_ptr + cslot * sizeof(SmClearUBO));
        cubo->width = W;
        cubo->height = H;
        cubo->clear_mask = clear_mask;
        cubo->clear_depth = clear_depth;
        cubo->clear_stencil = clear_stencil & 0xFFu;
        cubo->tiles_x = clr_tx;
        cubo->tiles_y = clr_ty;
        cubo->hiz_en  = (!is_partial && dep_img && dep_img->hiz_buf) ? 1u : 0u;
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            cubo->rt_bpp_code[i] = col_imgs[i] ? sm_format_bpp_code(col_imgs[i]->format) : 0u;
            cubo->rt_stride_px[i] = (col_imgs[i] && col_imgs[i]->linear_aliased) ? col_imgs[i]->row_stride_px : W;
            for (uint32_t k = 0; k < 4; ++k) cubo->rt_clear[i][k] = clear_words[i][k];
        }
        if (is_partial) {
            cubo->clear_rect[0] = clear_rect[0]; cubo->clear_rect[1] = clear_rect[1];
            cubo->clear_rect[2] = clear_rect[2]; cubo->clear_rect[3] = clear_rect[3];
        } else {
            cubo->clear_rect[0] = cubo->clear_rect[1] = cubo->clear_rect[2] = cubo->clear_rect[3] = 0u;
        }

        VkDescriptorBufferInfo bi[14];
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            bi[i] = {col_imgs[i] ? col_imgs[i]->attach_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        }
        bi[8]  = {dep_img ? dep_img->attach_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        bi[9]  = {S.vis_buf, 0, VK_WHOLE_SIZE};
        bi[10] = {(dep_img && dep_img->stencil_buf) ? dep_img->stencil_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        bi[11] = {dev->rast.clr_ubo_buf, cslot * sizeof(SmClearUBO), sizeof(SmClearUBO)};
        bi[12] = {(dep_img && dep_img->hiz_buf) ? dep_img->hiz_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        bi[13] = {S.tile_count_buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet ws[14];
        for (uint32_t i = 0; i < 14; ++i) {
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.clear_ds[cslot], i, 0, 1,
                     (i == 11) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i]};
        }
        dev->fn.UpdateDescriptorSets(dev->real_dev, 14, ws, 0, nullptr);
    }

    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.clear_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.clear_pl, 0, 1, &dev->rast.clear_ds[cslot], 0, nullptr);
    uint32_t dw = is_partial ? (clear_rect[2] - clear_rect[0]) : W;
    uint32_t dh = is_partial ? (clear_rect[3] - clear_rect[1]) : H;
    dev->fn.CmdDispatch(scb->real_cb, (dw + 15u) / 16u, (dh + 15u) / 16u, 1);
    scb->comp_state_dirty = true;
    emit_draw_end_barrier(scb);
}

static void sm_sync_image_to_attach(SmCommandBuffer* scb, SmImage* img, VkImageLayout cur_layout, uint32_t mip = 0, uint32_t layer = 0) {
    if (!img || !img->real_img || img->extent.width == 0 || img->extent.height == 0) return;
    if (img->linear_aliased) {
        // v0.8/v1.6 Zero-Copy: real_img & attach_buf share identical physical VkDeviceMemory!
        if (scb->cb_xfer_dirty) emit_compute_barrier(scb);
        else if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
        img->attach_dirty = true;
        img->attach_mip = 0;
        img->attach_layer = 0;
        return;
    }
    if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(1, std::memory_order_relaxed);
    SM_GRAPH("SYNC_I2A(cb=%p img=%p %ux%u lay=%u/%u mip=%u)",
             (void*)scb, (void*)img, img->extent.width >> mip, img->extent.height >> mip, layer, img->array_layers, mip);
    SmXrayGpuScope _xg_i2a(scb, 5, "SyncI2A(%ux%u fmt=%d)", img->extent.width >> mip, img->extent.height >> mip, (int)img->format);
    sm_ensure_image_attach_buf(scb->dev, img);
    auto* dev = scb->dev;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
    uint32_t bar_lay = is_3d ? 0u : layer;
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        sanitize_layout(cur_layout), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, bar_lay, 1}};
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &bar);
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, bar_lay, 1};
    bic.imageOffset = {0, 0, is_3d ? (int32_t)layer : 0};
    bic.imageExtent = {mw, mh, 1};
    dev->fn.CmdCopyImageToBuffer(scb->real_cb, img->real_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img->attach_buf, 1, &bic);
    // v1.6 Single merged post-barrier (eliminates duplicate back-to-back emit_compute_barrier on every SyncI2A!)
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; bar.newLayout = sanitize_layout(cur_layout);
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 1, &post_mb, 0, nullptr, 1, &bar);
    scb->cb_xfer_dirty = false;
    img->attach_dirty = true;
    img->attach_mip = (int32_t)mip;
    img->attach_layer = (int32_t)layer;
    if (img->is_depth) img->hiz_valid = false;
}

static void sm_sync_attach_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip, uint32_t layer) {
    if (!img || img->is_swapchain || !img->real_img || !img->attach_buf) return;
    auto* dev = scb->dev;
    if (img->linear_aliased) {
        // v1.3/v1.6 Zero-Copy Permanent GENERAL Residency: attach_buf IS real_img's dedicated memory!
        if (g_sm_prof_en) g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
        if (!img->real_layout_inited) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            dev->fn.CmdPipelineBarrier(scb->real_cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 1, &mb, 0, nullptr, 1, &bar);
            img->real_layout_inited = true;
            scb->cb_comp_for_comp = false; scb->cb_comp_for_xfer = false; scb->cb_xfer_dirty = false;
        } else if (scb->cb_xfer_dirty) {
            emit_compute_barrier(scb);
        } else if (scb->cb_comp_for_comp) {
            emit_pure_compute_barrier(scb);
        }
        return;
    }
    if (g_sm_prof_en) g_sm_prof.sync_a2i.fetch_add(1, std::memory_order_relaxed);
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
    uint32_t bar_lay = is_3d ? 0u : layer;
    // v1.6 Single merged pre-barrier (eliminates back-to-back emit_compute_barrier + image barrier!)
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        is_3d ? sanitize_layout(target_layout) : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, bar_lay, 1}};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &pre_mb, 0, nullptr, 1, &bar);
    scb->cb_comp_for_xfer = false;
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, bar_lay, 1};
    bic.imageOffset = {0, 0, is_3d ? (int32_t)layer : 0};
    bic.imageExtent = {mw, mh, 1};
    dev->fn.CmdCopyBufferToImage(scb->real_cb, img->attach_buf, img->real_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; bar.newLayout = sanitize_layout(target_layout);
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &bar);
}

struct SmSyncJob {
    VkBuffer src_buf;
    VkImage  dst_img;
    uint32_t mw, mh, mip, layer;
    VkImageLayout target_layout;
    bool is_3d = false;
};

static void sm_sync_attaches_batch(SmCommandBuffer* scb, const SmSyncJob* jobs, uint32_t count) {
    if (count == 0) return;
    auto* dev = scb->dev;
    if (g_sm_prof_en) g_sm_prof.sync_a2i.fetch_add(count, std::memory_order_relaxed);
    SM_GRAPH("SYNC_A2I(cb=%p n=%u %ux%u dst0=%p lay0=%u mip0=%u)",
             (void*)scb, count, jobs[0].mw, jobs[0].mh, (void*)jobs[0].dst_img, jobs[0].layer, jobs[0].mip);
    SmXrayGpuScope _xg_a2i(scb, 4, "SyncA2I(n=%u %ux%u)", count, jobs[0].mw, jobs[0].mh);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    VkImageMemoryBarrier pre[12], post[12];
    uint32_t n = std::min(count, 12u);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t bl = jobs[i].is_3d ? 0u : jobs[i].layer;
        pre[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                  jobs[i].is_3d ? sanitize_layout(jobs[i].target_layout) : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, jobs[i].dst_img,
                  {VK_IMAGE_ASPECT_COLOR_BIT, jobs[i].mip, 1, bl, 1}};
        post[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, sanitize_layout(jobs[i].target_layout),
                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, jobs[i].dst_img,
                   {VK_IMAGE_ASPECT_COLOR_BIT, jobs[i].mip, 1, bl, 1}};
    }
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, n, pre);
    scb->cb_comp_for_xfer = false;
    for (uint32_t i = 0; i < n; ++i) {
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, jobs[i].mip, jobs[i].is_3d ? 0u : jobs[i].layer, 1};
        bic.imageOffset = {0, 0, jobs[i].is_3d ? (int32_t)jobs[i].layer : 0};
        bic.imageExtent = {jobs[i].mw, jobs[i].mh, 1};
        dev->fn.CmdCopyBufferToImage(scb->real_cb, jobs[i].src_buf, jobs[i].dst_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    }
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, n, post);
}

static inline bool sm_layout_needs_image_sync(VkImageLayout lay) {
    return lay == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
           lay == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_GENERAL ||
           lay == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
}

static bool sm_has_pending_sync(SmCommandBuffer* scb, SmImage* img, uint32_t mip, uint32_t lay, bool check_stencil = false) {
    for (const auto& e : scb->pending_syncs)
        if (e.img == img && (check_stencil ? e.stencil : e.color) && e.mip == mip && e.layer == lay) return true;
    return false;
}

static void sm_cancel_pending_sync(SmCommandBuffer* scb, SmImage* img, bool color = true, bool stencil = false) {
    if (!img || scb->pending_syncs.empty()) return;
    size_t w = 0;
    for (size_t i = 0; i < scb->pending_syncs.size(); ++i) {
        auto& e = scb->pending_syncs[i];
        if (e.img == img) {
            if (color) e.color = false;
            if (stencil) e.stencil = false;
        }
        if (e.color || e.stencil) scb->pending_syncs[w++] = e;
    }
    scb->pending_syncs.resize(w);
}

static void sm_mark_pending_sync(SmCommandBuffer* scb, SmImage* img, bool color_or_depth, bool stencil,
                                 uint32_t mip, uint32_t lay, VkImageLayout target_layout) {
    if (!img || img->is_swapchain) return;
    bool add_col = false;
    bool add_stn = false;
    if (color_or_depth && img->real_img && img->attach_buf) {
        if (img->linear_aliased) {
            // v1.3/v1.6 Zero-Copy Permanent GENERAL Residency: init layout ONCE; coalesce redundant barriers!
            // If emit_draw_end_barrier() already made compute writes visible to COMPUTE and no transfer is dirty, 0 barriers!
            if (!img->real_layout_inited) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 1, &mb, 0, nullptr, 1, &bar);
                img->real_layout_inited = true;
                scb->cb_comp_for_comp = false; scb->cb_comp_for_xfer = false; scb->cb_xfer_dirty = false;
            } else if (scb->cb_xfer_dirty) {
                emit_compute_barrier(scb);
            } else if (scb->cb_comp_for_comp) {
                emit_pure_compute_barrier(scb);
            }
            if (g_sm_prof_en) g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
        } else {
            add_col = true;
        }
    }
    if (stencil && img->has_stencil && img->stencil_buf && img->real_stencil_img) {
        add_stn = true;
    }
    if (!add_col && !add_stn) return;
    for (auto& e : scb->pending_syncs) {
        if (e.img == img) {
            if (e.mip != mip || e.layer != lay) {
                sm_flush_pending_syncs(scb, img);
                break;
            }
            if (add_col) e.color = true;
            if (add_stn) e.stencil = true;
            e.layout = target_layout;
            return;
        }
    }
    scb->pending_syncs.push_back({img, mip, lay, target_layout, add_col, add_stn});
}

static void sm_flush_pending_syncs(SmCommandBuffer* scb, SmImage* only_img) {
    if (scb->pending_syncs.empty()) return;
    SmSyncJob jobs[12];
    uint32_t njobs = 0;
    auto flush_jobs = [&]() {
        if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; }
    };
    size_t write_i = 0;
    for (size_t i = 0; i < scb->pending_syncs.size(); ++i) {
        auto e = scb->pending_syncs[i];
        SmImage* img = e.img;
        if (!img || (only_img && img != only_img)) {
            if (img && (e.color || e.stencil))
                scb->pending_syncs[write_i++] = e;
            continue;
        }
        uint32_t mw = std::max(1u, img->extent.width >> e.mip);
        uint32_t mh = std::max(1u, img->extent.height >> e.mip);
        if (e.color && img->real_img && img->attach_buf) {
            if (njobs >= 12) flush_jobs();
            jobs[njobs++] = {img->attach_buf, img->real_img, mw, mh, e.mip, e.layer, e.layout, img->image_type == VK_IMAGE_TYPE_3D};
        }
        if (e.stencil && img->real_stencil_img && img->stencil_buf) {
            if (njobs >= 12) flush_jobs();
            jobs[njobs++] = {img->stencil_buf, img->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
    }
    scb->pending_syncs.resize(write_i);
    flush_jobs();
}

static void sm_sync_image_to_stencil(SmCommandBuffer* scb, SmImage* img, VkImageLayout cur_layout, uint32_t mip = 0, uint32_t layer = 0) {
    if (!img || !img->has_stencil || img->extent.width == 0 || img->extent.height == 0) return;
    sm_ensure_image_stencil_buf(scb->dev, img);
    if (!img->real_stencil_img || !img->stencil_buf) return;
    auto* dev = scb->dev;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        sanitize_layout(cur_layout), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_stencil_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, layer, 1}};
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &bar);
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
    bic.imageExtent = {mw, mh, 1};
    dev->fn.CmdCopyImageToBuffer(scb->real_cb, img->real_stencil_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img->stencil_buf, 1, &bic);
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; bar.newLayout = sanitize_layout(cur_layout);
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 1, &post_mb, 0, nullptr, 1, &bar);
    scb->cb_xfer_dirty = false;
    img->stencil_dirty = true;
    img->stencil_mip = (int32_t)mip;
    img->stencil_layer = (int32_t)layer;
}

static void sm_sync_stencil_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip = 0, uint32_t layer = 0) {
    if (!img || !img->has_stencil || !img->stencil_buf) return;
    sm_ensure_image_stencil_buf(scb->dev, img);
    if (!img->real_stencil_img) return;
    auto* dev = scb->dev;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT};
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_stencil_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, layer, 1}};
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 1, &pre_mb, 0, nullptr, 1, &bar);
    scb->cb_comp_for_xfer = false;
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
    bic.imageExtent = {mw, mh, 1};
    dev->fn.CmdCopyBufferToImage(scb->real_cb, img->stencil_buf, img->real_stencil_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; bar.newLayout = sanitize_layout(target_layout);
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &bar);
    scb->cb_xfer_dirty = false;
}

static void sm_dispatch_buf_convert(SmCommandBuffer* scb,
                                    VkBuffer src_buf, VkDeviceSize src_off,
                                    VkBuffer dst_buf, VkDeviceSize dst_off,
                                    uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                                    int32_t sx0, int32_t sy0, int32_t dx0, int32_t dy0,
                                    uint32_t copy_w, uint32_t copy_h,
                                    uint32_t sfc, uint32_t dfc,
                                    uint32_t sstride, uint32_t dstride,
                                    bool dst_visible_to_host,
                                    uint32_t lin_mode = 2u);

static void sm_sync_subpass_inputs(SmCommandBuffer* scb) {
    if (!scb || !scb->in_render_pass || !scb->cur_rp || !scb->cur_fb) return;
    if (scb->cur_subpass >= scb->cur_rp->subpasses.size()) return;
    const auto& sp = scb->cur_rp->subpasses[scb->cur_subpass];
    if (sp.input_attach_idxs.empty()) return;
    bool synced_lin = false;
    for (int idx : sp.input_attach_idxs) {
        if (idx < 0 || idx >= (int)scb->cur_fb->attachments.size()) continue;
        SmImageView* iv = scb->cur_fb->attachments[idx];
        SmImage* im = iv ? iv->image : nullptr;
        if (!im || im->is_swapchain) continue;
        uint32_t lay = (im->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
        if (im->linear_aliased) {
            if (!im->real_layout_inited && im->real_img) {
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
                im->real_layout_inited = true;
            }
            synced_lin = true;
        } else {
            if (im->attach_dirty && im->real_img && im->attach_buf) {
                sm_sync_attach_to_image(scb, im, VK_IMAGE_LAYOUT_GENERAL, iv->base_mip, lay);
            } else if (!im->real_layout_inited && im->real_img) {
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    0, VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, iv->base_mip, 1, lay, 1}};
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, 1, &bar);
                im->real_layout_inited = true;
            }
        }
        if (im->has_stencil && im->stencil_dirty && im->real_stencil_img && im->stencil_buf) {
            sm_sync_stencil_to_image(scb, im, VK_IMAGE_LAYOUT_GENERAL, iv->base_mip, lay);
        }
    }
    if (synced_lin) emit_compute_barrier(scb);
}

static void sm_resolve_subpass_attachments(SmCommandBuffer* scb) {
    if (!scb || !scb->in_render_pass || !scb->cur_rp || !scb->cur_fb) return;
    if (scb->cur_subpass >= scb->cur_rp->subpasses.size()) return;
    const auto& sp = scb->cur_rp->subpasses[scb->cur_subpass];
    for (uint32_t i = 0; i < sp.color_attach_count && i < SM_MAX_MRT; ++i) {
        int cidx = sp.color_attach_idxs[i];
        int ridx = sp.resolve_attach_idxs[i];
        if (cidx < 0 || ridx < 0) continue;
        if (cidx >= (int)scb->cur_fb->attachments.size() || ridx >= (int)scb->cur_fb->attachments.size()) continue;
        SmImageView* civ = scb->cur_fb->attachments[cidx];
        SmImageView* riv = scb->cur_fb->attachments[ridx];
        SmImage* sim = civ ? civ->image : nullptr;
        SmImage* dim = riv ? riv->image : nullptr;
        if (!sim || !dim || sim == dim) continue;
        sm_ensure_image_attach_buf(scb->dev, sim);
        sm_ensure_image_attach_buf(scb->dev, dim);
        if (!sim->attach_buf || !dim->attach_buf) continue;
        uint32_t sw = std::max(1u, sim->extent.width >> civ->base_mip);
        uint32_t sh = std::max(1u, sim->extent.height >> civ->base_mip);
        uint32_t dw = std::max(1u, dim->extent.width >> riv->base_mip);
        uint32_t dh = std::max(1u, dim->extent.height >> riv->base_mip);
        int32_t rx0 = std::clamp<int32_t>(scb->cur_rp_area.offset.x, 0, (int32_t)std::min(sw, dw));
        int32_t ry0 = std::clamp<int32_t>(scb->cur_rp_area.offset.y, 0, (int32_t)std::min(sh, dh));
        int32_t rx1 = std::clamp<int32_t>(scb->cur_rp_area.offset.x + (int32_t)scb->cur_rp_area.extent.width, rx0, (int32_t)std::min(sw, dw));
        int32_t ry1 = std::clamp<int32_t>(scb->cur_rp_area.offset.y + (int32_t)scb->cur_rp_area.extent.height, ry0, (int32_t)std::min(sh, dh));
        if (rx1 <= rx0 || ry1 <= ry0) continue;
        uint32_t bpp = sm_format_bpp(dim->format);
        uint32_t sstride = sim->linear_aliased ? sim->row_stride_px : sw;
        uint32_t dstride = dim->linear_aliased ? dim->row_stride_px : dw;
        sm_dispatch_buf_convert(scb, sim->attach_buf, 0, dim->attach_buf, 0,
                                sw, sh, dw, dh, rx0, ry0, rx0, ry0,
                                (uint32_t)(rx1 - rx0), (uint32_t)(ry1 - ry0),
                                bpp, bpp, sstride, dstride, false, 3u);
        dim->attach_dirty = true;
        dim->attach_mip = (int32_t)riv->base_mip;
        dim->attach_layer = (int32_t)((dim->image_type == VK_IMAGE_TYPE_3D) ? riv->slice_offset : riv->base_layer);
    }
}

static VKAPI_ATTR void VKAPI_CALL sm_CmdBeginRenderPass(
        VkCommandBuffer cb, const VkRenderPassBeginInfo* bi, VkSubpassContents) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->has_gfx_rp) {
        scb->has_gfx_rp = true;
        scb->dev->recording_gfx_cbs.fetch_add(1, std::memory_order_relaxed);
    }
    sm_flush_draw_batch(scb);
    auto* rp  = from_h<SmRenderPass>(bi->renderPass);
    auto* fb  = from_h<SmFramebuffer>(bi->framebuffer);
    scb->in_render_pass = true;
    scb->in_dyn_rendering = false;
    scb->cur_rp = rp;
    scb->cur_fb = fb;
    scb->cur_rp_area = bi->renderArea;
    scb->cur_subpass = 0;
    scb->cur_view_mask = !rp->subpasses.empty() ? rp->subpasses[0].view_mask : 0u;
    scb->cur_view_index = 0;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) scb->pass_wrote_col[i] = false;
    scb->pass_wrote_dep = false;
    scb->pass_wrote_stn = false;
    scb->last_draw_pipe = nullptr;

    SmImage* col_imgs[SM_MAX_MRT] = {nullptr};
    uint32_t clear_words[SM_MAX_MRT][4] = {{0}};
    uint32_t clear_mask = 0u;
    float clear_depth = 1.0f;
    uint32_t clear_stencil = 0u;
    SmImage* dep_img = nullptr;

    // Track per-CB same-subresource freshness before flushing non-attachment pending syncs
    std::vector<bool> att_same_cb(rp->attachments.size(), false);
    for (size_t idx = 0; idx < rp->attachments.size() && idx < fb->attachments.size(); ++idx) {
        SmImageView* iv = fb->attachments[idx];
        SmImage* im = iv ? iv->image : nullptr;
        if (!im) continue;
        uint32_t lay = (im->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
        att_same_cb[idx] = sm_has_pending_sync(scb, im, iv->base_mip, lay);
    }
    if (!scb->pending_syncs.empty()) {
        SmSyncJob jobs[12];
        uint32_t njobs = 0;
        auto flush_jobs = [&]() { if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; } };
        size_t w = 0;
        for (size_t i = 0; i < scb->pending_syncs.size(); ++i) {
            auto e = scb->pending_syncs[i];
            SmImage* img = e.img;
            if (!img) continue;
            bool keep_col = false, keep_stn = false;
            for (size_t idx = 0; idx < rp->attachments.size() && idx < fb->attachments.size(); ++idx) {
                SmImageView* iv = fb->attachments[idx];
                if (!iv || iv->image != img) continue;
                uint32_t lay = (img->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
                VkImageLayout il = rp->attachments[idx].initialLayout;
                if (e.mip == iv->base_mip && e.layer == lay && !sm_layout_needs_image_sync(il)) {
                    if (e.color && rp->attachments[idx].storeOp == VK_ATTACHMENT_STORE_OP_STORE) keep_col = true;
                    if (e.stencil && is_depth_format(rp->attachments[idx].format) &&
                        rp->attachments[idx].stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE) keep_stn = true;
                }
            }
            uint32_t mw = std::max(1u, img->extent.width >> e.mip);
            uint32_t mh = std::max(1u, img->extent.height >> e.mip);
            if (e.color && !keep_col && img->real_img && img->attach_buf) {
                if (njobs >= 12) flush_jobs();
                jobs[njobs++] = {img->attach_buf, img->real_img, mw, mh, e.mip, e.layer, e.layout, img->image_type == VK_IMAGE_TYPE_3D};
                e.color = false;
            }
            if (e.stencil && !keep_stn && img->real_stencil_img && img->stencil_buf) {
                if (njobs >= 12) flush_jobs();
                jobs[njobs++] = {img->stencil_buf, img->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                e.stencil = false;
            }
            if (e.color || e.stencil) scb->pending_syncs[w++] = e;
        }
        scb->pending_syncs.resize(w);
        flush_jobs();
    }

    // Clear or Load ALL attachments across all subpasses (not just subpass 0!)
    uint32_t clr_slot = 0;
    for (size_t idx = 0; idx < rp->attachments.size() && idx < fb->attachments.size(); ++idx) {
        SmImageView* iv = fb->attachments[idx];
        SmImage* im = iv ? iv->image : nullptr;
        if (!im) continue;
        uint32_t lay = (im->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
        constexpr VkAttachmentLoadOp kLoadNone = (VkAttachmentLoadOp)1000400000;
        if (is_depth_format(rp->attachments[idx].format)) {
            if (!dep_img) dep_img = im;
            if (rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR && bi->clearValueCount > (uint32_t)idx) {
                clear_mask |= 256u;
                clear_depth = bi->pClearValues[idx].depthStencil.depth;
                im->attach_mip = (int32_t)iv->base_mip;
                im->attach_layer = (int32_t)lay;
                im->real_img_dirty_external = false;
                sm_cancel_pending_sync(scb, im, true, false);
            } else if ((rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || rp->attachments[idx].loadOp == kLoadNone) && !att_same_cb[idx] && im->real_img) {
                bool resident_ok = (!im->is_aliased && !(im->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                                    im->attach_dirty && im->attach_mip == (int32_t)iv->base_mip &&
                                    im->attach_layer == (int32_t)lay && !im->real_img_dirty_external &&
                                    scb->dev->recording_gfx_cbs.load(std::memory_order_relaxed) <= 1);
                if (!resident_ok) sm_sync_image_to_attach(scb, im, rp->attachments[idx].initialLayout, iv->base_mip, lay);
                else im->real_img_dirty_external = false;
            } else {
                im->attach_mip = (int32_t)iv->base_mip;
                im->attach_layer = (int32_t)lay;
                if (rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                    im->real_img_dirty_external = false;
                    sm_cancel_pending_sync(scb, im, true, false);
                }
            }
            if (im->has_stencil) {
                if (rp->attachments[idx].stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR && bi->clearValueCount > (uint32_t)idx) {
                    clear_mask |= 1024u;
                    clear_stencil = bi->pClearValues[idx].depthStencil.stencil & 0xFFu;
                    im->stencil_mip = (int32_t)iv->base_mip;
                    im->stencil_layer = (int32_t)lay;
                    sm_cancel_pending_sync(scb, im, false, true);
                } else if ((rp->attachments[idx].stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD || rp->attachments[idx].stencilLoadOp == kLoadNone) &&
                           (!im->stencil_dirty || im->stencil_mip != (int32_t)iv->base_mip || im->stencil_layer != (int32_t)lay) &&
                           im->real_stencil_img) {
                    sm_sync_image_to_stencil(scb, im, rp->attachments[idx].initialLayout, iv->base_mip, lay);
                } else {
                    im->stencil_mip = (int32_t)iv->base_mip;
                    im->stencil_layer = (int32_t)lay;
                    if (rp->attachments[idx].stencilLoadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                        sm_cancel_pending_sync(scb, im, false, true);
                }
            }
        } else if (clr_slot < SM_MAX_MRT) {
            col_imgs[clr_slot] = im;
            if (rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR && bi->clearValueCount > (uint32_t)idx) {
                clear_mask |= (1u << clr_slot);
                pack_clear_words(bi->pClearValues[idx].color, im->format, clear_words[clr_slot]);
                im->attach_mip = (int32_t)iv->base_mip;
                im->attach_layer = (int32_t)lay;
                im->real_img_dirty_external = false;
                sm_cancel_pending_sync(scb, im, true, false);
            } else if ((rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || rp->attachments[idx].loadOp == kLoadNone) &&
                       (!im->is_swapchain || im->real_layout_inited) && !att_same_cb[idx] && im->real_img) {
                bool resident_ok = (!im->is_aliased && !im->is_swapchain && !(im->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                                    im->attach_dirty && im->attach_mip == (int32_t)iv->base_mip &&
                                    im->attach_layer == (int32_t)lay && !im->real_img_dirty_external &&
                                    scb->dev->recording_gfx_cbs.load(std::memory_order_relaxed) <= 1);
                if (!resident_ok) sm_sync_image_to_attach(scb, im, rp->attachments[idx].initialLayout, iv->base_mip, lay);
                else im->real_img_dirty_external = false;
            } else {
                im->attach_mip = (int32_t)iv->base_mip;
                im->attach_layer = (int32_t)lay;
                if (rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                    im->real_img_dirty_external = false;
                    sm_cancel_pending_sync(scb, im, true, false);
                }
            }
            clr_slot++;
        }
    }
    SM_XRAY("BeginRenderPass(%ux%u, nc=%u, fmt0=%d, dep=%d, cmask=0x%x)",
            fb->width, fb->height, rp->color_attach_count,
            col_imgs[0] ? (int)col_imgs[0]->format : -1,
            dep_img ? (int)dep_img->format : -1, clear_mask);
    sm_begin_pass_clear_mrt(scb, col_imgs, dep_img, fb->width, fb->height, clear_mask, clear_words, clear_depth, clear_stencil);
    sm_sync_subpass_inputs(scb);
}

static VKAPI_ATTR void VKAPI_CALL sm_CmdEndRenderPass(VkCommandBuffer cb) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    sm_resolve_subpass_attachments(scb);
    if (scb->cur_rp && scb->cur_fb) {
        bool is_multiview = (scb->cur_view_mask != 0u);
        SmSyncJob jobs[12];
        uint32_t njobs = 0;
        for (size_t idx = 0; idx < scb->cur_rp->attachments.size() && idx < scb->cur_fb->attachments.size(); ++idx) {
            SmImageView* iv = scb->cur_fb->attachments[idx];
            SmImage* im = iv ? iv->image : nullptr;
            if (!im) continue;
            if (is_multiview && im->array_layers > 1) continue; // already synced per-view layer in draw fan-out
            uint32_t mip = iv->base_mip;
            uint32_t lay = (im->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
            uint32_t mw = std::max(1u, im->extent.width >> mip), mh = std::max(1u, im->extent.height >> mip);
            VkImageLayout fl = scb->cur_rp->attachments[idx].finalLayout;
            bool store_ok = (scb->cur_rp->attachments[idx].storeOp == VK_ATTACHMENT_STORE_OP_STORE);
            bool readable = ((im->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0) ||
                            (im->usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) ||
                            im->is_aliased || im->array_layers > 1 || im->mip_levels > 1 || im->image_type == VK_IMAGE_TYPE_3D;
            if (is_depth_format(scb->cur_rp->attachments[idx].format)) {
                bool sstore = (scb->cur_rp->attachments[idx].stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE);
                bool want_d = im->real_img && im->attach_buf && im->attach_dirty && store_ok && readable;
                bool want_s = scb->pass_wrote_stn && sstore && im->has_stencil && im->stencil_buf && im->real_stencil_img;
                if (sm_layout_needs_image_sync(fl)) {
                    if (want_d && !im->linear_aliased && njobs < 12) { sm_cancel_pending_sync(scb, im, true, false); jobs[njobs++] = {im->attach_buf, im->real_img, mw, mh, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}; }
                    else if (want_d && im->linear_aliased) { sm_mark_pending_sync(scb, im, true, false, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); }
                    if (want_s && njobs < 12) { sm_cancel_pending_sync(scb, im, false, true); jobs[njobs++] = {im->stencil_buf, im->real_stencil_img, mw, mh, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}; }
                } else if (want_d || want_s) {
                    sm_mark_pending_sync(scb, im, want_d, want_s, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                }
                if (!store_ok && !im->linear_aliased && !sm_has_pending_sync(scb, im, mip, lay, false))
                    im->attach_dirty = false;
                if (!sstore && !sm_has_pending_sync(scb, im, mip, lay, true))
                    im->stencil_dirty = false;
            } else {
                if (!im->is_swapchain && im->real_img && im->attach_buf && im->attach_dirty && store_ok && readable) {
                    if (sm_layout_needs_image_sync(fl) && !im->linear_aliased && njobs < 12) {
                        sm_cancel_pending_sync(scb, im, true, false);
                        jobs[njobs++] = {im->attach_buf, im->real_img, mw, mh, mip, lay, fl, im->image_type == VK_IMAGE_TYPE_3D};
                    } else {
                        sm_mark_pending_sync(scb, im, true, false, mip, lay, fl);
                    }
                } else {
                    if (!store_ok && !im->linear_aliased && !sm_has_pending_sync(scb, im, mip, lay, false))
                        im->attach_dirty = false;
                    if (!im->is_swapchain && g_sm_prof_en)
                        g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        sm_sync_attaches_batch(scb, jobs, njobs);
    }
    scb->in_render_pass = false;
    scb->cur_view_mask = 0;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateRenderPass2(
        VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* a, VkRenderPass* out) {
    auto* rp = new SmRenderPass();
    for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
        VkAttachmentDescription ad{};
        ad.flags = ci->pAttachments[i].flags;
        ad.format = ci->pAttachments[i].format;
        ad.samples = ci->pAttachments[i].samples;
        ad.loadOp = ci->pAttachments[i].loadOp;
        ad.storeOp = ci->pAttachments[i].storeOp;
        ad.stencilLoadOp = ci->pAttachments[i].stencilLoadOp;
        ad.stencilStoreOp = ci->pAttachments[i].stencilStoreOp;
        ad.initialLayout = ci->pAttachments[i].initialLayout;
        ad.finalLayout = ci->pAttachments[i].finalLayout;
        rp->attachments.push_back(ad);
    }
    rp->subpasses.resize(ci->subpassCount);
    for (uint32_t s = 0; s < ci->subpassCount; ++s) {
        const auto& sp = ci->pSubpasses[s];
        auto& dst = rp->subpasses[s];
        dst.view_mask = sp.viewMask;
        dst.color_attach_count = std::min(sp.colorAttachmentCount, SM_MAX_MRT);
        for (uint32_t i = 0; i < dst.color_attach_count; ++i) {
            if (sp.pColorAttachments && sp.pColorAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.color_attach_idxs[i] = (int)sp.pColorAttachments[i].attachment;
            if (sp.pResolveAttachments && sp.pResolveAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.resolve_attach_idxs[i] = (int)sp.pResolveAttachments[i].attachment;
        }
        if (sp.pDepthStencilAttachment && sp.pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED)
            dst.depth_attach_idx = (int)sp.pDepthStencilAttachment->attachment;
        for (uint32_t i = 0; i < sp.inputAttachmentCount && sp.pInputAttachments; ++i) {
            if (sp.pInputAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.input_attach_idxs.push_back((int)sp.pInputAttachments[i].attachment);
        }
    }
    if (!rp->subpasses.empty()) {
        rp->color_attach_count = rp->subpasses[0].color_attach_count;
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) rp->color_attach_idxs[i] = rp->subpasses[0].color_attach_idxs[i];
        rp->depth_attach_idx = rp->subpasses[0].depth_attach_idx;
    }
    (void)d; (void)a;
    *out = to_h<VkRenderPass>(rp);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBeginRenderPass2(VkCommandBuffer cb, const VkRenderPassBeginInfo* bi, const VkSubpassBeginInfo*) {
    sm_CmdBeginRenderPass(cb, bi, VK_SUBPASS_CONTENTS_INLINE);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo*) {
    sm_CmdEndRenderPass(cb);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdNextSubpass(VkCommandBuffer cb, VkSubpassContents);
static VKAPI_ATTR void VKAPI_CALL sm_CmdNextSubpass2(VkCommandBuffer cb, const VkSubpassBeginInfo*, const VkSubpassEndInfo*) {
    sm_CmdNextSubpass(cb, VK_SUBPASS_CONTENTS_INLINE);
}

// VK_KHR_dynamic_rendering (supports up to 4 MRT Color Attachments + HDR + Mip/Layer Views!)
static VKAPI_ATTR void VKAPI_CALL sm_CmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo* ri) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary && ri) {
        SmSecCmd c{};
        c.type = SmSecCmd::BEGIN_REND;
        uint32_t nc = (ri->pColorAttachments) ? ri->colorAttachmentCount : 0u;
        uint32_t has_dep = (ri->pDepthAttachment != nullptr) ? 1u : 0u;
        uint32_t has_stn = (ri->pStencilAttachment != nullptr) ? 1u : 0u;
        c.u[0] = nc; c.u[1] = has_dep; c.u[2] = has_stn;
        size_t sz = sizeof(VkRenderingInfo) + nc * sizeof(VkRenderingAttachmentInfo) +
                    (has_dep + has_stn) * sizeof(VkRenderingAttachmentInfo);
        c.blob.resize(sz);
        size_t off = 0;
        memcpy(c.blob.data() + off, ri, sizeof(VkRenderingInfo)); off += sizeof(VkRenderingInfo);
        if (nc > 0) { memcpy(c.blob.data() + off, ri->pColorAttachments, nc * sizeof(VkRenderingAttachmentInfo)); off += nc * sizeof(VkRenderingAttachmentInfo); }
        if (has_dep) { memcpy(c.blob.data() + off, ri->pDepthAttachment, sizeof(VkRenderingAttachmentInfo)); off += sizeof(VkRenderingAttachmentInfo); }
        if (has_stn) { memcpy(c.blob.data() + off, ri->pStencilAttachment, sizeof(VkRenderingAttachmentInfo)); }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!scb->has_gfx_rp) {
        scb->has_gfx_rp = true;
        scb->dev->recording_gfx_cbs.fetch_add(1, std::memory_order_relaxed);
    }
    sm_flush_draw_batch(scb);
    scb->in_render_pass = false;
    scb->in_dyn_rendering = true;
    scb->cur_view_mask = ri->viewMask;
    scb->cur_view_index = 0;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
        scb->dyn_col_imgs[i] = nullptr; scb->dyn_col_views[i] = nullptr; scb->dyn_res_imgs[i] = nullptr;
        scb->dyn_col_store[i] = true; scb->pass_wrote_col[i] = false;
    }
    const bool dyn_resuming   = ((ri->flags & VK_RENDERING_RESUMING_BIT) != 0);
    const bool dyn_suspending = ((ri->flags & VK_RENDERING_SUSPENDING_BIT) != 0);
    constexpr VkAttachmentLoadOp kDynLoadNone = (VkAttachmentLoadOp)1000400000;
    scb->dyn_suspending = dyn_suspending;
    scb->dyn_dep_store = true; scb->dyn_stn_store = true;
    scb->pass_wrote_dep = false; scb->pass_wrote_stn = false;
    scb->last_draw_pipe = nullptr;
    scb->dyn_col_count = 0;
    scb->dyn_dep_img = nullptr;
    scb->dyn_dep_view = nullptr;
    scb->dyn_w = ri->renderArea.offset.x + ri->renderArea.extent.width;
    scb->dyn_h = ri->renderArea.offset.y + ri->renderArea.extent.height;

    uint32_t clear_words[SM_MAX_MRT][4] = {{0}};
    uint32_t clear_mask = 0u; // v0.7: VisBuf & tile_counts are invariant-clean via self-clearing!
    float clear_depth = 1.0f;
    uint32_t clear_stencil = 0u;
    bool got_dim = false;

    // 1. Bind attachment views/images and record same-CB pending-sync freshness before flushing
    uint32_t nc = std::min(ri->colorAttachmentCount, SM_MAX_MRT);
    scb->dyn_col_count = nc;
    bool has_col_same_cb[SM_MAX_MRT] = {false};
    uint32_t col_eff_mip[SM_MAX_MRT] = {0};
    uint32_t col_eff_lay[SM_MAX_MRT] = {0};
    VkImageLayout col_layout[SM_MAX_MRT] = {VK_IMAGE_LAYOUT_UNDEFINED};
    for (uint32_t i = 0; i < nc; ++i) {
        if (ri->pColorAttachments && ri->pColorAttachments[i].imageView != VK_NULL_HANDLE) {
            auto* iv = from_h<SmImageView>(ri->pColorAttachments[i].imageView);
            scb->dyn_col_views[i] = iv;
            scb->dyn_col_imgs[i] = iv->image;
            scb->dyn_col_store[i] = dyn_suspending || (ri->pColorAttachments[i].storeOp == VK_ATTACHMENT_STORE_OP_STORE);
            if (ri->pColorAttachments[i].resolveImageView != VK_NULL_HANDLE) {
                scb->dyn_res_imgs[i] = from_h<SmImageView>(ri->pColorAttachments[i].resolveImageView)->image;
            }
            if (scb->dyn_col_imgs[i]) {
                auto* ci_img = scb->dyn_col_imgs[i];
                if (!got_dim) {
                    scb->dyn_w = std::max(1u, ci_img->extent.width >> iv->base_mip);
                    scb->dyn_h = std::max(1u, ci_img->extent.height >> iv->base_mip);
                    got_dim = true;
                }
                col_eff_mip[i] = iv->base_mip;
                col_eff_lay[i] = (ci_img->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
                col_layout[i]  = ri->pColorAttachments[i].imageLayout;
                has_col_same_cb[i] = sm_has_pending_sync(scb, ci_img, col_eff_mip[i], col_eff_lay[i]);
            }
        }
    }
    bool has_dep_same_cb = false;
    uint32_t dep_mip = 0, dep_lay = 0;
    VkImageLayout dep_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ri->pDepthAttachment && ri->pDepthAttachment->imageView != VK_NULL_HANDLE) {
        auto* iv = from_h<SmImageView>(ri->pDepthAttachment->imageView);
        scb->dyn_dep_view = iv;
        scb->dyn_dep_img = iv->image;
        scb->dyn_dep_store = dyn_suspending || (ri->pDepthAttachment->storeOp == VK_ATTACHMENT_STORE_OP_STORE);
        if (scb->dyn_dep_img) {
            if (!got_dim) {
                scb->dyn_w = std::max(1u, scb->dyn_dep_img->extent.width >> iv->base_mip);
                scb->dyn_h = std::max(1u, scb->dyn_dep_img->extent.height >> iv->base_mip);
                got_dim = true;
            }
            dep_mip = iv->base_mip;
            dep_lay = iv->base_layer;
            dep_layout = ri->pDepthAttachment->imageLayout;
            has_dep_same_cb = sm_has_pending_sync(scb, scb->dyn_dep_img, dep_mip, dep_lay);
        }
    }
    SmImageView* stn_iv = nullptr;
    VkImageLayout stn_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool has_stn_same_cb = false;
    if (ri->pStencilAttachment && ri->pStencilAttachment->imageView != VK_NULL_HANDLE) {
        scb->dyn_stn_store = dyn_suspending || (ri->pStencilAttachment->storeOp == VK_ATTACHMENT_STORE_OP_STORE);
        stn_iv = from_h<SmImageView>(ri->pStencilAttachment->imageView);
        stn_layout = ri->pStencilAttachment->imageLayout;
        if (!scb->dyn_dep_img) {
            scb->dyn_dep_view = stn_iv;
            scb->dyn_dep_img = stn_iv->image;
            if (!got_dim && scb->dyn_dep_img) {
                scb->dyn_w = std::max(1u, scb->dyn_dep_img->extent.width >> stn_iv->base_mip);
                scb->dyn_h = std::max(1u, scb->dyn_dep_img->extent.height >> stn_iv->base_mip);
                got_dim = true;
            }
        }
        if (scb->dyn_dep_img) {
            scb->dyn_dep_img->has_stencil = true;
            has_stn_same_cb = sm_has_pending_sync(scb, scb->dyn_dep_img, stn_iv->base_mip, stn_iv->base_layer, true);
        }
    }

    // 2. Flush pending RT->image syncs BEFORE LOAD_OP_LOAD so aliased heap views, bindless
    //    G-Buffer/Shadow/Depth textures, and read-only/feedback attachments always see fresh real_img!
    if (!scb->pending_syncs.empty()) {
        SmSyncJob jobs[12];
        uint32_t njobs = 0;
        auto flush_jobs = [&]() { if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; } };
        size_t w = 0;
        for (size_t i = 0; i < scb->pending_syncs.size(); ++i) {
            auto e = scb->pending_syncs[i];
            SmImage* img = e.img;
            if (!img) continue;
            bool keep_col = false;
            bool keep_stn = false;
            if (img == scb->dyn_dep_img) {
                if (e.color && ri->pDepthAttachment && ri->pDepthAttachment->imageView != VK_NULL_HANDLE &&
                    e.mip == dep_mip && e.layer == dep_lay && !sm_layout_needs_image_sync(dep_layout)) {
                    keep_col = true;
                }
                if (e.stencil && stn_iv &&
                    e.mip == stn_iv->base_mip && e.layer == stn_iv->base_layer && !sm_layout_needs_image_sync(stn_layout)) {
                    keep_stn = true;
                }
            }
            for (uint32_t r = 0; !keep_col && r < scb->dyn_col_count && r < SM_MAX_MRT; ++r) {
                if (img == scb->dyn_col_imgs[r] && e.color &&
                    e.mip == col_eff_mip[r] && e.layer == col_eff_lay[r] && !sm_layout_needs_image_sync(col_layout[r])) {
                    keep_col = true;
                }
            }
            uint32_t mw = std::max(1u, img->extent.width >> e.mip);
            uint32_t mh = std::max(1u, img->extent.height >> e.mip);
            if (e.color && !keep_col && img->real_img && img->attach_buf) {
                if (njobs >= 12) flush_jobs();
                jobs[njobs++] = {img->attach_buf, img->real_img, mw, mh, e.mip, e.layer, e.layout, img->image_type == VK_IMAGE_TYPE_3D};
                e.color = false;
            }
            if (e.stencil && !keep_stn && img->real_stencil_img && img->stencil_buf) {
                if (njobs >= 12) flush_jobs();
                jobs[njobs++] = {img->stencil_buf, img->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                e.stencil = false;
            }
            if (e.color || e.stencil) scb->pending_syncs[w++] = e;
        }
        scb->pending_syncs.resize(w);
        flush_jobs();
    }

    // 3. Apply per-attachment loadOp (CLEAR / LOAD / DONT_CARE).
    //    On LOAD_OP_LOAD, always pull from authoritative real_img whenever !has_same_cb_sync
    //    (thread-safe across parallel CB recording, compute writes, and aliased placed-resource heaps!).
    for (uint32_t i = 0; i < nc; ++i) {
        auto* ci_img = scb->dyn_col_imgs[i];
        auto* iv = scb->dyn_col_views[i];
        if (!ci_img || !iv) continue;
        VkFormat eff_fmt = (iv->format != VK_FORMAT_UNDEFINED) ? iv->format : ci_img->format;
        VkAttachmentLoadOp eff_lo = dyn_resuming ? VK_ATTACHMENT_LOAD_OP_LOAD : ri->pColorAttachments[i].loadOp;
        if (eff_lo == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            clear_mask |= (1u << i);
            pack_clear_words(ri->pColorAttachments[i].clearValue.color, eff_fmt, clear_words[i]);
            ci_img->attach_mip = (int32_t)col_eff_mip[i];
            ci_img->attach_layer = (int32_t)col_eff_lay[i];
            ci_img->real_img_dirty_external = false;
            sm_cancel_pending_sync(scb, ci_img, true, false);
        } else if ((eff_lo == VK_ATTACHMENT_LOAD_OP_LOAD || eff_lo == kDynLoadNone) &&
                   (!ci_img->is_swapchain || ci_img->real_layout_inited) &&
                   !has_col_same_cb[i] && ci_img->real_img) {
            bool resident_ok = (!dyn_resuming && !ci_img->is_aliased && !ci_img->is_swapchain && !(ci_img->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                                ci_img->attach_dirty && ci_img->attach_mip == (int32_t)col_eff_mip[i] &&
                                ci_img->attach_layer == (int32_t)col_eff_lay[i] && !ci_img->real_img_dirty_external &&
                                scb->dev->recording_gfx_cbs.load(std::memory_order_relaxed) <= 1);
            if (!resident_ok) sm_sync_image_to_attach(scb, ci_img, col_layout[i], col_eff_mip[i], col_eff_lay[i]);
            else ci_img->real_img_dirty_external = false;
        } else {
            ci_img->attach_mip = (int32_t)col_eff_mip[i];
            ci_img->attach_layer = (int32_t)col_eff_lay[i];
            if (eff_lo == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                ci_img->real_img_dirty_external = false;
                sm_cancel_pending_sync(scb, ci_img, true, false);
            }
        }
    }
    if (ri->pDepthAttachment && ri->pDepthAttachment->imageView != VK_NULL_HANDLE && scb->dyn_dep_img) {
        auto* di_img = scb->dyn_dep_img;
        VkAttachmentLoadOp eff_lo = dyn_resuming ? VK_ATTACHMENT_LOAD_OP_LOAD : ri->pDepthAttachment->loadOp;
        if (eff_lo == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            clear_mask |= 256u;
            clear_depth = ri->pDepthAttachment->clearValue.depthStencil.depth;
            di_img->attach_mip = (int32_t)dep_mip;
            di_img->attach_layer = (int32_t)dep_lay;
            di_img->real_img_dirty_external = false;
            sm_cancel_pending_sync(scb, di_img, true, false);
        } else if ((eff_lo == VK_ATTACHMENT_LOAD_OP_LOAD || eff_lo == kDynLoadNone) &&
                   !has_dep_same_cb && di_img->real_img) {
            bool resident_ok = (!dyn_resuming && !di_img->is_aliased && !(di_img->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                                di_img->attach_dirty && di_img->attach_mip == (int32_t)dep_mip &&
                                di_img->attach_layer == (int32_t)dep_lay && !di_img->real_img_dirty_external &&
                                scb->dev->recording_gfx_cbs.load(std::memory_order_relaxed) <= 1);
            if (!resident_ok) sm_sync_image_to_attach(scb, di_img, dep_layout, dep_mip, dep_lay);
            else di_img->real_img_dirty_external = false;
        } else {
            di_img->attach_mip = (int32_t)dep_mip;
            di_img->attach_layer = (int32_t)dep_lay;
            if (eff_lo == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                di_img->real_img_dirty_external = false;
                sm_cancel_pending_sync(scb, di_img, true, false);
            }
        }
    }
    if (stn_iv && scb->dyn_dep_img) {
        bool sub_changed = (scb->dyn_dep_img->stencil_mip != (int32_t)stn_iv->base_mip ||
                            scb->dyn_dep_img->stencil_layer != (int32_t)stn_iv->base_layer);
        VkAttachmentLoadOp eff_lo = dyn_resuming ? VK_ATTACHMENT_LOAD_OP_LOAD : ri->pStencilAttachment->loadOp;
        if (eff_lo == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            clear_mask |= 1024u;
            clear_stencil = ri->pStencilAttachment->clearValue.depthStencil.stencil & 0xFFu;
            scb->dyn_dep_img->stencil_mip = (int32_t)stn_iv->base_mip;
            scb->dyn_dep_img->stencil_layer = (int32_t)stn_iv->base_layer;
            sm_cancel_pending_sync(scb, scb->dyn_dep_img, false, true);
        } else if ((eff_lo == VK_ATTACHMENT_LOAD_OP_LOAD || eff_lo == kDynLoadNone) &&
                   !has_stn_same_cb && (dyn_resuming || !scb->dyn_dep_img->stencil_dirty || sub_changed) &&
                   scb->dyn_dep_img->real_stencil_img) {
            sm_sync_image_to_stencil(scb, scb->dyn_dep_img, stn_layout, stn_iv->base_mip, stn_iv->base_layer);
        } else {
            scb->dyn_dep_img->stencil_mip = (int32_t)stn_iv->base_mip;
            scb->dyn_dep_img->stencil_layer = (int32_t)stn_iv->base_layer;
            if (eff_lo == VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                sm_cancel_pending_sync(scb, scb->dyn_dep_img, false, true);
        }
    }
    if (!got_dim) {
        // Attachmentless UAV-only rendering passes often pass maxFramebuffer renderArea (e.g. 32768x32768);
        // keep within pre-allocated 4096x4096 scratch capacity so vis_buf/tile_bins never explode mid-frame!
        scb->dyn_w = std::min(scb->dyn_w, 4096u);
        scb->dyn_h = std::min(scb->dyn_h, 4096u);
    }
    if (scb->dyn_w == 0) scb->dyn_w = 1;
    if (scb->dyn_h == 0) scb->dyn_h = 1;
    SM_TRACE("BeginRendering(%ux%u, nc=%u, fmt0=%d, mip0=%u, sc0=%d, dep=%d, cmask=0x%x, area=%ux%u)",
             scb->dyn_w, scb->dyn_h, scb->dyn_col_count,
             scb->dyn_col_views[0] ? (int)scb->dyn_col_views[0]->format : -1,
             scb->dyn_col_views[0] ? scb->dyn_col_views[0]->base_mip : 0u,
             scb->dyn_col_imgs[0] ? (int)scb->dyn_col_imgs[0]->is_swapchain : 0,
             scb->dyn_dep_img ? (int)scb->dyn_dep_img->format : -1,
             clear_mask, ri->renderArea.extent.width, ri->renderArea.extent.height);
    SM_XRAY("BeginRendering(%ux%u nc=%u fmts=[%d/%d,%d/%d,%d/%d,%d/%d] lin=[%d,%d] dep=%d stn=%d sc0=%d cmask=0x%x lo0=%d)",
            scb->dyn_w, scb->dyn_h, scb->dyn_col_count,
            scb->dyn_col_imgs[0] ? (int)scb->dyn_col_imgs[0]->format : -1,
            scb->dyn_col_views[0] ? (int)scb->dyn_col_views[0]->format : -1,
            scb->dyn_col_imgs[1] ? (int)scb->dyn_col_imgs[1]->format : -1,
            scb->dyn_col_views[1] ? (int)scb->dyn_col_views[1]->format : -1,
            scb->dyn_col_imgs[2] ? (int)scb->dyn_col_imgs[2]->format : -1,
            scb->dyn_col_views[2] ? (int)scb->dyn_col_views[2]->format : -1,
            scb->dyn_col_imgs[3] ? (int)scb->dyn_col_imgs[3]->format : -1,
            scb->dyn_col_views[3] ? (int)scb->dyn_col_views[3]->format : -1,
            scb->dyn_col_imgs[0] ? (int)scb->dyn_col_imgs[0]->linear_aliased : 0,
            scb->dyn_col_imgs[1] ? (int)scb->dyn_col_imgs[1]->linear_aliased : 0,
            scb->dyn_dep_img ? (int)scb->dyn_dep_img->format : -1,
            (scb->dyn_dep_img && scb->dyn_dep_img->has_stencil) ? 1 : 0,
            scb->dyn_col_imgs[0] ? (int)scb->dyn_col_imgs[0]->is_swapchain : 0,
            clear_mask, (ri->colorAttachmentCount > 0 && ri->pColorAttachments) ? (int)ri->pColorAttachments[0].loadOp : -1);
    sm_begin_pass_clear_mrt(scb, scb->dyn_col_imgs, scb->dyn_dep_img, scb->dyn_w, scb->dyn_h, clear_mask, clear_words, clear_depth, clear_stencil);
}

static VKAPI_ATTR void VKAPI_CALL sm_CmdEndRendering(VkCommandBuffer cb) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::END_REND; scb->sec_cmds.push_back(std::move(c)); return; }
    sm_flush_draw_batch(scb);
    if (scb->in_dyn_rendering) {
        SmSyncJob immediate_jobs[12];
        uint32_t njobs = 0;
        for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) {
            SmImage* col = scb->dyn_col_imgs[i];
            SmImageView* iv = scb->dyn_col_views[i];
            uint32_t mip = iv ? iv->base_mip : 0u;
            uint32_t lay = (col && iv) ? ((col->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer) : 0u;
            if (col) {
                SmImage* res = scb->dyn_res_imgs[i];
                bool readable = ((col->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0) ||
                                (col->usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) ||
                                col->is_aliased || col->array_layers > 1 || col->mip_levels > 1 || col->image_type == VK_IMAGE_TYPE_3D;
                bool mv_already_synced = (scb->cur_view_mask != 0u && col->array_layers > 1);
                if (!mv_already_synced && !col->is_swapchain && col->real_img && col->attach_buf && scb->pass_wrote_col[i] && scb->dyn_col_store[i] && readable) {
                    // v0.7 Lazy Sync: defer attach_buf -> real_img until actually transitioned/sampled/dispatched or CB end!
                    sm_mark_pending_sync(scb, col, true, false, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                } else if (!col->is_swapchain && g_sm_prof_en) {
                    g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
                }
                if (!scb->dyn_suspending && res && col->attach_buf) {
                    sm_ensure_image_attach_buf(scb->dev, res);
                    if (col->format == res->format && col->extent.width == res->extent.width && col->extent.height == res->extent.height) {
                        uint32_t c_st = col->linear_aliased ? col->row_stride_px : col->extent.width;
                        uint32_t r_st = res->linear_aliased ? res->row_stride_px : res->extent.width;
                        uint32_t bpp = sm_format_bpp(col->format);
                        if (c_st == r_st) {
                            emit_compute_barrier(scb);
                            VkDeviceSize csz = col->linear_aliased ? (col->row_pitch_bytes * col->extent.height)
                                                                   : ((VkDeviceSize)col->extent.width * col->extent.height * bpp);
                            VkBufferCopy bc{0, 0, csz};
                            scb->dev->fn.CmdCopyBuffer(scb->real_cb, col->attach_buf, res->attach_buf, 1, &bc);
                            res->attach_dirty = true;
                            if (!res->is_swapchain && res->real_img) {
                                if (res->linear_aliased) sm_sync_attach_to_image(scb, res, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 0);
                                else if (njobs < 12) immediate_jobs[njobs++] = {res->attach_buf, res->real_img, std::max(1u, res->extent.width >> mip), std::max(1u, res->extent.height >> mip), mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                            }
                        } else if (col->linear_aliased && col->real_img && res->is_swapchain) {
                            sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_GENERAL, 0, 0);
                            VkBufferImageCopy bic{};
                            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                            bic.imageExtent = {col->extent.width, col->extent.height, 1};
                            scb->dev->fn.CmdCopyImageToBuffer(scb->real_cb, col->real_img, VK_IMAGE_LAYOUT_GENERAL, res->attach_buf, 1, &bic);
                            res->attach_dirty = true;
                        } else if (col->real_img && res->real_img) {
                            if (col->linear_aliased) sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_GENERAL, 0, 0);
                            VkImageCopy ic{};
                            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, lay, 1};
                            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, lay, 1};
                            ic.extent = {std::max(1u, col->extent.width >> mip), std::max(1u, col->extent.height >> mip), 1};
                            scb->dev->fn.CmdCopyImage(scb->real_cb, col->real_img, VK_IMAGE_LAYOUT_GENERAL, res->real_img, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
                            if (res->linear_aliased) { res->attach_dirty = true; res->real_layout_inited = true; }
                            else sm_sync_image_to_attach(scb, res, VK_IMAGE_LAYOUT_GENERAL, mip, lay);
                        }
                    }
                }
            }
        }
        if (scb->dyn_dep_img) {
            uint32_t dmip = scb->dyn_dep_view ? scb->dyn_dep_view->base_mip : 0u;
            uint32_t dlay = scb->dyn_dep_view ? scb->dyn_dep_view->base_layer : 0u;
            auto* di = scb->dyn_dep_img;
            bool dep_readable = ((di->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0) ||
                                (di->usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) ||
                                di->is_aliased || di->array_layers > 1 || di->mip_levels > 1;
            bool want_d = di->real_img && di->attach_buf && scb->pass_wrote_dep && scb->dyn_dep_store && dep_readable;
            bool want_s = scb->pass_wrote_stn && scb->dyn_stn_store && di->has_stencil && di->stencil_buf && di->real_stencil_img;
            if (want_d || want_s) {
                sm_mark_pending_sync(scb, di, want_d, want_s, dmip, dlay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }
        }
        sm_sync_attaches_batch(scb, immediate_jobs, njobs);
    }
    scb->in_dyn_rendering = false;
    scb->dyn_suspending = false;
    scb->cur_view_mask = 0;
}

static void sm_replay_push_descs(SmDevice* dev, VkCommandBuffer real_cb, VkPipelineLayout layout, uint32_t set, SmPushDescSet& pds) {
    if (!pds.active || pds.writes.empty() || !dev->fn.CmdPushDescriptorSetKHR) return;
    for (size_t i = 0; i < pds.writes.size(); ++i) {
        pds.writes[i].pBufferInfo      = pds.bufs[i].empty() ? nullptr : pds.bufs[i].data();
        pds.writes[i].pImageInfo       = pds.imgs[i].empty() ? nullptr : pds.imgs[i].data();
        pds.writes[i].pTexelBufferView = pds.bvs[i].empty()  ? nullptr : pds.bvs[i].data();
    }
    dev->fn.CmdPushDescriptorSetKHR(real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, set,
                                    (uint32_t)pds.writes.size(), pds.writes.data());
}

static uint32_t sm_pack_stencil_cfg(const VkStencilOpState& st) {
    return ((uint32_t)st.compareOp & 7u) |
           (((uint32_t)st.failOp & 7u) << 3u) |
           (((uint32_t)st.passOp & 7u) << 6u) |
           (((uint32_t)st.depthFailOp & 7u) << 9u) |
           ((st.compareMask & 0xFFu) << 16u) |
           ((st.writeMask & 0xFFu) << 24u);
}

struct SmBinPC {
    uint32_t tri_count, vstride, w, h, tx, ty, max_tpt, flags;
    float vp_x, vp_y, vp_w, vp_h, vp_min_d, vp_max_d;
    int32_t sx0, sy0, sx1, sy1;
    uint32_t tris_per_inst, verts_per_inst, extra_vert_base, extra_tri_base;
    float depth_bias_const, depth_bias_slope, depth_bias_clamp, line_width;
    uint32_t clip_vert_base, tri_setup_base;
    uint32_t flags2;
    float min_db, max_db;
    uint32_t clip_cull_slot;
};
static_assert(sizeof(SmBinPC) == 128, "SmBinPC must match 128B BinParams push constant block");

struct SmFinePC {
    uint32_t w, h, tx, max_tpt, flags, ty;
    uint32_t peel_mode, active_base;
    float min_db, max_db;
    uint32_t flags2, meta_idx;
    uint32_t stn_front_cfg = 0u, stn_back_cfg = 0u, stn_refs = 0u, stn_flags = 0u;
};
static_assert(sizeof(SmFinePC) == 64, "SmFinePC must match 64B FineParams push constant block");

static bool sm_pack_bindless_mat_entry(SmDevice* dev, SmCommandBuffer* scb, const SmPipeline* pipe, SmBindlessMatEntry& out) {
    const bool has_fs_bl = (pipe && pipe->fs_bindless_ok && !pipe->fs_bindless_slots.empty());
    const bool has_vs_bl = (pipe && pipe->vs_bindless_ok && !pipe->vs_bindless_slots.empty());
    if (!has_fs_bl && !has_vs_bl) {
        memset(&out, 0, sizeof(SmBindlessMatEntry));
        uint32_t dlo = (uint32_t)(dev->rast.dummy_buf_bda & 0xFFFFFFFFULL);
        uint32_t dhi = (uint32_t)(dev->rast.dummy_buf_bda >> 32u);
        for (uint32_t k = 0; k < SM_BINDLESS_MAX_UBOS; ++k) {
            out.ubo_lo[k] = dlo; out.ubo_hi[k] = dhi;
            out.vs_ubo_lo[k] = dlo; out.vs_ubo_hi[k] = dhi;
        }
        return true;
    }

    // v1.3f/v1.9 Lock-free per-CB MRU cache: skips dev->mtx + hash lookups whenever pipe & bound sets/dyn-offs match!
    uint32_t bl_smask = (has_fs_bl ? pipe->fs_bindless_set_mask : 0u) |
                        (has_vs_bl ? pipe->vs_bindless_set_mask : 0u);
    if (has_fs_bl) {
        for (const auto& sl : pipe->fs_bindless_slots)
            if (sl.set < 32u) bl_smask |= (1u << sl.set);
    }
    bool can_mru = ((bl_smask & ~0xFu) == 0u);
    if (can_mru) {
        for (uint32_t s = 0; s < 4u; ++s) {
            if ((bl_smask & (1u << s)) && scb->gfx_push_descs[s].active) { can_mru = false; break; }
        }
    }
    uint64_t cur_gen = dev->ds_res_gen.load(std::memory_order_acquire);
    if (can_mru && scb->mat_mru_gen == cur_gen && scb->mat_mru_pipe == pipe &&
        scb->mat_mru_set_mask == (scb->gfx_set_mask & bl_smask)) {
        bool hit = true;
        for (uint32_t s = 0; s < 4u && hit; ++s) {
            if (!(bl_smask & (1u << s)) || !(scb->gfx_set_mask & (1u << s))) continue;
            if (scb->mat_mru_sets[s] != scb->gfx_sets[s] || scb->mat_mru_dyn_cnt[s] != scb->gfx_dyn_counts[s]) { hit = false; break; }
            uint32_t dc = std::min(scb->gfx_dyn_counts[s], 8u);
            for (uint32_t k = 0; k < dc; ++k) {
                if (scb->mat_mru_dyn_offs[s][k] != scb->gfx_dyn_offs[s][k]) { hit = false; break; }
            }
        }
        if (hit) {
            memcpy(&out, &scb->mat_mru_entry, has_vs_bl ? sizeof(SmBindlessMatEntry) : offsetof(SmBindlessMatEntry, vs_ubo_lo));
            return scb->mat_mru_ok;
        }
    }

    memset(&out, 0, has_vs_bl ? sizeof(SmBindlessMatEntry) : offsetof(SmBindlessMatEntry, vs_ubo_lo));
    uint32_t dlo = (uint32_t)(dev->rast.dummy_buf_bda & 0xFFFFFFFFULL);
    uint32_t dhi = (uint32_t)(dev->rast.dummy_buf_bda >> 32u);
    for (uint32_t k = 0; k < SM_BINDLESS_MAX_UBOS; ++k) {
        out.ubo_lo[k] = dlo; out.ubo_hi[k] = dhi;
        if (has_vs_bl) { out.vs_ubo_lo[k] = dlo; out.vs_ubo_hi[k] = dhi; }
    }

    bool need_lock = false;
    if (has_fs_bl) {
        for (const auto& sl : pipe->fs_bindless_slots) {
            if (sl.set < 16u && (scb->gfx_set_mask & (1u << sl.set))) { need_lock = true; break; }
        }
    }
    if (!need_lock && has_vs_bl) {
        for (const auto& sl : pipe->vs_bindless_slots) {
            if (sl.set < 16u && (scb->gfx_set_mask & (1u << sl.set))) { need_lock = true; break; }
        }
    }
    std::unique_lock<std::mutex> lk(dev->mtx, std::defer_lock);
    if (need_lock) lk.lock();

    auto find_res_rec = [&](uint32_t set, uint32_t binding) -> const SmDsResourceRec* {
        if (set >= 16u) return nullptr;
        if (scb->gfx_set_mask & (1u << set)) {
            auto it = dev->ds_res_bindings.find(sm_ds_bind_key(scb->gfx_sets[set], binding));
            if (it != dev->ds_res_bindings.end() && sm_res_rec_alive_locked(dev, it->second)) return &it->second;
        } else if (scb->gfx_push_descs[set].active) {
            const auto& pd = scb->gfx_push_descs[set];
            for (size_t k = 0; k < pd.writes.size() && k < pd.recs.size(); ++k) {
                if (pd.writes[k].dstBinding == binding && pd.writes[k].dstArrayElement == 0u) return &pd.recs[k];
            }
        }
        return nullptr;
    };

    bool ok = true;
    if (has_fs_bl) {
        for (const auto& sl : pipe->fs_bindless_slots) {
            const SmDsResourceRec* rec = find_res_rec(sl.set, sl.binding);
            if (!rec) continue;
            if (sl.kind == SM_BL_COMBINED_2D && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                out.res_idx[sl.slot_idx] = rec->bl_tex_idx;
            } else if (sl.kind == SM_BL_IMG_2D && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                out.res_idx[sl.slot_idx] = rec->bl_img_idx;
            } else if (sl.kind == SM_BL_IMG_3D && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                out.res_idx[sl.slot_idx] = rec->bl_img3d_idx;
            } else if (sl.kind == SM_BL_IMG_CUBE && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                out.res_idx[sl.slot_idx] = rec->bl_cube_idx;
            } else if (sl.kind == SM_BL_IMG_CUBEARR && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                out.res_idx[sl.slot_idx] = rec->bl_cubearr_idx;
            } else if (sl.kind == SM_BL_SAMPLER && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                out.res_idx[sl.slot_idx] = rec->bl_samp_idx;
            } else if ((sl.kind == SM_BL_TBUF_F || sl.kind == SM_BL_TBUF_U || sl.kind == SM_BL_TBUF_I) && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                uint8_t exp_k = (sl.kind == SM_BL_TBUF_U) ? 1u : ((sl.kind == SM_BL_TBUF_I) ? 2u : 0u);
                out.res_idx[sl.slot_idx] = (rec->real_bview != VK_NULL_HANDLE && rec->bl_tbuf_kind == exp_k) ? rec->bl_tbuf_idx : 0u;
            } else if (sl.kind == SM_BL_UBO_BDA && sl.slot_idx < SM_BINDLESS_MAX_UBOS) {
                if (rec->real_buf != VK_NULL_HANDLE && rec->bda_addr == 0) { ok = false; break; }
                uint64_t off = rec->base_off;
                if (rec->bda_addr != 0 && sl.dyn_slot != 0xFFFFFFFFu &&
                    (scb->gfx_set_mask & (1u << sl.set)) && sl.dyn_slot < scb->gfx_dyn_counts[sl.set]) {
                    off += scb->gfx_dyn_offs[sl.set][sl.dyn_slot];
                }
                uint64_t avail = (rec->bda_addr != 0 && off < rec->buf_size) ? (rec->buf_size - off) : 0ULL;
                if (rec->range != VK_WHOLE_SIZE && rec->range < avail) avail = rec->range;
                uint64_t min_req = (sl.min_bytes > 0u) ? (uint64_t)sl.min_bytes : 16ULL;
                bool valid_buf = (rec->bda_addr != 0 && avail >= min_req);
                uint64_t addr  = valid_buf ? (rec->bda_addr + off) : dev->rast.dummy_buf_bda;
                uint32_t cnt16 = valid_buf ? (uint32_t)std::min<uint64_t>(avail >> 4u, 0x3FFFFFFFu) : 0u;
                out.ubo_lo[sl.slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
                out.ubo_hi[sl.slot_idx]  = (uint32_t)(addr >> 32u);
                out.ubo_cnt[sl.slot_idx] = cnt16;
            }
        }
    }
    if (ok && has_vs_bl) {
        for (const auto& sl : pipe->vs_bindless_slots) {
            if (sl.slot_idx >= SM_BINDLESS_MAX_UBOS) continue;
            const SmDsResourceRec* rec = find_res_rec(sl.set, sl.binding);
            if (!rec) continue;
            if (sl.kind == SM_BL_UBO_BDA) {
                if (rec->real_buf != VK_NULL_HANDLE && rec->bda_addr == 0) { ok = false; break; }
                uint64_t off = rec->base_off;
                if (rec->bda_addr != 0 && sl.dyn_slot != 0xFFFFFFFFu &&
                    (scb->gfx_set_mask & (1u << sl.set)) && sl.dyn_slot < scb->gfx_dyn_counts[sl.set]) {
                    off += scb->gfx_dyn_offs[sl.set][sl.dyn_slot];
                }
                uint64_t avail = (rec->bda_addr != 0 && off < rec->buf_size) ? (rec->buf_size - off) : 0ULL;
                if (rec->range != VK_WHOLE_SIZE && rec->range < avail) avail = rec->range;
                uint64_t min_req = (sl.min_bytes > 0u) ? (uint64_t)sl.min_bytes : 16ULL;
                bool valid_buf = (rec->bda_addr != 0 && avail >= min_req);
                uint64_t addr  = valid_buf ? (rec->bda_addr + off) : dev->rast.dummy_buf_bda;
                uint32_t cnt16 = valid_buf ? (uint32_t)std::min<uint64_t>(avail >> 4u, 0xFFFFu) : 0u;
                out.vs_ubo_lo[sl.slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
                out.vs_ubo_hi[sl.slot_idx]  = (uint32_t)(addr >> 32u);
                out.vs_ubo_cnt[sl.slot_idx] = (out.vs_ubo_cnt[sl.slot_idx] & 0xFFFF0000u) | cnt16;
            } else if (sl.kind == SM_BL_TBUF_F || sl.kind == SM_BL_TBUF_U || sl.kind == SM_BL_TBUF_I) {
                uint8_t exp_k = (sl.kind == SM_BL_TBUF_U) ? 1u : ((sl.kind == SM_BL_TBUF_I) ? 2u : 0u);
                uint32_t tidx = (rec->real_bview != VK_NULL_HANDLE && rec->bl_tbuf_kind == exp_k) ? (rec->bl_tbuf_idx & 0xFFFFu) : 0u;
                out.vs_ubo_cnt[sl.slot_idx] = (out.vs_ubo_cnt[sl.slot_idx] & 0x0000FFFFu) | (tidx << 16u);
            }
        }
    }
    if (can_mru) {
        scb->mat_mru_gen = cur_gen;
        scb->mat_mru_pipe = pipe;
        scb->mat_mru_set_mask = scb->gfx_set_mask & bl_smask;
        for (uint32_t s = 0; s < 4u; ++s) {
            scb->mat_mru_sets[s] = scb->gfx_sets[s];
            scb->mat_mru_dyn_cnt[s] = scb->gfx_dyn_counts[s];
            uint32_t dc = std::min(scb->gfx_dyn_counts[s], 8u);
            for (uint32_t k = 0; k < dc; ++k) scb->mat_mru_dyn_offs[s][k] = scb->gfx_dyn_offs[s][k];
        }
        scb->mat_mru_ok = ok;
        memcpy(&scb->mat_mru_entry, &out, has_vs_bl ? sizeof(SmBindlessMatEntry) : offsetof(SmBindlessMatEntry, vs_ubo_lo));
    }
    return ok;
}

static inline uint32_t sm_get_persistent_wgs(const SmDevice* dev = nullptr) {
    if (dev && dev->pd && dev->pd->profile.persistent_wgs >= 16u) {
        return dev->pd->profile.persistent_wgs;
    }
    static const uint32_t kWgs = []() -> uint32_t {
        const char* s = getenv("SMRAST_PERSISTENT_WGS");
        if (s && s[0]) {
            int v = atoi(s);
            if (v >= 16 && v <= 1024) return (uint32_t)v;
        }
        return SM_PERSISTENT_WGS;
    }();
    return kWgs;
}

static inline uint32_t sm_get_pers_mask(const SmDevice* dev = nullptr) {
    if (sm_get_raster_path_mode() == SmRasterPathMode::REFERENCE) return 0u;
    if (dev && dev->pd) return dev->pd->profile.default_pers_mask;
    static const uint32_t kMask = []() -> uint32_t {
        if (getenv("SMRAST_NO_PERSISTENT") != nullptr) return 0u;
        const char* s = getenv("SMRAST_PERS_MASK");
        if (s && s[0]) return (uint32_t)strtoul(s, nullptr, 0);
        return 0x0Bu;
    }();
    return kMask;
}

static inline bool sm_idx_reuse_enabled(const SmDevice* dev, uint32_t slot_idx = 0u) {
    if (sm_get_raster_path_mode() == SmRasterPathMode::REFERENCE) return false;
    static const bool kEnabled = (getenv("SMRAST_NO_IDX_REUSE") == nullptr);
    if (!kEnabled || !dev || !dev->has_bda) return false;
    const auto& S = dev->rast.slot(slot_idx);
    return S.idx_scan_inited &&
           dev->rast.idx_scan_pipe != VK_NULL_HANDLE &&
           dev->rast.bin_bda_pipe != VK_NULL_HANDLE &&
           S.idx_scan_ds != VK_NULL_HANDLE &&
           dev->rast.mega_idx_ptr != nullptr &&
           dev->rast.mega_idx_bda != 0ULL;
}

struct SmIdxScanPC {
    uint32_t mode, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10;
};

// v1.6 Strict-Weak-Order Comparator: coalesces homogeneous VS runs (only invoked when <=1 distinct non-null ind_prep_ds!)
static bool sm_vs_run_less(const SmBatchedDraw& a, const SmBatchedDraw& b) {
    if (a.vs_pipe     != b.vs_pipe)     return a.vs_pipe     < b.vs_pipe;
    if (a.vs_layout   != b.vs_layout)   return a.vs_layout   < b.vs_layout;
    if (a.vs_ds       != b.vs_ds)       return a.vs_ds       < b.vs_ds;
    const SmPipeline* pa = a.vs_owner_pipe;
    const SmPipeline* pb = b.vs_owner_pipe;
    uint32_t uma = pa ? pa->vs_used_set_mask : 0xFFFFFFFFu;
    uint32_t umb = pb ? pb->vs_used_set_mask : 0xFFFFFFFFu;
    if (uma != umb) return uma < umb;
    uint32_t ca = (pa && pa->vs_batched_push_ok ? 1u : 0u) |
                  (pa && pa->vs_batched_dyn_ubo_ok ? 2u : 0u) |
                  ((!pa || pa->vs_uses_push_constants) ? 4u : 0u) |
                  ((pa ? (pa->vs_dyn_ubo_set & 15u) : 0u) << 4u) |
                  ((pa ? (pa->vs_dyn_ubo_slot & 15u) : 0u) << 8u);
    uint32_t cb = (pb && pb->vs_batched_push_ok ? 1u : 0u) |
                  (pb && pb->vs_batched_dyn_ubo_ok ? 2u : 0u) |
                  ((!pb || pb->vs_uses_push_constants) ? 4u : 0u) |
                  ((pb ? (pb->vs_dyn_ubo_set & 15u) : 0u) << 4u) |
                  ((pb ? (pb->vs_dyn_ubo_slot & 15u) : 0u) << 8u);
    if (ca != cb) return ca < cb;
    if (a.sm_set_index != b.sm_set_index) return a.sm_set_index < b.sm_set_index;
    bool bdubo = pa && pa->vs_batched_dyn_ubo_ok;
    for (uint32_t s = 0; s < a.sm_set_index && s < 8u; ++s) {
        if (!(uma & (1u << s))) continue;
        bool ma = (a.app_set_mask & (1u << s)) != 0u;
        bool mb = (b.app_set_mask & (1u << s)) != 0u;
        if (ma != mb) return ma < mb;
        if (ma) {
            if (a.app_sets[s] != b.app_sets[s]) return a.app_sets[s] < b.app_sets[s];
            if (a.app_dyn_cnt[s] != b.app_dyn_cnt[s]) return a.app_dyn_cnt[s] < b.app_dyn_cnt[s];
            for (uint32_t k = 0; k < a.app_dyn_cnt[s]; ++k) {
                if (bdubo && s == pa->vs_dyn_ubo_set && k == pa->vs_dyn_ubo_slot) continue;
                if (a.app_dyn_off[s][k] != b.app_dyn_off[s][k]) return a.app_dyn_off[s][k] < b.app_dyn_off[s][k];
            }
        }
    }
    bool upush = !pa || pa->vs_uses_push_constants;
    bool bpush = pa && pa->vs_batched_push_ok;
    if (upush && !bpush) {
        if (a.push_size != b.push_size) return a.push_size < b.push_size;
        if (a.push_size > 0) {
            int cmp = memcmp(a.push_data, b.push_data, a.push_size);
            if (cmp != 0) return cmp < 0;
        }
    }
    return false;
}

static inline uint32_t sm_alloc_ring_range(std::atomic<uint32_t>& cursor, uint32_t count, uint32_t cap) {
    uint32_t cur = cursor.load(std::memory_order_relaxed);
    for (;;) {
        uint32_t base = cur % cap;
        if (base + count > cap) base = 0u;
        uint32_t next = (base + count) % cap;
        if (cursor.compare_exchange_weak(cur, next, std::memory_order_relaxed, std::memory_order_relaxed))
            return base;
    }
}

static void sm_flush_one_batch(SmCommandBuffer* scb, SmDrawBatch& B) {
    if (!B.active || B.draws.empty()) { B.active = false; B.draws.clear(); return; }
    B.active = false;
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(B.slot_id);
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t K = (uint32_t)B.draws.size();
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint32_t pmask = sm_get_pers_mask(dev);
    const bool pers_mega = (pmask & 0x01u) != 0u;
    const bool pers_fine = (pmask & 0x02u) != 0u;
    const bool pers_fs   = (pmask & 0x04u) != 0u;
    const bool pers_dh   = (pmask & 0x08u) != 0u;
    bool is_single_small = (!B.is_indirect && !B.fs_has_discard && K == 1u && B.draws[0].total_tris <= 24u);
    bool use_mega_pipe   = pers_mega && !is_single_small;
    static const bool kNoDirectDepth = (getenv("SMRAST_NO_DIRECT_DEPTH") != nullptr);
    static const bool kNoVsSort      = (getenv("SMRAST_NO_VS_SORT") != nullptr);
    const bool batch_has_fs = (B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe != VK_NULL_HANDLE);
    const uint32_t fine_dop_chk = (B.fine_rflags >> 4u) & 7u;
    const bool direct_depth_only = (!kNoDirectDepth && sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE &&
                                    !is_single_small && (B.is_indirect || B.accum_tris >= 64u) &&
                                    !batch_has_fs && !B.is_blend_peel && !B.fs_has_discard &&
                                    !B.eff_stest && B.eff_dwrite && B.dep_img != nullptr &&
                                    (!B.dep_img->linear_aliased || B.dep_img->row_stride_px == B.W) &&
                                    (B.fine_rflags & 8u) != 0u && (B.fine_rflags2 & 2048u) == 0u &&
                                    (fine_dop_chk == 1u || fine_dop_chk == 3u || fine_dop_chk == 4u || fine_dop_chk == 6u) &&
                                    (uint64_t)B.W * (uint64_t)B.H <= 16384ULL);
    // v1.7 Check whether native Hopper PTX Fused IndPrep+IdxScan can handle this batch (BDA indirect -> zero ind_prep_ds splits!)
    bool can_hopper_fip = use_mega_pipe && dev->hopper.ready && dev->hopper.fn_fused_ip &&
                          dev->rast.mega_ind_bda_ptr != nullptr && K <= 2048u;
    if (can_hopper_fip && B.is_indirect) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            if (d.ind_w_off != 0xFFFFFFFFu &&
                (d.ind_buf_bda == 0ULL || (d.count_w_off != 0xFFFFFFFFu && d.cnt_buf_bda == 0ULL))) {
                can_hopper_fip = false; break;
            }
        }
    }
    // v1.6/v1.7 Coalesce IndPrep runs AND VS runs (when Hopper BDA FusedIP is active, sort purely by sm_vs_run_less!)
    if (!kNoVsSort && use_mega_pipe && !B.is_blend_peel && K >= 4u &&
        (!batch_has_fs || fine_dop_chk == 1u || fine_dop_chk == 4u)) {
        std::stable_sort(B.draws.begin(), B.draws.end(), [can_hopper_fip](const SmBatchedDraw& a, const SmBatchedDraw& b) {
            if (!can_hopper_fip && a.ind_prep_ds != b.ind_prep_ds) return a.ind_prep_ds < b.ind_prep_ds;
            return sm_vs_run_less(a, b);
        });
        if (!B.is_indirect) {
            uint32_t cv_cur = 0u, ts_cur = 0u;
            for (uint32_t i = 0; i < K; ++i) {
                auto& d = B.draws[i];
                if (d.clip_vert_base != cv_cur) {
                    d.clip_vert_base = cv_cur;
                    reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->clip_vert_base = cv_cur;
                }
                d.tri_setup_base = ts_cur;
                cv_cur += d.total_verts;
                ts_cur += d.total_tris;
            }
        }
    }
    const bool batch_early_stn   = ((B.stn_flags & 1u) != 0u) && !direct_depth_only && batch_has_fs;
    const bool batch_compact_stn = batch_early_stn && ((B.stn_flags & 2u) != 0u) && !B.fs_has_discard &&
                                   ((uint64_t)2u * (uint64_t)B.tx * (uint64_t)B.ty <= (uint64_t)S.cap_active_tiles);
    emit_compute_ready_barrier(scb); // flush any deferred compute/transfer hazard without duplicating draw-end barrier!
    SM_GRAPH("FLUSH_MEGA(cb=%p slot=%u K=%u %ux%u dep=%p ind=%d hasFS=%d peel=%d ddo=%d vp=[%.0f,%.0f,%.0f,%.0f] sc=[%d,%d..%d,%d] ind0=0x%llx+%u cnt0=0x%llx)",
             (void*)scb, B.slot_id, K, B.W, B.H, (void*)B.dep_img, (int)B.is_indirect,
             (int)batch_has_fs, (int)B.fs_has_discard, (int)direct_depth_only,
             B.draws[0].vp.x, B.draws[0].vp.y, B.draws[0].vp.width, B.draws[0].vp.height,
             B.draws[0].sc_x0, B.draws[0].sc_y0, B.draws[0].sc_x1, B.draws[0].sc_y1,
             (unsigned long long)B.draws[0].ind_buf_bda, B.draws[0].ind_w_off, (unsigned long long)B.draws[0].cnt_buf_bda);
    SmXrayGpuScope _xg_bat(scb, B.is_indirect ? 1 : 0, "MegaBatch(K=%u ind=%d peel=%d pers=%d ddo=%d stnc=%d %ux%u tris=%u)",
                           K, (int)B.is_indirect, (int)B.fs_has_discard, (int)use_mega_pipe, (int)direct_depth_only, (int)batch_compact_stn, B.W, B.H, B.accum_tris);
    if (g_sm_prof_en) {
        g_sm_prof.mega_batches.fetch_add(1, std::memory_order_relaxed);
        g_sm_prof.mega_draws_merged.fetch_add(K, std::memory_order_relaxed);
        if (B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok)
            g_sm_prof.bindless_draws.fetch_add(K, std::memory_order_relaxed);
        if (g_sm_diag_en && B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok &&
            (B.fs_owner_pipe->fs_used_set_mask & ~B.fs_owner_pipe->fs_bindless_set_mask) == 0u)
            g_sm_prof.bl_full_set_draws.fetch_add(K, std::memory_order_relaxed);
    }

    // 1. Upload K per-draw Push-Constant + Dynamic-UBO-Offset + Bindless Material metadata entries in 1 contiguous ring slice!
    bool need_fs_mat = (B.fs_owner_pipe && (B.fs_owner_pipe->fs_batched_push_ok ||
                                            B.fs_owner_pipe->fs_batched_dyn_ubo_ok ||
                                            B.fs_owner_pipe->fs_bindless_ok));
    bool any_vs_push = false;
    bool any_vs_bl = false;
    for (uint32_t i = 0; i < K; ++i) {
        const SmPipeline* vp = B.draws[i].vs_owner_pipe;
        if (vp && vp->vs_batched_push_ok) any_vs_push = true;
        if (vp && vp->vs_bindless_ok) any_vs_bl = true;
        if (any_vs_push && any_vs_bl) break;
    }
    bool need_mat_slots = need_fs_mat || any_vs_push || any_vs_bl;
    uint32_t bp_base = 0;
    if (need_mat_slots) {
        bp_base = sm_alloc_ring_range(dev->rast.batch_meta_cursor, K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
        bool copy_push = any_vs_push || (B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_push_ok);
        bool copy_dyn  = (B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_dyn_ubo_ok);
        bool copy_fs_bl = (B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok);
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            if (copy_push && d.push_size > 0)
                memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, d.push_data, std::min(d.push_size, 128u));
            if (copy_dyn)
                dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
            bool copy_vs_bl = (d.vs_owner_pipe && d.vs_owner_pipe->vs_bindless_ok);
            if (copy_vs_bl)
                memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), &d.mat_entry, sizeof(SmBindlessMatEntry));
            else if (copy_fs_bl)
                memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), &d.mat_entry, offsetof(SmBindlessMatEntry, vs_ubo_lo));
        }
        if (B.fs_owner_pipe) {
            if (!B.is_blend_peel && B.fs_has_discard) {
                static const uint32_t kDiscardPeelsColor = []() -> uint32_t {
                    const char* s = getenv("SMRAST_DISCARD_PEELS");
                    if (s && s[0]) { int v = atoi(s); if (v >= 1 && v <= 4) return (uint32_t)v; }
                    return 3u;
                }();
                static const bool kSinglePassPeel = (getenv("SMRAST_NO_SP_PEEL") == nullptr);
                const uint32_t kDP = B.has_col_rt ? kDiscardPeelsColor : std::min(kDiscardPeelsColor, 2u);
                const uint64_t vis_cap_px = (uint64_t)S.cur_w * (uint64_t)S.cur_h;
                if (kSinglePassPeel && kDP <= 3u && ((uint64_t)kDP * (uint64_t)B.W * (uint64_t)B.H <= vis_cap_px)) {
                    reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO))->batch_push_base = bp_base;
                } else {
                    for (int p = 0; p < 4; ++p)
                        reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_peel_slots[p] * sizeof(SmFsParamsUBO))->batch_push_base = bp_base;
                }
            } else {
                reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO))->batch_push_base = bp_base;
            }
        }
    }

    // 2. Pack K SmMegaDrawMeta entries + group homogeneous VS runs for 1-Dispatch Persistent Mega-VS & Mega-Bin!
    struct SmVsRun { uint32_t r0, len, verts, ws_vs_idx; };
    std::vector<SmVsRun> vs_runs;
    uint32_t meta_base = 0;
    uint32_t num_ws_vs_runs = 0;
    bool use_mega_idx_reuse = false;
    if (use_mega_pipe) {
        meta_base = sm_alloc_ring_range(dev->rast.mega_meta_cursor, K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
        const bool can_idx_reuse = sm_idx_reuse_enabled(dev, B.slot_id);
        bool any_idx_elig = false;
        uint32_t idx_elig_tris = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            SmMegaDrawMeta mm{};
            mm.ind_w_off       = d.ind_w_off;
            mm.count_w_off     = d.count_w_off;
            mm.draw_idx        = d.draw_idx;
            mm.vs_ubo_slot     = d.vs_slot;
            mm.indexed         = d.indexed;
            mm.topo_code       = d.topo_code;
            mm.bin_rflags      = d.bin_rflags;
            mm.bin_rflags2     = d.bin_rflags2 | ((B.fs_has_discard || B.is_blend_peel || batch_early_stn) ? 4u : 0u);
            mm.vp_x            = d.vp.x;       mm.vp_y     = d.vp.y;
            mm.vp_w            = d.vp.width;   mm.vp_h     = d.vp.height;
            mm.vp_min_d        = d.vp.minDepth; mm.vp_max_d = d.vp.maxDepth;
            mm.sc_x0           = d.sc_x0;      mm.sc_y0    = d.sc_y0;
            mm.sc_x1           = d.sc_x1;      mm.sc_y1    = d.sc_y1;
            mm.dbias_const     = d.dbias_const; mm.dbias_slope = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
            mm.min_db          = d.min_db;     mm.max_db   = d.max_db;
            mm.total_verts     = d.total_verts;
            mm.total_tris      = d.total_tris;
            mm.tris_per_inst   = std::max(d.tris_per_inst, 1u);
            mm.verts_per_inst  = std::max(d.verts_per_inst, 1u);
            mm.clip_vert_base  = d.clip_vert_base;
            mm.tri_setup_base  = d.tri_setup_base;
            mm.tri_prefix_end  = d.tri_setup_base + d.total_tris;
            mm.vert_prefix_end = d.clip_vert_base + d.total_verts;
            mm.mat_meta_slot   = bp_base + i;
            memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
            if (dev->rast.mega_ind_bda_ptr) {
                dev->rast.mega_ind_bda_ptr[(size_t)(meta_base + i) * 2u + 0u] = d.ind_buf_bda;
                dev->rast.mega_ind_bda_ptr[(size_t)(meta_base + i) * 2u + 1u] = d.cnt_buf_bda;
            }
            if (can_idx_reuse) {
                bool d_elig = (d.indexed != 0u && d.idx_bda != 0ULL && d.idx_type_code != 0u &&
                               d.topo_code <= 2u && !(d.topo_code == 2u && d.idx_prim_restart));
                if (d_elig) { any_idx_elig = true; idx_elig_tris += d.total_tris; }
                SmMegaIdxMeta im{};
                im.idx_bda_lo   = (uint32_t)(d.idx_bda & 0xFFFFFFFFULL);
                im.idx_bda_hi   = (uint32_t)(d.idx_bda >> 32);
                im.idx_byte_off = d.idx_byte_off;
                im.first_index  = d.idx_first;
                im.flags        = ((uint32_t)d.idx_type_code & 3u) | (d.idx_prim_restart ? 4u : 0u) | (d_elig ? 8u : 0u);
                im.min_idx      = 0u;
                im.span         = d.idx_cache_gen;
                im.max_elem     = d.idx_max_elem;
                memcpy(dev->rast.mega_idx_ptr + (meta_base + i), &im, sizeof(SmMegaIdxMeta));
            }
        }
        use_mega_idx_reuse = can_idx_reuse && any_idx_elig && (B.is_indirect || idx_elig_tris >= 128u);

        auto same_vs_run = [](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool {
            if (a.vs_pipe != b.vs_pipe || a.vs_layout != b.vs_layout || a.vs_ds != b.vs_ds) return false;
            const SmPipeline* vp = a.vs_owner_pipe;
            uint32_t umask = vp ? vp->vs_used_set_mask : 0xFFFFFFFFu;
            bool bpush = vp && vp->vs_batched_push_ok;
            bool bdubo = vp && vp->vs_batched_dyn_ubo_ok;
            bool upush = !vp || vp->vs_uses_push_constants;
            for (uint32_t s = 0; s < a.sm_set_index && s < 8u; ++s) {
                if (!(umask & (1u << s))) continue;
                bool ma = (a.app_set_mask & (1u << s)) != 0u;
                bool mb = (b.app_set_mask & (1u << s)) != 0u;
                if (ma != mb) return false;
                if (ma) {
                    if (a.app_sets[s] != b.app_sets[s] || a.app_dyn_cnt[s] != b.app_dyn_cnt[s]) return false;
                    for (uint32_t k = 0; k < a.app_dyn_cnt[s]; ++k) {
                        if (bdubo && s == vp->vs_dyn_ubo_set && k == vp->vs_dyn_ubo_slot) continue;
                        if (a.app_dyn_off[s][k] != b.app_dyn_off[s][k]) return false;
                    }
                }
            }
            if (upush && !bpush) {
                if (a.push_size != b.push_size) return false;
                if (a.push_size > 0 && memcmp(a.push_data, b.push_data, a.push_size) != 0) return false;
            }
            return true;
        };
        vs_runs.reserve(16);
        for (uint32_t i = 0; i < K; ) {
            uint32_t j = i + 1u;
            uint32_t rv = B.draws[i].total_verts;
            while (j < K && same_vs_run(B.draws[i], B.draws[j])) { rv += B.draws[j].total_verts; ++j; }
            uint32_t len = j - i;
            uint32_t ws_idx = 0xFFFFFFFFu;
            if ((B.is_indirect || use_mega_idx_reuse || len >= 2u) && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ws_idx = num_ws_vs_runs++;
            vs_runs.push_back({i, len, rv, ws_idx});
            i = j;
        }
    }

    // --- PASS 0 / 0.5 / 0.75: v1.7 Hopper Single-Launch Fused Reset + BDA IndPrep + redux.sync IdxScan ---
    static const bool kXraySubM = (getenv("SMRAST_XRAY_SUB") != nullptr);
    SmCommandBuffer* sub_cb = (kXraySubM && K >= 100u) ? scb : nullptr;
    bool hopper_fip_done = false;
    if (can_hopper_fip && (B.is_indirect || use_mega_idx_reuse)) {
        uint32_t fip_flags = (use_mega_idx_reuse ? 1u : 0u) |
                             (((!B.is_blend_peel && B.fs_has_discard) || batch_compact_stn) ? 2u : 0u) |
                             (B.is_indirect ? 4u : 0u);
        {
            SmXrayGpuScope _xg_fip(sub_cb, 7, "  -> M.FusedIP(K=%u ir=%d)", K, (int)use_mega_idx_reuse);
            hopper_fip_done = sm_hopper_try_fused_indprep_idxscan(
                scb, meta_base, K, B.extra_v_base, B.extra_t_base, cap_tiles, num_ws_vs_runs, 0u, fip_flags, B.slot_id);
        }
        if (hopper_fip_done) {
            emit_bin_to_indirect_barrier(scb);
        }
    }

    // --- PASS 0: 100% Pure-Compute Reset (0 vkCmdUpdateBuffer DMA handoffs on Direct & Indirect MegaBatches!) ---
    bool inline_ind_reset = (B.is_indirect && use_mega_pipe);
    bool pure_comp_reset  = false;
    if (!hopper_fip_done && !is_single_small && !inline_ind_reset) {
        if (S.direct_reset_ds) {
            uint32_t rflags_rst = (((!B.is_blend_peel && B.fs_has_discard) || batch_compact_stn) ? 1u : 0u) |
                                  ((use_mega_pipe || pers_fine || pers_fs || pers_dh) ? 2u : 0u);
            struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
                0u, 0u, cap_tiles, rflags_rst, 0u,
                (use_mega_pipe && !B.is_indirect) ? B.accum_verts : 0u,
                (use_mega_pipe && !B.is_indirect) ? B.accum_tris  : 0u,
                0xFFFFFFFFu, 0u, 0xFFFFFFF9u, (use_mega_pipe ? num_ws_vs_runs : 0u)
            };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
            dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
            pure_comp_reset = true;
        } else {
            static const uint32_t kZeroMeta[2] = {0u, 0u};
            static const uint32_t kZeroActiveAndBatch[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActiveAndBatch);
            if (use_mega_pipe || pers_fine || pers_fs || pers_dh) {
                uint32_t ws_init[32] = {0u};
                if (use_mega_pipe && !B.is_indirect) {
                    ws_init[SM_DC_MEGA_TOTAL_TRIS  - SM_DC_WS_BASE] = B.accum_tris;
                    ws_init[SM_DC_MEGA_TOTAL_VERTS - SM_DC_WS_BASE] = B.accum_verts;
                }
                ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 1u] = 1u;
                ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 2u] = 1u;
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, ws_init);
                if (use_mega_pipe && num_ws_vs_runs > 0u) {
                    static const uint32_t kZeroVsCurs[SM_DC_WS_MEGA_VS_MAX] = {0u};
                    dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u,
                                            num_ws_vs_runs * 4u, kZeroVsCurs);
                }
            }
            if (B.fs_has_discard || batch_compact_stn) {
                static const uint32_t kZeroPeelHdrs[20] = {
                    0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u
                };
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u, 80u, kZeroPeelHdrs);
            }
            sm_cb_mark_xfer(scb);
        }
    }

    // --- PASS 0.5 (Indirect Mega-IndPrep): 1 single 256-thread parallel dispatch per unique indirect buffer! ---
    //   Supports mixed Indirect + Direct draws seamlessly (direct draws have ind_w_off == 0xFFFFFFFFu)!
    if (!hopper_fip_done && B.is_indirect) {
        if (!inline_ind_reset) { if (pure_comp_reset) emit_pure_compute_barrier(scb); else emit_compute_barrier(scb); }
        uint32_t ind_runs = 0u;
        {
            SmXrayGpuScope _xg_ip(sub_cb, 7, "  -> M.IndPrep(K=%u)", K);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            if (use_mega_pipe) {
                for (uint32_t r0 = 0; r0 < K; ) {
                    VkDescriptorSet run_ds = VK_NULL_HANDLE;
                    uint32_t r1 = r0;
                    while (r1 < K) {
                        VkDescriptorSet ds_i = B.draws[r1].ind_prep_ds;
                        if (ds_i != VK_NULL_HANDLE) {
                            if (run_ds == VK_NULL_HANDLE) run_ds = ds_i;
                            else if (ds_i != run_ds) break;
                        }
                        ++r1;
                    }
                    if (run_ds == VK_NULL_HANDLE) {
                        for (uint32_t q = 0; q < K; ++q) if (B.draws[q].ind_prep_ds) { run_ds = B.draws[q].ind_prep_ds; break; }
                    }
                    if (r0 > 0u) emit_pure_compute_barrier(scb);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &run_ds, 0, nullptr);
                    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                        meta_base, r1 - r0, cap_tiles, 0u, 0u, B.extra_v_base, B.extra_t_base,
                        0xFFFFFFFFu, r0, 0xFFFFFFFAu, (r0 == 0u) ? num_ws_vs_runs : 0u
                    };
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                    ind_runs++;
                    r0 = r1;
                }
                emit_bin_to_indirect_barrier(scb); // syncs SM_DC_MEGA_VS_IND & SM_DC_MEGA_BIN_IND for zero-waste indirect launch!
            } else {
                VkDescriptorSet last_ids = VK_NULL_HANDLE;
                for (uint32_t i = 0; i < K; ++i) {
                    const auto& d = B.draws[i];
                    if (d.ind_prep_ds != last_ids) {
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &d.ind_prep_ds, 0, nullptr);
                        last_ids = d.ind_prep_ds;
                    }
                    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                        d.ind_w_off, (uint32_t)((d.vs_slot * sizeof(SmVsParamsUBO)) >> 2),
                        cap_tiles, d.indexed, d.topo_code, B.extra_v_base, B.extra_t_base,
                        d.count_w_off, d.draw_idx, i, 0xFFFFFFFFu
                    };
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                }
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
                dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            }
        }
        (void)ind_runs;
    }

    // --- PASS 0.75 (v1.5 GPU-Driven Indexed VS Vertex Reuse): Parallel index scan + vertex compaction! ---
    bool pass0_synced = hopper_fip_done || B.is_indirect;
    if (!hopper_fip_done && use_mega_idx_reuse) {
        if (!pass0_synced) {
            if (pure_comp_reset) emit_pure_compute_barrier(scb);
            else                 emit_compute_barrier(scb);
        }
        SmXrayGpuScope _xg_is(sub_cb, 7, "  -> M.IdxScan(K=%u)", K);
        uint32_t scan_wgs = std::clamp<uint32_t>((K + 3u) / 4u, 1u, max_pers_wgs);
        SmIdxScanPC spc = { 1u, meta_base, K, scan_wgs, B.extra_v_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        dev->fn.CmdDispatch(scb->real_cb, scan_wgs, 1, 1);
        emit_bin_to_indirect_barrier(scb);
        pass0_synced = true;
    }

    // --- PASS 1: Persistent Work-Stealing Mega-VS (1 dispatch per homogeneous VS run, ZERO barriers between runs!) ---
    if (!pass0_synced && use_mega_pipe && num_ws_vs_runs > 0u) {
        if (pure_comp_reset) emit_pure_compute_barrier(scb);
        else                 emit_compute_barrier(scb);
        pass0_synced = true;
    }
    VkPipeline last_vp = VK_NULL_HANDLE;
    VkPipelineLayout last_vpl = VK_NULL_HANDLE;
    VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
    auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
        if (d.vs_pipe != last_vp) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe);
            last_vp = d.vs_pipe;
        }
        bool layout_changed = (d.vs_layout != last_vpl);
        if (layout_changed) {
            last_vpl = d.vs_layout;
            for (int s = 0; s < 8; ++s) last_sets[s] = VK_NULL_HANDLE;
            if (d.vs_owner_pipe && d.vs_owner_pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && d.sm_set_index < 15u) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                              d.sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
        }
        uint32_t vs_umask = d.vs_owner_pipe ? d.vs_owner_pipe->vs_used_set_mask : 0xFFFFFFFFu;
        for (uint32_t s = 0; s < d.sm_set_index && s < 8u; ++s) {
            if ((d.app_set_mask & (1u << s)) && (vs_umask & (1u << s))) {
                if (layout_changed || d.app_sets[s] != last_sets[s] || d.app_dyn_cnt[s] > 0) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  s, 1, &d.app_sets[s], d.app_dyn_cnt[s],
                                                  d.app_dyn_cnt[s] ? d.app_dyn_off[s] : nullptr);
                    last_sets[s] = d.app_sets[s];
                }
            }
        }
        bool vs_upush = (!d.vs_owner_pipe || d.vs_owner_pipe->vs_uses_push_constants);
        bool vs_bpush = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok);
        if (vs_upush && !vs_bpush && d.push_size > 0 && d.vs_pl && !d.vs_pl->push_ranges.empty()) {
            for (const auto& pr : d.vs_pl->push_ranges) {
                if (pr.offset < d.push_size) {
                    uint32_t sz = std::min(pr.size, d.push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(scb->real_cb, d.vs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, d.push_data + pr.offset);
                }
            }
        }
    };
    if (use_mega_pipe) {
        SmXrayGpuScope _xg_vs(sub_cb, 7, "  -> M.VS(runs=%zu idxr=%d)", vs_runs.size(), (int)use_mega_idx_reuse);
        if (g_sm_diag_en) g_sm_prof.vs_runs_total.fetch_add(vs_runs.size(), std::memory_order_relaxed);
        for (const auto& run : vs_runs) {
            const auto& d0 = B.draws[run.r0];
            bind_vs_draw_state(d0);
            if (run.ws_vs_idx != 0xFFFFFFFFu) {
                uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
                SmVsParamsUBO tmp{};
                tmp.vs_pad[0] = (run.len & 0xFFFFu) | (run.ws_vs_idx << 16u);
                tmp.vs_pad[1] = meta_base + run.r0;
                memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
                uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                              d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
                if ((B.is_indirect || use_mega_idx_reuse) && vs_runs.size() == 1u) {
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_VS_IND * 4u);
                } else {
                    uint32_t vs_cap = max_pers_wgs * 2u;
                    uint32_t min_run_wgs = (vs_runs.size() <= 48u) ? std::max<uint32_t>(64u, max_pers_wgs / 2u) : 32u;
                    uint32_t ind_cap = std::min<uint32_t>(vs_cap, std::max<uint32_t>(min_run_wgs, run.len * 16u));
                    uint32_t vs_wgs = B.is_indirect ? ind_cap
                                                    : std::min<uint32_t>(vs_cap, std::max<uint32_t>(1u, (run.verts + 63u) / 64u));
                    dev->fn.CmdDispatch(scb->real_cb, vs_wgs, 1, 1);
                }
            } else if (B.is_indirect) {
                // Overflow fallback when >512 distinct VS runs occur in a single indirect Mega-Batch:
                // reuse shared cursor SM_DC_WS_MEGA_VS (4228 -> offset from 4256 is negative, so zero cursor 0 safely!)
                emit_pure_compute_barrier(scb);
                static const uint32_t kZ = 0u;
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, 4u, &kZ);
                sm_cb_mark_xfer(scb);
                emit_compute_barrier(scb);
                uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
                SmVsParamsUBO tmp{};
                tmp.vs_pad[0] = (run.len & 0xFFFFu);
                tmp.vs_pad[1] = meta_base + run.r0;
                memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
                uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                              d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
                dev->fn.CmdDispatch(scb->real_cb, std::min(max_pers_wgs, 78u), 1, 1);
            } else {
                for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                    const auto& d = B.draws[i];
                    if (i > run.r0) bind_vs_draw_state(d);
                    if (need_mat_slots && d.vs_owner_pipe && (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok)) {
                        reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = bp_base + i;
                    }
                    uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                    dev->fn.CmdDispatch(scb->real_cb, (d.total_verts + 63u) / 64u, 1, 1);
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            bind_vs_draw_state(d);
            if (need_mat_slots && d.vs_owner_pipe && (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok)) {
                reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = bp_base + i;
            }
            uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                          d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
            if (B.is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(16u + i * 16u) * 4u);
            else               dev->fn.CmdDispatch(scb->real_cb, (d.total_verts + 63u) / 64u, 1, 1);
        }
    }
    if (is_single_small || pass0_synced || pure_comp_reset) emit_pure_compute_barrier(scb);
    else { sm_cb_mark_comp(scb); emit_compute_barrier(scb); }

    // --- PASS 2 + PASS 3: Hopper Native sm_90a Mega-Uber / 4-SM Cluster DSMEM / Vulkan Mega-Bin ---
    bool has_fs = (B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe != VK_NULL_HANDLE);
    uint32_t fine_dop = (B.fine_rflags >> 4u) & 7u;
    bool can_fuse_dep = (!has_fs && !is_single_small && B.eff_dwrite && B.dep_img != nullptr &&
                         (B.fine_rflags & 8u) != 0u && (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u));
    uint32_t fuse_bits = can_fuse_dep ? (2048u | (B.can_use_hiz ? 4096u : 0u)) : 0u;
    uint64_t dep_bda = B.dep_img ? B.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    uint64_t hiz_bda = (B.dep_img && B.dep_img->hiz_bda) ? B.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
    bool hopper_uber_mega_done = false;
    bool hopper_cluster_done   = false;

    if (use_mega_pipe) {
        const auto& d0 = B.draws[0];
        bool uni_state = true;
        bool uber_draws_ok = (!B.is_blend_peel && !B.fs_has_discard && !is_single_small && !batch_early_stn && !direct_depth_only);
        bool dpx_bin_ok = (!is_single_small && !direct_depth_only);
        for (uint32_t i = 0u; i < K; ++i) {
            const auto& di = B.draws[i];
            if (i > 0u && uni_state) {
                if (di.bin_rflags != d0.bin_rflags || di.bin_rflags2 != d0.bin_rflags2 ||
                    di.sc_x0 != d0.sc_x0 || di.sc_y0 != d0.sc_y0 || di.sc_x1 != d0.sc_x1 || di.sc_y1 != d0.sc_y1 ||
                    di.vp.x != d0.vp.x || di.vp.y != d0.vp.y || di.vp.width != d0.vp.width || di.vp.height != d0.vp.height ||
                    di.vp.minDepth != d0.vp.minDepth || di.vp.maxDepth != d0.vp.maxDepth ||
                    di.dbias_const != d0.dbias_const || di.dbias_slope != d0.dbias_slope || di.dbias_clamp != d0.dbias_clamp ||
                    di.min_db != d0.min_db || di.max_db != d0.max_db) { uni_state = false; }
            }
            uint32_t topo = (di.bin_rflags >> 8u) & 7u;
            if (dpx_bin_ok) {
                if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                    (di.bin_rflags2 & (8u | 16u | 131072u | 262144u)) != 0u) {
                    dpx_bin_ok = false;
                }
            }
            if (uber_draws_ok) {
                if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                    ((di.bin_rflags2 >> 5u) & 0xFu) != 0u || ((di.bin_rflags2 >> 19u) & 7u) != 0u ||
                    (di.bin_rflags2 & 131072u) != 0u) {
                    uber_draws_ok = false;
                }
            }
        }
        uint32_t b_fl  = uni_state ? d0.bin_rflags : B.fine_rflags;
        bool skip_curast_ts = (can_fuse_dep && !B.eff_stest && !B.is_blend_peel && !B.fs_has_discard && !batch_early_stn);
        uint32_t b_fl2 = (uni_state ? (d0.bin_rflags2 | 65536u) : 0u) | 32768u |
                         ((B.fs_has_discard || B.is_blend_peel || batch_early_stn) ? 4u : 0u) |
                         (use_mega_idx_reuse ? 4194304u : 0u) |
                         (direct_depth_only ? 16777216u : 0u) |
                         (skip_curast_ts ? 67108864u : 0u);

        // Path A (Opt-in SMRAST_HOPPER_CLUSTER=1): Real VK_KHR_external_memory_fd + VK_KHR_external_semaphore_fd
        //   4-SM Thread Block Cluster + TMA + Cross-SM DSMEM Super-Tile Rasterizer (ZERO tile_bins HBM3 traffic!)
        static const uint32_t kClusterMaxTris = []() -> uint32_t {
            const char* s = getenv("SMRAST_HOPPER_CLUSTER_MAX_TRIS");
            if (s && s[0]) { int v = atoi(s); if (v > 0) return (uint32_t)v; }
            return 16384u;
        }();
        bool want_cluster = (B.slot_id == 0u && dev->hopper.cluster_ext_ready && dev->hopper.use_cluster_dsmem &&
                             uber_draws_ok && !scb->is_secondary && scb->owner_real_pool != VK_NULL_HANDLE &&
                             !B.is_indirect && B.accum_tris > 0u && B.accum_tris <= kClusterMaxTris &&
                             S.tri_setup_cu_ptr != 0 && S.vis_cu_ptr != 0 &&
                             B.dep_img != nullptr && B.dep_img->attach_cu_ptr != 0 &&
                             (!can_fuse_dep || !B.can_use_hiz || B.dep_img->hiz_cu_ptr != 0));
        if (want_cluster) {
            // Run TriSetup-only (flags2 |= 33554432u: ZERO tile_counts atomics, ZERO tile_bins HBM3 writes!)
            SmBinPC bpc = { 0u, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, SM_MAX_TRIS_PER_TILE, b_fl,
                            d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                            d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                            1u, 1u, B.extra_v_base, B.extra_t_base,
                            d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.line_width,
                            meta_base, K, b_fl2 | 33554432u, d0.min_db, d0.max_db, cap_tiles };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    use_mega_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B.bin_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
            uint32_t bin_wgs = std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (B.accum_tris + 63u) / 64u));
            dev->fn.CmdDispatch(scb->real_cb, bin_wgs, 1, 1);

            // Split CB cleanly: pre_cb -> external semaphore -> 4-SM Cluster DSMEM -> external semaphore -> next_cb!
            VkCommandBuffer next_cb = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                             scb->owner_real_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, &next_cb) == VK_SUCCESS) {
                VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                              VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                if (dev->fn.EndCommandBuffer(scb->real_cb) == VK_SUCCESS &&
                    dev->fn.BeginCommandBuffer(next_cb, &cbbi) == VK_SUCCESS) {
                    SmClusterSegment seg{};
                    seg.pre_cb = scb->real_cb;
                    seg.cu_tris_ptr = S.tri_setup_cu_ptr;
                    seg.cu_vis_ptr  = S.vis_cu_ptr;
                    seg.cu_depth_ptr = B.dep_img->attach_cu_ptr;
                    seg.cu_hiz_ptr   = B.dep_img->hiz_cu_ptr;
                    seg.total_tris   = B.accum_tris;
                    seg.W = B.W; seg.H = B.H; seg.tx = B.tx; seg.ty = B.ty;
                    seg.fine_flags  = B.fine_rflags;
                    seg.fine_flags2 = B.fine_rflags2 | fuse_bits;
                    seg.min_db = B.min_db; seg.max_db = B.max_db;
                    scb->cluster_segs.push_back(seg);
                    scb->extra_real_cbs.push_back(scb->real_cb);
                    scb->real_cb = next_cb;
                    hopper_cluster_done = true;
                } else {
                    dev->fn.FreeCommandBuffers(dev->real_dev, scb->owner_real_pool, 1, &next_cb);
                }
            }
        }

        // Path B (Default on Hopper H20/H100/H200): Single-Launch Co-Resident Persistent Mega-Bin +
        //   Sense-Reversing GPU Grid Barrier + Fine (+ Fused DepthOnly+HiZ) Uber-Kernel!
        //   Eliminates the Mega-Bin -> Fine Vulkan pipeline barrier & launch gap completely!
        if (!hopper_cluster_done && uber_draws_ok) {
            uint32_t u_fine_f2 = B.fine_rflags2 | fuse_bits;
            hopper_uber_mega_done = sm_hopper_try_uber_mega_bin_fine(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
                hiz_bda, S.ind_disp_bda, dev->rast.mega_meta_bda,
                use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
                meta_base, K, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, SM_MAX_TRIS_PER_TILE,
                b_fl, b_fl2, B.fine_rflags, u_fine_f2,
                d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
                B.extra_v_base, B.extra_t_base, cap_tiles, S.sync_bda);
        }

        if (!hopper_cluster_done && !hopper_uber_mega_done) {
            SmXrayGpuScope _xg_bn(sub_cb, 7, "  -> M.Bin(K=%u)", K);
            uint32_t hbin_ctas = B.is_indirect
                ? std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 6u), 468u)
                : std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 6u), std::max<uint32_t>(1u, (B.accum_tris + 127u) / 128u));
            bool m_hopper_bin_ok = dpx_bin_ok && sm_hopper_try_dpx_bin(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
                S.ind_disp_bda, hiz_bda, dev->rast.mega_meta_bda,
                use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
                0u, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, SM_MAX_TRIS_PER_TILE,
                b_fl, b_fl2, d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1, 1u, 1u, B.extra_v_base, B.extra_t_base,
                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
                meta_base, K, cap_tiles, hbin_ctas);
            if (!m_hopper_bin_ok) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        use_mega_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B.bin_ds, 0, nullptr);
                SmBinPC bpc = { 0u, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, SM_MAX_TRIS_PER_TILE, b_fl,
                                d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                                1u, 1u, B.extra_v_base, B.extra_t_base,
                                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.line_width,
                                meta_base, K, b_fl2, d0.min_db, d0.max_db, cap_tiles };
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
                if (B.is_indirect) {
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_BIN_IND * 4u);
                } else {
                    uint32_t bin_wgs = std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (B.accum_tris + 63u) / 64u));
                    dev->fn.CmdDispatch(scb->real_cb, bin_wgs, 1, 1);
                }
            }
        }
    } else {
        SmXrayGpuScope _xg_bn(sub_cb, 7, "  -> M.Bin(K=%u)", K);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                use_mega_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B.bin_ds, 0, nullptr);
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            uint32_t dflags = d.bin_rflags | ((i & 0xFFu) << 20u) | (is_single_small ? 65536u : 0u);
            uint32_t df2 = d.bin_rflags2 | ((B.fs_has_discard || B.is_blend_peel || batch_early_stn) ? 4u : 0u) |
                           (direct_depth_only ? 16777216u : 0u);
            uint32_t tc = B.is_indirect ? (0xFFFFFF00u | i) : d.total_tris;
            SmBinPC bpc = { tc, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, SM_MAX_TRIS_PER_TILE, dflags,
                            d.vp.x, d.vp.y, d.vp.width, d.vp.height, d.vp.minDepth, d.vp.maxDepth,
                            d.sc_x0, d.sc_y0, d.sc_x1, d.sc_y1,
                            d.tris_per_inst, d.verts_per_inst, B.extra_v_base, B.extra_t_base,
                            d.dbias_const, d.dbias_slope, d.dbias_clamp, d.line_width,
                            d.clip_vert_base, d.tri_setup_base, df2, d.min_db, d.max_db, cap_tiles };
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
            if (B.is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(20u + i * 16u) * 4u);
            else               dev->fn.CmdDispatch(scb->real_cb, is_single_small ? 1u : ((d.total_tris + 63u) / 64u), 1, 1);
        }
    }
    if (direct_depth_only) {
        if (B.dep_img) B.dep_img->hiz_valid = false;
        emit_draw_end_barrier(scb);
        scb->comp_state_dirty = true;
        B.draws.clear();
        B.accum_verts = 0;
        B.accum_tris = 0;
        return;
    }
    if (!hopper_cluster_done && !hopper_uber_mega_done) {
        emit_bin_to_indirect_barrier(scb);
    }

    const uint32_t tile_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, B.tx * B.ty));
    const VkDeviceSize pers_tile_ind_off = (VkDeviceSize)SM_DC_PERS_TILE_IND * 4u;
    auto bind_batch_fs = [&](uint32_t fs_slot_idx, bool use_pers) {
        auto* fp = B.fs_owner_pipe;
        uint32_t fs_dyn_off = fs_slot_idx * (uint32_t)sizeof(SmFsParamsUBO);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                use_pers ? sm_get_fs_mode_pipe(dev, fp, 1u) : fp->fs_comp_pipe);
        uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
        for (uint32_t s = 0; s < fp->layout->sm_set_index && s < 8u; ++s) {
            if ((B.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fp->layout->sm_fs_layout,
                                              s, 1, &B.fs_app_sets[s], B.fs_app_dyn_cnt[s],
                                              B.fs_app_dyn_cnt[s] ? B.fs_app_dyn_off[s] : nullptr);
            }
        }
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fp->layout->sm_fs_layout,
                                      fp->layout->sm_set_index, 1, &B.fs_ds, 1, &fs_dyn_off);
        if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fp->layout->sm_fs_layout,
                                          fp->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
        }
        if (!fp->fs_batched_push_ok && B.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
            for (const auto& pr : fp->layout->push_ranges) {
                if (pr.offset < B.fs_push_size) {
                    uint32_t sz = std::min(pr.size, B.fs_push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(scb->real_cb, fp->layout->sm_fs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, B.fs_push_data + pr.offset);
                }
            }
        }
    };

    bool fused_dep_hiz_done = false;
    const uint32_t b_stn_fl = batch_compact_stn ? 3u : (batch_early_stn ? 1u : 0u);
    if (batch_compact_stn && B.fs_owner_pipe) {
        auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
        fup->peel_in_base  = B.tx * B.ty;
        fup->ws_cursor_idx = 0u;
    }
    if (B.is_blend_peel && B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe) {
        // --- v1.4/v1.6 Batched Single-Pass Register Top-K Alpha-Blend Peeling (+ Early-Stencil Tile Compaction!) ---
        const uint32_t sp_k = (!B.eff_dtest || B.dep_img == nullptr) ? 6u : 2u;
        uint32_t ws_f2 = pers_fine ? (4u | ((SM_DC_WS_FINE_0 - SM_DC_WS_BASE) << 3u)) : 0u;
        SmFinePC fpc = { B.W, B.H, B.tx, SM_MAX_TRIS_PER_TILE, B.fine_rflags | (is_single_small ? 65536u : 0u), B.ty,
                         5u, 0u, B.min_db, B.max_db, B.fine_rflags2 | 2u | ws_f2 | ((sp_k & 7u) << 13u), cap_tiles,
                         B.stn_front_cfg, B.stn_back_cfg, B.stn_refs, b_stn_fl };
        {
            SmXrayGpuScope _xg_fn(sub_cb, 7, "  -> M.Fine(bpeel sp_k=%u)", sp_k);
            uint64_t b_stn_bda = B.dep_img ? B.dep_img->stencil_bda : 0ULL;
            if (!sm_hopper_try_fine_bpeel(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, S.ind_disp_bda, b_stn_bda,
                    B.W, B.H, B.tx, B.ty, SM_MAX_TRIS_PER_TILE,
                    fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles,
                    fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, tile_wgs)) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        }
        if (batch_compact_stn) emit_bin_to_indirect_barrier(scb);
        else                   emit_pure_compute_barrier(scb);

        bind_batch_fs(B.fs_slot, false);
        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                    batch_compact_stn ? ((VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u) : 32u);
        if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
    } else if (B.fs_has_discard && B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe) {
        // --- v1.4 Single-Pass Register Top-K GPU Depth-Peeling Mega-Batch (8 barriers -> 2 barriers!) ---
        static const uint32_t kDiscardPeelsColor = []() -> uint32_t {
            const char* s = getenv("SMRAST_DISCARD_PEELS");
            if (s && s[0]) { int v = atoi(s); if (v >= 1 && v <= 4) return (uint32_t)v; }
            return 3u;
        }();
        static const bool kSinglePassPeel = (getenv("SMRAST_NO_SP_PEEL") == nullptr);
        const uint32_t kDiscardPeels = B.has_col_rt ? kDiscardPeelsColor : std::min(kDiscardPeelsColor, 2u);
        const uint64_t vis_cap_px = (uint64_t)S.cur_w * (uint64_t)S.cur_h;
        const bool use_sp_peel = kSinglePassPeel && kDiscardPeels <= 3u &&
                                 ((uint64_t)kDiscardPeels * (uint64_t)B.W * (uint64_t)B.H <= vis_cap_px);
        if (use_sp_peel) {
            uint32_t ws_f2 = pers_fine ? (4u | ((SM_DC_WS_FINE_0 - SM_DC_WS_BASE) << 3u)) : 0u;
            SmFinePC fpc = { B.W, B.H, B.tx, SM_MAX_TRIS_PER_TILE, B.fine_rflags, B.ty,
                             4u, 0u, B.min_db, B.max_db, B.fine_rflags2 | ws_f2 | ((kDiscardPeels & 7u) << 13u), cap_tiles };
            if (b_stn_fl != 0u ||
                !sm_hopper_try_fine_sp(scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                                       S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda,
                                       B.W, B.H, B.tx, B.ty, SM_MAX_TRIS_PER_TILE,
                                       fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles, tile_wgs)) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
            emit_pure_compute_barrier(scb);

            bind_batch_fs(B.fs_slot, pers_fs);
            if (pers_fs) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
            else         dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
        } else {
            const uint32_t num_tiles = B.tx * B.ty;
            const VkDeviceSize disp_offs[4] = { 32u, (SM_DC_PEEL_HDR_BASE + 0u) * 4u, (SM_DC_PEEL_HDR_BASE + 4u) * 4u, (SM_DC_PEEL_HDR_BASE + 8u) * 4u };
            for (uint32_t iter = 0u; iter < kDiscardPeels; ++iter) {
                bool use_p = (pers_fine && iter == 0u);
                uint32_t ws_f2 = use_p ? (4u | (((SM_DC_WS_PEEL_FINE + iter) - SM_DC_WS_BASE) << 3u) | (iter << 8u)) : 0u;
                SmFinePC fpc = { B.W, B.H, B.tx, SM_MAX_TRIS_PER_TILE, B.fine_rflags, B.ty,
                                 (iter == 0u) ? 1u : 2u, iter * num_tiles, B.min_db, B.max_db, B.fine_rflags2 | ws_f2, cap_tiles };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, use_p ? pers_tile_ind_off : disp_offs[iter]);
                emit_pure_compute_barrier(scb);

                bind_batch_fs(B.fs_peel_slots[iter], pers_fs);
                if (pers_fs) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
                else         dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, disp_offs[iter]);
                if (iter + 1u == kDiscardPeels) emit_pure_compute_barrier(scb);
                else                            emit_bin_to_indirect_barrier(scb);
            }
            uint32_t clean_ws_f2 = pers_fine ? (4u | ((SM_DC_WS_PEEL_CLEAN - SM_DC_WS_BASE) << 3u)) : 0u;
            SmFinePC cpc = { B.W, B.H, B.tx, SM_MAX_TRIS_PER_TILE, B.fine_rflags, B.ty,
                             3u, 0u, B.min_db, B.max_db, B.fine_rflags2 | clean_ws_f2, cap_tiles };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
        }
    } else {
        // --- PASS 3: ONE single GPU-Driven Capped Persistent Fine Rasterizer (+ Fused DepthOnly+HiZ when depth-only!) ---
        if (!hopper_uber_mega_done && !hopper_cluster_done) {
            uint32_t fine_ws_f2 = pers_fine ? (4u | ((SM_DC_WS_FINE_0 - SM_DC_WS_BASE) << 3u)) : 0u;
            SmFinePC fpc = { B.W, B.H, B.tx, SM_MAX_TRIS_PER_TILE,
                             B.fine_rflags | (is_single_small ? 65536u : 0u), B.ty,
                             0u, 0u, B.min_db, B.max_db, B.fine_rflags2 | fine_ws_f2 | fuse_bits, cap_tiles,
                             B.stn_front_cfg, B.stn_back_cfg, B.stn_refs, b_stn_fl };
            SmXrayGpuScope _xg_fn(sub_cb, 7, "  -> M.Fine(fuse=%d hasFS=%d)", (int)can_fuse_dep, (int)has_fs);
            bool b_painter_only = (((fpc.flags & 8u) == 0u) || ((fpc.flags2 & 1u) != 0u) || (((fpc.flags >> 4u) & 7u) == 7u));
            bool m_hopper_fine_ok = false;
            uint64_t b_stn_bda = B.dep_img ? B.dep_img->stencil_bda : 0ULL;
            if (b_stn_fl == 0u && b_painter_only && !can_fuse_dep && !is_single_small && B.tx * B.ty <= 64u) {
                m_hopper_fine_ok = sm_hopper_try_painter_subtile_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, B.W, B.H, B.tx, B.ty, SM_MAX_TRIS_PER_TILE,
                    fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles, S.sync_bda);
            }
            if (!m_hopper_fine_ok && b_stn_fl == 0u && !b_painter_only && !is_single_small) {
                m_hopper_fine_ok = sm_hopper_try_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda,
                    B.W, B.H, B.tx, B.ty, SM_MAX_TRIS_PER_TILE,
                    fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles, tile_wgs);
            }
            if (!m_hopper_fine_ok) {
                m_hopper_fine_ok = sm_hopper_try_fine_v17(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda, b_stn_bda,
                    B.W, B.H, B.tx, B.ty, SM_MAX_TRIS_PER_TILE,
                    fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles,
                    fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, tile_wgs);
            }
            if (!m_hopper_fine_ok) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        }
        if (can_fuse_dep) {
            fused_dep_hiz_done = true;
            if (B.can_use_hiz && B.dep_img) B.dep_img->hiz_has_occluders = true;
        } else {
            if (hopper_uber_mega_done || batch_compact_stn) emit_bin_to_indirect_barrier(scb);
            else if (!hopper_cluster_done)                  emit_pure_compute_barrier(scb);
            // --- PASS 4: ONE single Bindless Quad-FS OR Capped Persistent Depth-Only Dispatch for ALL K draws! ---
            if (has_fs) {
                if (hopper_cluster_done) {
                    // Cluster DSMEM bypassed active_tiles -> run FS directly in coherent 2D tile grid!
                    auto* fubo = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
                    fubo->direct_2d = 1u;
                    fubo->ws_cursor_idx = 0u;
                    bind_batch_fs(B.fs_slot, false);
                    dev->fn.CmdDispatch(scb->real_cb, B.tx, B.ty, 1);
                } else {
                    bool use_pfs = pers_fs && !batch_compact_stn;
                    bind_batch_fs(B.fs_slot, use_pfs);
                    if (use_pfs) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
                    else         dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                                             batch_compact_stn ? ((VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u) : 32u);
                }
                if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
            } else {
                struct { uint32_t w, h, dwrite, tx, ty, ws_cursor; } dpc = {
                    B.W, B.H, (B.eff_dwrite && B.dep_img != nullptr) ? 1u : 0u,
                    B.tx | (hopper_cluster_done ? 0x80000000u : 0u), B.ty,
                    (pers_dh && !hopper_cluster_done) ? SM_DC_WS_FS_0 : 0u
                };
                if (!sm_hopper_try_depth_only(scb, S.tri_setup_bda, S.vis_bda, dep_bda,
                                              S.active_tiles_bda, S.ind_disp_bda,
                                              dpc.w, dpc.h, dpc.dwrite, B.tx, dpc.ty, hopper_cluster_done, dpc.ws_cursor, tile_wgs)) {
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pl, 0, 1, &B.dep_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.depth_only_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                    if (hopper_cluster_done) dev->fn.CmdDispatch(scb->real_cb, B.tx, B.ty, 1);
                    else                     dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
                }
                if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
            }
        }
    }

    // --- PASS 5: ONE single Capped Persistent Incremental Hi-Z Refresh for ALL K draws (skipped when fused into Fine!) ---
    if (!fused_dep_hiz_done && B.eff_dwrite && B.can_use_hiz) {
        struct { uint32_t w, h, tx, d2d, ty, ws_cursor; } hpc = {
            B.W, B.H, B.tx, 0u, B.ty, pers_dh ? SM_DC_WS_HIZ : 0u
        };
        uint64_t dep_bda = B.dep_img ? B.dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t hiz_bda = (B.dep_img && B.dep_img->hiz_bda) ? B.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        if (!sm_hopper_try_hiz_update(scb, S.active_tiles_bda, dep_bda, hiz_bda,
                                      S.ind_disp_bda, S.vis_bda,
                                      hpc.w, hpc.h, hpc.tx, hpc.ty, hpc.d2d, hpc.ws_cursor, tile_wgs)) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pl, 0, 1, &B.hiz_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.hiz_update_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
        }
        if (B.dep_img) B.dep_img->hiz_has_occluders = true;
    }
    emit_draw_end_barrier(scb);
    scb->comp_state_dirty = true;
    B.draws.clear();
    B.accum_verts = 0;
    B.accum_tris = 0;
}

// v1.9 Multi-Queue Async Compute DAG Fork/Join Helper (opt-in via SMRAST_ASYNC_DAG=1; Hopper single-queue CWD beats cross-queue vkQueueSubmit2 fork/join on intra-pass N.VS/N.FS)
static inline bool sm_dag_enabled(SmDevice* dev, SmCommandBuffer* scb) {
    static const bool kEnableAsyncDag = (getenv("SMRAST_ASYNC_DAG") != nullptr && getenv("SMRAST_NO_ASYNC_DAG") == nullptr);
    return kEnableAsyncDag && dev && scb &&
           dev->dag_lane_sem[0] != VK_NULL_HANDLE && dev->dag_lane_sem[1] != VK_NULL_HANDLE &&
           !dev->dag_async_queues.empty() &&
           dev->fn.QueueSubmit2 != nullptr &&
           scb->one_time_submit && !scb->is_secondary &&
           scb->owner_real_pool != VK_NULL_HANDLE && scb->cluster_segs.empty();
}

template <typename RecordFn>
static bool sm_dag_fork_and_join(SmCommandBuffer* scb, uint32_t want_lanes, RecordFn&& record_lane) {
    SmDevice* dev = scb->dev;
    const uint32_t max_lanes = 1u + (uint32_t)std::min<size_t>(dev->dag_async_queues.size(), 7u);
    const uint32_t L = std::min(want_lanes, max_lanes);
    if (L < 2u || !sm_dag_enabled(dev, scb)) return false;

    VkCommandBuffer alloc_cbs[9] = {};
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                     scb->owner_real_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, L + 1u};
    if (dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, alloc_cbs) != VK_SUCCESS) return false;

    if (dev->fn.EndCommandBuffer(scb->real_cb) != VK_SUCCESS) {
        dev->fn.FreeCommandBuffers(dev->real_dev, scb->owner_real_pool, L + 1u, alloc_cbs);
        return false;
    }

    SmDagSeg pre_seg{};
    pre_seg.cb = scb->real_cb;
    pre_seg.lane = 0u;
    pre_seg.pred_cnt = scb->dag_cur_pred_cnt;
    for (uint32_t p = 0; p < scb->dag_cur_pred_cnt && p < 8u; ++p) pre_seg.preds[p] = scb->dag_cur_preds[p];
    const uint32_t pre_idx = (uint32_t)scb->dag_segs.size();
    scb->dag_segs.push_back(pre_seg);
    scb->extra_real_cbs.push_back(scb->real_cb);

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    uint32_t worker_idxs[8] = {};
    for (uint32_t lane = 0; lane < L; ++lane) {
        VkCommandBuffer wcb = alloc_cbs[lane];
        dev->fn.BeginCommandBuffer(wcb, &cbbi);
        record_lane(lane, L, wcb);
        dev->fn.EndCommandBuffer(wcb);
        SmDagSeg wseg{};
        wseg.cb = wcb;
        wseg.lane = lane;
        wseg.pred_cnt = 1u;
        wseg.preds[0] = pre_idx;
        worker_idxs[lane] = (uint32_t)scb->dag_segs.size();
        scb->dag_segs.push_back(wseg);
        scb->extra_real_cbs.push_back(wcb);
    }

    VkCommandBuffer cont_cb = alloc_cbs[L];
    dev->fn.BeginCommandBuffer(cont_cb, &cbbi);
    scb->real_cb = cont_cb;
    scb->dag_cur_pred_cnt = L;
    for (uint32_t lane = 0; lane < L; ++lane) scb->dag_cur_preds[lane] = worker_idxs[lane];
    scb->comp_state_dirty = true;
    return true;
}

// v1.4 True Nanite Deferred Visibility-Buffer Material Classification:
//   Merges M (2..64) heterogeneous opaque Fragment Shader buckets (up to 2,048 mixed Direct+Indirect draws)
//   into ONE single IndPrep -> Mega-VS -> Mega-Bin -> Fine(+64-bit inline tile classifier) ->
//   M CONCURRENT BARRIER-FREE Indirect FS dispatches -> ONE HiZUpdate+VisClear!
//   Eliminates M*(5 barriers) -> 6 barriers, removes 100% inter-material overdraw shading, saturates all 78 H20 SMs!
static void sm_flush_nanite_multi_fs(SmCommandBuffer* scb, const std::vector<SmDrawBatch*>& mats,
                                     const std::vector<std::pair<uint16_t, uint16_t>>* order = nullptr) {
    const uint32_t M = (uint32_t)mats.size();
    if (M < 2u || M > 64u) return;
    auto* dev = scb->dev;
    auto& B0 = *mats[0];
    auto& S = dev->rast.slot(B0.slot_id);
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t num_tiles = B0.tx * B0.ty;
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint32_t pmask = sm_get_pers_mask(dev);
    const bool pers_fine = (pmask & 0x02u) != 0u;
    const bool pers_dh   = (pmask & 0x08u) != 0u;
    const bool is_blend_peel = B0.is_blend_peel && (order != nullptr);
    const bool is_discard = !is_blend_peel && B0.fs_has_discard;
    static const uint32_t kDiscardPeelsNanite = []() -> uint32_t {
        const char* s = getenv("SMRAST_DISCARD_PEELS");
        if (s && s[0]) { int v = atoi(s); if (v >= 1 && v <= 3) return (uint32_t)v; }
        return 3u;
    }();
    const uint32_t kDP = is_blend_peel ? ((!B0.eff_dtest || !B0.dep_img) ? 6u : 2u)
                                       : (is_discard ? (B0.has_col_rt ? kDiscardPeelsNanite : std::min(kDiscardPeelsNanite, 2u)) : 1u);
    const uint32_t fine_dop = (B0.fine_rflags >> 4u) & 7u;
    const bool greater_wins = (fine_dop == 4u || fine_dop == 6u);
    const bool depth_only_atomic = is_discard && !B0.has_col_rt && B0.eff_dwrite && !B0.eff_stest &&
                                   (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u);

    bool any_ind = false;
    uint32_t K = 0;
    uint32_t total_v = 0, total_t = 0;
    uint32_t common_stride = B0.vert_stride_vec4;
    for (uint32_t m = 0; m < M; ++m) {
        if (mats[m]->is_indirect) any_ind = true;
        common_stride = std::max(common_stride, mats[m]->vert_stride_vec4);
        K += (uint32_t)mats[m]->draws.size();
    }
    if (order) K = (uint32_t)order->size();
    if (K == 0u || K > SM_MEGA_MAX_DRAWS) return;

    emit_compute_ready_barrier(scb); // flush any deferred compute/transfer hazard without duplicating draw-end barrier!
    SM_GRAPH("FLUSH_NANITE(cb=%p slot=%u M=%u K=%u %ux%u dep=%p ind=%d peel=%d bl=%d vp=[%.0f,%.0f,%.0f,%.0f] sc=[%d,%d..%d,%d] ind0=0x%llx+%u cnt0=0x%llx)",
             (void*)scb, B0.slot_id, M, K, B0.W, B0.H, (void*)B0.dep_img, (int)any_ind, (int)is_discard, (int)is_blend_peel,
             B0.draws[0].vp.x, B0.draws[0].vp.y, B0.draws[0].vp.width, B0.draws[0].vp.height,
             B0.draws[0].sc_x0, B0.draws[0].sc_y0, B0.draws[0].sc_x1, B0.draws[0].sc_y1,
             (unsigned long long)B0.draws[0].ind_buf_bda, B0.draws[0].ind_w_off, (unsigned long long)B0.draws[0].cnt_buf_bda);
    SmXrayGpuScope _xg_nan(scb, any_ind ? 1 : 0, "NaniteMultiFS(M=%u K=%u ind=%d peel=%d bl=%d %ux%u)",
                           M, K, (int)any_ind, (int)is_discard, (int)is_blend_peel, B0.W, B0.H);
    if (g_sm_prof_en) {
        g_sm_prof.mega_batches.fetch_add(1, std::memory_order_relaxed);
        g_sm_prof.mega_draws_merged.fetch_add(K, std::memory_order_relaxed);
        for (uint32_t m = 0; m < M; ++m) {
            if (mats[m]->fs_owner_pipe && mats[m]->fs_owner_pipe->fs_bindless_ok)
                g_sm_prof.bindless_draws.fetch_add(mats[m]->draws.size(), std::memory_order_relaxed);
        }
    }

    // Flatten draw pointers & material IDs (exact API order when order != nullptr for Strict-Order Multi-FS BlendPeel!)
    std::vector<const SmBatchedDraw*> dptrs;
    std::vector<uint8_t> dmats;
    dptrs.reserve(K);
    dmats.reserve(K);
    if (order) {
        for (const auto& entry : *order) {
            uint16_t m = entry.first, li = entry.second;
            dptrs.push_back(&mats[m]->draws[li]);
            dmats.push_back((uint8_t)m);
        }
    } else {
        for (uint32_t m = 0; m < M; ++m) {
            for (const auto& d : mats[m]->draws) {
                dptrs.push_back(&d);
                dmats.push_back((uint8_t)m);
            }
        }
    }
    // v1.7 Check whether native Hopper PTX Fused IndPrep+IdxScan can handle this Nanite batch (BDA indirect -> zero ind_prep_ds splits!)
    bool can_hopper_fip = dev->hopper.ready && dev->hopper.fn_fused_ip &&
                          dev->rast.mega_ind_bda_ptr != nullptr && K <= 2048u;
    if (can_hopper_fip && any_ind) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            if (d.ind_w_off != 0xFFFFFFFFu &&
                (d.ind_buf_bda == 0ULL || (d.count_w_off != 0xFFFFFFFFu && d.cnt_buf_bda == 0ULL))) {
                can_hopper_fip = false; break;
            }
        }
    }
    if (!order) {
        // v1.6/v1.7 Cross-Material Coalescing Sort (pure sm_vs_run_less when Hopper BDA FusedIP is active!)
        static const bool kNoVsSortNanite = (getenv("SMRAST_NO_VS_SORT") != nullptr);
        if (!kNoVsSortNanite && K >= 4u) {
            std::vector<uint32_t> perm(K);
            for (uint32_t i = 0; i < K; ++i) perm[i] = i;
            std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
                if (!can_hopper_fip && dptrs[a]->ind_prep_ds != dptrs[b]->ind_prep_ds)
                    return dptrs[a]->ind_prep_ds < dptrs[b]->ind_prep_ds;
                return sm_vs_run_less(*dptrs[a], *dptrs[b]);
            });
            std::vector<const SmBatchedDraw*> ndp(K);
            std::vector<uint8_t> ndm(K);
            for (uint32_t i = 0; i < K; ++i) { ndp[i] = dptrs[perm[i]]; ndm[i] = dmats[perm[i]]; }
            dptrs.swap(ndp);
            dmats.swap(ndm);
        }
    }

    // 1. Allocate contiguous material metadata & mega_meta ring slices (lock-free CAS!)
    uint32_t bp_base   = sm_alloc_ring_range(dev->rast.batch_meta_cursor, K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
    uint32_t meta_base = sm_alloc_ring_range(dev->rast.mega_meta_cursor,  K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);

    uint32_t cv_cur = 0, ts_cur = 0;
    const bool can_idx_reuse = sm_idx_reuse_enabled(dev, B0.slot_id);
    bool any_idx_elig = false;
    uint32_t idx_elig_tris = 0u;
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *dptrs[i];
        uint32_t m = dmats[i];
        const SmPipeline* fp = mats[m]->fs_owner_pipe;
        bool copy_push  = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok) || (fp && fp->fs_batched_push_ok);
        bool copy_dyn   = (fp && fp->fs_batched_dyn_ubo_ok);
        bool copy_fs_bl = (fp && fp->fs_bindless_ok);
        bool copy_vs_bl = (d.vs_owner_pipe && d.vs_owner_pipe->vs_bindless_ok);
        if (copy_push && d.push_size > 0)
            memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, d.push_data, std::min(d.push_size, 128u));
        if (copy_dyn)
            dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
        if (copy_vs_bl)
            memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), &d.mat_entry, sizeof(SmBindlessMatEntry));
        else if (copy_fs_bl)
            memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), &d.mat_entry, offsetof(SmBindlessMatEntry, vs_ubo_lo));

        uint32_t cv_b = any_ind ? 0u : cv_cur;
        uint32_t ts_b = any_ind ? 0u : ts_cur;
        auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
        if (mats[m]->vert_stride_vec4 != common_stride) vup->vert_stride_vec4 = common_stride;
        if (!any_ind) {
            if (cv_b != d.clip_vert_base) vup->clip_vert_base = cv_b;
            cv_cur += d.total_verts;
            ts_cur += d.total_tris;
        }
        SmMegaDrawMeta mm{};
        mm.ind_w_off       = d.ind_w_off;
        mm.count_w_off     = d.count_w_off;
        mm.draw_idx        = d.draw_idx;
        mm.vs_ubo_slot     = d.vs_slot;
        mm.indexed         = d.indexed;
        mm.topo_code       = (d.topo_code & 0xFFFFu) | ((m & 0x3Fu) << 16u);
        mm.bin_rflags      = d.bin_rflags;
        mm.bin_rflags2     = d.bin_rflags2 | ((is_discard || is_blend_peel) ? 4u : 0u);
        mm.vp_x            = d.vp.x;       mm.vp_y     = d.vp.y;
        mm.vp_w            = d.vp.width;   mm.vp_h     = d.vp.height;
        mm.vp_min_d        = d.vp.minDepth; mm.vp_max_d = d.vp.maxDepth;
        mm.sc_x0           = d.sc_x0;      mm.sc_y0    = d.sc_y0;
        mm.sc_x1           = d.sc_x1;      mm.sc_y1    = d.sc_y1;
        mm.dbias_const     = d.dbias_const; mm.dbias_slope = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
        mm.min_db          = d.min_db;     mm.max_db   = d.max_db;
        mm.total_verts     = d.total_verts;
        mm.total_tris      = d.total_tris;
        mm.tris_per_inst   = std::max(d.tris_per_inst, 1u);
        mm.verts_per_inst  = std::max(d.verts_per_inst, 1u);
        mm.clip_vert_base  = cv_b;
        mm.tri_setup_base  = ts_b;
        mm.tri_prefix_end  = ts_b + d.total_tris;
        mm.vert_prefix_end = cv_b + d.total_verts;
        mm.mat_meta_slot   = bp_base + i;
        memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
        if (dev->rast.mega_ind_bda_ptr) {
            dev->rast.mega_ind_bda_ptr[(size_t)(meta_base + i) * 2u + 0u] = d.ind_buf_bda;
            dev->rast.mega_ind_bda_ptr[(size_t)(meta_base + i) * 2u + 1u] = d.cnt_buf_bda;
        }
        if (can_idx_reuse) {
            bool d_elig = (d.indexed != 0u && d.idx_bda != 0ULL && d.idx_type_code != 0u &&
                           d.topo_code <= 2u && !(d.topo_code == 2u && d.idx_prim_restart));
            if (d_elig) { any_idx_elig = true; idx_elig_tris += d.total_tris; }
            SmMegaIdxMeta im{};
            im.idx_bda_lo   = (uint32_t)(d.idx_bda & 0xFFFFFFFFULL);
            im.idx_bda_hi   = (uint32_t)(d.idx_bda >> 32);
            im.idx_byte_off = d.idx_byte_off;
            im.first_index  = d.idx_first;
            im.flags        = ((uint32_t)d.idx_type_code & 3u) | (d.idx_prim_restart ? 4u : 0u) | (d_elig ? 8u : 0u);
            im.min_idx      = 0u;
            im.span         = d.idx_cache_gen;
            im.max_elem     = d.idx_max_elem;
            memcpy(dev->rast.mega_idx_ptr + (meta_base + i), &im, sizeof(SmMegaIdxMeta));
        }
    }
    const bool use_mega_idx_reuse = can_idx_reuse && any_idx_elig && (any_ind || idx_elig_tris >= 128u);
    total_v = cv_cur;
    total_t = ts_cur;

    // Pure-write patch of each material's SmFsParamsUBO (0 WC BAR1 readbacks; ws_cursor_idx=0 -> exact per-mat indirect!)
    // v1.5 Per-Layer Active-Tile Compaction: Layer L material m reads its own active_tiles[(1 + L*64 + m)*num_tiles]
    // and dispatches from its own indirect header (5120 / 6144+...), skipping 70-90% empty Layer 1..5 tiles!
    const bool per_layer_nanite = ((is_blend_peel || (is_discard && !depth_only_atomic)) && kDP > 1u &&
                                   ((uint64_t)(1u + kDP * 64u) * (uint64_t)num_tiles <= (uint64_t)S.cap_active_tiles));
    const uint32_t nanite_topo_packed = (M & 0xFFu) | (per_layer_nanite ? ((kDP & 0xFu) << 8u) : 0u);
    uint32_t lay_slots[6][64];
    for (uint32_t m = 0; m < M; ++m) {
        if ((!is_discard && !is_blend_peel) || depth_only_atomic) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + mats[m]->fs_slot * sizeof(SmFsParamsUBO));
            if (mats[m]->vert_stride_vec4 != common_stride) fup->vert_stride_vec4 = common_stride;
            fup->batch_push_base = bp_base;
            fup->peel_in_base    = (m + 1u) * num_tiles;
            fup->ws_cursor_idx   = 0u;
            if (depth_only_atomic) {
                fup->extra_cfg     = (mats[m]->fs_extra_cfg & ~(7u << 12u)) | 2048u | ((kDP & 7u) << 12u);
                fup->mat_filter_id = 0x80000000u | 0x40000000u | (greater_wins ? 0x20000000u : 0u) | (m & 0x3Fu);
            } else {
                fup->extra_cfg     = mats[m]->fs_extra_cfg | 2048u; // keep_vis=1 -> 100% read-only VisBuf during concurrent M FS!
                fup->mat_filter_id = 0x80000000u | (m & 0x3Fu);
            }
            lay_slots[0][m] = mats[m]->fs_slot;
        } else {
            // Layered Concurrent Color Discard OR Strict-Order BlendPeel Nanite: kDP layer slots copied from CPU L1 shadow (0 WC readback!)
            const uint32_t mode_flag = is_blend_peel ? 0x08000000u : 0x10000000u;
            for (uint32_t L = 0u; L < kDP; ++L) {
                uint32_t s_l = (L == 0u) ? mats[m]->fs_slot
                                         : (dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
                lay_slots[L][m] = s_l;
                SmFsParamsUBO fu = mats[m]->fs_ubo_cpu;
                fu.vert_stride_vec4 = common_stride;
                fu.batch_push_base  = bp_base;
                fu.peel_in_base     = (per_layer_nanite ? (1u + L * 64u + m) : (1u + m)) * num_tiles;
                fu.ws_cursor_idx    = 0u;
                fu.extra_cfg        = (mats[m]->fs_extra_cfg & ~((7u << 12u) | 32768u)) | 2048u;
                fu.mat_filter_id    = 0x80000000u | mode_flag | ((L & 7u) << 8u) | (m & 0x3Fu);
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + s_l * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));
            }
        }
    }

    // Group homogeneous VS runs across all K draws
    struct SmVsRun { uint32_t r0, len, verts, ws_vs_idx; };
    std::vector<SmVsRun> vs_runs;
    uint32_t num_ws_vs_runs = 0;
    auto same_vs_run = [](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool {
        if (a.vs_pipe != b.vs_pipe || a.vs_layout != b.vs_layout || a.vs_ds != b.vs_ds) return false;
        const SmPipeline* vp = a.vs_owner_pipe;
        uint32_t umask = vp ? vp->vs_used_set_mask : 0xFFFFFFFFu;
        bool bpush = vp && vp->vs_batched_push_ok;
        bool bdubo = vp && vp->vs_batched_dyn_ubo_ok;
        bool upush = !vp || vp->vs_uses_push_constants;
        for (uint32_t s = 0; s < a.sm_set_index && s < 8u; ++s) {
            if (!(umask & (1u << s))) continue;
            bool ma = (a.app_set_mask & (1u << s)) != 0u;
            bool mb = (b.app_set_mask & (1u << s)) != 0u;
            if (ma != mb) return false;
            if (ma) {
                if (a.app_sets[s] != b.app_sets[s] || a.app_dyn_cnt[s] != b.app_dyn_cnt[s]) return false;
                for (uint32_t k = 0; k < a.app_dyn_cnt[s]; ++k) {
                    if (bdubo && s == vp->vs_dyn_ubo_set && k == vp->vs_dyn_ubo_slot) continue;
                    if (a.app_dyn_off[s][k] != b.app_dyn_off[s][k]) return false;
                }
            }
        }
        if (upush && !bpush) {
            if (a.push_size != b.push_size) return false;
            if (a.push_size > 0 && memcmp(a.push_data, b.push_data, a.push_size) != 0) return false;
        }
        return true;
    };
    vs_runs.reserve(32);
    for (uint32_t i = 0; i < K; ) {
        uint32_t j = i + 1u;
        uint32_t rv = dptrs[i]->total_verts;
        while (j < K && same_vs_run(*dptrs[i], *dptrs[j])) { rv += dptrs[j]->total_verts; ++j; }
        uint32_t len = j - i;
        uint32_t ws_idx = 0xFFFFFFFFu;
        if ((any_ind || use_mega_idx_reuse || len >= 2u) && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ws_idx = num_ws_vs_runs++;
        vs_runs.push_back({i, len, rv, ws_idx});
        i = j;
    }

    // PASS 0 / 0.5 / 0.75: v1.7 Hopper Single-Launch Fused Nanite Reset + LUT Pack + BDA IndPrep + redux.sync IdxScan!
    static const bool kXraySubN = (getenv("SMRAST_XRAY_SUB") != nullptr);
    SmCommandBuffer* sub_cb = (kXraySubN && K >= 100u) ? scb : nullptr;
    bool hopper_fip_done = false;
    if (can_hopper_fip && (any_ind || use_mega_idx_reuse)) {
        uint32_t fip_flags = (use_mega_idx_reuse ? 1u : 0u) | (any_ind ? 4u : 0u);
        {
            SmXrayGpuScope _xg_fip(sub_cb, 7, "  -> N.FusedIP(K=%u ir=%d)", K, (int)use_mega_idx_reuse);
            hopper_fip_done = sm_hopper_try_fused_indprep_idxscan(
                scb, meta_base, K, B0.extra_v_base, B0.extra_t_base, cap_tiles, num_ws_vs_runs, nanite_topo_packed, fip_flags, B0.slot_id);
        }
        if (hopper_fip_done) {
            emit_bin_to_indirect_barrier(scb);
        }
    }
    if (!hopper_fip_done && any_ind) {
        uint32_t n_ind_runs = 0u;
        for (uint32_t r0 = 0; r0 < K; ) {
            VkDescriptorSet rds = VK_NULL_HANDLE; uint32_t r1 = r0;
            while (r1 < K) { VkDescriptorSet di = dptrs[r1]->ind_prep_ds; if (di) { if (!rds) rds = di; else if (di != rds) break; } ++r1; }
            n_ind_runs++; r0 = r1;
        }
        SmXrayGpuScope _xg_ip(sub_cb, 7, "  -> N.IndPrep(K=%u ir=%u)", K, n_ind_runs);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        for (uint32_t r0 = 0; r0 < K; ) {
            VkDescriptorSet run_ds = VK_NULL_HANDLE;
            uint32_t r1 = r0;
            while (r1 < K) {
                VkDescriptorSet ds_i = dptrs[r1]->ind_prep_ds;
                if (ds_i != VK_NULL_HANDLE) {
                    if (run_ds == VK_NULL_HANDLE) run_ds = ds_i;
                    else if (ds_i != run_ds) break;
                }
                ++r1;
            }
            if (run_ds == VK_NULL_HANDLE) {
                for (uint32_t q = 0; q < K; ++q) if (dptrs[q]->ind_prep_ds) { run_ds = dptrs[q]->ind_prep_ds; break; }
            }
            if (r0 > 0u) emit_pure_compute_barrier(scb);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &run_ds, 0, nullptr);
            struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                meta_base, r1 - r0, cap_tiles, (r0 == 0u) ? K : 0u, (r0 == 0u) ? nanite_topo_packed : 0u, B0.extra_v_base, B0.extra_t_base,
                0xFFFFFFFFu, r0, 0xFFFFFFFAu, (r0 == 0u) ? num_ws_vs_runs : 0u
            };
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
            dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
            r0 = r1;
        }
        emit_bin_to_indirect_barrier(scb);
    } else if (!hopper_fip_done && S.direct_reset_ds) {
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
            meta_base, K, cap_tiles, 2u, nanite_topo_packed, total_v, total_t,
            0xFFFFFFFFu, 0u, 0xFFFFFFF9u, num_ws_vs_runs
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        emit_pure_compute_barrier(scb);
    } else if (!hopper_fip_done) {
        uint32_t n_d2m = (K + 3u) >> 2u;
        uint32_t d2m_words[512];
        memset(d2m_words, 0, n_d2m * 4u);
        for (uint32_t i = 0; i < K; ++i) d2m_words[i >> 2u] |= ((uint32_t)dmats[i] << ((i & 3u) * 8u));
        uint32_t mdisp_init[256];
        for (uint32_t m = 0; m < M; ++m) {
            mdisp_init[m * 4u + 0u] = 0u; mdisp_init[m * 4u + 1u] = 1u;
            mdisp_init[m * 4u + 2u] = 1u; mdisp_init[m * 4u + 3u] = 0u;
        }
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5120u * 4u, M * 16u, mdisp_init);
        if (per_layer_nanite) {
            for (uint32_t lay = 1u; lay < kDP; ++lay)
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(SM_DC_NANITE_LAY_BASE + (lay - 1u) * 256u) * 4u, M * 16u, mdisp_init);
        }
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5632u * 4u, n_d2m * 4u, d2m_words);
        static const uint32_t kZeroMeta[2] = {0u, 0u};
        static const uint32_t kZeroActiveAndBatch[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActiveAndBatch);
        uint32_t ws_init[32] = {0u};
        ws_init[SM_DC_MEGA_TOTAL_TRIS  - SM_DC_WS_BASE] = total_t;
        ws_init[SM_DC_MEGA_TOTAL_VERTS - SM_DC_WS_BASE] = total_v;
        ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 1u] = 1u;
        ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 2u] = 1u;
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, ws_init);
        if (num_ws_vs_runs > 0u) {
            static const uint32_t kZeroVsCurs[SM_DC_WS_MEGA_VS_MAX] = {0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u,
                                    num_ws_vs_runs * 4u, kZeroVsCurs);
        }
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }

    // PASS 0.75 (v1.5 GPU-Driven Indexed VS Vertex Reuse): Parallel index scan + vertex compaction across all K draws!
    if (!hopper_fip_done && use_mega_idx_reuse) {
        SmXrayGpuScope _xg_is(sub_cb, 7, "  -> N.IdxScan(K=%u)", K);
        uint32_t scan_wgs = std::clamp<uint32_t>((K + 3u) / 4u, 1u, max_pers_wgs);
        SmIdxScanPC spc = { 1u, meta_base, K, scan_wgs, B0.extra_v_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        dev->fn.CmdDispatch(scb->real_cb, scan_wgs, 1, 1);
        emit_bin_to_indirect_barrier(scb);
    }

    // PASS 1: Parallel Barrier-Free Persistent Mega-VS across all K draws (Multi-Queue DAG Fan-Out on H20 qf[2]!)
    auto record_vs_run_on_cb = [&](VkCommandBuffer target_cb, const SmVsRun& run,
                                   VkPipeline& last_vp, VkPipelineLayout& last_vpl, VkDescriptorSet last_sets[8]) {
        auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
            if (d.vs_pipe != last_vp) { dev->fn.CmdBindPipeline(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe); last_vp = d.vs_pipe; }
            bool lc = (d.vs_layout != last_vpl);
            if (lc) {
                last_vpl = d.vs_layout;
                for (int s = 0; s < 8; ++s) last_sets[s] = VK_NULL_HANDLE;
                if (d.vs_owner_pipe && d.vs_owner_pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && d.sm_set_index < 15u) {
                    dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                }
            }
            uint32_t vs_umask = d.vs_owner_pipe ? d.vs_owner_pipe->vs_used_set_mask : 0xFFFFFFFFu;
            for (uint32_t s = 0; s < d.sm_set_index && s < 8u; ++s) {
                if ((d.app_set_mask & (1u << s)) && (vs_umask & (1u << s))) {
                    if (lc || d.app_sets[s] != last_sets[s] || d.app_dyn_cnt[s] > 0) {
                        dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                      s, 1, &d.app_sets[s], d.app_dyn_cnt[s],
                                                      d.app_dyn_cnt[s] ? d.app_dyn_off[s] : nullptr);
                        last_sets[s] = d.app_sets[s];
                    }
                }
            }
            bool vs_upush = (!d.vs_owner_pipe || d.vs_owner_pipe->vs_uses_push_constants);
            bool vs_bpush = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok);
            if (vs_upush && !vs_bpush && d.push_size > 0 && d.vs_pl && !d.vs_pl->push_ranges.empty()) {
                for (const auto& pr : d.vs_pl->push_ranges) {
                    if (pr.offset < d.push_size) {
                        uint32_t sz = std::min(pr.size, d.push_size - pr.offset);
                        if (sz > 0) dev->fn.CmdPushConstants(target_cb, d.vs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, d.push_data + pr.offset);
                    }
                }
            }
        };
        const auto& d0 = *dptrs[run.r0];
        bind_vs_draw_state(d0);
        if (run.ws_vs_idx != 0xFFFFFFFFu) {
            uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
            auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
            SmVsParamsUBO tmp{};
            tmp.vs_pad[0] = (run.len & 0xFFFFu) | (run.ws_vs_idx << 16u);
            tmp.vs_pad[1] = meta_base + run.r0;
            memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
            uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                          d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
            if ((any_ind || use_mega_idx_reuse) && vs_runs.size() == 1u) {
                dev->fn.CmdDispatchIndirect(target_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_VS_IND * 4u);
            } else {
                uint32_t vs_cap = max_pers_wgs * 2u;
                uint32_t min_run_wgs = (vs_runs.size() <= 48u) ? std::max<uint32_t>(64u, max_pers_wgs / 2u) : 32u;
                uint32_t ind_cap = std::min<uint32_t>(vs_cap, std::max<uint32_t>(min_run_wgs, run.len * 16u));
                uint32_t vs_wgs = any_ind ? ind_cap : std::min<uint32_t>(vs_cap, std::max<uint32_t>(1u, (run.verts + 63u) / 64u));
                dev->fn.CmdDispatch(target_cb, vs_wgs, 1, 1);
            }
        } else if (any_ind) {
            emit_pure_compute_barrier(scb);
            static const uint32_t kZ = 0u;
            dev->fn.CmdUpdateBuffer(target_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, 4u, &kZ);
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
            uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
            auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
            SmVsParamsUBO tmp{};
            tmp.vs_pad[0] = (run.len & 0xFFFFu);
            tmp.vs_pad[1] = meta_base + run.r0;
            memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
            uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                          d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
            dev->fn.CmdDispatch(target_cb, std::min(max_pers_wgs, 78u), 1, 1);
        } else {
            for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                const auto& d = *dptrs[i];
                if (i > run.r0) bind_vs_draw_state(d);
                if (d.vs_owner_pipe && (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok))
                    reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = bp_base + i;
                uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                              d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                dev->fn.CmdDispatch(target_cb, (d.total_verts + 63u) / 64u, 1, 1);
            }
        }
    };
    if (g_sm_diag_en) g_sm_prof.vs_runs_total.fetch_add(vs_runs.size(), std::memory_order_relaxed);
    {
    SmXrayGpuScope _xg_vs(sub_cb, 7, "  -> N.VS(runs=%zu idxr=%d)", vs_runs.size(), (int)use_mega_idx_reuse);
    static const uint32_t kDagVsLanes = []() -> uint32_t {
        const char* s = getenv("SMRAST_DAG_VS_LANES");
        return (s && s[0]) ? (uint32_t)std::clamp(atoi(s), 1, 6) : 3u;
    }();
    static const uint32_t kDagVsMinRuns = []() -> uint32_t {
        const char* s = getenv("SMRAST_DAG_VS_MIN_RUNS");
        return (s && s[0]) ? (uint32_t)std::max(2, atoi(s)) : 16u;
    }();
    bool all_vs_ws_ok = true;
    for (const auto& r : vs_runs) if (r.ws_vs_idx == 0xFFFFFFFFu && any_ind) { all_vs_ws_ok = false; break; }
    bool did_dag_vs = false;
    if (kDagVsLanes >= 2u && vs_runs.size() >= kDagVsMinRuns && all_vs_ws_ok && sm_dag_enabled(dev, scb)) {
        did_dag_vs = sm_dag_fork_and_join(scb, kDagVsLanes, [&](uint32_t lane, uint32_t nlanes, VkCommandBuffer wcb) {
            VkPipeline l_vp = VK_NULL_HANDLE;
            VkPipelineLayout l_vpl = VK_NULL_HANDLE;
            VkDescriptorSet l_sets[8] = {VK_NULL_HANDLE};
            for (size_t ri = lane; ri < vs_runs.size(); ri += nlanes) {
                record_vs_run_on_cb(wcb, vs_runs[ri], l_vp, l_vpl, l_sets);
            }
        });
    }
    if (!did_dag_vs) {
        VkPipeline last_vp = VK_NULL_HANDLE;
        VkPipelineLayout last_vpl = VK_NULL_HANDLE;
        VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
        for (const auto& run : vs_runs) record_vs_run_on_cb(scb->real_cb, run, last_vp, last_vpl, last_sets);
    }
    } // end N.VS scope
    emit_pure_compute_barrier(scb);

    // PASS 2 + PASS 3: Hopper Native sm_90a Mega-Uber (Mega-Bin + GridBarrier + Fine + 64-Mat Nanite Classifier) or Bin -> Fine
    const auto& d0 = *dptrs[0];
    bool uni_state = true;
    bool nanite_uber_ok = (!is_discard && !is_blend_peel);
    bool nanite_dpx_bin_ok = true;
    for (uint32_t i = 0u; i < K; ++i) {
        const auto& di = *dptrs[i];
        if (i > 0u && uni_state) {
            if (di.bin_rflags != d0.bin_rflags || di.bin_rflags2 != d0.bin_rflags2 ||
                di.sc_x0 != d0.sc_x0 || di.sc_y0 != d0.sc_y0 || di.sc_x1 != d0.sc_x1 || di.sc_y1 != d0.sc_y1 ||
                di.vp.x != d0.vp.x || di.vp.y != d0.vp.y || di.vp.width != d0.vp.width || di.vp.height != d0.vp.height ||
                di.vp.minDepth != d0.vp.minDepth || di.vp.maxDepth != d0.vp.maxDepth ||
                di.dbias_const != d0.dbias_const || di.dbias_slope != d0.dbias_slope || di.dbias_clamp != d0.dbias_clamp ||
                di.min_db != d0.min_db || di.max_db != d0.max_db) { uni_state = false; }
        }
        uint32_t topo = (di.bin_rflags >> 8u) & 7u;
        if (nanite_dpx_bin_ok) {
            if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                (di.bin_rflags2 & (8u | 16u | 131072u | 262144u)) != 0u) {
                nanite_dpx_bin_ok = false;
            }
        }
        if (nanite_uber_ok) {
            if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                ((di.bin_rflags2 >> 5u) & 0xFu) != 0u || ((di.bin_rflags2 >> 19u) & 7u) != 0u ||
                (di.bin_rflags2 & 131072u) != 0u) {
                nanite_uber_ok = false;
            }
        }
    }
    uint32_t b_fl  = uni_state ? d0.bin_rflags : B0.fine_rflags;
    uint32_t b_fl2 = (uni_state ? (d0.bin_rflags2 | 65536u) : 0u) | 32768u |
                     ((is_discard || is_blend_peel) ? 4u : 0u) |
                     (use_mega_idx_reuse ? 4194304u : 0u);
    uint64_t n_dep_bda = B0.dep_img ? B0.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    uint64_t n_hiz_bda = (B0.dep_img && B0.dep_img->hiz_bda) ? B0.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
    bool nanite_uber_done = false;
    if (nanite_uber_ok) {
        uint32_t u_fine_f2 = B0.fine_rflags2 | 65536u;
        SmXrayGpuScope _xg_ub(sub_cb, 7, "  -> N.Uber(K=%u)", K);
        nanite_uber_done = sm_hopper_try_uber_mega_bin_fine(
            scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
            S.tile_bins_bda, S.vis_bda, n_dep_bda, S.active_tiles_bda,
            n_hiz_bda, S.ind_disp_bda, dev->rast.mega_meta_bda,
            use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
            meta_base, K, common_stride, B0.W, B0.H, B0.tx, B0.ty, SM_MAX_TRIS_PER_TILE,
            b_fl, b_fl2, B0.fine_rflags, u_fine_f2,
            d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
            d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
            d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
            B0.extra_v_base, B0.extra_t_base, cap_tiles, S.sync_bda);
    }
    const VkDeviceSize pers_tile_ind_off = (VkDeviceSize)SM_DC_PERS_TILE_IND * 4u;
    if (!nanite_uber_done) {
        {
            SmXrayGpuScope _xg_bn(sub_cb, 7, "  -> N.Bin(K=%u)", K);
            uint32_t hbin_ctas = any_ind
                ? std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 6u), 468u)
                : std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 6u), std::max<uint32_t>(1u, (total_t + 127u) / 128u));
            bool n_hopper_bin_ok = nanite_dpx_bin_ok && sm_hopper_try_dpx_bin(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, n_dep_bda, S.active_tiles_bda,
                S.ind_disp_bda, n_hiz_bda, dev->rast.mega_meta_bda,
                use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
                0u, common_stride, B0.W, B0.H, B0.tx, B0.ty, SM_MAX_TRIS_PER_TILE,
                b_fl, b_fl2, d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1, 1u, 1u, B0.extra_v_base, B0.extra_t_base,
                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
                meta_base, K, cap_tiles, hbin_ctas);
            if (!n_hopper_bin_ok) {
                SmBinPC bpc = { 0u, common_stride, B0.W, B0.H, B0.tx, B0.ty, SM_MAX_TRIS_PER_TILE, b_fl,
                                d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                                1u, 1u, B0.extra_v_base, B0.extra_t_base,
                                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.line_width,
                                meta_base, K, b_fl2, d0.min_db, d0.max_db, cap_tiles };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        use_mega_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B0.bin_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
                if (any_ind) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_BIN_IND * 4u);
                else         dev->fn.CmdDispatch(scb->real_cb, std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (total_t + 63u) / 64u)), 1, 1);
            }
        }
        emit_bin_to_indirect_barrier(scb);

        // PASS 3: ONE Persistent Fine (+ Top-K Register Peeling if discard;/BlendPeel) + Inline 64-Bit Nanite Per-Material Tile Classifier!
        uint32_t fine_ws_f2 = pers_fine ? (4u | ((SM_DC_WS_FINE_0 - SM_DC_WS_BASE) << 3u)) : 0u;
        uint32_t fine_pm    = is_blend_peel ? 5u : (is_discard ? 4u : 0u);
        uint32_t fine_f2    = B0.fine_rflags2 | fine_ws_f2 | 65536u |
                              (per_layer_nanite ? 131072u : 0u) |
                              (is_blend_peel ? 2u : 0u) | ((is_discard || is_blend_peel) ? ((kDP & 7u) << 13u) : 0u);
        SmFinePC fpc = { B0.W, B0.H, B0.tx, SM_MAX_TRIS_PER_TILE, B0.fine_rflags, B0.ty,
                         fine_pm, 0u, B0.min_db, B0.max_db, fine_f2, cap_tiles };
        uint32_t n_fine_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
        SmXrayGpuScope _xg_fn(sub_cb, 7, "  -> N.Fine(pm=%u kDP=%u pl=%d)", fine_pm, kDP, (int)per_layer_nanite);
        bool n_hopper_fine_ok = false;
        if (fine_pm == 0u) {
            n_hopper_fine_ok = sm_hopper_try_fine_v17(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                S.vis_bda, n_dep_bda, S.active_tiles_bda, n_hiz_bda, S.ind_disp_bda, 0ULL,
                B0.W, B0.H, B0.tx, B0.ty, SM_MAX_TRIS_PER_TILE,
                fpc.flags, fpc.flags2, B0.min_db, B0.max_db, cap_tiles,
                0u, 0u, 0u, 0u, n_fine_wgs);
            if (!n_hopper_fine_ok) {
                n_hopper_fine_ok = sm_hopper_try_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, n_dep_bda, S.active_tiles_bda, n_hiz_bda, S.ind_disp_bda,
                    B0.W, B0.H, B0.tx, B0.ty, SM_MAX_TRIS_PER_TILE,
                    fpc.flags, fpc.flags2, B0.min_db, B0.max_db, cap_tiles, n_fine_wgs);
            }
        } else if (fine_pm == 4u) {
            n_hopper_fine_ok = sm_hopper_try_fine_sp(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                S.vis_bda, n_dep_bda, S.active_tiles_bda, n_hiz_bda, S.ind_disp_bda,
                B0.W, B0.H, B0.tx, B0.ty, SM_MAX_TRIS_PER_TILE,
                fpc.flags, fpc.flags2, B0.min_db, B0.max_db, cap_tiles, n_fine_wgs);
        } else if (fine_pm == 5u) {
            n_hopper_fine_ok = sm_hopper_try_fine_bpeel(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                S.vis_bda, n_dep_bda, S.active_tiles_bda, S.ind_disp_bda, 0ULL,
                B0.W, B0.H, B0.tx, B0.ty, SM_MAX_TRIS_PER_TILE,
                fpc.flags, fpc.flags2, B0.min_db, B0.max_db, cap_tiles,
                0u, 0u, 0u, 0u, n_fine_wgs);
        }
        if (!n_hopper_fine_ok) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
        }
    }
    emit_bin_to_indirect_barrier(scb);

    // PASS 4: M CONCURRENT BARRIER-FREE Indirect FS Dispatches (Multi-Queue DAG Fan-Out + Descriptor Bind Dedup!)
    const uint32_t num_lay_passes = (is_blend_peel || (is_discard && !depth_only_atomic)) ? kDP : 1u;
    {
    SmXrayGpuScope _xg_fs(sub_cb, 7, "  -> N.FS(M=%u L=%u doa=%d)", M, num_lay_passes, (int)depth_only_atomic);
    static const uint32_t kDagFsLanes = []() -> uint32_t {
        const char* s = getenv("SMRAST_DAG_FS_LANES");
        return (s && s[0]) ? (uint32_t)std::clamp(atoi(s), 1, 6) : 3u;
    }();
    static const uint32_t kDagFsMinM = []() -> uint32_t {
        const char* s = getenv("SMRAST_DAG_FS_MIN_M");
        return (s && s[0]) ? (uint32_t)std::max(2, atoi(s)) : 16u;
    }();
    auto record_fs_mat = [&](VkCommandBuffer target_cb, uint32_t L, uint32_t m,
                             VkPipelineLayout& last_fpl, VkDescriptorSet last_fsets[8], uint32_t& last_bl_set) {
        auto& Bm = *mats[m];
        auto* fp = Bm.fs_owner_pipe;
        VkPipelineLayout fpl = fp->layout->sm_fs_layout;
        bool lc = (fpl != last_fpl);
        if (lc) {
            last_fpl = fpl;
            for (int s = 0; s < 8; ++s) last_fsets[s] = VK_NULL_HANDLE;
            last_bl_set = 0xFFFFFFFFu;
        }
        uint32_t fs_dyn_off = lay_slots[L][m] * (uint32_t)sizeof(SmFsParamsUBO);
        dev->fn.CmdBindPipeline(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fp->fs_comp_pipe);
        uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
        for (uint32_t s = 0; s < fp->layout->sm_set_index && s < 8u; ++s) {
            if ((Bm.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                if (lc || Bm.fs_app_sets[s] != last_fsets[s] || Bm.fs_app_dyn_cnt[s] > 0) {
                    dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                  s, 1, &Bm.fs_app_sets[s], Bm.fs_app_dyn_cnt[s],
                                                  Bm.fs_app_dyn_cnt[s] ? Bm.fs_app_dyn_off[s] : nullptr);
                    last_fsets[s] = Bm.fs_app_sets[s];
                }
            }
        }
        dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                      fp->layout->sm_set_index, 1, &Bm.fs_ds, 1, &fs_dyn_off);
        if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
            uint32_t bl_idx = fp->layout->sm_set_index + 1u;
            if (lc || last_bl_set != bl_idx) {
                dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                              bl_idx, 1, &dev->rast.bindless_ds, 0, nullptr);
                last_bl_set = bl_idx;
            }
        }
        if (!fp->fs_batched_push_ok && Bm.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
            for (const auto& pr : fp->layout->push_ranges) {
                if (pr.offset < Bm.fs_push_size) {
                    uint32_t sz = std::min(pr.size, Bm.fs_push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(target_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, Bm.fs_push_data + pr.offset);
                }
            }
        }
        const uint32_t hdr_base = (per_layer_nanite && L > 0u) ? (SM_DC_NANITE_LAY_BASE + (L - 1u) * 256u) : 5120u;
        dev->fn.CmdDispatchIndirect(target_cb, S.ind_disp_buf, (VkDeviceSize)(hdr_base + m * 4u) * 4u);
    };
    for (uint32_t L = 0u; L < num_lay_passes; ++L) {
        bool did_dag_fs = false;
        if (kDagFsLanes >= 2u && M >= kDagFsMinM && sm_dag_enabled(dev, scb)) {
            did_dag_fs = sm_dag_fork_and_join(scb, kDagFsLanes, [&](uint32_t lane, uint32_t nlanes, VkCommandBuffer wcb) {
                VkPipelineLayout l_fpl = VK_NULL_HANDLE;
                VkDescriptorSet l_fsets[8] = {VK_NULL_HANDLE};
                uint32_t l_bl = 0xFFFFFFFFu;
                for (uint32_t m = lane; m < M; m += nlanes) {
                    record_fs_mat(wcb, L, m, l_fpl, l_fsets, l_bl);
                }
            });
        }
        if (!did_dag_fs) {
            VkPipelineLayout last_fpl = VK_NULL_HANDLE;
            VkDescriptorSet last_fsets[8] = {VK_NULL_HANDLE};
            uint32_t last_bl = 0xFFFFFFFFu;
            for (uint32_t m = 0; m < M; ++m) record_fs_mat(scb->real_cb, L, m, last_fpl, last_fsets, last_bl);
        }
        emit_pure_compute_barrier(scb);
    }
    } // end N.FS scope

    // PASS 5: ONE Hi-Z Refresh + Inline Multi-Layer VisBuf Clear (zeros all kDP vis_px slices on active tiles cleanly!)
    bool do_hiz = (B0.eff_dwrite && B0.can_use_hiz);
    struct { uint32_t w, h, tx, d2d, ty, ws_cursor; } hpc = {
        B0.W, B0.H, B0.tx, 2u | (do_hiz ? 0u : 4u) | ((kDP & 7u) << 3u), B0.ty, pers_dh ? SM_DC_WS_HIZ : 0u
    };
    {
        SmXrayGpuScope _xg_hz(sub_cb, 7, "  -> N.HiZ(do=%d kDP=%u)", (int)do_hiz, kDP);
        uint32_t n_tile_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
        if (!sm_hopper_try_hiz_update(scb, S.active_tiles_bda, n_dep_bda, n_hiz_bda,
                                      S.ind_disp_bda, S.vis_bda,
                                      hpc.w, hpc.h, hpc.tx, hpc.ty, hpc.d2d, hpc.ws_cursor, n_tile_wgs)) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pl, 0, 1, &B0.hiz_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.hiz_update_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
        }
    }
    if (do_hiz && B0.dep_img) B0.dep_img->hiz_has_occluders = true;

    emit_draw_end_barrier(scb);
    scb->comp_state_dirty = true;
    for (auto* bp : mats) {
        bp->active = false;
        bp->draws.clear();
        bp->accum_verts = 0;
        bp->accum_tris = 0;
    }
}

static void sm_flush_light_batch(SmCommandBuffer* scb) {
    auto& L = scb->light_batch;
    if (!L.active || (L.pairs.empty() && !L.has_pending_mark)) {
        L.active = false;
        L.has_pending_mark = false;
        L.pairs.clear();
        L.accum_verts = 0;
        L.accum_tris = 0;
        return;
    }
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(L.slot_id);
    const uint32_t N_pairs = (uint32_t)L.pairs.size();
    const bool has_um = L.has_pending_mark;
    const uint32_t N_total = N_pairs + (has_um ? 1u : 0u);
    const uint32_t K = N_total + N_pairs;

    std::vector<const SmBatchedDraw*> draws;
    draws.reserve(K);
    for (uint32_t p = 0; p < N_pairs; ++p) draws.push_back(&L.pairs[p].mark);
    if (has_um) draws.push_back(&L.pending_mark);
    for (uint32_t p = 0; p < N_pairs; ++p) draws.push_back(&L.pairs[p].shade);

    const uint32_t common_stride = (N_pairs > 0u) ? std::max(L.mark_vert_stride, L.shade_vert_stride) : L.mark_vert_stride;
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t num_tiles = L.tx * L.ty;
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint64_t vis_cap_px = (uint64_t)S.cur_w * (uint64_t)S.cur_h;
    const uint32_t K_MAX = std::max<uint32_t>(1u, std::min<uint32_t>(31u, (uint32_t)(vis_cap_px / std::max<uint64_t>(1ULL, (uint64_t)L.W * (uint64_t)L.H))));

    uint32_t bp_base   = sm_alloc_ring_range(dev->rast.batch_meta_cursor, K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
    uint32_t meta_base = sm_alloc_ring_range(dev->rast.mega_meta_cursor,  K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);

    uint32_t cv_cur = 0u, ts_cur = 0u;
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *draws[i];
        const auto* vp = d.vs_owner_pipe;
        if (d.push_size > 0 && vp && (vp->vs_batched_push_ok || vp->fs_batched_push_ok)) {
            memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, d.push_data, std::min(d.push_size, 128u));
        }
        if (vp && vp->fs_batched_dyn_ubo_ok) {
            dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
        }
        if (d.has_mat_entry) {
            if (vp && vp->vs_bindless_ok)
                memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), &d.mat_entry, sizeof(SmBindlessMatEntry));
            else if (vp && vp->fs_bindless_ok)
                memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), &d.mat_entry, offsetof(SmBindlessMatEntry, vs_ubo_lo));
        }
        auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
        vup->vert_stride_vec4 = common_stride;
        vup->clip_vert_base   = cv_cur;
        vup->vs_pad[1]        = bp_base + i;

        SmMegaDrawMeta mm{};
        mm.ind_w_off       = 0xFFFFFFFFu;
        mm.count_w_off     = 0xFFFFFFFFu;
        mm.draw_idx        = d.draw_idx;
        mm.vs_ubo_slot     = d.vs_slot;
        mm.indexed         = d.indexed;
        mm.topo_code       = d.topo_code;
        mm.bin_rflags      = d.bin_rflags & ~(8192u | 32768u); // no Pre-Bin Hi-Z, no direct_2d
        mm.bin_rflags2     = d.bin_rflags2 | 4u;               // always disable CuRast bypass
        mm.vp_x            = d.vp.x;       mm.vp_y     = d.vp.y;
        mm.vp_w            = d.vp.width;   mm.vp_h     = d.vp.height;
        mm.vp_min_d        = d.vp.minDepth; mm.vp_max_d = d.vp.maxDepth;
        mm.sc_x0           = d.sc_x0;      mm.sc_y0    = d.sc_y0;
        mm.sc_x1           = d.sc_x1;      mm.sc_y1    = d.sc_y1;
        mm.dbias_const     = d.dbias_const; mm.dbias_slope = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
        mm.min_db          = d.min_db;     mm.max_db   = d.max_db;
        mm.total_verts     = d.total_verts;
        mm.total_tris      = d.total_tris;
        mm.tris_per_inst   = std::max(d.tris_per_inst, 1u);
        mm.verts_per_inst  = std::max(d.verts_per_inst, 1u);
        mm.clip_vert_base  = cv_cur;
        mm.tri_setup_base  = ts_cur;
        mm.tri_prefix_end  = ts_cur + d.total_tris;
        mm.vert_prefix_end = cv_cur + d.total_verts;
        mm.mat_meta_slot   = bp_base + i;
        memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
        cv_cur += d.total_verts;
        ts_cur += d.total_tris;
    }

    auto same_vs_run = [](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool {
        if (a.vs_pipe != b.vs_pipe || a.vs_layout != b.vs_layout || a.vs_ds != b.vs_ds) return false;
        const SmPipeline* vp = a.vs_owner_pipe;
        uint32_t umask = vp ? vp->vs_used_set_mask : 0xFFFFFFFFu;
        bool bpush = vp && vp->vs_batched_push_ok;
        bool bdubo = vp && vp->vs_batched_dyn_ubo_ok;
        bool upush = !vp || vp->vs_uses_push_constants;
        for (uint32_t s = 0; s < a.sm_set_index && s < 8u; ++s) {
            if (!(umask & (1u << s))) continue;
            bool ma = (a.app_set_mask & (1u << s)) != 0u;
            bool mb = (b.app_set_mask & (1u << s)) != 0u;
            if (ma != mb) return false;
            if (ma) {
                if (a.app_sets[s] != b.app_sets[s] || a.app_dyn_cnt[s] != b.app_dyn_cnt[s]) return false;
                for (uint32_t k = 0; k < a.app_dyn_cnt[s]; ++k) {
                    if (bdubo && s == vp->vs_dyn_ubo_set && k == vp->vs_dyn_ubo_slot) continue;
                    if (a.app_dyn_off[s][k] != b.app_dyn_off[s][k]) return false;
                }
            }
        }
        if (upush && !bpush) {
            if (a.push_size != b.push_size) return false;
            if (a.push_size > 0 && memcmp(a.push_data, b.push_data, a.push_size) != 0) return false;
        }
        return true;
    };
    struct SmVsRun { uint32_t r0, len, verts, ws_vs_idx; };
    std::vector<SmVsRun> vs_runs;
    vs_runs.reserve(8);
    uint32_t num_ws_vs_runs = 0u;
    for (uint32_t i = 0; i < K; ) {
        uint32_t j = i + 1u;
        uint32_t rv = draws[i]->total_verts;
        while (j < K && same_vs_run(*draws[i], *draws[j])) { rv += draws[j]->total_verts; ++j; }
        uint32_t len = j - i;
        uint32_t ws_idx = (len >= 2u && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ? num_ws_vs_runs++ : 0xFFFFFFFFu;
        vs_runs.push_back({i, len, rv, ws_idx});
        i = j;
    }

    emit_compute_ready_barrier(scb);
    SM_GRAPH("FLUSH_LIGHT(cb=%p slot=%u N=%u um=%d %ux%u dep=%p)",
             (void*)scb, L.slot_id, N_pairs, (int)has_um, L.W, L.H, (void*)L.dep_img);
    SmXrayGpuScope _xg_dl(scb, 0, "DeferredLightBatch(N=%u um=%d K=%u vsr=%zu tris=%u %ux%u)",
                          N_pairs, (int)has_um, K, vs_runs.size(), ts_cur, L.W, L.H);

    // PASS 0: Single-CTA Reset + Prefix Sum (mode_flags = 2u -> reset peel headers + WS cursors + VS cursors)
    bool fip_ok = sm_hopper_try_fused_indprep_idxscan(
        scb, meta_base, K, L.extra_v_base, L.extra_t_base, cap_tiles, num_ws_vs_runs, 0u, 2u, L.slot_id);
    (void)fip_ok;
    emit_bin_to_indirect_barrier(scb);

    // PASS 1: Persistent Mega-VS (typically 2 dispatches total: 1 for all Mark A_p, 1 for all Shade B_p!)
    {
        VkPipeline last_vp = VK_NULL_HANDLE;
        VkPipelineLayout last_vpl = VK_NULL_HANDLE;
        VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
        auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
            if (d.vs_pipe != last_vp) { dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe); last_vp = d.vs_pipe; }
            bool lc = (d.vs_layout != last_vpl);
            if (lc) {
                last_vpl = d.vs_layout;
                for (int s = 0; s < 8; ++s) last_sets[s] = VK_NULL_HANDLE;
                if (d.vs_owner_pipe && d.vs_owner_pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && d.sm_set_index < 15u) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                }
            }
            uint32_t vs_umask = d.vs_owner_pipe ? d.vs_owner_pipe->vs_used_set_mask : 0xFFFFFFFFu;
            for (uint32_t s = 0; s < d.sm_set_index && s < 8u; ++s) {
                if ((d.app_set_mask & (1u << s)) && (vs_umask & (1u << s))) {
                    if (lc || d.app_sets[s] != last_sets[s] || d.app_dyn_cnt[s] > 0) {
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                      s, 1, &d.app_sets[s], d.app_dyn_cnt[s],
                                                      d.app_dyn_cnt[s] ? d.app_dyn_off[s] : nullptr);
                        last_sets[s] = d.app_sets[s];
                    }
                }
            }
            bool vs_upush = (!d.vs_owner_pipe || d.vs_owner_pipe->vs_uses_push_constants);
            bool vs_bpush = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok);
            if (vs_upush && !vs_bpush && d.push_size > 0 && d.vs_pl && !d.vs_pl->push_ranges.empty()) {
                for (const auto& pr : d.vs_pl->push_ranges) {
                    if (pr.offset < d.push_size) {
                        uint32_t sz = std::min(pr.size, d.push_size - pr.offset);
                        if (sz > 0) dev->fn.CmdPushConstants(scb->real_cb, d.vs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, d.push_data + pr.offset);
                    }
                }
            }
        };
        for (const auto& run : vs_runs) {
            const auto& d0 = *draws[run.r0];
            bind_vs_draw_state(d0);
            if (run.ws_vs_idx != 0xFFFFFFFFu) {
                uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
                SmVsParamsUBO tmp{};
                tmp.vs_pad[0] = (run.len & 0xFFFFu) | (run.ws_vs_idx << 16u);
                tmp.vs_pad[1] = meta_base + run.r0;
                memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
                uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                              d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
                uint32_t vs_wgs = std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (run.verts + 63u) / 64u));
                dev->fn.CmdDispatch(scb->real_cb, vs_wgs, 1, 1);
            } else {
                for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                    const auto& d = *draws[i];
                    if (i > run.r0) bind_vs_draw_state(d);
                    uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                    dev->fn.CmdDispatch(scb->real_cb, std::max<uint32_t>(1u, (d.total_verts + 63u) / 64u), 1, 1);
                }
            }
        }
    }
    emit_pure_compute_barrier(scb);

    // PASS 2: Hopper Native DPX Mega-Bin (per-draw state from mega_meta, CuRast & Pre-Bin Hi-Z disabled!)
    const auto& d0 = *draws[0];
    const uint64_t dep_bda = (L.dep_img && L.dep_img->attach_bda) ? L.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    const uint32_t b_fl  = d0.bin_rflags & ~(8192u | 32768u);
    const uint32_t b_fl2 = 32768u | 4u; // is_mega=1, no_curast=1, uni_state=0
    const uint32_t hbin_ctas = std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 6u), std::max<uint32_t>(1u, (ts_cur + 127u) / 128u));
    sm_hopper_try_dpx_bin(
        scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
        S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
        S.ind_disp_bda, dev->rast.dummy_buf_bda, dev->rast.mega_meta_bda, 0ULL,
        0u, common_stride, L.W, L.H, L.tx, L.ty, SM_MAX_TRIS_PER_TILE,
        b_fl, b_fl2, d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
        d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1, 1u, 1u, L.extra_v_base, L.extra_t_base,
        d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
        meta_base, K, cap_tiles, hbin_ctas);
    emit_pure_compute_barrier(scb);

    // PASS 3: Hopper Coalesced Deferred-Light In-Register Stencil + Multi-Layer VisBuf Fine
    const uint32_t dop_packed = (L.mark_dop & 7u) | ((L.shade_dop & 7u) << 4u) |
                                (L.mark_dtest ? 256u : 0u) | (L.shade_dtest ? 512u : 0u) |
                                (L.mark_comm_mode ? 2048u : 0u);
    const uint32_t fine_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
    sm_hopper_try_deferred_light_fine(
        scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
        S.vis_bda, dep_bda, L.dep_img->stencil_bda,
        S.active_tiles_bda, S.ind_disp_bda,
        L.W, L.H, L.tx, L.ty, SM_MAX_TRIS_PER_TILE, cap_tiles,
        N_total, K_MAX, dop_packed,
        L.mark_stn_front_cfg, L.mark_stn_back_cfg, L.mark_stn_refs,
        L.shade_stn_front_cfg, L.shade_stn_back_cfg, L.shade_stn_refs,
        fine_wgs);

    // PASS 4: Single Persistent Multi-Layer sp_bpeel Shade Dispatch (only if N_pairs > 0!)
    if (N_pairs > 0u && L.fs_owner_pipe && L.fs_owner_pipe->fs_comp_pipe) {
        emit_pure_compute_barrier(scb);
        auto* fp = const_cast<SmPipeline*>(L.fs_owner_pipe);
        SmFsParamsUBO fu = L.fs_ubo_cpu;
        fu.vert_stride_vec4 = common_stride;
        fu.depth_write      = 0u;
        fu.stencil_enable   = 0u; // already evaluated per-pair in hopper_deferred_light_fine!
        fu.direct_2d        = 0u;
        fu.batch_push_base  = bp_base;
        fu.peel_in_base     = num_tiles;
        fu.peel_out_base    = 0u;
        fu.peel_out_hdr     = 0u;
        fu.ws_cursor_idx    = SM_DC_WS_FS_0 | (SM_DC_PEEL_HDR_BASE << 16u);
        fu.mat_filter_id    = 0u;
        uint32_t ec = L.fs_ubo_cpu.extra_cfg & ~((7u << 12u) | (3u << 20u) | 32u | 512u | 2048u);
        fu.extra_cfg = ec | 32768u | ((K_MAX & 7u) << 12u) | (((K_MAX >> 3u) & 3u) << 20u);
        memcpy((uint8_t*)dev->rast.fs_ubo_ptr + L.fs_slot * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));

        VkPipeline fs_exec_pipe = sm_get_fs_mode_pipe(dev, fp, 1u);
        VkPipelineLayout fpl = L.fs_layout;
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fs_exec_pipe);
        uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
        for (uint32_t s = 0; s < L.fs_sm_set_index && s < 8u; ++s) {
            if ((L.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                              s, 1, &L.fs_app_sets[s], L.fs_app_dyn_cnt[s],
                                              L.fs_app_dyn_cnt[s] ? L.fs_app_dyn_off[s] : nullptr);
            }
        }
        uint32_t fs_dyn_off = L.fs_slot * (uint32_t)sizeof(SmFsParamsUBO);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                      L.fs_sm_set_index, 1, &L.fs_ds, 1, &fs_dyn_off);
        if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                          L.fs_sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
        }
        if (fp->fs_uses_push_constants && !fp->fs_batched_push_ok && L.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
            for (const auto& pr : fp->layout->push_ranges) {
                if (pr.offset < L.fs_push_size) {
                    uint32_t sz = std::min(pr.size, L.fs_push_size - pr.offset);
                    if (sz > 0) dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, L.fs_push_data + pr.offset);
                }
            }
        }
        dev->fn.CmdDispatch(scb->real_cb, std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles)), 1, 1);
    }

    emit_draw_end_barrier(scb);
    scb->comp_state_dirty = true;
    L.active = false;
    L.has_pending_mark = false;
    L.pairs.clear();
    L.accum_verts = 0;
    L.accum_tris = 0;
}

static void sm_flush_draw_batch(SmCommandBuffer* scb, bool rotate_slot) {
    bool did_flush = false;
    if (scb->light_batch.active) {
        sm_flush_light_batch(scb);
        did_flush = true;
    }
    if (scb->batch.active && !scb->batch.draws.empty()) {
        sm_flush_one_batch(scb, scb->batch);
        did_flush = true;
    } else {
        scb->batch.active = false;
        scb->batch.draws.clear();
    }
    if (!scb->rp_buckets.empty()) {
        did_flush = true;
        static const bool kEnableNanite = (getenv("SMRAST_NO_NANITE_FS") == nullptr);
        constexpr uint32_t kFineMask = 8u | (7u << 4u) | 8192u | 32768u | 65536u | 262144u;
        const uint32_t pmask = sm_get_pers_mask(scb->dev);
        const bool pers_mega = (pmask & 0x01u) != 0u;
        // 1) Opaque geometry FIRST: coalesce compatible opaque color buckets via Nanite Deferred Multi-FS!
        if (kEnableNanite && pers_mega && scb->rp_buckets.size() >= 2u) {
            std::vector<SmDrawBatch*> grp;
            grp.reserve(64);
            for (size_t i = 0; i < scb->rp_buckets.size(); ++i) {
                auto& bi = scb->rp_buckets[i];
                if (!bi.active || bi.fs_has_discard || bi.is_blend_peel || bi.draws.empty()) continue;
                if (!bi.fs_owner_pipe || !bi.fs_owner_pipe->fs_comp_pipe) {
                    // v1.4e Depth-Only Opaque Bucket Coalescing (merges heterogeneous vert_stride/cull/topo shadow draws into 1 Fused Fine+Depth+HiZ!)
                    uint32_t sum_k = (uint32_t)bi.draws.size();
                    uint32_t sum_v = bi.accum_verts, sum_t = bi.accum_tris;
                    bool any_ind = bi.is_indirect;
                    uint32_t common_stride = bi.vert_stride_vec4;
                    std::vector<SmDrawBatch*> dgrp_o;
                    dgrp_o.push_back(&bi);
                    for (size_t j = i + 1; j < scb->rp_buckets.size(); ++j) {
                        auto& bj = scb->rp_buckets[j];
                        if (!bj.active || bj.fs_has_discard || bj.is_blend_peel || bj.draws.empty()) continue;
                        if (bj.fs_owner_pipe && bj.fs_owner_pipe->fs_comp_pipe) continue;
                        if (bj.slot_id != bi.slot_id ||
                            bj.W != bi.W || bj.H != bi.H || bj.bin_ds != bi.bin_ds || bj.fine_ds != bi.fine_ds ||
                            bj.dep_ds != bi.dep_ds || bj.hiz_ds != bi.hiz_ds || bj.dep_img != bi.dep_img ||
                            (bj.fine_rflags & kFineMask) != (bi.fine_rflags & kFineMask) ||
                            bj.fine_rflags2 != bi.fine_rflags2 || bj.min_db != bi.min_db || bj.max_db != bi.max_db ||
                            bj.eff_dwrite != bi.eff_dwrite || bj.can_use_hiz != bi.can_use_hiz) continue;
                        if (sum_k + bj.draws.size() > SM_MEGA_MAX_DRAWS) continue;
                        bool next_ind = any_ind || bj.is_indirect;
                        if (!next_ind && (sum_v + bj.accum_verts > std::min(bi.extra_v_base, 2800000u) ||
                                          sum_t + bj.accum_tris  > std::min(bi.extra_t_base, 1200000u))) continue;
                        dgrp_o.push_back(&bj);
                        sum_k += (uint32_t)bj.draws.size();
                        sum_v += bj.accum_verts; sum_t += bj.accum_tris;
                        any_ind = next_ind;
                        common_stride = std::max(common_stride, bj.vert_stride_vec4);
                    }
                    if (dgrp_o.size() >= 2u) {
                        auto* dev = scb->dev;
                        if (bi.vert_stride_vec4 != common_stride) {
                            for (const auto& d : bi.draws)
                                reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vert_stride_vec4 = common_stride;
                        }
                        uint32_t cv_cur = bi.accum_verts, ts_cur = bi.accum_tris;
                        bi.draws.reserve(sum_k);
                        for (size_t g = 1; g < dgrp_o.size(); ++g) {
                            auto& bj = *dgrp_o[g];
                            for (auto& d : bj.draws) {
                                auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
                                if (bj.vert_stride_vec4 != common_stride) vup->vert_stride_vec4 = common_stride;
                                if (!any_ind) {
                                    if (cv_cur != d.clip_vert_base) vup->clip_vert_base = cv_cur;
                                    d.clip_vert_base = cv_cur;
                                    d.tri_setup_base = ts_cur;
                                    cv_cur += d.total_verts;
                                    ts_cur += d.total_tris;
                                }
                                bi.draws.push_back(d);
                            }
                            bj.active = false;
                            bj.draws.clear();
                            bj.accum_verts = 0;
                            bj.accum_tris = 0;
                        }
                        bi.vert_stride_vec4 = common_stride;
                        bi.is_indirect = any_ind;
                        bi.accum_verts = sum_v;
                        bi.accum_tris = sum_t;
                    }
                    sm_flush_one_batch(scb, bi);
                    continue;
                }
                if (!bi.hiz_ds) {
                    sm_flush_one_batch(scb, bi);
                    continue;
                }
                const auto& Si = scb->dev->rast.slot(bi.slot_id);
                const uint32_t num_tiles = bi.tx * bi.ty;
                const uint32_t max_mats = (num_tiles > 0u && Si.cap_active_tiles > num_tiles)
                                          ? std::min<uint32_t>(64u, (Si.cap_active_tiles / num_tiles) - 1u) : 0u;
                if (max_mats < 2u) { sm_flush_one_batch(scb, bi); continue; }
                grp.clear();
                grp.push_back(&bi);
                uint32_t sum_k = (uint32_t)bi.draws.size();
                uint32_t sum_v = bi.accum_verts, sum_t = bi.accum_tris;
                bool any_ind = bi.is_indirect;
                for (size_t j = i + 1; j < scb->rp_buckets.size() && grp.size() < max_mats; ++j) {
                    auto& bj = scb->rp_buckets[j];
                    if (!bj.active || bj.fs_has_discard || bj.is_blend_peel || bj.draws.empty()) continue;
                    if (!bj.fs_owner_pipe || !bj.fs_owner_pipe->fs_comp_pipe) continue;
                    if (bj.slot_id != bi.slot_id ||
                        bj.W != bi.W || bj.H != bi.H || bj.bin_ds != bi.bin_ds || bj.fine_ds != bi.fine_ds ||
                        bj.hiz_ds != bi.hiz_ds || bj.dep_img != bi.dep_img ||
                        (bj.fine_rflags & kFineMask) != (bi.fine_rflags & kFineMask) ||
                        bj.fine_rflags2 != bi.fine_rflags2 || bj.min_db != bi.min_db || bj.max_db != bi.max_db ||
                        bj.eff_dwrite != bi.eff_dwrite || bj.can_use_hiz != bi.can_use_hiz) continue;
                    if (sum_k + bj.draws.size() > SM_MEGA_MAX_DRAWS) continue;
                    bool next_ind = any_ind || bj.is_indirect;
                    if (!next_ind && (sum_v + bj.accum_verts > std::min(bi.extra_v_base, 2800000u) ||
                                      sum_t + bj.accum_tris  > std::min(bi.extra_t_base, 1200000u))) continue;
                    grp.push_back(&bj);
                    sum_k += (uint32_t)bj.draws.size();
                    sum_v += bj.accum_verts; sum_t += bj.accum_tris;
                    any_ind = next_ind;
                }
                if (grp.size() >= 2u) sm_flush_nanite_multi_fs(scb, grp);
                else                  sm_flush_one_batch(scb, bi);
            }
        }
        // Flush any remaining opaque buckets
        for (auto& b : scb->rp_buckets) {
            if (b.active && !b.fs_has_discard && !b.draws.empty()) sm_flush_one_batch(scb, b);
        }
        // 2) Alpha-tested discard; geometry SECOND: coalesce compatible discard buckets via Nanite Top-K Multi-FS!
        static const bool kEnableNaniteDiscard = (getenv("SMRAST_NO_NANITE_DISCARD") == nullptr);
        if (kEnableNanite && kEnableNaniteDiscard && pers_mega && scb->rp_buckets.size() >= 2u) {
            std::vector<SmDrawBatch*> dgrp;
            dgrp.reserve(64);
            for (size_t i = 0; i < scb->rp_buckets.size(); ++i) {
                auto& bi = scb->rp_buckets[i];
                if (!bi.active || !bi.fs_has_discard || bi.is_blend_peel || bi.draws.empty()) continue;
                if (!bi.fs_owner_pipe || !bi.fs_owner_pipe->fs_comp_pipe || !bi.hiz_ds) {
                    sm_flush_one_batch(scb, bi);
                    continue;
                }
                const auto& Si = scb->dev->rast.slot(bi.slot_id);
                const uint64_t vis_cap_px = (uint64_t)Si.cur_w * (uint64_t)Si.cur_h;
                const uint32_t kdp = bi.has_col_rt ? 3u : 2u;
                const uint32_t dop = (bi.fine_rflags >> 4u) & 7u;
                const bool dop_ok  = (dop == 1u || dop == 3u || dop == 4u || dop == 6u);
                const bool mode_ok = bi.has_col_rt || (bi.eff_dwrite && !bi.eff_stest && dop_ok);
                const uint32_t num_tiles = bi.tx * bi.ty;
                const uint32_t max_mats = (num_tiles > 0u && Si.cap_active_tiles > num_tiles)
                                          ? std::min<uint32_t>(64u, (Si.cap_active_tiles / num_tiles) - 1u) : 0u;
                if (!mode_ok || max_mats < 2u || ((uint64_t)kdp * (uint64_t)bi.W * (uint64_t)bi.H > vis_cap_px)) {
                    sm_flush_one_batch(scb, bi);
                    continue;
                }
                dgrp.clear();
                dgrp.push_back(&bi);
                uint32_t sum_k = (uint32_t)bi.draws.size();
                uint32_t sum_v = bi.accum_verts, sum_t = bi.accum_tris;
                bool any_ind = bi.is_indirect;
                for (size_t j = i + 1; j < scb->rp_buckets.size() && dgrp.size() < max_mats; ++j) {
                    auto& bj = scb->rp_buckets[j];
                    if (!bj.active || !bj.fs_has_discard || bj.is_blend_peel || bj.draws.empty()) continue;
                    if (!bj.fs_owner_pipe || !bj.fs_owner_pipe->fs_comp_pipe) continue;
                    if (bj.slot_id != bi.slot_id ||
                        bj.has_col_rt != bi.has_col_rt || bj.eff_stest != bi.eff_stest ||
                        bj.W != bi.W || bj.H != bi.H || bj.bin_ds != bi.bin_ds || bj.fine_ds != bi.fine_ds ||
                        bj.hiz_ds != bi.hiz_ds || bj.dep_img != bi.dep_img ||
                        (bj.fine_rflags & kFineMask) != (bi.fine_rflags & kFineMask) ||
                        bj.fine_rflags2 != bi.fine_rflags2 || bj.min_db != bi.min_db || bj.max_db != bi.max_db ||
                        bj.eff_dwrite != bi.eff_dwrite || bj.can_use_hiz != bi.can_use_hiz) continue;
                    if (sum_k + bj.draws.size() > SM_MEGA_MAX_DRAWS) continue;
                    bool next_ind = any_ind || bj.is_indirect;
                    if (!next_ind && (sum_v + bj.accum_verts > std::min(bi.extra_v_base, 2800000u) ||
                                      sum_t + bj.accum_tris  > std::min(bi.extra_t_base, 1200000u))) continue;
                    dgrp.push_back(&bj);
                    sum_k += (uint32_t)bj.draws.size();
                    sum_v += bj.accum_verts; sum_t += bj.accum_tris;
                    any_ind = next_ind;
                }
                if (dgrp.size() >= 2u) sm_flush_nanite_multi_fs(scb, dgrp);
                else                   sm_flush_one_batch(scb, bi);
            }
        }
        // Flush any remaining discard buckets
        for (auto& b : scb->rp_buckets) {
            if (b.active && b.fs_has_discard && !b.draws.empty()) sm_flush_one_batch(scb, b);
        }
        scb->rp_buckets.clear();
        scb->rp_pool_key = 0;
        scb->rp_pool_reorderable = false;
        scb->rp_pool_draws = 0;
    }
    if (!scb->blend_mats.empty()) {
        did_flush = true;
        if (scb->blend_mats.size() == 1u) {
            sm_flush_one_batch(scb, scb->blend_mats[0]);
        } else {
            std::vector<SmDrawBatch*> bmats;
            bmats.reserve(scb->blend_mats.size());
            for (auto& bm : scb->blend_mats) bmats.push_back(&bm);
            sm_flush_nanite_multi_fs(scb, bmats, &scb->blend_order);
        }
        scb->blend_mats.clear();
        scb->blend_order.clear();
        scb->blend_pool_key = 0;
        scb->blend_accum_verts = 0;
        scb->blend_accum_tris = 0;
        scb->blend_any_ind = false;
    }
    if (did_flush && rotate_slot) {
        sm_advance_rast_slot(scb);
    }
}

static void sm_execute_draw_core(SmCommandBuffer* scb, uint32_t vert_or_idx_count, uint32_t instance_count,
                                 uint32_t first_vert_or_idx, int32_t vertex_offset, uint32_t first_instance,
                                 bool indexed, SmBuffer* indirect_buf, VkDeviceSize indirect_offset,
                                 SmBuffer* count_buf, VkDeviceSize count_offset, uint32_t draw_idx) {
    // VK_KHR_multiview: fan out draw across all active views in cur_view_mask!
    if (scb->cur_view_mask != 0u) {
        uint32_t vm = scb->cur_view_mask;
        scb->cur_view_mask = 0u;
        for (uint32_t v = 0; v < 32u; ++v) {
            if (!(vm & (1u << v))) continue;
            scb->cur_view_index = v;
            sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance,
                                 indexed, indirect_buf, indirect_offset, count_buf, count_offset, draw_idx);
            sm_flush_draw_batch(scb);
            if (scb->in_dyn_rendering) {
                for (uint32_t r = 0; r < scb->dyn_col_count && r < SM_MAX_MRT; ++r) {
                    SmImage* col = scb->dyn_col_imgs[r];
                    uint32_t mip = scb->dyn_col_views[r] ? scb->dyn_col_views[r]->base_mip : 0u;
                    if (col && col->array_layers > 1 && col->array_layers > v && !col->is_swapchain)
                        sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip, v);
                }
            } else if (scb->cur_rp && scb->cur_fb) {
                const SmSubpassDesc* spd = (scb->cur_subpass < scb->cur_rp->subpasses.size()) ? &scb->cur_rp->subpasses[scb->cur_subpass] : nullptr;
                uint32_t nc = spd ? spd->color_attach_count : scb->cur_rp->color_attach_count;
                for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) {
                    int idx = spd ? spd->color_attach_idxs[r] : scb->cur_rp->color_attach_idxs[r];
                    if (idx >= 0 && idx < (int)scb->cur_fb->attachments.size()) {
                        SmImageView* iv = scb->cur_fb->attachments[idx];
                        SmImage* col = iv ? iv->image : nullptr;
                        uint32_t mip = iv ? iv->base_mip : 0u;
                        if (col && col->array_layers > 1 && col->array_layers > v && !col->is_swapchain)
                            sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip, v);
                    }
                }
            }
        }
        scb->cur_view_mask = vm;
        return;
    }

    auto* dev = scb->dev;
    auto* pipe = scb->cur_gfx_pipe;
    bool is_indirect = (indirect_buf != nullptr);
    VkBuffer ind_real_buf = is_indirect ? indirect_buf->real_buf : VK_NULL_HANDLE;
    VkBuffer cnt_real_buf = count_buf ? count_buf->real_buf : VK_NULL_HANDLE;
    uint32_t eff_count_w_off = count_buf ? (uint32_t)(count_offset >> 2) : 0xFFFFFFFFu;
    if (!pipe) return;
    if (pipe->bda_write_mode != 0u) {
        sm_flush_draw_batch(scb);
        if (dev->idx_cache_any_bda_queried.load(std::memory_order_acquire)) {
            dev->bda_write_epoch.fetch_add(1, std::memory_order_release);
        }
    }
    sm_ensure_gfx_pipe_compiled(dev, pipe);
    if (!pipe->vs_comp_pipe) return;
    const uint32_t dmask = pipe->dyn_state_mask;
    bool eff_rast_discard = ((dmask & (1u << 19u)) && scb->has_dyn_rast_discard) ? scb->dyn_rast_discard : pipe->rasterizer_discard;
    bool do_xfb = (scb->xfb_active && pipe->has_xfb);
    if (eff_rast_discard && !do_xfb) return;
    if (!is_indirect && (vert_or_idx_count == 0 || instance_count == 0)) return;

    // VK_EXT_conditional_rendering: 100% pure-compute predicate evaluation inside ind_prep.comp
    // (orthogonal to count_buf so DrawIndexedIndirectCount + SetPredication works cleanly without Hopper Xid 13!).
    VkBuffer cond_real_buf = VK_NULL_HANDLE;
    uint32_t eff_cond_w_off = 0xFFFFFFFFu;
    if (scb->cond_render_active && scb->cond_render_buf && scb->cond_render_buf->real_buf) {
        sm_flush_draw_batch(scb);
        if (!is_indirect) {
            uint32_t cmd5[5] = { vert_or_idx_count, instance_count, first_vert_or_idx,
                                 indexed ? (uint32_t)vertex_offset : first_instance, first_instance };
            auto& S0 = dev->rast.slot(0u);
            dev->fn.CmdUpdateBuffer(scb->real_cb, S0.ind_disp_buf, 16640u, 20u, cmd5);
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
            is_indirect = true;
            ind_real_buf = S0.ind_disp_buf;
            indirect_offset = 16640u;
        }
        cond_real_buf = scb->cond_render_buf->real_buf;
        eff_cond_w_off = ((uint32_t)(scb->cond_render_off >> 2) & 0x3FFFFFFFu) |
                         0x80000000u | (scb->cond_render_inverted ? 0x40000000u : 0u);
    }

    SmImage* col_imgs[SM_MAX_MRT] = {nullptr};
    SmImage* dep_img = nullptr;
    uint32_t W = 0, H = 0;
    if (scb->in_dyn_rendering) {
        for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) col_imgs[i] = scb->dyn_col_imgs[i];
        dep_img = scb->dyn_dep_img;
        W = scb->dyn_w; H = scb->dyn_h;
    } else if (scb->cur_rp && scb->cur_fb) {
        auto* rp = scb->cur_rp;
        auto* fb = scb->cur_fb;
        W = fb->width; H = fb->height;
        const SmSubpassDesc* spd = (scb->cur_subpass < rp->subpasses.size()) ? &rp->subpasses[scb->cur_subpass] : nullptr;
        uint32_t nc = spd ? spd->color_attach_count : rp->color_attach_count;
        for (uint32_t i = 0; i < nc && i < SM_MAX_MRT; ++i) {
            int idx = spd ? spd->color_attach_idxs[i] : rp->color_attach_idxs[i];
            if (idx >= 0 && idx < (int)fb->attachments.size()) col_imgs[i] = fb->attachments[idx]->image;
        }
        int didx = spd ? spd->depth_attach_idx : rp->depth_attach_idx;
        dep_img = (didx >= 0 && didx < (int)fb->attachments.size()) ? fb->attachments[didx]->image : nullptr;
    } else {
        return;
    }

    VkPrimitiveTopology eff_topo = ((dmask & (1u << 11u)) && scb->has_dyn_topo) ? scb->dyn_topo : pipe->topology;
    uint32_t topo_code = 0;
    uint32_t tris_per_inst = 0, verts_per_inst = 0, total_verts = 0, total_tris = 0;
    if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP)               topo_code = 1;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN)            topo_code = 2;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST)               topo_code = 3;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP)              topo_code = 4;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_POINT_LIST)              topo_code = 5;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY)     topo_code = 6;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY)    topo_code = 7;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY) topo_code = 8;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY)topo_code = 9;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST)                   topo_code = 10;
    if (!is_indirect) {
        if (topo_code == 10) {
            uint32_t icp = std::max(1u, pipe->patch_control_points);
            if (vert_or_idx_count < icp) return;
            tris_per_inst = vert_or_idx_count / icp; verts_per_inst = tris_per_inst * icp;
        } else if (topo_code == 0) {
            if (vert_or_idx_count < 3) return;
            tris_per_inst = vert_or_idx_count / 3; verts_per_inst = tris_per_inst * 3;
        } else if (topo_code == 1 || topo_code == 2) {
            if (vert_or_idx_count < 3) return;
            tris_per_inst = vert_or_idx_count - 2; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 3) {
            if (vert_or_idx_count < 2) return;
            tris_per_inst = vert_or_idx_count / 2; verts_per_inst = tris_per_inst * 2;
        } else if (topo_code == 4) {
            if (vert_or_idx_count < 2) return;
            tris_per_inst = vert_or_idx_count - 1; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 5) {
            tris_per_inst = vert_or_idx_count; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 6) {
            if (vert_or_idx_count < 4) return;
            tris_per_inst = vert_or_idx_count / 4; verts_per_inst = tris_per_inst * 4;
        } else if (topo_code == 7) {
            if (vert_or_idx_count < 4) return;
            tris_per_inst = vert_or_idx_count - 3; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 8) {
            if (vert_or_idx_count < 6) return;
            tris_per_inst = vert_or_idx_count / 6; verts_per_inst = tris_per_inst * 6;
        } else { // TRIANGLE_STRIP_WITH_ADJACENCY
            if (vert_or_idx_count < 6) return;
            tris_per_inst = (vert_or_idx_count - 4) / 2; verts_per_inst = vert_or_idx_count;
        }
        if (tris_per_inst == 0) return;
        uint32_t max_inst_v = SM_MAX_DRAW_VERTS / verts_per_inst;
        uint32_t max_inst_t = SM_MAX_DRAW_TRIS / tris_per_inst;
        uint32_t eff_inst = std::min(instance_count, std::max(1u, std::min(max_inst_v, max_inst_t)));
        total_verts = std::min(verts_per_inst * eff_inst, SM_MAX_DRAW_VERTS);
        total_tris  = std::min(tris_per_inst  * eff_inst, SM_MAX_DRAW_TRIS);
    }

    VkViewport vp = ((dmask & (1u << 0u)) || !pipe->has_static_vp)
                    ? (scb->has_vp ? scb->cur_vp : (pipe->has_static_vp ? pipe->static_vp : VkViewport{0, 0, (float)W, (float)H, 0.0f, 1.0f}))
                    : pipe->static_vp;
    VkRect2D sc   = ((dmask & (1u << 1u)) || !pipe->has_static_scissor)
                    ? (scb->has_scissor ? scb->cur_scissor : (pipe->has_static_scissor ? pipe->static_scissor : VkRect2D{{0, 0}, {W, H}}))
                    : pipe->static_scissor;
    bool has_any_attach = (dep_img != nullptr);
    for (uint32_t r = 0; !has_any_attach && r < SM_MAX_MRT; ++r)
        if (col_imgs[r] != nullptr) has_any_attach = true;
    if (!has_any_attach) {
        double vpw = (double)vp.x + (vp.width  < 0.0f ? -(double)vp.width  : (double)vp.width);
        double vph = (double)vp.y + (vp.height < 0.0f ? -(double)vp.height : (double)vp.height);
        uint32_t vw = (uint32_t)std::clamp<int64_t>((int64_t)(vpw + 0.9999), 1, 4096);
        uint32_t vh = (uint32_t)std::clamp<int64_t>((int64_t)(vph + 0.9999), 1, 4096);
        W = std::min(W, vw);
        H = std::min(H, vh);
    }
    bool use_tess            = (pipe->has_tess && pipe->tes_comp_pipe != VK_NULL_HANDLE);
    bool use_gs              = (pipe->has_gs && pipe->gs_comp_pipe != VK_NULL_HANDLE);
    bool use_emit            = (use_tess || use_gs);
    const uint32_t rslot     = (use_emit || do_xfb || scb->cond_render_active) ? 0u : scb->cur_rast_slot;
    sm_ensure_slot_vis_ready(scb, W, H, rslot);
    auto& S = dev->rast.slot(rslot);
    uint32_t tx = (W + 15) / 16, ty = (H + 15) / 16;
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    VkBuffer dep_buf = dep_img ? dep_img->attach_buf : dev->rast.dummy_buf;
    if (dep_img && dep_img->has_stencil) sm_ensure_image_stencil_buf(dev, dep_img);
    VkBuffer stn_buf = (dep_img && dep_img->stencil_buf) ? dep_img->stencil_buf : dev->rast.dummy_buf;
    int sc_x0 = (int)std::clamp<int64_t>((int64_t)sc.offset.x, 0, (int64_t)W);
    int sc_y0 = (int)std::clamp<int64_t>((int64_t)sc.offset.y, 0, (int64_t)H);
    int sc_x1 = (int)std::clamp<int64_t>((int64_t)sc.offset.x + (int64_t)sc.extent.width,  0, (int64_t)W);
    int sc_y1 = (int)std::clamp<int64_t>((int64_t)sc.offset.y + (int64_t)sc.extent.height, 0, (int64_t)H);

    VkCullModeFlags eff_cull = ((dmask & (1u << 9u))  && scb->has_dyn_cull)            ? scb->dyn_cull            : pipe->cull_mode;
    VkFrontFace eff_ff       = ((dmask & (1u << 10u)) && scb->has_dyn_front_face)      ? scb->dyn_front_face      : pipe->front_face;
    bool eff_dtest           = ((dmask & (1u << 13u)) && scb->has_dyn_depth_test)      ? scb->dyn_depth_test      : pipe->depth_test;
    bool eff_dwrite          = (((dmask & (1u << 14u)) && scb->has_dyn_depth_write)    ? scb->dyn_depth_write     : pipe->depth_write) && eff_dtest;
    VkCompareOp eff_dop      = ((dmask & (1u << 15u)) && scb->has_dyn_depth_op)        ? scb->dyn_depth_op        : pipe->depth_op;
    bool eff_db_en           = (((dmask & (1u << 16u)) && scb->has_dyn_depth_bounds_en) ? scb->dyn_depth_bounds_en : pipe->depth_bounds_test) && (dep_img != nullptr);
    float eff_min_db         = ((dmask & (1u << 5u))  && scb->has_dyn_depth_bounds)    ? scb->dyn_min_depth_bounds : pipe->min_depth_bounds;
    float eff_max_db         = ((dmask & (1u << 5u))  && scb->has_dyn_depth_bounds)    ? scb->dyn_max_depth_bounds : pipe->max_depth_bounds;
    bool eff_stest           = ((dmask & (1u << 17u)) && scb->has_dyn_stencil_test)    ? scb->dyn_stencil_test    : pipe->stencil_test;
    bool eff_dbias_en        = ((dmask & (1u << 20u)) && scb->has_dyn_depth_bias_en)   ? scb->dyn_depth_bias_en   : pipe->depth_bias_enable;
    float eff_dbias_const    = ((dmask & (1u << 3u))  && scb->has_dyn_depth_bias)      ? scb->dyn_depth_bias_const : pipe->depth_bias_const;
    float eff_dbias_clamp    = ((dmask & (1u << 3u))  && scb->has_dyn_depth_bias)      ? scb->dyn_depth_bias_clamp : pipe->depth_bias_clamp;
    float eff_dbias_slope    = ((dmask & (1u << 3u))  && scb->has_dyn_depth_bias)      ? scb->dyn_depth_bias_slope : pipe->depth_bias_slope;
    bool eff_prim_restart    = ((dmask & (1u << 21u)) && scb->has_dyn_prim_restart)    ? scb->dyn_prim_restart    : pipe->prim_restart;
    float eff_line_width     = ((dmask & (1u << 2u))  && scb->has_dyn_line_width)      ? scb->dyn_line_width      : pipe->line_width;
    bool use_late_z          = (pipe->fs_writes_depth && eff_dtest && dep_img != nullptr);
    bool occ_active          = (scb->active_occ_qp != nullptr && scb->active_occ_qp->occ_buf != VK_NULL_HANDLE);
    uint32_t bin_topo_code   = use_gs ? pipe->gs_out_topo : (use_tess ? pipe->tes_out_topo : topo_code);
    bool poly_non_fill       = ((bin_topo_code <= 2u || bin_topo_code == 8u || bin_topo_code == 9u) && pipe->polygon_mode != VK_POLYGON_MODE_FILL);
    bool use_prim_bin        = ((bin_topo_code >= 3u && bin_topo_code <= 7u) || poly_non_fill);
    bool is_line_draw        = (bin_topo_code == 3u || bin_topo_code == 4u || bin_topo_code == 6u || bin_topo_code == 7u ||
                                (poly_non_fill && pipe->polygon_mode == VK_POLYGON_MODE_LINE));
    uint32_t eff_line_mode   = 0u;
    if (is_line_draw) {
        if (pipe->line_rast_mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT) eff_line_mode = 1u;
        else if (pipe->line_rast_mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT) eff_line_mode = 2u;
    }
    bool eff_line_stipple_en = is_line_draw && pipe->line_stipple_enable;
    uint32_t eff_stipple_factor  = eff_line_stipple_en
        ? std::clamp(((dmask & (1u << 22u)) && scb->has_dyn_line_stipple) ? scb->dyn_line_stipple_factor : pipe->line_stipple_factor, 1u, 256u)
        : 1u;
    uint16_t eff_stipple_pattern = eff_line_stipple_en
        ? (((dmask & (1u << 22u)) && scb->has_dyn_line_stipple) ? scb->dyn_line_stipple_pattern : pipe->line_stipple_pattern)
        : 0xFFFFu;
    uint32_t eff_line_stipple_cfg = (uint32_t)eff_stipple_pattern |
                                    ((eff_stipple_factor & 0x1FFu) << 16u) |
                                    (eff_line_stipple_en ? (1u << 25u) : 0u) |
                                    ((is_line_draw && eff_line_mode == 2u) ? (1u << 26u) : 0u);

    if (!pipe->fs_comp_pipe && !occ_active && !do_xfb && (!eff_dwrite || dep_img == nullptr)) return;
    if (eff_dwrite && dep_img) { dep_img->attach_dirty = true; scb->pass_wrote_dep = true; }
    bool can_use_hiz = (dep_img != nullptr && dep_img->hiz_valid && dep_img->hiz_buf != VK_NULL_HANDLE &&
                        dep_img->hiz_tx == tx && dep_img->hiz_ty == ty);
    bool any_blend = false;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
        if (col_imgs[r] && pipe->blend_enable[r] && !pipe->logic_op_enable && pipe->color_write_mask[r] != 0u) {
            bool noop_blend = (pipe->src_color_blend[r] == VK_BLEND_FACTOR_ONE &&
                               pipe->dst_color_blend[r] == VK_BLEND_FACTOR_ZERO &&
                               pipe->color_blend_op[r]  == VK_BLEND_OP_ADD &&
                               pipe->src_alpha_blend[r] == VK_BLEND_FACTOR_ONE &&
                               pipe->dst_alpha_blend[r] == VK_BLEND_FACTOR_ZERO &&
                               pipe->alpha_blend_op[r]  == VK_BLEND_OP_ADD);
            if (!noop_blend) { any_blend = true; break; }
        }
    }
    bool has_push_desc = false;
    uint32_t fs_non_bl_mask = pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask;
    bool dyn_off_fit = (pipe->layout->sm_set_index <= 8u &&
                        scb->push_size <= ((pipe->fs_batched_push_ok || pipe->vs_batched_push_ok) ? 128u : 256u));
    for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u; ++s) {
        if (scb->gfx_push_descs[s].active) {
            if ((fs_non_bl_mask & (1u << s)) != 0u || (pipe->vs_used_set_mask & (1u << s)) != 0u)
                has_push_desc = true;
        }
        if ((scb->gfx_set_mask & (1u << s)) && scb->gfx_dyn_counts[s] > 8u) dyn_off_fit = false;
    }
    VkStencilOpState eff_sf  = pipe->stencil_front;
    VkStencilOpState eff_sb  = pipe->stencil_back;
    if ((dmask & (1u << 18u)) && scb->has_dyn_stencil_op[0])    { eff_sf.failOp = scb->dyn_stencil_fail[0]; eff_sf.passOp = scb->dyn_stencil_pass[0]; eff_sf.depthFailOp = scb->dyn_stencil_dfail[0]; eff_sf.compareOp = scb->dyn_stencil_cmp[0]; }
    if ((dmask & (1u << 18u)) && scb->has_dyn_stencil_op[1])    { eff_sb.failOp = scb->dyn_stencil_fail[1]; eff_sb.passOp = scb->dyn_stencil_pass[1]; eff_sb.depthFailOp = scb->dyn_stencil_dfail[1]; eff_sb.compareOp = scb->dyn_stencil_cmp[1]; }
    if ((dmask & (1u << 8u))  && scb->has_dyn_stencil_ref[0])   eff_sf.reference   = scb->dyn_stencil_ref[0];
    if ((dmask & (1u << 8u))  && scb->has_dyn_stencil_ref[1])   eff_sb.reference   = scb->dyn_stencil_ref[1];
    if ((dmask & (1u << 6u))  && scb->has_dyn_stencil_cmask[0]) eff_sf.compareMask = scb->dyn_stencil_cmask[0];
    if ((dmask & (1u << 6u))  && scb->has_dyn_stencil_cmask[1]) eff_sb.compareMask = scb->dyn_stencil_cmask[1];
    if ((dmask & (1u << 7u))  && scb->has_dyn_stencil_wmask[0]) eff_sf.writeMask   = scb->dyn_stencil_wmask[0];
    if ((dmask & (1u << 7u))  && scb->has_dyn_stencil_wmask[1]) eff_sb.writeMask   = scb->dyn_stencil_wmask[1];

    bool needs_stencil_dfail = eff_stest && dep_img != nullptr && dep_img->has_stencil && eff_dtest &&
                               (((eff_sf.writeMask & 0xFFu) != 0u &&
                                 (eff_sf.depthFailOp != VK_STENCIL_OP_KEEP || eff_sf.failOp != VK_STENCIL_OP_KEEP)) ||
                                ((eff_sb.writeMask & 0xFFu) != 0u &&
                                 (eff_sb.depthFailOp != VK_STENCIL_OP_KEEP || eff_sb.failOp != VK_STENCIL_OP_KEEP)));
    bool use_prebin_hiz = !use_late_z && !needs_stencil_dfail && can_use_hiz && dep_img->hiz_has_occluders && eff_dtest &&
                          (eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_EQUAL ||
                           eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
                           eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL);

    auto is_non_accum_pass_op = [](VkStencilOp op) {
        return op == VK_STENCIL_OP_KEEP || op == VK_STENCIL_OP_ZERO || op == VK_STENCIL_OP_REPLACE;
    };
    auto face_batch_ok = [&](const VkStencilOpState& s) {
        if ((s.writeMask & 0xFFu) == 0u) return true;
        if (s.failOp != VK_STENCIL_OP_KEEP || s.depthFailOp != VK_STENCIL_OP_KEEP) return false;
        if (s.passOp == VK_STENCIL_OP_KEEP) return true;
        return (s.compareOp == VK_COMPARE_OP_ALWAYS && is_non_accum_pass_op(s.passOp));
    };
    bool stencil_batch_ok = (!eff_stest || dep_img == nullptr || !dep_img->has_stencil) ||
                            (face_batch_ok(eff_sf) && face_batch_ok(eff_sb));

    bool depth_ordered_op = eff_dtest && dep_img != nullptr &&
                            (eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
                             eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL);
    bool equal_prepass_op = (!eff_dwrite && eff_dtest && dep_img != nullptr && eff_dop == VK_COMPARE_OP_EQUAL);

    bool any_col_rt = false;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
        if (col_imgs[r] && pipe->color_write_mask[r] != 0u) { any_col_rt = true; break; }
    // v1.6 Effective Depth-Only Detection: when nc==0 / colorWriteMask==0 and FS has no discard/depth/sampleMask/side-effects!
    const bool eff_no_fs = (pipe->fs_comp_pipe == nullptr) ||
                           (!any_col_rt && !pipe->fs_has_discard_or_depth && !pipe->fs_sem.writes_sample_mask &&
                            !pipe->fs_sem.has_side_effects() && !eff_stest && !occ_active);
    auto stn_fq_ok = [](const VkStencilOpState& s) {
        return (s.writeMask & 0xFFu) == 0u ||
               (s.failOp == VK_STENCIL_OP_KEEP && s.depthFailOp == VK_STENCIL_OP_KEEP);
    };
    bool fq_ro_stest_ok = (!eff_stest || dep_img == nullptr || !dep_img->has_stencil) ||
                          (stn_fq_ok(eff_sf) && stn_fq_ok(eff_sb) &&
                           (eff_cull != VK_CULL_MODE_NONE ||
                            (eff_sf.compareOp == eff_sb.compareOp &&
                             (eff_sf.compareMask & 0xFFu) == (eff_sb.compareMask & 0xFFu) &&
                             (eff_sf.reference & 0xFFu) == (eff_sb.reference & 0xFFu) &&
                             (eff_sf.writeMask & 0xFFu) == (eff_sb.writeMask & 0xFFu) &&
                             eff_sf.passOp == eff_sb.passOp)));
    const uint32_t max_batch_tris = 262144u;
    bool direct_2d      = (!is_indirect && !use_gs && total_tris >= max_batch_tris);
    bool fq_no_depth    = (!eff_dtest || dep_img == nullptr) && (!eff_dwrite || dep_img == nullptr);
    bool fq_ro_dtest    = (eff_dtest && dep_img != nullptr && !eff_dwrite && !pipe->fs_writes_depth && fq_ro_stest_ok);
    bool fused_quad_elig = (!is_indirect && !use_emit && !poly_non_fill && !occ_active && !do_xfb &&
                            topo_code <= 2u && total_tris <= 2u &&
                            !eff_no_fs && pipe->fs_comp_pipe != nullptr && !pipe->is_null_fs_stencil &&
                            (fq_no_depth || fq_ro_dtest));
    bool blend_peel_elig = (any_blend && !fused_quad_elig && !direct_2d && !use_emit &&
                            !poly_non_fill && !use_late_z && !occ_active && !eff_no_fs && pipe->fs_comp_pipe != nullptr &&
                            !pipe->is_null_fs_stencil && (is_indirect || total_tris > 2u));
    static const bool kSinglePassPeelDraw = (getenv("SMRAST_NO_SP_PEEL") == nullptr);
    static const bool kBatchBlendPeel     = (getenv("SMRAST_NO_BATCH_BLEND") == nullptr);
    const uint32_t max_bpeels_cur = (!eff_dtest || dep_img == nullptr) ? 6u : 2u;
    const bool sp_bpeel_elig = blend_peel_elig && kSinglePassPeelDraw &&
                               ((uint64_t)max_bpeels_cur * (uint64_t)W * (uint64_t)H <= (uint64_t)S.cur_w * (uint64_t)S.cur_h);
    bool batchable_blend_elig = (kBatchBlendPeel && sp_bpeel_elig && !pipe->logic_op_enable &&
                                 stencil_batch_ok && !needs_stencil_dfail && !do_xfb && !eff_rast_discard &&
                                 !pipe->fs_writes_depth && !scb->cond_render_active &&
                                 (is_indirect || total_tris < max_batch_tris) && dyn_off_fit && !has_push_desc);

    // Correctness-First Dual-Pipeline Dispatch (Reference Path vs Optimized Path)
    SmDrawDispatchInput disp_in{};
    disp_in.fs_sem              = pipe->fs_sem;
    disp_in.has_fs              = !eff_no_fs;
    disp_in.any_blend           = any_blend;
    disp_in.logic_op_enable     = pipe->logic_op_enable;
    disp_in.stencil_batch_ok    = stencil_batch_ok;
    disp_in.needs_stencil_dfail = needs_stencil_dfail;
    disp_in.depth_ordered_op    = depth_ordered_op;
    disp_in.equal_prepass_op    = equal_prepass_op;
    disp_in.batchable_blend     = batchable_blend_elig;
    disp_in.use_late_z          = use_late_z;
    disp_in.use_emit            = use_emit;
    disp_in.poly_non_fill       = poly_non_fill;
    disp_in.do_xfb              = do_xfb;
    disp_in.rast_discard        = eff_rast_discard;
    disp_in.occ_active          = occ_active;
    disp_in.cond_render_active  = scb->cond_render_active;
    disp_in.is_indirect         = is_indirect;
    disp_in.has_push_desc       = has_push_desc;
    disp_in.dyn_off_fit         = dyn_off_fit;
    disp_in.topo_code           = topo_code;
    disp_in.total_tris          = total_tris;
    disp_in.max_batch_tris      = max_batch_tris;

    const SmDispatchDecision disp = sm_evaluate_draw_dispatch(disp_in, sm_get_raster_path_mode());
    if (disp.use_reference_path) {
        g_sm_prof.dispatch_reference.fetch_add(1, std::memory_order_relaxed);
        switch (disp.reason) {
            case SmDispatchFallbackReason::FORCED_REFERENCE:      g_sm_prof.fb_forced_ref.fetch_add(1, std::memory_order_relaxed); break;
            case SmDispatchFallbackReason::FRAGMENT_SIDE_EFFECTS: g_sm_prof.fb_side_effects.fetch_add(1, std::memory_order_relaxed); break;
            case SmDispatchFallbackReason::FRAGMENT_INTERLOCK:    g_sm_prof.fb_interlock.fetch_add(1, std::memory_order_relaxed); break;
            case SmDispatchFallbackReason::ALPHA_BLENDING:        g_sm_prof.fb_blend.fetch_add(1, std::memory_order_relaxed); break;
            case SmDispatchFallbackReason::COMPLEX_STENCIL:       g_sm_prof.fb_stencil.fetch_add(1, std::memory_order_relaxed); break;
            case SmDispatchFallbackReason::FRAG_DEPTH_WRITE:      g_sm_prof.fb_frag_depth.fetch_add(1, std::memory_order_relaxed); break;
            default:                                              g_sm_prof.fb_other.fetch_add(1, std::memory_order_relaxed); break;
        }
    } else {
        g_sm_prof.dispatch_optimized.fetch_add(1, std::memory_order_relaxed);
    }

    if (!disp.allow_hiz_cull) can_use_hiz = false;
    bool can_batch      = disp.allow_mega_batch && !use_prim_bin;
    bool fused_quad     = disp.allow_fused_quad && fused_quad_elig && !can_batch;
    static const bool kNoVsFsQuadFuse = (getenv("SMRAST_NO_VSFS_QUAD") != nullptr);
    static const bool kNoVsQuadFuse = (getenv("SMRAST_NO_VS_QUAD_FUSE") != nullptr);
    static const bool kNoQuadInline = (getenv("SMRAST_NO_QUAD_INLINE") != nullptr);
    bool vs_quad_elig = (!kNoVsQuadFuse && fused_quad && !use_emit && instance_count == 1u &&
                         vert_or_idx_count <= 6u && !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist &&
                         !eff_dbias_en && !(topo_code == 2u && eff_prim_restart) &&
                         (pipe->depth_clip || (vp.minDepth == 0.0f && vp.maxDepth == 1.0f)));
    bool vsfs_quad_elig = (!kNoVsFsQuadFuse && vs_quad_elig && !indexed && !pipe->vs_writes_point_size &&
                           !pipe->fs_sem.has_side_effects());
    VkPipeline vsfs_pipe = vsfs_quad_elig ? sm_get_vsfs_quad_pipe(dev, pipe) : VK_NULL_HANDLE;
    uint64_t vsfs_vb_bda[2] = {0ULL, 0ULL};
    uint32_t vsfs_vb_stride[2] = {0u, 0u};
    uint32_t vsfs_vb_sub[2] = {0u, 0u};
    uint32_t vsfs_inst_mask = 0u;
    if (vsfs_pipe != VK_NULL_HANDLE) {
        bool vb_ok = true;
        for (uint8_t k = 0u; k < pipe->vsfs_vb_count; ++k) {
            uint32_t b = pipe->vsfs_vb_binds[k];
            if (b >= SM_MAX_VTX_BINDINGS || !scb->vtx_bufs[b] || scb->vtx_bufs[b]->bda_addr == 0ULL) { vb_ok = false; break; }
            uint32_t st = ((dmask & (1u << 12u)) && scb->has_dyn_vtx_stride[b]) ? scb->dyn_vtx_strides[b] : pipe->vtx_binding_strides[b];
            bool is_inst = ((pipe->vtx_inst_rate_mask & (1u << b)) != 0u);
            if (is_inst) vsfs_inst_mask |= (1u << k);
            uint64_t elem_max = is_inst ? (uint64_t)first_instance : (uint64_t)(first_vert_or_idx + total_verts - 1u);
            uint64_t base_addr = scb->vtx_bufs[b]->bda_addr + scb->vtx_offsets[b];
            uint64_t pad = ((base_addr & 3ULL) != 0ULL || (st & 3u) != 0u) ? 4ULL : 0ULL;
            uint64_t need_bytes = scb->vtx_offsets[b] + elem_max * (uint64_t)st + (uint64_t)pipe->vsfs_vb_min_elem_bytes[k] + pad;
            if (need_bytes > scb->vtx_bufs[b]->size) { vb_ok = false; break; }
            vsfs_vb_bda[k]    = base_addr & ~3ULL;
            vsfs_vb_sub[k]    = (uint32_t)(base_addr & 3ULL);
            vsfs_vb_stride[k] = st;
        }
        if (!vb_ok) vsfs_pipe = VK_NULL_HANDLE;
    }
    bool vsfs_quad_fused = (vsfs_pipe != VK_NULL_HANDLE);
    VkPipeline vs_qf_pipe = (!vsfs_quad_fused && vs_quad_elig) ? sm_get_vs_quad_fuse_pipe(dev, pipe) : VK_NULL_HANDLE;
    bool vs_quad_fused = (vs_qf_pipe != VK_NULL_HANDLE);
    bool fused_quad_inline = (!vsfs_quad_fused && !vs_quad_fused && !kNoQuadInline && fused_quad && !use_emit && instance_count == 1u &&
                              vert_or_idx_count <= 6u && !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist &&
                              !eff_dbias_en && !(topo_code == 2u && eff_prim_restart) &&
                              ((uint64_t)W * (uint64_t)H <= 16384ULL) &&
                              (pipe->depth_clip || (vp.minDepth == 0.0f && vp.maxDepth == 1.0f)));
    // Exact back-to-front GPU blending peeling for multi-tri alpha-blended draws (disabled when FS has side effects!).
    bool blend_peel     = disp.allow_blend_peel &&
                          (any_blend && !fused_quad && !direct_2d && !use_emit &&
                           !poly_non_fill && !use_late_z && !occ_active && !eff_no_fs && pipe->fs_comp_pipe != nullptr &&
                           !pipe->is_null_fs_stencil && (is_indirect || total_tris > 2u));
    const bool use_sp_bpeel = blend_peel && disp.allow_sp_bpeel && kSinglePassPeelDraw &&
                              ((uint64_t)max_bpeels_cur * (uint64_t)W * (uint64_t)H <= (uint64_t)S.cur_w * (uint64_t)S.cur_h);
    const bool stipple_peel = (eff_line_stipple_en && !blend_peel && !fused_quad && !direct_2d && !use_late_z &&
                               !occ_active && !eff_no_fs && pipe->fs_comp_pipe != nullptr && !pipe->is_null_fs_stencil &&
                               ((uint64_t)3u * (uint64_t)W * (uint64_t)H <= (uint64_t)S.cur_w * (uint64_t)S.cur_h));
    bool batchable_blend = can_batch && batchable_blend_elig;
    bool small_tri_coop = disp.allow_small_tri_coop &&
                          (!is_indirect && !use_emit && !poly_non_fill && !do_xfb && !fused_quad && !blend_peel && topo_code <= 2u && total_tris <= 24u);
    static const bool kNoFineStencil = (getenv("SMRAST_NO_FINE_STENCIL") != nullptr);
    const bool ref_mode_forced = (sm_get_raster_path_mode() == SmRasterPathMode::REFERENCE);
    // Exact order-independence check for 1-pass inline stencil-only rasterization (supports Carmack's Reverse & bitplane marking 100% exactly!)
    auto stn_ops_commute = [&]() -> bool {
        if (!is_indirect && total_tris <= 1u) return true;
        uint32_t grp = 0u; // 1=wrap(INCR_WRAP/DECR_WRAP), 2=invert, 3=const(ZERO/REPLACE same ref)
        uint32_t const_val = 0xFFFFFFFFu, const_wm = 0xFFFFFFFFu;
        auto chk_face = [&](const VkStencilOpState& s) -> bool {
            uint32_t wm = s.writeMask & 0xFFu;
            if (wm == 0u) return true;
            bool cmp_indep = (s.compareOp == VK_COMPARE_OP_ALWAYS || s.compareOp == VK_COMPARE_OP_NEVER ||
                              ((wm & (s.compareMask & 0xFFu)) == 0u));
            if (!cmp_indep) return false;
            VkStencilOp ops[3] = { s.failOp, s.passOp, s.depthFailOp };
            for (int k = 0; k < 3; ++k) {
                VkStencilOp op = ops[k];
                if (op == VK_STENCIL_OP_KEEP) continue;
                if (op == VK_STENCIL_OP_INCREMENT_AND_WRAP || op == VK_STENCIL_OP_DECREMENT_AND_WRAP) {
                    if (grp != 0u && grp != 1u) return false;
                    if (const_wm != 0xFFFFFFFFu && const_wm != wm) return false;
                    grp = 1u; const_wm = wm;
                } else if (op == VK_STENCIL_OP_INVERT) {
                    if (grp != 0u && grp != 2u) return false;
                    grp = 2u;
                } else if (op == VK_STENCIL_OP_ZERO || op == VK_STENCIL_OP_REPLACE) {
                    uint32_t v = (op == VK_STENCIL_OP_ZERO) ? 0u : (s.reference & 0xFFu);
                    if (grp != 0u && grp != 3u) return false;
                    if (const_val != 0xFFFFFFFFu && (const_val != v || const_wm != wm)) return false;
                    grp = 3u; const_val = v; const_wm = wm;
                } else {
                    return false; // INCR_SAT / DECR_SAT are non-commutative across interleaved ++/--!
                }
            }
            return true;
        };
        if (!(eff_cull & VK_CULL_MODE_FRONT_BIT) && !chk_face(eff_sf)) return false;
        if (!(eff_cull & VK_CULL_MODE_BACK_BIT)  && !chk_face(eff_sb)) return false;
        return true;
    };
    // Exact unconditional-overwrite check: compareOp==ALWAYS + passOp/depthFailOp in {ZERO, REPLACE}
    // -> every covering tri overwrites writeMask independently of prior stencil, so ONLY the last covering tri (max tid) wins!
    auto stn_ow_last_ok = [&]() -> bool {
        uint32_t wm_common = 0xFFFFFFFFu;
        bool any_active = false;
        auto chk_ow = [&](const VkStencilOpState& s) -> bool {
            uint32_t wm = s.writeMask & 0xFFu;
            if (wm == 0u) return true;
            if (s.compareOp != VK_COMPARE_OP_ALWAYS) return false;
            auto is_ow = [](VkStencilOp op) { return op == VK_STENCIL_OP_ZERO || op == VK_STENCIL_OP_REPLACE; };
            if (!is_ow(s.passOp)) return false;
            if (eff_dtest && dep_img != nullptr && !is_ow(s.depthFailOp)) return false;
            if (wm_common != 0xFFFFFFFFu && wm_common != wm) return false;
            wm_common = wm;
            any_active = true;
            return true;
        };
        if (!(eff_cull & VK_CULL_MODE_FRONT_BIT) && !chk_ow(eff_sf)) return false;
        if (!(eff_cull & VK_CULL_MODE_BACK_BIT)  && !chk_ow(eff_sb)) return false;
        return any_active;
    };
    const bool stn_comm = stn_ops_commute();
    const bool stn_ow_last = !stn_comm && stn_ow_last_ok();
    const bool stencil_only_fine = (!kNoFineStencil && !ref_mode_forced && !can_batch &&
                                    !any_col_rt && !eff_dwrite && eff_stest &&
                                    dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE &&
                                    !pipe->fs_has_discard_or_depth && !pipe->fs_sem.writes_sample_mask &&
                                    !pipe->fs_sem.has_side_effects() && !occ_active && !use_late_z &&
                                    !blend_peel && !stipple_peel && !fused_quad && (stn_comm || stn_ow_last));
    const bool early_stn = (!kNoFineStencil && !ref_mode_forced && !stencil_only_fine && !eff_no_fs &&
                            !pipe->fs_sem.has_side_effects() &&
                            eff_stest && !eff_dwrite && dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE &&
                            !use_late_z && !fused_quad && !stipple_peel && (!blend_peel || use_sp_bpeel) &&
                            eff_sf.failOp == VK_STENCIL_OP_KEEP && eff_sb.failOp == VK_STENCIL_OP_KEEP &&
                            eff_sf.depthFailOp == VK_STENCIL_OP_KEEP && eff_sb.depthFailOp == VK_STENCIL_OP_KEEP);
    const bool can_compact_stn = early_stn && !direct_2d && !occ_active &&
                                 ((uint64_t)2u * (uint64_t)tx * (uint64_t)ty <= (uint64_t)S.cap_active_tiles);
    const uint32_t stn_fc_packed = eff_stest ? sm_pack_stencil_cfg(eff_sf) : 0u;
    const uint32_t stn_bc_packed = eff_stest ? sm_pack_stencil_cfg(eff_sb) : 0u;
    const uint32_t stn_rf_packed = eff_stest ? ((eff_sf.reference & 0xFFu) | ((eff_sb.reference & 0xFFu) << 8u)) : 0u;
    auto stn_can_write = [](const VkStencilOpState& s) {
        return (s.writeMask & 0xFFu) != 0u &&
               (s.failOp != VK_STENCIL_OP_KEEP || s.passOp != VK_STENCIL_OP_KEEP || s.depthFailOp != VK_STENCIL_OP_KEEP);
    };
    static const bool kNoLightCoalesce = (getenv("SMRAST_NO_LIGHT_COALESCE") != nullptr);
    static const bool kNoDpxBinL       = (getenv("SMRAST_HOPPER_NO_DPX_BIN") != nullptr);
    static const bool kNoFipL          = (getenv("SMRAST_HOPPER_NO_FUSED_IP") != nullptr);
    static const uint32_t kLightMaxPairsEnv = []() -> uint32_t {
        const char* s = getenv("SMRAST_LIGHT_MAX_PAIRS");
        return (s && s[0]) ? (uint32_t)std::clamp(atoi(s), 1, 63) : 0u;
    }();
    const uint64_t l_vis_cap_px = (uint64_t)S.cur_w * (uint64_t)S.cur_h;
    const uint32_t l_kmax = (W > 0u && H > 0u) ? std::min<uint32_t>(31u, (uint32_t)(l_vis_cap_px / ((uint64_t)W * (uint64_t)H))) : 0u;
    const uint32_t l_max_pairs = (kLightMaxPairsEnv > 0u) ? kLightMaxPairsEnv : l_kmax;
    bool light_sets_fit = (pipe->layout->sm_set_index <= 8u);
    if (light_sets_fit) {
        for (uint32_t s = 0; s < pipe->layout->sm_set_index; ++s) {
            if ((scb->gfx_set_mask & (1u << s)) && scb->gfx_dyn_counts[s] > 8u) { light_sets_fit = false; break; }
        }
    }
    const bool can_light_coalesce = (!kNoLightCoalesce && !kNoDpxBinL && !kNoFipL && !ref_mode_forced &&
                                     disp.allow_persistent_ws && light_sets_fit &&
                                     dev->hopper.ready && dev->hopper.use_dpx_fine &&
                                     dev->hopper.fn_def_light != VK_NULL_HANDLE &&
                                     dev->hopper.fn_dpx_bin != VK_NULL_HANDLE &&
                                     dev->hopper.fn_fused_ip != VK_NULL_HANDLE &&
                                     l_kmax >= 2u && !is_indirect && !use_emit && !use_prim_bin &&
                                     !use_gs && !use_tess && !do_xfb && !occ_active && !scb->cond_render_active &&
                                     !eff_rast_discard && !eff_db_en && !eff_dwrite && eff_stest && !poly_non_fill &&
                                     !has_push_desc &&
                                     topo_code <= 2u && total_tris > 0u && total_tris <= 1024u &&
                                     !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist && !pipe->vs_writes_point_size &&
                                     !pipe->logic_op_enable && !pipe->fs_sem.writes_sample_mask && !pipe->fs_sem.has_side_effects() &&
                                     !pipe->fs_writes_depth &&
                                     dep_img != nullptr && dep_img->has_stencil && dep_img->stencil_bda != 0ULL &&
                                     (!dep_img->linear_aliased || dep_img->row_stride_px == W) &&
                                     (!eff_dtest || dep_img->attach_bda != 0ULL) &&
                                     ((uint64_t)2u * (uint64_t)tx * (uint64_t)ty <= (uint64_t)S.cap_active_tiles));
    const bool is_light_mark = (can_light_coalesce && !any_col_rt &&
                                !pipe->fs_has_discard_or_depth &&
                                (stn_comm || stn_ow_last) &&
                                (stn_can_write(eff_sf) || stn_can_write(eff_sb)));
    const bool is_light_shade_cand = (can_light_coalesce && scb->light_batch.active && scb->light_batch.has_pending_mark &&
                                      any_col_rt && any_blend && !eff_no_fs && pipe->fs_comp_pipe != VK_NULL_HANDLE &&
                                      !stn_can_write(eff_sf) && !stn_can_write(eff_sb) &&
                                      scb->light_batch.W == W && scb->light_batch.H == H &&
                                      scb->light_batch.dep_img == dep_img);
    if (!can_batch && !(is_light_mark || is_light_shade_cand)) {
        if (g_sm_diag_en) {
            if (scb->batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty()) g_sm_prof.brk_ext.fetch_add(1, std::memory_order_relaxed);
            if (any_blend) g_sm_prof.nb_blend.fetch_add(1, std::memory_order_relaxed);
            else if (!(depth_ordered_op || equal_prepass_op)) g_sm_prof.nb_dtest.fetch_add(1, std::memory_order_relaxed);
            else if (has_push_desc) g_sm_prof.nb_pushdesc.fetch_add(1, std::memory_order_relaxed);
            else g_sm_prof.nb_other.fetch_add(1, std::memory_order_relaxed);
        }
        sm_flush_draw_batch(scb, false);
    } else if ((is_light_mark || is_light_shade_cand) &&
               (scb->batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty())) {
        sm_flush_draw_batch(scb, false);
    }
    if (g_sm_prof_en) {
        g_sm_prof.draws_total.fetch_add(1, std::memory_order_relaxed);
        if (fused_quad || small_tri_coop) g_sm_prof.draws_small_tri.fetch_add(1, std::memory_order_relaxed);
        if (is_indirect)         g_sm_prof.draws_indirect.fetch_add(1, std::memory_order_relaxed);
        if (!pipe->fs_comp_pipe) g_sm_prof.draws_depth_only.fetch_add(1, std::memory_order_relaxed);
        if (can_batch)           g_sm_prof.draws_batchable.fetch_add(1, std::memory_order_relaxed);
    }
    VkBuffer hiz_buf = can_use_hiz ? dep_img->hiz_buf : dev->rast.dummy_buf;
    if (eff_stest && dep_img && dep_img->has_stencil && (stn_can_write(eff_sf) || stn_can_write(eff_sb))) {
        dep_img->stencil_dirty = true;
        scb->pass_wrote_stn = true;
    }

    SM_XRAY("  Draw(v=%u inst=%u idx=%d ind=%d gs=%d fs=%d dt=%d dw=%d st=%d bl0=%d wm0=0x%x)",
            vert_or_idx_count, instance_count, (int)indexed, (int)is_indirect, (int)use_gs,
            pipe->fs_comp_pipe ? 1 : 0, (int)eff_dtest, (int)eff_dwrite, (int)eff_stest,
            (int)pipe->blend_enable[0], pipe->color_write_mask[0]);
    if (eff_stest && !can_batch && !stencil_only_fine) {
        SM_XRAY("    [STN-DIAG] any_col=%d wm=[0x%x,0x%x] comm=%d smask=%d fse=%d fsd=%d cull=%u sf=(op=%u,%u,%u,%u cm=0x%x wm=0x%x r=%u) sb=(op=%u,%u,%u,%u cm=0x%x wm=0x%x r=%u)",
                (int)any_col_rt, pipe->color_write_mask[0], pipe->color_write_mask[1], (int)stn_ops_commute(),
                (int)pipe->fs_sem.writes_sample_mask, (int)pipe->fs_sem.has_side_effects(), (int)pipe->fs_has_discard_or_depth,
                (unsigned)eff_cull,
                (unsigned)eff_sf.compareOp, (unsigned)eff_sf.failOp, (unsigned)eff_sf.passOp, (unsigned)eff_sf.depthFailOp,
                eff_sf.compareMask & 0xFFu, eff_sf.writeMask & 0xFFu, eff_sf.reference & 0xFFu,
                (unsigned)eff_sb.compareOp, (unsigned)eff_sb.failOp, (unsigned)eff_sb.passOp, (unsigned)eff_sb.depthFailOp,
                eff_sb.compareMask & 0xFFu, eff_sb.writeMask & 0xFFu, eff_sb.reference & 0xFFu);
    }

    // Lock-free atomic slot allocation + geometry capacity check (lock-order safe: sm_ensure_geom_capacity locks res_mtx -> mtx!)
    uint32_t req_v = is_indirect ? 4000000u : (total_verts + 900000u);
    uint32_t req_t = is_indirect ? 1800000u : (total_tris * (use_prim_bin ? (poly_non_fill ? 6u : 2u) : 1u) + 390000u);
    if (req_v > S.cap_verts || req_t > S.cap_tris || S.clip_vert_buf == VK_NULL_HANDLE) {
        sm_ensure_geom_capacity(dev, req_v, req_t, rslot);
    }
    uint32_t extra_v_base = (S.cap_verts > 1000000u) ? (S.cap_verts - 900000u) : (S.cap_verts * 3u / 4u);
    uint32_t extra_t_base = (S.cap_tris  > 500000u)  ? (S.cap_tris  - 390000u) : (S.cap_tris  * 3u / 4u);

    uint32_t slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
    uint32_t fs_dyn_ubo_byte_off = 0, vs_dyn_ubo_byte_off = 0;
    VkBuffer fs_dyn_ubo_real_buf = dev->rast.dummy_buf;
    VkBuffer vs_dyn_ubo_real_buf = dev->rast.dummy_buf;
    bool need_fs_du = (pipe->fs_batched_dyn_ubo_ok && pipe->fs_dyn_ubo_set < 16u && (scb->gfx_set_mask & (1u << pipe->fs_dyn_ubo_set)));
    bool need_vs_du = (pipe->vs_batched_dyn_ubo_ok && pipe->vs_dyn_ubo_set < 16u && (scb->gfx_set_mask & (1u << pipe->vs_dyn_ubo_set)));
    if (need_fs_du || need_vs_du) {
        // v2.0 Lock-free per-CB 2-entry MRU dynamic UBO lookup (eliminates per-draw dev->mtx contention!)
        uint64_t du_gen = dev->ds_dyn_ubo_gen.load(std::memory_order_acquire);
        if (scb->dyn_ubo_mru_gen != du_gen) {
            scb->dyn_ubo_mru_gen = du_gen;
            scb->dyn_ubo_mru_key[0] = scb->dyn_ubo_mru_key[1] = 0;
            scb->dyn_ubo_mru_buf[0] = scb->dyn_ubo_mru_buf[1] = VK_NULL_HANDLE;
            scb->dyn_ubo_mru_off[0] = scb->dyn_ubo_mru_off[1] = 0;
        }
        uint64_t fk = need_fs_du ? sm_ds_bind_key(scb->gfx_sets[pipe->fs_dyn_ubo_set], pipe->fs_dyn_ubo_binding) : 0;
        uint64_t vk = need_vs_du ? sm_ds_bind_key(scb->gfx_sets[pipe->vs_dyn_ubo_set], pipe->vs_dyn_ubo_binding) : 0;
        bool f_hit = !need_fs_du || (scb->dyn_ubo_mru_key[0] == fk && scb->dyn_ubo_mru_buf[0] != VK_NULL_HANDLE);
        bool v_hit = !need_vs_du || (scb->dyn_ubo_mru_key[1] == vk && scb->dyn_ubo_mru_buf[1] != VK_NULL_HANDLE);
        if (!f_hit || !v_hit) {
            std::lock_guard<std::mutex> lk(dev->mtx);
            if (!f_hit) {
                auto it = dev->ds_dyn_ubo_bindings.find(fk);
                if (it != dev->ds_dyn_ubo_bindings.end() && it->second.real_buf != VK_NULL_HANDLE) {
                    auto bit = dev->live_buf_id.find(it->second.real_buf);
                    if (bit != dev->live_buf_id.end() && bit->second == it->second.res_id) {
                        scb->dyn_ubo_mru_key[0] = fk;
                        scb->dyn_ubo_mru_buf[0] = it->second.real_buf;
                        scb->dyn_ubo_mru_off[0] = it->second.base_offset;
                        f_hit = true;
                    }
                }
            }
            if (!v_hit) {
                auto it = dev->ds_dyn_ubo_bindings.find(vk);
                if (it != dev->ds_dyn_ubo_bindings.end() && it->second.real_buf != VK_NULL_HANDLE) {
                    auto bit = dev->live_buf_id.find(it->second.real_buf);
                    if (bit != dev->live_buf_id.end() && bit->second == it->second.res_id) {
                        scb->dyn_ubo_mru_key[1] = vk;
                        scb->dyn_ubo_mru_buf[1] = it->second.real_buf;
                        scb->dyn_ubo_mru_off[1] = it->second.base_offset;
                        v_hit = true;
                    }
                }
            }
        }
        if (need_fs_du && f_hit) {
            fs_dyn_ubo_real_buf = scb->dyn_ubo_mru_buf[0];
            uint32_t dyn_off = (pipe->fs_dyn_ubo_slot < scb->gfx_dyn_counts[pipe->fs_dyn_ubo_set])
                               ? scb->gfx_dyn_offs[pipe->fs_dyn_ubo_set][pipe->fs_dyn_ubo_slot] : 0u;
            fs_dyn_ubo_byte_off = (uint32_t)scb->dyn_ubo_mru_off[0] + dyn_off;
        }
        if (need_vs_du && v_hit) {
            vs_dyn_ubo_real_buf = scb->dyn_ubo_mru_buf[1];
            uint32_t dyn_off = (pipe->vs_dyn_ubo_slot < scb->gfx_dyn_counts[pipe->vs_dyn_ubo_set])
                               ? scb->gfx_dyn_offs[pipe->vs_dyn_ubo_set][pipe->vs_dyn_ubo_slot] : 0u;
            vs_dyn_ubo_byte_off = (uint32_t)scb->dyn_ubo_mru_off[1] + dyn_off;
        }
    }
    SmBindlessMatEntry cur_mat_entry{};
    bool has_cur_mat_entry = false;
    if (!vsfs_quad_fused && (pipe->fs_bindless_ok || pipe->vs_bindless_ok)) {
        has_cur_mat_entry = sm_pack_bindless_mat_entry(dev, scb, pipe, cur_mat_entry);
    }
    uint32_t single_bp_slot = 0;
    if (!vsfs_quad_fused && !can_batch && (pipe->fs_batched_push_ok || pipe->fs_batched_dyn_ubo_ok || pipe->fs_bindless_ok || pipe->vs_batched_push_ok || pipe->vs_bindless_ok)) {
        single_bp_slot = dev->rast.batch_meta_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
        if ((pipe->fs_batched_push_ok || pipe->vs_batched_push_ok) && scb->push_size > 0)
            memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)single_bp_slot * 128u, scb->push_data, std::min(scb->push_size, 128u));
        if (pipe->fs_batched_dyn_ubo_ok)
            dev->rast.batch_dyn_off_ptr[single_bp_slot] = fs_dyn_ubo_byte_off;
        if (pipe->vs_bindless_ok)
            memcpy(dev->rast.bindless_mat_ptr + single_bp_slot, &cur_mat_entry, sizeof(SmBindlessMatEntry));
        else if (pipe->fs_bindless_ok)
            memcpy(dev->rast.bindless_mat_ptr + single_bp_slot, &cur_mat_entry, offsetof(SmBindlessMatEntry, vs_ubo_lo));
    }

    // L1-buffered VS UBO build + single contiguous memcpy into Write-Combined PCIe BAR (skipped 100% on vsfs_quad_fused!)
    auto* vs_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + slot * sizeof(SmVsParamsUBO));
    if (!vsfs_quad_fused) {
    SmVsParamsUBO vs_tmp;
    vs_tmp.vertex_count       = total_verts;
    vs_tmp.first_vertex       = indexed ? 0 : first_vert_or_idx;
    vs_tmp.instance_idx       = first_instance;
    vs_tmp.indexed            = indexed ? (scb->idx_type == VK_INDEX_TYPE_UINT16 ? 1u : (scb->idx_type == VK_INDEX_TYPE_UINT8_EXT ? 3u : 2u)) : 0u;
    vs_tmp.first_index        = indexed ? first_vert_or_idx : 0;
    vs_tmp.vertex_offset      = vertex_offset;
    vs_tmp.vert_stride_vec4   = use_emit ? pipe->vs_out_stride_vec4 : pipe->vert_stride_vec4;
    vs_tmp.idx_buf_offset     = (uint32_t)scb->idx_offset;
    vs_tmp.verts_per_instance = verts_per_inst;
    vs_tmp.vtx_inst_rate_mask = pipe->vtx_inst_rate_mask;
    vs_tmp.prim_restart_en    = (indexed && eff_prim_restart) ? 1u : 0u;
    vs_tmp.clip_vert_base     = 0u;
    vs_tmp.view_index         = scb->cur_view_index;
    vs_tmp.draw_id            = draw_idx;
    vs_tmp.vs_pad[0]          = 0u;
    vs_tmp.vs_pad[1]          = single_bp_slot;
    vs_tmp.vs_dyn_ubo_off     = vs_dyn_ubo_byte_off;
    vs_tmp.vs_pad2[0]         = slot;
    for (uint32_t b = 0; b < 4u; ++b) {
        vs_tmp.vtx_offsets[b]    = (uint32_t)scb->vtx_offsets[b];
        vs_tmp.vtx_strides[b]    = ((dmask & (1u << 12u)) && scb->has_dyn_vtx_stride[b]) ? scb->dyn_vtx_strides[b] : pipe->vtx_binding_strides[b];
        vs_tmp.vtx_offsets_hi[b] = (uint32_t)scb->vtx_offsets[b + 4u];
        vs_tmp.vtx_strides_hi[b] = ((dmask & (1u << 12u)) && scb->has_dyn_vtx_stride[b + 4u]) ? scb->dyn_vtx_strides[b + 4u] : pipe->vtx_binding_strides[b + 4u];
    }
    if (vs_quad_fused) {
        uint32_t qm = (total_tris & 15u) | ((topo_code & 7u) << 4u) |
                      ((eff_cull & VK_CULL_MODE_BACK_BIT) ? 256u : 0u) |
                      ((eff_cull & VK_CULL_MODE_FRONT_BIT) ? 512u : 0u) |
                      ((eff_ff == VK_FRONT_FACE_CLOCKWISE) ? 1024u : 0u) |
                      (!pipe->depth_clip ? 2048u : 0u) |
                      (pipe->last_provoking_vertex ? 4096u : 0u) |
                      ((indexed && eff_prim_restart) ? 8192u : 0u) |
                      (pipe->fs_uses_flat_or_primid ? 16384u : 0u);
        vs_tmp.vs_pad2[1] = qm;
        vs_tmp.vs_pad2[2] = (W & 0xFFFFu) | ((H & 0xFFFFu) << 16u);
        float qvp[4] = { vp.x, vp.y, vp.width, vp.height };
        int32_t qsc[4] = { sc_x0, sc_y0, sc_x1, sc_y1 };
        float qz[4]  = { vp.minDepth, vp.maxDepth, 0.0f, 0.0f };
        memcpy(&vs_tmp.vs_pad2[3],  qvp, 16u);
        memcpy(&vs_tmp.vs_pad2[7],  qsc, 16u);
        memcpy(&vs_tmp.vs_pad2[11], qz,  16u);
        memcpy(vs_ubo, &vs_tmp, offsetof(SmVsParamsUBO, vs_pad2) + 15u * sizeof(uint32_t));
    } else {
        memcpy(vs_ubo, &vs_tmp, offsetof(SmVsParamsUBO, vs_pad2) + sizeof(uint32_t));
    }
    }

    bool use_tess_gs           = (use_tess && use_gs);
    uint32_t emit_out_topo     = use_gs ? pipe->gs_out_topo : (use_tess ? pipe->tes_out_topo : 0u);
    uint32_t gs_verts_per_prim = (emit_out_topo == 5u) ? 1u : ((emit_out_topo == 3u) ? 2u : 3u);
    uint32_t gs_extra_v_base   = (dev->rast.cap_gs_verts > 400000u) ? (dev->rast.cap_gs_verts - 300000u) : (dev->rast.cap_gs_verts * 3u / 4u);
    uint32_t tes_vpp           = (pipe->tes_out_topo == 5u) ? 1u : ((pipe->tes_out_topo == 3u) ? 2u : 3u);
    uint32_t tes_max_out_prims = std::min(extra_t_base, gs_extra_v_base / tes_vpp);
    uint32_t gs_max_out_prims  = use_tess_gs ? std::min(extra_t_base, extra_v_base / gs_verts_per_prim)
                                             : std::min(extra_t_base, gs_extra_v_base / gs_verts_per_prim);
    if (use_tess) {
        uint32_t icp = std::max(1u, pipe->patch_control_points);
        uint32_t ocp = pipe->has_tcs ? std::max(1u, pipe->tcs_out_cp) : icp;
        uint32_t psz = pipe->tcs_patch_stride_vec4 + ocp * pipe->tcs_vert_stride_vec4;
        auto* ts_ubo = reinterpret_cast<SmTessParamsUBO*>((uint8_t*)dev->rast.tess_ubo_ptr + slot * sizeof(SmTessParamsUBO));
        ts_ubo->num_patches           = is_indirect ? 0xFFFFFFFFu : total_tris;
        ts_ubo->in_cp                 = icp;
        ts_ubo->out_cp                = ocp;
        ts_ubo->vs_stride_vec4        = pipe->vs_out_stride_vec4;
        ts_ubo->tcs_vert_stride_vec4  = pipe->tcs_vert_stride_vec4;
        ts_ubo->tcs_patch_stride_vec4 = pipe->tcs_patch_stride_vec4;
        ts_ubo->tes_out_stride_vec4   = use_gs ? pipe->tes_out_stride_vec4 : pipe->vert_stride_vec4;
        ts_ubo->max_out_prims         = tes_max_out_prims;
        ts_ubo->clip_vert_base        = 0u;
        ts_ubo->domain                = pipe->tes_domain;
        ts_ubo->spacing               = pipe->tes_spacing;
        ts_ubo->flags                 = (pipe->tes_ccw ? 1u : 0u) | (pipe->tes_point_mode ? 2u : 0u) | (pipe->has_tcs ? 4u : 0u);
        ts_ubo->view_index            = scb->cur_view_index;
        ts_ubo->max_patch_slots       = std::max(1u, dev->rast.cap_tess_patch_vec4 / std::max(1u, psz));
        ts_ubo->pad0                  = (pipe->vs_stage_clip_count & 15u) | ((pipe->tcs_clip_count & 15u) << 4u);
        ts_ubo->pad1                  = 0u;
    }
    if (use_gs) {
        auto* gs_ubo = reinterpret_cast<SmGsParamsUBO*>((uint8_t*)dev->rast.gs_ubo_ptr + slot * sizeof(SmGsParamsUBO));
        gs_ubo->prim_count     = (is_indirect || use_tess) ? 0xFFFFFFFFu : total_tris;
        gs_ubo->prims_per_inst = tris_per_inst;
        gs_ubo->verts_per_inst = verts_per_inst;
        gs_ubo->topo_code      = use_tess ? pipe->tes_out_topo : topo_code;
        gs_ubo->vs_stride_vec4 = use_tess ? pipe->tes_out_stride_vec4 : pipe->vs_out_stride_vec4;
        gs_ubo->gs_stride_vec4 = pipe->vert_stride_vec4;
        gs_ubo->max_out_prims  = gs_max_out_prims;
        gs_ubo->invocations    = pipe->gs_invocations;
        gs_ubo->meta_idx       = cap_tiles;
        gs_ubo->clip_vert_base = 0u;
        gs_ubo->last_pv        = pipe->last_provoking_vertex ? 1u : 0u;
        uint32_t gs_in_cc      = use_tess ? (pipe->tes_writes_clip_dist ? pipe->tes_clip_count : 0u) : pipe->vs_stage_clip_count;
        gs_ubo->flags          = ((!use_tess && indexed && eff_prim_restart) ? 1u : 0u) | ((gs_in_cc & 15u) << 4u);
    }

    // Mark color attachments dirty (cheap), and defer 480B WC PCIe fs_ubo write so batched draws #1..K-1 skip it 100%!
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
        if (col_imgs[r] && pipe->color_write_mask[r] != 0u) {
            col_imgs[r]->attach_dirty = true;
            scb->pass_wrote_col[r] = true;
        }
    }
    // v2.0 Zero-Atomic 64-bit 8x8 Bitmask Painter64 Fast-Path (W<=64, H<=64, painter's order, e.g. ACU 64x64 920-box cascades!)
    static const bool kNoPainter64 = (getenv("SMRAST_HOPPER_NO_PAINTER64") != nullptr);
    const bool s_painter_only_pre = (!eff_dtest || dep_img == nullptr || use_late_z || eff_dop == VK_COMPARE_OP_ALWAYS);
    const uint64_t p64_need_bytes = (uint64_t)(((total_tris + 31u) >> 5) * 32u +
                                               ((((total_tris + 31u) >> 5) + 31u) & ~31u) + 8192u) * 8ULL;
    const bool use_painter64 = (!kNoPainter64 && !ref_mode_forced && !can_batch &&
                                !(is_light_mark || is_light_shade_cand) &&
                                dev->hopper.ready && dev->hopper.fn_painter64_bin != VK_NULL_HANDLE &&
                                dev->hopper.fn_painter64_fine != VK_NULL_HANDLE &&
                                W > 0u && H > 0u && W <= 64u && H <= 64u && tx > 0u && ty > 0u && tx <= 4u && ty <= 4u &&
                                s_painter_only_pre && !eff_stest && !blend_peel && !stipple_peel &&
                                !stencil_only_fine && !early_stn && !occ_active && !scb->cond_render_active &&
                                !is_indirect && !use_emit && !use_prim_bin && !use_gs && !use_tess && !do_xfb &&
                                !eff_rast_discard && !fused_quad && !small_tri_coop && !poly_non_fill &&
                                !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist && !pipe->vs_writes_point_size &&
                                (!eff_db_en || (dep_img != nullptr && dep_img->attach_bda != 0ULL)) &&
                                topo_code <= 2u && !(topo_code == 2u && eff_prim_restart) &&
                                total_tris >= 64u && total_tris <= 65536u &&
                                S.clip_vert_bda != 0ULL && S.tri_setup_bda != 0ULL &&
                                S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                                S.vis_bda != 0ULL && S.ind_disp_bda != 0ULL &&
                                p64_need_bytes <= (uint64_t)cap_tiles * (uint64_t)SM_MAX_TRIS_PER_TILE * 4ULL);
    if (use_painter64) direct_2d = true;

    auto write_fs_ubo_to_slot = [&](uint32_t dst_slot, uint32_t p_in, uint32_t p_out, uint32_t p_hdr, bool keep_vis = false, uint32_t ws_cur_packed = 0u, uint32_t sp_peel_bits = 0u, SmFsParamsUBO* out_cpu = nullptr) {
        SmFsParamsUBO fu;
        fu.width = W;
        fu.height = H;
        fu.vert_stride_vec4 = pipe->vert_stride_vec4;
        fu.depth_write = (eff_dwrite && dep_img != nullptr) ? 1u : 0u;
        fu.rt_active_mask = 0;
        bool fq_stn_dtest_inline = (fused_quad && fq_ro_dtest && eff_stest && dep_img && dep_img->stencil_buf &&
                                    (stn_can_write(eff_sf) || stn_can_write(eff_sb)));
        fu.stencil_enable = (eff_stest ? 1u : 0u) | ((dep_img && dep_img->stencil_buf) ? 2u : 0u) |
                            ((needs_stencil_dfail || fq_stn_dtest_inline) ? (4u | (((uint32_t)eff_dop & 7u) << 4u)) : 0u);
        fu.stencil_front_cfg = sm_pack_stencil_cfg(eff_sf);
        fu.stencil_back_cfg  = sm_pack_stencil_cfg(eff_sb);
        fu.stencil_refs = (eff_sf.reference & 0xFFu) | ((eff_sb.reference & 0xFFu) << 8u);
        fu.tiles_x = tx;
        fu.direct_2d = can_batch ? 0u : (fused_quad_inline ? 3u : (fused_quad ? 2u : (direct_2d ? 1u : 0u)));
        fu.batch_push_base = single_bp_slot;
        for (int k = 0; k < 4; ++k)
            fu.blend_const[k] = ((dmask & (1u << 4u)) && scb->has_dyn_blend_const) ? scb->dyn_blend_const[k] : pipe->blend_constants[k];
        for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
            if (col_imgs[r] && pipe->color_write_mask[r] != 0u) {
                fu.rt_active_mask |= (1u << r);
                VkFormat rf = (scb->in_dyn_rendering && scb->dyn_col_views[r] && scb->dyn_col_views[r]->format != VK_FORMAT_UNDEFINED)
                              ? scb->dyn_col_views[r]->format : col_imgs[r]->format;
                fu.rt_fmt[r] = sm_format_code(rf);
            } else {
                fu.rt_fmt[r] = 0;
            }
            fu.rt_blend_en[r]   = (pipe->blend_enable[r] && !pipe->logic_op_enable) ? 1u : 0u;
            fu.rt_src_blend[r]  = (uint32_t)pipe->src_color_blend[r];
            fu.rt_dst_blend[r]  = (uint32_t)pipe->dst_color_blend[r];
            fu.rt_blend_op[r]   = (uint32_t)pipe->color_blend_op[r];
            fu.rt_src_alpha[r]  = (uint32_t)pipe->src_alpha_blend[r];
            fu.rt_dst_alpha[r]  = (uint32_t)pipe->dst_alpha_blend[r];
            fu.rt_alpha_op[r]   = (uint32_t)pipe->alpha_blend_op[r];
            fu.rt_write_mask[r] = pipe->color_write_mask[r] & 0xFu;
            fu.rt_stride_px[r]  = (col_imgs[r] && col_imgs[r]->linear_aliased) ? col_imgs[r]->row_stride_px : W;
        }
        fu.peel_in_base  = p_in;
        fu.peel_out_base = p_out;
        fu.peel_out_hdr  = p_hdr;
        uint32_t pre_fs_cc = pipe->vs_writes_clip_dist ? pipe->vs_clip_count : 0u;
        bool fq_need_dtest = (fused_quad && fq_ro_dtest && eff_dop != VK_COMPARE_OP_ALWAYS);
        fu.extra_cfg     = (pipe->logic_op_enable ? (1u | (((uint32_t)pipe->logic_op & 15u) << 1u)) : 0u) |
                           ((use_late_z || fq_need_dtest) ? (32u | (((uint32_t)eff_dop & 7u) << 6u)) : 0u) |
                           ((eff_db_en && (fused_quad || use_late_z)) ? 512u : 0u) |
                           (occ_active ? 1024u : 0u) |
                           (keep_vis ? 2048u : 0u) |
                           ((pre_fs_cc & 15u) << 16u) |
                           sp_peel_bits;
        fu.occ_query_idx   = occ_active ? scb->active_occ_idx : 0u;
        fu.depth_bounds[0] = eff_min_db;
        fu.depth_bounds[1] = eff_max_db;
        fu.view_index        = scb->cur_view_index;
        fu.ws_cursor_idx     = ws_cur_packed;
        fu.mat_filter_id     = 0u;
        fu.line_stipple_cfg  = eff_line_stipple_cfg;
        if (fused_quad_inline || vsfs_quad_fused) {
            fu.quad_vp[0] = vp.x; fu.quad_vp[1] = vp.y; fu.quad_vp[2] = vp.width; fu.quad_vp[3] = vp.height;
            fu.quad_sc[0] = sc_x0; fu.quad_sc[1] = sc_y0; fu.quad_sc[2] = sc_x1; fu.quad_sc[3] = sc_y1;
            fu.quad_z[0]  = vp.minDepth; fu.quad_z[1] = vp.maxDepth;
            fu.quad_meta  = (total_tris & 15u) | ((topo_code & 7u) << 4u) |
                            ((eff_cull & VK_CULL_MODE_BACK_BIT) ? 256u : 0u) |
                            ((eff_cull & VK_CULL_MODE_FRONT_BIT) ? 512u : 0u) |
                            ((eff_ff == VK_FRONT_FACE_CLOCKWISE) ? 1024u : 0u) |
                            (!pipe->depth_clip ? 2048u : 0u) |
                            (pipe->last_provoking_vertex ? 4096u : 0u) |
                            ((indexed && eff_prim_restart) ? 8192u : 0u);
        }
        if (vsfs_quad_fused) {
            fu.qv_vb0_lo     = (uint32_t)(vsfs_vb_bda[0] & 0xFFFFFFFFULL);
            fu.qv_vb0_hi     = (uint32_t)(vsfs_vb_bda[0] >> 32);
            fu.qv_vb1_lo     = (uint32_t)(vsfs_vb_bda[1] & 0xFFFFFFFFULL);
            fu.qv_vb1_hi     = (uint32_t)(vsfs_vb_bda[1] >> 32);
            fu.qv_vb0_stride = vsfs_vb_stride[0];
            fu.qv_vb1_stride = vsfs_vb_stride[1];
            fu.qv_vcount     = (total_verts & 0xFFu) | ((vsfs_inst_mask & 3u) << 8u) |
                               ((vsfs_vb_sub[0] & 3u) << 16u) | ((vsfs_vb_sub[1] & 3u) << 18u);
            fu.qv_fvert      = first_vert_or_idx;
            fu.qv_finst      = first_instance;
            fu.qv_draw_id    = draw_idx;
        } else {
            fu.qv_vb0_lo = fu.qv_vb0_hi = fu.qv_vb1_lo = fu.qv_vb1_hi = 0u;
            fu.qv_vb0_stride = fu.qv_vb1_stride = fu.qv_vcount = fu.qv_fvert = fu.qv_finst = fu.qv_draw_id = 0u;
        }
        if (out_cpu) *out_cpu = fu;
        memcpy((uint8_t*)dev->rast.fs_ubo_ptr + dst_slot * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));
        return fu.extra_cfg;
    };
    const uint32_t pmask = disp.allow_persistent_ws ? sm_get_pers_mask(dev) : 0u;
    const bool pers_mega  = (pmask & 0x01u) != 0u;
    const bool pers_fs    = (pmask & 0x04u) != 0u;
    const bool pers_bpeel = (pmask & 0x10u) != 0u;
    const bool small_pers_fine = (!can_batch && !blend_peel && !direct_2d && !fused_quad && !use_prim_bin && ((pmask & 0x02u) != 0u) &&
                                  (small_tri_coop || (S.direct_reset_ds != VK_NULL_HANDLE && !is_indirect && !use_emit)));
    const bool small_pers_fs   = (small_pers_fine && pipe->is_null_fs_stencil && !can_compact_stn);
    const bool single_compact_stn = (!can_batch && can_compact_stn);
    // v2.0 Exact scissor tile-origin tightening for vsfs_quad_fused & fused_quad_inline
    static const bool kEnableQuadTighten = (getenv("SMRAST_NO_QUAD_TIGHTEN") == nullptr);
    int32_t  q_ex0 = std::max<int32_t>(sc_x0, 0);
    int32_t  q_ey0 = std::max<int32_t>(sc_y0, 0);
    int32_t  q_ex1 = std::min<int32_t>(sc_x1, (int32_t)W);
    int32_t  q_ey1 = std::min<int32_t>(sc_y1, (int32_t)H);
    uint32_t q_tx0 = 0u, q_ty0 = 0u, q_tnx = tx, q_tny = ty, q_tile_org = 0u;
    if (!can_batch && !is_light_mark && (vsfs_quad_fused || fused_quad_inline)) {
        if (q_ex0 >= q_ex1 || q_ey0 >= q_ey1) return; // empty scissor -> 0 pixels
        if (kEnableQuadTighten) {
            q_tx0 = (uint32_t)(q_ex0 / 16);
            q_ty0 = (uint32_t)(q_ey0 / 16);
            q_tnx = (uint32_t)((q_ex1 - 1) / 16) - q_tx0 + 1u;
            q_tny = (uint32_t)((q_ey1 - 1) / 16) - q_ty0 + 1u;
            q_tile_org = (q_tx0 & 0xFFFFu) | ((q_ty0 & 0xFFFFu) << 16u);
        }
    }
    uint32_t bp_fs_slots[6] = {slot, slot, slot, slot, slot, slot};
    if (!can_batch && !is_light_mark) {
        if (blend_peel) {
            if (use_sp_bpeel) {
                uint32_t sp_bits = ((max_bpeels_cur & 7u) << 12u) | 32768u;
                write_fs_ubo_to_slot(slot, single_compact_stn ? (tx * ty) : 0u, 0u, 0u, false, 0u, sp_bits);
            } else {
                uint32_t num_tiles = tx * ty;
                bp_fs_slots[0] = slot;
                for (uint32_t it = 1u; it < 6u; ++it)
                    bp_fs_slots[it] = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                for (uint32_t it = 0u; it < 6u; ++it) {
                    uint32_t hdr = (it == 0u) ? 8u : (SM_DC_PEEL_HDR_BASE + (it - 1u) * 4u);
                    uint32_t ws  = pers_bpeel ? ((SM_DC_WS_PEEL_FS + it) | (hdr << 16u)) : 0u;
                    write_fs_ubo_to_slot(bp_fs_slots[it], it * num_tiles, 0u, 0u, true, ws);
                }
            }
        } else if (stipple_peel) {
            write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, 0u, (3u << 12u));
        } else {
            uint32_t p_in_val = (vsfs_quad_fused || fused_quad_inline) ? q_tile_org : (single_compact_stn ? (tx * ty) : 0u);
            write_fs_ubo_to_slot(slot, p_in_val, 0u, 0u, false, small_pers_fs ? (SM_DC_WS_FS_0 | (8u << 16u)) : 0u);
        }
    }

    // v1.2 Lock-Free Per-CB MRU Descriptor Set Resolver (eliminates 99.5% of dev->mtx locks on 14K-draw frames!)
    uint64_t cur_gen = dev->rast.ds_cache_gen.load(std::memory_order_acquire);
    if (scb->mru_gen != cur_gen) {
        scb->mru_gen = cur_gen;
        memset(scb->mru_key, 0, sizeof(scb->mru_key));
        memset(scb->mru_ds, 0, sizeof(scb->mru_ds));
    }
    auto get_cached_ds = [&](int mru_idx, std::unordered_map<uint64_t, VkDescriptorSet>& cache,
                             const std::vector<VkDescriptorSet>& pool, uint32_t& cursor,
                             const VkBuffer* bufs, uint32_t n, int dyn_binding, VkDeviceSize dyn_range) -> VkDescriptorSet {
        uint64_t key = sm_hash_bufs(bufs, n);
        if (mru_idx >= 0 && scb->mru_key[mru_idx] == key && scb->mru_ds[mru_idx] != VK_NULL_HANDLE)
            return scb->mru_ds[mru_idx];
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = cache.find(key);
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (it != cache.end()) {
            ds = it->second;
        } else {
            if (cache.size() >= SmRasterEngine::MAX_DS_RING / 2) {
                cache.clear();
                dev->rast.ds_cache_gen.fetch_add(1, std::memory_order_release);
            }
            ds = pool[cursor % pool.size()];
            cursor++;
            VkDescriptorBufferInfo bi[20];
            VkWriteDescriptorSet ws[20];
            for (uint32_t i = 0; i < n; ++i) {
                bool is_dyn = ((int)i == dyn_binding);
                bi[i] = {bufs[i], 0, is_dyn ? dyn_range : VK_WHOLE_SIZE};
                ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, i, 0, 1,
                         is_dyn ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                         nullptr, &bi[i]};
            }
            dev->fn.UpdateDescriptorSets(dev->real_dev, n, ws, 0, nullptr);
            cache[key] = ds;
        }
        if (mru_idx >= 0) { scb->mru_key[mru_idx] = key; scb->mru_ds[mru_idx] = ds; }
        return ds;
    };

    VkDescriptorSet cur_vs_ds = VK_NULL_HANDLE;
    if (!vsfs_quad_fused) {
        uint32_t used_vb_mask = 0;
        for (const auto& bd : pipe->vtx_input.bindings)
            if (bd.binding < SM_MAX_VTX_BINDINGS) used_vb_mask |= (1u << bd.binding);
        auto get_vb = [&](uint32_t b) -> VkBuffer {
            return ((used_vb_mask & (1u << b)) && scb->vtx_bufs[b]) ? scb->vtx_bufs[b]->real_buf : dev->rast.dummy_buf;
        };
        VkBuffer vbufs[18] = {
            S.clip_vert_buf,
            (indexed && scb->idx_buf) ? scb->idx_buf->real_buf : dev->rast.dummy_buf,
            get_vb(0), get_vb(1), get_vb(2), get_vb(3), get_vb(4), get_vb(5), get_vb(6), get_vb(7),
            dev->rast.vs_ubo_buf,
            dev->rast.vs_ubo_buf,
            dev->rast.mega_meta_buf,
            S.ind_disp_buf,
            dev->rast.batch_push_buf,
            vs_dyn_ubo_real_buf,
            S.tri_setup_buf,
            dev->rast.bindless_mat_buf
        };
        cur_vs_ds = get_cached_ds(0, dev->rast.vs_ds_cache, dev->rast.vs_int_ds, dev->rast.vs_ds_cursor, vbufs, 18, 10, sizeof(SmVsParamsUBO));
    }

    VkDescriptorSet cur_gs_ds = VK_NULL_HANDLE, cur_tess_ds = VK_NULL_HANDLE, cur_gs_fin_ds = VK_NULL_HANDLE;
    if (use_tess) {
        VkBuffer tbufs[5] = {
            S.clip_vert_buf, dev->rast.gs_vert_buf, S.ind_disp_buf,
            dev->rast.tess_ubo_buf, dev->rast.tess_patch_buf
        };
        cur_tess_ds = get_cached_ds(-1, dev->rast.gs_ds_cache, dev->rast.gs_int_ds, dev->rast.gs_ds_cursor, tbufs, 5, 3, sizeof(SmTessParamsUBO));
    }
    if (use_gs) {
        VkBuffer gbufs[5] = {
            use_tess_gs ? dev->rast.gs_vert_buf : S.clip_vert_buf,
            use_tess_gs ? S.clip_vert_buf : dev->rast.gs_vert_buf,
            S.ind_disp_buf,
            dev->rast.gs_ubo_buf, S.tile_count_buf
        };
        cur_gs_ds = get_cached_ds(1, dev->rast.gs_ds_cache, dev->rast.gs_int_ds, dev->rast.gs_ds_cursor, gbufs, 5, 3, sizeof(SmGsParamsUBO));
    }
    if (use_emit) {
        VkBuffer gfbufs[7] = {
            dev->rast.dummy_buf, dev->rast.vs_ubo_buf, S.tile_count_buf,
            S.ind_disp_buf, dev->rast.dummy_buf, dev->rast.dummy_buf, dev->rast.mega_meta_buf
        };
        cur_gs_fin_ds = get_cached_ds(-1, dev->rast.ind_prep_ds_cache, dev->rast.ind_prep_ds, dev->rast.ind_cursor, gfbufs, 7, -1, 0);
    }

    bool use_gs_vbuf = (use_emit && !use_tess_gs);
    VkBuffer active_vert_buf = use_gs_vbuf ? dev->rast.gs_vert_buf : S.clip_vert_buf;
    VkDescriptorSet cur_fs_ds = VK_NULL_HANDLE;
    if (pipe->fs_comp_pipe || occ_active) {
        VkBuffer fbufs[20];
        fbufs[0] = active_vert_buf;
        fbufs[1] = S.tri_setup_buf;
        fbufs[2] = S.vis_buf;
        for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
            fbufs[3 + r] = col_imgs[r] ? col_imgs[r]->attach_buf : dev->rast.dummy_buf;
        fbufs[11] = dep_buf;
        fbufs[12] = stn_buf;
        fbufs[13] = dev->rast.fs_ubo_buf;
        fbufs[14] = S.active_tiles_buf;
        fbufs[15] = dev->rast.batch_push_buf;
        fbufs[16] = fs_dyn_ubo_real_buf;
        fbufs[17] = dev->rast.batch_dyn_off_buf;
        fbufs[18] = S.ind_disp_buf;
        fbufs[19] = occ_active ? scb->active_occ_qp->occ_buf : dev->rast.dummy_buf;
        cur_fs_ds = get_cached_ds(2, dev->rast.fs_ds_cache, dev->rast.fs_int_ds, dev->rast.fs_ds_cursor, fbufs, 20, 13, sizeof(SmFsParamsUBO));
    }

    VkDescriptorSet cur_bin_ds = VK_NULL_HANDLE;
    VkDescriptorSet cur_fine_ds = VK_NULL_HANDLE;
    if (!vsfs_quad_fused) {
        VkBuffer bbufs[10] = {
            active_vert_buf, S.tri_setup_buf, S.tile_count_buf, S.tile_bins_buf,
            S.vis_buf, dep_buf, S.active_tiles_buf, S.ind_disp_buf, hiz_buf, dev->rast.mega_meta_buf
        };
        cur_bin_ds = get_cached_ds(3, dev->rast.bin_ds_cache, dev->rast.bin_ds, dev->rast.bin_ds_cursor, bbufs, 10, -1, 0);

        VkBuffer fnbufs[9] = {bbufs[1], bbufs[2], bbufs[3], bbufs[4], bbufs[5], bbufs[6], bbufs[8], S.ind_disp_buf, stn_buf};
        cur_fine_ds = get_cached_ds(4, dev->rast.fine_ds_cache, dev->rast.fine_ds, dev->rast.fine_ds_cursor, fnbufs, 9, -1, 0);
    }

    VkDescriptorSet cur_dep_ds = VK_NULL_HANDLE;
    if (eff_no_fs && !occ_active) {
        VkBuffer dbufs[5] = {S.tri_setup_buf, S.vis_buf, dep_buf, S.active_tiles_buf, S.ind_disp_buf};
        cur_dep_ds = get_cached_ds(5, dev->rast.dep_ds_cache, dev->rast.depth_only_ds, dev->rast.dep_ds_cursor, dbufs, 5, -1, 0);
    }

    VkDescriptorSet cur_hiz_ds = VK_NULL_HANDLE;
    if (can_batch || (eff_dwrite && can_use_hiz)) {
        VkBuffer hbufs[5] = {S.active_tiles_buf, dep_buf, hiz_buf, S.ind_disp_buf, S.vis_buf};
        cur_hiz_ds = get_cached_ds(6, dev->rast.hiz_ds_cache, dev->rast.hiz_update_ds, dev->rast.hiz_ds_cursor, hbufs, 5, -1, 0);
    }

    VkDescriptorSet cur_ind_ds = VK_NULL_HANDLE;
    if (is_indirect) {
        VkBuffer ibufs[7] = {
            ind_real_buf, dev->rast.vs_ubo_buf, S.tile_count_buf,
            S.ind_disp_buf, cnt_real_buf ? cnt_real_buf : dev->rast.dummy_buf,
            cond_real_buf ? cond_real_buf : dev->rast.dummy_buf, dev->rast.mega_meta_buf
        };
        cur_ind_ds = get_cached_ds(7, dev->rast.ind_prep_ds_cache, dev->rast.ind_prep_ds, dev->rast.ind_cursor, ibufs, 7, -1, 0);
    }

    // --- Build bin/fine flags & route batchable draws (opaque + GPU depth-peeling discard!) into Uber-Batcher! ---
    uint32_t rflags = 0;
    if (eff_cull & VK_CULL_MODE_BACK_BIT)  rflags |= 1u;
    if (eff_cull & VK_CULL_MODE_FRONT_BIT) rflags |= 2u;
    if (eff_ff == VK_FRONT_FACE_CLOCKWISE) rflags |= 4u;
    if (eff_dtest && !needs_stencil_dfail && dep_img != nullptr) rflags |= 8u;
    rflags |= (((uint32_t)eff_dop & 7u) << 4u);
    rflags |= ((bin_topo_code & 7u) << 8u);
    if (!pipe->depth_clip)                 rflags |= 2048u;
    if (eff_dbias_en)                      rflags |= 4096u;
    if (use_prebin_hiz)                    rflags |= 8192u;
    if (pipe->vs_writes_point_size)        rflags |= 16384u;
    if (direct_2d)                         rflags |= 32768u;
    if (eff_db_en)                         rflags |= 262144u; // Fine bit18 = depth_bounds_en

    uint32_t rflags2 = 0;
    if (pipe->last_provoking_vertex)       rflags2 |= 1u;
    if (indexed && eff_prim_restart)       rflags2 |= 2u;
    if (pipe->vs_writes_clip_dist && pipe->vs_clip_count > 0)
        rflags2 |= 8u | (((pipe->vs_clip_count - 1u) & 7u) << 5u);
    if (pipe->vs_writes_cull_dist && pipe->vs_cull_count > 0)
        rflags2 |= 16u | (((pipe->vs_cull_count - 1u) & 7u) << 8u);
    if (eff_db_en)                         rflags2 |= 2048u;
    if (use_late_z)                        rflags2 |= 4096u;
    if (blend_peel)                        rflags2 |= 4u; // v1.4: disable CuRast bypass so Single-Pass Top-K captures ALL layers!
    if (poly_non_fill) {
        rflags2 |= (pipe->polygon_mode == VK_POLYGON_MODE_LINE) ? 8192u : 16384u;
    }
    if (use_gs && pipe->gs_writes_prim_id) rflags2 |= 131072u;
    if ((bin_topo_code & 8u) != 0u)        rflags2 |= 262144u;
    if (is_line_draw)                      rflags2 |= ((eff_line_mode & 3u) << 19u) | (eff_line_stipple_en ? (1u << 21u) : 0u);
    uint32_t fine_rflags2 = use_late_z ? 1u : 0u;

    // v1.9 Coalesced Deferred Lighting Pool (Mark A_p + Shade B_p pairs -> 1 Mega-VS + 1 Bin + 1 In-Register Stencil Fine + 1 FS!)
    if (is_light_mark || is_light_shade_cand) {
        auto fill_light_bd = [&](SmBatchedDraw& bd) {
            bd.is_indirect = false;
            bd.ind_prep_ds = VK_NULL_HANDLE;
            bd.ind_buf_bda = 0ULL;
            bd.cnt_buf_bda = 0ULL;
            bd.ind_w_off   = 0xFFFFFFFFu;
            bd.count_w_off = 0xFFFFFFFFu;
            bd.draw_idx    = draw_idx;
            bd.indexed     = indexed ? 1u : 0u;
            bd.topo_code   = topo_code;
            bd.vs_slot = slot; bd.total_verts = total_verts; bd.total_tris = total_tris;
            bd.tris_per_inst = tris_per_inst; bd.verts_per_inst = verts_per_inst;
            bd.clip_vert_base = 0u; bd.tri_setup_base = 0u;
            bd.bin_rflags  = rflags & ~(8192u | 32768u);
            bd.bin_rflags2 = rflags2 | 4u;
            bd.min_db = eff_min_db; bd.max_db = eff_max_db;
            bd.clip_cull_slot = 0u;
            bd.vs_pipe = pipe->vs_comp_pipe;
            bd.vs_layout = pipe->vs_canon_layout ? pipe->vs_canon_layout : pipe->layout->sm_vs_layout;
            bd.sm_set_index = pipe->layout->sm_set_index; bd.vs_ds = cur_vs_ds;
            bd.app_set_mask = scb->gfx_set_mask;
            for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                bd.app_sets[s] = scb->gfx_sets[s];
                bd.app_dyn_cnt[s] = scb->gfx_dyn_counts[s];
                for (uint32_t k = 0; k < scb->gfx_dyn_counts[s] && k < 8u; ++k) bd.app_dyn_off[s][k] = scb->gfx_dyn_offs[s][k];
            }
            bd.push_size = std::min<uint32_t>(scb->push_size, 256u);
            if (bd.push_size > 0) memcpy(bd.push_data, scb->push_data, bd.push_size);
            bd.fs_dyn_ubo_byte_off = fs_dyn_ubo_byte_off;
            bd.vs_dyn_ubo_byte_off = vs_dyn_ubo_byte_off;
            bd.mat_entry           = cur_mat_entry;
            bd.has_mat_entry       = has_cur_mat_entry;
            bd.vs_owner_pipe       = pipe;
            bd.vs_pl = pipe->layout;
            bd.vp = vp; bd.sc_x0 = sc_x0; bd.sc_y0 = sc_y0; bd.sc_x1 = sc_x1; bd.sc_y1 = sc_y1;
            bd.dbias_const = eff_dbias_const; bd.dbias_slope = eff_dbias_slope;
            bd.dbias_clamp = eff_dbias_clamp; bd.line_width = eff_line_width;
            bd.idx_bda = 0ULL; bd.idx_byte_off = 0u; bd.idx_first = 0u; bd.idx_max_elem = 0u;
            bd.idx_cache_gen = 0u; bd.idx_type_code = 0u; bd.idx_prim_restart = false;
        };
        auto& L = scb->light_batch;
        const bool eff_dtest_dep = (eff_dtest && dep_img != nullptr);
        if (is_light_mark) {
            bool need_lflush = L.active && (
                L.has_pending_mark ||
                L.pairs.size() >= l_max_pairs ||
                L.W != W || L.H != H || L.dep_img != dep_img ||
                L.mark_dop != (uint32_t)eff_dop || L.mark_dtest != eff_dtest_dep ||
                L.mark_comm_mode != stn_comm ||
                L.mark_stn_front_cfg != stn_fc_packed || L.mark_stn_back_cfg != stn_bc_packed ||
                L.mark_stn_refs != stn_rf_packed ||
                L.accum_verts + total_verts > std::min(extra_v_base, 2800000u) ||
                L.accum_tris  + total_tris  > std::min(extra_t_base, 65536u));
            if (need_lflush) sm_flush_light_batch(scb);
            if (!L.active) {
                L.active = true;
                L.slot_id = rslot;
                L.has_pending_mark = false;
                L.W = W; L.H = H; L.tx = tx; L.ty = ty;
                L.extra_v_base = extra_v_base; L.extra_t_base = extra_t_base;
                L.dep_img = dep_img;
                for (uint32_t r = 0; r < SM_MAX_MRT; ++r) L.col_imgs[r] = col_imgs[r];
                L.col_count = 0u;
                L.mark_dop = (uint32_t)eff_dop;
                L.mark_dtest = eff_dtest_dep;
                L.mark_comm_mode = stn_comm;
                L.mark_stn_front_cfg = stn_fc_packed;
                L.mark_stn_back_cfg  = stn_bc_packed;
                L.mark_stn_refs      = stn_rf_packed;
                L.mark_vert_stride   = pipe->vert_stride_vec4;
                L.shade_vert_stride  = 2u;
                L.fs_owner_pipe      = nullptr;
                L.fs_pipe            = VK_NULL_HANDLE;
                L.fs_layout          = VK_NULL_HANDLE;
                L.fs_ds              = VK_NULL_HANDLE;
                L.pairs.clear();
                L.accum_verts = 0u;
                L.accum_tris  = 0u;
            } else {
                L.mark_vert_stride = std::max(L.mark_vert_stride, pipe->vert_stride_vec4);
            }
            fill_light_bd(L.pending_mark);
            L.has_pending_mark = true;
            L.accum_verts += total_verts;
            L.accum_tris  += total_tris;
            return;
        } else {
            float cur_bc[4];
            for (int k = 0; k < 4; ++k)
                cur_bc[k] = ((dmask & (1u << 4u)) && scb->has_dyn_blend_const) ? scb->dyn_blend_const[k] : pipe->blend_constants[k];
            const uint32_t eff_max_pairs = (eff_cull == VK_CULL_MODE_NONE) ? std::max(1u, l_max_pairs / 2u) : l_max_pairs;
            bool shade_compat = (L.active && L.has_pending_mark &&
                                 L.W == W && L.H == H && L.dep_img == dep_img &&
                                 L.pairs.size() < eff_max_pairs &&
                                 L.accum_verts + total_verts <= std::min(extra_v_base, 2800000u) &&
                                 L.accum_tris  + total_tris  <= std::min(extra_t_base, 65536u));
            if (shade_compat && !L.pairs.empty()) {
                if (L.fs_owner_pipe != pipe || L.fs_pipe != pipe->fs_comp_pipe ||
                    L.fs_layout != pipe->layout->sm_fs_layout || L.fs_ds != cur_fs_ds ||
                    L.shade_dop != (uint32_t)eff_dop || L.shade_dtest != eff_dtest_dep ||
                    L.shade_stn_front_cfg != stn_fc_packed || L.shade_stn_back_cfg != stn_bc_packed ||
                    L.shade_stn_refs != stn_rf_packed ||
                    memcmp(L.shade_blend_const, cur_bc, 16) != 0) {
                    shade_compat = false;
                }
                if (shade_compat) {
                    uint32_t nbl = pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask;
                    for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                        if (!(nbl & (1u << s))) continue;
                        bool ma = (L.fs_app_set_mask & (1u << s)) != 0u;
                        bool mb = (scb->gfx_set_mask & (1u << s)) != 0u;
                        if (ma != mb) { shade_compat = false; break; }
                        if (ma) {
                            if (L.fs_app_sets[s] != scb->gfx_sets[s] || L.fs_app_dyn_cnt[s] != scb->gfx_dyn_counts[s]) { shade_compat = false; break; }
                            for (uint32_t k = 0; k < scb->gfx_dyn_counts[s] && k < 8u; ++k) {
                                if (pipe->fs_batched_dyn_ubo_ok && s == pipe->fs_dyn_ubo_set && k == pipe->fs_dyn_ubo_slot) continue;
                                if (L.fs_app_dyn_off[s][k] != scb->gfx_dyn_offs[s][k]) { shade_compat = false; break; }
                            }
                            if (!shade_compat) break;
                        }
                    }
                }
                if (shade_compat && pipe->fs_uses_push_constants && !pipe->fs_batched_push_ok) {
                    uint32_t psz = std::min<uint32_t>(scb->push_size, 256u);
                    if (L.fs_push_size != psz || (psz > 0 && memcmp(L.fs_push_data, scb->push_data, psz) != 0))
                        shade_compat = false;
                }
            }
            if (shade_compat) {
                if (L.pairs.empty()) {
                    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) L.col_imgs[r] = col_imgs[r];
                    L.shade_dop           = (uint32_t)eff_dop;
                    L.shade_dtest         = eff_dtest_dep;
                    L.shade_stn_front_cfg = stn_fc_packed;
                    L.shade_stn_back_cfg  = stn_bc_packed;
                    L.shade_stn_refs      = stn_rf_packed;
                    L.shade_vert_stride   = pipe->vert_stride_vec4;
                    memcpy(L.shade_blend_const, cur_bc, 16);
                    L.fs_owner_pipe       = pipe;
                    L.fs_pipe             = pipe->fs_comp_pipe;
                    L.fs_layout           = pipe->layout->sm_fs_layout;
                    L.fs_ds               = cur_fs_ds;
                    L.fs_sm_set_index     = pipe->layout->sm_set_index;
                    L.fs_app_set_mask     = scb->gfx_set_mask;
                    for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                        L.fs_app_sets[s]    = scb->gfx_sets[s];
                        L.fs_app_dyn_cnt[s] = scb->gfx_dyn_counts[s];
                        for (uint32_t k = 0; k < scb->gfx_dyn_counts[s] && k < 8u; ++k) L.fs_app_dyn_off[s][k] = scb->gfx_dyn_offs[s][k];
                    }
                    L.fs_push_size = std::min<uint32_t>(scb->push_size, 256u);
                    if (L.fs_push_size > 0) memcpy(L.fs_push_data, scb->push_data, L.fs_push_size);
                    L.fs_slot = slot;
                    write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, 0u, 0u, &L.fs_ubo_cpu);
                } else {
                    L.shade_vert_stride = std::max(L.shade_vert_stride, pipe->vert_stride_vec4);
                }
                L.pairs.emplace_back();
                L.pairs.back().mark = L.pending_mark;
                fill_light_bd(L.pairs.back().shade);
                L.has_pending_mark = false;
                L.accum_verts += total_verts;
                L.accum_tris  += total_tris;
                if (L.pairs.size() >= eff_max_pairs) sm_flush_light_batch(scb);
                return;
            }
            // Incompatible Shade draw: flush prior pairs + pending_mark to HBM3 stencil, then execute this Shade draw normally!
            sm_flush_light_batch(scb);
        }
    }

    if (can_batch) {
        if (scb->light_batch.active) sm_flush_light_batch(scb);
        uint64_t fhash = 1469598103934665603ULL;
        auto mix64 = [&](uint64_t v) { fhash ^= v; fhash *= 1099511628211ULL; };
        mix64((uint64_t)(uintptr_t)(eff_no_fs ? VK_NULL_HANDLE : pipe->fs_comp_pipe));
        mix64((uint64_t)(uintptr_t)cur_bin_ds);
        mix64((uint64_t)(uintptr_t)cur_fine_ds);
        mix64((uint64_t)(uintptr_t)(eff_no_fs ? cur_dep_ds : cur_fs_ds));
        mix64(((uint64_t)eff_dwrite << 1) | ((uint64_t)can_use_hiz << 2) | ((uint64_t)eff_dop << 3) |
              ((uint64_t)pipe->vert_stride_vec4 << 8) | ((uint64_t)eff_stest << 16) |
              ((uint64_t)(!eff_no_fs && pipe->fs_has_discard) << 17) | ((uint64_t)eff_db_en << 18) |
              ((uint64_t)batchable_blend << 19) | ((uint64_t)eff_dtest << 20) |
              ((uint64_t)(pipe->vs_writes_clip_dist ? pipe->vs_clip_count : 0u) << 24));
        if (batchable_blend) {
            for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
                mix64(((uint64_t)pipe->blend_enable[r]) | ((uint64_t)pipe->src_color_blend[r] << 1) |
                      ((uint64_t)pipe->dst_color_blend[r] << 6) | ((uint64_t)pipe->color_blend_op[r] << 11) |
                      ((uint64_t)pipe->src_alpha_blend[r] << 14) | ((uint64_t)pipe->dst_alpha_blend[r] << 19) |
                      ((uint64_t)pipe->alpha_blend_op[r] << 24));
            }
            for (int k = 0; k < 4; ++k) {
                float bc = ((dmask & (1u << 4u)) && scb->has_dyn_blend_const) ? scb->dyn_blend_const[k] : pipe->blend_constants[k];
                uint32_t bcu = 0; memcpy(&bcu, &bc, 4); mix64(bcu);
            }
        }
        if (eff_db_en) {
            uint32_t mb0 = 0, mb1 = 0; memcpy(&mb0, &eff_min_db, 4); memcpy(&mb1, &eff_max_db, 4);
            mix64(((uint64_t)mb0 << 32) | mb1);
        }
        if (eff_stest) {
            mix64(stn_fc_packed);
            mix64(stn_bc_packed);
            mix64(stn_rf_packed);
        }
        if (!eff_no_fs && pipe->fs_comp_pipe) {
            mix64((uint64_t)(uintptr_t)pipe->layout->sm_fs_layout);
            uint32_t eff_non_bl_mask = pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask;
            mix64((uint64_t)(scb->gfx_set_mask & eff_non_bl_mask));
            for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                if (!(eff_non_bl_mask & (1u << s))) continue; // v1.3 Cross-Material Bindless Mega-Batching!
                if (scb->gfx_set_mask & (1u << s)) {
                    mix64((uint64_t)(uintptr_t)scb->gfx_sets[s]);
                    mix64(scb->gfx_dyn_counts[s]);
                    for (uint32_t k = 0; k < scb->gfx_dyn_counts[s]; ++k) {
                        if (pipe->fs_batched_dyn_ubo_ok && s == pipe->fs_dyn_ubo_set && k == pipe->fs_dyn_ubo_slot) continue;
                        mix64(scb->gfx_dyn_offs[s][k]);
                    }
                }
            }
            if (pipe->fs_uses_push_constants && !pipe->fs_batched_push_ok && scb->push_size > 0) {
                mix64(scb->push_size);
                for (uint32_t p = 0; p < scb->push_size; p += 4) {
                    uint32_t w = 0; memcpy(&w, scb->push_data + p, std::min(4u, scb->push_size - p)); mix64(w);
                }
            }
            for (uint32_t r = 0; r < SM_MAX_MRT; ++r) mix64(pipe->color_write_mask[r]);
        }

        // v1.4 Render-Pass Multi-Bucket Opaque-First / Discard-Second Coalescing Pool + Nanite Multi-FS
        //   AND Strict-Order Multi-FS BlendPeel Pool (coalesces heterogeneous blended decals/UI in exact API order!)
        static const bool kEnableRpReorder   = (getenv("SMRAST_NO_RP_REORDER") == nullptr);
        static const bool kEnableNaniteBlend = (getenv("SMRAST_NO_NANITE_BLEND") == nullptr);
        bool stn_writes = eff_stest && dep_img && dep_img->has_stencil && (stn_can_write(eff_sf) || stn_can_write(eff_sb));
        bool stn_reorder_ok = !eff_stest || !stn_writes ||
                              (stencil_batch_ok && eff_sf.compareOp == VK_COMPARE_OP_ALWAYS && eff_sb.compareOp == VK_COMPARE_OP_ALWAYS);
        bool reorder_ok = kEnableRpReorder && pers_mega && !batchable_blend && stn_reorder_ok &&
                          ((eff_dwrite && depth_ordered_op) || equal_prepass_op);
        const uint32_t b_num_tiles = tx * ty;
        const uint32_t b_max_mats = (b_num_tiles > 0u && S.cap_active_tiles > b_num_tiles)
                                    ? std::min<uint32_t>(64u, (S.cap_active_tiles / b_num_tiles) - 1u) : 0u;
        bool blend_pool_ok = kEnableNaniteBlend && pers_mega && batchable_blend && !eff_dwrite &&
                             pipe->fs_comp_pipe != VK_NULL_HANDLE && cur_hiz_ds != VK_NULL_HANDLE && b_max_mats >= 2u;
        uint32_t max_k = pers_mega ? SM_MEGA_MAX_DRAWS : 255u;
        SmDrawBatch* Bptr = nullptr;
        if (reorder_ok) {
            uint64_t pkey = 1469598103934665603ULL;
            auto pmix = [&](uint64_t v) { pkey ^= v; pkey *= 1099511628211ULL; };
            pmix(((uint64_t)W << 32) | H);
            pmix((uint64_t)(uintptr_t)dep_img);
            pmix(((uint64_t)eff_dwrite << 1) | ((uint64_t)eff_dop << 2) | ((uint64_t)eff_stest << 6) |
                 ((uint64_t)can_use_hiz << 7) | ((uint64_t)eff_db_en << 8));
            if (eff_db_en) {
                uint32_t mb0 = 0, mb1 = 0; memcpy(&mb0, &eff_min_db, 4); memcpy(&mb1, &eff_max_db, 4);
                pmix(((uint64_t)mb0 << 32) | mb1);
            }
            if (scb->batch.active || !scb->blend_mats.empty()) sm_flush_draw_batch(scb, false);
            if (!scb->rp_buckets.empty() && (!scb->rp_pool_reorderable || scb->rp_pool_key != pkey || scb->rp_pool_draws >= 6144u)) {
                sm_flush_draw_batch(scb, false);
            }
            scb->rp_pool_key = pkey;
            scb->rp_pool_reorderable = true;
            for (auto& bk : scb->rp_buckets) {
                if (bk.active && bk.fs_state_hash == fhash && bk.W == W && bk.H == H) {
                    bool will_ind = bk.is_indirect || is_indirect;
                    bool bk_full = (bk.draws.size() >= max_k) ||
                                   (!will_ind && (bk.accum_verts + total_verts > std::min(extra_v_base, 2800000u) ||
                                                  bk.accum_tris  + total_tris  > std::min(extra_t_base, 1200000u)));
                    if (bk_full) {
                        scb->rp_pool_draws -= std::min(scb->rp_pool_draws, (uint32_t)bk.draws.size());
                        sm_flush_one_batch(scb, bk);
                    }
                    Bptr = &bk;
                    break;
                }
            }
            if (!Bptr) {
                if (scb->rp_buckets.size() >= 128u) {
                    sm_flush_draw_batch(scb, false);
                    scb->rp_pool_key = pkey;
                    scb->rp_pool_reorderable = true;
                }
                scb->rp_buckets.emplace_back();
                Bptr = &scb->rp_buckets.back();
            }
            scb->rp_pool_draws++;
        } else if (blend_pool_ok) {
            if (scb->batch.active || !scb->rp_buckets.empty()) sm_flush_draw_batch(scb, false);
            constexpr uint32_t kFineMask = 8u | (7u << 4u) | 8192u | 32768u | 65536u | 262144u;
            uint64_t bkey = 1469598103934665603ULL;
            auto bmix = [&](uint64_t v) { bkey ^= v; bkey *= 1099511628211ULL; };
            bmix(((uint64_t)W << 32) | H);
            bmix((uint64_t)(uintptr_t)cur_bin_ds);
            bmix((uint64_t)(uintptr_t)cur_fine_ds);
            bmix((uint64_t)(uintptr_t)cur_hiz_ds);
            bmix((uint64_t)(uintptr_t)dep_img);
            bmix(((uint64_t)eff_dtest << 0) | ((uint64_t)(rflags & kFineMask) << 1) | ((uint64_t)fine_rflags2 << 32));
            if (eff_db_en) {
                uint32_t mb0 = 0, mb1 = 0; memcpy(&mb0, &eff_min_db, 4); memcpy(&mb1, &eff_max_db, 4);
                bmix(((uint64_t)mb0 << 32) | mb1);
            }
            int mi = -1;
            if (!scb->blend_mats.empty() && scb->blend_pool_key == bkey) {
                for (int idx = 0; idx < (int)scb->blend_mats.size(); ++idx) {
                    if (scb->blend_mats[idx].active && scb->blend_mats[idx].fs_state_hash == fhash &&
                        scb->blend_mats[idx].W == W && scb->blend_mats[idx].H == H) { mi = idx; break; }
                }
            }
            bool will_ind = scb->blend_any_ind || is_indirect;
            bool need_bflush = !scb->blend_mats.empty() && (
                scb->blend_pool_key != bkey ||
                scb->blend_order.size() >= max_k ||
                (mi < 0 && scb->blend_mats.size() >= b_max_mats) ||
                (!will_ind && (scb->blend_accum_verts + total_verts > std::min(extra_v_base, 2800000u) ||
                               scb->blend_accum_tris  + total_tris  > std::min(extra_t_base, 1200000u))));
            if (need_bflush) {
                sm_flush_draw_batch(scb, false);
                mi = -1;
            }
            if (mi < 0) {
                mi = (int)scb->blend_mats.size();
                scb->blend_mats.emplace_back();
            }
            scb->blend_pool_key = bkey;
            Bptr = &scb->blend_mats[mi];
            scb->blend_order.emplace_back((uint16_t)mi, (uint16_t)Bptr->draws.size());
            scb->blend_accum_verts += total_verts;
            scb->blend_accum_tris  += total_tris;
            if (is_indirect) scb->blend_any_ind = true;
        } else {
            if (!scb->rp_buckets.empty() || !scb->blend_mats.empty()) sm_flush_draw_batch(scb, false);
            auto& B = scb->batch;
            bool ind_mismatch = (!pers_mega && B.is_indirect != is_indirect);
            bool will_be_ind  = B.is_indirect || is_indirect;
            bool need_flush = B.active && (ind_mismatch || B.fs_state_hash != fhash || B.W != W || B.H != H ||
                              B.draws.size() >= max_k ||
                              (!will_be_ind && (B.accum_verts + total_verts > std::min(extra_v_base, 2800000u) ||
                                                B.accum_tris  + total_tris  > std::min(extra_t_base, 1200000u))));
            if (need_flush) {
                if (g_sm_diag_en) {
                    if (ind_mismatch) g_sm_prof.brk_ind.fetch_add(1, std::memory_order_relaxed);
                    else if (B.draws.size() >= max_k || (!will_be_ind && (B.accum_verts + total_verts > std::min(extra_v_base, 2800000u) || B.accum_tris + total_tris > std::min(extra_t_base, 1200000u))))
                        g_sm_prof.brk_cap.fetch_add(1, std::memory_order_relaxed);
                    else if ((B.fs_owner_pipe ? B.fs_owner_pipe->fs_comp_pipe : VK_NULL_HANDLE) != (eff_no_fs ? VK_NULL_HANDLE : pipe->fs_comp_pipe))
                        g_sm_prof.brk_fspipe.fetch_add(1, std::memory_order_relaxed);
                    else if (B.bin_ds != cur_bin_ds || B.fine_ds != cur_fine_ds || (!eff_no_fs ? (B.fs_ds != cur_fs_ds) : (B.dep_ds != cur_dep_ds)) || B.W != W || B.H != H)
                        g_sm_prof.brk_rtds.fetch_add(1, std::memory_order_relaxed);
                    else {
                        bool set_diff = false;
                        if (pipe->fs_comp_pipe) {
                            uint32_t nbl = pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask;
                            for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                                if (!(nbl & (1u << s))) continue;
                                if (((B.fs_app_set_mask & (1u << s)) != (scb->gfx_set_mask & (1u << s))) ||
                                    ((scb->gfx_set_mask & (1u << s)) && B.fs_app_sets[s] != scb->gfx_sets[s])) { set_diff = true; break; }
                            }
                        }
                        if (set_diff) g_sm_prof.brk_nonbl_set.fetch_add(1, std::memory_order_relaxed);
                        else if (pipe->fs_comp_pipe && pipe->fs_uses_push_constants && !pipe->fs_batched_push_ok &&
                                 (B.fs_push_size != scb->push_size || (scb->push_size > 0 && memcmp(B.fs_push_data, scb->push_data, scb->push_size) != 0)))
                            g_sm_prof.brk_push.fetch_add(1, std::memory_order_relaxed);
                        else g_sm_prof.brk_state.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                sm_flush_one_batch(scb, B);
            }
            Bptr = &B;
        }
        auto& B = *Bptr;
        if (!B.active) {
            B.active = true;
            B.slot_id = rslot;
            B.is_indirect = is_indirect;
            B.fs_has_discard = !eff_no_fs && pipe->fs_has_discard;
            B.is_blend_peel = batchable_blend;
            B.eff_dtest = eff_dtest;
            B.eff_stest = eff_stest;
            B.has_col_rt = any_col_rt;
            B.fs_owner_pipe = eff_no_fs ? nullptr : pipe;
            B.W = W; B.H = H; B.tx = tx; B.ty = ty;
            B.vert_stride_vec4 = pipe->vert_stride_vec4;
            B.fs_slot = slot;
            B.stn_front_cfg = stn_fc_packed;
            B.stn_back_cfg  = stn_bc_packed;
            B.stn_refs      = stn_rf_packed;
            B.stn_flags     = can_compact_stn ? 3u : (early_stn ? 1u : 0u);
            if (B.is_blend_peel) {
                uint32_t sp_bits = ((max_bpeels_cur & 7u) << 12u) | 32768u;
                B.fs_extra_cfg = write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, 0u, sp_bits, &B.fs_ubo_cpu);
            } else if (B.fs_has_discard) {
                static const uint32_t kDiscardPeelsColor = []() -> uint32_t {
                    const char* s = getenv("SMRAST_DISCARD_PEELS");
                    if (s && s[0]) { int v = atoi(s); if (v >= 1 && v <= 4) return (uint32_t)v; }
                    return 3u;
                }();
                const uint32_t kDP = any_col_rt ? kDiscardPeelsColor : std::min(kDiscardPeelsColor, 2u);
                const uint64_t vis_cap_px = (uint64_t)S.cur_w * (uint64_t)S.cur_h;
                if (kSinglePassPeelDraw && kDP <= 3u && ((uint64_t)kDP * (uint64_t)W * (uint64_t)H <= vis_cap_px)) {
                    B.fs_peel_slots[0] = slot;
                    B.fs_extra_cfg = write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, pers_fs ? (SM_DC_WS_FS_0 | (8u << 16u)) : 0u, (kDP & 7u) << 12u, &B.fs_ubo_cpu);
                } else {
                    B.fs_peel_slots[0] = slot;
                    for (uint32_t it = 1u; it < 4u; ++it)
                        B.fs_peel_slots[it] = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                    uint32_t num_tiles = tx * ty;
                    for (uint32_t it = 0u; it < 4u; ++it) {
                        uint32_t in_hdr  = (it == 0u) ? 8u : (SM_DC_PEEL_HDR_BASE + (it - 1u) * 4u);
                        uint32_t out_hdr = (it < 3u)  ? (SM_DC_PEEL_HDR_BASE + it * 4u) : 0u;
                        uint32_t out_b   = (it < 3u)  ? ((it + 1u) * num_tiles) : 0u;
                        uint32_t ws      = pers_fs ? ((SM_DC_WS_PEEL_FS + it) | (in_hdr << 16u)) : 0u;
                        uint32_t ec = write_fs_ubo_to_slot(B.fs_peel_slots[it], it * num_tiles, out_b, out_hdr, false, ws, 0u, (it == 0u) ? &B.fs_ubo_cpu : nullptr);
                        if (it == 0u) B.fs_extra_cfg = ec;
                    }
                }
            } else {
                B.fs_extra_cfg = write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, pers_fs ? (SM_DC_WS_FS_0 | (8u << 16u)) : 0u, 0u, &B.fs_ubo_cpu);
            }
            B.fine_rflags = rflags;
            B.fine_rflags2 = fine_rflags2;
            B.min_db = eff_min_db; B.max_db = eff_max_db;
            B.extra_v_base = extra_v_base;
            B.extra_t_base = extra_t_base;
            B.eff_dwrite = eff_dwrite;
            B.can_use_hiz = can_use_hiz;
            B.dep_img = dep_img;
            B.bin_ds = cur_bin_ds; B.fine_ds = cur_fine_ds; B.fs_ds = cur_fs_ds;
            B.dep_ds = cur_dep_ds; B.hiz_ds = cur_hiz_ds;
            B.fs_app_set_mask = scb->gfx_set_mask;
            for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                B.fs_app_sets[s] = scb->gfx_sets[s];
                B.fs_app_dyn_cnt[s] = scb->gfx_dyn_counts[s];
                for (uint32_t k = 0; k < scb->gfx_dyn_counts[s] && k < 8u; ++k) B.fs_app_dyn_off[s][k] = scb->gfx_dyn_offs[s][k];
            }
            B.fs_push_size = std::min<uint32_t>(scb->push_size, 256u);
            if (B.fs_push_size > 0) memcpy(B.fs_push_data, scb->push_data, B.fs_push_size);
            B.fs_state_hash = fhash;
            B.accum_verts = 0; B.accum_tris = 0;
            B.draws.clear();
            if (B.draws.capacity() < 256u) B.draws.reserve(256u);
        }
        if (is_indirect && !B.is_indirect) B.is_indirect = true;
        uint32_t cv_base = B.is_indirect ? 0u : B.accum_verts;
        uint32_t ts_base = B.is_indirect ? 0u : B.accum_tris;
        if (cv_base != 0u) vs_ubo->clip_vert_base = cv_base;
        B.draws.emplace_back();
        SmBatchedDraw& bd = B.draws.back();
        bd.is_indirect = is_indirect;
        bd.ind_prep_ds = is_indirect ? cur_ind_ds : VK_NULL_HANDLE;
        bd.ind_buf_bda = (is_indirect && indirect_buf) ? indirect_buf->bda_addr : 0ULL;
        bd.cnt_buf_bda = (is_indirect && count_buf)    ? count_buf->bda_addr    : 0ULL;
        bd.ind_w_off   = is_indirect ? (uint32_t)(indirect_offset >> 2) : 0xFFFFFFFFu;
        bd.count_w_off = is_indirect ? eff_count_w_off : 0xFFFFFFFFu;
        bd.draw_idx    = draw_idx;
        bd.indexed     = indexed ? 1u : 0u;
        bd.topo_code   = topo_code;
        bd.vs_slot = slot; bd.total_verts = total_verts; bd.total_tris = total_tris;
        bd.tris_per_inst = tris_per_inst; bd.verts_per_inst = verts_per_inst;
        bd.clip_vert_base = cv_base; bd.tri_setup_base = ts_base;
        bd.bin_rflags = rflags;
        bd.bin_rflags2 = rflags2;
        bd.min_db = eff_min_db; bd.max_db = eff_max_db;
        bd.clip_cull_slot = 0u;
        bd.vs_pipe = pipe->vs_comp_pipe;
        bd.vs_layout = pipe->vs_canon_layout ? pipe->vs_canon_layout : pipe->layout->sm_vs_layout;
        bd.sm_set_index = pipe->layout->sm_set_index; bd.vs_ds = cur_vs_ds;
        bd.app_set_mask = scb->gfx_set_mask;
        for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
            bd.app_sets[s] = scb->gfx_sets[s];
            bd.app_dyn_cnt[s] = scb->gfx_dyn_counts[s];
            for (uint32_t k = 0; k < scb->gfx_dyn_counts[s] && k < 8u; ++k) bd.app_dyn_off[s][k] = scb->gfx_dyn_offs[s][k];
        }
        bd.push_size = std::min<uint32_t>(scb->push_size, 256u);
        if (bd.push_size > 0) memcpy(bd.push_data, scb->push_data, bd.push_size);
        bd.fs_dyn_ubo_byte_off = fs_dyn_ubo_byte_off;
        bd.vs_dyn_ubo_byte_off = vs_dyn_ubo_byte_off;
        bd.mat_entry           = cur_mat_entry;
        bd.has_mat_entry       = has_cur_mat_entry;
        bd.vs_owner_pipe       = pipe;
        bd.vs_pl = pipe->layout;
        bd.vp = vp; bd.sc_x0 = sc_x0; bd.sc_y0 = sc_y0; bd.sc_x1 = sc_x1; bd.sc_y1 = sc_y1;
        bd.dbias_const = eff_dbias_const; bd.dbias_slope = eff_dbias_slope;
        bd.dbias_clamp = eff_dbias_clamp; bd.line_width = eff_line_width;
        uint32_t idx_tc = indexed ? (scb->idx_type == VK_INDEX_TYPE_UINT16 ? 1u : (scb->idx_type == VK_INDEX_TYPE_UINT8_EXT ? 3u : 2u)) : 0u;
        uint32_t idx_esz = (idx_tc == 1u) ? 2u : ((idx_tc == 3u) ? 1u : 4u);
        bd.idx_bda          = (indexed && scb->idx_buf) ? scb->idx_buf->bda_addr : 0ULL;
        bd.idx_byte_off     = indexed ? (uint32_t)scb->idx_offset : 0u;
        bd.idx_first        = indexed ? first_vert_or_idx : 0u;
        bd.idx_max_elem     = (indexed && scb->idx_buf && scb->idx_buf->size > scb->idx_offset)
                              ? (uint32_t)std::min<uint64_t>((scb->idx_buf->size - scb->idx_offset) / idx_esz, 0xFFFFFFFFULL) : 0u;
        uint32_t ic_gen = 0u;
        if (indexed && scb->one_time_submit && scb->idx_buf &&
            scb->idx_buf->idx_cache_eligible.load(std::memory_order_acquire) && pipe->bda_write_mode == 0u) {
            ic_gen = scb->idx_buf->idx_cache_gen.load(std::memory_order_acquire);
            if (ic_gen != 0u && scb->idx_buf->app_bda_queried.load(std::memory_order_acquire)) {
                uint32_t be = dev->bda_write_epoch.load(std::memory_order_acquire);
                ic_gen = (ic_gen * 0x9E3779B1u) ^ (be * 0x85EBCA6Bu);
                if (ic_gen == 0u) ic_gen = 1u;
            }
        }
        bd.idx_cache_gen    = ic_gen;
        bd.idx_type_code    = (uint8_t)idx_tc;
        bd.idx_prim_restart = (indexed && eff_prim_restart);
        B.accum_verts += total_verts;
        B.accum_tris  += total_tris;
        return;
    }

    // --- PASS 0: Single-draw non-batched path (0 CmdUpdateBuffer on fused_quad / small_tri_coop / idx_scan!) ---
    static const bool kNoDirectDepth = (getenv("SMRAST_NO_DIRECT_DEPTH") != nullptr);
    const bool direct_depth_only = (!kNoDirectDepth && !ref_mode_forced && eff_no_fs &&
                                    (is_indirect || total_tris >= 64u) &&
                                    !occ_active && !eff_stest && !eff_db_en && eff_dwrite && dep_img != nullptr &&
                                    (!dep_img->linear_aliased || dep_img->row_stride_px == W) &&
                                    depth_ordered_op && !use_emit && !use_prim_bin && !do_xfb && !eff_rast_discard &&
                                    !fused_quad && !small_tri_coop && topo_code <= 2u &&
                                    (uint64_t)W * (uint64_t)H <= 16384ULL);
    if (direct_depth_only) rflags2 |= 16777216u;
    emit_compute_ready_barrier(scb); // flush any deferred compute/transfer hazard without duplicating draw-end barrier!
    SM_GRAPH("DRAW_SINGLE(cb=%p slot=%u %ux%u t=%u fq=%d p64=%d stn=%d dep=%p col0=%p)",
             (void*)scb, rslot, W, H, total_tris, vsfs_quad_fused ? 2 : (int)fused_quad,
             (int)use_painter64, (int)stencil_only_fine, (void*)dep_img, (void*)col_imgs[0]);
    SmXrayGpuScope _xg_drw(scb, is_indirect ? 1 : ((fused_quad || small_tri_coop) ? 2 : 0),
        "Draw(%ux%u v=%u i=%u t=%u fq=%d fqi=%d sc=%d ddo=%d stno=%d stnc=%d enf=%d fsd=%d wd=%d occ=%d bl=%d)",
        W, H, vert_or_idx_count, instance_count, total_tris,
        vsfs_quad_fused ? 2 : (int)fused_quad, (int)fused_quad_inline, (int)small_tri_coop,
        (int)direct_depth_only, (int)stencil_only_fine, (int)single_compact_stn,
        (int)eff_no_fs, (int)pipe->fs_has_discard, (int)pipe->fs_writes_depth, (int)occ_active, (int)any_blend);
    if (vsfs_quad_fused) {
        // v1.8 True 1-Dispatch Fused VS+FS Quad: 1 Dispatch, 0 Intermediate Barriers, 0 HBM3 ClipVert/TriSetup!
        uint32_t fs_dyn_off = slot * (uint32_t)sizeof(SmFsParamsUBO);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, vsfs_pipe);
        for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u; ++s) {
            if (scb->gfx_set_mask & (1u << s)) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                              s, 1, &scb->gfx_sets[s], scb->gfx_dyn_counts[s],
                                              scb->gfx_dyn_counts[s] ? scb->gfx_dyn_offs[s] : nullptr);
            } else if (scb->gfx_push_descs[s].active) {
                sm_replay_push_descs(dev, scb->real_cb, pipe->layout->sm_fs_layout, s, scb->gfx_push_descs[s]);
            }
        }
        if (scb->push_size > 0 && !pipe->layout->push_ranges.empty()) {
            for (const auto& pr : pipe->layout->push_ranges) {
                if (pr.offset < scb->push_size) {
                    uint32_t sz = std::min(pr.size, scb->push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(scb->real_cb, pipe->layout->sm_fs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, scb->push_data + pr.offset);
                }
            }
        }
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                      pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
        dev->fn.CmdDispatch(scb->real_cb, q_tnx, q_tny, 1);
        emit_draw_end_barrier(scb);
        scb->comp_state_dirty = true;
        sm_advance_rast_slot(scb);
        return;
    }
    if (blend_peel || stencil_only_fine || early_stn) rflags2 |= 4u; // disable CuRast bypass so ALL tris enter tile_bins (0 VisBuf leaks!)
    bool need_bpeel_rst = (blend_peel && !use_sp_bpeel) || single_compact_stn;
    const bool sp_bpeel_pers = use_sp_bpeel && ((pmask & 0x02u) != 0u) &&
                               S.direct_reset_ds != VK_NULL_HANDLE && !is_indirect && !use_emit;
    bool use_single_idx_reuse = sm_idx_reuse_enabled(dev, rslot) && indexed && !is_indirect &&
                                !use_emit && !use_prim_bin && !do_xfb && !fused_quad && !small_tri_coop &&
                                topo_code <= 2u && !(topo_code == 2u && eff_prim_restart) &&
                                total_tris >= 128u && verts_per_inst >= 12u &&
                                total_verts >= verts_per_inst && ((total_verts % verts_per_inst) == 0u) &&
                                scb->idx_buf != nullptr && scb->idx_buf->bda_addr != 0ULL;
    if (fused_quad) {
        rflags |= 131072u;
    } else if (small_tri_coop) {
        rflags |= 65536u;
    } else if (use_single_idx_reuse) {
        // v1.5 Fused GPU-Driven Indexed VS Vertex Reuse Scan + Single-Draw Reset (0 extra barriers!)
        uint32_t idx_tc = (scb->idx_type == VK_INDEX_TYPE_UINT16) ? 1u : (scb->idx_type == VK_INDEX_TYPE_UINT8_EXT ? 3u : 2u);
        uint32_t idx_esz = (idx_tc == 1u) ? 2u : ((idx_tc == 3u) ? 1u : 4u);
        uint32_t max_elem = (scb->idx_buf->size > scb->idx_offset)
                            ? (uint32_t)std::min<uint64_t>((scb->idx_buf->size - scb->idx_offset) / idx_esz, 0xFFFFFFFFULL) : 0u;
        uint32_t eff_inst = total_verts / verts_per_inst;
        uint32_t num_scan_wgs = std::clamp<uint32_t>((verts_per_inst + 1023u) / 1024u, 1u, sm_get_persistent_wgs(dev));
        uint32_t rfl = 4u | (need_bpeel_rst ? (1u | (pers_bpeel ? 2u : 0u)) : 0u) | ((small_pers_fine || sp_bpeel_pers) ? 2u : 0u);
        uint32_t tf  = (idx_tc & 3u) | (eff_prim_restart ? 4u : 0u) | (rfl << 8u);
        SmIdxScanPC spc = {
            0u,
            (uint32_t)(scb->idx_buf->bda_addr & 0xFFFFFFFFULL),
            (uint32_t)(scb->idx_buf->bda_addr >> 32),
            (uint32_t)scb->idx_offset,
            first_vert_or_idx,
            verts_per_inst,
            eff_inst,
            tf,
            slot,
            num_scan_wgs,
            cap_tiles,
            max_elem
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        dev->fn.CmdDispatch(scb->real_cb, num_scan_wgs, 1, 1);
        emit_bin_to_indirect_barrier(scb);
    } else if (S.direct_reset_ds && (!is_indirect || need_bpeel_rst || use_emit)) {
        // v1.4 Pure-Compute Inline Single-Draw Reset (0 vkCmdUpdateBuffer DMA handoffs!)
        uint32_t rfl = (need_bpeel_rst ? (1u | (pers_bpeel ? 2u : 0u)) : 0u) | ((small_pers_fine || sp_bpeel_pers) ? 2u : 0u);
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
            0u, 0u, cap_tiles, rfl, 0u, 0u, 0u, 0xFFFFFFFFu, 0u, 0xFFFFFFF9u, 0u
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        emit_pure_compute_barrier(scb);
    } else {
        if (need_bpeel_rst) {
            static const uint32_t kZeroPeelHdrs[20] = {
                0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u
            };
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u, 80u, kZeroPeelHdrs);
            if (pers_bpeel) {
                static const uint32_t kZeroWs[32] = {0u};
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, kZeroWs);
            }
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
        }
        if (use_emit) {
            static const uint32_t kZeroMeta[2] = {0u, 0u};
            static const uint32_t kZeroActAndGs[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActAndGs);
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
        } else if (!is_indirect) {
            static const uint32_t kZeroMeta[2] = {0u, 0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
            if (!direct_2d) {
                static const uint32_t kZeroActiveDisp[4] = {0u, 1u, 1u, 0u};
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 16, kZeroActiveDisp);
            }
            sm_cb_mark_xfer(scb);
        }
    }

    if (is_indirect) {
        if (cond_real_buf != VK_NULL_HANDLE) emit_compute_barrier(scb);
        uint32_t eff_ind_topo = topo_code | ((topo_code == 10u ? std::max(1u, pipe->patch_control_points) : 0u) << 8u);
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
            (uint32_t)(indirect_offset >> 2),
            (uint32_t)((slot * sizeof(SmVsParamsUBO)) >> 2),
            cap_tiles, indexed ? 1u : 0u, eff_ind_topo, extra_v_base, extra_t_base,
            eff_count_w_off, draw_idx, 0xFFFFFFFFu, eff_cond_w_off
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &cur_ind_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    auto bind_app_sets_and_push = [&](VkPipelineLayout pl_layout) {
        for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16; ++s) {
            if (scb->gfx_set_mask & (1u << s)) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout,
                                              s, 1, &scb->gfx_sets[s], scb->gfx_dyn_counts[s],
                                              scb->gfx_dyn_counts[s] ? scb->gfx_dyn_offs[s] : nullptr);
            } else if (scb->gfx_push_descs[s].active) {
                sm_replay_push_descs(dev, scb->real_cb, pl_layout, s, scb->gfx_push_descs[s]);
            }
        }
        if (scb->push_size > 0 && !pipe->layout->push_ranges.empty()) {
            for (const auto& pr : pipe->layout->push_ranges) {
                if (pr.offset < scb->push_size) {
                    uint32_t sz = std::min(pr.size, scb->push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(scb->real_cb, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, scb->push_data + pr.offset);
                }
            }
        }
    };

    // --- PASS 1: Lowered Vertex Compute Shader on H20 78 SMs! ---
    uint32_t vs_dyn_off = slot * (uint32_t)sizeof(SmVsParamsUBO);
    uint32_t gs_dyn_off = slot * (uint32_t)sizeof(SmGsParamsUBO);
    uint32_t fs_dyn_off = slot * (uint32_t)sizeof(SmFsParamsUBO);
    VkPipelineLayout use_single_vs_pl = pipe->vs_canon_layout ? pipe->vs_canon_layout : pipe->layout->sm_vs_layout;
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, vs_quad_fused ? vs_qf_pipe : pipe->vs_comp_pipe);
    for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u; ++s) {
        if ((pipe->vs_used_set_mask & (1u << s)) == 0u) continue;
        if (scb->gfx_set_mask & (1u << s)) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_single_vs_pl,
                                          s, 1, &scb->gfx_sets[s], scb->gfx_dyn_counts[s],
                                          scb->gfx_dyn_counts[s] ? scb->gfx_dyn_offs[s] : nullptr);
        } else if (scb->gfx_push_descs[s].active) {
            sm_replay_push_descs(dev, scb->real_cb, use_single_vs_pl, s, scb->gfx_push_descs[s]);
        }
    }
    if (pipe->vs_uses_push_constants && scb->push_size > 0 && !pipe->layout->push_ranges.empty()) {
        for (const auto& pr : pipe->layout->push_ranges) {
            if (pr.offset < scb->push_size) {
                uint32_t sz = std::min(pr.size, scb->push_size - pr.offset);
                if (sz > 0)
                    dev->fn.CmdPushConstants(scb->real_cb, use_single_vs_pl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, scb->push_data + pr.offset);
            }
        }
    }
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_single_vs_pl,
                                  pipe->layout->sm_set_index, 1, &cur_vs_ds, 1, &vs_dyn_off);
    if (pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && pipe->layout->sm_set_index < 15u) {
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_single_vs_pl,
                                      pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
    }
    {
        static const bool kXraySubS = (getenv("SMRAST_XRAY_SUB") != nullptr);
        SmXrayGpuScope _xg_vs((direct_2d || is_indirect || (kXraySubS && (W == 1280u && total_tris == 7200u))) ? scb : nullptr,
                              7, "  -> VS(v=%u inst=%u ind=%d)",
                              vert_or_idx_count, instance_count, (int)is_indirect);
        if (is_indirect)               dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 0);
        else if (use_single_idx_reuse) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_IDX_VS_IND * 4u);
        else                           dev->fn.CmdDispatch(scb->real_cb, (total_verts + 63) / 64, 1, 1);
    }
    if (fused_quad || small_tri_coop || is_indirect || use_single_idx_reuse || S.direct_reset_ds != VK_NULL_HANDLE)
        emit_pure_compute_barrier(scb);
    else {
        sm_cb_mark_comp(scb);
        emit_compute_barrier(scb);
    }

    // --- PASS 1.2 & 1.3: Compute-Emulated Tessellation Shaders (TCS + Fixed-Function GPU Patch Tessellator + TES) ---
    uint32_t tess_dyn_off = slot * (uint32_t)sizeof(SmTessParamsUBO);
    if (use_tess) {
        if (pipe->has_tcs && pipe->tcs_comp_pipe) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->tcs_comp_pipe);
            bind_app_sets_and_push(pipe->layout->sm_gs_layout);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                          pipe->layout->sm_set_index, 1, &cur_tess_ds, 1, &tess_dyn_off);
            if (is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16u * 4u);
            else             dev->fn.CmdDispatch(scb->real_cb, std::max(1u, total_tris), 1, 1);
            emit_pure_compute_barrier(scb);
        }
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->tes_comp_pipe);
        bind_app_sets_and_push(pipe->layout->sm_gs_layout);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                      pipe->layout->sm_set_index, 1, &cur_tess_ds, 1, &tess_dyn_off);
        if (is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 4u * 4u);
        else             dev->fn.CmdDispatch(scb->real_cb, (std::max(1u, total_tris) + 63u) / 64u, 1, 1);
        emit_pure_compute_barrier(scb);
    }

    // --- PASS 1.4: Tess -> GS Finalize (when BOTH Tessellation + Geometry Shaders are active!) ---
    if (use_tess_gs) {
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } tfpc = {
            0u, 0u, cap_tiles, tes_vpp, pipe->tes_out_topo, gs_extra_v_base, tes_max_out_prims,
            0xFFFFFFFFu, std::max(1u, pipe->gs_invocations), 0xFFFFFFFEu, 0xFFFFFFFFu
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &cur_gs_fin_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tfpc), &tfpc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        emit_bin_to_indirect_barrier(scb);
    }

    // --- PASS 1.5: Compute-Emulated Geometry Shader ---
    if (use_gs) {
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->gs_comp_pipe);
        bind_app_sets_and_push(pipe->layout->sm_gs_layout);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                      pipe->layout->sm_set_index, 1, &cur_gs_ds, 1, &gs_dyn_off);
        if (is_indirect || use_tess) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16);
        else                         dev->fn.CmdDispatch(scb->real_cb, (total_tris * pipe->gs_invocations + 63u) / 64u, 1, 1);
        emit_pure_compute_barrier(scb);
    }

    // --- PASS 1.6: GPU-Driven Tess/GS Finalize (ZERO CPU Readback!) ---
    if (use_emit) {
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } gfpc = {
            0u, 0u, cap_tiles, gs_verts_per_prim, bin_topo_code, use_gs_vbuf ? gs_extra_v_base : extra_v_base, gs_max_out_prims,
            0xFFFFFFFFu, 1u, 0xFFFFFFFEu, 0xFFFFFFFFu
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &cur_gs_fin_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gfpc), &gfpc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        emit_bin_to_indirect_barrier(scb);
    }

    // --- PASS 1.7: Compute-Emulated VK_EXT_transform_feedback (Stream Output) Capture! ---
    if (do_xfb) {
        uint32_t xslot = dev->rast.xfb_meta_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_AUX_SLOTS;
        auto* xm = reinterpret_cast<SmXfbDrawMeta*>((uint8_t*)dev->rast.xfb_meta_ptr + (size_t)xslot * sizeof(SmXfbDrawMeta));
        SmXfbDrawMeta tmp{};
        bool xfb_ind = (is_indirect || use_emit);
        uint32_t xfb_vpp = (bin_topo_code == 5u) ? 1u
                         : ((bin_topo_code == 3u || bin_topo_code == 4u || bin_topo_code == 6u || bin_topo_code == 7u) ? 2u : 3u);
        uint32_t xfb_out_verts = total_tris * xfb_vpp;
        tmp.vert_count      = xfb_ind ? 0xFFFFFFFFu : xfb_out_verts;
        tmp.vert_stride_v4  = pipe->vert_stride_vec4;
        tmp.attr_cnt        = std::min<uint32_t>((uint32_t)pipe->xfb_attrs.size(), 32u);
        tmp.verts_per_prim  = xfb_vpp;
        tmp.pad0            = (bin_topo_code & 0xFFu) | (pipe->last_provoking_vertex ? 256u : 0u);
        tmp.pad1            = (!xfb_ind && instance_count > 1u) ? ((tris_per_inst & 0xFFFFu) | ((verts_per_inst & 0xFFFFu) << 16u)) : 0u;
        for (uint32_t b = 0; b < 4u; ++b) {
            tmp.dst_byte_offs[b] = (uint32_t)scb->xfb_offs[b];
            tmp.dst_max_bytes[b] = scb->xfb_bufs[b] ? (uint32_t)std::min<VkDeviceSize>(scb->xfb_sizes[b], scb->xfb_bufs[b]->size - scb->xfb_offs[b]) : 0u;
            tmp.strides[b]       = scb->xfb_bufs[b] ? pipe->xfb_strides[b] : 0u;
        }
        tmp.meta_idx  = cap_tiles;
        tmp.query_idx = (scb->active_xfb_qp && scb->active_xfb_qp->occ_buf) ? scb->active_xfb_idx : 0xFFFFFFFFu;
        for (uint32_t a = 0; a < tmp.attr_cnt; ++a) {
            const auto& at = pipe->xfb_attrs[a];
            tmp.attrs[a][0] = at.src_vec4;
            tmp.attrs[a][1] = at.src_comp;
            tmp.attrs[a][2] = (at.dst_buf & 3u) | ((at.n_comps & 7u) << 8u);
            tmp.attrs[a][3] = at.dst_off;
        }
        memcpy(xm, &tmp, sizeof(SmXfbDrawMeta));

        VkDescriptorSet xds = VK_NULL_HANDLE;
        {
            std::lock_guard<std::mutex> lk(dev->mtx);
            xds = dev->rast.xfb_ds[dev->rast.xfb_ds_cursor % dev->rast.xfb_ds.size()];
            dev->rast.xfb_ds_cursor++;
            VkBuffer xbufs[9] = {
                active_vert_buf,
                scb->xfb_bufs[0] ? scb->xfb_bufs[0]->real_buf : dev->rast.dummy_buf,
                scb->xfb_bufs[1] ? scb->xfb_bufs[1]->real_buf : dev->rast.dummy_buf,
                scb->xfb_bufs[2] ? scb->xfb_bufs[2]->real_buf : dev->rast.dummy_buf,
                scb->xfb_bufs[3] ? scb->xfb_bufs[3]->real_buf : dev->rast.dummy_buf,
                dev->rast.xfb_meta_buf,
                dev->rast.xfb_state_buf,
                S.tile_count_buf,
                (scb->active_xfb_qp && scb->active_xfb_qp->occ_buf) ? scb->active_xfb_qp->occ_buf : dev->rast.dummy_buf
            };
            VkDescriptorBufferInfo bi[9];
            VkWriteDescriptorSet ws[9];
            for (uint32_t k = 0; k < 9u; ++k) {
                bi[k] = {xbufs[k], 0, (k == 5u) ? sizeof(SmXfbDrawMeta) : VK_WHOLE_SIZE};
                ws[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, xds, k, 0, 1,
                         (k == 5u) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                         nullptr, &bi[k]};
            }
            dev->fn.UpdateDescriptorSets(dev->real_dev, 9, ws, 0, nullptr);
        }
        uint32_t x_dyn_off = xslot * (uint32_t)sizeof(SmXfbDrawMeta);
        uint32_t phase0 = 0u, phase1 = 1u;
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.xfb_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.xfb_pl, 0, 1, &xds, 1, &x_dyn_off);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.xfb_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &phase0);
        if (xfb_ind) dev->fn.CmdDispatch(scb->real_cb, 1024u, 1, 1);
        else         dev->fn.CmdDispatch(scb->real_cb, (xfb_out_verts + 63u) / 64u, 1, 1);
        emit_pure_compute_barrier(scb);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.xfb_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &phase1);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        sm_cb_mark_comp(scb);
        emit_compute_barrier(scb);
        if (eff_rast_discard) {
            scb->comp_state_dirty = true;
            return;
        }
    }

    // --- PASS 2+3 (+4+5 if depth-only): Hopper Single-Launch Co-Resident Persistent Uber-Kernel ---
    // Collapses Bin -> Barrier -> Fine (-> Barrier -> DepthOnly -> Barrier -> HiZ) into ONE inline PTX launch!
    bool hopper_uber_done = false;
    bool hopper_uber_dep_hiz_done = false;
    bool painter64_bin_ok = false;
    static const bool kEnableHopperUber = (getenv("SMRAST_HOPPER_UBER") != nullptr && strcmp(getenv("SMRAST_HOPPER_UBER"), "1") == 0);
    if (kEnableHopperUber && !use_painter64 && !fused_quad_inline && !fused_quad && !small_tri_coop && !use_prim_bin &&
        !is_indirect && !use_emit && !use_single_idx_reuse && !blend_peel && !stipple_peel && !use_gs_vbuf &&
        !direct_depth_only && !stencil_only_fine && !early_stn &&
        !occ_active && (rflags2 & (131072u | 262144u)) == 0u && total_tris > 0u) {
        bool u_has_fs = (!eff_no_fs && pipe->fs_comp_pipe != VK_NULL_HANDLE);
        uint32_t u_dop = (rflags >> 4u) & 7u;
        bool u_can_fuse_dep = (!u_has_fs && eff_dwrite && dep_img != nullptr &&
                               (rflags & 8u) != 0u && (u_dop == 1u || u_dop == 3u || u_dop == 4u || u_dop == 6u));
        uint32_t u_fuse_bits = u_can_fuse_dep ? (2048u | (can_use_hiz ? 4096u : 0u)) : 0u;
        uint64_t u_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t u_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        if (sm_hopper_try_uber_bin_fine_hiz(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, u_dep_bda, S.active_tiles_bda,
                u_hiz_bda, S.ind_disp_bda, total_tris, pipe->vert_stride_vec4,
                W, H, tx, ty, SM_MAX_TRIS_PER_TILE, rflags, rflags, fine_rflags2 | u_fuse_bits,
                vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth,
                sc_x0, sc_y0, sc_x1, sc_y1, tris_per_inst, verts_per_inst,
                eff_min_db, eff_max_db, cap_tiles, S.sync_bda)) {
            hopper_uber_done = true;
            hopper_uber_dep_hiz_done = u_can_fuse_dep;
            if (u_has_fs || !u_can_fuse_dep) emit_bin_to_indirect_barrier(scb);
            else if (can_use_hiz && dep_img) dep_img->hiz_has_occluders = true;
        }
    }

    // v1.7 Hopper Zero-Bin Single-Launch Small-Tri Stencil-Only Fast-Path (<= 12 tris: skips Bin + Bin->Fine barrier!)
    if (stencil_only_fine && small_tri_coop && !is_indirect && !use_emit && instance_count == 1u &&
        total_tris > 0u && total_tris <= 12u && topo_code <= 2u && !(topo_code == 2u && eff_prim_restart) &&
        !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist && !eff_dbias_en && !use_gs_vbuf &&
        dep_img != nullptr && dep_img->stencil_bda != 0ULL) {
        uint32_t stn_rflags = rflags | ((eff_dtest && dep_img != nullptr) ? 8u : 0u);
        uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        if (sm_hopper_try_small_stencil_only(
                scb, S.clip_vert_bda, s_dep_bda, dep_img->stencil_bda,
                total_tris, pipe->vert_stride_vec4, W, H, tx, ty,
                stn_rflags, rflags2,
                vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth,
                sc_x0, sc_y0, sc_x1, sc_y1, eff_min_db, eff_max_db,
                stn_fc_packed, stn_bc_packed, stn_rf_packed, stn_ow_last ? 4u : 0u)) {
            emit_draw_end_barrier(scb);
            scb->comp_state_dirty = true;
            sm_advance_rast_slot(scb);
            return;
        }
    }

    // --- PASS 2: CUDARaster Binning + Fused Quad + Coop Small-Tri + Hi-Z + CuRast + Clip/Cull + Wireframe/Points ---
    if (!fused_quad_inline && !vs_quad_fused && !hopper_uber_done) {
        bool bin_is_ind = is_indirect || use_emit;
        uint32_t single_bin_f2 = rflags2 | (use_single_idx_reuse ? 4194304u : 0u) |
                                 ((fused_quad && pipe->fs_uses_flat_or_primid) ? 8388608u : 0u);
        SmBinPC bpc = { bin_is_ind ? 0xFFFFFFFFu : total_tris, pipe->vert_stride_vec4, W, H, tx, ty, SM_MAX_TRIS_PER_TILE, rflags,
                        vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth, sc_x0, sc_y0, sc_x1, sc_y1,
                        tris_per_inst, verts_per_inst, use_gs_vbuf ? gs_extra_v_base : extra_v_base, extra_t_base,
                        eff_dbias_const, eff_dbias_slope, eff_dbias_clamp, eff_line_width, 0u, 0u,
                        single_bin_f2, eff_min_db, eff_max_db, cap_tiles };

        {
            static const bool kXraySubS = (getenv("SMRAST_XRAY_SUB") != nullptr);
            SmXrayGpuScope _xg_bin((direct_2d || is_indirect || (kXraySubS && ((W == 64u && H == 64u && total_tris >= 1000u) || (W == 1280u && total_tris == 7200u)))) ? scb : nullptr, 7, "  -> Bin(tris=%u ind=%d d2d=%d)", total_tris, (int)bin_is_ind, (int)direct_2d);
            uint64_t sb_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
            uint64_t sb_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
            uint32_t sb_ctas = bin_is_ind
                ? std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 6u), 468u)
                : std::max<uint32_t>(1u, (total_tris + 127u) / 128u);
            bool s_hopper_bin_ok = false;
            if (use_painter64 && !bin_is_ind && !use_prim_bin && !fused_quad && !small_tri_coop && !direct_depth_only && !use_gs_vbuf) {
                painter64_bin_ok = sm_hopper_try_painter64_bin(
                    scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                    S.tile_bins_bda, S.ind_disp_bda,
                    total_tris, pipe->vert_stride_vec4, W, H, rflags, single_bin_f2,
                    vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth,
                    sc_x0, sc_y0, sc_x1, sc_y1, tris_per_inst, verts_per_inst,
                    extra_v_base, extra_t_base, eff_dbias_const, eff_dbias_slope, eff_dbias_clamp, cap_tiles);
                s_hopper_bin_ok = painter64_bin_ok;
            }
            if (!s_hopper_bin_ok && !use_prim_bin && !fused_quad && !small_tri_coop && !direct_depth_only && !use_gs_vbuf) {
                s_hopper_bin_ok = sm_hopper_try_dpx_bin(
                    scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                    S.tile_bins_bda, S.vis_bda, sb_dep_bda, S.active_tiles_bda,
                    S.ind_disp_bda, sb_hiz_bda, dev->rast.mega_meta_bda, 0ULL,
                    bin_is_ind ? 0xFFFFFFFFu : total_tris, pipe->vert_stride_vec4, W, H, tx, ty, SM_MAX_TRIS_PER_TILE,
                    rflags, single_bin_f2, vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth,
                    sc_x0, sc_y0, sc_x1, sc_y1, tris_per_inst, verts_per_inst, extra_v_base, extra_t_base,
                    eff_dbias_const, eff_dbias_slope, eff_dbias_clamp, eff_min_db, eff_max_db,
                    0u, 0u, cap_tiles, sb_ctas);
            }
            if (!s_hopper_bin_ok) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        use_prim_bin ? dev->rast.prim_bin_pipe : (use_single_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe));
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &cur_bin_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
                if (bin_is_ind) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16);
                else            dev->fn.CmdDispatch(scb->real_cb, (fused_quad || small_tri_coop) ? 1u : ((total_tris + 63) / 64), 1, 1);
            }
        }
        if (direct_depth_only) {
            dep_img->hiz_valid = false;
            emit_draw_end_barrier(scb);
            scb->comp_state_dirty = true;
            sm_advance_rast_slot(scb);
            return;
        }
        if (direct_2d || fused_quad) emit_pure_compute_barrier(scb);
        else                         emit_bin_to_indirect_barrier(scb);
    }

    // --- PASS 3 & 4: Fine Rasterizer + Inline Stencil-Only / Early-Stencil Compaction / Blend-Peeling / Null-FS / Depth-Only ---
    const uint32_t s_stn_fl = single_compact_stn ? 3u : (early_stn ? 1u : 0u);
    if (stencil_only_fine) {
        // v1.6 1-Pass Inline Stencil-Only Rasterization (ZERO vis_px, ZERO FS dispatch, ZERO Fine->FS barrier!)
        uint32_t s_fine_ws = small_pers_fine ? (4u | ((SM_DC_WS_FINE_0 - SM_DC_WS_BASE) << 3u)) : 0u;
        uint32_t stn_rflags = rflags | ((eff_dtest && dep_img != nullptr) ? 8u : 0u);
        SmFinePC fpc = { W, H, tx, SM_MAX_TRIS_PER_TILE, stn_rflags, ty,
                         6u, 0u, eff_min_db, eff_max_db, fine_rflags2 | s_fine_ws, cap_tiles,
                         stn_fc_packed, stn_bc_packed, stn_rf_packed, stn_ow_last ? 4u : 0u };
        uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t s_stn_bda = dep_img ? dep_img->stencil_bda : 0ULL;
        uint32_t s_tile_wgs = std::min<uint32_t>(sm_get_persistent_wgs(dev), std::max<uint32_t>(1u, tx * ty));
        if (!sm_hopper_try_fine_stencil(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                s_dep_bda, S.active_tiles_bda, S.ind_disp_bda, s_stn_bda,
                W, H, tx, ty, SM_MAX_TRIS_PER_TILE,
                fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles,
                fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, s_tile_wgs)) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            if (direct_2d) dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
            else           dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                                       small_pers_fine ? ((VkDeviceSize)SM_DC_PERS_TILE_IND * 4u) : 32u);
        }
        emit_draw_end_barrier(scb);
        scb->comp_state_dirty = true;
        sm_advance_rast_slot(scb);
        return;
    } else if (blend_peel) {
        const uint32_t max_bpeels = max_bpeels_cur;
        if (use_sp_bpeel) {
            static const bool kXraySubS = (getenv("SMRAST_XRAY_SUB") != nullptr);
            uint32_t s_bp_ws = sp_bpeel_pers ? (4u | ((SM_DC_WS_FINE_0 - SM_DC_WS_BASE) << 3u)) : 0u;
            SmFinePC fpc = { W, H, tx, SM_MAX_TRIS_PER_TILE, rflags, ty,
                             5u, 0u, eff_min_db, eff_max_db,
                             fine_rflags2 | 2u | s_bp_ws | ((max_bpeels & 7u) << 13u), cap_tiles,
                             stn_fc_packed, stn_bc_packed, stn_rf_packed, s_stn_fl };
            uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
            uint64_t s_stn_bda = dep_img ? dep_img->stencil_bda : 0ULL;
            uint32_t s_tile_wgs = std::min<uint32_t>(sm_get_persistent_wgs(dev), std::max<uint32_t>(1u, tx * ty));
            {
                SmXrayGpuScope _xg_bfn((kXraySubS && W == 1280u && total_tris == 7200u) ? scb : nullptr, 7, "  -> BPeelFine(k=%u)", max_bpeels);
                if (!sm_hopper_try_fine_bpeel(
                        scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                        S.vis_bda, s_dep_bda, S.active_tiles_bda, S.ind_disp_bda, s_stn_bda,
                        W, H, tx, ty, SM_MAX_TRIS_PER_TILE,
                        fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles,
                        fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, s_tile_wgs)) {
                    fpc.flags2 &= ~s_bp_ws;
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
                }
            }
            if (single_compact_stn) emit_bin_to_indirect_barrier(scb);
            else                    emit_pure_compute_barrier(scb);

            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->fs_comp_pipe);
            bind_app_sets_and_push(pipe->layout->sm_fs_layout);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                          pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
            if (pipe->fs_bindless_ok && dev->rast.bindless_ds) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                              pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
            {
                SmXrayGpuScope _xg_bfs((kXraySubS && W == 1280u && total_tris == 7200u) ? scb : nullptr, 7, "  -> BPeelFS(k=%u)", max_bpeels);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                            single_compact_stn ? ((VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u) : 32u);
            }
            emit_pure_compute_barrier(scb);
        } else {
            const uint32_t num_tiles = tx * ty;
            const uint32_t tile_wgs  = std::min<uint32_t>(sm_get_persistent_wgs(dev), std::max<uint32_t>(1u, num_tiles));
            const VkDeviceSize disp_offs[6] = {
                32u, (SM_DC_PEEL_HDR_BASE + 0u) * 4u, (SM_DC_PEEL_HDR_BASE + 4u) * 4u,
                (SM_DC_PEEL_HDR_BASE + 8u) * 4u, (SM_DC_PEEL_HDR_BASE + 12u) * 4u, (SM_DC_PEEL_HDR_BASE + 16u) * 4u
            };
            const uint32_t peel_hdrs[6] = {
                SM_DC_PEEL_HDR_BASE + 0u, SM_DC_PEEL_HDR_BASE + 4u, SM_DC_PEEL_HDR_BASE + 8u,
                SM_DC_PEEL_HDR_BASE + 12u, SM_DC_PEEL_HDR_BASE + 16u, 0u
            };
            for (uint32_t iter = 0u; iter < max_bpeels; ++iter) {
                uint32_t ws_f2 = pers_bpeel ? (4u | (((SM_DC_WS_PEEL_FINE + iter) - SM_DC_WS_BASE) << 3u) | (iter << 8u)) : 0u;
                uint32_t out_h = (iter + 1u < max_bpeels) ? peel_hdrs[iter] : 0u;
                SmFinePC fpc = { W, H, tx, SM_MAX_TRIS_PER_TILE, rflags, ty,
                                 (iter == 0u) ? 1u : 2u, iter * num_tiles, eff_min_db, eff_max_db,
                                 fine_rflags2 | 2u | ws_f2 | (out_h << 16u), cap_tiles };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                if (pers_bpeel) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
                else            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, disp_offs[iter]);
                if (pers_bpeel || iter + 1u == max_bpeels) emit_pure_compute_barrier(scb);
                else                                       emit_bin_to_indirect_barrier(scb);

                uint32_t bp_off = bp_fs_slots[iter] * (uint32_t)sizeof(SmFsParamsUBO);
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        pers_bpeel ? sm_get_fs_mode_pipe(dev, pipe, 1u) : pipe->fs_comp_pipe);
                bind_app_sets_and_push(pipe->layout->sm_fs_layout);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                              pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &bp_off);
                if (pipe->fs_bindless_ok && dev->rast.bindless_ds) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                                  pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                }
                if (pers_bpeel) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
                else            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, disp_offs[iter]);
                emit_pure_compute_barrier(scb);
            }
            // Mode 3 cleanup: clears tile_counts, active flags, AND vis_px on all active tiles -> guaranteed 0 VisBuf leaks!
            uint32_t clean_ws_f2 = pers_bpeel ? (4u | ((SM_DC_WS_PEEL_CLEAN - SM_DC_WS_BASE) << 3u)) : 0u;
            SmFinePC cpc = { W, H, tx, SM_MAX_TRIS_PER_TILE, rflags, ty, 3u, 0u, eff_min_db, eff_max_db, fine_rflags2 | clean_ws_f2, cap_tiles };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
            if (pers_bpeel) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
            else            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32);
            emit_pure_compute_barrier(scb);
        }
    } else if (stipple_peel) {
        SmFinePC fpc = { W, H, tx, SM_MAX_TRIS_PER_TILE, rflags, ty,
                         4u, 0u, eff_min_db, eff_max_db,
                         fine_rflags2 | (3u << 13u), cap_tiles };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
        emit_pure_compute_barrier(scb);

        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->fs_comp_pipe);
        bind_app_sets_and_push(pipe->layout->sm_fs_layout);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                      pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
        if (pipe->fs_bindless_ok && dev->rast.bindless_ds) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                          pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
        }
        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
        emit_pure_compute_barrier(scb);
    } else {
        if (!fused_quad && !hopper_uber_done) {
            uint32_t s_fine_ws = small_pers_fine ? (4u | ((SM_DC_WS_FINE_0 - SM_DC_WS_BASE) << 3u)) : 0u;
            SmFinePC fpc = { W, H, tx, SM_MAX_TRIS_PER_TILE, rflags, ty,
                             0u, 0u, eff_min_db, eff_max_db, fine_rflags2 | s_fine_ws, cap_tiles,
                             stn_fc_packed, stn_bc_packed, stn_rf_packed, s_stn_fl };
            uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
            uint64_t s_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
            uint32_t s_tile_wgs = std::min<uint32_t>(sm_get_persistent_wgs(dev), std::max<uint32_t>(1u, tx * ty));
            static const bool kXraySubS = (getenv("SMRAST_XRAY_SUB") != nullptr);
            SmXrayGpuScope _xg_fn((direct_2d || is_indirect || (kXraySubS && ((W == 64u && H == 64u && total_tris >= 1000u) || (W == 1280u && total_tris == 7200u)))) ? scb : nullptr, 7, "  -> Fine(%ux%u d2d=%d)", W, H, (int)direct_2d);
            bool s_painter_only = (((rflags & 8u) == 0u) || use_late_z || (((rflags >> 4u) & 7u) == 7u));
            bool s_hopper_fine_ok = false;
            uint64_t s_stn_bda = dep_img ? dep_img->stencil_bda : 0ULL;
            if (painter64_bin_ok) {
                s_hopper_fine_ok = sm_hopper_try_painter64_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, s_dep_bda, total_tris, W, H, tx, ty, fpc.flags,
                    eff_min_db, eff_max_db, cap_tiles);
            }
            if (!s_hopper_fine_ok && s_stn_fl == 0u && s_painter_only && tx * ty <= 64u) {
                s_hopper_fine_ok = sm_hopper_try_painter_subtile_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, s_dep_bda, W, H, tx, ty, SM_MAX_TRIS_PER_TILE,
                    fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles, S.sync_bda);
            }
            if (!s_hopper_fine_ok && s_stn_fl == 0u && !s_painter_only && (fpc.flags & 65536u) == 0u) {
                s_hopper_fine_ok = sm_hopper_try_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, s_dep_bda, S.active_tiles_bda, s_hiz_bda, S.ind_disp_bda,
                    W, H, tx, ty, SM_MAX_TRIS_PER_TILE,
                    fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles, s_tile_wgs);
            }
            if (!s_hopper_fine_ok) {
                s_hopper_fine_ok = sm_hopper_try_fine_v17(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, s_dep_bda, S.active_tiles_bda, s_hiz_bda, S.ind_disp_bda, s_stn_bda,
                    W, H, tx, ty, SM_MAX_TRIS_PER_TILE,
                    fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles,
                    fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, s_tile_wgs);
            }
            if (!s_hopper_fine_ok) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                if (direct_2d) dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
                else           dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                                           small_pers_fine ? ((VkDeviceSize)SM_DC_PERS_TILE_IND * 4u) : 32u);
            }
            if (single_compact_stn) emit_bin_to_indirect_barrier(scb);
            else                    emit_pure_compute_barrier(scb);
        }

        // --- PASS 4: Hybrid Active-Tile / Coherent-2D / SpecConst Dedicated Fused-Quad FS (SM_FS_MODE=2/3) ---
        if (!eff_no_fs && pipe->fs_comp_pipe) {
            VkPipeline fs_exec_pipe = fused_quad_inline
                ? sm_get_fs_mode_pipe(dev, pipe, 3u)
                : (fused_quad
                    ? sm_get_fs_mode_pipe(dev, pipe, 2u)
                    : (small_pers_fs ? sm_get_fs_mode_pipe(dev, pipe, 1u) : pipe->fs_comp_pipe));
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fs_exec_pipe);
            bind_app_sets_and_push(pipe->layout->sm_fs_layout);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                          pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
            if (pipe->fs_bindless_ok && dev->rast.bindless_ds) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                              pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
            {
                static const bool kXraySubS = (getenv("SMRAST_XRAY_SUB") != nullptr);
                SmXrayGpuScope _xg_fs((direct_2d || is_indirect || (kXraySubS && ((W == 64u && H == 64u && total_tris >= 1000u) || (W == 1280u && total_tris == 7200u)))) ? scb : nullptr,
                                      7, "  -> FS(%ux%u d2d=%d)", W, H, (int)direct_2d);
                if (fused_quad_inline)          dev->fn.CmdDispatch(scb->real_cb, q_tnx, q_tny, 1);
                else if (direct_2d || fused_quad) dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
                else                              dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                                                              single_compact_stn ? ((VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u)
                                                                                                 : (small_pers_fs ? ((VkDeviceSize)SM_DC_PERS_TILE_IND * 4u) : 32u));
            }
            bool do_hiz_upd = eff_dwrite && can_use_hiz && !(pipe->fs_has_discard_or_depth && depth_ordered_op);
            if (do_hiz_upd) emit_pure_compute_barrier(scb);
        } else if (occ_active && dev->rast.null_fs_occ_pipe) {
            // Null-FS Occlusion Query draw: count passing samples into sm_occ_counts AND clear vis_px (0 VisBuf leaks!)
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.null_fs_occ_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.null_fs_occ_pl,
                                          0, 1, &cur_fs_ds, 1, &fs_dyn_off);
            if (direct_2d) dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
            else           dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32);
            if (eff_dwrite && can_use_hiz) emit_pure_compute_barrier(scb);
        } else if (!hopper_uber_dep_hiz_done) {
            struct { uint32_t w, h, dwrite, tx, ty, ws_cursor; } dpc = {
                W, H, (eff_dwrite && dep_img != nullptr) ? 1u : 0u, tx | (direct_2d ? 0x80000000u : 0u), ty, 0u
            };
            uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
            if (!sm_hopper_try_depth_only(scb, S.tri_setup_bda, S.vis_bda, s_dep_bda,
                                          S.active_tiles_bda, S.ind_disp_bda,
                                          dpc.w, dpc.h, dpc.dwrite, tx, ty, direct_2d, 0u, 0u)) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pl, 0, 1, &cur_dep_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.depth_only_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                if (direct_2d) dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
                else           dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32);
            }
            if (eff_dwrite && can_use_hiz) emit_pure_compute_barrier(scb);
        }
    }

    // --- PASS 5: Incremental Coarse Hi-Z Refresh ---
    if (!hopper_uber_dep_hiz_done && eff_dwrite && can_use_hiz && !(!eff_no_fs && pipe->fs_comp_pipe && pipe->fs_has_discard_or_depth && depth_ordered_op)) {
        struct { uint32_t w, h, tx, d2d, ty, ws_cursor; } hpc = { W, H, tx, direct_2d ? 1u : 0u, ty, 0u };
        uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t s_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        if (!sm_hopper_try_hiz_update(scb, S.active_tiles_bda, s_dep_bda, s_hiz_bda,
                                      S.ind_disp_bda, S.vis_bda,
                                      hpc.w, hpc.h, hpc.tx, hpc.ty, hpc.d2d, 0u, 0u)) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pl, 0, 1, &cur_hiz_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.hiz_update_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
            if (direct_2d) dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
            else           dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32);
        }
        dep_img->hiz_has_occluders = true;
    }
    emit_draw_end_barrier(scb);
    scb->comp_state_dirty = true;
    sm_advance_rast_slot(scb);
}

static void sm_execute_draw_compute(SmCommandBuffer* scb, uint32_t vert_or_idx_count, uint32_t instance_count,
                                    uint32_t first_vert_or_idx, int32_t vertex_offset, uint32_t first_instance, bool indexed) {
    sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance, indexed, nullptr, 0);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirect(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_IND; c.h[0] = (uint64_t)(uintptr_t)buf; c.off[0] = offset; c.u[0] = drawCount; c.u[1] = stride;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* sb = from_h<SmBuffer>(buf);
    uint32_t st = stride ? stride : sizeof(VkDrawIndirectCommand);
    for (uint32_t i = 0; i < drawCount; ++i)
        sm_execute_draw_core(scb, 0, 1, 0, 0, 0, false, sb, offset + (VkDeviceSize)i * st, nullptr, 0, i);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX_IND; c.h[0] = (uint64_t)(uintptr_t)buf; c.off[0] = offset; c.u[0] = drawCount; c.u[1] = stride;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* sb = from_h<SmBuffer>(buf);
    uint32_t st = stride ? stride : sizeof(VkDrawIndexedIndirectCommand);
    for (uint32_t i = 0; i < drawCount; ++i)
        sm_execute_draw_core(scb, 0, 1, 0, 0, 0, true, sb, offset + (VkDeviceSize)i * st, nullptr, 0, i);
}

static VKAPI_ATTR void VKAPI_CALL sm_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_PIPE; c.u[0] = (uint32_t)bp; c.h[0] = (uint64_t)(uintptr_t)p;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* sp = from_h<SmPipeline>(p);
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        scb->cur_gfx_pipe = sp;
    } else {
        scb->cur_comp_pipe = sp;
        scb->dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, sp->real_compute_pipe);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBindDescriptorSets(
        VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout, uint32_t firstSet,
        uint32_t count, const VkDescriptorSet* sets, uint32_t dynCount, const uint32_t* dynOffs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_DS; c.u[0] = (uint32_t)bp; c.u[1] = firstSet; c.u[2] = count;
        c.h[0] = (uint64_t)(uintptr_t)layout;
        c.blob.resize(count * sizeof(VkDescriptorSet));
        if (count && sets) memcpy(c.blob.data(), sets, count * sizeof(VkDescriptorSet));
        if (dynCount && dynOffs) c.dyn_offs.assign(dynOffs, dynOffs + dynCount);
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* pl = from_h<SmPipelineLayout>(layout);
    auto record_sets = [&](VkDescriptorSet dst_sets[16], uint32_t& dst_mask, uint32_t dst_dyn_counts[16],
                           uint32_t dst_dyn_offs[16][SmCommandBuffer::MAX_DYN_OFFS_PER_SET]) {
        uint32_t dyn_cursor = 0;
        for (uint32_t i = 0; i < count && (firstSet + i) < 16; ++i) {
            uint32_t s = firstSet + i;
            dst_sets[s] = sets[i];
            if (sets[i] != VK_NULL_HANDLE) dst_mask |= (1u << s);
            else dst_mask &= ~(1u << s);
            dst_dyn_counts[s] = 0;
            if (dynCount > 0 && dynOffs && pl && s < pl->app_dsls.size()) {
                uint32_t need = 0;
                {
                    std::lock_guard<std::mutex> lk(scb->dev->mtx);
                    auto it = scb->dev->dsl_dyn_counts.find(pl->app_dsls[s]);
                    if (it != scb->dev->dsl_dyn_counts.end()) need = it->second;
                }
                if (count == 1 && need == 0) need = dynCount;
                uint32_t take = std::min(need, std::min(SmCommandBuffer::MAX_DYN_OFFS_PER_SET,
                                                        (dyn_cursor < dynCount) ? (dynCount - dyn_cursor) : 0u));
                dst_dyn_counts[s] = take;
                for (uint32_t j = 0; j < take; ++j) dst_dyn_offs[s][j] = dynOffs[dyn_cursor + j];
                dyn_cursor += take;
            }
        }
    };
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        SM_TRACE("BindDescSets(GFX first=%u n=%u dyn=%u)", firstSet, count, dynCount);
        record_sets(scb->gfx_sets, scb->gfx_set_mask, scb->gfx_dyn_counts, scb->gfx_dyn_offs);
        for (uint32_t i = 0; i < count && (firstSet + i) < 16; ++i) {
            uint32_t s = firstSet + i;
            scb->gfx_push_descs[s].active = false;
            scb->gfx_push_descs[s].writes.clear(); scb->gfx_push_descs[s].bufs.clear();
            scb->gfx_push_descs[s].imgs.clear();   scb->gfx_push_descs[s].bvs.clear();
            scb->gfx_push_descs[s].recs.clear();
        }
    } else {
        record_sets(scb->comp_sets, scb->comp_set_mask, scb->comp_dyn_counts, scb->comp_dyn_offs);
        for (uint32_t i = 0; i < count && (firstSet + i) < 16; ++i) {
            uint32_t s = firstSet + i;
            scb->comp_push_descs[s].active = false;
            scb->comp_push_descs[s].writes.clear(); scb->comp_push_descs[s].bufs.clear();
            scb->comp_push_descs[s].imgs.clear();   scb->comp_push_descs[s].bvs.clear();
            scb->comp_push_descs[s].recs.clear();
        }
        scb->dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
            pl->real_layout, firstSet, count, sets, dynCount, dynOffs);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSetKHR(
        VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout, uint32_t set,
        uint32_t writeCount, const VkWriteDescriptorSet* pWrites) {
    if (!pWrites || writeCount == 0 || set >= 16) return;
    SM_TRACE("PushDescSet(bp=%d set=%u n=%u b0=%u type0=%d)", (int)bp, set, writeCount, pWrites[0].dstBinding, (int)pWrites[0].descriptorType);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* pl = from_h<SmPipelineLayout>(layout);
    SmPushDescSet& dst = (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) ? scb->gfx_push_descs[set] : scb->comp_push_descs[set];
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) scb->gfx_set_mask &= ~(1u << set);
    else scb->comp_set_mask &= ~(1u << set);
    if (dst.layout != layout) {
        dst.writes.clear(); dst.bufs.clear(); dst.imgs.clear(); dst.bvs.clear(); dst.recs.clear();
        dst.layout = layout;
    }
    dst.active = true;

    std::vector<VkWriteDescriptorSet> batch_w;
    std::vector<std::vector<VkDescriptorBufferInfo>> batch_b(writeCount);
    std::vector<std::vector<VkDescriptorImageInfo>>  batch_i(writeCount);
    std::vector<std::vector<VkBufferView>>           batch_v(writeCount);
    batch_w.reserve(writeCount);

    for (uint32_t i = 0; i < writeCount; ++i) {
        VkWriteDescriptorSet w = pWrites[i];
        w.dstSet = VK_NULL_HANDLE;
        bool was_input_att = (w.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        if (was_input_att) w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        VkDescriptorType dt = w.descriptorType;
        bool is_buf = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                       dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
        bool is_img = (dt == VK_DESCRIPTOR_TYPE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                       dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                       dt == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        bool is_bv  = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
        if (is_buf && w.pBufferInfo && w.descriptorCount > 0) {
            batch_b[i].assign(w.pBufferInfo, w.pBufferInfo + w.descriptorCount);
            uint64_t bda0 = 0;
            VkDeviceSize bsz0 = 0;
            for (size_t k = 0; k < batch_b[i].size(); ++k) {
                auto& bi = batch_b[i][k];
                if (bi.buffer) {
                    auto* sb = from_h<SmBuffer>(bi.buffer);
                    if (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
                        sm_disable_idx_cache(sb, "push_ssbo", bi.offset, bi.range);
                    }
                    if (k == 0) { bda0 = sb->bda_addr; bsz0 = sb->size; }
                    bi.buffer = sb->real_buf;
                } else { bi.buffer = VK_NULL_HANDLE; bi.offset = 0; bi.range = VK_WHOLE_SIZE; }
            }
            SM_TRACE("  PushDescBuf[%u] bind=%u buf=%p off=%llu range=%llu", i, w.dstBinding, (void*)batch_b[i][0].buffer, (unsigned long long)batch_b[i][0].offset, (unsigned long long)batch_b[i][0].range);
            w.pBufferInfo = batch_b[i].data(); w.pImageInfo = nullptr; w.pTexelBufferView = nullptr;
            SmDsResourceRec rec{};
            rec.type = dt; rec.real_buf = batch_b[i][0].buffer; rec.bda_addr = bda0;
            rec.base_off = batch_b[i][0].offset; rec.range = batch_b[i][0].range; rec.buf_size = bsz0;
            batch_w.push_back(w);
            int found = -1;
            for (size_t k = 0; k < dst.writes.size(); ++k) {
                if (dst.writes[k].dstBinding == w.dstBinding && dst.writes[k].dstArrayElement == w.dstArrayElement &&
                    dst.writes[k].descriptorCount == w.descriptorCount) { found = (int)k; break; }
            }
            if (found >= 0) { dst.writes[found] = w; dst.bufs[found] = batch_b[i]; dst.imgs[found] = batch_i[i]; dst.bvs[found] = batch_v[i]; dst.recs[found] = rec; }
            else { dst.writes.push_back(w); dst.bufs.push_back(batch_b[i]); dst.imgs.push_back(batch_i[i]); dst.bvs.push_back(batch_v[i]); dst.recs.push_back(rec); }
            continue;
        } else if (is_img && w.pImageInfo && w.descriptorCount > 0) {
            batch_i[i].assign(w.pImageInfo, w.pImageInfo + w.descriptorCount);
            bool is_2d_view0 = true;
            bool is_3d_view0 = false;
            bool is_cube_view0 = false;
            bool is_cubearr_view0 = false;
            for (size_t idx_ii = 0; idx_ii < batch_i[i].size(); ++idx_ii) {
                auto& ii = batch_i[i][idx_ii];
                if (dt != VK_DESCRIPTOR_TYPE_SAMPLER) {
                    bool is_lin = false;
                    if (ii.imageView) {
                        auto* iv = from_h<SmImageView>(ii.imageView);
                        if (idx_ii == 0) {
                            is_2d_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D);
                            is_3d_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_3D);
                            is_cube_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE);
                            is_cubearr_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
                        }
                        if (iv->image) { iv->image->ever_bound_in_ds = true; is_lin = iv->image->linear_aliased; }
                        ii.imageView = iv->real_view;
                    }
                    ii.imageLayout = (is_lin || was_input_att) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(ii.imageLayout);
                }
            }
            w.pImageInfo = batch_i[i].data(); w.pBufferInfo = nullptr; w.pTexelBufferView = nullptr;
            SmDsResourceRec rec{};
            rec.type = dt; rec.real_view = batch_i[i][0].imageView; rec.real_samp = batch_i[i][0].sampler; rec.layout = batch_i[i][0].imageLayout;
            if (scb->dev->rast.has_bindless && w.dstArrayElement == 0u && w.descriptorCount == 1u) {
                if (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && is_2d_view0)
                    rec.bl_tex_idx = sm_bindless_reg_tex(scb->dev, rec.real_view, rec.real_samp, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2d_view0)
                    rec.bl_img_idx = sm_bindless_reg_img(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_3d_view0)
                    rec.bl_img3d_idx = sm_bindless_reg_img3d(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cube_view0)
                    rec.bl_cube_idx = sm_bindless_reg_cube(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cubearr_view0)
                    rec.bl_cubearr_idx = sm_bindless_reg_cubearr(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLER)
                    rec.bl_samp_idx = sm_bindless_reg_samp(scb->dev, rec.real_samp);
            }
            batch_w.push_back(w);
            int found = -1;
            for (size_t k = 0; k < dst.writes.size(); ++k) {
                if (dst.writes[k].dstBinding == w.dstBinding && dst.writes[k].dstArrayElement == w.dstArrayElement &&
                    dst.writes[k].descriptorCount == w.descriptorCount) { found = (int)k; break; }
            }
            if (found >= 0) { dst.writes[found] = w; dst.bufs[found] = batch_b[i]; dst.imgs[found] = batch_i[i]; dst.bvs[found] = batch_v[i]; dst.recs[found] = rec; }
            else { dst.writes.push_back(w); dst.bufs.push_back(batch_b[i]); dst.imgs.push_back(batch_i[i]); dst.bvs.push_back(batch_v[i]); dst.recs.push_back(rec); }
            continue;
        } else if (is_bv && w.pTexelBufferView && w.descriptorCount > 0) {
            batch_v[i].assign(w.pTexelBufferView, w.pTexelBufferView + w.descriptorCount);
            SmDsResourceRec bv_rec{};
            if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && scb->dev->rast.has_bindless_tbuf &&
                w.dstArrayElement == 0u && w.descriptorCount == 1u) {
                bv_rec.type = dt; bv_rec.real_bview = batch_v[i][0];
                if (bv_rec.real_bview != VK_NULL_HANDLE)
                    bv_rec.bl_tbuf_idx = sm_bindless_reg_tbuf(scb->dev, bv_rec.real_bview, bv_rec.bl_tbuf_kind);
            }
            if (dt == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
                for (VkBufferView bv : batch_v[i]) {
                    if (bv != VK_NULL_HANDLE) {
                        SmBuffer* sb = nullptr;
                        {
                            std::lock_guard<std::mutex> lk(scb->dev->mtx);
                            auto it = scb->dev->buf_view_map.find(bv);
                            if (it != scb->dev->buf_view_map.end()) sb = it->second;
                        }
                        if (sb) sm_disable_idx_cache(sb, "push_stex");
                    }
                }
            }
            w.pTexelBufferView = batch_v[i].data(); w.pBufferInfo = nullptr; w.pImageInfo = nullptr;
            batch_w.push_back(w);
            int found = -1;
            for (size_t k = 0; k < dst.writes.size(); ++k) {
                if (dst.writes[k].dstBinding == w.dstBinding && dst.writes[k].dstArrayElement == w.dstArrayElement &&
                    dst.writes[k].descriptorCount == w.descriptorCount) { found = (int)k; break; }
            }
            if (found >= 0) { dst.writes[found] = w; dst.bufs[found] = batch_b[i]; dst.imgs[found] = batch_i[i]; dst.bvs[found] = batch_v[i]; dst.recs[found] = bv_rec; }
            else { dst.writes.push_back(w); dst.bufs.push_back(batch_b[i]); dst.imgs.push_back(batch_i[i]); dst.bvs.push_back(batch_v[i]); dst.recs.push_back(bv_rec); }
            continue;
        }
        batch_w.push_back(w);

        // Update/replace matching (dstBinding, dstArrayElement, descriptorCount) entry in dst
        int found = -1;
        for (size_t k = 0; k < dst.writes.size(); ++k) {
            if (dst.writes[k].dstBinding == w.dstBinding && dst.writes[k].dstArrayElement == w.dstArrayElement &&
                dst.writes[k].descriptorCount == w.descriptorCount) { found = (int)k; break; }
        }
        if (found >= 0) {
            dst.writes[found] = w;
            dst.bufs[found] = batch_b[i]; dst.imgs[found] = batch_i[i]; dst.bvs[found] = batch_v[i]; dst.recs[found] = SmDsResourceRec{};
        } else {
            dst.writes.push_back(w);
            dst.bufs.push_back(batch_b[i]); dst.imgs.push_back(batch_i[i]); dst.bvs.push_back(batch_v[i]); dst.recs.push_back(SmDsResourceRec{});
        }
    }
    if (bp == VK_PIPELINE_BIND_POINT_COMPUTE && scb->dev->fn.CmdPushDescriptorSetKHR && pl && pl->real_layout) {
        scb->dev->fn.CmdPushDescriptorSetKHR(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl->real_layout, set,
                                             (uint32_t)batch_w.size(), batch_w.data());
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSetWithTemplateKHR(
        VkCommandBuffer cb, VkDescriptorUpdateTemplate tmpl, VkPipelineLayout layout, uint32_t set, const void* data) {
    if (!tmpl || !data) return;
    auto* t = from_h<SmDescriptorUpdateTemplate>(tmpl);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(data);
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<std::vector<VkDescriptorBufferInfo>> bufs(t->entries.size());
    std::vector<std::vector<VkDescriptorImageInfo>>  imgs(t->entries.size());
    std::vector<std::vector<VkBufferView>>           bvs(t->entries.size());
    writes.reserve(t->entries.size());
    for (size_t i = 0; i < t->entries.size(); ++i) {
        const auto& e = t->entries[i];
        if (e.descriptorCount == 0) continue;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = e.dstBinding; w.dstArrayElement = e.dstArrayElement;
        w.descriptorCount = e.descriptorCount; w.descriptorType = e.descriptorType;
        switch (e.descriptorType) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
                bufs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k)
                    bufs[i][k] = *reinterpret_cast<const VkDescriptorBufferInfo*>(base + e.offset + k * e.stride);
                w.pBufferInfo = bufs[i].data(); writes.push_back(w); break;
            }
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
                imgs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k)
                    imgs[i][k] = *reinterpret_cast<const VkDescriptorImageInfo*>(base + e.offset + k * e.stride);
                w.pImageInfo = imgs[i].data(); writes.push_back(w); break;
            }
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
                bvs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k)
                    bvs[i][k] = *reinterpret_cast<const VkBufferView*>(base + e.offset + k * e.stride);
                w.pTexelBufferView = bvs[i].data(); writes.push_back(w); break;
            }
            default: break;
        }
    }
    if (!writes.empty()) sm_CmdPushDescriptorSetKHR(cb, t->bind_point, layout, set, (uint32_t)writes.size(), writes.data());
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdPushConstants(
        VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void* values) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::PUSH_CONST; c.h[0] = (uint64_t)(uintptr_t)layout;
        c.u[0] = stages; c.u[1] = offset; c.u[2] = size;
        if (size && values) { c.blob.resize(size); memcpy(c.blob.data(), values, size); }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    SM_TRACE("PushConst(stages=0x%x off=%u sz=%u)", (unsigned)stages, offset, size);
    const VkShaderStageFlags kGfxStages = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_VERTEX_BIT |
        VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
        VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    if ((stages & kGfxStages) && offset + size <= sizeof(scb->push_data)) {
        memcpy(scb->push_data + offset, values, size);
        if (offset + size > scb->push_size) scb->push_size = offset + size;
    }
    if (stages & VK_SHADER_STAGE_COMPUTE_BIT) {
        if (offset + size <= sizeof(scb->comp_push_data)) {
            memcpy(scb->comp_push_data + offset, values, size);
            if (offset + size > scb->comp_push_size) scb->comp_push_size = offset + size;
        }
        scb->dev->fn.CmdPushConstants(scb->real_cb, from_h<SmPipelineLayout>(layout)->real_layout,
                                      VK_SHADER_STAGE_COMPUTE_BIT, offset, size, values);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBindDescriptorSets2KHR(VkCommandBuffer cb, const VkBindDescriptorSetsInfoKHR* info) {
    if (!info) return;
    if (info->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_VERTEX_BIT |
                            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                            VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)) {
        sm_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, info->layout, info->firstSet,
                                 info->descriptorSetCount, info->pDescriptorSets, info->dynamicOffsetCount, info->pDynamicOffsets);
    }
    if (info->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
        sm_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, info->layout, info->firstSet,
                                 info->descriptorSetCount, info->pDescriptorSets, info->dynamicOffsetCount, info->pDynamicOffsets);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdPushConstants2KHR(VkCommandBuffer cb, const VkPushConstantsInfoKHR* info) {
    if (!info) return;
    sm_CmdPushConstants(cb, info->layout, info->stageFlags, info->offset, info->size, info->pValues);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetViewport(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkViewport* vps) {
    if (count == 0 || !vps) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_VP; c.u[0] = first; c.u[1] = count;
        c.blob.resize(count * sizeof(VkViewport)); memcpy(c.blob.data(), vps, count * sizeof(VkViewport));
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    for (uint32_t i = 0; i < count && (first + i) < 16u; ++i) scb->cur_vps[first + i] = vps[i];
    if (first == 0) { scb->cur_vp = vps[0]; scb->has_vp = true; }
    if (first + count > scb->cur_vp_count) scb->cur_vp_count = std::min(16u, first + count);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetScissor(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkRect2D* scs) {
    if (count == 0 || !scs) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SC; c.u[0] = first; c.u[1] = count;
        c.blob.resize(count * sizeof(VkRect2D)); memcpy(c.blob.data(), scs, count * sizeof(VkRect2D));
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    for (uint32_t i = 0; i < count && (first + i) < 16u; ++i) scb->cur_scissors[first + i] = scs[i];
    if (first == 0) { scb->cur_scissor = scs[0]; scb->has_scissor = true; }
    if (first + count > scb->cur_sc_count) scb->cur_sc_count = std::min(16u, first + count);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBindVertexBuffers(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkBuffer* bufs, const VkDeviceSize* offs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_VB; c.u[0] = first; c.u[1] = count;
        c.blob.resize(count * (sizeof(VkBuffer) + sizeof(VkDeviceSize)));
        if (count) {
            memcpy(c.blob.data(), bufs, count * sizeof(VkBuffer));
            memcpy(c.blob.data() + count * sizeof(VkBuffer), offs, count * sizeof(VkDeviceSize));
        }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    for (uint32_t i = 0; i < count && (first + i) < SM_MAX_VTX_BINDINGS; ++i) {
        scb->vtx_bufs[first + i] = from_h<SmBuffer>(bufs[i]);
        scb->vtx_offsets[first + i] = offs[i];
    }
    SM_TRACE("BindVB(first=%u n=%u b0=%p off0=%llu)", first, count, count ? (void*)bufs[0] : nullptr, count ? (unsigned long long)offs[0] : 0ull);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkIndexType type) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_IB; c.h[0] = (uint64_t)(uintptr_t)buf; c.off[0] = off; c.u[0] = (uint32_t)type;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    scb->idx_buf = from_h<SmBuffer>(buf);
    scb->idx_offset = off;
    scb->idx_type = type;
    SM_TRACE("BindIB(buf=%p off=%llu type=%d)", (void*)buf, (unsigned long long)off, (int)type);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBindIndexBuffer2KHR(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkDeviceSize, VkIndexType type) {
    sm_CmdBindIndexBuffer(cb, buf, off, type);
}
static VKAPI_ATTR void VKAPI_CALL sm_GetRenderingAreaGranularityKHR(VkDevice, const VkRenderingAreaInfoKHR*, VkExtent2D* pGranularity) {
    if (pGranularity) *pGranularity = {16, 16};
}
static VKAPI_ATTR void VKAPI_CALL sm_GetImageSubresourceLayout2KHR(VkDevice d, VkImage i, const VkImageSubresource2KHR* sr, VkSubresourceLayout2KHR* l) {
    if (l && sr) sm_GetImageSubresourceLayout(d, i, &sr->imageSubresource, &l->subresourceLayout);
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageSubresourceLayoutKHR(VkDevice, const VkDeviceImageSubresourceInfoKHR* info, VkSubresourceLayout2KHR* l) {
    if (l) {
        memset(&l->subresourceLayout, 0, sizeof(l->subresourceLayout));
        if (info && info->pCreateInfo) {
            uint32_t bpp = sm_format_exact_bpp(info->pCreateInfo->format);
            l->subresourceLayout.rowPitch = (VkDeviceSize)info->pCreateInfo->extent.width * bpp;
            l->subresourceLayout.size = l->subresourceLayout.rowPitch * info->pCreateInfo->extent.height;
        }
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW; c.u[0] = vc; c.u[1] = ic; c.u[2] = fv; c.u[3] = fi;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_execute_draw_compute(scb, vc, ic, fv, 0, fi, false);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexed(VkCommandBuffer cb, uint32_t idxc, uint32_t ic, uint32_t fidx, int32_t voff, uint32_t fi) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX; c.u[0] = idxc; c.u[1] = ic; c.u[2] = fidx; c.i[0] = voff; c.u[3] = fi;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_execute_draw_compute(scb, idxc, ic, fidx, voff, fi, true);
}

static void sm_restore_app_compute_state(SmCommandBuffer* scb) {
    if (!scb->comp_state_dirty || !scb->cur_comp_pipe || !scb->cur_comp_pipe->real_compute_pipe) return;
    auto* dev = scb->dev;
    auto* pl = scb->cur_comp_pipe->layout;
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->cur_comp_pipe->real_compute_pipe);
    if (pl && pl->real_layout) {
        for (uint32_t s = 0; s < pl->app_dsls.size() && s < 16; ++s) {
            if (scb->comp_set_mask & (1u << s)) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl->real_layout,
                                              s, 1, &scb->comp_sets[s], scb->comp_dyn_counts[s],
                                              scb->comp_dyn_counts[s] ? scb->comp_dyn_offs[s] : nullptr);
            } else if (scb->comp_push_descs[s].active) {
                sm_replay_push_descs(dev, scb->real_cb, pl->real_layout, s, scb->comp_push_descs[s]);
            }
        }
        if (scb->comp_push_size > 0 && !pl->push_ranges.empty()) {
            for (const auto& pr : pl->push_ranges) {
                if (pr.offset < scb->comp_push_size) {
                    uint32_t sz = std::min(pr.size, scb->comp_push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(scb->real_cb, pl->real_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, scb->comp_push_data + pr.offset);
                }
            }
        }
    }
    scb->comp_state_dirty = false;
}
static void sm_invalidate_storage_image_attaches(SmDevice* dev) {
    std::lock_guard<std::mutex> lk(dev->mtx);
    for (SmImage* img : dev->storage_images) {
        if (!img->linear_aliased) img->attach_dirty = false;
    }
}

static void sm_flush_comp_bound_syncs(SmCommandBuffer* scb) {
    if (scb->pending_syncs.empty()) return;
    // Flush ALL pending CB-local RT->image syncs before App Compute Shaders so bindless heaps
    // populated via vkCopyDescriptorSets / mutable descriptors ALWAYS read fresh rendered images!
    sm_flush_pending_syncs(scb);
}

// Pure-Compute VK_EXT_conditional_rendering for App Compute Dispatches (zero hardware predication -> zero Hopper Xid 13!)
static void sm_emit_cond_dispatch(SmCommandBuffer* scb, bool is_indirect,
                                  uint32_t x, uint32_t y, uint32_t z,
                                  VkBuffer ind_buf, VkDeviceSize ind_off) {
    auto* dev = scb->dev;
    auto& S0 = dev->rast.slot(0u);
    VkBuffer cbufs[7] = {
        is_indirect ? ind_buf : dev->rast.dummy_buf,
        dev->rast.vs_ubo_buf, S0.tile_count_buf, S0.ind_disp_buf,
        dev->rast.dummy_buf, scb->cond_render_buf->real_buf, dev->rast.mega_meta_buf
    };
    uint64_t key = sm_hash_bufs(cbufs, 7);
    VkDescriptorSet cds = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto& cache = dev->rast.ind_prep_ds_cache;
        auto it = cache.find(key);
        if (it != cache.end()) {
            cds = it->second;
        } else {
            if (cache.size() >= SmRasterEngine::MAX_DS_RING / 2) {
                cache.clear();
                dev->rast.ds_cache_gen.fetch_add(1, std::memory_order_release);
            }
            cds = dev->rast.ind_prep_ds[dev->rast.ind_cursor % dev->rast.ind_prep_ds.size()];
            dev->rast.ind_cursor++;
            VkDescriptorBufferInfo bi[7];
            VkWriteDescriptorSet ws[7];
            for (uint32_t k = 0; k < 7u; ++k) {
                bi[k] = {cbufs[k], 0, VK_WHOLE_SIZE};
                ws[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cds, k, 0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[k]};
            }
            dev->fn.UpdateDescriptorSets(dev->real_dev, 7, ws, 0, nullptr);
            cache[key] = cds;
        }
    }
    emit_compute_barrier(scb);
    uint32_t cond_w_off = ((uint32_t)(scb->cond_render_off >> 2) & 0x3FFFFFFFu) |
                          0x80000000u | (scb->cond_render_inverted ? 0x40000000u : 0u);
    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
        is_indirect ? (uint32_t)(ind_off >> 2) : x,
        is_indirect ? 0u : y,
        is_indirect ? 0u : z,
        is_indirect ? 1u : 0u,
        0u, 0u, 0u, 0xFFFFFFFFu, 0u, 0xFFFFFFFCu, cond_w_off
    };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &cds, 0, nullptr);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->comp_state_dirty = true;
    sm_restore_app_compute_state(scb);
    dev->fn.CmdDispatchIndirect(scb->real_cb, S0.ind_disp_buf, 4144u * 4u);
}

// Native H20 Compute & Transfer commands pass 100% straight through!
static VKAPI_ATTR void VKAPI_CALL sm_CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DISPATCH;
        c.u[0] = x; c.u[1] = y; c.u[2] = z;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_draw_batch(scb);
    sm_flush_comp_bound_syncs(scb);
    if (scb->cb_xfer_dirty) emit_compute_barrier(scb); // allow independent back-to-back AppCS overlap on Hopper SMs!
    sm_restore_app_compute_state(scb);
    if (g_sm_prof_en) g_sm_prof.app_dispatches.fetch_add(1, std::memory_order_relaxed);
    SM_TRACE("CmdDispatch(%u,%u,%u)", x, y, z);
    SM_XRAY("CmdDispatch(%u,%u,%u)", x, y, z);
    SM_GRAPH("APP_CS(cb=%p %u,%u,%u)", (void*)scb, x, y, z);
    {
        SmXrayGpuScope _xg_cs(scb, 3, "AppCS(%u,%u,%u)", x, y, z);
        if (scb->cond_render_active && scb->cond_render_buf && scb->cond_render_buf->real_buf) {
            sm_emit_cond_dispatch(scb, false, x, y, z, VK_NULL_HANDLE, 0);
        } else {
            scb->dev->fn.CmdDispatch(scb->real_cb, x, y, z);
        }
    }
    sm_cb_mark_comp(scb);
    if (scb->cur_comp_pipe && scb->cur_comp_pipe->bda_write_mode != 0u &&
        scb->dev->idx_cache_any_bda_queried.load(std::memory_order_acquire)) {
        const uint8_t bmode = scb->cur_comp_pipe->bda_write_mode;
        bool any_push_d = false;
        for (uint32_t s = 0; s < 16u; ++s) if (scb->comp_push_descs[s].active) { any_push_d = true; break; }
        bool handled_exact = false;
        if ((bmode == 1u || (scb->comp_set_mask == 0u && !any_push_d)) && scb->comp_push_size >= 8u) {
            // Static SPIR-V proof (mode==1) or zero bound descriptor sets: BDA target can ONLY come from push constants!
            // Bump ONLY the specific index buffer(s) whose BDA range matches, leaving all untouched static slabs L2-hot!
            std::vector<SmBuffer*> hit_bufs;
            {
                std::lock_guard<std::mutex> lk(scb->dev->mtx);
                for (uint32_t off = 0u; off + 8u <= scb->comp_push_size; off += 4u) {
                    uint64_t va = 0;
                    memcpy(&va, scb->comp_push_data + off, 8u);
                    if (va < 0x10000ULL) continue;
                    for (SmBuffer* ib : scb->dev->idx_cache_bufs) {
                        if (ib && ib->idx_cache_eligible.load(std::memory_order_relaxed) &&
                            ib->bda_addr != 0ULL && va >= ib->bda_addr && va < ib->bda_addr + ib->size) {
                            if (std::find(hit_bufs.begin(), hit_bufs.end(), ib) == hit_bufs.end()) hit_bufs.push_back(ib);
                        }
                    }
                }
            }
            for (SmBuffer* ib : hit_bufs) sm_bump_idx_cache_gen(scb->dev, ib, scb);
            handled_exact = true;
        }
        if (!handled_exact) {
            scb->dev->bda_write_epoch.fetch_add(1, std::memory_order_release);
        }
    }
    sm_invalidate_storage_image_attaches(scb->dev);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdDispatchIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DISPATCH_IND;
        c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = o;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_draw_batch(scb);
    sm_flush_comp_bound_syncs(scb);
    if (scb->cb_xfer_dirty) emit_compute_barrier(scb);
    sm_restore_app_compute_state(scb);
    if (g_sm_prof_en) g_sm_prof.app_dispatches.fetch_add(1, std::memory_order_relaxed);
    if (scb->cond_render_active && scb->cond_render_buf && scb->cond_render_buf->real_buf) {
        sm_emit_cond_dispatch(scb, true, 0, 0, 0, from_h<SmBuffer>(b)->real_buf, o);
    } else {
        scb->dev->fn.CmdDispatchIndirect(scb->real_cb, from_h<SmBuffer>(b)->real_buf, o);
    }
    sm_cb_mark_comp(scb);
    if (scb->cur_comp_pipe && scb->cur_comp_pipe->bda_write_mode != 0u &&
        scb->dev->idx_cache_any_bda_queried.load(std::memory_order_acquire)) {
        scb->dev->bda_write_epoch.fetch_add(1, std::memory_order_release);
    }
    sm_invalidate_storage_image_attaches(scb->dev);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBuffer(VkCommandBuffer cb, VkBuffer s, VkBuffer d, uint32_t n, const VkBufferCopy* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        if (n > 0 && r) {
            SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF;
            c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = n;
            c.blob.resize(n * sizeof(VkBufferCopy));
            memcpy(c.blob.data(), r, n * sizeof(VkBufferCopy));
            scb->sec_cmds.push_back(std::move(c));
        }
        return;
    }
    if (g_sm_prof_en) g_sm_prof.copies.fetch_add(1, std::memory_order_relaxed);
    auto* db = from_h<SmBuffer>(d);
    sm_bump_idx_cache_gen(scb->dev, db, scb);
    scb->dev->fn.CmdCopyBuffer(scb->real_cb, from_h<SmBuffer>(s)->real_buf, db->real_buf, n, r);
    sm_cb_mark_xfer(scb);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageCopy* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    auto* si = from_h<SmImage>(s);
    auto* di = from_h<SmImage>(d);
    sm_flush_pending_syncs(scb);
    sm_cancel_pending_sync(scb, di, true, false);
    SM_TRACE("CopyImage(s=%ux%u f=%d sc=%d ad=%d -> d=%ux%u f=%d sc=%d)",
             si->extent.width, si->extent.height, (int)si->format, (int)si->is_swapchain, (int)si->attach_dirty,
             di->extent.width, di->extent.height, (int)di->format, (int)di->is_swapchain);
    bool copy_stencil = (si->has_stencil && di->has_stencil && n > 0 && r &&
                         (r[0].srcSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT));
    bool copy_depth_or_color = (!si->has_stencil || n == 0 || !r ||
                                (r[0].srcSubresource.aspectMask & (VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT)));
    if (copy_stencil && si->stencil_buf && si->extent.width == di->extent.width && si->extent.height == di->extent.height) {
        sm_ensure_image_stencil_buf(scb->dev, di);
        if (di->stencil_buf) {
            VkBufferCopy sbc{0, 0, (VkDeviceSize)si->extent.width * si->extent.height * 4u};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, si->stencil_buf, di->stencil_buf, 1, &sbc);
            di->stencil_dirty = true;
            sm_sync_stencil_to_image(scb, di, dl, r[0].dstSubresource.mipLevel, r[0].dstSubresource.baseArrayLayer);
        }
    }
    if (!copy_depth_or_color) return;
    uint32_t si_st = si->linear_aliased ? si->row_stride_px : si->extent.width;
    uint32_t di_st = di->linear_aliased ? di->row_stride_px : di->extent.width;
    bool full_mip0_copy = (n == 1 && r &&
                           r[0].srcSubresource.mipLevel == 0 && r[0].dstSubresource.mipLevel == 0 &&
                           r[0].srcSubresource.baseArrayLayer == 0 && r[0].dstSubresource.baseArrayLayer == 0 &&
                           r[0].srcSubresource.layerCount == 1 && r[0].dstSubresource.layerCount == 1 &&
                           r[0].srcOffset.x == 0 && r[0].srcOffset.y == 0 &&
                           r[0].dstOffset.x == 0 && r[0].dstOffset.y == 0 &&
                           r[0].extent.width == si->extent.width && r[0].extent.height == si->extent.height &&
                           si->attach_mip == 0 && si->attach_layer == 0);
    // Only bypass real_img via attach_buf when source is swapchain (no real_img) or linear_aliased (shared memory).
    // For all other images, real_img is authoritative after sm_flush_pending_syncs(scb)!
    bool si_buf_authoritative = (si->is_swapchain || si->linear_aliased);
    if (full_mip0_copy && si_buf_authoritative && si->attach_buf && di->attach_buf && si->format == di->format &&
        si->extent.width == di->extent.width && si->extent.height == di->extent.height) {
        if (si_st == di_st) {
            emit_compute_barrier(scb);
            uint32_t bpp = si->is_depth ? 4u : sm_format_bpp(si->format);
            VkDeviceSize csz = si->linear_aliased ? (si->row_pitch_bytes * si->extent.height)
                                                  : ((VkDeviceSize)si->extent.width * si->extent.height * bpp);
            VkBufferCopy bc{0, 0, csz};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, di->attach_buf, 1, &bc);
            sm_cb_mark_xfer(scb);
            di->attach_dirty = true;
            if (di->is_depth) di->hiz_valid = false;
            sm_sync_attach_to_image(scb, di, dl);
            return;
        }
        if (si->linear_aliased && si->real_img && di->is_swapchain) {
            sm_sync_attach_to_image(scb, si, VK_IMAGE_LAYOUT_GENERAL);
            emit_compute_barrier(scb);
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bic.imageExtent = {si->extent.width, si->extent.height, 1};
            scb->dev->fn.CmdCopyImageToBuffer(scb->real_cb, si->real_img, VK_IMAGE_LAYOUT_GENERAL, di->attach_buf, 1, &bic);
            sm_cb_mark_xfer(scb);
            di->attach_dirty = true;
            return;
        }
    }
    if (si->real_img && di->is_swapchain && di->attach_buf && n > 0 && r) {
        if (si->linear_aliased) sm_sync_attach_to_image(scb, si, VK_IMAGE_LAYOUT_GENERAL);
        emit_compute_barrier(scb);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, r[0].srcSubresource.mipLevel, r[0].srcSubresource.baseArrayLayer, 1};
        bic.imageOffset = r[0].srcOffset;
        bic.imageExtent = r[0].extent;
        scb->dev->fn.CmdCopyImageToBuffer(scb->real_cb, si->real_img, si->linear_aliased ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl), di->attach_buf, 1, &bic);
        sm_cb_mark_xfer(scb);
        di->attach_dirty = true;
        return;
    }
    if (si->real_img && di->real_img) {
        if (si->linear_aliased) sm_sync_attach_to_image(scb, si, VK_IMAGE_LAYOUT_GENERAL);
        if (di->linear_aliased && !di->real_layout_inited) sm_sync_attach_to_image(scb, di, VK_IMAGE_LAYOUT_GENERAL);
        if (si->linear_aliased || di->linear_aliased) emit_compute_barrier(scb);
        std::vector<VkImageCopy> mr(r, r + n);
        for (auto& c : mr) {
            if (si->is_depth) c.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            if (di->is_depth) c.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        }
        scb->dev->fn.CmdCopyImage(scb->real_cb, si->real_img, si->linear_aliased ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl),
                                  di->real_img, di->linear_aliased ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(dl), n, mr.data());
        sm_cb_mark_xfer(scb);
        if (di->linear_aliased) { di->attach_dirty = true; di->real_layout_inited = true; emit_compute_barrier(scb); return; }
        di->real_img_dirty_external = true;
    }
    if (di->attach_buf && di->real_img) {
        if (n == 1 && r && (r[0].dstSubresource.mipLevel == 0 && r[0].dstSubresource.baseArrayLayer == 0 &&
                            (di->image_type != VK_IMAGE_TYPE_3D || r[0].dstOffset.z == 0))) {
            sm_sync_image_to_attach(scb, di, dl, 0, 0);
            di->real_img_dirty_external = false;
        } else {
            di->attach_dirty = false;
            di->real_img_dirty_external = true;
        }
    }
}
static void sm_dispatch_buf_convert(SmCommandBuffer* scb,
                                    VkBuffer src_buf, VkDeviceSize src_off,
                                    VkBuffer dst_buf, VkDeviceSize dst_off,
                                    uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                                    int32_t sx0, int32_t sy0, int32_t dx0, int32_t dy0,
                                    uint32_t copy_w, uint32_t copy_h,
                                    uint32_t sfc, uint32_t dfc,
                                    uint32_t sstride, uint32_t dstride,
                                    bool dst_visible_to_host,
                                    uint32_t lin_mode) {
    auto* dev = scb->dev;
    if (copy_w == 0 || copy_h == 0) return;
    VkDeviceSize s_base = src_off & ~255ull;
    VkDeviceSize d_base = dst_off & ~255ull;
    uint32_t s_rem = (uint32_t)(src_off - s_base);
    uint32_t d_rem = (uint32_t)(dst_off - d_base);
    uint32_t bslot = 0;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        bslot = dev->rast.blit_cursor % SmRasterEngine::MAX_AUX_SLOTS;
        dev->rast.blit_cursor++;
        VkDescriptorBufferInfo bi[2] = {
            {src_buf, s_base, VK_WHOLE_SIZE},
            {dst_buf, d_base, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet ws[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[0]},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[1]},
        };
        dev->fn.UpdateDescriptorSets(dev->real_dev, 2, ws, 0, nullptr);
    }
    struct {
        uint32_t sw, sh, dw, dh;
        int32_t sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1;
        uint32_t sfc, dfc, lin, pad;
        uint32_t sstride, dstride;
    } pc = {
        sw, sh, dw, dh,
        sx0, sy0, sx0 + (int32_t)copy_w, sy0 + (int32_t)copy_h,
        dx0, dy0, dx0 + (int32_t)copy_w, dy0 + (int32_t)copy_h,
        sfc, dfc, lin_mode, (d_rem & 255u) | ((s_rem & 255u) << 8u),
        sstride, dstride
    };
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
                               VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, 1, &pre_mb, 0, nullptr, 0, nullptr);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pl, 0, 1, &dev->rast.blit_ds[bslot], 0, nullptr);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.blit_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, (copy_w + 15u) / 16u, (copy_h + 15u) / 16u, 1u);
    scb->comp_state_dirty = true;
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_WRITE_BIT,
                            (dst_visible_to_host ? (VkAccessFlags)(VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT) : (VkAccessFlags)0u) |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               (dst_visible_to_host ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_HOST_BIT : (VkPipelineStageFlags)0u) |
                               VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, 1, &post_mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    scb->cb_comp_for_xfer = false;
}

static uint32_t sm_depth_buf_fc(VkFormat f, uint32_t& out_bpp) {
    switch (f) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D16_UNORM_S8_UINT:
            out_bpp = 2u; return 35u;
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
            out_bpp = 4u; return 34u;
        default:
            out_bpp = 4u; return 6u; // D32_SFLOAT / D32_SFLOAT_S8_UINT
    }
}

static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer s, VkImage d, VkImageLayout dl, uint32_t n, const VkBufferImageCopy* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        if (n > 0 && r) {
            SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF_TO_IMG;
            c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d;
            c.u[0] = (uint32_t)dl; c.u[1] = n;
            c.blob.resize(n * sizeof(VkBufferImageCopy));
            memcpy(c.blob.data(), r, n * sizeof(VkBufferImageCopy));
            scb->sec_cmds.push_back(std::move(c));
        }
        return;
    }
    sm_flush_draw_batch(scb);
    sm_flush_pending_syncs(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    auto* di = from_h<SmImage>(d);
    auto* sb = from_h<SmBuffer>(s);
    if (n > 0 && r) {
        SM_TRACE("CopyBuf2Img(dst=%ux%u fmt=%d n=%u rowLen=%u imgH=%u ext=%ux%u mip=%u)",
                 di->extent.width, di->extent.height, (int)di->format, n,
                 r[0].bufferRowLength, r[0].bufferImageHeight, r[0].imageExtent.width, r[0].imageExtent.height,
                 r[0].imageSubresource.mipLevel);
    }
    if (di->linear_aliased && !di->real_layout_inited) sm_sync_attach_to_image(scb, di, VK_IMAGE_LAYOUT_GENERAL);
    if ((di->is_depth || di->has_stencil) && n > 0 && r) {
        std::vector<VkBufferImageCopy> d32_r;
        uint32_t dep_bpp = 4u;
        uint32_t dep_fc  = sm_depth_buf_fc(di->format, dep_bpp);
        for (uint32_t k = 0; k < n; ++k) {
            const VkBufferImageCopy& c = r[k];
            uint32_t mip = c.imageSubresource.mipLevel;
            uint32_t mw  = std::max(1u, di->extent.width >> mip);
            uint32_t mh  = std::max(1u, di->extent.height >> mip);
            uint32_t ew  = c.imageExtent.width;
            uint32_t eh  = c.imageExtent.height;
            uint32_t row_l = c.bufferRowLength ? c.bufferRowLength : ew;
            uint32_t img_h = c.bufferImageHeight ? c.bufferImageHeight : eh;
            uint32_t lcnt  = std::max(1u, c.imageSubresource.layerCount);
            if ((c.imageSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) && di->has_stencil) {
                sm_ensure_image_stencil_buf(scb->dev, di);
                if (di->stencil_buf) {
                    for (uint32_t l = 0; l < lcnt; ++l) {
                        uint32_t lay = c.imageSubresource.baseArrayLayer + l;
                        VkDeviceSize loff = c.bufferOffset + (VkDeviceSize)l * row_l * img_h;
                        sm_dispatch_buf_convert(scb, sb->real_buf, loff, di->stencil_buf, 0,
                                                row_l, img_h, mw, mh, 0, 0, c.imageOffset.x, c.imageOffset.y,
                                                ew, eh, 33u, 11u, row_l, mw, false);
                        di->stencil_dirty = true;
                        di->stencil_mip   = (int32_t)mip;
                        di->stencil_layer = (int32_t)lay;
                        if (di->real_stencil_img) sm_sync_stencil_to_image(scb, di, dl, mip, lay);
                    }
                }
            } else if (dep_fc != 6u) {
                sm_ensure_image_attach_buf(scb->dev, di);
                if (di->attach_buf) {
                    uint32_t dst_st = di->linear_aliased ? di->row_stride_px : mw;
                    for (uint32_t l = 0; l < lcnt; ++l) {
                        uint32_t lay = c.imageSubresource.baseArrayLayer + l;
                        VkDeviceSize loff = c.bufferOffset + (VkDeviceSize)l * row_l * img_h * dep_bpp;
                        sm_dispatch_buf_convert(scb, sb->real_buf, loff, di->attach_buf, 0,
                                                row_l, img_h, mw, mh, 0, 0, c.imageOffset.x, c.imageOffset.y,
                                                ew, eh, dep_fc, 6u, row_l, dst_st, false);
                        di->attach_dirty = true;
                        di->attach_mip   = (int32_t)mip;
                        di->attach_layer = (int32_t)lay;
                        di->hiz_valid    = false;
                        if (!di->linear_aliased && di->real_img) sm_sync_attach_to_image(scb, di, dl, mip, lay);
                    }
                }
            } else {
                VkBufferImageCopy cc = c;
                cc.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                d32_r.push_back(cc);
            }
        }
        if (!d32_r.empty() && di->real_img) {
            scb->dev->fn.CmdCopyBufferToImage(scb->real_cb, sb->real_buf,
                                              di->real_img, di->linear_aliased ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(dl),
                                              (uint32_t)d32_r.size(), d32_r.data());
            sm_cb_mark_xfer(scb);
            if (di->linear_aliased) {
                di->attach_dirty = true;
                di->real_layout_inited = true;
                emit_compute_barrier(scb);
            } else {
                di->attach_dirty = false;
                di->real_img_dirty_external = true;
            }
            di->hiz_valid = false;
        }
        return;
    }
    scb->dev->fn.CmdCopyBufferToImage(scb->real_cb, sb->real_buf,
                                      di->real_img, di->linear_aliased ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(dl), n, r);
    sm_cb_mark_xfer(scb);
    if (di->linear_aliased) { di->attach_dirty = true; di->real_layout_inited = true; emit_compute_barrier(scb); }
    else { di->attach_dirty = false; di->real_img_dirty_external = true; }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImageToBuffer(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkBuffer d, uint32_t n, const VkBufferImageCopy* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        if (n > 0 && r) {
            SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG_TO_BUF;
            c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d;
            c.u[0] = (uint32_t)sl; c.u[1] = n;
            c.blob.resize(n * sizeof(VkBufferImageCopy));
            memcpy(c.blob.data(), r, n * sizeof(VkBufferImageCopy));
            scb->sec_cmds.push_back(std::move(c));
        }
        return;
    }
    sm_flush_draw_batch(scb);
    auto* si = from_h<SmImage>(s);
    auto* db = from_h<SmBuffer>(d);
    sm_bump_idx_cache_gen(scb->dev, db);
    sm_flush_pending_syncs(scb);
    if ((si->is_swapchain || si->linear_aliased) && si->attach_buf && si->array_layers == 1 &&
        (!si->linear_aliased || si->row_stride_px == si->extent.width) &&
        n == 1 && r &&
        !(r[0].imageSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) &&
        (!si->is_depth || si->format == VK_FORMAT_D32_SFLOAT || si->format == VK_FORMAT_D32_SFLOAT_S8_UINT) &&
        r[0].imageSubresource.mipLevel == 0 && r[0].imageSubresource.baseArrayLayer == 0 &&
        (si->attach_mip == 0 && si->attach_layer == 0) &&
        r[0].imageOffset.x == 0 && r[0].imageOffset.y == 0 &&
        r[0].imageExtent.width == si->extent.width && r[0].imageExtent.height == si->extent.height &&
        (r[0].bufferRowLength == 0 || r[0].bufferRowLength == si->extent.width)) {
        uint32_t bpp = si->is_depth ? 4u : sm_format_bpp(si->format);
        emit_compute_barrier(scb);
        VkBufferCopy bc{0, r[0].bufferOffset, (VkDeviceSize)si->extent.width * si->extent.height * bpp};
        scb->dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, db->real_buf, 1, &bc);
        sm_cb_mark_xfer(scb);
        return;
    }
    if (si->linear_aliased) sm_sync_attach_to_image(scb, si, VK_IMAGE_LAYOUT_GENERAL);
    if ((si->is_depth || si->has_stencil) && n > 0 && r) {
        std::vector<VkBufferImageCopy> d32_r;
        uint32_t dep_bpp = 4u;
        uint32_t dep_fc  = sm_depth_buf_fc(si->format, dep_bpp);
        for (uint32_t k = 0; k < n; ++k) {
            const VkBufferImageCopy& c = r[k];
            uint32_t mip = c.imageSubresource.mipLevel;
            uint32_t mw  = std::max(1u, si->extent.width >> mip);
            uint32_t mh  = std::max(1u, si->extent.height >> mip);
            uint32_t ew  = c.imageExtent.width;
            uint32_t eh  = c.imageExtent.height;
            uint32_t row_l = c.bufferRowLength ? c.bufferRowLength : ew;
            uint32_t img_h = c.bufferImageHeight ? c.bufferImageHeight : eh;
            uint32_t lcnt  = std::max(1u, c.imageSubresource.layerCount);
            if ((c.imageSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) && si->has_stencil) {
                sm_ensure_image_stencil_buf(scb->dev, si);
                if (si->stencil_buf) {
                    for (uint32_t l = 0; l < lcnt; ++l) {
                        uint32_t lay = c.imageSubresource.baseArrayLayer + l;
                        if (!si->stencil_dirty || si->stencil_mip != (int32_t)mip || si->stencil_layer != (int32_t)lay) {
                            if (si->stencil_dirty && si->real_stencil_img)
                                sm_sync_stencil_to_image(scb, si, sl, (uint32_t)std::max(0, si->stencil_mip), (uint32_t)std::max(0, si->stencil_layer));
                            if (si->real_stencil_img)
                                sm_sync_image_to_stencil(scb, si, sl, mip, lay);
                        }
                        VkDeviceSize loff = c.bufferOffset + (VkDeviceSize)l * row_l * img_h;
                        sm_dispatch_buf_convert(scb, si->stencil_buf, 0, db->real_buf, loff,
                                                mw, mh, row_l, img_h, c.imageOffset.x, c.imageOffset.y, 0, 0,
                                                ew, eh, 11u, 33u, mw, row_l, true);
                    }
                }
            } else if (dep_fc != 6u) {
                sm_ensure_image_attach_buf(scb->dev, si);
                if (si->attach_buf) {
                    uint32_t src_st = si->linear_aliased ? si->row_stride_px : mw;
                    for (uint32_t l = 0; l < lcnt; ++l) {
                        uint32_t lay = c.imageSubresource.baseArrayLayer + l;
                        if (!si->linear_aliased && (!si->attach_dirty || si->attach_mip != (int32_t)mip || si->attach_layer != (int32_t)lay)) {
                            if (si->attach_dirty && si->real_img)
                                sm_sync_attach_to_image(scb, si, sl, (uint32_t)std::max(0, si->attach_mip), (uint32_t)std::max(0, si->attach_layer));
                            if (si->real_img)
                                sm_sync_image_to_attach(scb, si, sl, mip, lay);
                        }
                        VkDeviceSize loff = c.bufferOffset + (VkDeviceSize)l * row_l * img_h * dep_bpp;
                        sm_dispatch_buf_convert(scb, si->attach_buf, 0, db->real_buf, loff,
                                                mw, mh, row_l, img_h, c.imageOffset.x, c.imageOffset.y, 0, 0,
                                                ew, eh, 6u, dep_fc, src_st, row_l, true);
                    }
                }
            } else {
                VkBufferImageCopy cc = c;
                cc.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                d32_r.push_back(cc);
            }
        }
        if (!d32_r.empty() && si->real_img) {
            if (!si->linear_aliased && si->attach_dirty && si->attach_buf) {
                sm_sync_attach_to_image(scb, si, sl, (uint32_t)std::max(0, si->attach_mip), (uint32_t)std::max(0, si->attach_layer));
                si->attach_dirty = false;
            }
            if (si->linear_aliased) emit_compute_barrier(scb);
            scb->dev->fn.CmdCopyImageToBuffer(scb->real_cb, si->real_img,
                                              si->linear_aliased ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl),
                                              db->real_buf, (uint32_t)d32_r.size(), d32_r.data());
            sm_cb_mark_xfer(scb);
        }
        return;
    }
    if (si->linear_aliased) emit_compute_barrier(scb);
    scb->dev->fn.CmdCopyImageToBuffer(scb->real_cb, si->real_img, si->linear_aliased ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl), db->real_buf, n, r);
    sm_cb_mark_xfer(scb);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t v) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sb = from_h<SmBuffer>(b);
    sm_bump_idx_cache_gen(scb->dev, sb);
    scb->dev->fn.CmdFillBuffer(scb->real_cb, sb->real_buf, o, s, v);
    sm_cb_mark_xfer(scb);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, const void* d) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sb = from_h<SmBuffer>(b);
    sm_bump_idx_cache_gen(scb->dev, sb);
    scb->dev->fn.CmdUpdateBuffer(scb->real_cb, sb->real_buf, o, s, d);
    sm_cb_mark_xfer(scb);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdClearColorImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue* c, uint32_t n, const VkImageSubresourceRange* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    sm_flush_pending_syncs(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    auto* img = from_h<SmImage>(i);
    bool full_sub0 = (img->mip_levels == 1 && img->array_layers == 1 && img->image_type != VK_IMAGE_TYPE_3D);
    if (!full_sub0 && n == 1 && r && r[0].baseMipLevel == 0 && r[0].baseArrayLayer == 0 &&
        (r[0].levelCount == 1 || r[0].levelCount == VK_REMAINING_MIP_LEVELS) &&
        (r[0].layerCount == 1 || r[0].layerCount == VK_REMAINING_ARRAY_LAYERS) &&
        img->attach_mip == 0 && img->attach_layer == 0 && img->image_type != VK_IMAGE_TYPE_3D) {
        full_sub0 = true;
    }
    if (img->attach_buf && (full_sub0 || img->linear_aliased)) {
        uint32_t cw[SM_MAX_MRT][4] = {{0}};
        pack_clear_words(*c, img->format, cw[0]);
        SmImage* cols[SM_MAX_MRT] = {img};
        sm_begin_pass_clear_mrt(scb, cols, nullptr, img->extent.width, img->extent.height, 1u, cw, 1.0f, 0u);
        img->real_img_dirty_external = false;
    } else if (!img->linear_aliased) {
        img->attach_dirty = false;
        img->real_img_dirty_external = true;
    }
    if (img->real_img && !img->linear_aliased) {
        scb->dev->fn.CmdClearColorImage(scb->real_cb, img->real_img, sanitize_layout(l), c, n, r);
        sm_cb_mark_xfer(scb);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdClearDepthStencilImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearDepthStencilValue* ds, uint32_t n, const VkImageSubresourceRange* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    sm_flush_pending_syncs(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    auto* img = from_h<SmImage>(i);
    VkImageAspectFlags amask = (n > 0 && r) ? r[0].aspectMask : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    uint32_t mip = (n > 0 && r) ? r[0].baseMipLevel : 0u;
    uint32_t lay = (n > 0 && r) ? r[0].baseArrayLayer : 0u;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    VkImageLayout dst_l = (l == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : sanitize_layout(l);
    if (amask & VK_IMAGE_ASPECT_DEPTH_BIT) {
        sm_cancel_pending_sync(scb, img, true, false);
        sm_ensure_image_attach_buf(scb->dev, img);
        uint32_t dbits = 0; memcpy(&dbits, &ds->depth, 4);
        scb->dev->fn.CmdFillBuffer(scb->real_cb, img->attach_buf, 0, (VkDeviceSize)mw * mh * 4, dbits);
        sm_cb_mark_xfer(scb);
        img->attach_dirty = true; img->attach_mip = (int32_t)mip; img->attach_layer = (int32_t)lay;
        img->hiz_valid = false;
        sm_sync_attach_to_image(scb, img, dst_l, mip, lay);
    }
    if ((amask & VK_IMAGE_ASPECT_STENCIL_BIT) && img->has_stencil) {
        sm_cancel_pending_sync(scb, img, false, true);
        sm_ensure_image_stencil_buf(scb->dev, img);
        scb->dev->fn.CmdFillBuffer(scb->real_cb, img->stencil_buf, 0, (VkDeviceSize)mw * mh * 4, ds->stencil & 0xFFu);
        sm_cb_mark_xfer(scb);
        img->stencil_dirty = true; img->stencil_mip = (int32_t)mip; img->stencil_layer = (int32_t)lay;
        sm_sync_stencil_to_image(scb, img, dst_l, mip, lay);
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBlitImage(
        VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl,
        uint32_t regionCount, const VkImageBlit* regions, VkFilter filter) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    if (g_sm_prof_en) g_sm_prof.blits.fetch_add(1, std::memory_order_relaxed);
    auto* dev = scb->dev;
    auto* si = from_h<SmImage>(s);
    auto* di = from_h<SmImage>(d);
    sm_flush_pending_syncs(scb);
    if (di) sm_cancel_pending_sync(scb, di, true, false);
    if (!si || !di || regionCount == 0 || !regions) return;
    SM_TRACE("BlitImage(s=%ux%u f=%d ad=%d -> d=%ux%u f=%d sc=%d)",
             si->extent.width, si->extent.height, (int)si->format, (int)si->attach_dirty,
             di->extent.width, di->extent.height, (int)di->format, (int)di->is_swapchain);
    if (!si->is_swapchain && !si->linear_aliased && si->real_img) {
        sm_sync_image_to_attach(scb, si, sl);
    }
    uint32_t si_st = si->linear_aliased ? si->row_stride_px : si->extent.width;
    uint32_t di_st = di->linear_aliased ? di->row_stride_px : di->extent.width;
    if (si->attach_buf && di->attach_buf && si->format == di->format &&
        si_st == di_st &&
        si->extent.width == di->extent.width && si->extent.height == di->extent.height &&
        regions[0].srcOffsets[0].x == 0 && regions[0].srcOffsets[0].y == 0 &&
        regions[0].srcOffsets[1].x == (int32_t)si->extent.width && regions[0].srcOffsets[1].y == (int32_t)si->extent.height &&
        regions[0].dstOffsets[0].x == 0 && regions[0].dstOffsets[0].y == 0 &&
        regions[0].dstOffsets[1].x == (int32_t)di->extent.width && regions[0].dstOffsets[1].y == (int32_t)di->extent.height) {
        uint32_t bpp = si->is_depth ? 4u : sm_format_bpp(si->format);
        VkDeviceSize csz = si->linear_aliased ? (si->row_pitch_bytes * si->extent.height)
                                              : ((VkDeviceSize)si->extent.width * si->extent.height * bpp);
        emit_compute_barrier(scb);
        VkBufferCopy bc{0, 0, csz};
        dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, di->attach_buf, 1, &bc);
        sm_cb_mark_xfer(scb);
        di->attach_dirty = true;
        sm_sync_attach_to_image(scb, di, dl);
        return;
    }
    if (si->attach_buf || di->attach_buf) {
        sm_ensure_image_attach_buf(dev, si);
        sm_ensure_image_attach_buf(dev, di);
        di->attach_dirty = true;
        for (uint32_t ri = 0; ri < regionCount; ++ri) {
            const auto& reg = regions[ri];
            int dw = std::abs(reg.dstOffsets[1].x - reg.dstOffsets[0].x);
            int dh = std::abs(reg.dstOffsets[1].y - reg.dstOffsets[0].y);
            if (dw <= 0 || dh <= 0) continue;
            uint32_t bslot = 0;
            {
                std::lock_guard<std::mutex> lk(dev->mtx);
                bslot = dev->rast.blit_cursor % SmRasterEngine::MAX_AUX_SLOTS;
                dev->rast.blit_cursor++;
                VkDescriptorBufferInfo bi[2] = {
                    {si->attach_buf, 0, VK_WHOLE_SIZE},
                    {di->attach_buf, 0, VK_WHOLE_SIZE},
                };
                VkWriteDescriptorSet ws[2] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[0]},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[1]},
                };
                dev->fn.UpdateDescriptorSets(dev->real_dev, 2, ws, 0, nullptr);
            }
            struct {
                uint32_t sw, sh, dw, dh;
                int32_t sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1;
                uint32_t sfc, dfc, lin, pad;
                uint32_t sstride, dstride;
            } pc = {
                si->extent.width, si->extent.height, di->extent.width, di->extent.height,
                reg.srcOffsets[0].x, reg.srcOffsets[0].y, reg.srcOffsets[1].x, reg.srcOffsets[1].y,
                reg.dstOffsets[0].x, reg.dstOffsets[0].y, reg.dstOffsets[1].x, reg.dstOffsets[1].y,
                sm_format_code(si->format), sm_format_code(di->format),
                (filter == VK_FILTER_LINEAR) ? 1u : 0u, 0u,
                si_st, di_st
            };
            emit_compute_barrier(scb);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pl, 0, 1, &dev->rast.blit_ds[bslot], 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.blit_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            dev->fn.CmdDispatch(scb->real_cb, ((uint32_t)dw + 15) / 16, ((uint32_t)dh + 15) / 16, 1);
            sm_cb_mark_comp(scb);
            scb->comp_state_dirty = true;
            emit_compute_barrier(scb);
        }
        sm_sync_attach_to_image(scb, di, dl);
        return;
    }
    if (si->real_img && di->real_img) {
        VkImageCopy ic{};
        ic.srcSubresource = regions[0].srcSubresource;
        ic.dstSubresource = regions[0].dstSubresource;
        ic.extent = { std::min(si->extent.width, di->extent.width), std::min(si->extent.height, di->extent.height), 1 };
        dev->fn.CmdCopyImage(scb->real_cb, si->real_img, sanitize_layout(sl), di->real_img, sanitize_layout(dl), 1, &ic);
        sm_cb_mark_xfer(scb);
    }
}

// VK_EXT_extended_dynamic_state / Vulkan 1.3 core
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetCullMode(VkCommandBuffer cb, VkCullModeFlags m) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_CULL; c.u[0] = m; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_cull = true; scb->dyn_cull = m;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetFrontFace(VkCommandBuffer cb, VkFrontFace f) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_FF; c.u[0] = (uint32_t)f; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_front_face = true; scb->dyn_front_face = f;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetPrimitiveTopology(VkCommandBuffer cb, VkPrimitiveTopology t) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_TOPO; c.u[0] = (uint32_t)t; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_topo = true; scb->dyn_topo = t;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetViewportWithCount(VkCommandBuffer cb, uint32_t count, const VkViewport* vps) {
    sm_CmdSetViewport(cb, 0, count, vps);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetScissorWithCount(VkCommandBuffer cb, uint32_t count, const VkRect2D* scs) {
    sm_CmdSetScissor(cb, 0, count, scs);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBindVertexBuffers2(
        VkCommandBuffer cb, uint32_t first, uint32_t count, const VkBuffer* bufs, const VkDeviceSize* offs,
        const VkDeviceSize*, const VkDeviceSize* pStrides) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_CmdBindVertexBuffers(cb, first, count, bufs, offs);
    if (pStrides && !scb->is_secondary) {
        for (uint32_t i = 0; i < count && (first + i) < SM_MAX_VTX_BINDINGS; ++i) {
            scb->dyn_vtx_strides[first + i] = (uint32_t)pStrides[i];
            scb->has_dyn_vtx_stride[first + i] = true;
        }
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthTestEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DTEST; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_test = true; scb->dyn_depth_test = (e != 0);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthWriteEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DWRITE; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_write = true; scb->dyn_depth_write = (e != 0);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthCompareOp(VkCommandBuffer cb, VkCompareOp op) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DOP; c.u[0] = (uint32_t)op; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_op = true; scb->dyn_depth_op = op;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBoundsTestEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DB_EN; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_bounds_en = true; scb->dyn_depth_bounds_en = (e != 0);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilTestEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_STEST; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_stencil_test = true; scb->dyn_stencil_test = (e != 0);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilOp(VkCommandBuffer cb, VkStencilFaceFlags mask, VkStencilOp failOp, VkStencilOp passOp, VkStencilOp depthFailOp, VkCompareOp cmpOp) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SOP; c.u[0]=mask; c.u[1]=failOp; c.u[2]=passOp; c.u[3]=depthFailOp; c.u[4]=cmpOp;
        scb->sec_cmds.push_back(std::move(c)); return;
    }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_op[0] = true; scb->dyn_stencil_fail[0] = failOp; scb->dyn_stencil_pass[0] = passOp; scb->dyn_stencil_dfail[0] = depthFailOp; scb->dyn_stencil_cmp[0] = cmpOp; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_op[1] = true; scb->dyn_stencil_fail[1] = failOp; scb->dyn_stencil_pass[1] = passOp; scb->dyn_stencil_dfail[1] = depthFailOp; scb->dyn_stencil_cmp[1] = cmpOp; }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetRasterizerDiscardEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_RDISC; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_rast_discard = true; scb->dyn_rast_discard = (e != 0);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBiasEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DBIAS_EN; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_bias_en = true; scb->dyn_depth_bias_en = (e != 0);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetPrimitiveRestartEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_PREST; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_prim_restart = true; scb->dyn_prim_restart = (e != 0);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBeginConditionalRenderingEXT(VkCommandBuffer cb, const VkConditionalRenderingBeginInfoEXT* info) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !info || info->buffer == VK_NULL_HANDLE) return;
    sm_flush_draw_batch(scb);
    scb->cond_render_active   = true;
    scb->cond_render_buf      = from_h<SmBuffer>(info->buffer);
    scb->cond_render_off      = info->offset;
    scb->cond_render_inverted = (info->flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdEndConditionalRenderingEXT(VkCommandBuffer cb) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    sm_flush_draw_batch(scb);
    scb->cond_render_active   = false;
    scb->cond_render_buf      = nullptr;
    scb->cond_render_off      = 0;
    scb->cond_render_inverted = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBindTransformFeedbackBuffersEXT(
        VkCommandBuffer cb, uint32_t firstBinding, uint32_t bindingCount,
        const VkBuffer* pBuffers, const VkDeviceSize* pOffsets, const VkDeviceSize* pSizes) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !pBuffers || !pOffsets) return;
    sm_flush_draw_batch(scb);
    for (uint32_t i = 0; i < bindingCount; ++i) {
        uint32_t b = firstBinding + i;
        if (b >= 4u) continue;
        SmBuffer* sb = pBuffers[i] ? from_h<SmBuffer>(pBuffers[i]) : nullptr;
        if (sb) sm_disable_idx_cache(sb, "xfb");
        scb->xfb_bufs[b]  = sb;
        scb->xfb_offs[b]  = pOffsets[i];
        VkDeviceSize rem  = (sb && sb->size > pOffsets[i]) ? (sb->size - pOffsets[i]) : 0;
        scb->xfb_sizes[b] = (pSizes && pSizes[i] != VK_WHOLE_SIZE) ? std::min(pSizes[i], rem) : rem;
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdBeginTransformFeedbackEXT(
        VkCommandBuffer cb, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
        const VkBuffer* pCounterBuffers, const VkDeviceSize* pCounterBufferOffsets) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    sm_flush_draw_batch(scb);
    auto* dev = scb->dev;
    dev->fn.CmdFillBuffer(scb->real_cb, dev->rast.xfb_state_buf, 0, 16, 0u);
    if (pCounterBuffers) {
        for (uint32_t i = 0; i < counterBufferCount; ++i) {
            uint32_t b = firstCounterBuffer + i;
            if (b >= 4u || pCounterBuffers[i] == VK_NULL_HANDLE) continue;
            auto* cb_buf = from_h<SmBuffer>(pCounterBuffers[i]);
            if (cb_buf && cb_buf->real_buf) {
                VkDeviceSize off = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
                VkBufferCopy bc{off, (VkDeviceSize)b * 4u, 4u};
                dev->fn.CmdCopyBuffer(scb->real_cb, cb_buf->real_buf, dev->rast.xfb_state_buf, 1, &bc);
            }
        }
    }
    sm_cb_mark_xfer(scb);
    emit_compute_barrier(scb);
    scb->xfb_active = true;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdEndTransformFeedbackEXT(
        VkCommandBuffer cb, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
        const VkBuffer* pCounterBuffers, const VkDeviceSize* pCounterBufferOffsets) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    sm_flush_draw_batch(scb);
    auto* dev = scb->dev;
    if (pCounterBuffers) {
        emit_compute_barrier(scb);
        for (uint32_t i = 0; i < counterBufferCount; ++i) {
            uint32_t b = firstCounterBuffer + i;
            if (b >= 4u || pCounterBuffers[i] == VK_NULL_HANDLE) continue;
            auto* cb_buf = from_h<SmBuffer>(pCounterBuffers[i]);
            if (cb_buf && cb_buf->real_buf) {
                sm_bump_idx_cache_gen(dev, cb_buf);
                VkDeviceSize off = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
                VkBufferCopy bc{(VkDeviceSize)b * 4u, off, 4u};
                dev->fn.CmdCopyBuffer(scb->real_cb, dev->rast.xfb_state_buf, cb_buf->real_buf, 1, &bc);
            }
        }
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }
    scb->xfb_active = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirectByteCountEXT(
        VkCommandBuffer cb, uint32_t instanceCount, uint32_t firstInstance,
        VkBuffer counterBuffer, VkDeviceSize counterBufferOffset, uint32_t counterOffset, uint32_t vertexStride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !counterBuffer || instanceCount == 0 || vertexStride == 0) return;
    sm_flush_draw_batch(scb);
    auto* dev = scb->dev;
    auto* cb_buf = from_h<SmBuffer>(counterBuffer);
    if (!cb_buf || !cb_buf->real_buf) return;
    auto& S0 = dev->rast.slot(0u);
    uint32_t params[4] = { counterOffset, vertexStride, instanceCount, firstInstance };
    dev->fn.CmdUpdateBuffer(scb->real_cb, S0.ind_disp_buf, 4136u * 4u, 16u, params);
    sm_cb_mark_xfer(scb);
    emit_compute_barrier(scb);

    VkDescriptorSet ids = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        ids = dev->rast.ind_prep_ds[dev->rast.ind_cursor % dev->rast.ind_prep_ds.size()];
        dev->rast.ind_cursor++;
        VkBuffer ibufs[7] = { cb_buf->real_buf, dev->rast.vs_ubo_buf, S0.tile_count_buf, S0.ind_disp_buf, dev->rast.dummy_buf, dev->rast.dummy_buf, dev->rast.mega_meta_buf };
        VkDescriptorBufferInfo bi[7];
        VkWriteDescriptorSet ws[7];
        for (uint32_t k = 0; k < 7u; ++k) {
            bi[k] = {ibufs[k], 0, VK_WHOLE_SIZE};
            ws[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ids, k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[k]};
        }
        dev->fn.UpdateDescriptorSets(dev->real_dev, 7, ws, 0, nullptr);
    }
    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
        (uint32_t)(counterBufferOffset >> 2), 0u, 0u, 0u, 0u, 0u, 0u, 0xFFFFFFFFu, 0u, 0xFFFFFFFDu, 0xFFFFFFFFu
    };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &ids, 0, nullptr);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
    sm_cb_mark_comp(scb);
    emit_compute_barrier(scb);
    scb->comp_state_dirty = true;

    SmBuffer tmp_ind{};
    tmp_ind.real_buf = S0.ind_disp_buf;
    tmp_ind.size = 32768;
    sm_execute_draw_core(scb, 0, 1, 0, 0, 0, false, &tmp_ind, 4128u * 4u, nullptr, 0, 0);
}

// VK_KHR_synchronization2 / Vulkan 1.3 core (sanitizes all graphics stages -> COMPUTE on H20 qf[2]!)
static VKAPI_ATTR void VKAPI_CALL sm_CmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo* di) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::BARRIER; scb->sec_cmds.push_back(std::move(c)); return; }
    sm_flush_draw_batch(scb);
    SM_GRAPH("BAR2(cb=%p mb=%u bb=%u ib=%u img0=%p)",
             (void*)scb, di->memoryBarrierCount, di->bufferMemoryBarrierCount, di->imageMemoryBarrierCount,
             di->imageMemoryBarrierCount ? (void*)from_h<SmImage>(di->pImageMemoryBarriers[0].image) : nullptr);
    if (scb->in_render_pass) sm_sync_subpass_inputs(scb);
    std::vector<bool> synced_in_bar(di->imageMemoryBarrierCount, false);
    std::vector<bool> stn_synced_in_bar(di->imageMemoryBarrierCount, false);
    if (!scb->pending_syncs.empty()) {
        if (di->imageMemoryBarrierCount > 0) {
            SmSyncJob jobs[12];
            uint32_t njobs = 0;
            auto flush_jobs = [&]() { if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; } };
            for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
                const auto& b = di->pImageMemoryBarriers[i];
                auto* si = from_h<SmImage>(b.image);
                if (!si) continue;
                if (!sm_layout_needs_image_sync(b.newLayout) && b.oldLayout == b.newLayout) continue;
                if (sm_layout_needs_image_sync(b.newLayout)) {
                    for (auto& e : scb->pending_syncs) {
                        if (e.img != si || (!e.color && !e.stencil)) continue;
                        uint32_t mw = std::max(1u, si->extent.width >> e.mip), mh = std::max(1u, si->extent.height >> e.mip);
                        if (e.color && si->real_img && si->attach_buf) {
                            if (njobs >= 12) flush_jobs();
                            jobs[njobs++] = {si->attach_buf, si->real_img, mw, mh, e.mip, e.layer, b.newLayout, si->image_type == VK_IMAGE_TYPE_3D};
                            e.color = false;
                            synced_in_bar[i] = true;
                        }
                        if (e.stencil && si->real_stencil_img && si->stencil_buf) {
                            if (njobs >= 12) flush_jobs();
                            jobs[njobs++] = {si->stencil_buf, si->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                            e.stencil = false;
                            stn_synced_in_bar[i] = true;
                        }
                    }
                }
            }
            size_t w = 0;
            for (auto& e : scb->pending_syncs) if (e.color || e.stencil) scb->pending_syncs[w++] = e;
            scb->pending_syncs.resize(w);
            flush_jobs();
        }
        if (di->memoryBarrierCount > 0 && !scb->pending_syncs.empty()) {
            sm_flush_pending_syncs(scb);
        }
    }
    std::vector<VkMemoryBarrier> mbs;
    VkPipelineStageFlags srcS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    VkPipelineStageFlags dstS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    for (uint32_t i = 0; i < di->memoryBarrierCount; ++i) {
        mbs.push_back({VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       sanitize_access_mask2(di->pMemoryBarriers[i].srcAccessMask),
                       sanitize_access_mask2(di->pMemoryBarriers[i].dstAccessMask)});
    }
    std::vector<VkBufferMemoryBarrier> bbs;
    for (uint32_t i = 0; i < di->bufferMemoryBarrierCount; ++i) {
        const auto& b = di->pBufferMemoryBarriers[i];
        auto* sb = from_h<SmBuffer>(b.buffer);
        if (!sb || !sb->real_buf) continue;
        bbs.push_back({VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                       sanitize_access_mask2(b.srcAccessMask),
                       sanitize_access_mask2(b.dstAccessMask),
                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                       sb->real_buf, b.offset, b.size});
    }
    std::vector<VkImageMemoryBarrier> ibs;
    bool need_lin_mb = false;
    for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
        const auto& b = di->pImageMemoryBarriers[i];
        auto* si = from_h<SmImage>(b.image);
        if (!si || !si->real_img) continue;
        if (si->linear_aliased) {
            if (!si->real_layout_inited) {
                VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    sanitize_access_mask2(b.srcAccessMask), sanitize_access_mask2(b.dstAccessMask),
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, si->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ibs.push_back(imb);
                si->real_layout_inited = true;
            }
            need_lin_mb = true;
            continue;
        }
        VkImageSubresourceRange sr = b.subresourceRange;
        bool has_stn = si->has_stencil && si->real_stencil_img && (sr.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT);
        if (si->is_depth) sr.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageLayout oldL = synced_in_bar[i] ? sanitize_layout(b.newLayout) : sanitize_layout(b.oldLayout);
        si->real_layout_inited = true;
        VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                       sanitize_access_mask2(b.srcAccessMask),
                       sanitize_access_mask2(b.dstAccessMask),
                       oldL, sanitize_layout(b.newLayout),
                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, si->real_img, sr};
        ibs.push_back(imb);
        if (has_stn) {
            imb.image = si->real_stencil_img;
            imb.oldLayout = stn_synced_in_bar[i] ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : sanitize_layout(b.oldLayout);
            imb.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            ibs.push_back(imb);
        }
    }
    if (need_lin_mb) {
        if (mbs.empty() && bbs.empty() && ibs.empty()) {
            // v1.6 Coalesce redundant linear_aliased-only Sync2 barriers (preserve TRANSFER/HOST consumers!)
            bool dst_needs_xfer = false, dst_needs_host = false;
            for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
                VkPipelineStageFlags2 ds = di->pImageMemoryBarriers[i].dstStageMask;
                if (ds & (VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
                          VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
                          VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)) {
                    dst_needs_xfer = true;
                }
                if (ds & VK_PIPELINE_STAGE_2_HOST_BIT) dst_needs_host = true;
            }
            if (!dst_needs_host) {
                if (!dst_needs_xfer) {
                    if (!scb->cb_comp_for_comp && !scb->cb_xfer_dirty) return;
                    if (!scb->cb_xfer_dirty) { emit_pure_compute_barrier(scb); return; }
                    emit_compute_barrier(scb);
                    return;
                }
                if (!scb->cb_comp_for_comp && !scb->cb_comp_for_xfer && !scb->cb_xfer_dirty) return;
                emit_compute_barrier(scb);
                return;
            }
        }
        mbs.push_back({VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT});
    }
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb, srcS, dstS, di->dependencyFlags,
                                    (uint32_t)mbs.size(), mbs.data(),
                                    (uint32_t)bbs.size(), bbs.data(),
                                    (uint32_t)ibs.size(), ibs.data());
    if (!mbs.empty()) {
        VkAccessFlags cov_s = 0, cov_d = 0;
        for (const auto& m : mbs) { cov_s |= m.srcAccessMask; cov_d |= m.dstAccessMask; }
        if ((cov_s & VK_ACCESS_SHADER_WRITE_BIT) && (cov_d & VK_ACCESS_SHADER_READ_BIT) && (cov_d & VK_ACCESS_SHADER_WRITE_BIT))
            scb->cb_comp_for_comp = false;
        if ((cov_s & VK_ACCESS_SHADER_WRITE_BIT) && (cov_d & VK_ACCESS_TRANSFER_READ_BIT) && (cov_d & VK_ACCESS_TRANSFER_WRITE_BIT))
            scb->cb_comp_for_xfer = false;
        if ((cov_s & VK_ACCESS_TRANSFER_WRITE_BIT) &&
            (cov_d & VK_ACCESS_SHADER_READ_BIT) && (cov_d & VK_ACCESS_SHADER_WRITE_BIT) &&
            (cov_d & VK_ACCESS_TRANSFER_READ_BIT) && (cov_d & VK_ACCESS_TRANSFER_WRITE_BIT))
            scb->cb_xfer_dirty = false;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_QueueSubmit2(
        VkQueue queue, uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_sfence();
#endif
    auto* q = reinterpret_cast<SmQueue*>(queue);
    if (sm_graph_dump_active()) {
        for (uint32_t i = 0; i < count; ++i) {
            fprintf(stderr, "[SmGraph] SUBMIT2(sub=%u/%u ncb=%u wait=%u sig=%u fence=%p cbs=",
                    i, count, submits[i].commandBufferInfoCount, submits[i].waitSemaphoreInfoCount,
                    submits[i].signalSemaphoreInfoCount, (void*)fence);
            for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j)
                fprintf(stderr, "%s%p", j ? "," : "", (void*)submits[i].pCommandBufferInfos[j].commandBuffer);
            fprintf(stderr, ")\n");
        }
    }
    if (q->dev->fn.QueueSubmit2) {
        bool has_dag_segs = false;
        for (uint32_t i = 0; i < count && !has_dag_segs; ++i) {
            for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j) {
                if (!reinterpret_cast<SmCommandBuffer*>(submits[i].pCommandBufferInfos[j].commandBuffer)->dag_segs.empty()) {
                    has_dag_segs = true;
                    break;
                }
            }
        }
        if (has_dag_segs) {
            VkResult r = sm_dag_execute_submit2(q, count, submits, fence);
            if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
            return r;
        }
        // Forward directly to native vkQueueSubmit2 so 64-bit Timeline Semaphores & values work 100% natively!
        std::vector<VkSubmitInfo2> mod(count);
        std::vector<std::vector<VkSemaphoreSubmitInfo>> wsems(count), ssems(count);
        std::vector<std::vector<VkCommandBufferSubmitInfo>> cbs(count);
        for (uint32_t i = 0; i < count; ++i) {
            mod[i] = submits[i];
            if (submits[i].waitSemaphoreInfoCount > 0 && submits[i].pWaitSemaphoreInfos) {
                wsems[i].assign(submits[i].pWaitSemaphoreInfos, submits[i].pWaitSemaphoreInfos + submits[i].waitSemaphoreInfoCount);
                for (auto& ws : wsems[i]) ws.stageMask = sanitize_stage_mask2(ws.stageMask);
                mod[i].pWaitSemaphoreInfos = wsems[i].data();
            }
            if (submits[i].commandBufferInfoCount > 0 && submits[i].pCommandBufferInfos) {
                cbs[i].assign(submits[i].pCommandBufferInfos, submits[i].pCommandBufferInfos + submits[i].commandBufferInfoCount);
                for (auto& cb : cbs[i]) cb.commandBuffer = reinterpret_cast<SmCommandBuffer*>(cb.commandBuffer)->real_cb;
                mod[i].pCommandBufferInfos = cbs[i].data();
            }
            if (submits[i].signalSemaphoreInfoCount > 0 && submits[i].pSignalSemaphoreInfos) {
                ssems[i].assign(submits[i].pSignalSemaphoreInfos, submits[i].pSignalSemaphoreInfos + submits[i].signalSemaphoreInfoCount);
                for (auto& ss : ssems[i]) ss.stageMask = sanitize_stage_mask2(ss.stageMask);
                mod[i].pSignalSemaphoreInfos = ssems[i].data();
            }
        }
        VkResult r = VK_SUCCESS;
        {
            std::lock_guard<std::mutex> qlk(q->mtx);
            r = q->dev->fn.QueueSubmit2(q->real_q, count, mod.data(), fence);
        }
        if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
        SM_TRACE("QueueSubmit2(n=%u, cb0=%u, w0=%u, s0=%u, sval0=%llu, fence=%p) -> %d",
                 count, count ? submits[0].commandBufferInfoCount : 0,
                 count ? submits[0].waitSemaphoreInfoCount : 0,
                 count ? submits[0].signalSemaphoreInfoCount : 0,
                 (count && submits[0].signalSemaphoreInfoCount && submits[0].pSignalSemaphoreInfos) ? (unsigned long long)submits[0].pSignalSemaphoreInfos[0].value : 0ull,
                 (void*)fence, (int)r);
        if (r != VK_SUCCESS) fprintf(stderr, "[SmRast] ERROR: QueueSubmit2 returned %d\n", (int)r);
        return r;
    }
    // Fallback preserving Timeline Semaphore values via VkTimelineSemaphoreSubmitInfo
    std::vector<VkSubmitInfo> sis(count);
    std::vector<VkTimelineSemaphoreSubmitInfo> tsis(count);
    std::vector<std::vector<VkCommandBuffer>> cbs(count);
    std::vector<std::vector<VkSemaphore>> wsems(count), ssems(count);
    std::vector<std::vector<uint64_t>> wvals(count), svals(count);
    std::vector<std::vector<VkPipelineStageFlags>> wstages(count);
    for (uint32_t i = 0; i < count; ++i) {
        sis[i].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        tsis[i].sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        for (uint32_t j = 0; j < submits[i].waitSemaphoreInfoCount; ++j) {
            wsems[i].push_back(submits[i].pWaitSemaphoreInfos[j].semaphore);
            wvals[i].push_back(submits[i].pWaitSemaphoreInfos[j].value);
            wstages[i].push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j) {
            cbs[i].push_back(reinterpret_cast<SmCommandBuffer*>(submits[i].pCommandBufferInfos[j].commandBuffer)->real_cb);
        }
        for (uint32_t j = 0; j < submits[i].signalSemaphoreInfoCount; ++j) {
            ssems[i].push_back(submits[i].pSignalSemaphoreInfos[j].semaphore);
            svals[i].push_back(submits[i].pSignalSemaphoreInfos[j].value);
        }
        tsis[i].waitSemaphoreValueCount = (uint32_t)wvals[i].size();
        tsis[i].pWaitSemaphoreValues = wvals[i].data();
        tsis[i].signalSemaphoreValueCount = (uint32_t)svals[i].size();
        tsis[i].pSignalSemaphoreValues = svals[i].data();
        sis[i].pNext = &tsis[i];
        sis[i].waitSemaphoreCount = (uint32_t)wsems[i].size();
        sis[i].pWaitSemaphores = wsems[i].data();
        sis[i].pWaitDstStageMask = wstages[i].data();
        sis[i].commandBufferCount = (uint32_t)cbs[i].size();
        sis[i].pCommandBuffers = cbs[i].data();
        sis[i].signalSemaphoreCount = (uint32_t)ssems[i].size();
        sis[i].pSignalSemaphores = ssems[i].data();
    }
    return q->dev->fn.QueueSubmit(q->real_q, count, sis.data(), fence);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdPipelineBarrier(
        VkCommandBuffer cb, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS, VkDependencyFlags dep,
        uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
        uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::BARRIER; scb->sec_cmds.push_back(std::move(c)); return; }
    sm_flush_draw_batch(scb);
    if (scb->in_render_pass) sm_sync_subpass_inputs(scb);
    std::vector<bool> synced_in_bar(ibc, false);
    if (!scb->pending_syncs.empty()) {
        if (ibc > 0) {
            SmSyncJob jobs[12];
            uint32_t njobs = 0;
            auto flush_jobs = [&]() { if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; } };
            for (uint32_t i = 0; i < ibc; ++i) {
                const auto& b = ibs[i];
                auto* si = from_h<SmImage>(b.image);
                if (!si) continue;
                if (sm_layout_needs_image_sync(b.newLayout)) {
                    for (auto& e : scb->pending_syncs) {
                        if (e.img != si || (!e.color && !e.stencil)) continue;
                        uint32_t mw = std::max(1u, si->extent.width >> e.mip), mh = std::max(1u, si->extent.height >> e.mip);
                        if (e.color && si->real_img && si->attach_buf) {
                            if (njobs >= 12) flush_jobs();
                            jobs[njobs++] = {si->attach_buf, si->real_img, mw, mh, e.mip, e.layer, b.newLayout, si->image_type == VK_IMAGE_TYPE_3D};
                            e.color = false;
                            synced_in_bar[i] = true;
                        }
                        if (e.stencil && si->real_stencil_img && si->stencil_buf) {
                            if (njobs >= 12) flush_jobs();
                            jobs[njobs++] = {si->stencil_buf, si->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                            e.stencil = false;
                        }
                    }
                }
            }
            size_t w = 0;
            for (auto& e : scb->pending_syncs) if (e.color || e.stencil) scb->pending_syncs[w++] = e;
            scb->pending_syncs.resize(w);
            flush_jobs();
        }
        if (mbc > 0 && !scb->pending_syncs.empty()) {
            sm_flush_pending_syncs(scb);
        }
    }
    std::vector<VkMemoryBarrier> mmb(mbs, mbs + mbc);
    for (auto& b : mmb) { b.srcAccessMask = sanitize_access_mask(b.srcAccessMask); b.dstAccessMask = sanitize_access_mask(b.dstAccessMask); }
    std::vector<VkBufferMemoryBarrier> mbb(bbs, bbs + bbc);
    for (auto& b : mbb) {
        b.buffer = from_h<SmBuffer>(b.buffer)->real_buf;
        b.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
        b.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    }
    std::vector<VkImageMemoryBarrier> mib;
    mib.reserve(ibc * 2);
    bool need_lin_mb = false;
    for (uint32_t i = 0; i < ibc; ++i) {
        VkImageMemoryBarrier b = ibs[i];
        auto* si = from_h<SmImage>(b.image);
        if (si->linear_aliased) {
            if (!si->real_layout_inited) {
                b.image = si->real_img;
                b.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
                b.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                mib.push_back(b);
                si->real_layout_inited = true;
            }
            need_lin_mb = true;
            continue;
        }
        bool has_stn = si->has_stencil && si->real_stencil_img && (b.subresourceRange.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT);
        b.image = si->real_img;
        b.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
        b.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
        b.oldLayout = synced_in_bar[i] ? sanitize_layout(b.newLayout) : sanitize_layout(b.oldLayout);
        si->real_layout_inited = true;
        b.newLayout = sanitize_layout(b.newLayout);
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        if (si->is_depth) b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        mib.push_back(b);
        if (has_stn) {
            b.image = si->real_stencil_img;
            b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            mib.push_back(b);
        }
    }
    if (need_lin_mb) {
        VkPipelineStageFlags san_dst_c = sanitize_stage_mask(dstS);
        if (mmb.empty() && bbc == 0 && mib.empty() && !(san_dst_c & VK_PIPELINE_STAGE_HOST_BIT)) {
            // v1.6 Coalesce redundant linear_aliased-only barriers emitted by DXVK/apps!
            bool dst_needs_xfer = (san_dst_c & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u;
            if (!dst_needs_xfer) {
                if (!scb->cb_comp_for_comp && !scb->cb_xfer_dirty) return;
                if (!scb->cb_xfer_dirty) { emit_pure_compute_barrier(scb); return; }
                emit_compute_barrier(scb);
                return;
            }
            if (!scb->cb_comp_for_comp && !scb->cb_comp_for_xfer && !scb->cb_xfer_dirty) return;
            emit_compute_barrier(scb);
            return;
        }
        mmb.push_back({VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT});
    }
    VkPipelineStageFlags san_src = sanitize_stage_mask(srcS);
    VkPipelineStageFlags san_dst = sanitize_stage_mask(dstS);
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb, san_src, san_dst, dep,
                                    (uint32_t)mmb.size(), mmb.data(), bbc, mbb.data(), (uint32_t)mib.size(), mib.data());
    if (!mmb.empty()) {
        VkAccessFlags cov_s = 0, cov_d = 0;
        for (const auto& m : mmb) { cov_s |= m.srcAccessMask; cov_d |= m.dstAccessMask; }
        if ((san_src & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) && (san_dst & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) &&
            (cov_s & VK_ACCESS_SHADER_WRITE_BIT) && (cov_d & VK_ACCESS_SHADER_READ_BIT) && (cov_d & VK_ACCESS_SHADER_WRITE_BIT))
            scb->cb_comp_for_comp = false;
        if ((san_src & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) && (san_dst & VK_PIPELINE_STAGE_TRANSFER_BIT) &&
            (cov_s & VK_ACCESS_SHADER_WRITE_BIT) && (cov_d & VK_ACCESS_TRANSFER_READ_BIT) && (cov_d & VK_ACCESS_TRANSFER_WRITE_BIT))
            scb->cb_comp_for_xfer = false;
        if ((san_src & VK_PIPELINE_STAGE_TRANSFER_BIT) && (san_dst & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) && (san_dst & VK_PIPELINE_STAGE_TRANSFER_BIT) &&
            (cov_s & VK_ACCESS_TRANSFER_WRITE_BIT) &&
            (cov_d & VK_ACCESS_SHADER_READ_BIT) && (cov_d & VK_ACCESS_SHADER_WRITE_BIT) &&
            (cov_d & VK_ACCESS_TRANSFER_READ_BIT) && (cov_d & VK_ACCESS_TRANSFER_WRITE_BIT))
            scb->cb_xfer_dirty = false;
    }
}

// =============================================================================
// WSI Surface & Swapchain Implementation (XCB + Xlib -> Xvfb!)
// =============================================================================
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateXcbSurfaceKHR(VkInstance, const VkXcbSurfaceCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSurfaceKHR* out) {
    auto* s = new SmSurface();
    s->is_xcb = true; s->xcb_conn = ci->connection; s->xcb_win = ci->window;
    *out = to_h<VkSurfaceKHR>(s);
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateXlibSurfaceKHR(VkInstance, const VkXlibSurfaceCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSurfaceKHR* out) {
    auto* s = new SmSurface();
    s->is_xcb = false; s->xlib_dpy = ci->dpy; s->xlib_win = ci->window;
    *out = to_h<VkSurfaceKHR>(s);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroySurfaceKHR(VkInstance, VkSurfaceKHR s, const VkAllocationCallbacks*) {
    if (s) delete from_h<SmSurface>(s);
}
static VKAPI_ATTR VkBool32 VKAPI_CALL sm_GetPhysicalDeviceXcbPresentationSupportKHR(VkPhysicalDevice, uint32_t, xcb_connection_t*, xcb_visualid_t) {
    return VK_TRUE;
}
static VKAPI_ATTR VkBool32 VKAPI_CALL sm_GetPhysicalDeviceXlibPresentationSupportKHR(VkPhysicalDevice, uint32_t, Display*, VisualID) {
    return VK_TRUE;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32* sup) {
    *sup = VK_TRUE; return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice, VkSurfaceKHR s, VkSurfaceCapabilitiesKHR* cap) {
    auto* surf = from_h<SmSurface>(s);
    uint32_t w = 800, h = 600;
    if (surf && surf->is_xcb && surf->xcb_conn) {
        auto cookie = xcb_get_geometry(surf->xcb_conn, surf->xcb_win);
        if (auto* g = xcb_get_geometry_reply(surf->xcb_conn, cookie, nullptr)) {
            w = g->width; h = g->height; free(g);
        }
    } else if (surf && !surf->is_xcb && surf->xlib_dpy) {
        XWindowAttributes wa{};
        if (XGetWindowAttributes(surf->xlib_dpy, surf->xlib_win, &wa)) { w = wa.width; h = wa.height; }
    }
    memset(cap, 0, sizeof(*cap));
    cap->minImageCount = 2;
    cap->maxImageCount = 4;
    cap->currentExtent = {w, h};
    cap->minImageExtent = {1, 1};
    cap->maxImageExtent = {4096, 4096};
    cap->maxImageArrayLayers = 1;
    cap->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    cap->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    cap->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    // Do NOT advertise STORAGE_BIT on swapchain so DXVK Presenter uses Graphics/Transfer path -> SmRast attach_buf!
    cap->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkSurfaceFormatKHR* fmts) {
    static const VkSurfaceFormatKHR list[] = {
        { VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
        { VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
        { VK_FORMAT_B8G8R8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
        { VK_FORMAT_R8G8B8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
    };
    uint32_t n = 4;
    if (!fmts) { *count = n; return VK_SUCCESS; }
    uint32_t c = std::min(*count, n);
    memcpy(fmts, list, c * sizeof(VkSurfaceFormatKHR));
    *count = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkPresentModeKHR* modes) {
    static const VkPresentModeKHR list[] = { VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR };
    uint32_t n = 3;
    if (!modes) { *count = n; return VK_SUCCESS; }
    uint32_t c = std::min(*count, n);
    memcpy(modes, list, c * sizeof(VkPresentModeKHR));
    *count = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSwapchainKHR(VkDevice d, const VkSwapchainCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSwapchainKHR* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sc = new SmSwapchain();
    sc->dev = dev;
    sc->surface = from_h<SmSurface>(ci->surface);
    sc->format = ci->imageFormat;
    sc->extent = ci->imageExtent;

    uint32_t n = std::max(2u, ci->minImageCount);
    VkDeviceSize sz = (VkDeviceSize)sc->extent.width * sc->extent.height * 4;
    bool host_is_cached = false;
    for (uint32_t i = 0; i < n; ++i) {
        auto* img = new SmImage();
        img->format = sc->format;
        img->extent = {sc->extent.width, sc->extent.height, 1};
        img->usage = ci->imageUsage;
        img->is_swapchain = true;

        // Backing VkImage (MUTABLE_FORMAT for VK_KHR_swapchain_mutable_format UNORM/SRGB views!) + linear attach_buf + host staging
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_TYPE_2D, sc->format,
                              img->extent, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                              VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        dev->fn.CreateImage(dev->real_dev, &ici, nullptr, &img->real_img);
        VkMemoryRequirements mr{};
        dev->fn.GetImageMemoryRequirements(dev->real_dev, img->real_img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                 sm_find_mem_type(dev->pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &img->real_img_mem);
        dev->fn.BindImageMemory(dev->real_dev, img->real_img, img->real_img_mem, 0);

        sm_ensure_image_attach_buf(dev, img);
        VkBufferCreateInfo hbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        dev->fn.CreateBuffer(dev->real_dev, &hbci, nullptr, &img->host_buf);
        VkMemoryRequirements hmr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, img->host_buf, &hmr);
        // CRITICAL: Use HOST_CACHED (write-back system RAM, ~30 GB/s CPU read!) instead of uncached WC PCIe (~40 MB/s = 85ms/frame!)
        uint32_t host_mt = UINT32_MAX;
        VkMemoryPropertyFlags want_cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t m = 0; m < dev->pd->mem_props.memoryTypeCount; ++m) {
            if ((hmr.memoryTypeBits & (1u << m)) && ((dev->pd->mem_props.memoryTypes[m].propertyFlags & want_cached) == want_cached)) {
                host_mt = m; host_is_cached = true; break;
            }
        }
        if (host_mt == UINT32_MAX) {
            host_mt = sm_find_mem_type(dev->pd, hmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        VkMemoryAllocateInfo hmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, hmr.size, host_mt};
        dev->fn.AllocateMemory(dev->real_dev, &hmai, nullptr, &img->host_mem);
        dev->fn.BindBufferMemory(dev->real_dev, img->host_buf, img->host_mem, 0);
        dev->fn.MapMemory(dev->real_dev, img->host_mem, 0, sz, 0, &img->host_ptr);

        sc->images.push_back(img);
    }

    for (int p = 0; p < 2; ++p) {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, dev->pd->backend_compute_qf};
        dev->fn.CreateCommandPool(dev->real_dev, &cpci, nullptr, &sc->present_pools[p]);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, sc->present_pools[p], VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, &sc->present_cmds[p]);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        dev->fn.CreateFence(dev->real_dev, &fci, nullptr, &sc->present_fences[p]);
    }

    // Zero host staging buffers on CPU (never QueueWaitIdle during CreateSwapchain so vkd3d-proton timeline submits never deadlock!)
    for (auto* img : sc->images) {
        if (img->host_ptr) memset(img->host_ptr, 0, (size_t)sz);
    }

    fprintf(stderr, "[SmRast-WSI] Created swapchain %ux%u fmt=%d imgs=%u host_cached=%d\n",
            sc->extent.width, sc->extent.height, (int)sc->format, n, host_is_cached ? 1 : 0);
    fflush(stderr);
    *out = to_h<VkSwapchainKHR>(sc);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroySwapchainKHR(VkDevice d, VkSwapchainKHR s, const VkAllocationCallbacks*) {
    if (!s) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sc = from_h<SmSwapchain>(s);
    dev->fn.DeviceWaitIdle(dev->real_dev);
    sm_wsi_cleanup_swapchain(sc);
    for (int p = 0; p < 2; ++p) {
        if (sc->present_fences[p]) dev->fn.DestroyFence(dev->real_dev, sc->present_fences[p], nullptr);
        if (sc->present_pools[p]) dev->fn.DestroyCommandPool(dev->real_dev, sc->present_pools[p], nullptr);
    }
    for (auto* img : sc->images) sm_DestroyImage(d, to_h<VkImage>(img), nullptr);
    delete sc;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetSwapchainImagesKHR(VkDevice, VkSwapchainKHR s, uint32_t* count, VkImage* imgs) {
    auto* sc = from_h<SmSwapchain>(s);
    uint32_t n = (uint32_t)sc->images.size();
    if (!imgs) { *count = n; return VK_SUCCESS; }
    uint32_t c = std::min(*count, n);
    for (uint32_t i = 0; i < c; ++i) imgs[i] = to_h<VkImage>(sc->images[i]);
    *count = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_AcquireNextImageKHR(
        VkDevice d, VkSwapchainKHR s, uint64_t, VkSemaphore sem, VkFence fence, uint32_t* idx) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sc = from_h<SmSwapchain>(s);
    *idx = sc->next_image % (uint32_t)sc->images.size();
    sc->next_image++;
    // Signal semaphore/fence immediately via empty submit on compute queue so app sync never blocks!
    if (sem != VK_NULL_HANDLE || fence != VK_NULL_HANDLE) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 0, nullptr,
                        (sem != VK_NULL_HANDLE) ? 1u : 0u, (sem != VK_NULL_HANDLE) ? &sem : nullptr};
        std::lock_guard<std::mutex> qlk(dev->main_queue->mtx);
        dev->fn.QueueSubmit(dev->main_queue->real_q, 1, &si, fence);
    }
    SM_TRACE("AcquireNextImageKHR -> idx=%u sem=%p fence=%p", *idx, (void*)sem, (void*)fence);
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pi) {
    auto* q = reinterpret_cast<SmQueue*>(queue);
    // v0.9: Fuse waitSemaphores directly into the first swapchain's DMA QueueSubmit (eliminates 1 empty QueueSubmit/frame!)
    bool sem_fused = false;
    for (uint32_t i = 0; i < pi->swapchainCount; ++i) {
        auto* sc = from_h<SmSwapchain>(pi->pSwapchains[i]);
        uint32_t idx = pi->pImageIndices[i];
        if (idx < sc->images.size()) {
            uint32_t wc = (!sem_fused && pi->waitSemaphoreCount > 0 && pi->waitSemaphoreCount <= 8u) ? pi->waitSemaphoreCount : 0u;
            if (wc > 0) sem_fused = true;
            sm_wsi_blit_to_surface(sc, sc->images[idx], q, wc, wc ? pi->pWaitSemaphores : nullptr);
        }
        if (pi->pResults) pi->pResults[i] = VK_SUCCESS;
        SM_GRAPH("PRESENT");
        if (g_sm_xray_env) {
            if (g_sm_xray_frames.load(std::memory_order_relaxed) > 0) {
                int rem = g_sm_xray_frames.fetch_sub(1, std::memory_order_relaxed) - 1;
                {
                    std::lock_guard<std::mutex> qlk(q->mtx);
                    q->dev->fn.QueueWaitIdle(q->real_q);
                }
                sm_xray_gpu_dump(q->dev, rem <= 0);
                fprintf(stderr, "[SmXRay] === PRESENT FRAME #%llu (rem=%d) ===\n", (unsigned long long)sc->present_frames, rem);
                fflush(stderr);
            } else if (access("/tmp/smrast_xray.trigger", F_OK) == 0) {
                unlink("/tmp/smrast_xray.trigger");
                {
                    std::lock_guard<std::mutex> qlk(q->mtx);
                    q->dev->fn.QueueWaitIdle(q->real_q);
                }
                {
                    std::lock_guard<std::mutex> lk(g_xray_gpu.mtx);
                    g_xray_gpu.next_q = 0;
                    g_xray_gpu.dump_start_evt = 0;
                    g_xray_gpu.evts.clear();
                }
                g_sm_xray_frames.store(3, std::memory_order_relaxed);
            }
        }
    }
    if (!sem_fused && pi->waitSemaphoreCount > 0) {
        std::vector<VkPipelineStageFlags> st(pi->waitSemaphoreCount, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, pi->waitSemaphoreCount, pi->pWaitSemaphores, st.data()};
        std::lock_guard<std::mutex> qlk(q->mtx);
        q->dev->fn.QueueSubmit(q->real_q, 1, &si, VK_NULL_HANDLE);
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceCapabilities2KHR(
        VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* info, VkSurfaceCapabilities2KHR* caps) {
    return sm_GetPhysicalDeviceSurfaceCapabilitiesKHR(pd, info->surface, &caps->surfaceCapabilities);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceFormats2KHR(
        VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* info, uint32_t* count, VkSurfaceFormat2KHR* fmts) {
    if (!fmts) return sm_GetPhysicalDeviceSurfaceFormatsKHR(pd, info->surface, count, nullptr);
    std::vector<VkSurfaceFormatKHR> tmp(*count);
    VkResult r = sm_GetPhysicalDeviceSurfaceFormatsKHR(pd, info->surface, count, tmp.data());
    for (uint32_t i = 0; i < *count; ++i) {
        fmts[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
        fmts[i].surfaceFormat = tmp[i];
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceQueue2(VkDevice d, const VkDeviceQueueInfo2* info, VkQueue* q) {
    sm_GetDeviceQueue(d, info->queueFamilyIndex, info->queueIndex, q);
}
static VKAPI_ATTR void VKAPI_CALL sm_GetBufferMemoryRequirements2(VkDevice d, const VkBufferMemoryRequirementsInfo2* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(info->buffer);
    auto fn = (PFN_vkGetBufferMemoryRequirements2)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetBufferMemoryRequirements2");
    if (fn && sb) {
        VkBufferMemoryRequirementsInfo2 m = *info;
        m.buffer = sb->real_buf;
        fn(dev->real_dev, &m, mr);
        return;
    }
    sm_GetBufferMemoryRequirements(d, info->buffer, &mr->memoryRequirements);
}
static VKAPI_ATTR void VKAPI_CALL sm_GetImageMemoryRequirements2(VkDevice d, const VkImageMemoryRequirementsInfo2* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(info->image);
    auto fn = (PFN_vkGetImageMemoryRequirements2)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetImageMemoryRequirements2");
    if (fn && si) {
        VkImageMemoryRequirementsInfo2 m = *info;
        m.image = si->real_img;
        fn(dev->real_dev, &m, mr);
        if (si->linear_aliased && si->attach_buf) {
            VkMemoryRequirements bmr{};
            dev->fn.GetBufferMemoryRequirements(dev->real_dev, si->attach_buf, &bmr);
            if (bmr.size > mr->memoryRequirements.size) mr->memoryRequirements.size = bmr.size;
            if (bmr.alignment > mr->memoryRequirements.alignment) mr->memoryRequirements.alignment = bmr.alignment;
            if (mr->memoryRequirements.memoryTypeBits & bmr.memoryTypeBits)
                mr->memoryRequirements.memoryTypeBits &= bmr.memoryTypeBits;
            for (auto* n = reinterpret_cast<VkBaseOutStructure*>(mr->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
                    auto* dr = reinterpret_cast<VkMemoryDedicatedRequirements*>(n);
                    dr->prefersDedicatedAllocation = VK_FALSE;
                    dr->requiresDedicatedAllocation = VK_FALSE;
                }
            }
        }
        return;
    }
    sm_GetImageMemoryRequirements(d, info->image, &mr->memoryRequirements);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_BindBufferMemory2(VkDevice d, uint32_t count, const VkBindBufferMemoryInfo* infos) {
    for (uint32_t i = 0; i < count; ++i) {
        VkResult r = sm_BindBufferMemory(d, infos[i].buffer, infos[i].memory, infos[i].memoryOffset);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_BindImageMemory2(VkDevice d, uint32_t count, const VkBindImageMemoryInfo* infos) {
    for (uint32_t i = 0; i < count; ++i) {
        VkResult r = sm_BindImageMemory(d, infos[i].image, infos[i].memory, infos[i].memoryOffset);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetLineWidth(VkCommandBuffer cb, float w) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_LW; c.f[0] = w; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_line_width = true; scb->dyn_line_width = std::max(1.0f, w);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetLineStippleEXT(VkCommandBuffer cb, uint32_t factor, uint16_t pattern) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_LSTIP; c.u[0] = factor; c.u[1] = pattern;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    scb->has_dyn_line_stipple = true;
    scb->dyn_line_stipple_factor = std::clamp(factor, 1u, 256u);
    scb->dyn_line_stipple_pattern = pattern;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBias(VkCommandBuffer cb, float c, float cl, float sl) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd sc{}; sc.type = SmSecCmd::SET_DBIAS; sc.f[0] = c; sc.f[1] = cl; sc.f[2] = sl; scb->sec_cmds.push_back(std::move(sc)); return; }
    scb->has_dyn_depth_bias = true;
    scb->dyn_depth_bias_const = c;
    scb->dyn_depth_bias_clamp = cl;
    scb->dyn_depth_bias_slope = sl;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetBlendConstants(VkCommandBuffer cb, const float c[4]) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd sc{}; sc.type = SmSecCmd::SET_BCONST; for (int k = 0; k < 4; ++k) sc.f[k] = c[k]; scb->sec_cmds.push_back(std::move(sc)); return; }
    scb->has_dyn_blend_const = true;
    for (int k = 0; k < 4; ++k) scb->dyn_blend_const[k] = c[k];
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBounds(VkCommandBuffer cb, float minB, float maxB) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DB; c.f[0] = minB; c.f[1] = maxB; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_bounds = true;
    scb->dyn_min_depth_bounds = minB;
    scb->dyn_max_depth_bounds = maxB;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilCompareMask(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t cmpMask) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_SCMASK; c.u[0] = mask; c.u[1] = cmpMask; scb->sec_cmds.push_back(std::move(c)); return; }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_cmask[0] = true; scb->dyn_stencil_cmask[0] = cmpMask & 0xFFu; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_cmask[1] = true; scb->dyn_stencil_cmask[1] = cmpMask & 0xFFu; }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilWriteMask(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t wMask) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_SWMASK; c.u[0] = mask; c.u[1] = wMask; scb->sec_cmds.push_back(std::move(c)); return; }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_wmask[0] = true; scb->dyn_stencil_wmask[0] = wMask & 0xFFu; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_wmask[1] = true; scb->dyn_stencil_wmask[1] = wMask & 0xFFu; }
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilReference(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t ref) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_SREF; c.u[0] = mask; c.u[1] = ref; scb->sec_cmds.push_back(std::move(c)); return; }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_ref[0] = true; scb->dyn_stencil_ref[0] = ref & 0xFFu; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_ref[1] = true; scb->dyn_stencil_ref[1] = ref & 0xFFu; }
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDescriptorSetLayoutSupport(
        VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, VkDescriptorSetLayoutSupport* sup) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDescriptorSetLayoutSupport)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDescriptorSetLayoutSupport");
    if (!fn || !ci) { if (sup) sup->supported = VK_TRUE; return; }
    std::vector<VkDescriptorSetLayoutBinding> b(ci->bindingCount);
    for (uint32_t i = 0; i < ci->bindingCount; ++i) {
        b[i] = ci->pBindings[i];
        b[i].stageFlags = (VkShaderStageFlags)VK_SHADER_STAGE_COMPUTE_BIT;
        if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && b[i].descriptorCount > 1u)
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    VkDescriptorSetLayoutCreateInfo mci = *ci;
    mci.pBindings = b.data();
    fn(dev->real_dev, &mci, sup);
}
static VKAPI_ATTR void VKAPI_CALL sm_TrimCommandPool(VkDevice d, VkCommandPool p, VkCommandPoolTrimFlags f) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkTrimCommandPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkTrimCommandPool");
    if (fn) fn(dev->real_dev, p, f);
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceGroupPeerMemoryFeatures(
        VkDevice, uint32_t, uint32_t, uint32_t, VkPeerMemoryFeatureFlags* f) {
    if (f) *f = VK_PEER_MEMORY_FEATURE_COPY_SRC_BIT | VK_PEER_MEMORY_FEATURE_COPY_DST_BIT |
                VK_PEER_MEMORY_FEATURE_GENERIC_SRC_BIT | VK_PEER_MEMORY_FEATURE_GENERIC_DST_BIT;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDeviceMask(VkCommandBuffer, uint32_t) {}
static VKAPI_ATTR void VKAPI_CALL sm_CmdDispatchBase(VkCommandBuffer cb, uint32_t, uint32_t, uint32_t, uint32_t x, uint32_t y, uint32_t z) {
    sm_CmdDispatch(cb, x, y, z);
}
static VKAPI_ATTR uint64_t VKAPI_CALL sm_GetBufferOpaqueCaptureAddress(VkDevice d, const VkBufferDeviceAddressInfo* info) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetBufferOpaqueCaptureAddress)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetBufferOpaqueCaptureAddress");
    if (!fn || !info) return 0;
    VkBufferDeviceAddressInfo m = *info; m.buffer = from_h<SmBuffer>(info->buffer)->real_buf;
    return fn(dev->real_dev, &m);
}
static VKAPI_ATTR uint64_t VKAPI_CALL sm_GetDeviceMemoryOpaqueCaptureAddress(VkDevice d, const VkDeviceMemoryOpaqueCaptureAddressInfo* info) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceMemoryOpaqueCaptureAddress)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceMemoryOpaqueCaptureAddress");
    return (fn && info) ? fn(dev->real_dev, info) : 0;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageSparseMemoryRequirements(
        VkDevice d, const VkDeviceImageMemoryRequirements* info, uint32_t* count, VkSparseImageMemoryRequirements2* reqs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceImageSparseMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceImageSparseMemoryRequirements");
    if (fn && info && info->pCreateInfo) {
        VkImageCreateInfo ici = *info->pCreateInfo;
        ici.usage = (ici.usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT))
                  | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        if (is_depth_format(ici.format)) { ici.format = VK_FORMAT_R32_SFLOAT; ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT; ici.pNext = nullptr; ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT; }
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.queueFamilyIndexCount = 0; ici.pQueueFamilyIndices = nullptr;
        VkDeviceImageMemoryRequirements m = *info; m.pCreateInfo = &ici;
        fn(dev->real_dev, &m, count, reqs);
        return;
    }
    if (count) *count = 0;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreatePrivateDataSlot(VkDevice, const VkPrivateDataSlotCreateInfo*, const VkAllocationCallbacks*, VkPrivateDataSlot* out) {
    if (out) *out = (VkPrivateDataSlot)(uintptr_t)(new std::unordered_map<uint64_t, uint64_t>());
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyPrivateDataSlot(VkDevice, VkPrivateDataSlot s, const VkAllocationCallbacks*) {
    if (s) delete reinterpret_cast<std::unordered_map<uint64_t, uint64_t>*>((uintptr_t)s);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_SetPrivateData(VkDevice, VkObjectType, uint64_t obj, VkPrivateDataSlot s, uint64_t data) {
    if (s) (*reinterpret_cast<std::unordered_map<uint64_t, uint64_t>*>((uintptr_t)s))[obj] = data;
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetPrivateData(VkDevice, VkObjectType, uint64_t obj, VkPrivateDataSlot s, uint64_t* out) {
    if (!out) return;
    *out = 0;
    if (s) {
        auto* m = reinterpret_cast<std::unordered_map<uint64_t, uint64_t>*>((uintptr_t)s);
        auto it = m->find(obj);
        if (it != m->end()) *out = it->second;
    }
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_AcquireNextImage2KHR(VkDevice d, const VkAcquireNextImageInfoKHR* info, uint32_t* idx) {
    return sm_AcquireNextImageKHR(d, info->swapchain, info->timeout, info->semaphore, info->fence, idx);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSet2KHR(VkCommandBuffer cb, const VkPushDescriptorSetInfoKHR* info) {
    if (!info) return;
    if (info->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_VERTEX_BIT |
                            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                            VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT))
        sm_CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, info->layout, info->set, info->descriptorWriteCount, info->pDescriptorWrites);
    if (info->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
        sm_CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, info->layout, info->set, info->descriptorWriteCount, info->pDescriptorWrites);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSetWithTemplate2KHR(VkCommandBuffer cb, const VkPushDescriptorSetWithTemplateInfoKHR* info) {
    if (!info) return;
    sm_CmdPushDescriptorSetWithTemplateKHR(cb, info->descriptorUpdateTemplate, info->layout, info->set, info->pData);
}

static VKAPI_ATTR void VKAPI_CALL sm_CmdNextSubpass(VkCommandBuffer cb, VkSubpassContents) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    sm_resolve_subpass_attachments(scb);
    emit_compute_barrier(scb);
    if (scb->cur_rp && scb->cur_subpass + 1u < scb->cur_rp->subpasses.size()) {
        scb->cur_subpass++;
        const auto& sp = scb->cur_rp->subpasses[scb->cur_subpass];
        scb->cur_view_mask = sp.view_mask;
        sm_sync_subpass_inputs(scb);
    }
}

static void sm_replay_secondary_cb(SmCommandBuffer* primary, SmCommandBuffer* sec) {
    VkCommandBuffer pcb = reinterpret_cast<VkCommandBuffer>(primary);
    for (const auto& c : sec->sec_cmds) {
        switch (c.type) {
            case SmSecCmd::BIND_PIPE:
                sm_CmdBindPipeline(pcb, (VkPipelineBindPoint)c.u[0], (VkPipeline)(uintptr_t)c.h[0]); break;
            case SmSecCmd::BIND_DS:
                sm_CmdBindDescriptorSets(pcb, (VkPipelineBindPoint)c.u[0], (VkPipelineLayout)(uintptr_t)c.h[0],
                    c.u[1], c.u[2], c.blob.empty() ? nullptr : reinterpret_cast<const VkDescriptorSet*>(c.blob.data()),
                    (uint32_t)c.dyn_offs.size(), c.dyn_offs.empty() ? nullptr : c.dyn_offs.data()); break;
            case SmSecCmd::PUSH_CONST:
                sm_CmdPushConstants(pcb, (VkPipelineLayout)(uintptr_t)c.h[0], c.u[0], c.u[1], c.u[2],
                    c.blob.empty() ? nullptr : c.blob.data()); break;
            case SmSecCmd::SET_VP:
                sm_CmdSetViewport(pcb, c.u[0], c.u[1], reinterpret_cast<const VkViewport*>(c.blob.data())); break;
            case SmSecCmd::SET_SC:
                sm_CmdSetScissor(pcb, c.u[0], c.u[1], reinterpret_cast<const VkRect2D*>(c.blob.data())); break;
            case SmSecCmd::SET_CULL:
                sm_CmdSetCullMode(pcb, (VkCullModeFlags)c.u[0]); break;
            case SmSecCmd::SET_FF:
                sm_CmdSetFrontFace(pcb, (VkFrontFace)c.u[0]); break;
            case SmSecCmd::SET_TOPO:
                sm_CmdSetPrimitiveTopology(pcb, (VkPrimitiveTopology)c.u[0]); break;
            case SmSecCmd::SET_DTEST:
                sm_CmdSetDepthTestEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DWRITE:
                sm_CmdSetDepthWriteEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DOP:
                sm_CmdSetDepthCompareOp(pcb, (VkCompareOp)c.u[0]); break;
            case SmSecCmd::SET_DB_EN:
                sm_CmdSetDepthBoundsTestEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DB:
                sm_CmdSetDepthBounds(pcb, c.f[0], c.f[1]); break;
            case SmSecCmd::SET_STEST:
                sm_CmdSetStencilTestEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_SOP:
                sm_CmdSetStencilOp(pcb, c.u[0], (VkStencilOp)c.u[1], (VkStencilOp)c.u[2], (VkStencilOp)c.u[3], (VkCompareOp)c.u[4]); break;
            case SmSecCmd::SET_SREF:
                sm_CmdSetStencilReference(pcb, c.u[0], c.u[1]); break;
            case SmSecCmd::SET_SCMASK:
                sm_CmdSetStencilCompareMask(pcb, c.u[0], c.u[1]); break;
            case SmSecCmd::SET_SWMASK:
                sm_CmdSetStencilWriteMask(pcb, c.u[0], c.u[1]); break;
            case SmSecCmd::SET_DBIAS_EN:
                sm_CmdSetDepthBiasEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DBIAS:
                sm_CmdSetDepthBias(pcb, c.f[0], c.f[1], c.f[2]); break;
            case SmSecCmd::SET_RDISC:
                sm_CmdSetRasterizerDiscardEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_PREST:
                sm_CmdSetPrimitiveRestartEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_LW:
                sm_CmdSetLineWidth(pcb, c.f[0]); break;
            case SmSecCmd::SET_LSTIP:
                sm_CmdSetLineStippleEXT(pcb, c.u[0], (uint16_t)c.u[1]); break;
            case SmSecCmd::SET_BCONST:
                sm_CmdSetBlendConstants(pcb, c.f); break;
            case SmSecCmd::CLEAR_ATT: {
                const auto* atts = reinterpret_cast<const VkClearAttachment*>(c.blob.data());
                const auto* rects = reinterpret_cast<const VkClearRect*>(c.blob.data() + c.u[0] * sizeof(VkClearAttachment));
                sm_CmdClearAttachments(pcb, c.u[0], atts, c.u[1], rects); break;
            }
            case SmSecCmd::BARRIER:
                sm_flush_draw_batch(primary);
                if (primary->in_render_pass) sm_sync_subpass_inputs(primary);
                emit_compute_barrier(primary); break;
            case SmSecCmd::BEGIN_REND: {
                VkRenderingInfo ri{};
                size_t off = 0;
                memcpy(&ri, c.blob.data() + off, sizeof(VkRenderingInfo)); off += sizeof(VkRenderingInfo);
                ri.pNext = nullptr;
                uint32_t nc = c.u[0], has_dep = c.u[1], has_stn = c.u[2];
                ri.colorAttachmentCount = nc;
                ri.pColorAttachments = nc ? reinterpret_cast<const VkRenderingAttachmentInfo*>(c.blob.data() + off) : nullptr;
                off += nc * sizeof(VkRenderingAttachmentInfo);
                ri.pDepthAttachment = has_dep ? reinterpret_cast<const VkRenderingAttachmentInfo*>(c.blob.data() + off) : nullptr;
                off += has_dep * sizeof(VkRenderingAttachmentInfo);
                ri.pStencilAttachment = has_stn ? reinterpret_cast<const VkRenderingAttachmentInfo*>(c.blob.data() + off) : nullptr;
                sm_CmdBeginRendering(pcb, &ri); break;
            }
            case SmSecCmd::END_REND:
                sm_CmdEndRendering(pcb); break;
            case SmSecCmd::COPY_BUF_TO_IMG:
                sm_CmdCopyBufferToImage(pcb, (VkBuffer)(uintptr_t)c.h[0], (VkImage)(uintptr_t)c.h[1],
                    (VkImageLayout)c.u[0], c.u[1], reinterpret_cast<const VkBufferImageCopy*>(c.blob.data())); break;
            case SmSecCmd::COPY_IMG_TO_BUF:
                sm_CmdCopyImageToBuffer(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    (VkBuffer)(uintptr_t)c.h[1], c.u[1], reinterpret_cast<const VkBufferImageCopy*>(c.blob.data())); break;
            case SmSecCmd::BIND_VB: {
                const VkBuffer* bs = reinterpret_cast<const VkBuffer*>(c.blob.data());
                const VkDeviceSize* os = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + c.u[1] * sizeof(VkBuffer));
                sm_CmdBindVertexBuffers(pcb, c.u[0], c.u[1], bs, os); break;
            }
            case SmSecCmd::BIND_IB:
                sm_CmdBindIndexBuffer(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkIndexType)c.u[0]); break;
            case SmSecCmd::DRAW:
                sm_CmdDraw(pcb, c.u[0], c.u[1], c.u[2], c.u[3]); break;
            case SmSecCmd::DRAW_IDX:
                sm_CmdDrawIndexed(pcb, c.u[0], c.u[1], c.u[2], c.i[0], c.u[3]); break;
            case SmSecCmd::DRAW_IND:
                sm_CmdDrawIndirect(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.u[0], c.u[1]); break;
            case SmSecCmd::DRAW_IDX_IND:
                sm_CmdDrawIndexedIndirect(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.u[0], c.u[1]); break;
            case SmSecCmd::BEGIN_Q:
                sm_CmdBeginQuery(pcb, (VkQueryPool)(uintptr_t)c.h[0], c.u[0], c.u[1]); break;
            case SmSecCmd::END_Q:
                sm_CmdEndQuery(pcb, (VkQueryPool)(uintptr_t)c.h[0], c.u[0]); break;
            case SmSecCmd::DISPATCH:
                sm_CmdDispatch(pcb, c.u[0], c.u[1], c.u[2]); break;
            case SmSecCmd::DISPATCH_IND:
                sm_CmdDispatchIndirect(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0]); break;
            case SmSecCmd::COPY_BUF:
                sm_CmdCopyBuffer(pcb, (VkBuffer)(uintptr_t)c.h[0], (VkBuffer)(uintptr_t)c.h[1],
                    c.u[0], reinterpret_cast<const VkBufferCopy*>(c.blob.data())); break;
            default: break;
        }
    }
}

// =============================================================================
// Dispatch Table & Official Khronos Vulkan ICD Entry Points
// =============================================================================
static PFN_vkVoidFunction sm_lookup_fn(const char* name) {
    if (!name) return nullptr;
#define MAP(n) if (strcmp(name, "vk" #n) == 0) return (PFN_vkVoidFunction)sm_##n
    MAP(EnumerateInstanceExtensionProperties);
    MAP(EnumerateInstanceLayerProperties);
    MAP(EnumerateInstanceVersion);
    MAP(CreateInstance);
    MAP(DestroyInstance);
    MAP(EnumeratePhysicalDevices);
    MAP(EnumeratePhysicalDeviceGroups);
    MAP(GetPhysicalDeviceProperties);
    MAP(GetPhysicalDeviceProperties2);
    MAP(GetPhysicalDeviceFeatures);
    MAP(GetPhysicalDeviceFeatures2);
    MAP(GetPhysicalDeviceQueueFamilyProperties);
    MAP(GetPhysicalDeviceQueueFamilyProperties2);
    MAP(GetPhysicalDeviceMemoryProperties);
    MAP(GetPhysicalDeviceMemoryProperties2);
    MAP(GetPhysicalDeviceFormatProperties);
    MAP(GetPhysicalDeviceFormatProperties2);
    MAP(GetPhysicalDeviceImageFormatProperties);
    MAP(GetPhysicalDeviceImageFormatProperties2);
    MAP(GetPhysicalDeviceSparseImageFormatProperties);
    MAP(GetPhysicalDeviceSparseImageFormatProperties2);
    MAP(GetPhysicalDeviceExternalBufferProperties);
    MAP(GetPhysicalDeviceExternalFenceProperties);
    MAP(GetPhysicalDeviceExternalSemaphoreProperties);
    MAP(GetPhysicalDeviceToolProperties);
    MAP(EnumerateDeviceExtensionProperties);
    MAP(EnumerateDeviceLayerProperties);
    MAP(CreateDevice);
    MAP(DestroyDevice);
    MAP(GetDeviceQueue);
    MAP(GetDeviceQueue2);
    MAP(DeviceWaitIdle);
    MAP(QueueWaitIdle);
    MAP(QueueSubmit);
    MAP(AllocateMemory);
    MAP(FreeMemory);
    MAP(MapMemory);
    MAP(UnmapMemory);
    MAP(FlushMappedMemoryRanges);
    MAP(InvalidateMappedMemoryRanges);
    MAP(CreateBuffer);
    MAP(DestroyBuffer);
    MAP(GetBufferMemoryRequirements);
    MAP(GetBufferMemoryRequirements2);
    MAP(BindBufferMemory);
    MAP(BindBufferMemory2);
    MAP(CreateImage);
    MAP(DestroyImage);
    MAP(GetImageMemoryRequirements);
    MAP(GetImageMemoryRequirements2);
    MAP(BindImageMemory);
    MAP(BindImageMemory2);
    MAP(GetImageSubresourceLayout);
    MAP(CreateImageView);
    MAP(DestroyImageView);
    MAP(CreateSampler);
    MAP(DestroySampler);
    MAP(CreateShaderModule);
    MAP(DestroyShaderModule);
    MAP(CreateDescriptorSetLayout);
    MAP(DestroyDescriptorSetLayout);
    MAP(CreateDescriptorPool);
    MAP(DestroyDescriptorPool);
    MAP(ResetDescriptorPool);
    MAP(AllocateDescriptorSets);
    MAP(FreeDescriptorSets);
    MAP(UpdateDescriptorSets);
    MAP(CreatePipelineLayout);
    MAP(DestroyPipelineLayout);
    MAP(CreateRenderPass);
    MAP(CreateRenderPass2);
    MAP(DestroyRenderPass);
    MAP(CreateFramebuffer);
    MAP(DestroyFramebuffer);
    MAP(CreatePipelineCache);
    MAP(DestroyPipelineCache);
    MAP(GetPipelineCacheData);
    MAP(CreateComputePipelines);
    MAP(CreateGraphicsPipelines);
    MAP(DestroyPipeline);
    MAP(CreateCommandPool);
    MAP(DestroyCommandPool);
    MAP(ResetCommandPool);
    MAP(AllocateCommandBuffers);
    MAP(FreeCommandBuffers);
    MAP(BeginCommandBuffer);
    MAP(EndCommandBuffer);
    MAP(ResetCommandBuffer);
    MAP(CreateFence);
    MAP(DestroyFence);
    MAP(ResetFences);
    MAP(GetFenceStatus);
    MAP(WaitForFences);
    MAP(CreateSemaphore);
    MAP(DestroySemaphore);
    MAP(GetSemaphoreCounterValue);
    MAP(WaitSemaphores);
    MAP(SignalSemaphore);
    MAP(CreateEvent);
    MAP(DestroyEvent);
    MAP(GetEventStatus);
    MAP(SetEvent);
    MAP(ResetEvent);
    MAP(CreateQueryPool);
    MAP(DestroyQueryPool);
    MAP(GetQueryPoolResults);
    MAP(ResetQueryPool);
    MAP(CreateBufferView);
    MAP(DestroyBufferView);
    MAP(GetBufferDeviceAddress);
    MAP(CreateDescriptorUpdateTemplate);
    MAP(DestroyDescriptorUpdateTemplate);
    MAP(UpdateDescriptorSetWithTemplate);
    MAP(GetDeviceBufferMemoryRequirements);
    MAP(GetDeviceImageMemoryRequirements);
    MAP(QueueSubmit2);
    MAP(CmdResetQueryPool);
    MAP(CmdBeginQuery);
    MAP(CmdEndQuery);
    MAP(CmdWriteTimestamp);
    MAP(CmdWriteTimestamp2);
    MAP(CmdCopyQueryPoolResults);
    MAP(CmdCopyBuffer2);
    MAP(CmdCopyImage2);
    MAP(CmdCopyBufferToImage2);
    MAP(CmdCopyImageToBuffer2);
    MAP(CmdBlitImage2);
    MAP(CmdResolveImage);
    MAP(CmdResolveImage2);
    MAP(CmdClearAttachments);
    MAP(CmdDrawIndirect);
    MAP(CmdDrawIndexedIndirect);
    MAP(CmdDrawIndirectCount);
    MAP(CmdDrawIndexedIndirectCount);
    MAP(CmdSetEvent);
    MAP(CmdResetEvent);
    MAP(CmdWaitEvents);
    MAP(CmdSetEvent2);
    MAP(CmdResetEvent2);
    MAP(CmdWaitEvents2);
    MAP(CmdBeginQueryIndexedEXT);
    MAP(CmdEndQueryIndexedEXT);
    MAP(MergePipelineCaches);
    MAP(GetDeviceMemoryCommitment);
    MAP(GetRenderAreaGranularity);
    MAP(GetImageSparseMemoryRequirements);
    MAP(GetImageSparseMemoryRequirements2);
    MAP(QueueBindSparse);
    MAP(SetDebugUtilsObjectNameEXT);
    MAP(SetDebugUtilsObjectTagEXT);
    MAP(CmdBeginDebugUtilsLabelEXT);
    MAP(CmdEndDebugUtilsLabelEXT);
    MAP(CmdInsertDebugUtilsLabelEXT);
    MAP(QueueBeginDebugUtilsLabelEXT);
    MAP(QueueEndDebugUtilsLabelEXT);
    MAP(QueueInsertDebugUtilsLabelEXT);
    MAP(CreateDebugUtilsMessengerEXT);
    MAP(DestroyDebugUtilsMessengerEXT);
    MAP(SubmitDebugUtilsMessageEXT);
    MAP(CmdExecuteCommands);
    MAP(CmdBeginRenderPass);
    MAP(CmdBeginRenderPass2);
    MAP(CmdEndRenderPass);
    MAP(CmdEndRenderPass2);
    MAP(CmdNextSubpass);
    MAP(CmdNextSubpass2);
    MAP(CmdBeginRendering);
    MAP(CmdEndRendering);
    MAP(GetDescriptorSetLayoutSupport);
    MAP(TrimCommandPool);
    MAP(GetDeviceGroupPeerMemoryFeatures);
    MAP(CmdSetDeviceMask);
    MAP(CmdDispatchBase);
    MAP(GetBufferOpaqueCaptureAddress);
    MAP(GetDeviceMemoryOpaqueCaptureAddress);
    MAP(GetDeviceImageSparseMemoryRequirements);
    MAP(CreatePrivateDataSlot);
    MAP(DestroyPrivateDataSlot);
    MAP(SetPrivateData);
    MAP(GetPrivateData);
    MAP(AcquireNextImage2KHR);
    MAP(CmdPushDescriptorSet2KHR);
    MAP(CmdPushDescriptorSetWithTemplate2KHR);
    MAP(CmdBindPipeline);
    MAP(CmdBindDescriptorSets);
    MAP(CmdPushConstants);
    MAP(CmdPushDescriptorSetKHR);
    MAP(CmdPushDescriptorSetWithTemplateKHR);
    MAP(CmdBeginConditionalRenderingEXT);
    MAP(CmdEndConditionalRenderingEXT);
    MAP(CmdSetViewport);
    MAP(CmdSetViewportWithCount);
    MAP(CmdSetScissor);
    MAP(CmdSetScissorWithCount);
    MAP(CmdSetCullMode);
    MAP(CmdSetFrontFace);
    MAP(CmdSetPrimitiveTopology);
    MAP(CmdSetDepthTestEnable);
    MAP(CmdSetDepthWriteEnable);
    MAP(CmdSetDepthCompareOp);
    MAP(CmdSetDepthBoundsTestEnable);
    MAP(CmdSetStencilTestEnable);
    MAP(CmdSetStencilOp);
    MAP(CmdSetLineWidth);
    MAP(CmdSetDepthBias);
    MAP(CmdSetBlendConstants);
    MAP(CmdSetDepthBounds);
    MAP(CmdSetStencilCompareMask);
    MAP(CmdSetStencilWriteMask);
    MAP(CmdSetStencilReference);
    MAP(CmdBindVertexBuffers);
    MAP(CmdBindVertexBuffers2);
    MAP(CmdBindIndexBuffer);
    MAP(CmdDraw);
    MAP(CmdDrawIndexed);
    MAP(CmdDispatch);
    MAP(CmdDispatchIndirect);
    MAP(CmdCopyBuffer);
    MAP(CmdCopyImage);
    MAP(CmdCopyBufferToImage);
    MAP(CmdCopyImageToBuffer);
    MAP(CmdBlitImage);
    MAP(CmdFillBuffer);
    MAP(CmdUpdateBuffer);
    MAP(CmdClearColorImage);
    MAP(CmdClearDepthStencilImage);
    MAP(CmdPipelineBarrier);
    MAP(CmdPipelineBarrier2);
    MAP(CreateXcbSurfaceKHR);
    MAP(CreateXlibSurfaceKHR);
    MAP(DestroySurfaceKHR);
    MAP(GetPhysicalDeviceXcbPresentationSupportKHR);
    MAP(GetPhysicalDeviceXlibPresentationSupportKHR);
    MAP(GetPhysicalDeviceSurfaceSupportKHR);
    MAP(GetPhysicalDeviceSurfaceCapabilitiesKHR);
    MAP(GetPhysicalDeviceSurfaceCapabilities2KHR);
    MAP(GetPhysicalDeviceSurfaceFormatsKHR);
    MAP(GetPhysicalDeviceSurfaceFormats2KHR);
    MAP(GetPhysicalDeviceSurfacePresentModesKHR);
    MAP(CreateSwapchainKHR);
    MAP(DestroySwapchainKHR);
    MAP(GetSwapchainImagesKHR);
    MAP(AcquireNextImageKHR);
    MAP(QueuePresentKHR);
#undef MAP
    // Aliases for KHR physical device & device queries
    if (strcmp(name, "vkGetPhysicalDeviceProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceProperties2;
    if (strcmp(name, "vkGetPhysicalDeviceFeatures2KHR") == 0)   return (PFN_vkVoidFunction)sm_GetPhysicalDeviceFeatures2;
    if (strcmp(name, "vkGetPhysicalDeviceMemoryProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceMemoryProperties2;
    if (strcmp(name, "vkGetPhysicalDeviceQueueFamilyProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceQueueFamilyProperties2;
    if (strcmp(name, "vkGetPhysicalDeviceFormatProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceFormatProperties2;
    if (strcmp(name, "vkGetPhysicalDeviceImageFormatProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceImageFormatProperties2;
    if (strcmp(name, "vkGetPhysicalDeviceSparseImageFormatProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceSparseImageFormatProperties2;
    if (strcmp(name, "vkEnumeratePhysicalDeviceGroupsKHR") == 0) return (PFN_vkVoidFunction)sm_EnumeratePhysicalDeviceGroups;
    if (strcmp(name, "vkGetPhysicalDeviceExternalBufferPropertiesKHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceExternalBufferProperties;
    if (strcmp(name, "vkGetPhysicalDeviceExternalFencePropertiesKHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceExternalFenceProperties;
    if (strcmp(name, "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceExternalSemaphoreProperties;
    if (strcmp(name, "vkGetPhysicalDeviceToolPropertiesEXT") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceToolProperties;
    if (strcmp(name, "vkGetBufferMemoryRequirements2KHR") == 0) return (PFN_vkVoidFunction)sm_GetBufferMemoryRequirements2;
    if (strcmp(name, "vkGetImageMemoryRequirements2KHR") == 0) return (PFN_vkVoidFunction)sm_GetImageMemoryRequirements2;
    if (strcmp(name, "vkBindBufferMemory2KHR") == 0) return (PFN_vkVoidFunction)sm_BindBufferMemory2;
    if (strcmp(name, "vkBindImageMemory2KHR") == 0) return (PFN_vkVoidFunction)sm_BindImageMemory2;
    if (strcmp(name, "vkCreateRenderPass2KHR") == 0) return (PFN_vkVoidFunction)sm_CreateRenderPass2;
    if (strcmp(name, "vkCmdBeginRenderPass2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdBeginRenderPass2;
    if (strcmp(name, "vkCmdEndRenderPass2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdEndRenderPass2;
    if (strcmp(name, "vkCmdNextSubpass2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdNextSubpass2;
    if (strcmp(name, "vkCmdBeginRenderingKHR") == 0) return (PFN_vkVoidFunction)sm_CmdBeginRendering;
    if (strcmp(name, "vkCmdEndRenderingKHR") == 0) return (PFN_vkVoidFunction)sm_CmdEndRendering;
    if (strcmp(name, "vkCmdPipelineBarrier2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdPipelineBarrier2;
    if (strcmp(name, "vkQueueSubmit2KHR") == 0) return (PFN_vkVoidFunction)sm_QueueSubmit2;
    if (strcmp(name, "vkCmdSetCullModeEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetCullMode;
    if (strcmp(name, "vkCmdSetFrontFaceEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetFrontFace;
    if (strcmp(name, "vkCmdSetPrimitiveTopologyEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetPrimitiveTopology;
    if (strcmp(name, "vkCmdSetViewportWithCountEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetViewportWithCount;
    if (strcmp(name, "vkCmdSetScissorWithCountEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetScissorWithCount;
    if (strcmp(name, "vkCmdBindVertexBuffers2EXT") == 0) return (PFN_vkVoidFunction)sm_CmdBindVertexBuffers2;
    if (strcmp(name, "vkCmdSetDepthTestEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthTestEnable;
    if (strcmp(name, "vkCmdSetDepthWriteEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthWriteEnable;
    if (strcmp(name, "vkCmdSetDepthCompareOpEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthCompareOp;
    if (strcmp(name, "vkCmdSetDepthBoundsTestEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthBoundsTestEnable;
    if (strcmp(name, "vkCmdSetStencilTestEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetStencilTestEnable;
    if (strcmp(name, "vkCmdSetStencilOpEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetStencilOp;
    if (strcmp(name, "vkCmdSetRasterizerDiscardEnable") == 0 || strcmp(name, "vkCmdSetRasterizerDiscardEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetRasterizerDiscardEnable;
    if (strcmp(name, "vkCmdSetDepthBiasEnable") == 0 || strcmp(name, "vkCmdSetDepthBiasEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthBiasEnable;
    if (strcmp(name, "vkCmdSetPrimitiveRestartEnable") == 0 || strcmp(name, "vkCmdSetPrimitiveRestartEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetPrimitiveRestartEnable;
    if (strcmp(name, "vkCmdSetLineStippleEXT") == 0 || strcmp(name, "vkCmdSetLineStippleKHR") == 0) return (PFN_vkVoidFunction)sm_CmdSetLineStippleEXT;
    if (strcmp(name, "vkCmdBeginTransformFeedbackEXT") == 0) return (PFN_vkVoidFunction)sm_CmdBeginTransformFeedbackEXT;
    if (strcmp(name, "vkCmdEndTransformFeedbackEXT") == 0) return (PFN_vkVoidFunction)sm_CmdEndTransformFeedbackEXT;
    if (strcmp(name, "vkCmdBindTransformFeedbackBuffersEXT") == 0) return (PFN_vkVoidFunction)sm_CmdBindTransformFeedbackBuffersEXT;
    if (strcmp(name, "vkCmdDrawIndirectByteCountEXT") == 0) return (PFN_vkVoidFunction)sm_CmdDrawIndirectByteCountEXT;
    if (strcmp(name, "vkGetSemaphoreCounterValueKHR") == 0) return (PFN_vkVoidFunction)sm_GetSemaphoreCounterValue;
    if (strcmp(name, "vkWaitSemaphoresKHR") == 0) return (PFN_vkVoidFunction)sm_WaitSemaphores;
    if (strcmp(name, "vkSignalSemaphoreKHR") == 0) return (PFN_vkVoidFunction)sm_SignalSemaphore;
    if (strcmp(name, "vkGetBufferDeviceAddressKHR") == 0) return (PFN_vkVoidFunction)sm_GetBufferDeviceAddress;
    if (strcmp(name, "vkResetQueryPoolEXT") == 0) return (PFN_vkVoidFunction)sm_ResetQueryPool;
    if (strcmp(name, "vkCreateDescriptorUpdateTemplateKHR") == 0) return (PFN_vkVoidFunction)sm_CreateDescriptorUpdateTemplate;
    if (strcmp(name, "vkDestroyDescriptorUpdateTemplateKHR") == 0) return (PFN_vkVoidFunction)sm_DestroyDescriptorUpdateTemplate;
    if (strcmp(name, "vkUpdateDescriptorSetWithTemplateKHR") == 0) return (PFN_vkVoidFunction)sm_UpdateDescriptorSetWithTemplate;
    if (strcmp(name, "vkCmdCopyBuffer2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdCopyBuffer2;
    if (strcmp(name, "vkCmdCopyImage2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdCopyImage2;
    if (strcmp(name, "vkCmdCopyBufferToImage2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdCopyBufferToImage2;
    if (strcmp(name, "vkCmdCopyImageToBuffer2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdCopyImageToBuffer2;
    if (strcmp(name, "vkCmdBlitImage2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdBlitImage2;
    if (strcmp(name, "vkCmdResolveImage2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdResolveImage2;
    if (strcmp(name, "vkCmdWriteTimestamp2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdWriteTimestamp2;
    if (strcmp(name, "vkCmdDrawIndirectCountKHR") == 0) return (PFN_vkVoidFunction)sm_CmdDrawIndirectCount;
    if (strcmp(name, "vkCmdDrawIndexedIndirectCountKHR") == 0) return (PFN_vkVoidFunction)sm_CmdDrawIndexedIndirectCount;
    if (strcmp(name, "vkGetDeviceBufferMemoryRequirementsKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceBufferMemoryRequirements;
    if (strcmp(name, "vkGetDeviceImageMemoryRequirementsKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceImageMemoryRequirements;
    if (strcmp(name, "vkCmdSetEvent2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdSetEvent2;
    if (strcmp(name, "vkCmdResetEvent2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdResetEvent2;
    if (strcmp(name, "vkCmdWaitEvents2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdWaitEvents2;
    if (strcmp(name, "vkGetImageSparseMemoryRequirements2KHR") == 0) return (PFN_vkVoidFunction)sm_GetImageSparseMemoryRequirements2;
    if (strcmp(name, "vkCmdBindIndexBuffer2KHR") == 0 || strcmp(name, "vkCmdBindIndexBuffer2") == 0) return (PFN_vkVoidFunction)sm_CmdBindIndexBuffer2KHR;
    if (strcmp(name, "vkCmdBindDescriptorSets2KHR") == 0 || strcmp(name, "vkCmdBindDescriptorSets2") == 0) return (PFN_vkVoidFunction)sm_CmdBindDescriptorSets2KHR;
    if (strcmp(name, "vkCmdPushConstants2KHR") == 0 || strcmp(name, "vkCmdPushConstants2") == 0) return (PFN_vkVoidFunction)sm_CmdPushConstants2KHR;
    if (strcmp(name, "vkGetRenderingAreaGranularityKHR") == 0 || strcmp(name, "vkGetRenderingAreaGranularity") == 0) return (PFN_vkVoidFunction)sm_GetRenderingAreaGranularityKHR;
    if (strcmp(name, "vkGetImageSubresourceLayout2KHR") == 0 || strcmp(name, "vkGetImageSubresourceLayout2EXT") == 0 || strcmp(name, "vkGetImageSubresourceLayout2") == 0) return (PFN_vkVoidFunction)sm_GetImageSubresourceLayout2KHR;
    if (strcmp(name, "vkGetDeviceImageSubresourceLayoutKHR") == 0 || strcmp(name, "vkGetDeviceImageSubresourceLayout") == 0) return (PFN_vkVoidFunction)sm_GetDeviceImageSubresourceLayoutKHR;
    if (strcmp(name, "vkGetDescriptorSetLayoutSupportKHR") == 0) return (PFN_vkVoidFunction)sm_GetDescriptorSetLayoutSupport;
    if (strcmp(name, "vkTrimCommandPoolKHR") == 0) return (PFN_vkVoidFunction)sm_TrimCommandPool;
    if (strcmp(name, "vkGetDeviceGroupPeerMemoryFeaturesKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceGroupPeerMemoryFeatures;
    if (strcmp(name, "vkCmdSetDeviceMaskKHR") == 0) return (PFN_vkVoidFunction)sm_CmdSetDeviceMask;
    if (strcmp(name, "vkCmdDispatchBaseKHR") == 0) return (PFN_vkVoidFunction)sm_CmdDispatchBase;
    if (strcmp(name, "vkGetBufferOpaqueCaptureAddressKHR") == 0) return (PFN_vkVoidFunction)sm_GetBufferOpaqueCaptureAddress;
    if (strcmp(name, "vkGetDeviceMemoryOpaqueCaptureAddressKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceMemoryOpaqueCaptureAddress;
    if (strcmp(name, "vkGetDeviceImageSparseMemoryRequirementsKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceImageSparseMemoryRequirements;
    if (strcmp(name, "vkCreatePrivateDataSlotEXT") == 0) return (PFN_vkVoidFunction)sm_CreatePrivateDataSlot;
    if (strcmp(name, "vkDestroyPrivateDataSlotEXT") == 0) return (PFN_vkVoidFunction)sm_DestroyPrivateDataSlot;
    if (strcmp(name, "vkSetPrivateDataEXT") == 0) return (PFN_vkVoidFunction)sm_SetPrivateData;
    if (strcmp(name, "vkGetPrivateDataEXT") == 0) return (PFN_vkVoidFunction)sm_GetPrivateData;
    if (strcmp(name, "vkCmdPushDescriptorSet") == 0) return (PFN_vkVoidFunction)sm_CmdPushDescriptorSetKHR;
    if (strcmp(name, "vkCmdPushDescriptorSetWithTemplate") == 0) return (PFN_vkVoidFunction)sm_CmdPushDescriptorSetWithTemplateKHR;
    if (strcmp(name, "vkCmdPushDescriptorSet2") == 0) return (PFN_vkVoidFunction)sm_CmdPushDescriptorSet2KHR;
    if (strcmp(name, "vkCmdPushDescriptorSetWithTemplate2") == 0) return (PFN_vkVoidFunction)sm_CmdPushDescriptorSetWithTemplate2KHR;
    if (getenv("SMRAST_LOG_MISSING")) fprintf(stderr, "[SmRast] MISSING FN: %s\n", name);
    return nullptr;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL sm_GetDeviceProcAddr(VkDevice, const char* name) {
    if (strcmp(name, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)sm_GetDeviceProcAddr;
    return sm_lookup_fn(name);
}

SM_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance, const char* name) {
    if (!name) return nullptr;
    if (strcmp(name, "vkGetInstanceProcAddr") == 0) return (PFN_vkVoidFunction)vk_icdGetInstanceProcAddr;
    if (strcmp(name, "vkGetDeviceProcAddr") == 0)   return (PFN_vkVoidFunction)sm_GetDeviceProcAddr;
    return sm_lookup_fn(name);
}

SM_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetPhysicalDeviceProcAddr(VkInstance, const char* name) {
    return sm_lookup_fn(name);
}

SM_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t* pVersion) {
    if (*pVersion > 5) *pVersion = 5;
    return VK_SUCCESS;
}
