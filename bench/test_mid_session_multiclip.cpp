// bench/test_mid_session_multiclip.cpp
// Standalone Vulkan 1.2 headless GPU stress & 3-clip mid-session snapshot parity benchmark.
//
// Exercises in ONE single process across 3 distinct capture clips with mid-idle resource mutations:
//   - DEVICE_LOCAL + HOST_VISIBLE buffers
//   - Buffer Device Address (VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT + GL_EXT_buffer_reference)
//   - Aliased overlapping VkDeviceMemory (multiple VkBuffers at distinct & overlapping offsets)
//   - MSAA 4x color render target resolved to 1x image -> copied to headless VkSwapchainKHR
//   - MSAA 4x Depth+Stencil image (stencil mask write + depth/stencil test)
//   - 5-mip DEVICE_LOCAL texture uploaded via vkCmdCopyBufferToImage & sampled with explicit textureLod
//   - Timeline + Binary Semaphores (VkTimelineSemaphoreSubmitInfo + vkWaitSemaphores + WSI semaphores)
//   - DescriptorSet updates across dynamic resource destroy/recreate mutations while recording=0
//
// Build:
//   g++ -O2 -std=c++17 bench/test_mid_session_multiclip.cpp -o build/test_mid_session_multiclip -lvulkan -lm
//
// Run standalone (GPU smoke + GT PPMs):
//   ./build/test_mid_session_multiclip --base-dir /tmp/smrast_mc_test
//
// Run under SmRast CallLog mid-session snapshot layer:
//   VK_INSTANCE_LAYERS=VK_LAYER_SMRAST_calllog SMRAST_CALLLOG_DIR=/tmp/smrast_mc_test ./build/test_mid_session_multiclip --base-dir /tmp/smrast_mc_test

#include <dlfcn.h>
#include <vulkan/vulkan.h>

// Minimal Xlib ABI types for optional runtime dlopen("libX11.so.6") when DISPLAY is set
// (keeps link line strictly `-lvulkan -lm` with zero compile/link dependency on libX11!)
using XDisplayPtr = void*;
using XWindowId = unsigned long;
struct VkXlibSurfaceCreateInfoKHR_Min {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    XDisplayPtr dpy;
    XWindowId window;
};
using PFN_vkCreateXlibSurfaceKHR_Min = VkResult(VKAPI_PTR*)(VkInstance, const VkXlibSurfaceCreateInfoKHR_Min*, const VkAllocationCallbacks*, VkSurfaceKHR*);


#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

#define VK_CHK(expr)                                                                                 \
    do {                                                                                             \
        VkResult _r = (expr);                                                                        \
        if (_r != VK_SUCCESS) {                                                                      \
            std::fprintf(stderr, "[test_mid_session_multiclip] VK_CHK failed (%d) at %s:%d: %s\n",   \
                         static_cast<int>(_r), __FILE__, __LINE__, #expr);                           \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void mkdir_p(const std::string& path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1u) {
            (void)mkdir(cur.c_str(), 0755);
        }
    }
    if (!cur.empty()) (void)mkdir(cur.c_str(), 0755);
}

bool atomic_write_ctrl(const std::string& base_dir, const std::string& line) {
    mkdir_p(base_dir);
    const std::string req = base_dir + "/calllog.req";
    const std::string tmp = req + ".tmp." + std::to_string(static_cast<unsigned long long>(getpid()));
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const size_t n = std::fwrite(line.data(), 1u, line.size(), f);
    const bool ok = (n == line.size()) && (std::fflush(f) == 0) && (std::fclose(f) == 0);
    if (!ok || std::rename(tmp.c_str(), req.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

struct DirFootprint {
    uint64_t files = 0ull;
    uint64_t bytes = 0ull;
};

void scan_dir_footprint_rec(const std::string& root, const std::string& skip_prefix, DirFootprint& out) {
    DIR* d = opendir(root.c_str());
    if (!d) return;
    while (auto* e = readdir(d)) {
        const std::string nm(e->d_name);
        if (nm == "." || nm == "..") continue;
        const std::string full = root + "/" + nm;
        if (!skip_prefix.empty() && full == skip_prefix) continue;
        if (nm.rfind("calllog.req", 0) == 0) continue;
        struct stat st{};
        if (lstat(full.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            scan_dir_footprint_rec(full, skip_prefix, out);
        } else if (S_ISREG(st.st_mode)) {
            out.files++;
            out.bytes += static_cast<uint64_t>(st.st_size);
        }
    }
    closedir(d);
}

double current_rss_mb() {
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (!f) return 0.0;
    unsigned long size_pg = 0ul, rss_pg = 0ul;
    const int n = std::fscanf(f, "%lu %lu", &size_pg, &rss_pg);
    std::fclose(f);
    if (n != 2) return 0.0;
    const long pg = sysconf(_SC_PAGESIZE);
    return (static_cast<double>(rss_pg) * static_cast<double>(pg > 0 ? pg : 4096)) / (1024.0 * 1024.0);
}

bool write_ppm_rgba8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "P6\n%u %u\n255\n", w, h);
    std::vector<uint8_t> row(static_cast<size_t>(w) * 3u);
    for (uint32_t y = 0u; y < h; ++y) {
        const uint8_t* src = rgba + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
        for (uint32_t x = 0u; x < w; ++x) {
            row[static_cast<size_t>(x) * 3u + 0u] = src[static_cast<size_t>(x) * 4u + 0u];
            row[static_cast<size_t>(x) * 3u + 1u] = src[static_cast<size_t>(x) * 4u + 1u];
            row[static_cast<size_t>(x) * 3u + 2u] = src[static_cast<size_t>(x) * 4u + 2u];
        }
        if (std::fwrite(row.data(), 1u, row.size(), f) != row.size()) {
            std::fclose(f);
            return false;
        }
    }
    return std::fclose(f) == 0;
}

uint64_t fnv1a_rgba(const uint8_t* rgba, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(rgba[i]);
        h *= 1099511628211ull;
    }
    return h;
}

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    std::fprintf(stderr, "[test_mid_session_multiclip] No memory type bits=0x%x req=0x%x\n", bits, req);
    std::exit(4);
}

VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) {
    if (a <= 1u) return v;
    return (v + a - 1u) & ~(a - 1u);
}

VkShaderModule compile_glsl_module(VkDevice dev, const char* tag, const char* stage, const char* src) {
    const std::string pid_s = std::to_string(static_cast<unsigned long long>(getpid()));
    const std::string sp = "/tmp/smrast_mc_" + pid_s + "_" + tag + "." + stage;
    const std::string bp = sp + ".spv";
    {
        std::ofstream ofs(sp);
        ofs << src;
    }
    const std::string cmd = "glslangValidator --target-env vulkan1.2 -V \"" + sp + "\" -o \"" + bp + "\" >/dev/null";
    if (std::system(cmd.c_str()) != 0) {
        std::fprintf(stderr, "[test_mid_session_multiclip] glslangValidator failed for %s\n", sp.c_str());
        std::remove(sp.c_str());
        std::exit(3);
    }
    std::ifstream ifs(bp, std::ios::binary | std::ios::ate);
    const size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint32_t> words(sz / 4u);
    ifs.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(sz));
    ifs.close();
    std::remove(sp.c_str());
    std::remove(bp.c_str());

    VkShaderModuleCreateInfo ci{}; ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = words.size() * 4u;
    ci.pCode = words.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHK(vkCreateShaderModule(dev, &ci, nullptr, &mod));
    return mod;
}

// Shaders:
// 1) Stencil mask pass: draws a deterministic border-inset quad writing stencil=1 at depth=0.85
const char* kMaskVertGlsl = R"GLSL(
#version 450
layout(location = 0) out vec3 vBg;
void main() {
    vec2 pos[6] = vec2[6](
        vec2(-0.88, -0.88), vec2( 0.88, -0.88), vec2( 0.88,  0.88),
        vec2(-0.88, -0.88), vec2( 0.88,  0.88), vec2(-0.88,  0.88)
    );
    vec2 p = pos[gl_VertexIndex];
    gl_Position = vec4(p, 0.85, 1.0);
    vBg = vec3(0.08 + 0.06 * (p.x + 1.0), 0.10 + 0.05 * (p.y + 1.0), 0.14);
}
)GLSL";

const char* kMaskFragGlsl = R"GLSL(
#version 450
layout(location = 0) in vec3 vBg;
layout(location = 0) out vec4 oColor;
void main() {
    oColor = vec4(vBg, 1.0);
}
)GLSL";

// 2) Main BDA + SSBO + Mipmap pass: reads vertices from DEVICE_LOCAL BDA buffer, reads SSBO palette
//    bound from an aliased offset in the SAME VkDeviceMemory, and samples all 5 mips via textureLod!
const char* kMainVertGlsl = R"GLSL(
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

struct BdaVert {
    vec4 pos_uv;   // xy = pos, zw = uv
    vec4 col_lod;  // rgb = color, a = explicit mip lod (0..4)
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer VertBuf {
    BdaVert v[];
};

layout(set = 0, binding = 0) uniform FrameUbo {
    uint64_t bda_ptr;
    uint clip_id;
    uint frame_idx;
    float angle;
    float scale;
    vec4 tint;
} ubo;

layout(set = 0, binding = 1, std430) readonly buffer AliasSsbo {
    vec4 palette[4];
} ssbo;

layout(location = 0) out vec2 vUv;
layout(location = 1) out vec3 vCol;
layout(location = 2) out float vLod;

void main() {
    VertBuf vb = VertBuf(ubo.bda_ptr);
    BdaVert bv = vb.v[gl_VertexIndex];
    float c = cos(ubo.angle);
    float s = sin(ubo.angle);
    vec2 rp = vec2(bv.pos_uv.x * c - bv.pos_uv.y * s,
                   bv.pos_uv.x * s + bv.pos_uv.y * c) * ubo.scale;
    float z = 0.25 + 0.10 * float(gl_VertexIndex % 3);
    gl_Position = vec4(rp, z, 1.0);
    vUv = bv.pos_uv.zw;
    vec3 pal = ssbo.palette[gl_VertexIndex & 3].rgb;
    vCol = mix(bv.col_lod.rgb, pal, 0.35) * ubo.tint.rgb;
    vLod = bv.col_lod.a;
}
)GLSL";

const char* kMainFragGlsl = R"GLSL(
#version 450
layout(set = 0, binding = 2) uniform sampler2D uMipTex;
layout(location = 0) in vec2 vUv;
layout(location = 1) in vec3 vCol;
layout(location = 2) in float vLod;
layout(location = 0) out vec4 oColor;
void main() {
    vec4 texel = textureLod(uMipTex, vUv, vLod);
    oColor = vec4(clamp(texel.rgb * 0.65 + vCol * 0.35, 0.0, 1.0), 1.0);
}
)GLSL";

struct BdaVert {
    float x, y, u, v;
    float r, g, b, lod;
};

struct alignas(256) FrameUbo {
    uint64_t bda_ptr;
    uint32_t clip_id;
    uint32_t frame_idx;
    float angle;
    float scale;
    float pad0, pad1;
    float tint[4];
};

struct SsboPalette {
    float palette[4][4];
};

// Dynamic resource bundle destroyed & recreated from scratch during mid-idle mutations (Phase 2 & Phase 4)
struct PhaseResources {
    // Single aliased DEVICE_LOCAL VkDeviceMemory backing 3 VkBuffers (offset 0, offset 64KiB, overlapping offset 0 RO alias)
    VkDeviceMemory aliased_mem = VK_NULL_HANDLE;
    VkBuffer bda_vb = VK_NULL_HANDLE;
    VkBuffer ssbo_buf = VK_NULL_HANDLE;
    VkBuffer alias_ro_buf = VK_NULL_HANDLE;
    uint64_t bda_addr = 0ull;
    uint32_t vert_count = 0u;

    // 5-mip DEVICE_LOCAL texture
    VkImage tex_img = VK_NULL_HANDLE;
    VkDeviceMemory tex_mem = VK_NULL_HANDLE;
    VkImageView tex_view = VK_NULL_HANDLE;
    VkSampler tex_sampler = VK_NULL_HANDLE;
    uint32_t tex_mips = 5u;

    // Pipeline & DescriptorSet recreated per mutation phase
    VkPipeline main_pipe = VK_NULL_HANDLE;
    VkDescriptorPool ds_pool = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
};

struct VulkanApp {
    uint32_t W = 256u;
    uint32_t H = 256u;
    uint32_t gpu_idx = 0u;

    void* x11_lib = nullptr;
    XDisplayPtr x11_dpy = nullptr;
    XWindowId x11_win = 0ul;
    bool use_wsi = false;

    VkInstance inst = VK_NULL_HANDLE;
    VkSurfaceKHR surf = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};
    VkPhysicalDeviceProperties dev_props{};
    bool has_bda_capture_replay = false;
    uint32_t qfi = UINT32_MAX;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkFormat ds_fmt = VK_FORMAT_D24_UNORM_S8_UINT;

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    std::vector<VkImage> sc_imgs;
    std::vector<VkDeviceMemory> offscreen_sc_mems;
    uint32_t offscreen_ring_idx = 0u;

    // Persistent MSAA 4x color, MSAA 4x Depth+Stencil, 1x Resolve color
    VkImage msaa_col_img = VK_NULL_HANDLE;
    VkDeviceMemory msaa_col_mem = VK_NULL_HANDLE;
    VkImageView msaa_col_view = VK_NULL_HANDLE;

    VkImage msaa_ds_img = VK_NULL_HANDLE;
    VkDeviceMemory msaa_ds_mem = VK_NULL_HANDLE;
    VkImageView msaa_ds_view = VK_NULL_HANDLE;

    VkImage resolve_img = VK_NULL_HANDLE;
    VkDeviceMemory resolve_mem = VK_NULL_HANDLE;
    VkImageView resolve_view = VK_NULL_HANDLE;

    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipelineLayout mask_pipe_layout = VK_NULL_HANDLE;
    VkShaderModule mask_vs = VK_NULL_HANDLE;
    VkShaderModule mask_fs = VK_NULL_HANDLE;
    VkShaderModule main_vs = VK_NULL_HANDLE;
    VkShaderModule main_fs = VK_NULL_HANDLE;
    VkPipeline mask_pipe = VK_NULL_HANDLE;

    // Persistent HOST_VISIBLE dynamic UBO & readback buffer
    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    FrameUbo* ubo_ptr = nullptr;

    VkBuffer readback_buf = VK_NULL_HANDLE;
    VkDeviceMemory readback_mem = VK_NULL_HANDLE;
    uint8_t* readback_ptr = nullptr;
    bool readback_coherent = true;

    // Persistent staging buffer for uploads
    VkBuffer stg_buf = VK_NULL_HANDLE;
    VkDeviceMemory stg_mem = VK_NULL_HANDLE;
    uint8_t* stg_ptr = nullptr;
    VkDeviceSize stg_cap = 1024u * 1024u;

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer frame_cb = VK_NULL_HANDLE;
    VkCommandBuffer upload_cb = VK_NULL_HANDLE;

    // Binary + Timeline semaphores
    VkSemaphore img_avail_sem = VK_NULL_HANDLE;
    VkSemaphore render_done_sem = VK_NULL_HANDLE;
    VkSemaphore timeline_sem = VK_NULL_HANDLE;
    uint64_t timeline_val = 0ull;

    PhaseResources phase_res{};

    void create_buf(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                    VkBuffer& out_b, VkDeviceMemory& out_m, void** out_mapped = nullptr) {
        VkBufferCreateInfo ci{}; ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        ci.size = sz;
        ci.usage = usage;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHK(vkCreateBuffer(dev, &ci, nullptr, &out_b));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out_b, &mr);
        VkMemoryAllocateInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, props);
        VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &out_m));
        VK_CHK(vkBindBufferMemory(dev, out_b, out_m, 0));
        if (out_mapped) {
            VK_CHK(vkMapMemory(dev, out_m, 0, sz, 0, out_mapped));
        }
    }

    void create_img(uint32_t w, uint32_t h, uint32_t mips, VkSampleCountFlagBits samples,
                    VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags asp,
                    VkImage& out_im, VkDeviceMemory& out_m, VkImageView& out_v) {
        VkImageCreateInfo ci{}; ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1u};
        ci.mipLevels = mips;
        ci.arrayLayers = 1u;
        ci.samples = samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHK(vkCreateImage(dev, &ci, nullptr, &out_im));
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(dev, out_im, &mr);
        VkMemoryAllocateInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &out_m));
        VK_CHK(vkBindImageMemory(dev, out_im, out_m, 0));
        VkImageViewCreateInfo vci{}; vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = out_im;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = fmt;
        vci.subresourceRange = {asp, 0u, mips, 0u, 1u};
        VK_CHK(vkCreateImageView(dev, &vci, nullptr, &out_v));
    }

    void init() {
        VkApplicationInfo app{}; app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "smrast_mid_session_multiclip";
        app.apiVersion = VK_API_VERSION_1_2;

        // Probe available instance extensions
        uint32_t niext = 0u;
        VK_CHK(vkEnumerateInstanceExtensionProperties(nullptr, &niext, nullptr));
        std::vector<VkExtensionProperties> iext_props(niext);
        VK_CHK(vkEnumerateInstanceExtensionProperties(nullptr, &niext, iext_props.data()));
        auto has_iext = [&](const char* name) -> bool {
            for (const auto& ep : iext_props) {
                if (std::strcmp(ep.extensionName, name) == 0) return true;
            }
            return false;
        };

        // Try Xlib surface via runtime dlopen("libX11.so.6") when DISPLAY is set (works natively on NVIDIA + Xvfb!)
        bool try_xlib = false;
        const char* disp_env = std::getenv("DISPLAY");
        if (disp_env && *disp_env && has_iext(VK_KHR_SURFACE_EXTENSION_NAME) && has_iext("VK_KHR_xlib_surface")) {
            x11_lib = dlopen("libX11.so.6", RTLD_LAZY);
            if (x11_lib) {
                using PfnXOpenDisplay = XDisplayPtr(*)(const char*);
                using PfnXDefaultScreen = int(*)(XDisplayPtr);
                using PfnXRootWindow = XWindowId(*)(XDisplayPtr, int);
                using PfnXCreateSimpleWindow = XWindowId(*)(XDisplayPtr, XWindowId, int, int, unsigned int, unsigned int, unsigned int, unsigned long, unsigned long);
                using PfnXMapWindow = int(*)(XDisplayPtr, XWindowId);
                using PfnXSync = int(*)(XDisplayPtr, int);
                auto pOpen = reinterpret_cast<PfnXOpenDisplay>(dlsym(x11_lib, "XOpenDisplay"));
                auto pDefScr = reinterpret_cast<PfnXDefaultScreen>(dlsym(x11_lib, "XDefaultScreen"));
                auto pRoot = reinterpret_cast<PfnXRootWindow>(dlsym(x11_lib, "XRootWindow"));
                auto pCreate = reinterpret_cast<PfnXCreateSimpleWindow>(dlsym(x11_lib, "XCreateSimpleWindow"));
                auto pMap = reinterpret_cast<PfnXMapWindow>(dlsym(x11_lib, "XMapWindow"));
                auto pSync = reinterpret_cast<PfnXSync>(dlsym(x11_lib, "XSync"));
                if (pOpen && pDefScr && pRoot && pCreate && pMap && pSync) {
                    x11_dpy = pOpen(nullptr);
                    if (x11_dpy) {
                        const XWindowId root = pRoot(x11_dpy, pDefScr(x11_dpy));
                        x11_win = pCreate(x11_dpy, root, 0, 0, W, H, 0u, 0ul, 0ul);
                        pMap(x11_dpy, x11_win);
                        pSync(x11_dpy, 0);
                        try_xlib = true;
                    }
                }
            }
        }

        std::vector<const char*> iexts;
        if (try_xlib) {
            iexts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
            iexts.push_back("VK_KHR_xlib_surface");
        }
        VkInstanceCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        ici.enabledExtensionCount = static_cast<uint32_t>(iexts.size());
        ici.ppEnabledExtensionNames = iexts.empty() ? nullptr : iexts.data();
        VK_CHK(vkCreateInstance(&ici, nullptr, &inst));

        if (try_xlib) {
            auto pCreateXlib = reinterpret_cast<PFN_vkCreateXlibSurfaceKHR_Min>(
                vkGetInstanceProcAddr(inst, "vkCreateXlibSurfaceKHR"));
            if (pCreateXlib) {
                VkXlibSurfaceCreateInfoKHR_Min xsci{};
                xsci.sType = static_cast<VkStructureType>(1000004000); // VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR
                xsci.dpy = x11_dpy;
                xsci.window = x11_win;
                if (pCreateXlib(inst, &xsci, nullptr, &surf) == VK_SUCCESS) {
                    use_wsi = true;
                }
            }
        }

        uint32_t npd = 0u;
        VK_CHK(vkEnumeratePhysicalDevices(inst, &npd, nullptr));
        if (npd == 0u) {
            std::fprintf(stderr, "[test_mid_session_multiclip] No Vulkan physical devices found\n");
            std::exit(5);
        }
        std::vector<VkPhysicalDevice> pds(npd);
        VK_CHK(vkEnumeratePhysicalDevices(inst, &npd, pds.data()));
        // Prefer discrete GPU when gpu_idx == 0 (avoids llvmpipe ordering surprises)
        std::vector<VkPhysicalDevice> discrete_pds;
        for (VkPhysicalDevice cand : pds) {
            VkPhysicalDeviceProperties cp{};
            vkGetPhysicalDeviceProperties(cand, &cp);
            if (cp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) discrete_pds.push_back(cand);
        }
        if (!discrete_pds.empty()) {
            pd = discrete_pds[gpu_idx < discrete_pds.size() ? gpu_idx : 0u];
        } else {
            pd = pds[gpu_idx < npd ? gpu_idx : 0u];
        }
        vkGetPhysicalDeviceProperties(pd, &dev_props);
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);

        VkPhysicalDeviceVulkan12Features avail12{}; avail12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceFeatures2 avail2{}; avail2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2; avail2.pNext = &avail12;
        vkGetPhysicalDeviceFeatures2(pd, &avail2);
        if (!avail12.bufferDeviceAddress || !avail12.timelineSemaphore) {
            std::fprintf(stderr, "[test_mid_session_multiclip] Device lacks BDA or timelineSemaphore\n");
            std::exit(5);
        }
        has_bda_capture_replay = (avail12.bufferDeviceAddressCaptureReplay == VK_TRUE);

        // Select supported Depth+Stencil format
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(pd, VK_FORMAT_D24_UNORM_S8_UINT, &fp);
        if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0u) {
            ds_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
        } else {
            ds_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
        }

        uint32_t nqf = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qfp(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfp.data());
        for (uint32_t i = 0u; i < nqf; ++i) {
            if ((qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u) continue;
            if (use_wsi) {
                VkBool32 sup = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surf, &sup);
                if (sup != VK_TRUE) continue;
            }
            qfi = i;
            break;
        }
        if (qfi == UINT32_MAX && use_wsi) {
            // Standalone Xvfb without SMRAST_CALLLOG_HEADLESS_WSI=1: fall back cleanly to OffscreenRing
            use_wsi = false;
            for (uint32_t i = 0u; i < nqf; ++i) {
                if ((qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0u) { qfi = i; break; }
            }
        }
        if (qfi == UINT32_MAX) {
            std::fprintf(stderr, "[test_mid_session_multiclip] No suitable graphics queue family\n");
            std::exit(6);
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{}; qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfi;
        qci.queueCount = 1u;
        qci.pQueuePriorities = &prio;

        VkPhysicalDeviceVulkan12Features f12{}; f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.bufferDeviceAddress = VK_TRUE;
        f12.bufferDeviceAddressCaptureReplay = has_bda_capture_replay ? VK_TRUE : VK_FALSE;
        f12.timelineSemaphore = VK_TRUE;

        std::vector<const char*> dexts;
        if (use_wsi) dexts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        VkDeviceCreateInfo dci{}; dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO; dci.pNext = &f12;
        dci.queueCreateInfoCount = 1u;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(dexts.size());
        dci.ppEnabledExtensionNames = dexts.empty() ? nullptr : dexts.data();
        VK_CHK(vkCreateDevice(pd, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfi, 0u, &q);

        if (use_wsi) {
            VkSurfaceCapabilitiesKHR scaps{};
            VK_CHK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surf, &scaps));
            uint32_t min_cnt = std::max<uint32_t>(3u, scaps.minImageCount);
            if (scaps.maxImageCount > 0u && min_cnt > scaps.maxImageCount) min_cnt = scaps.maxImageCount;

            VkSwapchainCreateInfoKHR sci{}; sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
            sci.surface = surf;
            sci.minImageCount = min_cnt;
            sci.imageFormat = VK_FORMAT_R8G8B8A8_UNORM;
            sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
            sci.imageExtent = {W, H};
            sci.imageArrayLayers = 1u;
            sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
            sci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
            sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
            sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
            sci.clipped = VK_TRUE;
            VK_CHK(vkCreateSwapchainKHR(dev, &sci, nullptr, &swapchain));

            uint32_t nsc = 0u;
            VK_CHK(vkGetSwapchainImagesKHR(dev, swapchain, &nsc, nullptr));
            sc_imgs.resize(nsc);
            VK_CHK(vkGetSwapchainImagesKHR(dev, swapchain, &nsc, sc_imgs.data()));
        } else {
            // Pure headless offscreen 3-image ring (when DISPLAY is unset on NVIDIA)
            sc_imgs.resize(3u);
            offscreen_sc_mems.resize(3u);
            for (uint32_t i = 0u; i < 3u; ++i) {
                VkImageCreateInfo oci{}; oci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                oci.imageType = VK_IMAGE_TYPE_2D;
                oci.format = VK_FORMAT_R8G8B8A8_UNORM;
                oci.extent = {W, H, 1u};
                oci.mipLevels = 1u;
                oci.arrayLayers = 1u;
                oci.samples = VK_SAMPLE_COUNT_1_BIT;
                oci.tiling = VK_IMAGE_TILING_OPTIMAL;
                oci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                oci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                oci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VK_CHK(vkCreateImage(dev, &oci, nullptr, &sc_imgs[i]));
                VkMemoryRequirements omr{};
                vkGetImageMemoryRequirements(dev, sc_imgs[i], &omr);
                VkMemoryAllocateInfo oai{}; oai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                oai.allocationSize = omr.size;
                oai.memoryTypeIndex = find_mem_type(mp, omr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                VK_CHK(vkAllocateMemory(dev, &oai, nullptr, &offscreen_sc_mems[i]));
                VK_CHK(vkBindImageMemory(dev, sc_imgs[i], offscreen_sc_mems[i], 0u));
            }
        }

        // Create MSAA 4x color, MSAA 4x Depth+Stencil, 1x Resolve targets
        create_img(W, H, 1u, VK_SAMPLE_COUNT_4_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, msaa_col_img, msaa_col_mem, msaa_col_view);
        create_img(W, H, 1u, VK_SAMPLE_COUNT_4_BIT, ds_fmt,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, msaa_ds_img, msaa_ds_mem, msaa_ds_view);
        create_img(W, H, 1u, VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, resolve_img, resolve_mem, resolve_view);

        // RenderPass with MSAA 4x color + MSAA 4x Depth+Stencil + 1x Resolve attachment
        VkAttachmentDescription atts[3]{};
        atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        atts[0].samples = VK_SAMPLE_COUNT_4_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        atts[1].format = ds_fmt;
        atts[1].samples = VK_SAMPLE_COUNT_4_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        atts[2].format = VK_FORMAT_R8G8B8A8_UNORM;
        atts[2].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[2].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[2].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[2].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[2].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[2].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        VkAttachmentReference col_ref{0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference ds_ref{1u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkAttachmentReference res_ref{2u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};

        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1u;
        sub.pColorAttachments = &col_ref;
        sub.pResolveAttachments = &res_ref;
        sub.pDepthStencilAttachment = &ds_ref;

        VkSubpassDependency dep{};
        dep.srcSubpass = 0u;
        dep.dstSubpass = VK_SUBPASS_EXTERNAL;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

        VkRenderPassCreateInfo rpci{}; rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 3u;
        rpci.pAttachments = atts;
        rpci.subpassCount = 1u;
        rpci.pSubpasses = &sub;
        rpci.dependencyCount = 1u;
        rpci.pDependencies = &dep;
        VK_CHK(vkCreateRenderPass(dev, &rpci, nullptr, &rp));

        VkImageView fb_views[3] = {msaa_col_view, msaa_ds_view, resolve_view};
        VkFramebufferCreateInfo fbci{}; fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass = rp;
        fbci.attachmentCount = 3u;
        fbci.pAttachments = fb_views;
        fbci.width = W;
        fbci.height = H;
        fbci.layers = 1u;
        VK_CHK(vkCreateFramebuffer(dev, &fbci, nullptr, &fb));

        // DescriptorSetLayout & PipelineLayouts
        VkDescriptorSetLayoutBinding bindings[3]{};
        bindings[0] = {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
        bindings[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
        bindings[2] = {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{}; dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 3u;
        dslci.pBindings = bindings;
        VK_CHK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

        VkPipelineLayoutCreateInfo plci{}; plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &dsl;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pipe_layout));

        VkPipelineLayoutCreateInfo mplci{}; mplci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VK_CHK(vkCreatePipelineLayout(dev, &mplci, nullptr, &mask_pipe_layout));

        mask_vs = compile_glsl_module(dev, "mask_v", "vert", kMaskVertGlsl);
        mask_fs = compile_glsl_module(dev, "mask_f", "frag", kMaskFragGlsl);
        main_vs = compile_glsl_module(dev, "main_v", "vert", kMainVertGlsl);
        main_fs = compile_glsl_module(dev, "main_f", "frag", kMainFragGlsl);

        mask_pipe = create_pipeline(mask_vs, mask_fs, mask_pipe_layout, /*is_mask=*/true, /*clip_variant=*/0u);

        // Persistent HOST_VISIBLE UBO, readback buffer, staging buffer
        void* p_ubo = nullptr;
        create_buf(sizeof(FrameUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   ubo_buf, ubo_mem, &p_ubo);
        ubo_ptr = reinterpret_cast<FrameUbo*>(p_ubo);

        void* p_rb = nullptr;
        {
            const VkDeviceSize rbsz = static_cast<VkDeviceSize>(W) * H * 4u;
            VkBufferCreateInfo rci{}; rci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            rci.size = rbsz;
            rci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            rci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VK_CHK(vkCreateBuffer(dev, &rci, nullptr, &readback_buf));
            VkMemoryRequirements rmr{};
            vkGetBufferMemoryRequirements(dev, readback_buf, &rmr);
            uint32_t rmt = UINT32_MAX;
            for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
                const VkMemoryPropertyFlags pf = mp.memoryTypes[i].propertyFlags;
                if ((rmr.memoryTypeBits & (1u << i)) != 0u &&
                    (pf & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
                    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
                    rmt = i;
                    readback_coherent = (pf & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;
                    break;
                }
            }
            if (rmt == UINT32_MAX) {
                rmt = find_mem_type(mp, rmr.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                readback_coherent = true;
            }
            VkMemoryAllocateInfo rai{}; rai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            rai.allocationSize = rmr.size;
            rai.memoryTypeIndex = rmt;
            VK_CHK(vkAllocateMemory(dev, &rai, nullptr, &readback_mem));
            VK_CHK(vkBindBufferMemory(dev, readback_buf, readback_mem, 0u));
            VK_CHK(vkMapMemory(dev, readback_mem, 0u, rbsz, 0u, &p_rb));
        }
        readback_ptr = reinterpret_cast<uint8_t*>(p_rb);

        void* p_stg = nullptr;
        create_buf(stg_cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   stg_buf, stg_mem, &p_stg);
        stg_ptr = reinterpret_cast<uint8_t*>(p_stg);

        // Command pool & buffers
        VkCommandPoolCreateInfo cpci{}; cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfi;
        VK_CHK(vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool));

        VkCommandBufferAllocateInfo cbai{}; cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 2u;
        VkCommandBuffer cbs[2]{};
        VK_CHK(vkAllocateCommandBuffers(dev, &cbai, cbs));
        frame_cb = cbs[0];
        upload_cb = cbs[1];

        // Binary & Timeline semaphores
        VkSemaphoreCreateInfo bsci{}; bsci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VK_CHK(vkCreateSemaphore(dev, &bsci, nullptr, &img_avail_sem));
        VK_CHK(vkCreateSemaphore(dev, &bsci, nullptr, &render_done_sem));

        VkSemaphoreTypeCreateInfo tsti{}; tsti.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        tsti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        tsti.initialValue = 0ull;
        VkSemaphoreCreateInfo tsci{}; tsci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO; tsci.pNext = &tsti;
        VK_CHK(vkCreateSemaphore(dev, &tsci, nullptr, &timeline_sem));
    }

    VkPipeline create_pipeline(VkShaderModule vs, VkShaderModule fs, VkPipelineLayout layout,
                               bool is_mask, uint32_t clip_variant) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vi{}; vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia{}; ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkViewport vp{0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{}; vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1u;
        vps.pViewports = &vp;
        vps.scissorCount = 1u;
        vps.pScissors = &sc;

        VkPipelineRasterizationStateCreateInfo rs{}; rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = (clip_variant == 2u) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{}; ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_4_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{}; ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = is_mask ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_LESS;
        ds.stencilTestEnable = VK_TRUE;
        if (is_mask) {
            ds.front.failOp = VK_STENCIL_OP_REPLACE;
            ds.front.passOp = VK_STENCIL_OP_REPLACE;
            ds.front.depthFailOp = VK_STENCIL_OP_REPLACE;
            ds.front.compareOp = VK_COMPARE_OP_ALWAYS;
            ds.front.compareMask = 0xFFu;
            ds.front.writeMask = 0xFFu;
            ds.front.reference = 1u;
        } else {
            ds.front.failOp = VK_STENCIL_OP_KEEP;
            ds.front.passOp = VK_STENCIL_OP_KEEP;
            ds.front.depthFailOp = VK_STENCIL_OP_KEEP;
            ds.front.compareOp = VK_COMPARE_OP_EQUAL;
            ds.front.compareMask = 0xFFu;
            ds.front.writeMask = 0x00u;
            ds.front.reference = 1u;
        }
        ds.back = ds.front;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{}; cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1u;
        cb.pAttachments = &cba;

        VkGraphicsPipelineCreateInfo pci{}; pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pci.stageCount = 2u;
        pci.pStages = stages;
        pci.pVertexInputState = &vi;
        pci.pInputAssemblyState = &ia;
        pci.pViewportState = &vps;
        pci.pRasterizationState = &rs;
        pci.pMultisampleState = &ms;
        pci.pDepthStencilState = &ds;
        pci.pColorBlendState = &cb;
        pci.layout = layout;
        pci.renderPass = rp;
        pci.subpass = 0u;

        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1u, &pci, nullptr, &pipe));
        return pipe;
    }

    void destroy_phase_resources() {
        VK_CHK(vkDeviceWaitIdle(dev));
        auto& pr = phase_res;
        if (pr.ds_pool) vkDestroyDescriptorPool(dev, pr.ds_pool, nullptr);
        if (pr.main_pipe) vkDestroyPipeline(dev, pr.main_pipe, nullptr);
        if (pr.tex_sampler) vkDestroySampler(dev, pr.tex_sampler, nullptr);
        if (pr.tex_view) vkDestroyImageView(dev, pr.tex_view, nullptr);
        if (pr.tex_img) vkDestroyImage(dev, pr.tex_img, nullptr);
        if (pr.tex_mem) vkFreeMemory(dev, pr.tex_mem, nullptr);
        if (pr.alias_ro_buf) vkDestroyBuffer(dev, pr.alias_ro_buf, nullptr);
        if (pr.ssbo_buf) vkDestroyBuffer(dev, pr.ssbo_buf, nullptr);
        if (pr.bda_vb) vkDestroyBuffer(dev, pr.bda_vb, nullptr);
        if (pr.aliased_mem) vkFreeMemory(dev, pr.aliased_mem, nullptr);
        pr = {};
    }

    void build_phase_resources(uint32_t clip_id) {
        auto& pr = phase_res;
        // 1. Build clip-distinct geometry (using all 5 mip LODs 0..4 across distinct triangles!)
        std::vector<BdaVert> verts;
        const uint32_t sectors = (clip_id == 1u) ? 5u : (clip_id == 2u ? 7u : 9u);
        const float r_outer = (clip_id == 1u) ? 0.80f : (clip_id == 2u ? 0.74f : 0.84f);
        const float r_inner = (clip_id == 1u) ? 0.18f : (clip_id == 2u ? 0.30f : 0.24f);
        for (uint32_t s = 0u; s < sectors; ++s) {
            const float a0 = (2.0f * 3.14159265f * static_cast<float>(s)) / static_cast<float>(sectors);
            const float a1 = (2.0f * 3.14159265f * static_cast<float>(s + 1u)) / static_cast<float>(sectors);
            const float am = 0.5f * (a0 + a1);
            const float lod = static_cast<float>(s % 5u);
            const float cr = (clip_id == 1u) ? 0.95f : (clip_id == 2u ? 0.20f : 0.85f);
            const float cg = (clip_id == 1u) ? 0.35f : (clip_id == 2u ? 0.90f : 0.80f);
            const float cb = (clip_id == 1u) ? 0.20f : (clip_id == 2u ? 0.95f : 0.15f);
            verts.push_back({std::cos(am) * r_inner, std::sin(am) * r_inner, 0.5f, 0.5f, cr, cg, cb, lod});
            verts.push_back({std::cos(a0) * r_outer, std::sin(a0) * r_outer, 0.0f, 1.0f, 1.0f - cr, cg, 0.8f, lod});
            verts.push_back({std::cos(a1) * r_outer, std::sin(a1) * r_outer, 1.0f, 0.0f, cr, 1.0f - cg, cb, lod});
        }
        pr.vert_count = static_cast<uint32_t>(verts.size());

        SsboPalette pal{};
        for (int i = 0; i < 4; ++i) {
            pal.palette[i][0] = (clip_id == 1u) ? (0.9f - 0.15f * i) : (clip_id == 2u ? (0.15f + 0.2f * i) : (0.8f - 0.1f * i));
            pal.palette[i][1] = (clip_id == 1u) ? (0.25f + 0.18f * i) : (clip_id == 2u ? (0.9f - 0.12f * i) : (0.85f - 0.18f * i));
            pal.palette[i][2] = (clip_id == 1u) ? (0.20f + 0.15f * i) : (clip_id == 2u ? (0.85f - 0.1f * i) : (0.25f + 0.2f * i));
            pal.palette[i][3] = 1.0f;
        }

        // 2. Create 3 VkBuffers backed by ONE aliased overlapping DEVICE_LOCAL VkDeviceMemory:
        //    - bda_vb       @ offset 0
        //    - alias_ro_buf @ offset 0 (OVERLAPPING read-only alias of bda_vb!)
        //    - ssbo_buf     @ offset 65536 (distinct offset in the SAME VkDeviceMemory!)
        const VkDeviceSize vb_bytes = align_up(verts.size() * sizeof(BdaVert), 256u);
        const VkDeviceSize ssbo_bytes = align_up(sizeof(SsboPalette), 256u);

        VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        bci.size = vb_bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (has_bda_capture_replay) bci.flags = VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        VK_CHK(vkCreateBuffer(dev, &bci, nullptr, &pr.bda_vb));

        VkBufferCreateInfo rci{}; rci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        rci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        rci.size = vb_bytes;
        rci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VK_CHK(vkCreateBuffer(dev, &rci, nullptr, &pr.alias_ro_buf));

        VkBufferCreateInfo sci{}; sci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        sci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        sci.size = ssbo_bytes;
        sci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHK(vkCreateBuffer(dev, &sci, nullptr, &pr.ssbo_buf));

        VkMemoryRequirements mr_vb{}, mr_ro{}, mr_ssbo{};
        vkGetBufferMemoryRequirements(dev, pr.bda_vb, &mr_vb);
        vkGetBufferMemoryRequirements(dev, pr.alias_ro_buf, &mr_ro);
        vkGetBufferMemoryRequirements(dev, pr.ssbo_buf, &mr_ssbo);

        const uint32_t common_bits = mr_vb.memoryTypeBits & mr_ro.memoryTypeBits & mr_ssbo.memoryTypeBits;
        const VkDeviceSize ssbo_off = align_up(std::max<VkDeviceSize>(65536u, mr_vb.size), mr_ssbo.alignment);
        const VkDeviceSize total_alias_sz = align_up(ssbo_off + mr_ssbo.size, 65536u);

        VkMemoryAllocateFlagsInfo afi{}; afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
                    (has_bda_capture_replay ? static_cast<VkMemoryAllocateFlags>(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) : 0u);
        VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; mai.pNext = &afi;
        mai.allocationSize = total_alias_sz;
        mai.memoryTypeIndex = find_mem_type(mp, common_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHK(vkAllocateMemory(dev, &mai, nullptr, &pr.aliased_mem));

        VK_CHK(vkBindBufferMemory(dev, pr.bda_vb, pr.aliased_mem, 0u));
        VK_CHK(vkBindBufferMemory(dev, pr.alias_ro_buf, pr.aliased_mem, 0u));
        VK_CHK(vkBindBufferMemory(dev, pr.ssbo_buf, pr.aliased_mem, ssbo_off));

        VkBufferDeviceAddressInfo dai{}; dai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        dai.buffer = pr.bda_vb;
        pr.bda_addr = vkGetBufferDeviceAddress(dev, &dai);

        // 3. Create brand-new 5-mip 64x64 DEVICE_LOCAL texture + view + sampler
        constexpr uint32_t TW = 64u, TH = 64u, TMIPS = 5u;
        pr.tex_mips = TMIPS;
        create_img(TW, TH, TMIPS, VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, pr.tex_img, pr.tex_mem, pr.tex_view);

        VkSamplerCreateInfo spci{}; spci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        spci.magFilter = VK_FILTER_LINEAR;
        spci.minFilter = VK_FILTER_LINEAR;
        spci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        spci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        spci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        spci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        spci.maxLod = static_cast<float>(TMIPS - 1u);
        VK_CHK(vkCreateSampler(dev, &spci, nullptr, &pr.tex_sampler));

        // 4. Upload BDA VB + SSBO + all 5 texture mip levels via vkCmdCopyBuffer + vkCmdCopyBufferToImage
        VkDeviceSize stg_off = 0u;
        const VkDeviceSize vb_stg_off = stg_off;
        std::memcpy(stg_ptr + vb_stg_off, verts.data(), verts.size() * sizeof(BdaVert));
        stg_off = align_up(stg_off + vb_bytes, 256u);

        const VkDeviceSize ssbo_stg_off = stg_off;
        std::memcpy(stg_ptr + ssbo_stg_off, &pal, sizeof(SsboPalette));
        stg_off = align_up(stg_off + ssbo_bytes, 256u);

        VkBufferImageCopy mip_copies[TMIPS]{};
        for (uint32_t m = 0u; m < TMIPS; ++m) {
            const uint32_t mw = std::max(1u, TW >> m);
            const uint32_t mh = std::max(1u, TH >> m);
            const VkDeviceSize moff = stg_off;
            uint8_t* dst = stg_ptr + moff;
            for (uint32_t y = 0u; y < mh; ++y) {
                for (uint32_t x = 0u; x < mw; ++x) {
                    uint8_t r = 0u, g = 0u, b = 0u;
                    if (clip_id == 1u) {
                        const bool chk = (((x >> 2u) ^ (y >> 2u)) & 1u) != 0u;
                        r = chk ? static_cast<uint8_t>(220u - m * 25u) : 40u;
                        g = static_cast<uint8_t>((x * 255u) / std::max(1u, mw - 1u));
                        b = static_cast<uint8_t>(50u + m * 40u);
                    } else if (clip_id == 2u) {
                        const int dx = static_cast<int>(x) - static_cast<int>(mw / 2u);
                        const int dy = static_cast<int>(y) - static_cast<int>(mh / 2u);
                        const int ring = ((dx * dx + dy * dy) >> 3) & 1;
                        r = static_cast<uint8_t>(30u + m * 42u);
                        g = ring ? 235u : 60u;
                        b = static_cast<uint8_t>(240u - (y * 200u) / std::max(1u, mh));
                    } else {
                        const bool stripe = (((x + y) >> 2u) & 1u) != 0u;
                        r = stripe ? 245u : static_cast<uint8_t>(90u + m * 30u);
                        g = stripe ? static_cast<uint8_t>(210u - m * 30u) : 55u;
                        b = static_cast<uint8_t>(((x ^ y) * 7u + m * 47u) & 0xFFu);
                    }
                    const size_t idx = (static_cast<size_t>(y) * mw + x) * 4u;
                    dst[idx + 0u] = r;
                    dst[idx + 1u] = g;
                    dst[idx + 2u] = b;
                    dst[idx + 3u] = 255u;
                }
            }
            mip_copies[m].bufferOffset = moff;
            mip_copies[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, 1u};
            mip_copies[m].imageExtent = {mw, mh, 1u};
            stg_off = align_up(stg_off + static_cast<VkDeviceSize>(mw) * mh * 4u, 256u);
        }

        VK_CHK(vkResetCommandBuffer(upload_cb, 0u));
        VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHK(vkBeginCommandBuffer(upload_cb, &bi));

        VkBufferCopy bc_vb{vb_stg_off, 0u, verts.size() * sizeof(BdaVert)};
        vkCmdCopyBuffer(upload_cb, stg_buf, pr.bda_vb, 1u, &bc_vb);
        VkBufferCopy bc_ssbo{ssbo_stg_off, 0u, sizeof(SsboPalette)};
        vkCmdCopyBuffer(upload_cb, stg_buf, pr.ssbo_buf, 1u, &bc_ssbo);

        VkImageMemoryBarrier to_dst{}; to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = pr.tex_img;
        to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, TMIPS, 0u, 1u};
        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(upload_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0u, 0u, nullptr, 0u, nullptr, 1u, &to_dst);

        vkCmdCopyBufferToImage(upload_cb, stg_buf, pr.tex_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, TMIPS, mip_copies);

        VkImageMemoryBarrier to_srv{}; to_srv.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_srv.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_srv.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_srv.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_srv.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_srv.image = pr.tex_img;
        to_srv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, TMIPS, 0u, 1u};
        to_srv.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_srv.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        VkMemoryBarrier mb{}; mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(upload_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0u, 1u, &mb, 0u, nullptr, 1u, &to_srv);
        VK_CHK(vkEndCommandBuffer(upload_cb));

        const uint64_t sig_val = ++timeline_val;
        VkTimelineSemaphoreSubmitInfo tsi{}; tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 1u;
        tsi.pSignalSemaphoreValues = &sig_val;
        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.pNext = &tsi;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &upload_cb;
        si.signalSemaphoreCount = 1u;
        si.pSignalSemaphores = &timeline_sem;
        VK_CHK(vkQueueSubmit(q, 1u, &si, VK_NULL_HANDLE));

        VkSemaphoreWaitInfo swi{}; swi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        swi.semaphoreCount = 1u;
        swi.pSemaphores = &timeline_sem;
        swi.pValues = &sig_val;
        VK_CHK(vkWaitSemaphores(dev, &swi, UINT64_MAX));

        // 5. Create fresh pipeline & descriptor set for this clip phase
        pr.main_pipe = create_pipeline(main_vs, main_fs, pipe_layout, /*is_mask=*/false, clip_id);

        VkDescriptorPoolSize psizes[3] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u},
        };
        VkDescriptorPoolCreateInfo dpci{}; dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1u;
        dpci.poolSizeCount = 3u;
        dpci.pPoolSizes = psizes;
        VK_CHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &pr.ds_pool));

        VkDescriptorSetAllocateInfo dsai{}; dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = pr.ds_pool;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts = &dsl;
        VK_CHK(vkAllocateDescriptorSets(dev, &dsai, &pr.ds));

        VkDescriptorBufferInfo bi_ubo{ubo_buf, 0u, sizeof(FrameUbo)};
        VkDescriptorBufferInfo bi_ssbo{pr.ssbo_buf, 0u, sizeof(SsboPalette)};
        VkDescriptorImageInfo ii_tex{pr.tex_sampler, pr.tex_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet writes[3]{};
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pr.ds, 0u, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bi_ubo, nullptr};
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pr.ds, 1u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi_ssbo, nullptr};
        writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pr.ds, 2u, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_tex, nullptr, nullptr};
        vkUpdateDescriptorSets(dev, 3u, writes, 0u, nullptr);
    }

    // Renders 1 frame, presents via VkSwapchainKHR, waits on timeline semaphore, optionally writes GT PPM.
    // Returns present wall time in ms (used to measure exact snapshot latency on clip-arming presents!).
    double render_frame(uint32_t clip_id, uint32_t local_idx, const std::string& ppm_out_path, uint64_t* out_hash = nullptr) {
        // Dynamic UBO update every single frame
        ubo_ptr->bda_ptr = phase_res.bda_addr;
        ubo_ptr->clip_id = clip_id;
        ubo_ptr->frame_idx = local_idx;
        ubo_ptr->angle = 0.08f * static_cast<float>(local_idx) + static_cast<float>(clip_id) * 0.75f;
        ubo_ptr->scale = 0.78f + 0.14f * std::sin(0.17f * static_cast<float>(local_idx));
        ubo_ptr->tint[0] = (clip_id == 1u) ? 1.00f : (clip_id == 2u ? 0.55f : 0.95f);
        ubo_ptr->tint[1] = (clip_id == 1u) ? 0.65f : (clip_id == 2u ? 1.00f : 0.92f);
        ubo_ptr->tint[2] = (clip_id == 1u) ? 0.50f : (clip_id == 2u ? 1.00f : 0.45f);
        ubo_ptr->tint[3] = 1.0f;

        uint32_t img_idx = 0u;
        if (use_wsi) {
            VK_CHK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, img_avail_sem, VK_NULL_HANDLE, &img_idx));
        } else {
            img_idx = offscreen_ring_idx;
            offscreen_ring_idx = (offscreen_ring_idx + 1u) % static_cast<uint32_t>(sc_imgs.size());
        }
        VkImage sc_im = sc_imgs[img_idx];

        VK_CHK(vkResetCommandBuffer(frame_cb, 0u));
        VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHK(vkBeginCommandBuffer(frame_cb, &bi));

        VkClearValue clears[3]{};
        clears[0].color = {{
            (clip_id == 1u) ? 0.14f : (clip_id == 2u ? 0.04f : 0.12f),
            (clip_id == 1u) ? 0.06f : (clip_id == 2u ? 0.14f : 0.12f),
            (clip_id == 1u) ? 0.08f : (clip_id == 2u ? 0.22f : 0.04f),
            1.0f
        }};
        clears[1].depthStencil = {1.0f, 0u};
        clears[2].color = {{0.0f, 0.0f, 0.0f, 1.0f}};

        VkRenderPassBeginInfo rpbi{}; rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass = rp;
        rpbi.framebuffer = fb;
        rpbi.renderArea = {{0, 0}, {W, H}};
        rpbi.clearValueCount = 3u;
        rpbi.pClearValues = clears;
        vkCmdBeginRenderPass(frame_cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        // Draw 1: Stencil mask write (stencil=1, depth=0.85)
        vkCmdBindPipeline(frame_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, mask_pipe);
        vkCmdDraw(frame_cb, 6u, 1u, 0u, 0u);

        // Draw 2: Main BDA + SSBO + 5-mip texture geometry tested against depth < 0.85 and stencil == 1
        vkCmdBindPipeline(frame_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, phase_res.main_pipe);
        vkCmdBindDescriptorSets(frame_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0u, 1u, &phase_res.ds, 0u, nullptr);
        vkCmdDraw(frame_cb, phase_res.vert_count, 1u, 0u, 0u);

        vkCmdEndRenderPass(frame_cb);

        // Copy resolved 1x image -> swapchain image
        VkImageMemoryBarrier sc_to_dst{}; sc_to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        sc_to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        sc_to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        sc_to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sc_to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sc_to_dst.image = sc_im;
        sc_to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        sc_to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(frame_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0u, 0u, nullptr, 0u, nullptr, 1u, &sc_to_dst);

        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        ic.extent = {W, H, 1u};
        vkCmdCopyImage(frame_cb, resolve_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       sc_im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &ic);

        if (!ppm_out_path.empty()) {
            VkBufferImageCopy rbc{};
            rbc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            rbc.imageExtent = {W, H, 1u};
            vkCmdCopyImageToBuffer(frame_cb, resolve_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback_buf, 1u, &rbc);
        }

        VkImageMemoryBarrier sc_to_pres{}; sc_to_pres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        sc_to_pres.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        sc_to_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        sc_to_pres.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sc_to_pres.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sc_to_pres.image = sc_im;
        sc_to_pres.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        sc_to_pres.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        sc_to_pres.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        vkCmdPipelineBarrier(frame_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0u, 0u, nullptr, 0u, nullptr, 1u, &sc_to_pres);
        VK_CHK(vkEndCommandBuffer(frame_cb));

        const uint64_t sig_val = ++timeline_val;
        const uint64_t wait_vals[1] = {0ull};
        const uint64_t sig_vals[2] = {0ull, sig_val};
        const VkSemaphore sig_sems[2] = {render_done_sem, timeline_sem};
        const VkPipelineStageFlags wait_stg = VK_PIPELINE_STAGE_TRANSFER_BIT;

        VkTimelineSemaphoreSubmitInfo tsi{}; tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.waitSemaphoreValueCount = 1u;
        tsi.pWaitSemaphoreValues = wait_vals;
        tsi.signalSemaphoreValueCount = 2u;
        tsi.pSignalSemaphoreValues = sig_vals;

        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.pNext = &tsi;
        if (use_wsi) {
            si.waitSemaphoreCount = 1u;
            si.pWaitSemaphores = &img_avail_sem;
            si.pWaitDstStageMask = &wait_stg;
            si.signalSemaphoreCount = 2u;
            si.pSignalSemaphores = sig_sems;
        } else {
            tsi.waitSemaphoreValueCount = 0u;
            tsi.pWaitSemaphoreValues = nullptr;
            tsi.signalSemaphoreValueCount = 1u;
            tsi.pSignalSemaphoreValues = &sig_val;
            si.signalSemaphoreCount = 1u;
            si.pSignalSemaphores = &timeline_sem;
        }
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &frame_cb;
        VK_CHK(vkQueueSubmit(q, 1u, &si, VK_NULL_HANDLE));

        const auto tp0 = Clock::now();
        if (use_wsi) {
            VkPresentInfoKHR pi{}; pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.waitSemaphoreCount = 1u;
            pi.pWaitSemaphores = &render_done_sem;
            pi.swapchainCount = 1u;
            pi.pSwapchains = &swapchain;
            pi.pImageIndices = &img_idx;
            VK_CHK(vkQueuePresentKHR(q, &pi));
        }
        const auto tp1 = Clock::now();

        VkSemaphoreWaitInfo swi{}; swi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        swi.semaphoreCount = 1u;
        swi.pSemaphores = &timeline_sem;
        swi.pValues = &sig_val;
        VK_CHK(vkWaitSemaphores(dev, &swi, UINT64_MAX));

        if (!ppm_out_path.empty()) {
            if (!readback_coherent) {
                VkMappedMemoryRange rng{}; rng.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                rng.memory = readback_mem;
                rng.offset = 0u;
                rng.size = VK_WHOLE_SIZE;
                VK_CHK(vkInvalidateMappedMemoryRanges(dev, 1u, &rng));
            }
            const size_t nbytes = static_cast<size_t>(W) * H * 4u;
            if (out_hash) *out_hash = fnv1a_rgba(readback_ptr, nbytes);
            if (!write_ppm_rgba8(ppm_out_path, W, H, readback_ptr)) {
                std::fprintf(stderr, "[test_mid_session_multiclip] ERROR: failed writing %s\n", ppm_out_path.c_str());
                std::exit(7);
            }
        }
        return elapsed_ms(tp0, tp1);
    }

    void shutdown() {
        destroy_phase_resources();
        if (timeline_sem) vkDestroySemaphore(dev, timeline_sem, nullptr);
        if (render_done_sem) vkDestroySemaphore(dev, render_done_sem, nullptr);
        if (img_avail_sem) vkDestroySemaphore(dev, img_avail_sem, nullptr);
        if (cmd_pool) vkDestroyCommandPool(dev, cmd_pool, nullptr);
        if (stg_buf) vkDestroyBuffer(dev, stg_buf, nullptr);
        if (stg_mem) vkFreeMemory(dev, stg_mem, nullptr);
        if (readback_buf) vkDestroyBuffer(dev, readback_buf, nullptr);
        if (readback_mem) vkFreeMemory(dev, readback_mem, nullptr);
        if (ubo_buf) vkDestroyBuffer(dev, ubo_buf, nullptr);
        if (ubo_mem) vkFreeMemory(dev, ubo_mem, nullptr);
        if (mask_pipe) vkDestroyPipeline(dev, mask_pipe, nullptr);
        if (main_fs) vkDestroyShaderModule(dev, main_fs, nullptr);
        if (main_vs) vkDestroyShaderModule(dev, main_vs, nullptr);
        if (mask_fs) vkDestroyShaderModule(dev, mask_fs, nullptr);
        if (mask_vs) vkDestroyShaderModule(dev, mask_vs, nullptr);
        if (mask_pipe_layout) vkDestroyPipelineLayout(dev, mask_pipe_layout, nullptr);
        if (pipe_layout) vkDestroyPipelineLayout(dev, pipe_layout, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        if (fb) vkDestroyFramebuffer(dev, fb, nullptr);
        if (rp) vkDestroyRenderPass(dev, rp, nullptr);
        if (resolve_view) vkDestroyImageView(dev, resolve_view, nullptr);
        if (resolve_img) vkDestroyImage(dev, resolve_img, nullptr);
        if (resolve_mem) vkFreeMemory(dev, resolve_mem, nullptr);
        if (msaa_ds_view) vkDestroyImageView(dev, msaa_ds_view, nullptr);
        if (msaa_ds_img) vkDestroyImage(dev, msaa_ds_img, nullptr);
        if (msaa_ds_mem) vkFreeMemory(dev, msaa_ds_mem, nullptr);
        if (msaa_col_view) vkDestroyImageView(dev, msaa_col_view, nullptr);
        if (msaa_col_img) vkDestroyImage(dev, msaa_col_img, nullptr);
        if (msaa_col_mem) vkFreeMemory(dev, msaa_col_mem, nullptr);
        if (swapchain) vkDestroySwapchainKHR(dev, swapchain, nullptr);
        if (!use_wsi) {
            for (size_t i = 0; i < sc_imgs.size(); ++i) {
                if (sc_imgs[i]) vkDestroyImage(dev, sc_imgs[i], nullptr);
                if (i < offscreen_sc_mems.size() && offscreen_sc_mems[i]) vkFreeMemory(dev, offscreen_sc_mems[i], nullptr);
            }
        }
        if (dev) vkDestroyDevice(dev, nullptr);
        if (surf) vkDestroySurfaceKHR(inst, surf, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
        if (x11_dpy && x11_lib) {
            using PfnXDestroyWindow = int(*)(XDisplayPtr, XWindowId);
            using PfnXCloseDisplay = int(*)(XDisplayPtr);
            auto pDest = reinterpret_cast<PfnXDestroyWindow>(dlsym(x11_lib, "XDestroyWindow"));
            auto pClose = reinterpret_cast<PfnXCloseDisplay>(dlsym(x11_lib, "XCloseDisplay"));
            if (pDest && x11_win) pDest(x11_dpy, x11_win);
            if (pClose) pClose(x11_dpy);
            dlclose(x11_lib);
            x11_lib = nullptr;
            x11_dpy = nullptr;
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string base_dir = std::getenv("SMRAST_CALLLOG_DIR") ? std::getenv("SMRAST_CALLLOG_DIR") : "/tmp/smrast_multiclip_bench";
    std::string gt_dir;
    uint32_t W = 256u, H = 256u, gpu = 0u;
    uint32_t idle0_frames = 120u;
    uint32_t clip1_frames = 30u;
    uint32_t idle1_frames = 120u;
    uint32_t clip2_frames = 30u;
    uint32_t idle2_frames = 60u;
    uint32_t clip3_frames = 30u;
    bool use_ctrl = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--base-dir") == 0 && i + 1 < argc) base_dir = argv[++i];
        else if (std::strcmp(argv[i], "--gt-dir") == 0 && i + 1 < argc) gt_dir = argv[++i];
        else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc) W = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc) H = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--idle0") == 0 && i + 1 < argc) idle0_frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--clip1") == 0 && i + 1 < argc) clip1_frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--idle1") == 0 && i + 1 < argc) idle1_frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--clip2") == 0 && i + 1 < argc) clip2_frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--idle2") == 0 && i + 1 < argc) idle2_frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--clip3") == 0 && i + 1 < argc) clip3_frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--no-ctrl") == 0) use_ctrl = false;
        else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s [--base-dir DIR] [--gt-dir DIR] [--width W] [--height H] [--gpu N] [--no-ctrl]\n", argv[0]);
            return 0;
        }
    }
    while (base_dir.size() > 1u && base_dir.back() == '/') base_dir.pop_back();
    if (gt_dir.empty()) gt_dir = base_dir + "/gt_ppms";
    mkdir_p(base_dir);
    mkdir_p(gt_dir + "/clip_0001");
    mkdir_p(gt_dir + "/clip_0002");
    mkdir_p(gt_dir + "/clip_0003");

    VulkanApp app{};
    app.W = W;
    app.H = H;
    app.gpu_idx = gpu;
    app.init();

    std::printf("=== SmRast Mid-Session Multi-Clip GPU Benchmark ===\n");
    std::printf("  GPU        : %s (wsi=%s, bda_capture_replay=%d, msaa=4x, ds_fmt=%d, %ux%u)\n",
                app.dev_props.deviceName, app.use_wsi ? "Xlib+SwapchainKHR" : "OffscreenRing",
                static_cast<int>(app.has_bda_capture_replay),
                static_cast<int>(app.ds_fmt), W, H);
    std::printf("  Base dir   : %s\n", base_dir.c_str());
    std::printf("  GT PPM dir : %s\n", gt_dir.c_str());
    std::fflush(stdout);

    // Build initial Clip 1 resources
    app.build_phase_resources(1u);
    const uint64_t bda1 = app.phase_res.bda_addr;
    const double rss_start = current_rss_mb();

    // ---- Phase 0: Pre-start idle (120 frames total: 119 pure idle + 1 clip-1 arming frame) ----
    DirFootprint fp_idle0_before{};
    scan_dir_footprint_rec(base_dir, gt_dir, fp_idle0_before);
    const uint32_t pure_idle0 = (idle0_frames > 1u) ? (idle0_frames - 1u) : 1u;
    const auto t_idle0_a = Clock::now();
    for (uint32_t i = 0u; i < pure_idle0; ++i) {
        (void)app.render_frame(1u, i, "");
    }
    const auto t_idle0_b = Clock::now();
    DirFootprint fp_idle0_after{};
    scan_dir_footprint_rec(base_dir, gt_dir, fp_idle0_after);
    const double standby_fps_p0 = static_cast<double>(pure_idle0) / (elapsed_ms(t_idle0_a, t_idle0_b) / 1000.0);
    const uint64_t idle0_disk_delta = (fp_idle0_after.bytes >= fp_idle0_before.bytes)
        ? (fp_idle0_after.bytes - fp_idle0_before.bytes) : 0ull;

    // ---- Arm Clip 1 & measure snapshot latency ----
    if (use_ctrl && !atomic_write_ctrl(base_dir, "start " + base_dir + "/clip_0001\n")) {
        std::fprintf(stderr, "[test_mid_session_multiclip] ERROR: failed writing start clip_0001\n");
        return 2;
    }
    const double snap1_ms = app.render_frame(1u, pure_idle0, gt_dir + "/clip_0001/f000000_arm.ppm");

    // ---- Phase 1: Clip 1 (30 frames) ----
    uint64_t clip1_f1_hash = 0ull;
    const auto t_c1_a = Clock::now();
    for (uint32_t f = 1u; f <= clip1_frames; ++f) {
        char pbuf[512];
        std::snprintf(pbuf, sizeof(pbuf), "%s/clip_0001/replay_f%06u.ppm", gt_dir.c_str(), f);
        uint64_t h = 0ull;
        (void)app.render_frame(1u, pure_idle0 + f, pbuf, &h);
        if (f == 1u) clip1_f1_hash = h;
    }
    const auto t_c1_b = Clock::now();
    const double rec_fps_c1 = static_cast<double>(clip1_frames) / (elapsed_ms(t_c1_a, t_c1_b) / 1000.0);

    if (use_ctrl && !atomic_write_ctrl(base_dir, "stop\n")) {
        std::fprintf(stderr, "[test_mid_session_multiclip] ERROR: failed writing stop clip_0001\n");
        return 2;
    }
    (void)app.render_frame(1u, pure_idle0 + clip1_frames + 1u, ""); // consume stop & drain

    // ---- Phase 2: Mid-idle mutation #1 (120 idle frames + destroy old -> create brand-new Clip 2 resources) ----
    const double rss_p2_before = current_rss_mb();
    DirFootprint fp_idle1_before{};
    scan_dir_footprint_rec(base_dir, gt_dir, fp_idle1_before);
    const uint32_t idle1_pre = idle1_frames / 2u;
    const uint32_t idle1_post = (idle1_frames > idle1_pre + 1u) ? (idle1_frames - idle1_pre - 1u) : 1u;
    const auto t_idle1_a = Clock::now();
    for (uint32_t i = 0u; i < idle1_pre; ++i) {
        (void)app.render_frame(1u, 1000u + i, "");
    }
    app.destroy_phase_resources();
    app.build_phase_resources(2u);
    const uint64_t bda2 = app.phase_res.bda_addr;
    for (uint32_t i = 0u; i < idle1_post; ++i) {
        (void)app.render_frame(2u, i, "");
    }
    const auto t_idle1_b = Clock::now();
    DirFootprint fp_idle1_after{};
    scan_dir_footprint_rec(base_dir, gt_dir, fp_idle1_after);
    const double rss_p2_after = current_rss_mb();
    const double standby_fps_p2 = static_cast<double>(idle1_pre + idle1_post) / (elapsed_ms(t_idle1_a, t_idle1_b) / 1000.0);
    const uint64_t idle1_disk_delta = (fp_idle1_after.bytes >= fp_idle1_before.bytes)
        ? (fp_idle1_after.bytes - fp_idle1_before.bytes) : 0ull;

    // ---- Arm Clip 2 & measure snapshot latency ----
    if (use_ctrl && !atomic_write_ctrl(base_dir, "start " + base_dir + "/clip_0002\n")) {
        std::fprintf(stderr, "[test_mid_session_multiclip] ERROR: failed writing start clip_0002\n");
        return 2;
    }
    const double snap2_ms = app.render_frame(2u, idle1_post, gt_dir + "/clip_0002/f000000_arm.ppm");

    // ---- Phase 3: Clip 2 (30 frames using brand-new resources created while idle) ----
    uint64_t clip2_f1_hash = 0ull;
    const auto t_c2_a = Clock::now();
    for (uint32_t f = 1u; f <= clip2_frames; ++f) {
        char pbuf[512];
        std::snprintf(pbuf, sizeof(pbuf), "%s/clip_0002/replay_f%06u.ppm", gt_dir.c_str(), f);
        uint64_t h = 0ull;
        (void)app.render_frame(2u, idle1_post + f, pbuf, &h);
        if (f == 1u) clip2_f1_hash = h;
    }
    const auto t_c2_b = Clock::now();
    const double rec_fps_c2 = static_cast<double>(clip2_frames) / (elapsed_ms(t_c2_a, t_c2_b) / 1000.0);

    if (use_ctrl && !atomic_write_ctrl(base_dir, "stop\n")) {
        std::fprintf(stderr, "[test_mid_session_multiclip] ERROR: failed writing stop clip_0002\n");
        return 2;
    }
    (void)app.render_frame(2u, idle1_post + clip2_frames + 1u, ""); // consume stop & drain

    // ---- Phase 4: Mid-idle mutation #2 (60 idle frames + destroy/recreate) + Clip 3 (30 frames) ----
    DirFootprint fp_idle2_before{};
    scan_dir_footprint_rec(base_dir, gt_dir, fp_idle2_before);
    const uint32_t idle2_pre = idle2_frames / 2u;
    const uint32_t idle2_post = (idle2_frames > idle2_pre + 1u) ? (idle2_frames - idle2_pre - 1u) : 1u;
    const auto t_idle2_a = Clock::now();
    for (uint32_t i = 0u; i < idle2_pre; ++i) {
        (void)app.render_frame(2u, 2000u + i, "");
    }
    app.destroy_phase_resources();
    app.build_phase_resources(3u);
    const uint64_t bda3 = app.phase_res.bda_addr;
    for (uint32_t i = 0u; i < idle2_post; ++i) {
        (void)app.render_frame(3u, i, "");
    }
    const auto t_idle2_b = Clock::now();
    DirFootprint fp_idle2_after{};
    scan_dir_footprint_rec(base_dir, gt_dir, fp_idle2_after);
    const double rss_end = current_rss_mb();
    const double standby_fps_p4 = static_cast<double>(idle2_pre + idle2_post) / (elapsed_ms(t_idle2_a, t_idle2_b) / 1000.0);
    const uint64_t idle2_disk_delta = (fp_idle2_after.bytes >= fp_idle2_before.bytes)
        ? (fp_idle2_after.bytes - fp_idle2_before.bytes) : 0ull;

    if (use_ctrl && !atomic_write_ctrl(base_dir, "start " + base_dir + "/clip_0003\n")) {
        std::fprintf(stderr, "[test_mid_session_multiclip] ERROR: failed writing start clip_0003\n");
        return 2;
    }
    const double snap3_ms = app.render_frame(3u, idle2_post, gt_dir + "/clip_0003/f000000_arm.ppm");

    uint64_t clip3_f1_hash = 0ull;
    const auto t_c3_a = Clock::now();
    for (uint32_t f = 1u; f <= clip3_frames; ++f) {
        char pbuf[512];
        std::snprintf(pbuf, sizeof(pbuf), "%s/clip_0003/replay_f%06u.ppm", gt_dir.c_str(), f);
        uint64_t h = 0ull;
        (void)app.render_frame(3u, idle2_post + f, pbuf, &h);
        if (f == 1u) clip3_f1_hash = h;
    }
    const auto t_c3_b = Clock::now();
    const double rec_fps_c3 = static_cast<double>(clip3_frames) / (elapsed_ms(t_c3_a, t_c3_b) / 1000.0);

    if (use_ctrl && !atomic_write_ctrl(base_dir, "stop\n")) {
        std::fprintf(stderr, "[test_mid_session_multiclip] ERROR: failed writing stop clip_0003\n");
        return 2;
    }
    (void)app.render_frame(3u, idle2_post + clip3_frames + 1u, ""); // consume final stop & drain
    if (use_ctrl) {
        // Clean up unconsumed calllog.req when running standalone (no capture layer attached)
        std::remove((base_dir + "/calllog.req").c_str());
    }

    app.shutdown();

    // Print full benchmark & parity summary
    std::printf("\n=== Multi-Clip Lifecycle Metrics ===\n");
    std::printf("  Phase 0 (Pre-start idle %uf) : standby_fps=%.1f  disk_delta_bytes=%llu\n",
                idle0_frames, standby_fps_p0, static_cast<unsigned long long>(idle0_disk_delta));
    std::printf("  Phase 1 (Clip 1 %uf)         : rec_fps=%.1f  snapshot_latency_ms=%.2f  bda=0x%llx  f1_hash=0x%016llx\n",
                clip1_frames, rec_fps_c1, snap1_ms,
                static_cast<unsigned long long>(bda1), static_cast<unsigned long long>(clip1_f1_hash));
    std::printf("  Phase 2 (Mid-idle mut1 %uf)  : standby_fps=%.1f  disk_delta_bytes=%llu  rss=%.1fMB -> %.1fMB\n",
                idle1_frames, standby_fps_p2, static_cast<unsigned long long>(idle1_disk_delta),
                rss_p2_before, rss_p2_after);
    std::printf("  Phase 3 (Clip 2 %uf)         : rec_fps=%.1f  snapshot_latency_ms=%.2f  bda=0x%llx  f1_hash=0x%016llx\n",
                clip2_frames, rec_fps_c2, snap2_ms,
                static_cast<unsigned long long>(bda2), static_cast<unsigned long long>(clip2_f1_hash));
    std::printf("  Phase 4 (Mid-idle mut2 %uf)  : standby_fps=%.1f  disk_delta_bytes=%llu  rss_start=%.1fMB rss_end=%.1fMB\n",
                idle2_frames, standby_fps_p4, static_cast<unsigned long long>(idle2_disk_delta),
                rss_start, rss_end);
    std::printf("  Phase 4 (Clip 3 %uf)         : rec_fps=%.1f  snapshot_latency_ms=%.2f  bda=0x%llx  f1_hash=0x%016llx\n",
                clip3_frames, rec_fps_c3, snap3_ms,
                static_cast<unsigned long long>(bda3), static_cast<unsigned long long>(clip3_f1_hash));

    bool ok = true;
    if (idle0_disk_delta != 0ull || idle1_disk_delta != 0ull || idle2_disk_delta != 0ull) {
        std::fprintf(stderr, "[test_mid_session_multiclip] FAIL: non-zero disk writes during idle phases (%llu, %llu, %llu)\n",
                     static_cast<unsigned long long>(idle0_disk_delta),
                     static_cast<unsigned long long>(idle1_disk_delta),
                     static_cast<unsigned long long>(idle2_disk_delta));
        ok = false;
    }
    if (clip1_f1_hash == clip2_f1_hash || clip2_f1_hash == clip3_f1_hash || clip1_f1_hash == clip3_f1_hash) {
        std::fprintf(stderr, "[test_mid_session_multiclip] FAIL: clip frame patterns are not distinct!\n");
        ok = false;
    }
    if (ok) {
        std::printf("  RESULT: PASS (0 idle disk writes, 3 distinct clip patterns, GT PPMs written to %s/clip_000{1,2,3})\n",
                    gt_dir.c_str());
    }
    return ok ? 0 : 1;
}
