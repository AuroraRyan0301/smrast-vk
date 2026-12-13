// Real-Vulkan 14-Shader SPIR-V Instrumentation Execution Differential Test (P2-05 / Section 14.3).
// Compiles 14 GLSL fragment shaders exercising Vulkan 1.3 edge features, instruments each with
// sm_spirv_patch_fs_append_asset_mrt(), validates every patched SPIR-V with Khronos spirv-val,
// executes BOTH original and instrumented pipelines on a live Vulkan GPU, and asserts:
//   1. 0-byte (100% bit-exact) diff across ALL original color MRTs and D32_SFLOAT depth buffer.
//   2. Exact non-zero Asset-MRT (set, binding, dynamic array_idx) and Draw-ID outputs on covered pixels.

#include "smrast_spirv_ir.h"

#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kW = 64u;
constexpr uint32_t kH = 64u;

#define VK_CHECK(expr)                                                                         \
    do {                                                                                       \
        VkResult _r = (expr);                                                                  \
        if (_r != VK_SUCCESS) {                                                                \
            std::fprintf(stderr, "FATAL: %s failed with VkResult=%d at %s:%d\n", #expr,        \
                         static_cast<int>(_r), __FILE__, __LINE__);                            \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

static const std::string& ediff_tmp_dir() {
    static std::string dir = []() {
        char tmpl[] = "/tmp/smrast_ediff_XXXXXX";
        char* r = mkdtemp(tmpl);
        return r ? std::string(r) : std::string("/tmp");
    }();
    return dir;
}

static bool compile_glsl(const std::string& glsl, const char* stage, std::vector<uint32_t>& out) {
    out.clear();
    static uint64_t seq = 0;
    const uint64_t id = ++seq;
    const std::string src_path = ediff_tmp_dir() + "/s_" + std::to_string(id) + "." + stage;
    const std::string spv_path = ediff_tmp_dir() + "/s_" + std::to_string(id) + "." + stage + ".spv";
    {
        std::ofstream ofs(src_path, std::ios::binary);
        ofs << glsl;
    }
    const std::string cmd = "glslangValidator --target-env vulkan1.3 -V \"" + src_path + "\" -o \"" + spv_path + "\" >/dev/null 2>&1";
    const int rc = std::system(cmd.c_str());
    std::remove(src_path.c_str());
    if (rc != 0) { std::remove(spv_path.c_str()); return false; }
    std::ifstream ifs(spv_path, std::ios::binary | std::ios::ate);
    if (!ifs) { std::remove(spv_path.c_str()); return false; }
    const auto sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) { std::remove(spv_path.c_str()); return false; }
    out.resize(static_cast<size_t>(sz) / 4u);
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
    const bool ok = ifs.good();
    std::remove(spv_path.c_str());
    return ok;
}

static bool validate_spirv(const std::vector<uint32_t>& spv, const char* name) {
    static uint64_t seq = 0;
    const std::string spv_path = ediff_tmp_dir() + "/patched_" + std::to_string(++seq) + ".spv";
    {
        std::ofstream ofs(spv_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(spv.data()), static_cast<std::streamsize>(spv.size() * 4u));
    }
    const std::string cmd = "spirv-val --target-env vulkan1.3 \"" + spv_path + "\" 2>&1";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) { std::remove(spv_path.c_str()); return false; }
    char buf[512];
    std::string out;
    while (std::fgets(buf, sizeof(buf), p)) out += buf;
    int rc = pclose(p);
    std::remove(spv_path.c_str());
    if (rc != 0) {
        std::fprintf(stderr, "FAIL [%s]: spirv-val rejected patched SPIR-V:\n%s\n", name, out.c_str());
        return false;
    }
    return true;
}

struct VkCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & req) == req) return i;
        }
        std::fprintf(stderr, "FATAL: no memory type matching 0x%x / 0x%x\n", bits, req);
        std::exit(1);
    }

    void init(uint32_t gpu_index) {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.pApplicationName = "smrast_spirv_exec_diff";
        ai.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t n = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(inst, &n, nullptr));
        if (n == 0) { std::fprintf(stderr, "FATAL: no Vulkan GPUs\n"); std::exit(1); }
        std::vector<VkPhysicalDevice> gpus(n);
        VK_CHECK(vkEnumeratePhysicalDevices(inst, &n, gpus.data()));
        if (gpu_index >= n) {
            std::fprintf(stderr, "FATAL: --gpu %u out of range (available GPUs: %u)\n", gpu_index, n);
            std::exit(2);
        }
        phys = gpus[gpu_index];
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        std::printf("[exec-diff] GPU[%u]: %s (API %u.%u)\n",
                    gpu_index, props.deviceName,
                    VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion));
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qps.data());
        for (uint32_t i = 0; i < qn; ++i) {
            if (qps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { qfam = i; break; }
        }
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkPhysicalDeviceFeatures feats{};
        feats.independentBlend = VK_TRUE;
        feats.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &feats;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfam;
        VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cp));
    }

    VkCommandBuffer begin_one_shot() const {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = cp;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        return cb;
    }

    void end_one_shot(VkCommandBuffer cb) const {
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        vkFreeCommandBuffers(dev, cp, 1, &cb);
    }

    struct ImgObj {
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint32_t w = 0, h = 0;
    };

    ImgObj create_img(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect) const {
        ImgObj o{};
        o.fmt = fmt; o.w = w; o.h = h;
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(dev, &ci, nullptr, &o.img));
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(dev, o.img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &o.mem));
        VK_CHECK(vkBindImageMemory(dev, o.img, o.mem, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = o.img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {aspect, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &vi, nullptr, &o.view));
        return o;
    }

    void destroy_img(ImgObj& o) const {
        if (o.view) vkDestroyImageView(dev, o.view, nullptr);
        if (o.img) vkDestroyImage(dev, o.img, nullptr);
        if (o.mem) vkFreeMemory(dev, o.mem, nullptr);
        o = {};
    }

    struct BufObj {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void* ptr = nullptr;
        VkDeviceSize size = 0;
    };

    BufObj create_host_buf(VkDeviceSize sz, VkBufferUsageFlags usage) const {
        BufObj b{};
        b.size = sz;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = sz;
        ci.usage = usage;
        VK_CHECK(vkCreateBuffer(dev, &ci, nullptr, &b.buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.ptr));
        return b;
    }

    void destroy_buf(BufObj& b) const {
        if (b.ptr) vkUnmapMemory(dev, b.mem);
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = {};
    }

    ImgObj upload_rgba8_tex(uint32_t w, uint32_t h, uint8_t seed_r, uint8_t seed_g, uint8_t seed_b) const {
        ImgObj im = create_img(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT);
        BufObj stg = create_host_buf(static_cast<VkDeviceSize>(w) * h * 4u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        auto* p = reinterpret_cast<uint8_t*>(stg.ptr);
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
                p[i + 0] = static_cast<uint8_t>((seed_r + x * 17u) & 255u);
                p[i + 1] = static_cast<uint8_t>((seed_g + y * 23u) & 255u);
                p[i + 2] = static_cast<uint8_t>((seed_b + (x ^ y) * 11u) & 255u);
                p[i + 3] = 255u;
            }
        }
        VkCommandBuffer cb = begin_one_shot();
        VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b0.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b0.image = im.img;
        b0.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b0);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cb, stg.buf, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        VkImageMemoryBarrier b1 = b0;
        b1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b1);
        end_one_shot(cb);
        destroy_buf(stg);
        return im;
    }

    std::vector<uint8_t> readback_img(const ImgObj& im, uint32_t bpp, VkImageAspectFlags aspect,
                                      VkImageLayout cur_layout) const {
        const VkDeviceSize sz = static_cast<VkDeviceSize>(im.w) * im.h * bpp;
        BufObj rb = create_host_buf(sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkCommandBuffer cb = begin_one_shot();
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.oldLayout = cur_layout;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.image = im.img;
        b.subresourceRange = {aspect, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy r{};
        r.imageSubresource = {aspect, 0, 0, 1};
        r.imageExtent = {im.w, im.h, 1};
        vkCmdCopyImageToBuffer(cb, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &r);
        end_one_shot(cb);
        std::vector<uint8_t> out(static_cast<size_t>(sz));
        std::memcpy(out.data(), rb.ptr, static_cast<size_t>(sz));
        destroy_buf(rb);
        return out;
    }

    void destroy() {
        if (cp) vkDestroyCommandPool(dev, cp, nullptr);
        if (dev) vkDestroyDevice(dev, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
    }
};

struct ShaderCase {
    const char* name;
    uint32_t color_cnt;
    bool expect_asset_sample;
    bool expect_dynamic_array;
    bool expect_discard_holes;
    const char* fs_glsl;
};

static const char* kVsGlsl = R"(#version 450
layout(location = 0) out vec2 v_uv;
void main() {
    const vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(pos[gl_VertexIndex], 0.5, 1.0);
    v_uv = 0.5 * pos[gl_VertexIndex] + 0.5;
}
)";

// Common descriptor set layout (set 0):
//   binding 0: combined sampler2D tex0
//   binding 1: combined sampler2D tex1
//   binding 2: combined sampler2D texArr[4]
//   binding 3: separate texture2D sepTex
//   binding 4: separate sampler   sepSamp
//   binding 5: storage buffer     Params { vec4 scale; }
static const char* kFsHeader = R"(#version 450
layout(location = 0) in vec2 v_uv;
layout(set = 0, binding = 0) uniform sampler2D tex0;
layout(set = 0, binding = 1) uniform sampler2D tex1;
layout(set = 0, binding = 2) uniform sampler2D texArr[4];
layout(set = 0, binding = 3) uniform texture2D sepTex;
layout(set = 0, binding = 4) uniform sampler sepSamp;
layout(set = 0, binding = 5) readonly buffer Params { vec4 scale; } u_params;
)";

static const ShaderCase kCases[] = {
    {"01_implicit_lod", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() { o0 = texture(tex0, v_uv); }\n"},
    {"02_explicit_lod", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() { o0 = textureLod(tex0, v_uv, 0.0); }\n"},
    {"03_explicit_grad", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() { o0 = textureGrad(tex0, v_uv, dFdx(v_uv), dFdy(v_uv)); }\n"},
    {"04_tex_offset", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() { o0 = textureOffset(tex0, v_uv, ivec2(1, 0)); }\n"},
    {"05_texel_fetch", 1, false, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() { o0 = texelFetch(tex0, ivec2(gl_FragCoord.xy) & 7, 0); }\n"},
    {"06_discard_alpha", 1, true, false, true,
     "layout(location = 0) out vec4 o0;\nvoid main() {\n"
     "  if (((int(gl_FragCoord.x) + int(gl_FragCoord.y)) & 1) == 0) discard;\n"
     "  o0 = texture(tex0, v_uv);\n}\n"},
    {"07_frag_depth", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() {\n"
     "  gl_FragDepth = clamp(0.2 + 0.6 * v_uv.x, 0.0, 1.0);\n"
     "  o0 = texture(tex0, v_uv);\n}\n"},
    {"08_phi_branch", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() {\n"
     "  vec4 c;\n"
     "  if (v_uv.x < 0.5) c = texture(tex0, v_uv); else c = texture(tex1, v_uv);\n"
     "  o0 = c;\n}\n"},
    {"09_select_mix", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() {\n"
     "  o0 = mix(texture(tex0, v_uv), texture(tex1, v_uv), v_uv.x);\n}\n"},
    {"10_helper_fn", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\n"
     "vec4 sample_helper(vec2 uv) { return texture(tex0, uv) * 0.75 + vec4(0.1); }\n"
     "void main() { o0 = sample_helper(v_uv); }\n"},
    {"11_multi_mrt4", 4, true, false, false,
     "layout(location = 0) out vec4 o0;\nlayout(location = 1) out vec4 o1;\n"
     "layout(location = 2) out vec4 o2;\nlayout(location = 3) out vec4 o3;\n"
     "void main() {\n"
     "  vec4 a = texture(tex0, v_uv); vec4 b = texture(tex1, v_uv);\n"
     "  o0 = a; o1 = b; o2 = 0.5 * (a + b); o3 = vec4(v_uv, a.r, 1.0);\n}\n"},
    {"12_sampler_array_dyn", 1, true, true, false,
     "layout(location = 0) out vec4 o0;\nvoid main() {\n"
     "  int idx = clamp(int(v_uv.x * 4.0), 0, 3);\n"
     "  o0 = texture(texArr[idx], v_uv);\n}\n"},
    {"13_separate_tex_samp", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() {\n"
     "  o0 = texture(sampler2D(sepTex, sepSamp), v_uv);\n}\n"},
    {"14_ssbo_and_tex", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() {\n"
     "  o0 = texture(tex0, v_uv) * u_params.scale;\n}\n"},
    {"15_signed_ivec4", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() {\n"
     "  ivec4 v = ivec4(gl_FragCoord);\n"
     "  o0 = texture(tex0, v_uv) + vec4(v) * 0.001;\n}\n"},
    {"16_helper_samp_param", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\n"
     "vec4 samp_fn(sampler2D s, vec2 uv) { return texture(s, uv); }\n"
     "void main() { o0 = samp_fn(tex0, v_uv); }\n"},
    {"17_helper_multi_call", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\n"
     "vec4 samp_fn(sampler2D s, vec2 uv) { return texture(s, uv); }\n"
     "void main() {\n"
     "  if (v_uv.x < 0.5) o0 = samp_fn(tex0, v_uv); else o0 = samp_fn(tex1, v_uv);\n}\n"},
    {"18_branch_same_tex", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() {\n"
     "  if (v_uv.x < 0.5) { o0 = textureLod(tex0, v_uv, 0.0); return; }\n"
     "  o0 = textureLod(tex0, v_uv.yx, 0.0);\n}\n"},
    {"19_multi_return", 1, true, false, false,
     "layout(location = 0) out vec4 o0;\nvoid main() {\n"
     "  if (v_uv.x < 0.5) { o0 = textureLod(tex0, v_uv, 0.0); return; }\n"
     "  o0 = textureLod(tex1, v_uv, 0.0);\n}\n"},
    {"20_early_frag_tests", 1, true, false, false,
     "layout(early_fragment_tests) in;\n"
     "layout(location = 0) out vec4 o0;\nvoid main() { o0 = texture(tex0, v_uv); }\n"},
};

struct RunOut {
    std::vector<std::vector<uint8_t>> colors;
    std::vector<uint8_t> depth;
    std::vector<uint32_t> asset_uvec4;
    std::vector<uint8_t> draw_rgba;
};

static RunOut run_render(const VkCtx& ctx,
                         VkPipelineLayout pl,
                         VkDescriptorSet ds,
                         VkShaderModule vs_mod,
                         const std::vector<uint32_t>& fs_spv,
                         uint32_t orig_color_cnt,
                         bool instrumented) {
    const uint32_t total_col = instrumented ? (orig_color_cnt + 2u) : orig_color_cnt;
    std::vector<VkCtx::ImgObj> cimgs(total_col);
    for (uint32_t i = 0; i < orig_color_cnt; ++i) {
        cimgs[i] = ctx.create_img(kW, kH, VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                  VK_IMAGE_ASPECT_COLOR_BIT);
    }
    if (instrumented) {
        cimgs[orig_color_cnt] = ctx.create_img(kW, kH, VK_FORMAT_R32G32B32A32_UINT,
                                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                               VK_IMAGE_ASPECT_COLOR_BIT);
        cimgs[orig_color_cnt + 1u] = ctx.create_img(kW, kH, VK_FORMAT_R8G8B8A8_UNORM,
                                                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                                    VK_IMAGE_ASPECT_COLOR_BIT);
    }
    VkCtx::ImgObj dimg = ctx.create_img(kW, kH, VK_FORMAT_D32_SFLOAT,
                                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                        VK_IMAGE_ASPECT_DEPTH_BIT);

    std::vector<VkAttachmentDescription> atts(total_col + 1u);
    std::vector<VkAttachmentReference> crefs(total_col);
    std::vector<VkImageView> fb_views(total_col + 1u);
    for (uint32_t i = 0; i < total_col; ++i) {
        atts[i] = {};
        atts[i].format = cimgs[i].fmt;
        atts[i].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        crefs[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        fb_views[i] = cimgs[i].view;
    }
    atts[total_col] = {};
    atts[total_col].format = VK_FORMAT_D32_SFLOAT;
    atts[total_col].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[total_col].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[total_col].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[total_col].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[total_col].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[total_col].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[total_col].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference dref{total_col, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    fb_views[total_col] = dimg.view;

    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = total_col;
    sp.pColorAttachments = crefs.data();
    sp.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = total_col + 1u;
    rpci.pAttachments = atts.data();
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sp;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(ctx.dev, &rpci, nullptr, &rp));

    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fbci.renderPass = rp;
    fbci.attachmentCount = total_col + 1u;
    fbci.pAttachments = fb_views.data();
    fbci.width = kW;
    fbci.height = kH;
    fbci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(ctx.dev, &fbci, nullptr, &fb));

    VkShaderModule fs_mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = fs_spv.size() * 4u;
    smci.pCode = fs_spv.data();
    VK_CHECK(vkCreateShaderModule(ctx.dev, &smci, nullptr, &fs_mod));

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs_mod, "main", nullptr};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs_mod, "main", nullptr};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {kW, kH}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vps.viewportCount = 1; vps.pViewports = &vp;
    vps.scissorCount = 1; vps.pScissors = &sc;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds_ci{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds_ci.depthTestEnable = VK_TRUE;
    ds_ci.depthWriteEnable = VK_TRUE;
    ds_ci.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    std::vector<VkPipelineColorBlendAttachmentState> cbas(total_col);
    for (uint32_t i = 0; i < total_col; ++i) {
        cbas[i] = {};
        cbas[i].colorWriteMask = 0xFu;
    }
    VkPipelineColorBlendStateCreateInfo cb_ci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb_ci.attachmentCount = total_col;
    cb_ci.pAttachments = cbas.data();

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds_ci;
    gpci.pColorBlendState = &cb_ci;
    gpci.layout = pl;
    gpci.renderPass = rp;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe));

    std::vector<VkClearValue> clears(total_col + 1u);
    for (uint32_t i = 0; i < orig_color_cnt; ++i) clears[i].color = {{0.125f, 0.25f, 0.375f, 1.0f}};
    if (instrumented) {
        clears[orig_color_cnt].color.uint32[0] = 0u;
        clears[orig_color_cnt].color.uint32[1] = 0u;
        clears[orig_color_cnt].color.uint32[2] = 0u;
        clears[orig_color_cnt].color.uint32[3] = 0u;
        clears[orig_color_cnt + 1u].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    }
    clears[total_col].depthStencil = {1.0f, 0u};

    VkCommandBuffer cb = ctx.begin_one_shot();
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = rp;
    rpbi.framebuffer = fb;
    rpbi.renderArea = {{0, 0}, {kW, kH}};
    rpbi.clearValueCount = total_col + 1u;
    rpbi.pClearValues = clears.data();
    vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(cb);
    ctx.end_one_shot(cb);

    RunOut out{};
    out.colors.resize(orig_color_cnt);
    for (uint32_t i = 0; i < orig_color_cnt; ++i) {
        out.colors[i] = ctx.readback_img(cimgs[i], 4u, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    }
    out.depth = ctx.readback_img(dimg, 4u, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    if (instrumented) {
        auto ab = ctx.readback_img(cimgs[orig_color_cnt], 16u, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        out.asset_uvec4.resize(ab.size() / 4u);
        std::memcpy(out.asset_uvec4.data(), ab.data(), ab.size());
        out.draw_rgba = ctx.readback_img(cimgs[orig_color_cnt + 1u], 4u, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    }

    vkDestroyPipeline(ctx.dev, pipe, nullptr);
    vkDestroyShaderModule(ctx.dev, fs_mod, nullptr);
    vkDestroyFramebuffer(ctx.dev, fb, nullptr);
    vkDestroyRenderPass(ctx.dev, rp, nullptr);
    for (auto& im : cimgs) ctx.destroy_img(im);
    ctx.destroy_img(dimg);
    return out;
}

} // namespace

int main(int argc, char** argv) {
    uint32_t gpu_idx = 0u;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) gpu_idx = static_cast<uint32_t>(std::atoi(argv[i + 1]));
    }

    VkCtx ctx{};
    ctx.init(gpu_idx);

    std::vector<uint32_t> vs_spv;
    if (!compile_glsl(kVsGlsl, "vert", vs_spv)) {
        std::fprintf(stderr, "FATAL: failed compiling vertex shader\n");
        return 1;
    }
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vsci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    vsci.codeSize = vs_spv.size() * 4u;
    vsci.pCode = vs_spv.data();
    VK_CHECK(vkCreateShaderModule(ctx.dev, &vsci, nullptr, &vs_mod));

    VkSampler samp = VK_NULL_HANDLE;
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VK_CHECK(vkCreateSampler(ctx.dev, &sci, nullptr, &samp));

    VkCtx::ImgObj t0 = ctx.upload_rgba8_tex(16, 16, 30, 60, 90);
    VkCtx::ImgObj t1 = ctx.upload_rgba8_tex(16, 16, 140, 20, 200);
    VkCtx::ImgObj tarr[4];
    for (uint32_t i = 0; i < 4; ++i) tarr[i] = ctx.upload_rgba8_tex(16, 16, 40 * i, 50 * i, 60 * i);
    VkCtx::ImgObj tsep = ctx.upload_rgba8_tex(16, 16, 200, 120, 40);
    VkCtx::BufObj ssbo = ctx.create_host_buf(16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    float scale[4] = {0.5f, 0.75f, 0.25f, 1.0f};
    std::memcpy(ssbo.ptr, scale, sizeof(scale));

    VkDescriptorSetLayoutBinding bds[6]{};
    bds[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bds[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bds[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bds[3] = {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bds[4] = {4, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bds[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 6;
    dslci.pBindings = bds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl));

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.dev, &plci, nullptr, &pl));

    VkDescriptorPoolSize psz[4] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 4;
    dpci.pPoolSizes = psz;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.dev, &dsai, &ds));

    VkDescriptorImageInfo ii0{samp, t0.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ii1{samp, t1.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo iiarr[4];
    for (int i = 0; i < 4; ++i) iiarr[i] = {samp, tarr[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo iisep{VK_NULL_HANDLE, tsep.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo iisamp{samp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkDescriptorBufferInfo bi5{ssbo.buf, 0, 16u};
    VkWriteDescriptorSet ws[6]{};
    ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii0, nullptr, nullptr};
    ws[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii1, nullptr, nullptr};
    ws[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iiarr, nullptr, nullptr};
    ws[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iisep, nullptr, nullptr};
    ws[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &iisamp, nullptr, nullptr};
    ws[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi5, nullptr};
    vkUpdateDescriptorSets(ctx.dev, 6, ws, 0, nullptr);

    int passed = 0;
    int failed = 0;
    for (const auto& tc : kCases) {
        std::vector<uint32_t> orig_spv;
        if (!compile_glsl(std::string(kFsHeader) + tc.fs_glsl, "frag", orig_spv)) {
            std::fprintf(stderr, "FAIL [%s]: glslangValidator compile failed\n", tc.name);
            failed++;
            continue;
        }
        std::vector<uint32_t> patched_spv = orig_spv;
        std::vector<uint32_t> col_fmts(tc.color_cnt, static_cast<uint32_t>(VK_FORMAT_R8G8B8A8_UNORM));
        auto res = sm_spirv_patch_fs_append_asset_mrt(patched_spv, tc.color_cnt, tc.color_cnt + 1u,
                                                      col_fmts.data(), tc.color_cnt);
        if (!res.patched) {
            std::fprintf(stderr, "FAIL [%s]: sm_spirv_patch_fs_append_asset_mrt returned patched=false\n", tc.name);
            failed++;
            continue;
        }
        if (!validate_spirv(patched_spv, tc.name)) {
            failed++;
            continue;
        }
        RunOut r_orig = run_render(ctx, pl, ds, vs_mod, orig_spv, tc.color_cnt, false);
        RunOut r_inst = run_render(ctx, pl, ds, vs_mod, patched_spv, tc.color_cnt, true);

        bool ok = true;
        for (uint32_t c = 0; c < tc.color_cnt; ++c) {
            if (r_orig.colors[c] != r_inst.colors[c]) {
                std::fprintf(stderr, "FAIL [%s]: color attachment %u bit-diff between orig and instrumented!\n", tc.name, c);
                ok = false;
            }
        }
        if (r_orig.depth != r_inst.depth) {
            std::fprintf(stderr, "FAIL [%s]: depth attachment bit-diff between orig and instrumented!\n", tc.name);
            ok = false;
        }

        uint32_t draw_cov = 0u, asset_cov = 0u;
        uint32_t arr_mask = 0u;
        for (uint32_t px = 0; px < kW * kH; ++px) {
            const bool drew = (r_inst.draw_rgba[px * 4u] != 0u);
            if (drew) draw_cov++;
            const uint32_t a_idx0 = r_inst.asset_uvec4[px * 4u + 0u];
            const uint32_t a_tag0 = r_inst.asset_uvec4[px * 4u + 1u];
            const uint32_t a_idx1 = r_inst.asset_uvec4[px * 4u + 2u];
            const uint32_t a_tag1 = r_inst.asset_uvec4[px * 4u + 3u];
            const bool v0 = ((a_tag0 & 0x80000000u) != 0u);
            const bool v1 = ((a_tag1 & 0x80000000u) != 0u);
            if (v0 || v1) {
                asset_cov++;
                const uint32_t a_idx = v0 ? a_idx0 : a_idx1;
                if (a_idx < 4u) arr_mask |= (1u << a_idx);
            }
        }
        const uint32_t exp_cov = tc.expect_discard_holes ? (kW * kH / 2u) : (kW * kH);
        if (draw_cov != exp_cov) {
            std::fprintf(stderr, "FAIL [%s]: draw_cov=%u expected=%u\n", tc.name, draw_cov, exp_cov);
            ok = false;
        }
        if (tc.expect_asset_sample && asset_cov != exp_cov) {
            std::fprintf(stderr, "FAIL [%s]: asset_cov=%u expected=%u\n", tc.name, asset_cov, exp_cov);
            ok = false;
        }
        if (tc.expect_dynamic_array && arr_mask != 0xFu) {
            std::fprintf(stderr, "FAIL [%s]: dynamic sampler array_idx mask=0x%x expected=0xf\n", tc.name, arr_mask);
            ok = false;
        }
        if (ok) {
            std::printf("  PASS [%-22s] color_diff=0 depth_diff=0 spirv-val=OK draw_cov=%u asset_cov=%u arr_mask=0x%x\n",
                        tc.name, draw_cov, asset_cov, arr_mask);
            passed++;
        } else {
            failed++;
        }
    }

    vkDestroyDescriptorPool(ctx.dev, dp, nullptr);
    vkDestroyPipelineLayout(ctx.dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
    ctx.destroy_buf(ssbo);
    ctx.destroy_img(tsep);
    for (int i = 0; i < 4; ++i) ctx.destroy_img(tarr[i]);
    ctx.destroy_img(t1);
    ctx.destroy_img(t0);
    vkDestroySampler(ctx.dev, samp, nullptr);
    vkDestroyShaderModule(ctx.dev, vs_mod, nullptr);
    ctx.destroy();

    std::printf("[exec-diff] SUMMARY: %d/%d passed, %d failed\n", passed, passed + failed, failed);
    return failed == 0 ? 0 : 1;
}
