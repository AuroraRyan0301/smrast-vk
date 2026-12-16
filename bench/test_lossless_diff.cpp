// test_lossless_diff.cpp — 5-Case Lossless Rasterization Torture & Native-ICD Differential Suite
// Covers all 4 lossless architecture upgrades:
//   [Case 1] discard_16_layers    : 16 overlapping alpha-tested (discard;) quads -> layers 0..13 discard in concentric
//                                   patterns so layers 14 & 15 (depth 0.85..0.95) are revealed! (Old 6-layer sp_discard drops 7..16)
//   [Case 2] blend_20_layers_homo : 20 overlapping non-commutative alpha-blended quads (SRC_ALPHA, ONE_MINUS_SRC_ALPHA)
//                                   with fwidth() edge derivatives + depth-test against intersecting opaque wall!
//                                   (Tests Tile-SRAM Fused Blend Mode 4, unlimited layers + exact 2x2 quad dFdx/dFdy)
//   [Case 3] nanite_blend_16_mats : 16 overlapping non-commutative alpha-blended quads across 8 distinct pipelines/FS
//                                   interleaved M0..M7, M0..M7 -> hits NaniteBlend + sparse overflow continuation (6->30 layers)!
//   [Case 4] deferred_lights_80   : 80 overlapping stencil-marked deferred light volumes (Mark REPLACE=1 + Shade EQUAL=1, ZERO,
//                                   additive ONE/ONE), mixing single-sided, CULL_NONE, and instanced=2 volumes!
//                                   (Tests lossless DeferredLightBatch K_MAX accounting & auto-flush)
//   [Case 5] non_opaque_3000_tris : Single vkCmdDraw(9000, 1, 0, 0) = 3,000 overlapping alpha-blended triangles inside the
//                                   EXACT SAME 16x16 tiles (> SM_MAX_TRIS_PER_TILE=2048): left half additive, right half over-blend!
//                                   (Tests automatic non-opaque draw splitting + zero tile_bins truncation)
//
// Usage:
//   ./test_lossless_diff [--dump <dir>] [--spv-dir <dir>]

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <functional>
#include <sys/stat.h>

#define VK_CHK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "VK ERR %d at line %d\n", _r, __LINE__); exit(1); } } while (0)

static std::string g_dump_dir;
static std::string g_spv_dir;

static std::vector<uint32_t> load_or_compile_glsl(const char* name, const char* src, const char* stage) {
    std::string cache_p;
    if (!g_spv_dir.empty()) {
        cache_p = g_spv_dir + "/" + name + "." + stage + ".spv";
        FILE* cf = fopen(cache_p.c_str(), "rb");
        if (cf) {
            fseek(cf, 0, SEEK_END);
            size_t sz = (size_t)ftell(cf);
            fseek(cf, 0, SEEK_SET);
            std::vector<uint32_t> spv(sz / 4);
            if (sz > 0 && fread(spv.data(), 1, sz, cf) == sz) { fclose(cf); return spv; }
            fclose(cf);
        }
    }
    std::string in_p = std::string("/tmp/sm_ll_") + name + "." + stage;
    std::string out_p = cache_p.empty() ? (std::string("/tmp/sm_ll_") + name + "." + stage + ".spv") : cache_p;
    FILE* f = fopen(in_p.c_str(), "wb");
    if (!f) { fprintf(stderr, "fopen failed %s\n", in_p.c_str()); exit(1); }
    fwrite(src, 1, strlen(src), f);
    fclose(f);
    std::string cmd = "glslangValidator --target-env vulkan1.2 -V " + in_p + " -o " + out_p + " >/dev/null";
    if (system(cmd.c_str()) != 0) { fprintf(stderr, "glslang failed (%s.%s)\n%s\n", name, stage, src); exit(1); }
    f = fopen(out_p.c_str(), "rb");
    if (!f) { fprintf(stderr, "fopen spv failed %s\n", out_p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> spv(sz / 4);
    if (fread(spv.data(), 1, sz, f) != sz) { fprintf(stderr, "fread spv failed\n"); exit(1); }
    fclose(f);
    remove(in_p.c_str());
    if (cache_p.empty()) remove(out_p.c_str());
    return spv;
}

static VkShaderModule make_mod(VkDevice dev, const char* name, const char* src, const char* stage) {
    auto spv = load_or_compile_glsl(name, src, stage);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHK(vkCreateShaderModule(dev, &ci, nullptr, &m));
    return m;
}

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    fprintf(stderr, "No memory type matching bits=0x%x req=0x%x\n", bits, req);
    exit(1);
}

struct ImgObj {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct BufObj {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* ptr = nullptr;
    VkDeviceSize sz = 0;
};

static ImgObj make_img(VkPhysicalDevice pd, VkDevice dev, uint32_t w, uint32_t h, VkFormat fmt,
                       VkImageUsageFlags usage, VkImageAspectFlags asp) {
    ImgObj o;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {w, h, 1}, 1, 1,
                         VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    VK_CHK(vkCreateImage(dev, &ci, nullptr, &o.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, o.img, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                            find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &o.mem));
    VK_CHK(vkBindImageMemory(dev, o.img, o.mem, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0,
                             o.img, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {asp, 0, 1, 0, 1}};
    VK_CHK(vkCreateImageView(dev, &vi, nullptr, &o.view));
    return o;
}

static BufObj make_buf(VkPhysicalDevice pd, VkDevice dev, VkDeviceSize sz, VkBufferUsageFlags usage) {
    BufObj b; b.sz = sz;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    VK_CHK(vkCreateBuffer(dev, &ci, nullptr, &b.buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                            find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
    VK_CHK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    VK_CHK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.ptr));
    return b;
}

static void save_ppm(const std::string& path, const uint8_t* rgba, uint32_t w, uint32_t h) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    std::vector<uint8_t> rgb((size_t)w * h * 3);
    for (size_t i = 0; i < (size_t)w * h; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    fwrite(rgb.data(), 1, rgb.size(), f);
    fclose(f);
}

struct Vtx {
    float x, y, z, w;
    float r, g, b, a;
    float u, v, layer, extra;
};

static void push_quad(std::vector<Vtx>& out, float x0, float y0, float x1, float y1, float z,
                      float r, float g, float b, float a, float layer, float extra = 0.0f) {
    Vtx v00{x0, y0, z, 1.0f, r, g, b, a, 0.0f, 0.0f, layer, extra};
    Vtx v10{x1, y0, z, 1.0f, r, g, b, a, 1.0f, 0.0f, layer, extra};
    Vtx v11{x1, y1, z, 1.0f, r, g, b, a, 1.0f, 1.0f, layer, extra};
    Vtx v01{x0, y1, z, 1.0f, r, g, b, a, 0.0f, 1.0f, layer, extra};
    out.push_back(v00); out.push_back(v10); out.push_back(v11);
    out.push_back(v00); out.push_back(v11); out.push_back(v01);
}

struct Ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t qfi = 0;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    ImgObj col, ds;
    BufObj rb;
    VkFormat ds_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    uint32_t W = 256, H = 256;
};

static VkPipeline make_pipe(const Ctx& C, VkPipelineLayout pl, VkShaderModule vs, VkShaderModule fs,
                            bool depth_test, bool depth_write, VkCompareOp dop,
                            bool blend_en, VkBlendFactor src_c, VkBlendFactor dst_c,
                            bool color_write, bool stencil_en,
                            VkStencilOpState sf, VkStencilOpState sb,
                            VkCullModeFlags cull = VK_CULL_MODE_NONE) {
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr}
    };
    VkVertexInputBindingDescription bind{0, sizeof(Vtx), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[3] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
        {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &bind, 3, attrs};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkViewport vp{0.0f, 0.0f, (float)C.W, (float)C.H, 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {C.W, C.H}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, cull, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 1.0f, nullptr, VK_FALSE, VK_FALSE};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
        depth_test ? VK_TRUE : VK_FALSE, depth_write ? VK_TRUE : VK_FALSE, dop, VK_FALSE,
        stencil_en ? VK_TRUE : VK_FALSE, sf, sb, 0.0f, 1.0f};
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = blend_en ? VK_TRUE : VK_FALSE;
    cba.srcColorBlendFactor = src_c;
    cba.dstColorBlendFactor = dst_c;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = color_write ? 0xFu : 0u;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba, {0,0,0,0}};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &cb, nullptr, pl, C.rp, 0, VK_NULL_HANDLE, -1};
    VkPipeline p = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(C.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
    return p;
}

static std::vector<uint8_t> run_and_readback(Ctx& C, const char* dump_name,
                                             const std::function<void(VkCommandBuffer)>& rec,
                                             float clear_depth = 1.0f) {
    VK_CHK(vkResetCommandBuffer(C.cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_CHK(vkBeginCommandBuffer(C.cb, &bi));
    VkClearValue clears[2];
    clears[0].color = {{0.05f, 0.07f, 0.11f, 1.0f}};
    clears[1].depthStencil = {clear_depth, 0u};
    VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, C.rp, C.fb, {{0, 0}, {C.W, C.H}}, 2, clears};
    vkCmdBeginRenderPass(C.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    rec(C.cb);
    vkCmdEndRenderPass(C.cb);

    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, C.col.img,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(C.cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
    VkBufferImageCopy reg{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {C.W, C.H, 1}};
    vkCmdCopyImageToBuffer(C.cb, C.col.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, C.rb.buf, 1, &reg);
    VK_CHK(vkEndCommandBuffer(C.cb));

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &C.cb, 0, nullptr};
    VK_CHK(vkQueueSubmit(C.q, 1, &si, VK_NULL_HANDLE));
    VK_CHK(vkQueueWaitIdle(C.q));

    std::vector<uint8_t> px((size_t)C.W * C.H * 4);
    memcpy(px.data(), C.rb.ptr, px.size());
    if (!g_dump_dir.empty()) {
        save_ppm(g_dump_dir + "/" + dump_name + ".ppm", px.data(), C.W, C.H);
    }
    return px;
}

static uint64_t hash_rgba(const std::vector<uint8_t>& px) {
    uint64_t h = 1469598103934665603ULL;
    for (uint8_t v : px) { h ^= v; h *= 1099511628211ULL; }
    return h;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) g_dump_dir = argv[++i];
        else if (strcmp(argv[i], "--spv-dir") == 0 && i + 1 < argc) g_spv_dir = argv[++i];
    }
    if (!g_dump_dir.empty()) mkdir(g_dump_dir.c_str(), 0755);
    if (!g_spv_dir.empty()) mkdir(g_spv_dir.c_str(), 0755);

    Ctx C;
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "test_lossless_diff", 1, "smrast", 1, VK_API_VERSION_1_2};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VK_CHK(vkCreateInstance(&ici, nullptr, &C.inst));
    uint32_t npd = 0;
    VK_CHK(vkEnumeratePhysicalDevices(C.inst, &npd, nullptr));
    std::vector<VkPhysicalDevice> pds(npd);
    VK_CHK(vkEnumeratePhysicalDevices(C.inst, &npd, pds.data()));
    C.pd = pds[0];
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(C.pd, &props);
    printf("[test_lossless_diff] Device: %s (API %u.%u.%u)\n", props.deviceName,
           VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(C.pd, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(C.pd, &nqf, qfs.data());
    for (uint32_t i = 0; i < nqf; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { C.qfi = i; break; }
    }
    float qp = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, C.qfi, 1, &qp};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
    VK_CHK(vkCreateDevice(C.pd, &dci, nullptr, &C.dev));
    vkGetDeviceQueue(C.dev, C.qfi, 0, &C.q);

    VkFormatProperties fp_d32s8{};
    vkGetPhysicalDeviceFormatProperties(C.pd, VK_FORMAT_D32_SFLOAT_S8_UINT, &fp_d32s8);
    if (fp_d32s8.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
        C.ds_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;

    C.col = make_img(C.pd, C.dev, C.W, C.H, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    C.ds  = make_img(C.pd, C.dev, C.W, C.H, C.ds_fmt,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    C.rb  = make_buf(C.pd, C.dev, (VkDeviceSize)C.W * C.H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    VkAttachmentDescription atts[2] = {
        {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
         VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {0, C.ds_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
         VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL}
    };
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, &dref, 0, nullptr};
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sub, 0, nullptr};
    VK_CHK(vkCreateRenderPass(C.dev, &rpci, nullptr, &C.rp));
    VkImageView fvs[2] = {C.col.view, C.ds.view};
    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, C.rp, 2, fvs, C.W, C.H, 1};
    VK_CHK(vkCreateFramebuffer(C.dev, &fbci, nullptr, &C.fb));

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, C.qfi};
    VK_CHK(vkCreateCommandPool(C.dev, &cpci, nullptr, &C.cp));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, C.cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK_CHK(vkAllocateCommandBuffers(C.dev, &cbai, &C.cb));

    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(C.dev, &plci, nullptr, &pl));

    const char* vs_src = R"(#version 450
layout(location = 0) in vec4 in_pos;
layout(location = 1) in vec4 in_col;
layout(location = 2) in vec4 in_uv;
layout(push_constant) uniform PC { vec4 p0; } pc;
layout(location = 0) out vec4 v_col;
layout(location = 1) out vec4 v_uv;
void main() {
    vec2 shift = vec2(pc.p0.x * float(gl_InstanceIndex), pc.p0.y * float(gl_InstanceIndex));
    gl_Position = vec4(in_pos.xy + shift, in_pos.z + pc.p0.z, in_pos.w);
    v_col = in_col;
    v_uv = in_uv;
}
)";
    const char* fs_opaque_src = R"(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 1) in vec4 v_uv;
layout(location = 0) out vec4 out_col;
void main() { out_col = v_col; }
)";
    const char* fs_discard_src = R"(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 1) in vec4 v_uv;
layout(location = 0) out vec4 out_col;
void main() {
    vec2 p = v_uv.xy * 2.0 - 1.0;
    float r = length(p);
    float lay = v_uv.z;
    // Layers 0..13 have holes of shrinking radius so center pixel discards all 14 front layers
    // and MUST reveal layer 14 (bright gold) or layer 15 (cyan)!
    if (lay < 14.0) {
        float hole_r = 0.88 - lay * 0.032;
        if (r < hole_r) discard;
        // Also cut angular windows in outer ring to stress mixed depth complexity per tile
        float ang = atan(p.y, p.x);
        if (sin(ang * (3.0 + lay) + lay * 0.7) > 0.15) discard;
    } else if (lay < 15.0) {
        if (r < 0.22) discard;
    }
    out_col = vec4(v_col.rgb, 1.0);
}
)";
    const char* fs_blend_deriv_src = R"(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 1) in vec4 v_uv;
layout(location = 0) out vec4 out_col;
void main() {
    // Exercise 2x2 quad helper-lane derivatives (fwidth) inside Mode 4 fused blend!
    vec2 grid = abs(fract(v_uv.xy * 6.0 - 0.5) - 0.5) / max(fwidth(v_uv.xy * 6.0), vec2(1e-4));
    float edge = 1.0 - clamp(min(grid.x, grid.y), 0.0, 1.0);
    vec3 c = mix(v_col.rgb, vec3(1.0, 1.0, 1.0), edge * 0.25);
    out_col = vec4(c, v_col.a);
}
)";
    VkShaderModule vs_m = make_mod(C.dev, "common_vs", vs_src, "vert");
    VkShaderModule fs_op_m = make_mod(C.dev, "opaque_fs", fs_opaque_src, "frag");
    VkShaderModule fs_disc_m = make_mod(C.dev, "discard_fs", fs_discard_src, "frag");
    VkShaderModule fs_bl_m = make_mod(C.dev, "blend_deriv_fs", fs_blend_deriv_src, "frag");

    // 8 distinct FS modules for Case 3 (NaniteBlend heterogeneous materials!)
    VkShaderModule fs_nanite_m[8];
    for (int m = 0; m < 8; ++m) {
        char nm[64], src[512];
        snprintf(nm, sizeof(nm), "nanite_blend_fs_%d", m);
        snprintf(src, sizeof(src),
            "#version 450\n"
            "layout(location = 0) in vec4 v_col;\n"
            "layout(location = 1) in vec4 v_uv;\n"
            "layout(location = 0) out vec4 out_col;\n"
            "void main() {\n"
            "    float wave = 0.85 + 0.15 * sin(v_uv.x * %d.0 + v_uv.y * %d.0);\n"
            "    out_col = vec4(clamp(v_col.rgb * wave, 0.0, 1.0), v_col.a);\n"
            "}\n", m + 2, 9 - m);
        fs_nanite_m[m] = make_mod(C.dev, nm, src, "frag");
    }

    VkStencilOpState stn_noop{};
    stn_noop.failOp = VK_STENCIL_OP_KEEP; stn_noop.passOp = VK_STENCIL_OP_KEEP;
    stn_noop.depthFailOp = VK_STENCIL_OP_KEEP; stn_noop.compareOp = VK_COMPARE_OP_ALWAYS;
    stn_noop.compareMask = 0xFFu; stn_noop.writeMask = 0u; stn_noop.reference = 0u;

    VkPipeline pipe_opaque = make_pipe(C, pl, vs_m, fs_op_m, true, true, VK_COMPARE_OP_LESS,
                                       false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, true, false, stn_noop, stn_noop);
    VkPipeline pipe_disc = make_pipe(C, pl, vs_m, fs_disc_m, true, true, VK_COMPARE_OP_LESS,
                                     false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, true, false, stn_noop, stn_noop);
    VkPipeline pipe_blend_over = make_pipe(C, pl, vs_m, fs_bl_m, true, false, VK_COMPARE_OP_LESS,
                                           true, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, true, false, stn_noop, stn_noop);
    VkPipeline pipe_blend_add = make_pipe(C, pl, vs_m, fs_op_m, false, false, VK_COMPARE_OP_ALWAYS,
                                          true, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE, true, false, stn_noop, stn_noop);
    VkPipeline pipe_blend_over_nd = make_pipe(C, pl, vs_m, fs_op_m, false, false, VK_COMPARE_OP_ALWAYS,
                                              true, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, true, false, stn_noop, stn_noop);
    VkPipeline pipe_nanite_bl[8];
    for (int m = 0; m < 8; ++m) {
        pipe_nanite_bl[m] = make_pipe(C, pl, vs_m, fs_nanite_m[m], false, false, VK_COMPARE_OP_ALWAYS,
                                      true, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, true, false, stn_noop, stn_noop);
    }

    // Stencil mark & shade pipelines for Case 4 (Deferred Light Batch 80 lights)
    VkStencilOpState stn_mark{};
    stn_mark.failOp = VK_STENCIL_OP_KEEP; stn_mark.passOp = VK_STENCIL_OP_REPLACE;
    stn_mark.depthFailOp = VK_STENCIL_OP_KEEP; stn_mark.compareOp = VK_COMPARE_OP_ALWAYS;
    stn_mark.compareMask = 0xFFu; stn_mark.writeMask = 0xFFu; stn_mark.reference = 1u;

    VkStencilOpState stn_shade{};
    stn_shade.failOp = VK_STENCIL_OP_KEEP; stn_shade.passOp = VK_STENCIL_OP_ZERO;
    stn_shade.depthFailOp = VK_STENCIL_OP_KEEP; stn_shade.compareOp = VK_COMPARE_OP_EQUAL;
    stn_shade.compareMask = 0xFFu; stn_shade.writeMask = 0xFFu; stn_shade.reference = 1u;

    VkPipeline pipe_lmark_back = make_pipe(C, pl, vs_m, fs_op_m, true, false, VK_COMPARE_OP_LESS,
                                           false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, false, true, stn_mark, stn_mark, VK_CULL_MODE_FRONT_BIT);
    VkPipeline pipe_lmark_none = make_pipe(C, pl, vs_m, fs_op_m, true, false, VK_COMPARE_OP_LESS,
                                           false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, false, true, stn_mark, stn_mark, VK_CULL_MODE_NONE);
    VkPipeline pipe_lshade = make_pipe(C, pl, vs_m, fs_op_m, false, false, VK_COMPARE_OP_ALWAYS,
                                       true, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, true, true, stn_shade, stn_shade, VK_CULL_MODE_NONE);

    int failures = 0;

    // =========================================================================
    // CASE 1: 16-Layer Alpha-Test (discard;) Overdraw Torture
    // =========================================================================
    {
        std::vector<Vtx> verts;
        // Submit in scrambled order so Fine MUST depth-sort AND peel past 6 layers (all the way to layer 14 & 15!)
        const int order[16] = {15, 3, 10, 0, 7, 13, 1, 11, 5, 14, 2, 8, 12, 4, 9, 6};
        for (int idx = 0; idx < 16; ++idx) {
            int L = order[idx];
            float z = 0.05f + (float)L * 0.055f;
            float r = (L == 14) ? 0.98f : ((L == 15) ? 0.10f : (0.20f + 0.05f * (float)(L % 12)));
            float g = (L == 14) ? 0.82f : ((L == 15) ? 0.95f : (0.15f + 0.07f * (float)((L * 3) % 11)));
            float b = (L == 14) ? 0.12f : ((L == 15) ? 0.96f : (0.85f - 0.05f * (float)(L % 10)));
            push_quad(verts, -0.92f, -0.92f, 0.92f, 0.92f, z, r, g, b, 1.0f, (float)L);
        }
        BufObj vb = make_buf(C.pd, C.dev, verts.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb.ptr, verts.data(), verts.size() * sizeof(Vtx));
        auto px = run_and_readback(C, "case1_discard16", [&](VkCommandBuffer cb) {
            float pc[4] = {0, 0, 0, 0};
            VkDeviceSize off = 0;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_disc);
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, pc);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);
            vkCmdDraw(cb, (uint32_t)verts.size(), 1, 0, 0);
        });
        // Check center pixel (128, 128) -> MUST be layer 15 cyan (~26, 242, 245)!
        const uint8_t* c_px = &px[(128u * C.W + 128u) * 4u];
        // Check ring pixel (168, 128) (r ~ 0.34) -> MUST be layer 14 gold (~250, 209, 31)!
        const uint8_t* r_px = &px[(128u * C.W + 168u) * 4u];
        bool ok = (abs((int)c_px[0] - 26) <= 2 && abs((int)c_px[1] - 242) <= 2 && abs((int)c_px[2] - 245) <= 2 &&
                   abs((int)r_px[0] - 250) <= 2 && abs((int)r_px[1] - 209) <= 2 && abs((int)r_px[2] - 31) <= 2);
        printf("[Case 1: discard_16_layers   ] %s | center=(%u,%u,%u) exp=(26,242,245) ring=(%u,%u,%u) exp=(250,209,31) hash=%016llx\n",
               ok ? "PASS" : "FAIL", c_px[0], c_px[1], c_px[2], r_px[0], r_px[1], r_px[2], (unsigned long long)hash_rgba(px));
        if (!ok) failures++;
        vkDestroyBuffer(C.dev, vb.buf, nullptr); vkFreeMemory(C.dev, vb.mem, nullptr);
    }

    // =========================================================================
    // CASE 2: 20-Layer Homogeneous Non-Commutative Alpha-Blend + fwidth() + Depth Wall
    // =========================================================================
    {
        std::vector<Vtx> wall;
        // Opaque wall on right-half at z=0.50 (blocks blended layers z >= 0.50 on right half!)
        push_quad(wall, 0.0f, -1.0f, 1.0f, 1.0f, 0.50f, 0.12f, 0.18f, 0.25f, 1.0f, 0.0f);
        std::vector<Vtx> layers;
        // 20 overlapping non-commutative alpha-blended quads spanning z = 0.85 down to 0.15
        for (int L = 0; L < 20; ++L) {
            float z = 0.85f - (float)L * 0.036f;
            float r = (L % 3 == 0) ? 0.95f : ((L % 3 == 1) ? 0.15f : 0.20f);
            float g = (L % 3 == 1) ? 0.92f : ((L % 3 == 2) ? 0.25f : 0.12f);
            float b = (L % 3 == 2) ? 0.96f : ((L % 3 == 0) ? 0.18f : 0.22f);
            float pad = 0.90f - (float)L * 0.015f;
            push_quad(layers, -pad, -pad, pad, pad, z, r, g, b, 0.22f, (float)L);
        }
        BufObj vb_w = make_buf(C.pd, C.dev, wall.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        BufObj vb_l = make_buf(C.pd, C.dev, layers.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb_w.ptr, wall.data(), wall.size() * sizeof(Vtx));
        memcpy(vb_l.ptr, layers.data(), layers.size() * sizeof(Vtx));
        auto px = run_and_readback(C, "case2_blend20_homo", [&](VkCommandBuffer cb) {
            float pc[4] = {0, 0, 0, 0};
            VkDeviceSize off = 0;
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, pc);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_opaque);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb_w.buf, &off);
            vkCmdDraw(cb, (uint32_t)wall.size(), 1, 0, 0);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_blend_over);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb_l.buf, &off);
            vkCmdDraw(cb, (uint32_t)layers.size(), 1, 0, 0);
        });
        // Analytical blend at (96, 128) (left of wall, off grid lines, all 20 layers pass depth!)
        float ar = 0.05f, ag = 0.07f, ab = 0.11f;
        for (int L = 0; L < 20; ++L) {
            float r = (L % 3 == 0) ? 0.95f : ((L % 3 == 1) ? 0.15f : 0.20f);
            float g = (L % 3 == 1) ? 0.92f : ((L % 3 == 2) ? 0.25f : 0.12f);
            float b = (L % 3 == 2) ? 0.96f : ((L % 3 == 0) ? 0.18f : 0.22f);
            ar = 0.22f * r + 0.78f * ar;
            ag = 0.22f * g + 0.78f * ag;
            ab = 0.22f * b + 0.78f * ab;
        }
        int er = (int)lroundf(ar * 255.0f), eg = (int)lroundf(ag * 255.0f), eb = (int)lroundf(ab * 255.0f);
        // Pick pixel (104, 104) -> check against analytical (allowing small grid-line contribution if any)
        const uint8_t* pL = &px[(104u * C.W + 104u) * 4u];
        const uint8_t* pR = &px[(104u * C.W + 152u) * 4u];
        bool ok = (abs((int)pL[0] - er) <= 18 && abs((int)pL[1] - eg) <= 18 && abs((int)pL[2] - eb) <= 18 &&
                   (pL[0] != pR[0] || pL[1] != pR[1] || pL[2] != pR[2]));
        printf("[Case 2: blend_20_layers_homo] %s | L=(%u,%u,%u) approx=(%d,%d,%d) R=(%u,%u,%u) hash=%016llx\n",
               ok ? "PASS" : "FAIL", pL[0], pL[1], pL[2], er, eg, eb, pR[0], pR[1], pR[2], (unsigned long long)hash_rgba(px));
        if (!ok) failures++;
        vkDestroyBuffer(C.dev, vb_w.buf, nullptr); vkFreeMemory(C.dev, vb_w.mem, nullptr);
        vkDestroyBuffer(C.dev, vb_l.buf, nullptr); vkFreeMemory(C.dev, vb_l.mem, nullptr);
    }

    // =========================================================================
    // CASE 3: 16-Layer Heterogeneous 8-Material NaniteBlend Torture (4 tris/draw -> guaranteed NaniteBlend coalescing!)
    // =========================================================================
    {
        std::vector<Vtx> verts;
        for (int L = 0; L < 16; ++L) {
            float r = (L & 1) ? 0.90f : 0.15f;
            float g = (L & 2) ? 0.85f : 0.20f;
            float b = (L & 4) ? 0.92f : 0.18f;
            float pad = 0.90f - (float)L * 0.02f;
            // 2 quads = 4 tris per draw (main overlapping quad + tiny non-overlapping corner quad) so total_tris=4 > 2 (no fused_quad bypass!)
            push_quad(verts, -pad, -pad, pad, pad, 0.5f, r, g, b, 0.24f, (float)L);
            push_quad(verts, -0.99f, -0.99f, -0.95f, -0.95f, 0.5f, r, g, b, 0.24f, (float)L);
        }
        BufObj vb = make_buf(C.pd, C.dev, verts.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb.ptr, verts.data(), verts.size() * sizeof(Vtx));
        auto px = run_and_readback(C, "case3_nanite_blend16", [&](VkCommandBuffer cb) {
            float pc[4] = {0, 0, 0, 0};
            VkDeviceSize off = 0;
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, pc);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);
            for (int L = 0; L < 16; ++L) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_nanite_bl[L % 8]);
                vkCmdDraw(cb, 12, 1, (uint32_t)(L * 12), 0);
            }
        });
        // Analytical at center (128, 128) where uv = (0.5, 0.5)
        float ar = 0.05f, ag = 0.07f, ab = 0.11f;
        for (int L = 0; L < 16; ++L) {
            int m = L % 8;
            float wave = 0.85f + 0.15f * sinf(0.5f * (float)(m + 2) + 0.5f * (float)(9 - m));
            float r = std::min(1.0f, ((L & 1) ? 0.90f : 0.15f) * wave);
            float g = std::min(1.0f, ((L & 2) ? 0.85f : 0.20f) * wave);
            float b = std::min(1.0f, ((L & 4) ? 0.92f : 0.18f) * wave);
            ar = 0.24f * r + 0.76f * ar;
            ag = 0.24f * g + 0.76f * ag;
            ab = 0.24f * b + 0.76f * ab;
        }
        int er = (int)lroundf(ar * 255.0f), eg = (int)lroundf(ag * 255.0f), eb = (int)lroundf(ab * 255.0f);
        const uint8_t* pC = &px[(128u * C.W + 128u) * 4u];
        bool ok = (abs((int)pC[0] - er) <= 3 && abs((int)pC[1] - eg) <= 3 && abs((int)pC[2] - eb) <= 3);
        printf("[Case 3: nanite_blend_16_mats] %s | center=(%u,%u,%u) exp=(%d,%d,%d) hash=%016llx\n",
               ok ? "PASS" : "FAIL", pC[0], pC[1], pC[2], er, eg, eb, (unsigned long long)hash_rgba(px));
        if (!ok) failures++;
        vkDestroyBuffer(C.dev, vb.buf, nullptr); vkFreeMemory(C.dev, vb.mem, nullptr);
    }

    // =========================================================================
    // CASE 4: 80 Overlapping Stencil-Marked Deferred Lights (Mark + Shade, K_MAX Torture)
    // =========================================================================
    {
        std::vector<Vtx> base;
        push_quad(base, -1.0f, -1.0f, 1.0f, 1.0f, 0.75f, 0.02f, 0.02f, 0.02f, 1.0f, 0.0f);
        std::vector<Vtx> lights;
        for (int i = 0; i < 80; ++i) {
            // Every light covers the center region + unique offset band; each adds ~0.008 R, 0.006 G, 0.004 B
            float offx = -0.35f + 0.008f * (float)(i % 20);
            float offy = -0.35f + 0.008f * (float)(i / 20);
            float r = (i % 2 == 0) ? 0.011f : 0.007f;
            float g = (i % 3 == 0) ? 0.010f : 0.005f;
            float b = (i % 5 == 0) ? 0.012f : 0.004f;
            push_quad(lights, -0.55f + offx, -0.55f + offy, 0.55f + offx, 0.55f + offy, 0.30f, r, g, b, 1.0f, (float)i);
        }
        BufObj vb_b = make_buf(C.pd, C.dev, base.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        BufObj vb_l = make_buf(C.pd, C.dev, lights.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb_b.ptr, base.data(), base.size() * sizeof(Vtx));
        memcpy(vb_l.ptr, lights.data(), lights.size() * sizeof(Vtx));
        auto px = run_and_readback(C, "case4_lights80", [&](VkCommandBuffer cb) {
            float pc0[4] = {0, 0, 0, 0};
            VkDeviceSize off = 0;
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, pc0);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_opaque);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb_b.buf, &off);
            vkCmdDraw(cb, 6, 1, 0, 0);

            vkCmdBindVertexBuffers(cb, 0, 1, &vb_l.buf, &off);
            for (int i = 0; i < 80; ++i) {
                uint32_t inst = (i % 10 == 0) ? 2u : 1u;
                float pc_l[4] = {(inst > 1u) ? 0.04f : 0.0f, 0.0f, 0.0f, 0.0f};
                vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, pc_l);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, (i % 3 == 0) ? pipe_lmark_none : pipe_lmark_back);
                vkCmdDraw(cb, 6, inst, (uint32_t)(i * 6), 0);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_lshade);
                vkCmdDraw(cb, 6, inst, (uint32_t)(i * 6), 0);
            }
        });
        // Center pixel (128, 128) is inside ALL 80 lights!
        float sr = 0.02f, sg = 0.02f, sb = 0.02f;
        for (int i = 0; i < 80; ++i) {
            sr += (i % 2 == 0) ? 0.011f : 0.007f;
            sg += (i % 3 == 0) ? 0.010f : 0.005f;
            sb += (i % 5 == 0) ? 0.012f : 0.004f;
        }
        int er = (int)lroundf(std::min(1.0f, sr) * 255.0f);
        int eg = (int)lroundf(std::min(1.0f, sg) * 255.0f);
        int eb = (int)lroundf(std::min(1.0f, sb) * 255.0f);
        const uint8_t* pC = &px[(128u * C.W + 128u) * 4u];
        // Allow up to ~35 rounding accumulation from 80 UNORM8 additive blends (exact native vs smrast diff checked externally!)
        bool ok = (abs((int)pC[0] - er) <= 35 && abs((int)pC[1] - eg) <= 35 && abs((int)pC[2] - eb) <= 35 && pC[0] > 150);
        printf("[Case 4: deferred_lights_80  ] %s | center=(%u,%u,%u) f32_exp=(%d,%d,%d) hash=%016llx\n",
               ok ? "PASS" : "FAIL", pC[0], pC[1], pC[2], er, eg, eb, (unsigned long long)hash_rgba(px));
        if (!ok) failures++;
        vkDestroyBuffer(C.dev, vb_b.buf, nullptr); vkFreeMemory(C.dev, vb_b.mem, nullptr);
        vkDestroyBuffer(C.dev, vb_l.buf, nullptr); vkFreeMemory(C.dev, vb_l.mem, nullptr);
    }

    // =========================================================================
    // CASE 5: Single Draw 3,000 Non-Opaque Overlapping Triangles in Same Tiles (>2048!)
    // =========================================================================
    {
        // Left half: 3,000 triangles (1,500 quads) additive in 1 single vkCmdDraw(9000, 1, 0, 0)
        // Right half: 3,000 triangles (1,500 quads) non-commutative over-blend where final 400 tris (2600..2999)
        // are bright MAGENTA (0.95, 0.15, 0.90) -> if tile_bins truncated at 2048, right half stays GREEN!
        std::vector<Vtx> v_add, v_over;
        v_add.reserve(9000);
        v_over.reserve(9000);
        for (int q = 0; q < 1500; ++q) {
            // Left half additive: first 1024 quads (2048 tris) add warm RED/GREEN (0.0005 per tri -> wait, use 1/255 step via sparse band:
            // every 10th quad adds 0.0045 -> 150 hits * 0.0045 = 0.675 in UNORM8!). Last 476 quads (tris 2048..2999) add BLUE!
            float jitter = ((q & 7) - 3.5f) * 0.001f;
            bool late_add = (q >= 1024);
            bool active_add = ((q % 4) == 0);
            float ar = (!late_add && active_add) ? 1.0f : 0.0f;
            float ag = (!late_add && active_add) ? 0.5f : 0.0f;
            float ab = (late_add  && active_add) ? 1.0f : 0.0f;
            float aa = active_add ? 0.0045f : 0.0f;
            Vtx a0{-0.95f + jitter, -0.85f, 0.5f, 1.0f, ar, ag, ab, aa, 0, 0, (float)q, 0};
            Vtx a1{-0.05f,          -0.85f + jitter, 0.5f, 1.0f, ar, ag, ab, aa, 1, 0, (float)q, 0};
            Vtx a2{-0.50f,           0.95f + jitter, 0.5f, 1.0f, ar, ag, ab, aa, 0.5f, 1, (float)q, 0};
            v_add.push_back(a0); v_add.push_back(a1); v_add.push_back(a2);
            Vtx a3{-0.95f,          -0.85f + jitter, 0.5f, 1.0f, ar, ag, ab, aa, 0, 0, (float)q, 0};
            Vtx a4{-0.05f + jitter, -0.85f, 0.5f, 1.0f, ar, ag, ab, aa, 1, 0, (float)q, 0};
            Vtx a5{-0.50f + jitter,  0.95f, 0.5f, 1.0f, ar, ag, ab, aa, 0.5f, 1, (float)q, 0};
            v_add.push_back(a3); v_add.push_back(a4); v_add.push_back(a5);

            // Right half non-commutative over-blend: first 1200 quads (2400 tris) are GREEN, last 300 quads (600 tris, indices 2400..2999 > 2048!) are MAGENTA!
            bool late = (q >= 1200);
            float cr = late ? 0.96f : 0.10f;
            float cg = late ? 0.12f : 0.92f;
            float cb = late ? 0.90f : 0.20f;
            float ca = late ? 0.015f : 0.015f;
            Vtx b0{0.05f + jitter, -0.85f, 0.5f, 1.0f, cr, cg, cb, ca, 0, 0, (float)q, 0};
            Vtx b1{0.95f,          -0.85f + jitter, 0.5f, 1.0f, cr, cg, cb, ca, 1, 0, (float)q, 0};
            Vtx b2{0.50f,           0.95f + jitter, 0.5f, 1.0f, cr, cg, cb, ca, 0.5f, 1, (float)q, 0};
            v_over.push_back(b0); v_over.push_back(b1); v_over.push_back(b2);
            Vtx b3{0.05f,          -0.85f + jitter, 0.5f, 1.0f, cr, cg, cb, ca, 0, 0, (float)q, 0};
            Vtx b4{0.95f + jitter, -0.85f, 0.5f, 1.0f, cr, cg, cb, ca, 1, 0, (float)q, 0};
            Vtx b5{0.50f + jitter,  0.95f, 0.5f, 1.0f, cr, cg, cb, ca, 0.5f, 1, (float)q, 0};
            v_over.push_back(b3); v_over.push_back(b4); v_over.push_back(b5);
        }
        BufObj vb_a = make_buf(C.pd, C.dev, v_add.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        BufObj vb_o = make_buf(C.pd, C.dev, v_over.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb_a.ptr, v_add.data(), v_add.size() * sizeof(Vtx));
        memcpy(vb_o.ptr, v_over.data(), v_over.size() * sizeof(Vtx));
        auto px = run_and_readback(C, "case5_nonopaque3000", [&](VkCommandBuffer cb) {
            float pc[4] = {0, 0, 0, 0};
            VkDeviceSize off = 0;
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, pc);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_blend_add);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb_a.buf, &off);
            vkCmdDraw(cb, (uint32_t)v_add.size(), 1, 0, 0);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_blend_over_nd);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb_o.buf, &off);
            vkCmdDraw(cb, (uint32_t)v_over.size(), 1, 0, 0);
        });
        // Exact UNORM8 fixed point for alpha=0.015 toward (0.96,0.12,0.90) is (212,63,197) (step < 0.5/255)!
        const uint8_t* pL = &px[(128u * C.W + 64u) * 4u];
        const uint8_t* pR = &px[(128u * C.W + 192u) * 4u];
        bool ok = (pL[2] >= 200 && pR[0] >= 200 && pR[1] <= 70 && pR[2] >= 185);
        printf("[Case 5: non_opaque_3000_tris] %s | L_add=(%u,%u,%u) R_over=(%u,%u,%u) exp_R=(212,63,197) hash=%016llx\n",
               ok ? "PASS" : "FAIL", pL[0], pL[1], pL[2], pR[0], pR[1], pR[2], (unsigned long long)hash_rgba(px));
        if (!ok) failures++;
        vkDestroyBuffer(C.dev, vb_a.buf, nullptr); vkFreeMemory(C.dev, vb_a.mem, nullptr);
        vkDestroyBuffer(C.dev, vb_o.buf, nullptr); vkFreeMemory(C.dev, vb_o.mem, nullptr);
    }

    // -------------------------------------------------------------------------
    // Case 6: UE4 Reverse-Z Depth Prepass (64 tris -> Hopper PTX) vs BasePass
    //         (24 tris -> small_tri_coop GLSL smrast_bin + 8 tris -> Fused Quad)
    //         under strict VK_COMPARE_OP_EQUAL! Any ±1 ULP depth divergence
    //         rejects pixels and leaves dark clear-color voids/zebra stripes.
    // -------------------------------------------------------------------------
    {
        VkPipeline pipe_revz_prepass = make_pipe(C, pl, vs_m, fs_op_m, true, true, VK_COMPARE_OP_GREATER_OR_EQUAL,
                                                 false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, false, false, stn_noop, stn_noop);
        VkPipeline pipe_revz_base_eq = make_pipe(C, pl, vs_m, fs_op_m, true, false, VK_COMPARE_OP_EQUAL,
                                                 false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, true, false, stn_noop, stn_noop);
        auto make_persp_vtx = [](float ndc_x, float ndc_y, float r, float g, float b) -> Vtx {
            // Non-power-of-two perspective W (1.37..39.7) + sloped Reverse-Z (0.04..0.96)
            float w = 1.37f + 19.31f * (ndc_x + 1.0f) + 9.73f * (ndc_y + 1.0f) + 2.19f * ndc_x * ndc_y;
            float ndc_z = 0.51f + 0.27f * ndc_x - 0.19f * ndc_y + 0.03f * ndc_x * ndc_y;
            return Vtx{ndc_x * w, ndc_y * w, ndc_z * w, w, r, g, b, 1.0f, 0, 0, 0, 0};
        };
        auto emit_grid = [&](std::vector<Vtx>& dst, int nx, int ny, float x0, float x1, float y0, float y1,
                             float r, float g, float b) {
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    float ax = x0 + (x1 - x0) * (float)ix / (float)nx;
                    float bx = x0 + (x1 - x0) * (float)(ix + 1) / (float)nx;
                    float ay = y0 + (y1 - y0) * (float)iy / (float)ny;
                    float by = y0 + (y1 - y0) * (float)(iy + 1) / (float)ny;
                    Vtx v00 = make_persp_vtx(ax, ay, r, g, b);
                    Vtx v10 = make_persp_vtx(bx, ay, r, g, b);
                    Vtx v01 = make_persp_vtx(ax, by, r, g, b);
                    Vtx v11 = make_persp_vtx(bx, by, r, g, b);
                    dst.push_back(v00); dst.push_back(v10); dst.push_back(v11);
                    dst.push_back(v00); dst.push_back(v11); dst.push_back(v01);
                }
            }
        };
        std::vector<Vtx> v_top24, v_bot8, v_prepass64;
        // Top half: 6x2 quads = 24 triangles (hits small_tri_coop GLSL smrast_bin.comp!)
        emit_grid(v_top24, 6, 2, -0.875f, 0.875f, -0.875f, 0.0f, 0.15f, 0.92f, 0.25f);
        // Bottom half: 2x2 quads = 8 triangles (hits Fused Quad / is_single_small!)
        emit_grid(v_bot8,  2, 2, -0.875f, 0.875f,  0.0f,   0.875f, 0.22f, 0.72f, 0.95f);
        // Prepass: all 32 triangles + 32 corner tris = 64 triangles (>24 -> Hopper PTX Bin + Fine!)
        v_prepass64.insert(v_prepass64.end(), v_top24.begin(), v_top24.end());
        v_prepass64.insert(v_prepass64.end(), v_bot8.begin(), v_bot8.end());
        for (int k = 0; k < 32; ++k) {
            float ox = -0.99f + 0.001f * (float)(k & 7);
            float oy = -0.99f + 0.001f * (float)(k >> 3);
            v_prepass64.push_back(make_persp_vtx(ox,          oy,          0.5f, 0.5f, 0.5f));
            v_prepass64.push_back(make_persp_vtx(ox + 0.008f, oy,          0.5f, 0.5f, 0.5f));
            v_prepass64.push_back(make_persp_vtx(ox,          oy + 0.008f, 0.5f, 0.5f, 0.5f));
        }
        BufObj vb_pre = make_buf(C.pd, C.dev, v_prepass64.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        BufObj vb_t24 = make_buf(C.pd, C.dev, v_top24.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        BufObj vb_b8  = make_buf(C.pd, C.dev, v_bot8.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb_pre.ptr, v_prepass64.data(), v_prepass64.size() * sizeof(Vtx));
        memcpy(vb_t24.ptr, v_top24.data(), v_top24.size() * sizeof(Vtx));
        memcpy(vb_b8.ptr,  v_bot8.data(),  v_bot8.size() * sizeof(Vtx));

        auto px_a = run_and_readback(C, "case6_prepass_24vs64_eq", [&](VkCommandBuffer cb) {
            float pc[4] = {0, 0, 0, 0};
            VkDeviceSize off = 0;
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, pc);
            // Pass 1: Depth Prepass (64 tris -> Hopper PTX Bin + Fine)
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_revz_prepass);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb_pre.buf, &off);
            vkCmdDraw(cb, (uint32_t)v_prepass64.size(), 1, 0, 0);
            // Pass 2a: Solo BasePass 24 tris (small_tri_coop GLSL smrast_bin.comp) with strict EQUAL
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_revz_base_eq);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb_t24.buf, &off);
            vkCmdDraw(cb, (uint32_t)v_top24.size(), 1, 0, 0);
        }, 0.0f);

        auto px_b = run_and_readback(C, "case6_prepass_8vs64_eq", [&](VkCommandBuffer cb) {
            float pc[4] = {0, 0, 0, 0};
            VkDeviceSize off = 0;
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, pc);
            // Pass 1: Depth Prepass (64 tris -> Hopper PTX Bin + Fine)
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_revz_prepass);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb_pre.buf, &off);
            vkCmdDraw(cb, (uint32_t)v_prepass64.size(), 1, 0, 0);
            // Pass 2b: Solo BasePass 8 tris (Fused Quad / is_single_small) with strict EQUAL
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_revz_base_eq);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb_b8.buf, &off);
            vkCmdDraw(cb, (uint32_t)v_bot8.size(), 1, 0, 0);
        }, 0.0f);

        uint32_t top_bad = 0, bot_bad = 0;
        for (uint32_t y = 20; y < 126; ++y) {
            for (uint32_t x = 20; x < 236; ++x) {
                const uint8_t* p = &px_a[(y * C.W + x) * 4u];
                if (p[1] < 200) top_bad++; // expected green ~(38,235,64)
            }
        }
        for (uint32_t y = 130; y < 236; ++y) {
            for (uint32_t x = 20; x < 236; ++x) {
                const uint8_t* p = &px_b[(y * C.W + x) * 4u];
                if (p[2] < 200) bot_bad++; // expected cyan ~(56,184,242)
            }
        }
        bool ok = (top_bad == 0 && bot_bad == 0);
        printf("[Case 6: prepass_24vs64_revz_eq] %s | top24_bad=%u/22896 bot8_bad=%u/22896 hash_a=%016llx hash_b=%016llx\n",
               ok ? "PASS" : "FAIL", top_bad, bot_bad,
               (unsigned long long)hash_rgba(px_a), (unsigned long long)hash_rgba(px_b));
        if (!ok) failures++;
        vkDestroyBuffer(C.dev, vb_pre.buf, nullptr); vkFreeMemory(C.dev, vb_pre.mem, nullptr);
        vkDestroyBuffer(C.dev, vb_t24.buf, nullptr); vkFreeMemory(C.dev, vb_t24.mem, nullptr);
        vkDestroyBuffer(C.dev, vb_b8.buf, nullptr);  vkFreeMemory(C.dev, vb_b8.mem, nullptr);
        vkDestroyPipeline(C.dev, pipe_revz_prepass, nullptr);
        vkDestroyPipeline(C.dev, pipe_revz_base_eq, nullptr);
    }

    printf("[test_lossless_diff] SUMMARY: %d/6 PASS (%d failures)\n", 6 - failures, failures);
    fflush(stdout);
    if (C.dev) {
        vkDeviceWaitIdle(C.dev);
        auto dp = [&](VkPipeline& x) { if (x) { vkDestroyPipeline(C.dev, x, nullptr); x = VK_NULL_HANDLE; } };
        dp(pipe_opaque); dp(pipe_disc); dp(pipe_blend_over); dp(pipe_blend_add); dp(pipe_blend_over_nd);
        dp(pipe_lmark_back); dp(pipe_lmark_none); dp(pipe_lshade);
        for (int m = 0; m < 8; ++m) dp(pipe_nanite_bl[m]);
        auto dm = [&](VkShaderModule& x) { if (x) { vkDestroyShaderModule(C.dev, x, nullptr); x = VK_NULL_HANDLE; } };
        dm(vs_m); dm(fs_op_m); dm(fs_disc_m); dm(fs_bl_m);
        for (int m = 0; m < 8; ++m) dm(fs_nanite_m[m]);
        if (pl) vkDestroyPipelineLayout(C.dev, pl, nullptr);
        if (C.cp) vkDestroyCommandPool(C.dev, C.cp, nullptr);
        if (C.fb) vkDestroyFramebuffer(C.dev, C.fb, nullptr);
        if (C.rp) vkDestroyRenderPass(C.dev, C.rp, nullptr);
        if (C.rb.buf) vkDestroyBuffer(C.dev, C.rb.buf, nullptr);
        if (C.rb.mem) vkFreeMemory(C.dev, C.rb.mem, nullptr);
        if (C.ds.view) vkDestroyImageView(C.dev, C.ds.view, nullptr);
        if (C.ds.img) vkDestroyImage(C.dev, C.ds.img, nullptr);
        if (C.ds.mem) vkFreeMemory(C.dev, C.ds.mem, nullptr);
        if (C.col.view) vkDestroyImageView(C.dev, C.col.view, nullptr);
        if (C.col.img) vkDestroyImage(C.dev, C.col.img, nullptr);
        if (C.col.mem) vkFreeMemory(C.dev, C.col.mem, nullptr);
        vkDestroyDevice(C.dev, nullptr);
    }
    if (C.inst) vkDestroyInstance(C.inst, nullptr);
    return failures ? 1 : 0;
}
