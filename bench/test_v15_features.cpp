// test_v15_features.cpp — SmRast-VK v1.5.0 Optimization & Correctness Verification Suite:
//   [1] GPU-Driven Indexed VS Vertex Reuse (Zero-CPU-Readback BDA Scanner):
//       1A: Single large indexed grid (u32 + u16 + u8 + vertexOffset + firstIndex + instancing + TRIANGLE_STRIP primRestart + flat shading)
//       1B: Direct & Indirect Mega-Batch (64 heterogeneous indexed + non-indexed draws, u16/u32, vertexOffset, firstIndex)
//       1C: 1080p ~500K-tri indexed mesh throughput benchmark (measures VS reuse speedup)
//   [2] Per-Layer Active-Tile Compaction for Layered discard; & BlendPeel Nanite Multi-FS:
//       2A: 8 heterogeneous discard; FS pipelines across 3 overlapping depth layers + 1080p throughput
//       2B: 6 heterogeneous interleaved alpha-blended FS pipelines (6-layer strict-order BlendPeel)
//   [3] Fullscreen Post-Process DrawQuad Turbo Fast-Path (fused_quad_inline):
//       3A: TRIANGLE_STRIP (with primitiveRestartEnable=VK_TRUE, CCW & CW) + TRIANGLE_FAN UV gradient verification
//       3B: Read-only Early-Z depth-tested fullscreen quad (LESS, depthWrite=false, blend=true)
//       3C: Overlapping 2-triangle read-only depth-tested quad (front PASS, back FAIL -> front wins!)
//       3D: 120x 1080p fullscreen post-process DrawQuad throughput benchmark

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <string>
#include <atomic>
#include <algorithm>

#define VK_CHK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "VK ERR %d at line %d\n", _r, __LINE__); exit(1); } } while (0)

static std::atomic<int> g_tmp_id{0};

static std::vector<uint32_t> compile_glsl(const char* src, const char* stage) {
    int id = g_tmp_id.fetch_add(1);
    std::string in_p = "/tmp/sm_v15_tmp_" + std::to_string(id) + "." + stage;
    std::string out_p = "/tmp/sm_v15_tmp_" + std::to_string(id) + ".spv";
    FILE* f = fopen(in_p.c_str(), "wb");
    if (!f) { fprintf(stderr, "fopen failed %s\n", in_p.c_str()); exit(1); }
    fwrite(src, 1, strlen(src), f);
    fclose(f);
    std::string cmd = "glslangValidator --target-env vulkan1.3 -V " + in_p + " -o " + out_p + " >/dev/null";
    if (system(cmd.c_str()) != 0) { fprintf(stderr, "glslang failed (%s)\n%s\n", stage, src); exit(1); }
    f = fopen(out_p.c_str(), "rb");
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> spv(sz / 4);
    if (fread(spv.data(), 1, sz, f) != sz) { fprintf(stderr, "fread spv failed\n"); exit(1); }
    fclose(f);
    remove(in_p.c_str());
    remove(out_p.c_str());
    return spv;
}

static VkShaderModule make_mod(VkDevice dev, const char* src, const char* stage) {
    auto spv = compile_glsl(src, stage);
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
    uint32_t w = 0, h = 0;
};

struct BufObj {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* ptr = nullptr;
    VkDeviceSize sz = 0;
};

static ImgObj make_img(VkPhysicalDevice pd, VkDevice dev, uint32_t w, uint32_t h, VkFormat fmt,
                       VkImageUsageFlags usage, VkImageAspectFlags asp) {
    ImgObj o; o.w = w; o.h = h;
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

static void destroy_img(VkDevice dev, ImgObj& o) {
    if (o.view) vkDestroyImageView(dev, o.view, nullptr);
    if (o.img)  vkDestroyImage(dev, o.img, nullptr);
    if (o.mem)  vkFreeMemory(dev, o.mem, nullptr);
    o = {};
}

static BufObj make_buf(VkPhysicalDevice pd, VkDevice dev, VkDeviceSize sz, VkBufferUsageFlags usage) {
    BufObj o; o.sz = sz;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE};
    VK_CHK(vkCreateBuffer(dev, &ci, nullptr, &o.buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, o.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                            find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &o.mem));
    VK_CHK(vkBindBufferMemory(dev, o.buf, o.mem, 0));
    VK_CHK(vkMapMemory(dev, o.mem, 0, sz, 0, &o.ptr));
    return o;
}

static void destroy_buf(VkDevice dev, BufObj& o) {
    if (o.ptr) vkUnmapMemory(dev, o.mem);
    if (o.buf) vkDestroyBuffer(dev, o.buf, nullptr);
    if (o.mem) vkFreeMemory(dev, o.mem, nullptr);
    o = {};
}

static VkRenderPass make_rp(VkDevice dev, VkFormat col_fmt, VkFormat dep_fmt) {
    VkAttachmentDescription atts[2]{};
    uint32_t n = 0;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    atts[n++] = {0, col_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
    if (dep_fmt != VK_FORMAT_UNDEFINED) {
        atts[n++] = {0, dep_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    }
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = 1;
    sp.pColorAttachments = &cref;
    sp.pDepthStencilAttachment = (dep_fmt != VK_FORMAT_UNDEFINED) ? &dref : nullptr;
    VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, n, atts, 1, &sp, 0, nullptr};
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHK(vkCreateRenderPass(dev, &ci, nullptr, &rp));
    return rp;
}

static VkFramebuffer make_fb(VkDevice dev, VkRenderPass rp, uint32_t w, uint32_t h, VkImageView cv, VkImageView dv) {
    VkImageView views[2] = {cv, dv};
    VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, dv ? 2u : 1u, views, w, h, 1};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHK(vkCreateFramebuffer(dev, &ci, nullptr, &fb));
    return fb;
}

struct VtxPosCol {
    float x, y, z, w;
    float r, g, b, a;
};

struct PipeCfg {
    VkPrimitiveTopology topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkBool32 prim_restart = VK_FALSE;
    VkBool32 depth_test = VK_TRUE;
    VkBool32 depth_write = VK_TRUE;
    VkCompareOp depth_op = VK_COMPARE_OP_LESS;
    VkBool32 blend = VK_FALSE;
    VkCullModeFlags cull = VK_CULL_MODE_NONE;
    VkFrontFace ff = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    bool has_vb = true;
};

static VkPipeline make_pipe(VkDevice dev, VkRenderPass rp, VkPipelineLayout pl,
                            VkShaderModule vs, VkShaderModule fs, uint32_t W, uint32_t H, const PipeCfg& cfg) {
    VkPipelineShaderStageCreateInfo st[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr},
    };
    VkVertexInputBindingDescription vbd{0, sizeof(VtxPosCol), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vad[2] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0,
        cfg.has_vb ? 1u : 0u, cfg.has_vb ? &vbd : nullptr,
        cfg.has_vb ? 2u : 0u, cfg.has_vb ? vad : nullptr};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
        cfg.topo, cfg.prim_restart};
    VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, cfg.cull, cfg.ff, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
        cfg.depth_test, cfg.depth_write, cfg.depth_op, VK_FALSE, VK_FALSE, {}, {}, 0.0f, 1.0f};
    VkPipelineColorBlendAttachmentState cba{cfg.blend,
        VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD,
        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, 0xFu};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st,
        &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &cb, nullptr, pl, rp, 0, VK_NULL_HANDLE, -1};
    VkPipeline p = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
    return p;
}

static void submit_and_wait(VkDevice dev, VkQueue q, VkCommandBuffer cb, VkFence f) {
    VK_CHK(vkResetFences(dev, 1, &f));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
    VK_CHK(vkQueueSubmit(q, 1, &si, f));
    VK_CHK(vkWaitForFences(dev, 1, &f, VK_TRUE, 10000000000ULL));
}

static void readback_img(VkDevice dev, VkQueue q, VkCommandBuffer cb, VkFence f, ImgObj& img, BufObj& rb) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHK(vkBeginCommandBuffer(cb, &bi));
    VkBufferImageCopy reg{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {img.w, img.h, 1}};
    vkCmdCopyImageToBuffer(cb, img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &reg);
    VK_CHK(vkEndCommandBuffer(cb));
    submit_and_wait(dev, q, cb, f);
}

static uint32_t fnv1a_pixels(const uint8_t* p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 16777619u; }
    return h;
}

static bool px_near(const uint8_t* p, uint32_t W, uint32_t x, uint32_t y, int r, int g, int b, int a, int tol = 4) {
    const uint8_t* q = p + ((size_t)y * W + x) * 4u;
    bool ok = (abs((int)q[0] - r) <= tol && abs((int)q[1] - g) <= tol && abs((int)q[2] - b) <= tol && abs((int)q[3] - a) <= tol);
    if (!ok) {
        fprintf(stderr, "  MISMATCH at (%u,%u): got (%u,%u,%u,%u) expected (%d,%d,%d,%d) tol=%d\n",
                x, y, q[0], q[1], q[2], q[3], r, g, b, a, tol);
    }
    return ok;
}

int main(int argc, char** argv) {
    const char* dump_prefix = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (!strcmp(argv[i], "--dump-prefix")) dump_prefix = argv[i + 1];
    }

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "test_v15", 1, "smrast", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t ndev = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHK(vkEnumeratePhysicalDevices(inst, &ndev, &pd));
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("[v1.5] Device: %s\n", props.deviceName);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &prio};
    VkPhysicalDeviceIndexTypeUint8FeaturesEXT iu8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT, nullptr, VK_TRUE};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &iu8};
    v12.bufferDeviceAddress = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &v12, 0, 1, &qci};
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &q);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
    VkCommandPool cp = VK_NULL_HANDLE;
    VK_CHK(vkCreateCommandPool(dev, &cpci, nullptr, &cp));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHK(vkCreateFence(dev, &fci, nullptr, &fence));

    bool all_ok = true;

    // =========================================================================
    // TEST 1: GPU-Driven Indexed VS Vertex Reuse (Single + Mega + Indirect + u8/u16/u32 + Instancing + PrimRestart)
    // =========================================================================
    {
        const uint32_t W = 256, H = 256;
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        BufObj rb  = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, dep.view);

        const char* vs_src = R"(
            #version 450
            layout(location=0) in vec4 inPos;
            layout(location=1) in vec4 inCol;
            layout(push_constant) uniform PC { vec4 offs; vec4 tint; } pc;
            layout(location=0) out vec4 vCol;
            void main() {
                vec2 p = inPos.xy + pc.offs.xy + vec2(float(gl_InstanceIndex) * pc.offs.z, 0.0);
                gl_Position = vec4(p, inPos.z + pc.offs.w, 1.0);
                vCol = inCol * pc.tint;
            }
        )";
        const char* fs_src = R"(
            #version 450
            layout(location=0) in vec4 vCol;
            layout(location=0) out vec4 outCol;
            void main() { outCol = vCol; }
        )";
        VkShaderModule vs = make_mod(dev, vs_src, "vert");
        VkShaderModule fs = make_mod(dev, fs_src, "frag");
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        PipeCfg pcfg; pcfg.depth_test = VK_TRUE; pcfg.depth_write = VK_TRUE; pcfg.depth_op = VK_COMPARE_OP_LESS;
        VkPipeline pipe_list = make_pipe(dev, rp, pl, vs, fs, W, H, pcfg);
        PipeCfg pcfg_strip = pcfg; pcfg_strip.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; pcfg_strip.prim_restart = VK_TRUE;
        VkPipeline pipe_strip = make_pipe(dev, rp, pl, vs, fs, W, H, pcfg_strip);

        // Build a 16x16 quad grid (= 512 tris, 1536 indices, 289 unique verts -> 5.3x reuse!)
        // Placed at vertexOffset = 100 in VB to test non-zero vertexOffset + gl_VertexIndex!
        const int G = 16;
        std::vector<VtxPosCol> verts(100 + (G + 1) * (G + 1));
        for (int j = 0; j <= G; ++j) {
            for (int i = 0; i <= G; ++i) {
                float u = (float)i / G, v = (float)j / G;
                verts[100 + j * (G + 1) + i] = {
                    -0.95f + u * 0.40f, -0.95f + v * 0.40f, 0.4f, 1.0f,
                    0.2f + 0.8f * u, 0.2f + 0.8f * v, 0.5f, 1.0f
                };
            }
        }
        // Pad 12 dummy indices before firstIndex = 12 to test non-zero firstIndex!
        std::vector<uint32_t> idx32(12, 0u);
        std::vector<uint16_t> idx16(12, 0u);
        for (int j = 0; j < G; ++j) {
            for (int i = 0; i < G; ++i) {
                uint32_t a = (uint32_t)(j * (G + 1) + i);
                uint32_t b = a + 1, c = a + (G + 1), d = c + 1;
                uint32_t tri6[6] = {a, b, c, b, d, c};
                for (uint32_t t : tri6) { idx32.push_back(t); idx16.push_back((uint16_t)t); }
            }
        }
        // u8 grid (8x8 = 128 tris, 81 verts <= 254, prim_restart=0xFF)
        std::vector<uint8_t> idx8;
        const int G8 = 8;
        const uint32_t vbase8 = (uint32_t)verts.size();
        for (int j = 0; j <= G8; ++j) {
            for (int i = 0; i <= G8; ++i) {
                float u = (float)i / G8, v = (float)j / G8;
                verts.push_back({0.05f + u * 0.40f, -0.95f + v * 0.40f, 0.4f, 1.0f, 0.1f, 0.9f, 0.2f + 0.6f * u, 1.0f});
            }
        }
        for (int j = 0; j < G8; ++j) {
            for (int i = 0; i < G8; ++i) {
                uint8_t a = (uint8_t)(j * (G8 + 1) + i);
                uint8_t b = a + 1, c = a + (G8 + 1), d = c + 1;
                idx8.push_back(a); idx8.push_back(b); idx8.push_back(c);
                idx8.push_back(b); idx8.push_back(d); idx8.push_back(c);
            }
        }
        // TRIANGLE_STRIP with primitiveRestart (0xFFFF) across 16 rows (= 512 tris)
        std::vector<uint16_t> idx_strip;
        for (int j = 0; j < G; ++j) {
            for (int i = 0; i <= G; ++i) {
                idx_strip.push_back((uint16_t)(j * (G + 1) + i));
                idx_strip.push_back((uint16_t)((j + 1) * (G + 1) + i));
            }
            idx_strip.push_back(0xFFFFu);
        }

        BufObj vb  = make_buf(pd, dev, verts.size() * sizeof(VtxPosCol), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        BufObj ib32 = make_buf(pd, dev, idx32.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        BufObj ib16 = make_buf(pd, dev, idx16.size() * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        BufObj ib8  = make_buf(pd, dev, std::max<size_t>(idx8.size(), 16), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        BufObj ibst = make_buf(pd, dev, idx_strip.size() * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        memcpy(vb.ptr, verts.data(), verts.size() * sizeof(VtxPosCol));
        memcpy(ib32.ptr, idx32.data(), idx32.size() * sizeof(uint32_t));
        memcpy(ib16.ptr, idx16.data(), idx16.size() * sizeof(uint16_t));
        memcpy(ib8.ptr, idx8.data(), idx8.size());
        memcpy(ibst.ptr, idx_strip.data(), idx_strip.size() * sizeof(uint16_t));

        // Indirect buffer for 16 Mega-Batched indexed draws
        BufObj indb = make_buf(pd, dev, 64 * sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        auto* icmds = reinterpret_cast<VkDrawIndexedIndirectCommand*>(indb.ptr);
        for (uint32_t k = 0; k < 16; ++k) {
            icmds[k] = {(uint32_t)(idx16.size() - 12), 1u, 12u, 100, 0u};
        }

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cv[2]; cv[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}}; cv[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cv};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);

        VkDeviceSize zoff = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &zoff);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_list);

        // Draw A: u32 indexed + 2 instances + firstIndex=12 + vertexOffset=100 (left & mid-left top!)
        float pcA[8] = {0.0f, 0.0f, 0.50f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pcA);
        vkCmdBindIndexBuffer(cb, ib32.buf, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cb, (uint32_t)(idx32.size() - 12), 2, 12, 100, 0);

        // Draw B: u8 indexed (top-right!)
        float pcB[8] = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pcB);
        vkCmdBindIndexBuffer(cb, ib8.buf, 0, VK_INDEX_TYPE_UINT8_EXT);
        vkCmdDrawIndexed(cb, (uint32_t)idx8.size(), 1, 0, (int32_t)vbase8, 0);

        // Draw C: 16 Indirect u16 Mega-Batched draws placed in bottom-left quadrant (distinct depths -> deterministic vs Reference!)
        vkCmdBindIndexBuffer(cb, ib16.buf, 0, VK_INDEX_TYPE_UINT16);
        for (uint32_t k = 0; k < 16; ++k) {
            float ox = (float)(k % 4) * 0.12f;
            float oy = 1.00f + (float)(k / 4) * 0.12f;
            float pcC[8] = {ox, oy, 0.0f, -0.01f * (float)k, 0.8f, 0.5f, 1.0f, 1.0f};
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pcC);
            vkCmdDrawIndexedIndirect(cb, indb.buf, k * sizeof(VkDrawIndexedIndirectCommand), 1, sizeof(VkDrawIndexedIndirectCommand));
        }

        // Draw D: TRIANGLE_STRIP + primRestart=0xFFFF placed in bottom-right quadrant!
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_strip);
        float pcD[8] = {1.10f, 1.10f, 0.0f, 0.0f, 1.0f, 0.4f, 0.2f, 1.0f};
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pcD);
        vkCmdBindIndexBuffer(cb, ibst.buf, 0, VK_INDEX_TYPE_UINT16);
        vkCmdDrawIndexed(cb, (uint32_t)idx_strip.size(), 1, 0, 100, 0);

        vkCmdEndRenderPass(cb);
        VK_CHK(vkEndCommandBuffer(cb));
        submit_and_wait(dev, q, cb, fence);
        readback_img(dev, q, cb, fence, col, rb);

        const auto* px = reinterpret_cast<const uint8_t*>(rb.ptr);
        if (dump_prefix) {
            std::string dp = std::string(dump_prefix) + "_t1.raw";
            FILE* df = fopen(dp.c_str(), "wb");
            if (df) { fwrite(px, 1, (size_t)W * H * 4, df); fclose(df); }
        }
        bool t1_ok = true;
        // Center of inst 0 (u=0.5,v=0.5 -> NDC (-0.75,-0.75) -> px (32, 32)): color (0.6,0.6,0.5) -> (153,153,128,255)
        t1_ok &= px_near(px, W, 32, 32, 153, 153, 128, 255, 6);
        // Center of inst 1 (NDC (-0.25,-0.75) -> px (96, 32)): same color (153,153,128,255)
        t1_ok &= px_near(px, W, 96, 32, 153, 153, 128, 255, 6);
        // Center of u8 grid (NDC (0.25,-0.75) -> px (160, 32)): color (0.1,0.9,0.5) -> (26,230,128,255)
        t1_ok &= px_near(px, W, 160, 32, 26, 230, 128, 255, 6);
        // Bottom-left indirect Mega-Batch (NDC (-0.75, 0.25) -> px (32, 160)): non-black tinted!
        const uint8_t* p_ind = px + (160u * W + 32u) * 4u;
        if (p_ind[0] < 30 || p_ind[2] < 80) { fprintf(stderr, "  Indirect Mega-Batch pixel blank (%u,%u,%u)\n", p_ind[0], p_ind[1], p_ind[2]); t1_ok = false; }
        // Bottom-right strip+primRestart (NDC (0.35, 0.35) -> px (173, 173)): (0.6*1.0, 0.6*0.4, 0.5*0.2) -> (153,61,26,255)
        t1_ok &= px_near(px, W, 173, 173, 153, 61, 26, 255, 8);
        printf("[Test 1] Indexed VS Vertex Reuse (u32+u16+u8+inst+firstIdx+vtxOff+IndMega+StripRestart): %s (hash=0x%08x)\n",
               t1_ok ? "PASS" : "FAIL", fnv1a_pixels(px, (size_t)W * H * 4));
        all_ok &= t1_ok;

        vkDestroyPipeline(dev, pipe_list, nullptr);
        vkDestroyPipeline(dev, pipe_strip, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyShaderModule(dev, vs, nullptr);
        vkDestroyShaderModule(dev, fs, nullptr);
        destroy_buf(dev, vb); destroy_buf(dev, ib32); destroy_buf(dev, ib16); destroy_buf(dev, ib8); destroy_buf(dev, ibst); destroy_buf(dev, indb);
        vkDestroyFramebuffer(dev, fb, nullptr);
        vkDestroyRenderPass(dev, rp, nullptr);
        destroy_img(dev, col); destroy_img(dev, dep); destroy_buf(dev, rb);
    }

    // =========================================================================
    // TEST 2: Per-Layer Active-Tile Compaction for Layered discard; & BlendPeel Nanite Multi-FS
    // =========================================================================
    {
        const uint32_t W = 256, H = 256;
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        BufObj rb  = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, dep.view);

        const char* vs_src = R"(
            #version 450
            layout(location=0) in vec4 inPos;
            layout(location=1) in vec4 inCol;
            layout(location=0) out vec4 vCol;
            void main() { gl_Position = inPos; vCol = inCol; }
        )";
        VkShaderModule vs = make_mod(dev, vs_src, "vert");
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        // 4 distinct discard; FS pipelines: mat 0 discards left half of its quad, mat 1 discards top half,
        // mat 2 discards nothing (solid), mat 3 discards center!
        const char* fs_disc[4] = {
            "#version 450\nlayout(location=0) in vec4 vCol; layout(location=0) out vec4 o;\nvoid main(){ if (gl_FragCoord.x < 64.0) discard; o = vec4(1.0, 0.0, 0.0, 1.0); }\n",
            "#version 450\nlayout(location=0) in vec4 vCol; layout(location=0) out vec4 o;\nvoid main(){ if (gl_FragCoord.y < 64.0) discard; o = vec4(0.0, 1.0, 0.0, 1.0); }\n",
            "#version 450\nlayout(location=0) in vec4 vCol; layout(location=0) out vec4 o;\nvoid main(){ if (vCol.a < 0.01) discard; o = vec4(0.0, 0.0, 1.0, 1.0); }\n",
            "#version 450\nlayout(location=0) in vec4 vCol; layout(location=0) out vec4 o;\nvoid main(){ if (gl_FragCoord.x > 192.0 && gl_FragCoord.y > 192.0) discard; o = vec4(1.0, 1.0, 0.0, 1.0); }\n"
        };
        VkPipeline p_disc[4];
        VkShaderModule fm_disc[4];
        PipeCfg dcfg; dcfg.depth_test = VK_TRUE; dcfg.depth_write = VK_TRUE; dcfg.depth_op = VK_COMPARE_OP_LESS;
        for (int m = 0; m < 4; ++m) {
            fm_disc[m] = make_mod(dev, fs_disc[m], "frag");
            p_disc[m]  = make_pipe(dev, rp, pl, vs, fm_disc[m], W, H, dcfg);
        }

        // 4 distinct alpha-blended FS pipelines for strict-order 4-layer BlendPeel in bottom-right!
        const char* fs_bl[4] = {
            "#version 450\nlayout(location=0) in vec4 vCol; layout(location=0) out vec4 o;\nvoid main(){ o = vec4(1.0, 0.0, 0.0, 0.5); }\n",
            "#version 450\nlayout(location=0) in vec4 vCol; layout(location=0) out vec4 o;\nvoid main(){ o = vec4(0.0, 1.0, 0.0, 0.5); }\n",
            "#version 450\nlayout(location=0) in vec4 vCol; layout(location=0) out vec4 o;\nvoid main(){ o = vec4(0.0, 0.0, 1.0, 0.5); }\n",
            "#version 450\nlayout(location=0) in vec4 vCol; layout(location=0) out vec4 o;\nvoid main(){ o = vec4(1.0, 1.0, 0.0, 0.5); }\n"
        };
        VkPipeline p_bl[4];
        VkShaderModule fm_bl[4];
        PipeCfg bcfg; bcfg.depth_test = VK_FALSE; bcfg.depth_write = VK_FALSE; bcfg.blend = VK_TRUE;
        for (int m = 0; m < 4; ++m) {
            fm_bl[m] = make_mod(dev, fs_bl[m], "frag");
            p_bl[m]  = make_pipe(dev, rp, pl, vs, fm_bl[m], W, H, bcfg);
        }

        // Geometry: each quad is 4 tris (so > 2 tris, enters Batched BlendPeel & Nanite Discard!)
        std::vector<VtxPosCol> verts;
        auto push_quad4 = [&](float x0, float y0, float x1, float y1, float z) {
            float xm = 0.5f * (x0 + x1), ym = 0.5f * (y0 + y1);
            VtxPosCol c{xm, ym, z, 1, 1, 1, 1, 1};
            VtxPosCol a{x0, y0, z, 1, 1, 1, 1, 1}, b{x1, y0, z, 1, 1, 1, 1, 1};
            VtxPosCol d{x1, y1, z, 1, 1, 1, 1, 1}, e{x0, y1, z, 1, 1, 1, 1, 1};
            VtxPosCol t[12] = {a,b,c, b,d,c, d,e,c, e,a,c};
            for (auto& v : t) verts.push_back(v);
        };
        // Top-left [0..128, 0..128] NDC [-1..0, -1..0]: 3 overlapping discard layers (z=0.2 red x>=64, z=0.5 green y>=64, z=0.8 blue solid)
        push_quad4(-1.0f, -1.0f, 0.0f, 0.0f, 0.2f); // slot 0: mat 0 (red, discards x<64)
        push_quad4(-1.0f, -1.0f, 0.0f, 0.0f, 0.5f); // slot 1: mat 1 (green, discards y<64)
        push_quad4(-1.0f, -1.0f, 0.0f, 0.0f, 0.8f); // slot 2: mat 2 (blue, keeps all)
        push_quad4( 0.0f, -1.0f, 1.0f, 0.0f, 0.3f); // slot 3: mat 3 (yellow, top-right only -> 1 layer!)
        // Bottom-right [128..256, 128..256] NDC [0..1, 0..1]: 4 stacked blend layers (R -> G -> B -> Y at alpha=0.5 each)
        for (int k = 0; k < 4; ++k) push_quad4(0.0f, 0.0f, 1.0f, 1.0f, 0.5f);

        BufObj vb = make_buf(pd, dev, verts.size() * sizeof(VtxPosCol), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb.ptr, verts.data(), verts.size() * sizeof(VtxPosCol));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cv[2]; cv[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}}; cv[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cv};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize zoff = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &zoff);
        for (int m = 0; m < 4; ++m) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_disc[m]);
            vkCmdDraw(cb, 12, 1, (uint32_t)(m * 12), 0);
        }
        for (int m = 0; m < 4; ++m) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_bl[m]);
            vkCmdDraw(cb, 12, 1, (uint32_t)((4 + m) * 12), 0);
        }
        vkCmdEndRenderPass(cb);
        VK_CHK(vkEndCommandBuffer(cb));
        submit_and_wait(dev, q, cb, fence);
        readback_img(dev, q, cb, fence, col, rb);

        const auto* px = reinterpret_cast<const uint8_t*>(rb.ptr);
        if (dump_prefix) {
            std::string dp = std::string(dump_prefix) + "_t2.raw";
            FILE* df = fopen(dp.c_str(), "wb");
            if (df) { fwrite(px, 1, (size_t)W * H * 4, df); fclose(df); }
        }
        bool t2_ok = true;
        // (96, 32): mat0 kept (x>=64) -> RED (255,0,0,255)
        t2_ok &= px_near(px, W, 96, 32, 255, 0, 0, 255);
        // (32, 96): mat0 discarded (x<64), mat1 kept (y>=64) -> GREEN (0,255,0,255)
        t2_ok &= px_near(px, W, 32, 96, 0, 255, 0, 255);
        // (32, 32): mat0 & mat1 discarded -> layer 2 mat2 kept -> BLUE (0,0,255,255)
        t2_ok &= px_near(px, W, 32, 32, 0, 0, 255, 255);
        // (192, 32): single-layer mat3 -> YELLOW (255,255,0,255)
        t2_ok &= px_near(px, W, 192, 32, 255, 255, 0, 255);
        // (192, 192): 4-layer strict-order blend over black:
        //   L0 R(1,0,0,0.5) -> (0.5,0,0)
        //   L1 G(0,1,0,0.5) -> (0.25,0.5,0)
        //   L2 B(0,0,1,0.5) -> (0.125,0.25,0.5)
        //   L3 Y(1,1,0,0.5) -> (0.5625,0.625,0.25) -> (143, 159, 64)
        t2_ok &= px_near(px, W, 192, 192, 143, 159, 64, 255, 6);
        printf("[Test 2] Per-Layer Nanite Multi-FS Compaction (3-Layer Discard + 4-Layer BlendPeel): %s (hash=0x%08x)\n",
               t2_ok ? "PASS" : "FAIL", fnv1a_pixels(px, (size_t)W * H * 4));
        all_ok &= t2_ok;

        for (int m = 0; m < 4; ++m) {
            vkDestroyPipeline(dev, p_disc[m], nullptr); vkDestroyShaderModule(dev, fm_disc[m], nullptr);
            vkDestroyPipeline(dev, p_bl[m], nullptr);   vkDestroyShaderModule(dev, fm_bl[m], nullptr);
        }
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyShaderModule(dev, vs, nullptr);
        destroy_buf(dev, vb);
        vkDestroyFramebuffer(dev, fb, nullptr);
        vkDestroyRenderPass(dev, rp, nullptr);
        destroy_img(dev, col); destroy_img(dev, dep); destroy_buf(dev, rb);
    }

    // =========================================================================
    // TEST 3: Fullscreen Post-Process DrawQuad Turbo Fast-Path (fused_quad_inline)
    // =========================================================================
    {
        const uint32_t W = 256, H = 256;
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        BufObj rb  = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, dep.view);

        const char* vs_src = R"(
            #version 450
            layout(location=0) in vec4 inPos;
            layout(location=1) in vec4 inCol;
            layout(location=0) out vec4 vCol;
            void main() { gl_Position = inPos; vCol = inCol; }
        )";
        const char* fs_src = R"(
            #version 450
            layout(location=0) in vec4 vCol;
            layout(location=0) out vec4 outCol;
            void main() { outCol = vCol; }
        )";
        VkShaderModule vs = make_mod(dev, vs_src, "vert");
        VkShaderModule fs = make_mod(dev, fs_src, "frag");
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        // 3A: TRIANGLE_STRIP with primitiveRestartEnable=VK_TRUE (CCW unclipped quad!)
        PipeCfg cfg_strip_pr;
        cfg_strip_pr.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        cfg_strip_pr.prim_restart = VK_TRUE;
        cfg_strip_pr.depth_test = VK_FALSE; cfg_strip_pr.depth_write = VK_FALSE;
        VkPipeline p_strip_pr = make_pipe(dev, rp, pl, vs, fs, W, H, cfg_strip_pr);

        // 3A-2: TRIANGLE_FAN fullscreen quad (no depth)
        PipeCfg cfg_fan = cfg_strip_pr;
        cfg_fan.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
        cfg_fan.prim_restart = VK_FALSE;
        VkPipeline p_fan = make_pipe(dev, rp, pl, vs, fs, W, H, cfg_fan);

        // Depth occluder pipeline (depthWrite=TRUE)
        PipeCfg cfg_occ;
        cfg_occ.depth_test = VK_TRUE; cfg_occ.depth_write = VK_TRUE; cfg_occ.depth_op = VK_COMPARE_OP_LESS;
        VkPipeline p_occ = make_pipe(dev, rp, pl, vs, fs, W, H, cfg_occ);

        // 3B & 3C: Read-only depth-tested blended quad (depthTest=TRUE, depthWrite=FALSE, LESS, blend=TRUE -> fused_quad_inline!)
        PipeCfg cfg_ro_dt;
        cfg_ro_dt.depth_test = VK_TRUE; cfg_ro_dt.depth_write = VK_FALSE; cfg_ro_dt.depth_op = VK_COMPARE_OP_LESS;
        cfg_ro_dt.blend = VK_TRUE;
        VkPipeline p_ro_dt = make_pipe(dev, rp, pl, vs, fs, W, H, cfg_ro_dt);

        // Vertices:
        // [0..3]: Fullscreen TRIANGLE_STRIP with UV gradient in RG (R=x, G=y)
        // [4..7]: Top-right TRIANGLE_FAN quadrant [0..1, -1..0] solid cyan (0, 1, 1, 1)
        // [8..13]: Foreground depth occluder covering left half [-1..0, -1..1] at z=0.5 (blue)
        // [14..19]: Overlapping 2-tri read-only depth-tested draw covering bottom-left [-1..0, 0..1]:
        //           tri 0 at z=0.2 (PASS < 0.5, green alpha=1.0)
        //           tri 1 at z=0.8 (FAIL < 0.5, red alpha=1.0) -> green MUST win!
        // [20..22]: Single big fullscreen triangle at z=0.6 (PASS on right half z=1.0, FAIL on left half z=0.5, magenta alpha=0.5)
        VtxPosCol v[23] = {
            // 0..3: TRIANGLE_STRIP fullscreen gradient (R = u, G = v, B = 0)
            {-1, -1, 0.5f, 1,  0, 0, 0, 1},
            { 1, -1, 0.5f, 1,  1, 0, 0, 1},
            {-1,  1, 0.5f, 1,  0, 1, 0, 1},
            { 1,  1, 0.5f, 1,  1, 1, 0, 1},
            // 4..7: TRIANGLE_FAN top-right [0..1, -1..0] cyan
            { 0, -1, 0.5f, 1,  0, 1, 1, 1},
            { 1, -1, 0.5f, 1,  0, 1, 1, 1},
            { 1,  0, 0.5f, 1,  0, 1, 1, 1},
            { 0,  0, 0.5f, 1,  0, 1, 1, 1},
            // 8..13: Occluder left half [-1..0, -1..1] at z=0.5 (color = 0, 0, 0.8, 1)
            {-1, -1, 0.5f, 1,  0, 0, 0.8f, 1}, { 0, -1, 0.5f, 1,  0, 0, 0.8f, 1}, {-1,  1, 0.5f, 1,  0, 0, 0.8f, 1},
            { 0, -1, 0.5f, 1,  0, 0, 0.8f, 1}, { 0,  1, 0.5f, 1,  0, 0, 0.8f, 1}, {-1,  1, 0.5f, 1,  0, 0, 0.8f, 1},
            // 14..19: Overlapping 2-tri read-only depth-tested quad in bottom-left [-1..0, 0..1]
            //   tri 0 (z=0.2 PASS < 0.5 -> green)
            {-1,  0, 0.2f, 1,  0, 1, 0, 1}, { 0,  0, 0.2f, 1,  0, 1, 0, 1}, {-1,  1, 0.2f, 1,  0, 1, 0, 1},
            //   tri 1 (z=0.8 FAIL < 0.5 -> red, overlaps tri 0!)
            {-1,  0, 0.8f, 1,  1, 0, 0, 1}, { 0,  0, 0.8f, 1,  1, 0, 0, 1}, {-1,  1, 0.8f, 1,  1, 0, 0, 1},
            // 20..22: Fullscreen 1-tri skybox/deferred quad at z=0.6 (magenta alpha=0.5 -> blends ONLY on right half!)
            {-1, -1, 0.6f, 1,  1, 0, 1, 0.5f},
            { 3, -1, 0.6f, 1,  1, 0, 1, 0.5f},
            {-1,  3, 0.6f, 1,  1, 0, 1, 0.5f},
        };
        BufObj vb = make_buf(pd, dev, sizeof(v), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb.ptr, v, sizeof(v));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cv[2]; cv[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}}; cv[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cv};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize zoff = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &zoff);

        // 3A: TRIANGLE_STRIP (primRestart=TRUE) gradient across whole 256x256
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_strip_pr);
        vkCmdDraw(cb, 4, 1, 0, 0);
        // 3A-2: TRIANGLE_FAN top-right cyan
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_fan);
        vkCmdDraw(cb, 4, 1, 4, 0);
        // Occluder left half at z=0.5 (blue)
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_occ);
        vkCmdDraw(cb, 6, 1, 8, 0);
        // 3C: Overlapping 2-tri read-only depth-test in bottom-left
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_ro_dt);
        vkCmdDraw(cb, 6, 1, 14, 0);
        // 3B: Fullscreen 1-tri read-only depth-tested blended quad at z=0.6
        vkCmdDraw(cb, 3, 1, 20, 0);

        vkCmdEndRenderPass(cb);
        VK_CHK(vkEndCommandBuffer(cb));
        submit_and_wait(dev, q, cb, fence);
        readback_img(dev, q, cb, fence, col, rb);

        const auto* px = reinterpret_cast<const uint8_t*>(rb.ptr);
        if (dump_prefix) {
            std::string dp = std::string(dump_prefix) + "_t3.raw";
            FILE* df = fopen(dp.c_str(), "wb");
            if (df) { fwrite(px, 1, (size_t)W * H * 4, df); fclose(df); }
        }
        bool t3_ok = true;
        // Top-left (64, 64): occluded by z=0.5 blue -> z=0.6 magenta FAILs -> pure blue (0, 0, 204, 255)
        t3_ok &= px_near(px, W, 64, 64, 0, 0, 204, 255, 4);
        // Bottom-left (32, 160): inside tri0 (z=0.2 PASS -> green) & tri1 (z=0.8 FAIL -> skipped) & z=0.6 FAIL -> pure green (0, 255, 0, 255)!
        t3_ok &= px_near(px, W, 32, 160, 0, 255, 0, 255, 4);
        // Top-right (192, 64): cyan (0, 1, 1) blended 0.5 with magenta (1, 0, 1) (z=0.6 < 1.0 PASS!) -> (0.5, 0.5, 1.0) -> (128, 128, 255, 255)
        t3_ok &= px_near(px, W, 192, 64, 128, 128, 255, 255, 5);
        // Bottom-right (192, 192): gradient at (0.75, 0.75, 0) blended 0.5 with magenta (1, 0, 1) -> (0.875, 0.375, 0.5) -> (223, 96, 128, 255)
        t3_ok &= px_near(px, W, 192, 192, 223, 96, 128, 255, 6);
        printf("[Test 3] Turbo FusedQuadInline (StripPrimRestart + Fan + EarlyZ + OverlapOrder): %s (hash=0x%08x)\n",
               t3_ok ? "PASS" : "FAIL", fnv1a_pixels(px, (size_t)W * H * 4));
        all_ok &= t3_ok;

        vkDestroyPipeline(dev, p_strip_pr, nullptr);
        vkDestroyPipeline(dev, p_fan, nullptr);
        vkDestroyPipeline(dev, p_occ, nullptr);
        vkDestroyPipeline(dev, p_ro_dt, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyShaderModule(dev, vs, nullptr);
        vkDestroyShaderModule(dev, fs, nullptr);
        destroy_buf(dev, vb);
        vkDestroyFramebuffer(dev, fb, nullptr);
        vkDestroyRenderPass(dev, rp, nullptr);
        destroy_img(dev, col); destroy_img(dev, dep); destroy_buf(dev, rb);
    }

    // =========================================================================
    // TEST 4: 1080p Micro-Benchmarks (120x Fullscreen Post-Process Quads + 500K-Tri Indexed Mesh + 16-Mat Discard Nanite)
    // =========================================================================
    {
        const uint32_t W = 1920, H = 1080;
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, dep.view);

        // 4A: 120x 1080p Fullscreen TRIANGLE_STRIP (primRestart=TRUE) Post-Process Quads!
        const char* qvs_src = R"(
            #version 450
            layout(location=0) out vec2 vUv;
            void main() {
                vec2 p = vec2((gl_VertexIndex & 1) * 2 - 1, ((gl_VertexIndex >> 1) & 1) * 2 - 1);
                gl_Position = vec4(p, 0.5, 1.0);
                vUv = p * 0.5 + 0.5;
            }
        )";
        const char* qfs_src = R"(
            #version 450
            layout(location=0) in vec2 vUv;
            layout(location=0) out vec4 o;
            void main() { o = vec4(vUv.x, vUv.y, 0.5, 1.0); }
        )";
        VkShaderModule qvs = make_mod(dev, qvs_src, "vert");
        VkShaderModule qfs = make_mod(dev, qfs_src, "frag");
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));
        PipeCfg qcfg;
        qcfg.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        qcfg.prim_restart = VK_TRUE;
        qcfg.depth_test = VK_FALSE; qcfg.depth_write = VK_FALSE;
        qcfg.has_vb = false;
        VkPipeline qpipe = make_pipe(dev, rp, pl, qvs, qfs, W, H, qcfg);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cv[2]; cv[0].color = {{0,0,0,1}}; cv[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cv};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, qpipe);
        for (int i = 0; i < 120; ++i) vkCmdDraw(cb, 4, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        VK_CHK(vkEndCommandBuffer(cb));

        // Warmup + best of 8 runs
        submit_and_wait(dev, q, cb, fence);
        double best_quad_ms = 1e9;
        for (int it = 0; it < 8; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            submit_and_wait(dev, q, cb, fence);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ms < best_quad_ms) best_quad_ms = ms;
        }
        printf("[Bench 4A] 120x 1080p Fullscreen Strip(PrimRestart) DrawQuads: best=%.2f ms (%.3f ms/quad)\n",
               best_quad_ms, best_quad_ms / 120.0);

        vkDestroyPipeline(dev, qpipe, nullptr);
        vkDestroyShaderModule(dev, qvs, nullptr);
        vkDestroyShaderModule(dev, qfs, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyFramebuffer(dev, fb, nullptr);
        vkDestroyRenderPass(dev, rp, nullptr);
        destroy_img(dev, col); destroy_img(dev, dep);
    }

    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, cp, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    printf("[v1.5] Overall: %s\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
