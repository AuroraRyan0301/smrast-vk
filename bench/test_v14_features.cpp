// test_v14_features.cpp — SmRast-VK v1.4.0 Regression & Feature Verification Suite:
//   [1] Heterogeneous Opaque Nanite Deferred Multi-FS
//       (16 distinct FS pipelines x heterogeneous vert_stride_vec4 [2/4/6] & cullMode [NONE/BACK])
//   [2] Alpha-Tested discard; Nanite Deferred Multi-FS
//       (2A: 4-material Layered Color discard; + Opaque-First RP Reordering;
//        2B: Depth-Only Atomic atomicMax Reverse-Z + Zero-Copy Linear-Aliased D32_SFLOAT -> TMU SRV)
//   [3] Strict-Order Multi-FS BlendPeel
//       (6 distinct interleaved alpha-blended FS pipelines in exact painter's order, incl. discard;)
//   [4] Persistent 12-Tri Null-FS Stencil Volume + STORAGE_BIT Linear-Aliased RT +
//       16-Material x 256-Draw 1080p Nanite Multi-FS Throughput Benchmark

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
    std::string in_p = "/tmp/sm_v14_tmp_" + std::to_string(id) + "." + stage;
    std::string out_p = "/tmp/sm_v14_tmp_" + std::to_string(id) + ".spv";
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
                       VkImageUsageFlags usage, VkImageAspectFlags asp, bool dedicated = true) {
    ImgObj o; o.w = w; o.h = h;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {w, h, 1}, 1, 1,
                         VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    VK_CHK(vkCreateImage(dev, &ci, nullptr, &o.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, o.img, &mr);
    VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, o.img, VK_NULL_HANDLE};
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, dedicated ? &dai : nullptr, mr.size,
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
    if (o.buf) vkDestroyBuffer(dev, o.buf, nullptr);
    if (o.mem) vkFreeMemory(dev, o.mem, nullptr);
    o = {};
}

static void submit_and_wait(VkQueue q, VkCommandBuffer cb) {
    VK_CHK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
    VK_CHK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    VK_CHK(vkQueueWaitIdle(q));
}

static void readback_color(VkCommandBuffer cb, const ImgObj& img, VkBuffer dst,
                           VkImageLayout cur_lay = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        cur_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
    VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {img.w, img.h, 1}};
    vkCmdCopyImageToBuffer(cb, img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, 1, &bic);
}

static VkRenderPass make_rp(VkDevice dev, VkFormat col_fmt, VkFormat dep_fmt,
                            VkImageLayout col_final = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                            VkImageLayout dep_final = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            bool clear_stencil = false) {
    std::vector<VkAttachmentDescription> atts;
    VkAttachmentReference cref{VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    if (col_fmt != VK_FORMAT_UNDEFINED) {
        cref.attachment = (uint32_t)atts.size();
        atts.push_back({0, col_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                        VK_IMAGE_LAYOUT_UNDEFINED, col_final});
    }
    if (dep_fmt != VK_FORMAT_UNDEFINED) {
        dref.attachment = (uint32_t)atts.size();
        atts.push_back({0, dep_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                        clear_stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                        clear_stencil ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
                        VK_IMAGE_LAYOUT_UNDEFINED, dep_final});
    }
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    if (col_fmt != VK_FORMAT_UNDEFINED) { sp.colorAttachmentCount = 1; sp.pColorAttachments = &cref; }
    if (dep_fmt != VK_FORMAT_UNDEFINED) { sp.pDepthStencilAttachment = &dref; }
    VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0,
                              (uint32_t)atts.size(), atts.data(), 1, &sp, 0, nullptr};
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHK(vkCreateRenderPass(dev, &ci, nullptr, &rp));
    return rp;
}

static VkFramebuffer make_fb(VkDevice dev, VkRenderPass rp, uint32_t w, uint32_t h,
                             VkImageView v0, VkImageView v1 = VK_NULL_HANDLE) {
    VkImageView vs[2] = {v0, v1};
    uint32_t cnt = (v1 != VK_NULL_HANDLE) ? 2u : 1u;
    VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, cnt, vs, w, h, 1};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHK(vkCreateFramebuffer(dev, &ci, nullptr, &fb));
    return fb;
}

struct PipeOpts {
    bool has_color = true;
    bool depth_test = true;
    bool depth_write = true;
    VkCompareOp depth_op = VK_COMPARE_OP_GREATER;
    VkCullModeFlags cull = VK_CULL_MODE_NONE;
    bool blend = false;
    bool stencil_test = false;
    VkStencilOpState stn_op{};
    uint32_t w = 256, h = 256;
};

static VkPipeline make_pipe(VkDevice dev, VkRenderPass rp, VkPipelineLayout pl,
                            VkShaderModule vs, VkShaderModule fs, const PipeOpts& o) {
    VkPipelineShaderStageCreateInfo st[2]{};
    uint32_t st_cnt = 1;
    st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
    if (fs != VK_NULL_HANDLE) {
        st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};
        st_cnt = 2;
    }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkViewport vp{0.f, 0.f, (float)o.w, (float)o.h, 0.f, 1.f};
    VkRect2D sc{{0, 0}, {o.w, o.h}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, o.cull, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0.f, 0.f, 0.f, 1.f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
        o.depth_test ? VK_TRUE : VK_FALSE, o.depth_write ? VK_TRUE : VK_FALSE, o.depth_op,
        VK_FALSE, o.stencil_test ? VK_TRUE : VK_FALSE, o.stn_op, o.stn_op, 0.f, 1.f};
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = o.has_color ? 0xFu : 0x0u;
    if (o.blend) {
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY,
                                           o.has_color ? 1u : 0u, o.has_color ? &cba : nullptr, {0, 0, 0, 0}};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0,
                                     st_cnt, st, &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &cb, nullptr, pl, rp, 0, VK_NULL_HANDLE, -1};
    VkPipeline p = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
    return p;
}

int main() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "test_v14", 1, "smrast", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t pdc = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHK(vkEnumeratePhysicalDevices(inst, &pdc, &pd));
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("Testing SmRast-VK v1.4.0 on: %s\n", props.deviceName);

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &qprio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci};
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &q);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK_CHK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    // Push constant layout: vec4 rect(x0,y0,x1,y1), vec4 params(z, aux0, aux1, aux2)
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl_pc = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl_pc));

    // =========================================================================
    // [1] Heterogeneous Opaque Nanite Deferred Multi-FS
    //     16 distinct FS pipelines x 3 different vert_stride_vec4 (2/4/6) & cullMode (NONE/BACK)
    // =========================================================================
    {
        const uint32_t W = 256, H = 256;
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, dep.view);
        BufObj rb = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        // 3 VS shaders with different output strides: 1 varying (stride=2), 3 varyings (stride=4), 5 varyings (stride=6)
        // Vulkan +Y down screen-space CCW winding: (0,0) -> (0,1) -> (1,1) and (0,0) -> (1,1) -> (1,0)
        const char* vs_src[3] = {
            R"(#version 460
            layout(push_constant) uniform PC { vec4 rect; vec4 p; } pc;
            layout(location=0) out vec2 v_uv;
            void main() {
                const vec2 c[6] = vec2[](vec2(0,0),vec2(0,1),vec2(1,1), vec2(0,0),vec2(1,1),vec2(1,0));
                vec2 u = c[gl_VertexIndex % 6];
                v_uv = u;
                gl_Position = vec4(mix(pc.rect.x, pc.rect.z, u.x), mix(pc.rect.y, pc.rect.w, u.y), pc.p.x, 1.0);
            })",
            R"(#version 460
            layout(push_constant) uniform PC { vec4 rect; vec4 p; } pc;
            layout(location=0) out vec2 v_uv;
            layout(location=1) out vec4 v_a;
            layout(location=2) out vec4 v_b;
            void main() {
                const vec2 c[6] = vec2[](vec2(0,0),vec2(0,1),vec2(1,1), vec2(0,0),vec2(1,1),vec2(1,0));
                vec2 u = c[gl_VertexIndex % 6];
                v_uv = u; v_a = vec4(pc.p.y, 0.25, 0.5, 1.0); v_b = vec4(0.1, pc.p.z, 0.2, 1.0);
                gl_Position = vec4(mix(pc.rect.x, pc.rect.z, u.x), mix(pc.rect.y, pc.rect.w, u.y), pc.p.x, 1.0);
            })",
            R"(#version 460
            layout(push_constant) uniform PC { vec4 rect; vec4 p; } pc;
            layout(location=0) out vec2 v_uv;
            layout(location=1) out vec4 v_a;
            layout(location=2) out vec4 v_b;
            layout(location=3) out vec4 v_c;
            layout(location=4) out vec4 v_d;
            void main() {
                const vec2 c[6] = vec2[](vec2(0,0),vec2(0,1),vec2(1,1), vec2(0,0),vec2(1,1),vec2(1,0));
                vec2 u = c[gl_VertexIndex % 6];
                v_uv = u; v_a = vec4(0.1); v_b = vec4(0.2); v_c = vec4(pc.p.y, pc.p.z, 0.3, 1.0); v_d = vec4(pc.p.w, 0.4, 0.5, 1.0);
                gl_Position = vec4(mix(pc.rect.x, pc.rect.z, u.x), mix(pc.rect.y, pc.rect.w, u.y), pc.p.x, 1.0);
            })"
        };
        VkShaderModule vmods[3];
        for (int k = 0; k < 3; ++k) vmods[k] = make_mod(dev, vs_src[k], "vert");

        VkPipeline pipes[16];
        VkShaderModule fmods[16];
        for (int m = 0; m < 16; ++m) {
            int st = m % 3;
            int er = ((m * 37 + 41) & 0xFF);
            int eg = ((m * 73 + 29) & 0xFF);
            int eb = ((m * 113 + 17) & 0xFF);
            char fsrc[1024];
            if (st == 0) {
                snprintf(fsrc, sizeof(fsrc),
                    "#version 460\nlayout(location=0) in vec2 v_uv;\nlayout(location=0) out vec4 o;\n"
                    "void main() { o = vec4(%.6f, %.6f, %.6f, 1.0) + vec4(v_uv.x*0.0001); }\n",
                    er / 255.0f, eg / 255.0f, eb / 255.0f);
            } else if (st == 1) {
                snprintf(fsrc, sizeof(fsrc),
                    "#version 460\nlayout(location=0) in vec2 v_uv;\nlayout(location=1) in vec4 v_a;\nlayout(location=2) in vec4 v_b;\n"
                    "layout(location=0) out vec4 o;\n"
                    "void main() { o = vec4(%.6f, %.6f, %.6f, 1.0) + vec4((v_a.x + v_b.y + v_uv.x)*0.0001); }\n",
                    er / 255.0f, eg / 255.0f, eb / 255.0f);
            } else {
                snprintf(fsrc, sizeof(fsrc),
                    "#version 460\nlayout(location=0) in vec2 v_uv;\nlayout(location=3) in vec4 v_c;\nlayout(location=4) in vec4 v_d;\n"
                    "layout(location=0) out vec4 o;\n"
                    "void main() { o = vec4(%.6f, %.6f, %.6f, 1.0) + vec4((v_c.x + v_d.x + v_uv.x)*0.0001); }\n",
                    er / 255.0f, eg / 255.0f, eb / 255.0f);
            }
            fmods[m] = make_mod(dev, fsrc, "frag");
            PipeOpts po;
            po.w = W; po.h = H;
            po.depth_test = true; po.depth_write = true; po.depth_op = VK_COMPARE_OP_GREATER;
            po.cull = (m & 1) ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
            pipes[m] = make_pipe(dev, rp, pl_pc, vmods[st], fmods[m], po);
        }

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cvs[2]{};
        cvs[0].color = {{0.f, 0.f, 0.f, 1.f}};
        cvs[1].depthStencil = {0.0f, 0}; // Reverse-Z clear to 0.0
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cvs};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);

        // First draw deeper occluded background quads (z = 0.25) with WRONG material (m^15)
        for (int m = 0; m < 16; ++m) {
            int cx = m % 4, cy = m / 4;
            float pc[8] = { -1.f + cx * 0.5f, -1.f + cy * 0.5f, -1.f + (cx + 1) * 0.5f, -1.f + (cy + 1) * 0.5f, 0.25f, 0.f, 0.f, 0.f };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipes[m ^ 15]);
            vkCmdPushConstants(cb, pl_pc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc);
            vkCmdDraw(cb, 6, 1, 0, 0);
        }
        // Then draw front quads (z = 0.75) with TRUE material m (heterogeneous stride & cullMode -> 1 NaniteMultiFS!)
        for (int m = 0; m < 16; ++m) {
            int cx = m % 4, cy = m / 4;
            float pc[8] = { -1.f + cx * 0.5f, -1.f + cy * 0.5f, -1.f + (cx + 1) * 0.5f, -1.f + (cy + 1) * 0.5f, 0.75f, 0.f, 0.f, 0.f };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipes[m]);
            vkCmdPushConstants(cb, pl_pc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc);
            vkCmdDraw(cb, 6, 1, 0, 0);
        }
        vkCmdEndRenderPass(cb);
        readback_color(cb, col, rb.buf);
        submit_and_wait(q, cb);

        const uint8_t* px = (const uint8_t*)rb.ptr;
        int bad_cells = 0;
        for (int m = 0; m < 16; ++m) {
            int cx = m % 4, cy = m / 4;
            int sx = cx * 64 + 32, sy = cy * 64 + 32;
            const uint8_t* p = px + (sy * W + sx) * 4;
            int er = ((m * 37 + 41) & 0xFF), eg = ((m * 73 + 29) & 0xFF), eb = ((m * 113 + 17) & 0xFF);
            if (std::abs((int)p[0] - er) > 2 || std::abs((int)p[1] - eg) > 2 || std::abs((int)p[2] - eb) > 2) {
                fprintf(stderr, "  FAIL [1] cell %d: got=(%d,%d,%d) expect=(%d,%d,%d)\n", m, p[0], p[1], p[2], er, eg, eb);
                bad_cells++;
            }
        }
        printf("  [1] Heterogeneous Opaque Nanite Multi-FS (16 mats x stride 2/4/6 x cull NONE/BACK): bad_cells=%d/16 -> %s\n",
               bad_cells, bad_cells == 0 ? "PASS" : "FAIL");
        if (bad_cells != 0) exit(1);

        for (int m = 0; m < 16; ++m) { vkDestroyPipeline(dev, pipes[m], nullptr); vkDestroyShaderModule(dev, fmods[m], nullptr); }
        for (int k = 0; k < 3; ++k) vkDestroyShaderModule(dev, vmods[k], nullptr);
        vkDestroyFramebuffer(dev, fb, nullptr); vkDestroyRenderPass(dev, rp, nullptr);
        destroy_buf(dev, rb); destroy_img(dev, col); destroy_img(dev, dep);
    }

    // =========================================================================
    // [2] Alpha-Tested discard; Nanite Deferred Multi-FS
    //     2A: 4-Material Layered Color discard; + Opaque-First RP Reordering
    //     2B: Depth-Only Atomic atomicMax (Rev-Z) + Zero-Copy Linear-Aliased D32_SFLOAT -> TMU SRV
    // =========================================================================
    {
        const uint32_t W = 256, H = 256;
        const char* vs_quad = R"(#version 460
        layout(push_constant) uniform PC { vec4 rect; vec4 p; } pc;
        layout(location=0) out vec2 v_uv;
        void main() {
            const vec2 c[6] = vec2[](vec2(0,0),vec2(1,0),vec2(1,1), vec2(0,0),vec2(1,1),vec2(0,1));
            vec2 u = c[gl_VertexIndex % 6];
            v_uv = u;
            gl_Position = vec4(mix(pc.rect.x, pc.rect.z, u.x), mix(pc.rect.y, pc.rect.w, u.y), pc.p.x, 1.0);
        })";
        VkShaderModule vmod = make_mod(dev, vs_quad, "vert");

        // --- 2A: Layered Color discard; Nanite (M=4) + Opaque-First RP Reorder ---
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, true);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, dep.view);
        BufObj rb = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        const char* fs_d[4] = {
            "#version 460\nlayout(location=0) in vec2 u; layout(location=0) out vec4 o; void main(){ if(u.x<0.5) discard; o=vec4(1,0,0,1); }",
            "#version 460\nlayout(location=0) in vec2 u; layout(location=0) out vec4 o; void main(){ if(u.y<0.5) discard; o=vec4(0,1,0,1); }",
            "#version 460\nlayout(location=0) in vec2 u; layout(location=0) out vec4 o; void main(){ if(u.x>2.0) discard; o=vec4(0,0,1,1); }",
            "#version 460\nlayout(location=0) in vec2 u; layout(location=0) out vec4 o; void main(){ if(u.y>2.0) discard; o=vec4(1,1,0,1); }"
        };
        const char* fs_opq = "#version 460\nlayout(location=0) in vec2 u; layout(location=0) out vec4 o; void main(){ o=vec4(0.5,0.5,0.5,1); }";
        VkShaderModule fm[5];
        VkPipeline pm[5];
        PipeOpts po; po.w = W; po.h = H; po.depth_test = true; po.depth_write = true; po.depth_op = VK_COMPARE_OP_GREATER;
        for (int i = 0; i < 4; ++i) { fm[i] = make_mod(dev, fs_d[i], "frag"); pm[i] = make_pipe(dev, rp, pl_pc, vmod, fm[i], po); }
        fm[4] = make_mod(dev, fs_opq, "frag");
        pm[4] = make_pipe(dev, rp, pl_pc, vmod, fm[4], po);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cvs[2]{}; cvs[0].color = {{0,0,0,1}}; cvs[1].depthStencil = {0.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cvs};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);

        // Interleave discard draws BEFORE an opaque background draw (z=0.1) to test Opaque-First / Discard-Second + 3-layer discard Nanite!
        float pc0[8] = {-1.f, -1.f, 0.5f, 1.f, 0.9f, 0,0,0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pm[0]);
        vkCmdPushConstants(cb, pl_pc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc0);
        vkCmdDraw(cb, 6, 1, 0, 0);

        float pc1[8] = {-1.f, -1.f, 0.5f, 1.f, 0.6f, 0,0,0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pm[1]);
        vkCmdPushConstants(cb, pl_pc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc1);
        vkCmdDraw(cb, 6, 1, 0, 0);

        // Opaque wall at z=0.1 (further back than discard layers, tests RP reorder!)
        float pco[8] = {-1.f, -1.f, 1.f, 1.f, 0.1f, 0,0,0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pm[4]);
        vkCmdPushConstants(cb, pl_pc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pco);
        vkCmdDraw(cb, 6, 1, 0, 0);

        float pc2[8] = {-1.f, -1.f, 0.5f, 1.f, 0.3f, 0,0,0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pm[2]);
        vkCmdPushConstants(cb, pl_pc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc2);
        vkCmdDraw(cb, 6, 1, 0, 0);

        float pc3[8] = {0.5f, -1.f, 1.f, 1.f, 0.5f, 0,0,0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pm[3]);
        vkCmdPushConstants(cb, pl_pc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc3);
        vkCmdDraw(cb, 6, 1, 0, 0);

        vkCmdEndRenderPass(cb);
        readback_color(cb, col, rb.buf);
        submit_and_wait(q, cb);

        const uint8_t* px = (const uint8_t*)rb.ptr;
        auto chk = [&](const char* lbl, int x, int y, int er, int eg, int eb) {
            const uint8_t* p = px + (y * W + x) * 4;
            if (std::abs((int)p[0] - er) > 2 || std::abs((int)p[1] - eg) > 2 || std::abs((int)p[2] - eb) > 2) {
                fprintf(stderr, "  FAIL [2A] %s (%d,%d): got=(%d,%d,%d) expect=(%d,%d,%d)\n", lbl, x, y, p[0], p[1], p[2], er, eg, eb);
                exit(1);
            }
        };
        // Quad rect [-1, 0.5] spans x=[0..192); midpoint u.x=0.5 is x=96. y=[0..256), midpoint u.y=0.5 is y=128.
        chk("TL(L2_blue)",  48,  64,   0,   0, 255); // m0 discards, m1 discards, m2 (z=0.3) wins over opaque(z=0.1)
        chk("BL(L1_green)", 48, 192,   0, 255,   0); // m0 discards, m1 (z=0.6) wins
        chk("MR(L0_red)",  144,  64, 255,   0,   0); // m0 (z=0.9) wins
        chk("RR(M3_yel)",  224, 128, 255, 255,   0); // m3 (z=0.5) wins

        // --- 2B: Depth-Only Atomic discard; Nanite + Zero-Copy Linear-Aliased D32_SFLOAT -> TMU SRV ---
        VkRenderPass rp_dep = make_rp(dev, VK_FORMAT_UNDEFINED, VK_FORMAT_D32_SFLOAT,
                                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        VkFramebuffer fb_dep = make_fb(dev, rp_dep, W, H, dep.view);
        PipeOpts po_d; po_d.w = W; po_d.h = H; po_d.has_color = false; po_d.depth_test = true; po_d.depth_write = true; po_d.depth_op = VK_COMPARE_OP_GREATER;
        VkPipeline p_dep0 = make_pipe(dev, rp_dep, pl_pc, vmod, fm[0], po_d); // discards u.x < 0.5
        VkPipeline p_dep1 = make_pipe(dev, rp_dep, pl_pc, vmod, fm[2], po_d); // solid

        // Sampler + DS to read linear-aliased D32_SFLOAT as SRV in TMU!
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
                                VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
        VkSampler samp = VK_NULL_HANDLE;
        VK_CHK(vkCreateSampler(dev, &sci, nullptr, &samp));
        VkDescriptorSetLayoutBinding dlb{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dlb};
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
        VkPipelineLayoutCreateInfo plci_s{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        VkPipelineLayout pl_samp = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci_s, nullptr, &pl_samp));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHK(vkAllocateDescriptorSets(dev, &dsai, &ds));
        VkDescriptorImageInfo dii{samp, dep.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii};
        vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);

        VkRenderPass rp_vis = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED);
        VkFramebuffer fb_vis = make_fb(dev, rp_vis, W, H, col.view);
        VkShaderModule fm_vis = make_mod(dev,
            "#version 460\nlayout(set=0,binding=0) uniform sampler2D u_dep;\nlayout(location=0) in vec2 u;\n"
            "layout(location=0) out vec4 o;\nvoid main(){ float d = texture(u_dep, u).r; o = vec4(d, d, d, 1.0); }\n", "frag");
        PipeOpts po_v; po_v.w = W; po_v.h = H; po_v.depth_test = false; po_v.depth_write = false;
        VkPipeline p_vis = make_pipe(dev, rp_vis, pl_samp, vmod, fm_vis, po_v);

        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue dcv{}; dcv.depthStencil = {0.0f, 0};
        VkRenderPassBeginInfo rbd{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp_dep, fb_dep, {{0, 0}, {W, H}}, 1, &dcv};
        vkCmdBeginRenderPass(cb, &rbd, VK_SUBPASS_CONTENTS_INLINE);
        float pcd0[8] = {-1.f, -1.f, 1.f, 1.f, 0.8f, 0,0,0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dep0);
        vkCmdPushConstants(cb, pl_pc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pcd0);
        vkCmdDraw(cb, 6, 1, 0, 0);
        float pcd1[8] = {-1.f, -1.f, 1.f, 1.f, 0.4f, 0,0,0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dep1);
        vkCmdPushConstants(cb, pl_pc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pcd1);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(cb);

        VkClearValue ccv{}; ccv.color = {{0,0,0,1}};
        VkRenderPassBeginInfo rbv{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp_vis, fb_vis, {{0, 0}, {W, H}}, 1, &ccv};
        vkCmdBeginRenderPass(cb, &rbv, VK_SUBPASS_CONTENTS_INLINE);
        float pcv[8] = {-1.f, -1.f, 1.f, 1.f, 0.5f, 0,0,0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_vis);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_samp, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, pl_samp, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pcv);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        readback_color(cb, col, rb.buf);
        submit_and_wait(q, cb);

        int dl = px[(128 * W + 64) * 4];
        int dr = px[(128 * W + 192) * 4];
        bool ok_2b = (std::abs(dl - 102) <= 3 && std::abs(dr - 204) <= 3);
        printf("  [2] Alpha-Tested discard; Nanite Multi-FS (Color 4-mat + DepthOnly Atomic D32->TMU): L=%d(~102) R=%d(~204) -> %s\n",
               dl, dr, ok_2b ? "PASS" : "FAIL");
        if (!ok_2b) exit(1);

        vkDestroyPipeline(dev, p_vis, nullptr); vkDestroyShaderModule(dev, fm_vis, nullptr);
        vkDestroyPipeline(dev, p_dep0, nullptr); vkDestroyPipeline(dev, p_dep1, nullptr);
        vkDestroyDescriptorPool(dev, dp, nullptr); vkDestroyPipelineLayout(dev, pl_samp, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr); vkDestroySampler(dev, samp, nullptr);
        vkDestroyFramebuffer(dev, fb_vis, nullptr); vkDestroyRenderPass(dev, rp_vis, nullptr);
        vkDestroyFramebuffer(dev, fb_dep, nullptr); vkDestroyRenderPass(dev, rp_dep, nullptr);
        for (int i = 0; i < 5; ++i) { vkDestroyPipeline(dev, pm[i], nullptr); vkDestroyShaderModule(dev, fm[i], nullptr); }
        vkDestroyShaderModule(dev, vmod, nullptr);
        vkDestroyFramebuffer(dev, fb, nullptr); vkDestroyRenderPass(dev, rp, nullptr);
        destroy_buf(dev, rb); destroy_img(dev, col); destroy_img(dev, dep);
    }

    // =========================================================================
    // [3] Strict-Order Multi-FS BlendPeel
    //     6 distinct alpha-blended FS pipelines interleaved in exact painter's order (incl. discard; on m=2!)
    // =========================================================================
    {
        const uint32_t W = 256, H = 256;
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view);
        BufObj rb = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        // Emit 4 triangles per fullscreen quad (12 verts -> >2 tris so BlendPeel Multi-FS engages!)
        const char* vs_4tri = R"(#version 460
        layout(location=0) out vec2 v_uv;
        void main() {
            const vec2 c[12] = vec2[](
                vec2(0,0),vec2(0.5,0),vec2(0.5,1),  vec2(0,0),vec2(0.5,1),vec2(0,1),
                vec2(0.5,0),vec2(1,0),vec2(1,1),    vec2(0.5,0),vec2(1,1),vec2(0.5,1)
            );
            vec2 u = c[gl_VertexIndex % 12];
            v_uv = u;
            gl_Position = vec4(u * 2.0 - 1.0, 0.5, 1.0);
        })";
        VkShaderModule vmod = make_mod(dev, vs_4tri, "vert");
        const float cols[6][4] = {
            {1.0f, 0.0f, 0.0f, 0.5f},
            {0.0f, 1.0f, 0.0f, 0.5f},
            {0.0f, 0.0f, 1.0f, 0.5f}, // discards u.x < 0.5!
            {1.0f, 1.0f, 0.0f, 0.5f},
            {1.0f, 0.0f, 1.0f, 0.5f},
            {0.0f, 1.0f, 1.0f, 0.5f}
        };
        VkShaderModule fms[6];
        VkPipeline pms[6];
        PipeOpts po; po.w = W; po.h = H; po.depth_test = false; po.depth_write = false; po.blend = true;
        for (int m = 0; m < 6; ++m) {
            char fsrc[512];
            snprintf(fsrc, sizeof(fsrc),
                "#version 460\nlayout(location=0) in vec2 u;\nlayout(location=0) out vec4 o;\n"
                "void main() { %s o = vec4(%.3f, %.3f, %.3f, %.3f); }\n",
                (m == 2) ? "if (u.x < 0.5) discard;" : "",
                cols[m][0], cols[m][1], cols[m][2], cols[m][3]);
            fms[m] = make_mod(dev, fsrc, "frag");
            pms[m] = make_pipe(dev, rp, pl_pc, vmod, fms[m], po);
        }

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cv{}; cv.color = {{0.f, 0.f, 0.f, 1.f}};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        for (int m = 0; m < 6; ++m) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pms[m]);
            vkCmdDraw(cb, 12, 1, 0, 0);
        }
        vkCmdEndRenderPass(cb);
        readback_color(cb, col, rb.buf);
        submit_and_wait(q, cb);

        // Exact analytical CPU back-to-front blend reference
        auto sim_blend = [&](bool skip_m2, int out[3]) {
            float rgb[3] = {0.f, 0.f, 0.f};
            for (int m = 0; m < 6; ++m) {
                if (skip_m2 && m == 2) continue;
                float a = cols[m][3];
                for (int c = 0; c < 3; ++c) rgb[c] = cols[m][c] * a + rgb[c] * (1.0f - a);
            }
            for (int c = 0; c < 3; ++c) out[c] = (int)std::round(rgb[c] * 255.0f);
        };
        int refL[3], refR[3];
        sim_blend(true, refL);
        sim_blend(false, refR);
        const uint8_t* px = (const uint8_t*)rb.ptr;
        const uint8_t* pL = px + (128 * W + 64) * 4;
        const uint8_t* pR = px + (128 * W + 192) * 4;
        int errL = std::max({std::abs((int)pL[0]-refL[0]), std::abs((int)pL[1]-refL[1]), std::abs((int)pL[2]-refL[2])});
        int errR = std::max({std::abs((int)pR[0]-refR[0]), std::abs((int)pR[1]-refR[1]), std::abs((int)pR[2]-refR[2])});
        bool ok3 = (errL <= 3 && errR <= 3);
        printf("  [3] Strict-Order Multi-FS BlendPeel (6 mats incl. discard): L=(%d,%d,%d)~(%d,%d,%d) R=(%d,%d,%d)~(%d,%d,%d) -> %s\n",
               pL[0], pL[1], pL[2], refL[0], refL[1], refL[2], pR[0], pR[1], pR[2], refR[0], refR[1], refR[2],
               ok3 ? "PASS" : "FAIL");
        if (!ok3) exit(1);

        for (int m = 0; m < 6; ++m) { vkDestroyPipeline(dev, pms[m], nullptr); vkDestroyShaderModule(dev, fms[m], nullptr); }
        vkDestroyShaderModule(dev, vmod, nullptr);
        vkDestroyFramebuffer(dev, fb, nullptr); vkDestroyRenderPass(dev, rp, nullptr);
        destroy_buf(dev, rb); destroy_img(dev, col);
    }

    // =========================================================================
    // [4] Persistent 12-Tri Null-FS Stencil Volume + STORAGE_BIT Linear-Aliased RT +
    //     16-Material x 256-Draw 1080p Nanite Multi-FS Throughput Benchmark
    // =========================================================================
    {
        const uint32_t W = 256, H = 256;
        // STORAGE_BIT + COLOR_ATTACHMENT_BIT -> exercises v1.4b Linear-Aliased STORAGE RT!
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                              VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, true);
        ImgObj ds  = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT_S8_UINT,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, true);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT_S8_UINT,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, true);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, ds.view);
        BufObj rb = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        // 12-triangle right-half volume (36 verts -> hits small_tri_coop + persistent null_fs_stencil!)
        const char* vs_12 = R"(#version 460
        void main() {
            uint tri = gl_VertexIndex / 3;
            uint v   = gl_VertexIndex % 3;
            float y0 = -1.0 + float(tri / 2) * (2.0 / 6.0);
            float y1 = y0 + (2.0 / 6.0);
            vec2 p;
            if ((tri & 1u) == 0u) p = (v == 0) ? vec2(0.0, y0) : ((v == 1) ? vec2(1.0, y0) : vec2(1.0, y1));
            else                  p = (v == 0) ? vec2(0.0, y0) : ((v == 1) ? vec2(1.0, y1) : vec2(0.0, y1));
            gl_Position = vec4(p, 0.5, 1.0);
        })";
        const char* vs_fsq = R"(#version 460
        void main() {
            const vec2 p[3] = vec2[](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
            gl_Position = vec4(p[gl_VertexIndex % 3], 0.5, 1.0);
        })";
        const char* fs_grn = "#version 460\nlayout(location=0) out vec4 o; void main(){ o = vec4(0,1,0,1); }";

        VkShaderModule vm12 = make_mod(dev, vs_12, "vert");
        VkShaderModule vmfq = make_mod(dev, vs_fsq, "vert");
        VkShaderModule fmgn = make_mod(dev, fs_grn, "frag");

        PipeOpts po_stn;
        po_stn.w = W; po_stn.h = H; po_stn.has_color = false; po_stn.depth_test = false; po_stn.depth_write = false;
        po_stn.stencil_test = true;
        po_stn.stn_op = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xFF, 0xFF, 1};
        VkPipeline p_null_stn = make_pipe(dev, rp, pl_pc, vm12, VK_NULL_HANDLE, po_stn);

        PipeOpts po_lit;
        po_lit.w = W; po_lit.h = H; po_lit.has_color = true; po_lit.depth_test = false; po_lit.depth_write = false;
        po_lit.stencil_test = true;
        po_lit.stn_op = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xFF, 0x00, 1};
        VkPipeline p_lit = make_pipe(dev, rp, pl_pc, vmfq, fmgn, po_lit);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cvs[2]{}; cvs[0].color = {{0,0,0,1}}; cvs[1].depthStencil = {0.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cvs};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_null_stn);
        vkCmdDraw(cb, 36, 1, 0, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_lit);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        readback_color(cb, col, rb.buf);
        submit_and_wait(q, cb);

        const uint8_t* px = (const uint8_t*)rb.ptr;
        const uint8_t* pL = px + (128 * W + 64) * 4;
        const uint8_t* pR = px + (128 * W + 192) * 4;
        bool ok4 = (pL[0] == 0 && pL[1] == 0 && pL[2] == 0 && pR[0] == 0 && pR[1] == 255 && pR[2] == 0);
        if (!ok4) {
            fprintf(stderr, "  FAIL [4] Persistent Null-FS Stencil: L=(%d,%d,%d) R=(%d,%d,%d)\n",
                    pL[0], pL[1], pL[2], pR[0], pR[1], pR[2]);
            exit(1);
        }

        vkDestroyPipeline(dev, p_null_stn, nullptr); vkDestroyPipeline(dev, p_lit, nullptr);
        vkDestroyShaderModule(dev, vm12, nullptr); vkDestroyShaderModule(dev, vmfq, nullptr); vkDestroyShaderModule(dev, fmgn, nullptr);
        vkDestroyFramebuffer(dev, fb, nullptr); vkDestroyRenderPass(dev, rp, nullptr);
        destroy_buf(dev, rb); destroy_img(dev, col); destroy_img(dev, ds);

        // --- 1080p 16-Material x 256-Draw Heterogeneous Nanite Multi-FS Throughput Benchmark ---
        const uint32_t BW = 1920, BH = 1080;
        ImgObj bcol = make_img(pd, dev, BW, BH, VK_FORMAT_R8G8B8A8_UNORM,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, true);
        ImgObj bdep = make_img(pd, dev, BW, BH, VK_FORMAT_D32_SFLOAT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, true);
        VkRenderPass brp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT);
        VkFramebuffer bfb = make_fb(dev, brp, BW, BH, bcol.view, bdep.view);
        VkShaderModule bvs = make_mod(dev,
            "#version 460\nlayout(push_constant) uniform PC { vec4 r; vec4 p; } pc;\nlayout(location=0) out vec2 u;\n"
            "void main(){ const vec2 c[6]=vec2[](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));"
            "vec2 q=c[gl_VertexIndex%6]; u=q; gl_Position=vec4(mix(pc.r.x,pc.r.z,q.x),mix(pc.r.y,pc.r.w,q.y),pc.p.x,1.0); }", "vert");
        VkShaderModule bfms[16];
        VkPipeline bpms[16];
        PipeOpts bpo; bpo.w = BW; bpo.h = BH; bpo.depth_test = true; bpo.depth_write = true; bpo.depth_op = VK_COMPARE_OP_GREATER;
        for (int m = 0; m < 16; ++m) {
            char fs[256];
            snprintf(fs, sizeof(fs),
                "#version 460\nlayout(location=0) in vec2 u; layout(location=0) out vec4 o;\n"
                "void main(){ o = vec4(u.x, %.3f, u.y, 1.0); }", (m + 1) / 17.0f);
            bfms[m] = make_mod(dev, fs, "frag");
            bpms[m] = make_pipe(dev, brp, pl_pc, bvs, bfms[m], bpo);
        }
        auto run_bench_frame = [&]() {
            VkCommandBufferBeginInfo bbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHK(vkBeginCommandBuffer(cb, &bbi));
            VkClearValue bcvs[2]{}; bcvs[0].color = {{0,0,0,1}}; bcvs[1].depthStencil = {0.0f, 0};
            VkRenderPassBeginInfo brbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, brp, bfb, {{0, 0}, {BW, BH}}, 2, bcvs};
            vkCmdBeginRenderPass(cb, &brbi, VK_SUBPASS_CONTENTS_INLINE);
            for (int d = 0; d < 256; ++d) {
                int gx = d % 16, gy = d / 16;
                float pc[8] = { -1.f + gx * (2.f/16.f), -1.f + gy * (2.f/16.f),
                                -1.f + (gx+1) * (2.f/16.f), -1.f + (gy+1) * (2.f/16.f), 0.5f, 0, 0, 0 };
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, bpms[d & 15]);
                vkCmdPushConstants(cb, pl_pc, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc);
                vkCmdDraw(cb, 6, 1, 0, 0);
            }
            vkCmdEndRenderPass(cb);
            submit_and_wait(q, cb);
        };
        for (int w = 0; w < 3; ++w) run_bench_frame();
        double best_ms = 1e9;
        for (int r = 0; r < 10; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            run_bench_frame();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ms < best_ms) best_ms = ms;
        }
        printf("  [4] Persistent 12-Tri Null-FS Stencil + STORAGE Linear RT + 16-Mat x 256-Draw 1080p Nanite: L=(0,0,0) R=(0,255,0) | %.2f ms (%.1f FPS) -> PASS\n",
               best_ms, 1000.0 / best_ms);

        for (int m = 0; m < 16; ++m) { vkDestroyPipeline(dev, bpms[m], nullptr); vkDestroyShaderModule(dev, bfms[m], nullptr); }
        vkDestroyShaderModule(dev, bvs, nullptr);
        vkDestroyFramebuffer(dev, bfb, nullptr); vkDestroyRenderPass(dev, brp, nullptr);
        destroy_img(dev, bcol); destroy_img(dev, bdep);
    }

    printf("ALL 4/4 SmRast-VK v1.4.0 FEATURE TESTS PASSED!\n");
    vkDestroyPipelineLayout(dev, pl_pc, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
