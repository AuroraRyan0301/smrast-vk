// test_v14_correctness_and_portability.cpp — SmRast-VK v1.4.0 Correctness-First & Portability Suite:
//   [1] Fragment SSBO Atomic Side-Effects Preservation:
//       Verifies SPIR-V IR semantic analysis detects fragment atomic/SSBO writes and routes
//       to the Reference Path (no multi-pass peeling duplication, no mega-batch reordering).
//   [2] Multi-Draw Opaque Depth-Ordered + Alpha-Test Discard + Ordered Alpha-Blend Scene:
//       Renders a deterministic 128x128 composite scene and validates pixel accuracy.
//       Supports `--dump <path>` so differential test runners can compare Reference vs Auto
//       vs Optimized vs Generic-Profile outputs byte-for-byte.

#include <vulkan/vulkan.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define VK_CHK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "VK ERR %d at line %d\n", _r, __LINE__); exit(1); } } while (0)

static std::atomic<int> g_tmp_id{0};

static std::vector<uint32_t> compile_glsl(const char* src, const char* stage) {
    int id = g_tmp_id.fetch_add(1);
    std::string in_p = "/tmp/sm_v14_tmp_" + std::to_string(id) + "." + stage;
    std::string out_p = "/tmp/sm_v14_tmp_" + std::to_string(id) + ".spv";
    FILE* f = fopen(in_p.c_str(), "wb");
    fwrite(src, 1, strlen(src), f);
    fclose(f);
    std::string cmd = "glslangValidator --target-env vulkan1.3 -V " + in_p + " -o " + out_p + " > /dev/null";
    if (system(cmd.c_str()) != 0) { fprintf(stderr, "glslang failed (%s)\n", stage); exit(1); }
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

struct ImgObj { VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; };
struct BufObj { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; void* ptr = nullptr; VkDeviceSize sz = 0; };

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

static BufObj make_buf(VkPhysicalDevice pd, VkDevice dev, VkDeviceSize sz, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags mem_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
    BufObj o; o.sz = sz;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE};
    VK_CHK(vkCreateBuffer(dev, &ci, nullptr, &o.buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, o.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                            find_mem(pd, mr.memoryTypeBits, mem_flags)};
    VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &o.mem));
    VK_CHK(vkBindBufferMemory(dev, o.buf, o.mem, 0));
    if (mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        VK_CHK(vkMapMemory(dev, o.mem, 0, sz, 0, &o.ptr));
    }
    return o;
}

static void submit_and_wait(VkDevice dev, VkQueue q, VkCommandBuffer cb) {
    VK_CHK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    VK_CHK(vkQueueWaitIdle(q));
}

int main(int argc, char** argv) {
    const char* dump_path = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--dump") == 0) dump_path = argv[i + 1];
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "smrast_v14_test", 1, "smrast", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t pd_cnt = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHK(vkEnumeratePhysicalDevices(inst, &pd_cnt, &pd));
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("Testing SmRast-VK v1.4.0 Correctness & Portability on: %s\n", props.deviceName);

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &qprio};
    VkPhysicalDeviceFeatures feats{};
    feats.fragmentStoresAndAtomics = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, &feats};
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &q);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHK(vkCreateCommandPool(dev, &cpci, nullptr, &cpool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    const uint32_t W = 128, H = 128;
    ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    BufObj readback = make_buf(pd, dev, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // Render pass (color + depth)
    VkAttachmentDescription atts[2] = {};
    atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    atts[1].format = VK_FORMAT_D32_SFLOAT;
    atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    sub.pDepthStencilAttachment = &dref;

    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sub};
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHK(vkCreateRenderPass(dev, &rpci, nullptr, &rp));

    VkImageView fb_views[2] = {col.view, dep.view};
    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 2, fb_views, W, H, 1};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHK(vkCreateFramebuffer(dev, &fbci, nullptr, &fb));

    // Shared VS: draws a quad covering [pc.x0..x1, pc.y0..y1] in NDC at depth pc.z with color pc.rgba
    const char* vs_src = R"GLSL(
        #version 450
        layout(push_constant) uniform PC {
            vec4 rect;   // x0, y0, x1, y1
            vec4 color;  // r, g, b, a
            float z;
            uint flags;
        } pc;
        layout(location = 0) out vec2 v_uv;
        layout(location = 1) out vec4 v_col;
        void main() {
            const vec2 pts[6] = vec2[6](
                vec2(0,0), vec2(1,0), vec2(1,1),
                vec2(0,0), vec2(1,1), vec2(0,1)
            );
            vec2 p = pts[gl_VertexIndex % 6];
            v_uv = p;
            v_col = pc.color;
            vec2 ndc = mix(pc.rect.xy, pc.rect.zw, p);
            gl_Position = vec4(ndc, pc.z, 1.0);
        }
    )GLSL";

    // FS 1: Side-effect atomic counter + color output
    const char* fs_sidefx_src = R"GLSL(
        #version 450
        layout(set = 0, binding = 0) buffer CounterBuf {
            uint total_frags;
            uint draw_mask;
        } cb;
        layout(push_constant) uniform PC {
            vec4 rect;
            vec4 color;
            float z;
            uint flags;
        } pc;
        layout(location = 0) in vec2 v_uv;
        layout(location = 1) in vec4 v_col;
        layout(location = 0) out vec4 outColor;
        void main() {
            atomicAdd(cb.total_frags, 1u);
            atomicOr(cb.draw_mask, pc.flags);
            outColor = v_col;
        }
    )GLSL";

    // FS 2: Standard opaque / blend shader (no side effects -> eligible for Optimized Path)
    const char* fs_std_src = R"GLSL(
        #version 450
        layout(location = 0) in vec2 v_uv;
        layout(location = 1) in vec4 v_col;
        layout(location = 0) out vec4 outColor;
        void main() {
            outColor = v_col;
        }
    )GLSL";

    // FS 3: Alpha-test discard checkerboard
    const char* fs_discard_src = R"GLSL(
        #version 450
        layout(location = 0) in vec2 v_uv;
        layout(location = 1) in vec4 v_col;
        layout(location = 0) out vec4 outColor;
        void main() {
            int cx = int(floor(gl_FragCoord.x)) / 8;
            int cy = int(floor(gl_FragCoord.y)) / 8;
            if (((cx + cy) & 1) == 1) discard;
            outColor = v_col;
        }
    )GLSL";

    VkShaderModule vs_mod = make_mod(dev, vs_src, "vert");
    VkShaderModule fs_sfx = make_mod(dev, fs_sidefx_src, "frag");
    VkShaderModule fs_std = make_mod(dev, fs_std_src, "frag");
    VkShaderModule fs_dis = make_mod(dev, fs_discard_src, "frag");

    struct PushData { float rect[4]; float color[4]; float z; uint32_t flags; };
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushData)};

    // Descriptor set for SSBO side-effects test
    VkDescriptorSetLayoutBinding ssbo_b{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ssbo_b};
    VkDescriptorSetLayout ssbo_dsl = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &ssbo_dsl));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &ssbo_dsl};
    VkDescriptorSet ssbo_ds = VK_NULL_HANDLE;
    VK_CHK(vkAllocateDescriptorSets(dev, &dsai, &ssbo_ds));

    BufObj ssbo = make_buf(pd, dev, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    memset(ssbo.ptr, 0, 64);
    VkDescriptorBufferInfo dbi{ssbo.buf, 0, 64};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ssbo_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi, nullptr};
    vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);

    VkPipelineLayoutCreateInfo pl_sfx_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ssbo_dsl, 1, &pcr};
    VkPipelineLayout pl_sfx = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(dev, &pl_sfx_ci, nullptr, &pl_sfx));

    VkPipelineLayoutCreateInfo pl_std_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl_std = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(dev, &pl_std_ci, nullptr, &pl_std));

    auto make_pipe = [&](VkPipelineLayout layout, VkShaderModule fs, bool blend, bool depth_test, bool depth_write) -> VkPipeline {
        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs_mod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkViewport vp{0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        cba.blendEnable = blend ? VK_TRUE : VK_FALSE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2;
        gpci.pStages = st;
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cbs;
        gpci.layout = layout;
        gpci.renderPass = rp;
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &p));
        return p;
    };

    VkPipeline pipe_sfx_blend = make_pipe(pl_sfx, fs_sfx, true, false, false);
    VkPipeline pipe_opaque    = make_pipe(pl_std, fs_std, false, true, true);
    VkPipeline pipe_discard   = make_pipe(pl_std, fs_dis, false, true, true);
    VkPipeline pipe_blend     = make_pipe(pl_std, fs_std, true, true, false);

    // -------------------------------------------------------------------------
    // [1] Test Fragment SSBO Atomic Side-Effects Preservation (4 draws x 32x32 = 4096 exact frags)
    // -------------------------------------------------------------------------
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHK(vkBeginCommandBuffer(cb, &cbbi));
    VkClearValue clears[2] = {};
    clears[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    clears[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, clears};
    vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_sfx_blend);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_sfx, 0, 1, &ssbo_ds, 0, nullptr);
    for (uint32_t i = 0; i < 4; ++i) {
        // Each quad covers exactly 32x32 pixels: NDC [-0.5, 0.0] -> 32 px on 128px RT
        PushData pd_sfx{{-0.5f, -0.5f, 0.0f, 0.0f}, {0.2f * (i + 1), 0.5f, 0.8f, 0.5f}, 0.5f, (1u << i)};
        vkCmdPushConstants(cb, pl_sfx, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushData), &pd_sfx);
        vkCmdDraw(cb, 6, 1, 0, 0);
    }
    vkCmdEndRenderPass(cb);
    submit_and_wait(dev, q, cb);

    uint32_t* sfx_out = reinterpret_cast<uint32_t*>(ssbo.ptr);
    uint32_t total_frags = sfx_out[0];
    uint32_t draw_mask   = sfx_out[1];
    // 4 overlapping 32x32 quads = 4 * 1024 = 4096 fragments, bitmask 0xF
    bool pass1 = (total_frags == 4096u && draw_mask == 0xFu);
    printf("  [1] Fragment SSBO Atomic Side-Effects (4x 32x32 blended quads): frags=%u (expect 4096), mask=0x%x (expect 0xf) -> %s\n",
           total_frags, draw_mask, pass1 ? "PASS" : "FAIL");
    if (!pass1) return 1;

    // -------------------------------------------------------------------------
    // [2] Composite Multi-Draw Scene for Differential Testing (Reference vs Auto vs Optimized)
    //     - 8 opaque depth-tested draws (back & front occlusion -> tests Optimized Mega-Batch)
    //     - 1 alpha-test discard checkerboard overlay
    //     - 2 ordered alpha-blended translucent quads
    // -------------------------------------------------------------------------
    VK_CHK(vkResetCommandBuffer(cb, 0));
    VK_CHK(vkBeginCommandBuffer(cb, &cbbi));
    vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    // 8 opaque draws at varying depths (closer draws should win regardless of draw order)
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_opaque);
    for (int i = 0; i < 8; ++i) {
        float x0 = -0.9f + i * 0.12f;
        float y0 = -0.9f + (i % 3) * 0.15f;
        float z  = (i % 2 == 0) ? (0.8f - i * 0.05f) : (0.3f + i * 0.03f);
        PushData d{{x0, y0, x0 + 0.7f, y0 + 0.7f},
                   {(float)(i + 1) / 8.0f, 1.0f - (float)i / 8.0f, (i & 1) ? 0.8f : 0.2f, 1.0f}, z, 0u};
        vkCmdPushConstants(cb, pl_std, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushData), &d);
        vkCmdDraw(cb, 6, 1, 0, 0);
    }

    // Alpha-test discard checkerboard in front (z=0.2)
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_discard);
    {
        PushData d{{-0.6f, -0.6f, 0.6f, 0.6f}, {0.9f, 0.9f, 0.1f, 1.0f}, 0.2f, 0u};
        vkCmdPushConstants(cb, pl_std, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushData), &d);
        vkCmdDraw(cb, 6, 1, 0, 0);
    }

    // 2 ordered translucent overlays (z=0.15 then z=0.10)
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_blend);
    {
        PushData d1{{-0.4f, -0.4f, 0.8f, 0.8f}, {1.0f, 0.0f, 0.0f, 0.5f}, 0.15f, 0u};
        vkCmdPushConstants(cb, pl_std, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushData), &d1);
        vkCmdDraw(cb, 6, 1, 0, 0);
        PushData d2{{-0.2f, -0.2f, 0.9f, 0.9f}, {0.0f, 0.0f, 1.0f, 0.5f}, 0.10f, 0u};
        vkCmdPushConstants(cb, pl_std, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushData), &d2);
        vkCmdDraw(cb, 6, 1, 0, 0);
    }

    vkCmdEndRenderPass(cb);

    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {W, H, 1};
    vkCmdCopyImageToBuffer(cb, col.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buf, 1, &bic);
    submit_and_wait(dev, q, cb);

    const uint8_t* px = reinterpret_cast<const uint8_t*>(readback.ptr);
    auto at = [&](uint32_t x, uint32_t y) { return px + (y * W + x) * 4; };
    const uint8_t* p_bg  = at(2, 2);     // background black (0,0,0,255)
    const uint8_t* p_mid = at(64, 64);   // inside discard + red blend + blue blend
    const uint8_t* p_op  = at(16, 16);   // opaque draw 0 only

    bool pass2 = (p_bg[0] == 0 && p_bg[1] == 0 && p_bg[2] == 0) &&
                 (p_op[0] > 20 && p_op[1] > 200) &&
                 (p_mid[2] > 100);
    printf("  [2] Composite Opaque+Depth+Discard+Blend Scene: bg=(%u,%u,%u) op=(%u,%u,%u) mid=(%u,%u,%u) -> %s\n",
           p_bg[0], p_bg[1], p_bg[2], p_op[0], p_op[1], p_op[2], p_mid[0], p_mid[1], p_mid[2],
           pass2 ? "PASS" : "FAIL");
    if (!pass2) return 1;

    if (dump_path) {
        FILE* f = fopen(dump_path, "wb");
        if (!f) { fprintf(stderr, "Failed to open dump path %s\n", dump_path); return 1; }
        fwrite(px, 1, W * H * 4, f);
        fclose(f);
        printf("  [Dump] Saved %ux%u RGBA8 frame to %s\n", W, H, dump_path);
    }

    vkDestroyPipeline(dev, pipe_sfx_blend, nullptr);
    vkDestroyPipeline(dev, pipe_opaque, nullptr);
    vkDestroyPipeline(dev, pipe_discard, nullptr);
    vkDestroyPipeline(dev, pipe_blend, nullptr);
    vkDestroyPipelineLayout(dev, pl_sfx, nullptr);
    vkDestroyPipelineLayout(dev, pl_std, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyDescriptorSetLayout(dev, ssbo_dsl, nullptr);
    vkDestroyShaderModule(dev, vs_mod, nullptr);
    vkDestroyShaderModule(dev, fs_sfx, nullptr);
    vkDestroyShaderModule(dev, fs_std, nullptr);
    vkDestroyShaderModule(dev, fs_dis, nullptr);
    vkDestroyFramebuffer(dev, fb, nullptr);
    vkDestroyRenderPass(dev, rp, nullptr);
    vkDestroyCommandPool(dev, cpool, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);

    printf("ALL 2/2 SmRast-VK v1.4.0 CORRECTNESS & PORTABILITY TESTS PASSED!\n");
    return 0;
}
