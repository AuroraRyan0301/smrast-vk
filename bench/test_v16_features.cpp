// test_v16_features.cpp — SmRast-VK v1.6.0 ("Zero-Bubble & Draw-Call Compression") Verification Suite:
//   [1] Zero-Bin Inline-Edge Fused-Quad (SM_FS_MODE=3, W*H <= 16384):
//       1A: TRIANGLE_STRIP (primRestart=TRUE) with flat color + gl_PrimitiveID + scissor clip
//       1B: Perspective quad with behind-camera w <= 0 vertex (Olano-Greer homogeneous adjoint clip)
//       1C: Read-only Early-Z depth-tested blended quad (LESS, depthWrite=false, blend=true)
//   [2] Effective Depth-Only (eff_no_fs), Direct L1/L2 Depth-Only (64x64) & Reverse-Order painter_only:
//       2A: 64x64 depth-only pass with dummy FS (eff_no_fs + direct_depth_only), 10,800 overlapping tris (LESS & GREATER)
//       2B: 64x64 painter_only (depthTest=false) with 512 overlapping tris (>4 Fine BATCH=128 batches, tid early-cull)
//   [3] 1-Pass Inline Stencil-Only Mode 6 (Commutative + stn_ow_last) & Early-Stencil Tile Compaction:
//       3A: Carmack's Reverse (front depthFail=INCR_WRAP, back depthFail=DECR_WRAP) + early_stn/compact_stn shading
//       3B: Non-commutative overwrite (stn_ow_last: ALWAYS, pass=REPLACE, dfail=ZERO) with overlapping tris + early_stn
//   [4] Barrier Coalescer + Back-to-Back AppCS + Canonical VS Cache + VsSort + EQUAL 16-ULP Hi-Z +
//       Dynamic Primitive-Restart Elimination (seen_sent) + BATCH=128 8x4 Sub-Tile Nanite Multi-FS:
//       4A: 4 back-to-back independent AppCS dispatches feeding Graphics VS/FS via emit_compute_ready_barrier
//       4B: Depth Pre-Pass + VK_COMPARE_OP_EQUAL G-Buffer across 8 pipelines sharing canonical VS cache
//       4C: u16 TRIANGLE_STRIP primRestart=TRUE both WITHOUT sentinels (seen_sent=0) and WITH 0xFFFF sentinels
//       4D: Multi-material discard; (sp_discard) + alpha-blend (sp_blend) Nanite Multi-FS (s_mat_id + 8x4 sub-tile)

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <atomic>
#include <algorithm>

#define VK_CHK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "VK ERR %d at line %d\n", _r, __LINE__); exit(1); } } while (0)

static std::atomic<int> g_tmp_id{0};

static std::vector<uint32_t> compile_glsl(const char* src, const char* stage) {
    int id = g_tmp_id.fetch_add(1);
    std::string in_p = "/tmp/sm_v16_tmp_" + std::to_string(id) + "." + stage;
    std::string out_p = "/tmp/sm_v16_tmp_" + std::to_string(id) + ".spv";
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

static VkRenderPass make_rp(VkDevice dev, VkFormat col_fmt, VkFormat dep_fmt,
                            bool dep_src = false, bool stn_clear = false) {
    VkAttachmentDescription atts[2]{};
    uint32_t n = 0;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    if (col_fmt != VK_FORMAT_UNDEFINED) {
        atts[n++] = {0, col_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
    }
    if (dep_fmt != VK_FORMAT_UNDEFINED) {
        dref.attachment = n;
        atts[n++] = {0, dep_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                     stn_clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                     stn_clear ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     dep_src ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    }
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = (col_fmt != VK_FORMAT_UNDEFINED) ? 1u : 0u;
    sp.pColorAttachments = (col_fmt != VK_FORMAT_UNDEFINED) ? &cref : nullptr;
    sp.pDepthStencilAttachment = (dep_fmt != VK_FORMAT_UNDEFINED) ? &dref : nullptr;
    VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, n, atts, 1, &sp, 0, nullptr};
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHK(vkCreateRenderPass(dev, &ci, nullptr, &rp));
    return rp;
}

static VkFramebuffer make_fb(VkDevice dev, VkRenderPass rp, uint32_t w, uint32_t h, VkImageView cv, VkImageView dv) {
    VkImageView views[2];
    uint32_t n = 0;
    if (cv) views[n++] = cv;
    if (dv) views[n++] = dv;
    VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, n, views, w, h, 1};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHK(vkCreateFramebuffer(dev, &ci, nullptr, &fb));
    return fb;
}

struct PipeCfg {
    VkPrimitiveTopology topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkBool32 prim_restart = VK_FALSE;
    VkBool32 depth_test = VK_TRUE;
    VkBool32 depth_write = VK_TRUE;
    VkCompareOp depth_op = VK_COMPARE_OP_LESS;
    VkBool32 stencil_test = VK_FALSE;
    VkStencilOpState stn_front{};
    VkStencilOpState stn_back{};
    VkBool32 blend = VK_FALSE;
    bool additive_blend = false;
    VkColorComponentFlags write_mask = 0xF;
    bool has_color_att = true;
    bool has_vb = true;
    uint32_t vb_stride = 32; // vec4 pos + vec4 col
    bool vb_pos_only = false;
    bool dyn_scissor = false;
    VkCullModeFlags cull = VK_CULL_MODE_NONE;
};

static VkPipeline make_pipe(VkDevice dev, VkRenderPass rp, VkPipelineLayout pl,
                            VkShaderModule vs, VkShaderModule fs, uint32_t w, uint32_t h, const PipeCfg& c) {
    VkPipelineShaderStageCreateInfo stages[2]{};
    uint32_t nstages = 0;
    stages[nstages++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
    if (fs != VK_NULL_HANDLE)
        stages[nstages++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};

    VkVertexInputBindingDescription vbd{0, c.vb_stride, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vad[2]{
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    if (c.has_vb) {
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &vbd;
        vi.vertexAttributeDescriptionCount = c.vb_pos_only ? 1u : 2u;
        vi.pVertexAttributeDescriptions = vad;
    }
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, c.topo, c.prim_restart};
    VkViewport vp{0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {w, h}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = c.cull;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = c.depth_test;
    ds.depthWriteEnable = c.depth_write;
    ds.depthCompareOp = c.depth_op;
    ds.stencilTestEnable = c.stencil_test;
    ds.front = c.stn_front;
    ds.back  = c.stn_back;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = c.write_mask;
    cba.blendEnable = c.blend;
    cba.srcColorBlendFactor = c.additive_blend ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = c.additive_blend ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = c.additive_blend ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ZERO;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = c.has_color_att ? 1u : 0u;
    cb.pAttachments = c.has_color_att ? &cba : nullptr;

    VkDynamicState dstates[1] = {VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, c.dyn_scissor ? 1u : 0u, dstates};

    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.stageCount = nstages;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vps;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pDepthStencilState = &ds;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = c.dyn_scissor ? &dyn : nullptr;
    pci.layout = pl;
    pci.renderPass = rp;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));
    return pipe;
}

static void submit_and_wait(VkDevice dev, VkQueue q, VkCommandBuffer cb, VkFence fence) {
    VK_CHK(vkResetFences(dev, 1, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHK(vkQueueSubmit(q, 1, &si, fence));
    VK_CHK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
}

static void copy_img_to_buf(VkCommandBuffer cb, VkImage img, VkBuffer buf, uint32_t w, uint32_t h, VkImageAspectFlags asp) {
    VkBufferImageCopy bic{};
    bic.imageSubresource = {asp, 0, 0, 1};
    bic.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &bic);
}

static uint32_t fnv1a(const uint8_t* p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 16777619u; }
    return h;
}

static bool px_near(const uint8_t* px, uint32_t w, uint32_t x, uint32_t y,
                    int er, int eg, int eb, int ea, int tol, const char* tag) {
    const uint8_t* p = px + ((size_t)y * w + x) * 4;
    bool ok = (abs((int)p[0] - er) <= tol && abs((int)p[1] - eg) <= tol &&
               abs((int)p[2] - eb) <= tol && abs((int)p[3] - ea) <= tol);
    if (!ok) {
        fprintf(stderr, "  MISMATCH [%s] (%u,%u): got=(%u,%u,%u,%u) exp=(%d,%d,%d,%d) tol=%d\n",
                tag, x, y, p[0], p[1], p[2], p[3], er, eg, eb, ea, tol);
    }
    return ok;
}

struct Vtx { float p[4]; float c[4]; };

static void append_dump(std::vector<uint8_t>& out, const uint8_t* data, size_t sz) {
    out.insert(out.end(), data, data + sz);
}

int main(int argc, char** argv) {
    std::string dump_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--dump") == 0) dump_path = argv[i + 1];
    }

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "test_v16", 1, "smrast", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t pd_cnt = 0;
    VK_CHK(vkEnumeratePhysicalDevices(inst, &pd_cnt, nullptr));
    if (pd_cnt == 0) { fprintf(stderr, "No Vulkan physical devices\n"); return 1; }
    std::vector<VkPhysicalDevice> pds(pd_cnt);
    VK_CHK(vkEnumeratePhysicalDevices(inst, &pd_cnt, pds.data()));
    VkPhysicalDevice pd = pds[0];

    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, nullptr);
    std::vector<VkQueueFamilyProperties> qfp(qf_cnt);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, qfp.data());
    uint32_t qfi = 0;
    for (uint32_t i = 0; i < qf_cnt; ++i) {
        if ((qfp[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            qfi = i; break;
        }
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfi, 1, &qprio};
    VkPhysicalDeviceFeatures feats{};
    feats.fragmentStoresAndAtomics = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, &feats};
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHK(vkCreateDevice(pd, &dci, nullptr, &dev));

    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfi, 0, &q);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfi};
    VkCommandPool cp = VK_NULL_HANDLE;
    VK_CHK(vkCreateCommandPool(dev, &cpci, nullptr, &cp));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHK(vkCreateFence(dev, &fci, nullptr, &fence));

    bool all_ok = true;
    std::vector<uint8_t> dump_bytes;

    // =========================================================================
    // TEST 1: Zero-Bin Inline-Edge SM_FS_MODE=3 Small Quads (128x128, W*H=16384)
    // =========================================================================
    {
        const uint32_t W = 128, H = 128;
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        BufObj rb  = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, dep.view);

        const char* vs_src = R"(
            #version 450
            layout(location=0) in vec4 aPos;
            layout(location=1) in vec4 aCol;
            layout(location=0) out vec4 vCol;
            layout(location=1) flat out vec4 vFlat;
            void main() { gl_Position = aPos; vCol = aCol; vFlat = aCol; }
        )";
        const char* fs_flat_src = R"(
            #version 450
            layout(location=0) in vec4 vCol;
            layout(location=1) flat in vec4 vFlat;
            layout(location=0) out vec4 o;
            void main() {
                float pid = float(gl_PrimitiveID) * 0.4;
                o = vec4(vFlat.r, vCol.g, clamp(pid + vCol.b * 0.2, 0.0, 1.0), vCol.a);
            }
        )";
        const char* fs_smooth_src = R"(
            #version 450
            layout(location=0) in vec4 vCol;
            layout(location=1) flat in vec4 vFlat;
            layout(location=0) out vec4 o;
            void main() { o = vCol; }
        )";
        VkShaderModule vs = make_mod(dev, vs_src, "vert");
        VkShaderModule fs_flat = make_mod(dev, fs_flat_src, "frag");
        VkShaderModule fs_smooth = make_mod(dev, fs_smooth_src, "frag");
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        // 1A: Strip (primRestart=TRUE) w/ flat + gl_PrimitiveID + scissor [0..64, 0..64]
        PipeCfg cfg1a;
        cfg1a.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        cfg1a.prim_restart = VK_TRUE;
        cfg1a.depth_test = VK_FALSE; cfg1a.depth_write = VK_FALSE;
        cfg1a.dyn_scissor = true;
        VkPipeline p1a = make_pipe(dev, rp, pl, vs, fs_flat, W, H, cfg1a);

        // 1B: Behind-camera w<=0 perspective triangle-list quad clipped to [64..128, 0..64]
        PipeCfg cfg1b;
        cfg1b.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        cfg1b.depth_test = VK_FALSE; cfg1b.depth_write = VK_FALSE;
        cfg1b.dyn_scissor = true;
        VkPipeline p1b = make_pipe(dev, rp, pl, vs, fs_smooth, W, H, cfg1b);

        // 1C: Occluder (depth_write=TRUE) + Read-only Early-Z blended quad (LESS, depthWrite=FALSE, blend=TRUE)
        PipeCfg cfg_occ;
        cfg_occ.depth_test = VK_TRUE; cfg_occ.depth_write = VK_TRUE; cfg_occ.depth_op = VK_COMPARE_OP_ALWAYS;
        cfg_occ.dyn_scissor = true;
        VkPipeline p_occ = make_pipe(dev, rp, pl, vs, fs_smooth, W, H, cfg_occ);

        PipeCfg cfg1c;
        cfg1c.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        cfg1c.depth_test = VK_TRUE; cfg1c.depth_write = VK_FALSE; cfg1c.depth_op = VK_COMPARE_OP_LESS;
        cfg1c.blend = VK_TRUE; cfg1c.dyn_scissor = true;
        VkPipeline p1c = make_pipe(dev, rp, pl, vs, fs_smooth, W, H, cfg1c);

        std::vector<Vtx> verts = {
            // [0..3] 1A strip: tri 0 (v0,v1,v2, flat=v0.r=0.9, primID=0), tri 1 (v1,v2,v3, flat=v1.r=0.2, primID=1)
            {{-1.0f,-1.0f, 0.5f, 1.0f}, {0.9f, 0.2f, 0.0f, 1.0f}},
            {{ 0.0f,-1.0f, 0.5f, 1.0f}, {0.2f, 0.8f, 0.0f, 1.0f}},
            {{-1.0f, 0.0f, 0.5f, 1.0f}, {0.5f, 0.2f, 0.0f, 1.0f}},
            {{ 0.0f, 0.0f, 0.5f, 1.0f}, {0.5f, 0.8f, 0.0f, 1.0f}},
            // [4..6] 1B single tri with vertex 4 behind camera (w = -0.5) & vertices 5,6 in front (w = 1.0)
            // Covers top-right quadrant [64..128, 0..64] via homogeneous w<=0 Olano-Greer edge equations!
            {{-0.5f, -0.5f, 0.1f, -0.5f}, {0.1f, 0.9f, 0.7f, 1.0f}},
            {{ 0.0f, -1.0f, 0.4f,  1.0f}, {0.1f, 0.9f, 0.7f, 1.0f}},
            {{ 1.2f,  0.2f, 0.4f,  1.0f}, {0.1f, 0.9f, 0.7f, 1.0f}},
            // [7..12] 1C occluder: left half of bottom [0..64, 64..128] at z=0.25, color=(0.2, 0.2, 0.8, 1.0)
            {{-1.0f, 0.0f, 0.25f, 1.0f}, {0.2f, 0.2f, 0.8f, 1.0f}},
            {{ 0.0f, 0.0f, 0.25f, 1.0f}, {0.2f, 0.2f, 0.8f, 1.0f}},
            {{-1.0f, 1.0f, 0.25f, 1.0f}, {0.2f, 0.2f, 0.8f, 1.0f}},
            {{ 0.0f, 0.0f, 0.25f, 1.0f}, {0.2f, 0.2f, 0.8f, 1.0f}},
            {{ 0.0f, 1.0f, 0.25f, 1.0f}, {0.2f, 0.2f, 0.8f, 1.0f}},
            {{-1.0f, 1.0f, 0.25f, 1.0f}, {0.2f, 0.2f, 0.8f, 1.0f}},
            // [13..16] 1C read-only depth-tested blended quad across ALL bottom [0..128, 64..128] at z=0.6, alpha=0.5 red
            {{-1.0f, 0.0f, 0.6f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.5f}},
            {{ 1.0f, 0.0f, 0.6f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.5f}},
            {{-1.0f, 1.0f, 0.6f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.5f}},
            {{ 1.0f, 1.0f, 0.6f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.5f}},
        };
        BufObj vb = make_buf(pd, dev, verts.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb.ptr, verts.data(), verts.size() * sizeof(Vtx));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cv[2]; cv[0].color = {{0.0f, 0.1f, 0.2f, 1.0f}}; cv[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cv};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);

        VkRect2D sc1a{{4, 4}, {56, 56}};
        vkCmdSetScissor(cb, 0, 1, &sc1a);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p1a);
        vkCmdDraw(cb, 4, 1, 0, 0);

        VkRect2D sc1b{{64, 0}, {64, 64}};
        vkCmdSetScissor(cb, 0, 1, &sc1b);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p1b);
        vkCmdDraw(cb, 3, 1, 4, 0);

        VkRect2D sc1c{{0, 64}, {128, 64}};
        vkCmdSetScissor(cb, 0, 1, &sc1c);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_occ);
        vkCmdDraw(cb, 6, 1, 7, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p1c);
        vkCmdDraw(cb, 4, 1, 13, 0);

        vkCmdEndRenderPass(cb);
        copy_img_to_buf(cb, col.img, rb.buf, W, H, VK_IMAGE_ASPECT_COLOR_BIT);
        VK_CHK(vkEndCommandBuffer(cb));
        submit_and_wait(dev, q, cb, fence);

        const uint8_t* px = (const uint8_t*)rb.ptr;
        bool t1_ok = true;
        // Scissor outside [0..3, 0..3] must remain clear color (0, 26, 51, 255)
        t1_ok &= px_near(px, W, 1, 1, 0, 26, 51, 255, 2, "1A_scissor_out");
        // 1A tri 0 (top-left of [4..60]): flat.r=0.9 (~230), primID=0 -> b=0
        t1_ok &= px_near(px, W, 16, 16, 230, 90, 0, 255, 10, "1A_tri0");
        // 1A tri 1 (bottom-right of [4..60]): flat.r=0.2 (~51), primID=1 -> b=0.4 (~102)
        t1_ok &= px_near(px, W, 48, 48, 51, 165, 102, 255, 10, "1A_tri1");
        // 1B w<=0 triangle: verify exact green-cyan (26, 230, 179, 255) inside [64..128, 0..64]
        t1_ok &= px_near(px, W, 96, 16, 26, 230, 179, 255, 4, "1B_wneg");
        // 1C occluded left-bottom (z=0.6 fails LESS against 0.25 -> stays occluder blue 51,51,204,255)
        t1_ok &= px_near(px, W, 32, 96, 51, 51, 204, 255, 3, "1C_occluded");
        // 1C unoccluded right-bottom (z=0.6 passes LESS against 1.0 -> 0.5*red + 0.5*clear = 128,13,26; alpha=srcAlpha=128)
        t1_ok &= px_near(px, W, 96, 96, 128, 13, 26, 128, 4, "1C_blended");

        append_dump(dump_bytes, px, (size_t)W * H * 4);
        printf("[Test 1] SM_FS_MODE=3 Inline-Edge Small Quads (Flat+PrimID+w<=0+EarlyZ): %s (hash=0x%08x)\n",
               t1_ok ? "PASS" : "FAIL", fnv1a(px, (size_t)W * H * 4));
        all_ok &= t1_ok;

        vkDestroyPipeline(dev, p1a, nullptr);
        vkDestroyPipeline(dev, p1b, nullptr);
        vkDestroyPipeline(dev, p_occ, nullptr);
        vkDestroyPipeline(dev, p1c, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyShaderModule(dev, vs, nullptr);
        vkDestroyShaderModule(dev, fs_flat, nullptr);
        vkDestroyShaderModule(dev, fs_smooth, nullptr);
        destroy_buf(dev, vb);
        vkDestroyFramebuffer(dev, fb, nullptr);
        vkDestroyRenderPass(dev, rp, nullptr);
        destroy_img(dev, col); destroy_img(dev, dep); destroy_buf(dev, rb);
    }

    // =========================================================================
    // TEST 2: eff_no_fs + Direct L1/L2 Depth-Only (64x64, 10,800 tris) &
    //         Reverse-Order painter_only Early-Cull (64x64, 512 overlapping tris)
    // =========================================================================
    {
        const uint32_t W = 64, H = 64;
        bool t2_ok = true;

        // --- 2A: Depth-only (colorAttachmentCount=0) with dummy FS -> eff_no_fs + direct_depth_only! ---
        ImgObj dep_l = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT,
                                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        ImgObj dep_g = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT,
                                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        BufObj rb_dl = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        BufObj rb_dg = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkRenderPass rp_d = make_rp(dev, VK_FORMAT_UNDEFINED, VK_FORMAT_D32_SFLOAT, true, false);
        VkFramebuffer fb_dl = make_fb(dev, rp_d, W, H, VK_NULL_HANDLE, dep_l.view);
        VkFramebuffer fb_dg = make_fb(dev, rp_d, W, H, VK_NULL_HANDLE, dep_g.view);

        const char* vs_2a = R"(
            #version 450
            layout(location=0) in vec4 aPos;
            void main() {
                uint inst = uint(gl_InstanceIndex);
                // 450 instances x 12 tris = 5,400 overlapping tris (1,800 tris/tile <= 2,048 tile cap):
                // Q0 (top-left): z in [0.12 .. 0.88], min=0.12, max=0.88
                // Q1 (top-right): z in [0.25 .. 0.75], min=0.25, max=0.75
                // Q2 (bot-left): z in [0.40 .. 0.60], min=0.40, max=0.60
                // Q3 (bot-right): untouched (stays clear 1.0 or 0.0)
                uint q = inst % 3u;
                float t = float(inst / 3u) / 149.0; // [0..1]
                float z = (q == 0u) ? mix(0.12, 0.88, t)
                        : ((q == 1u) ? mix(0.25, 0.75, t) : mix(0.40, 0.60, t));
                vec2 off = (q == 0u) ? vec2(-0.5, -0.5)
                         : ((q == 1u) ? vec2( 0.5, -0.5) : vec2(-0.5,  0.5));
                gl_Position = vec4(aPos.xy * 0.45 + off, z, 1.0);
            }
        )";
        // Dummy FS (no discard, no depth write, no side effects) -> triggers eff_no_fs!
        const char* fs_dummy = R"(
            #version 450
            layout(location=0) out vec4 o;
            void main() { o = vec4(1.0); }
        )";
        VkShaderModule vs2a = make_mod(dev, vs_2a, "vert");
        VkShaderModule fs2a = make_mod(dev, fs_dummy, "frag");
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        PipeCfg cfg_dl;
        cfg_dl.has_color_att = false; cfg_dl.vb_stride = 16; cfg_dl.vb_pos_only = true;
        cfg_dl.depth_test = VK_TRUE; cfg_dl.depth_write = VK_TRUE; cfg_dl.depth_op = VK_COMPARE_OP_LESS;
        VkPipeline p_dl = make_pipe(dev, rp_d, pl, vs2a, fs2a, W, H, cfg_dl);

        PipeCfg cfg_dg = cfg_dl;
        cfg_dg.depth_op = VK_COMPARE_OP_GREATER;
        VkPipeline p_dg = make_pipe(dev, rp_d, pl, vs2a, fs2a, W, H, cfg_dg);

        // 12 overlapping triangles per instance (6 overlapping quads)
        std::vector<float> v2a;
        for (int k = 0; k < 6; ++k) {
            float s = 1.0f - 0.02f * k;
            float qv[6][4] = {
                {-s,-s,0,1}, { s,-s,0,1}, {-s, s,0,1},
                { s,-s,0,1}, { s, s,0,1}, {-s, s,0,1}
            };
            for (int v = 0; v < 6; ++v) v2a.insert(v2a.end(), qv[v], qv[v] + 4);
        }
        BufObj vb2a = make_buf(pd, dev, v2a.size() * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb2a.ptr, v2a.data(), v2a.size() * sizeof(float));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkDeviceSize off = 0;
        // Pass LESS
        {
            VkClearValue cv; cv.depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp_d, fb_dl, {{0, 0}, {W, H}}, 1, &cv};
            vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dl);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb2a.buf, &off);
            vkCmdDraw(cb, 36, 450, 0, 0); // 5,400 tris!
            vkCmdEndRenderPass(cb);
            copy_img_to_buf(cb, dep_l.img, rb_dl.buf, W, H, VK_IMAGE_ASPECT_DEPTH_BIT);
        }
        // Pass GREATER
        {
            VkClearValue cv; cv.depthStencil = {0.0f, 0};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp_d, fb_dg, {{0, 0}, {W, H}}, 1, &cv};
            vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dg);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb2a.buf, &off);
            vkCmdDraw(cb, 36, 450, 0, 0); // 5,400 tris!
            vkCmdEndRenderPass(cb);
            copy_img_to_buf(cb, dep_g.img, rb_dg.buf, W, H, VK_IMAGE_ASPECT_DEPTH_BIT);
        }
        VK_CHK(vkEndCommandBuffer(cb));
        submit_and_wait(dev, q, cb, fence);

        const float* dl = (const float*)rb_dl.ptr;
        const float* dg = (const float*)rb_dg.ptr;
        auto chk_d = [&](const float* buf, uint32_t x, uint32_t y, float exp, const char* tag) {
            float got = buf[y * W + x];
            bool ok = fabsf(got - exp) < 1e-4f;
            if (!ok) fprintf(stderr, "  DEPTH MISMATCH [%s] (%u,%u): got=%.6f exp=%.6f\n", tag, x, y, got, exp);
            return ok;
        };
        t2_ok &= chk_d(dl, 16, 16, 0.12f, "2A_LESS_Q0");
        t2_ok &= chk_d(dl, 48, 16, 0.25f, "2A_LESS_Q1");
        t2_ok &= chk_d(dl, 16, 48, 0.40f, "2A_LESS_Q2");
        t2_ok &= chk_d(dl, 48, 48, 1.00f, "2A_LESS_Q3");
        t2_ok &= chk_d(dg, 16, 16, 0.88f, "2A_GRTR_Q0");
        t2_ok &= chk_d(dg, 48, 16, 0.75f, "2A_GRTR_Q1");
        t2_ok &= chk_d(dg, 16, 48, 0.60f, "2A_GRTR_Q2");
        t2_ok &= chk_d(dg, 48, 48, 0.00f, "2A_GRTR_Q3");

        // Quantize depth to u8 RGBA for dump comparison
        std::vector<uint8_t> dquant((size_t)W * H * 4);
        for (size_t i = 0; i < (size_t)W * H; ++i) {
            dquant[i*4+0] = (uint8_t)std::clamp((int)lroundf(dl[i] * 255.0f), 0, 255);
            dquant[i*4+1] = (uint8_t)std::clamp((int)lroundf(dg[i] * 255.0f), 0, 255);
            dquant[i*4+2] = 0; dquant[i*4+3] = 255;
        }
        append_dump(dump_bytes, dquant.data(), dquant.size());

        // --- 2B: Reverse-Order painter_only Early-Cull (512 overlapping tris -> 4+ Fine batches of 128!) ---
        ImgObj col2b = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        BufObj rb2b  = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkRenderPass rp2b = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED);
        VkFramebuffer fb2b = make_fb(dev, rp2b, W, H, col2b.view, VK_NULL_HANDLE);

        const char* vs_2b = R"(
            #version 450
            layout(location=0) in vec4 aPos;
            layout(location=1) in vec4 aCol;
            layout(location=0) flat out vec4 vCol;
            void main() { gl_Position = aPos; vCol = aCol; }
        )";
        const char* fs_2b = R"(
            #version 450
            layout(location=0) flat in vec4 vCol;
            layout(location=0) out vec4 o;
            void main() { o = vCol; }
        )";
        VkShaderModule vs2b = make_mod(dev, vs_2b, "vert");
        VkShaderModule fs2b = make_mod(dev, fs_2b, "frag");
        PipeCfg cfg2b;
        cfg2b.depth_test = VK_FALSE; cfg2b.depth_write = VK_FALSE;
        VkPipeline p2b = make_pipe(dev, rp2b, pl, vs2b, fs2b, W, H, cfg2b);

        // 512 overlapping triangles:
        // - tris 0..255 cover full screen [-1..1, -1..1], last one (255) = (20, 40, 200, 255)
        // - tris 256..383 cover left half [-1..0, -1..1], last one (383) = (220, 80, 30, 255)
        // - tris 384..511 cover top-left quadrant [-1..0, -1..0], last one (511) = (40, 230, 120, 255)
        std::vector<Vtx> v2b;
        v2b.reserve(512 * 3);
        for (int t = 0; t < 512; ++t) {
            float x0 = -1.0f, y0 = -1.0f, x1 = 1.0f, y1 = 1.0f;
            float r = (t * 37 % 256) / 255.0f, g = (t * 73 % 256) / 255.0f, b = (t * 19 % 256) / 255.0f;
            if (t >= 256 && t < 384) { x1 = 0.0f; }
            if (t >= 384)            { x1 = 0.0f; y1 = 0.0f; }
            if (t == 255) { r = 20/255.0f;  g = 40/255.0f;  b = 200/255.0f; }
            if (t == 383) { r = 220/255.0f; g = 80/255.0f;  b = 30/255.0f;  }
            if (t == 511) { r = 40/255.0f;  g = 230/255.0f; b = 120/255.0f; }
            // Oversized right triangle covering [x0..x1, y0..y1] completely
            float dx = x1 - x0, dy = y1 - y0;
            v2b.push_back({{x0, y0, 0.5f, 1.0f}, {r, g, b, 1.0f}});
            v2b.push_back({{x0 + 2.0f * dx, y0, 0.5f, 1.0f}, {r, g, b, 1.0f}});
            v2b.push_back({{x0, y0 + 2.0f * dy, 0.5f, 1.0f}, {r, g, b, 1.0f}});
        }
        // Clip the oversized triangles cleanly using exact 2-tri quads for strict bounds (512 tris = 256 quads!)
        v2b.clear();
        for (int q = 0; q < 256; ++q) {
            float x0 = -1.0f, y0 = -1.0f, x1 = 1.0f, y1 = 1.0f;
            float r = (q * 37 % 256) / 255.0f, g = (q * 73 % 256) / 255.0f, b = (q * 19 % 256) / 255.0f;
            if (q >= 128 && q < 192) { x1 = 0.0f; }
            if (q >= 192)            { x1 = 0.0f; y1 = 0.0f; }
            if (q == 127) { r = 20/255.0f;  g = 40/255.0f;  b = 200/255.0f; }
            if (q == 191) { r = 220/255.0f; g = 80/255.0f;  b = 30/255.0f;  }
            if (q == 255) { r = 40/255.0f;  g = 230/255.0f; b = 120/255.0f; }
            Vtx a{{x0,y0,0.5f,1},{r,g,b,1}}, b0{{x1,y0,0.5f,1},{r,g,b,1}}, c0{{x0,y1,0.5f,1},{r,g,b,1}}, d0{{x1,y1,0.5f,1},{r,g,b,1}};
            v2b.push_back(a); v2b.push_back(b0); v2b.push_back(c0);
            v2b.push_back(b0); v2b.push_back(d0); v2b.push_back(c0);
        }
        BufObj vb2b = make_buf(pd, dev, v2b.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb2b.ptr, v2b.data(), v2b.size() * sizeof(Vtx));

        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cv2b; cv2b.color = {{0,0,0,1}};
        VkRenderPassBeginInfo rbi2b{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp2b, fb2b, {{0, 0}, {W, H}}, 1, &cv2b};
        vkCmdBeginRenderPass(cb, &rbi2b, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p2b);
        vkCmdBindVertexBuffers(cb, 0, 1, &vb2b.buf, &off);
        vkCmdDraw(cb, (uint32_t)v2b.size(), 1, 0, 0); // 512 tris across 4 Fine BATCH=128 batches!
        vkCmdEndRenderPass(cb);
        copy_img_to_buf(cb, col2b.img, rb2b.buf, W, H, VK_IMAGE_ASPECT_COLOR_BIT);
        VK_CHK(vkEndCommandBuffer(cb));
        submit_and_wait(dev, q, cb, fence);

        const uint8_t* px2b = (const uint8_t*)rb2b.ptr;
        t2_ok &= px_near(px2b, W, 16, 16, 40, 230, 120, 255, 1, "2B_painter_TL");
        t2_ok &= px_near(px2b, W, 16, 48, 220, 80, 30, 255, 1, "2B_painter_BL");
        t2_ok &= px_near(px2b, W, 48, 16, 20, 40, 200, 255, 1, "2B_painter_TR");
        t2_ok &= px_near(px2b, W, 48, 48, 20, 40, 200, 255, 1, "2B_painter_BR");
        append_dump(dump_bytes, px2b, (size_t)W * H * 4);
        printf("[Test 2] Direct Depth-Only (eff_no_fs, 5.4K tris) + Reverse Painter Early-Cull (512 tris): %s (hash=0x%08x)\n",
               t2_ok ? "PASS" : "FAIL", fnv1a(px2b, (size_t)W * H * 4));
        all_ok &= t2_ok;

        vkDestroyPipeline(dev, p_dl, nullptr); vkDestroyPipeline(dev, p_dg, nullptr); vkDestroyPipeline(dev, p2b, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyShaderModule(dev, vs2a, nullptr); vkDestroyShaderModule(dev, fs2a, nullptr);
        vkDestroyShaderModule(dev, vs2b, nullptr); vkDestroyShaderModule(dev, fs2b, nullptr);
        destroy_buf(dev, vb2a); destroy_buf(dev, vb2b);
        vkDestroyFramebuffer(dev, fb_dl, nullptr); vkDestroyFramebuffer(dev, fb_dg, nullptr); vkDestroyFramebuffer(dev, fb2b, nullptr);
        vkDestroyRenderPass(dev, rp_d, nullptr); vkDestroyRenderPass(dev, rp2b, nullptr);
        destroy_img(dev, dep_l); destroy_img(dev, dep_g); destroy_img(dev, col2b);
        destroy_buf(dev, rb_dl); destroy_buf(dev, rb_dg); destroy_buf(dev, rb2b);
    }

    // =========================================================================
    // TEST 3: 1-Pass Inline Stencil-Only Mode 6 (Commutative + stn_ow_last) &
    //         Early-Stencil Tile Rejection + Compaction (128x128)
    // =========================================================================
    {
        const uint32_t W = 128, H = 128;
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj ds  = make_img(pd, dev, W, H, VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                              VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        BufObj rb  = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D24_UNORM_S8_UINT, false, true);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, ds.view);

        const char* vs_src = R"(
            #version 450
            layout(location=0) in vec4 aPos;
            layout(location=1) in vec4 aCol;
            layout(location=0) out vec4 vCol;
            void main() { gl_Position = aPos; vCol = aCol; }
        )";
        const char* fs_src = R"(
            #version 450
            layout(location=0) in vec4 vCol;
            layout(location=0) out vec4 o;
            void main() { o = vCol; }
        )";
        VkShaderModule vs = make_mod(dev, vs_src, "vert");
        VkShaderModule fs = make_mod(dev, fs_src, "frag");
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        // 3A: Commutative Carmack's Reverse stencil mark (front depthFail=INCR_WRAP, back depthFail=DECR_WRAP, write_mask=0, dwrite=FALSE)
        PipeCfg c_carmack;
        c_carmack.write_mask = 0; c_carmack.depth_test = VK_TRUE; c_carmack.depth_write = VK_FALSE; c_carmack.depth_op = VK_COMPARE_OP_LESS;
        c_carmack.stencil_test = VK_TRUE;
        c_carmack.stn_front = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_INCREMENT_AND_WRAP, VK_COMPARE_OP_ALWAYS, 0xFF, 0xFF, 0};
        c_carmack.stn_back  = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_DECREMENT_AND_WRAP, VK_COMPARE_OP_ALWAYS, 0xFF, 0xFF, 0};
        VkPipeline p_carmack = make_pipe(dev, rp, pl, vs, VK_NULL_HANDLE, W, H, c_carmack);

        // 3B: Non-commutative stn_ow_last (ALWAYS, pass=REPLACE ref=5, dfail=ZERO, write_mask=0, dwrite=FALSE)
        PipeCfg c_ow;
        c_ow.write_mask = 0; c_ow.depth_test = VK_TRUE; c_ow.depth_write = VK_FALSE; c_ow.depth_op = VK_COMPARE_OP_LESS;
        c_ow.stencil_test = VK_TRUE;
        c_ow.stn_front = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_ZERO, VK_COMPARE_OP_ALWAYS, 0xFF, 0xFF, 5};
        c_ow.stn_back  = c_ow.stn_front;
        VkPipeline p_ow = make_pipe(dev, rp, pl, vs, VK_NULL_HANDLE, W, H, c_ow);

        // Early-stencil shaded quads (read-only stencil EQUAL ref=2 for 3A, ref=5 for 3B)
        PipeCfg c_lit2;
        c_lit2.depth_test = VK_FALSE; c_lit2.depth_write = VK_FALSE; c_lit2.stencil_test = VK_TRUE;
        c_lit2.stn_front = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xFF, 0x00, 2};
        c_lit2.stn_back  = c_lit2.stn_front;
        VkPipeline p_lit2 = make_pipe(dev, rp, pl, vs, fs, W, H, c_lit2);

        PipeCfg c_lit5 = c_lit2;
        c_lit5.stn_front.reference = 5; c_lit5.stn_back.reference = 5;
        VkPipeline p_lit5 = make_pipe(dev, rp, pl, vs, fs, W, H, c_lit5);

        std::vector<Vtx> v3;
        auto push_quad = [&](float x0, float y0, float x1, float y1, float z, bool ccw, float r, float g, float b) {
            Vtx a{{x0,y0,z,1},{r,g,b,1}}, b0{{x1,y0,z,1},{r,g,b,1}}, c0{{x0,y1,z,1},{r,g,b,1}}, d0{{x1,y1,z,1},{r,g,b,1}};
            if (ccw) { // Note: Vulkan Y-down viewport flips CW/CCW; let's emit consistent winding (a,c0,b0 = front CCW in Y-down!)
                v3.push_back(a); v3.push_back(c0); v3.push_back(b0);
                v3.push_back(b0); v3.push_back(c0); v3.push_back(d0);
            } else {
                v3.push_back(a); v3.push_back(b0); v3.push_back(c0);
                v3.push_back(b0); v3.push_back(d0); v3.push_back(c0);
            }
        };
        // Depth is cleared to 0.5! So z=0.8 FAILS LESS (triggers depthFailOp), z=0.2 PASSES LESS (triggers passOp).
        // 3A (left half [-1..0]):
        //   3 front-facing (ccw=true) quads at z=0.8 (depthFail -> +3) over [-0.9..-0.1, -0.9..0.9]
        //   1 back-facing (ccw=false) quad at z=0.8 (depthFail -> -1) over [-0.9..-0.1, -0.9..0.0] -> net = 2 in top-left, net = 3 in bot-left!
        uint32_t off_3a = (uint32_t)v3.size();
        for (int k = 0; k < 3; ++k) push_quad(-0.9f, -0.9f, -0.1f, 0.9f, 0.8f, true, 1, 1, 1);
        push_quad(-0.9f, -0.9f, -0.1f, 0.0f, 0.8f, false, 1, 1, 1);
        uint32_t cnt_3a = (uint32_t)v3.size() - off_3a; // 24 verts = 8 tris

        // 3B (right half [0..1]): non-commutative overlapping order test!
        //   Quad 0: [0.1..0.9, -0.9..0.9] at z=0.2 (PASS -> REPLACE 5)
        //   Quad 1: [0.1..0.9,  0.0..0.9] at z=0.8 (DFAIL -> ZERO 0!) -> bottom-right MUST end up 0!
        //   Quad 2: [0.5..0.9,  0.0..0.9] at z=0.2 (PASS -> REPLACE 5!) -> far-bottom-right MUST end up 5 again!
        //   (Add extra dummy tris so total_tris > 24 or small_tri_direct both work!)
        uint32_t off_3b = (uint32_t)v3.size();
        for (int k = 0; k < 4; ++k) push_quad(0.1f, -0.9f, 0.9f, 0.9f, 0.2f, true, 1, 1, 1);
        push_quad(0.1f,  0.0f, 0.9f, 0.9f, 0.8f, true, 1, 1, 1);
        push_quad(0.5f,  0.0f, 0.9f, 0.9f, 0.2f, true, 1, 1, 1);
        uint32_t cnt_3b = (uint32_t)v3.size() - off_3b; // 36 verts = 12 tris

        // Shaded quads (16 tris each so NOT fused_quad -> exercises early_stn + compact_stn in Fine!)
        uint32_t off_lit2 = (uint32_t)v3.size();
        for (int k = 0; k < 8; ++k) push_quad(-1.0f, -1.0f, 1.0f, 1.0f, 0.5f, true, 0.1f, 0.9f, 0.2f);
        uint32_t cnt_lit2 = (uint32_t)v3.size() - off_lit2;

        uint32_t off_lit5 = (uint32_t)v3.size();
        for (int k = 0; k < 8; ++k) push_quad(-1.0f, -1.0f, 1.0f, 1.0f, 0.5f, true, 0.95f, 0.5f, 0.1f);
        uint32_t cnt_lit5 = (uint32_t)v3.size() - off_lit5;

        BufObj vb3 = make_buf(pd, dev, v3.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb3.ptr, v3.data(), v3.size() * sizeof(Vtx));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cv[2]; cv[0].color = {{0.05f, 0.05f, 0.1f, 1.0f}}; cv[1].depthStencil = {0.5f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cv};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb3.buf, &off);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_carmack);
        for (uint32_t q = 0; q < cnt_3a / 6u; ++q) vkCmdDraw(cb, 6u, 1, off_3a + q * 6u, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_ow);
        vkCmdDraw(cb, cnt_3b, 1, off_3b, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_lit2);
        vkCmdDraw(cb, cnt_lit2, 1, off_lit2, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_lit5);
        vkCmdDraw(cb, cnt_lit5, 1, off_lit5, 0);

        vkCmdEndRenderPass(cb);
        copy_img_to_buf(cb, col.img, rb.buf, W, H, VK_IMAGE_ASPECT_COLOR_BIT);
        VK_CHK(vkEndCommandBuffer(cb));
        submit_and_wait(dev, q, cb, fence);

        const uint8_t* px = (const uint8_t*)rb.ptr;
        bool t3_ok = true;
        // 3A top-left (net stencil=2 -> green 26,230,51)
        t3_ok &= px_near(px, W, 32, 32, 26, 230, 51, 255, 2, "3A_carmack_eq2");
        // 3A bot-left (net stencil=3 -> stays clear 13,13,26)
        t3_ok &= px_near(px, W, 32, 96, 13, 13, 26, 255, 2, "3A_carmack_neq3");
        // 3B top-right (pass -> 5 -> orange 242,128,26)
        t3_ok &= px_near(px, W, 96, 32, 242, 128, 26, 255, 2, "3B_ow_TR_5");
        // 3B inner bot-right [0.1..0.5, 0..0.9] (x=80, y=96: pass then dfail -> 0 -> stays clear!)
        t3_ok &= px_near(px, W, 80, 96, 13, 13, 26, 255, 2, "3B_ow_BR_zero");
        // 3B outer bot-right [0.5..0.9, 0..0.9] (x=108, y=96: pass -> dfail -> pass -> 5 -> orange!)
        t3_ok &= px_near(px, W, 108, 96, 242, 128, 26, 255, 2, "3B_ow_BR_re5");

        append_dump(dump_bytes, px, (size_t)W * H * 4);
        printf("[Test 3] Mode 6 Stencil-Only (Carmack + stn_ow_last) & Early-Stencil Compaction: %s (hash=0x%08x)\n",
               t3_ok ? "PASS" : "FAIL", fnv1a(px, (size_t)W * H * 4));
        all_ok &= t3_ok;

        vkDestroyPipeline(dev, p_carmack, nullptr); vkDestroyPipeline(dev, p_ow, nullptr);
        vkDestroyPipeline(dev, p_lit2, nullptr);    vkDestroyPipeline(dev, p_lit5, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyShaderModule(dev, vs, nullptr); vkDestroyShaderModule(dev, fs, nullptr);
        destroy_buf(dev, vb3);
        vkDestroyFramebuffer(dev, fb, nullptr); vkDestroyRenderPass(dev, rp, nullptr);
        destroy_img(dev, col); destroy_img(dev, ds); destroy_buf(dev, rb);
    }

    // =========================================================================
    // TEST 4: Back-to-Back AppCS + Canonical VS Cache + VsSort + EQUAL 16-ULP Hi-Z +
    //         seen_sent Dynamic PrimRestart (0-sentinel & 0xFFFF-sentinel) +
    //         BATCH=128 8x4 Sub-Tile Nanite Multi-FS (discard + blend)
    // =========================================================================
    {
        const uint32_t W = 128, H = 128;
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        BufObj rb  = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, dep.view);

        // 4A: 4 back-to-back independent AppCS dispatches filling a color SSBO (4 vec4 entries)
        BufObj cs_ssbo = make_buf(pd, dev, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        memset(cs_ssbo.ptr, 0, 64);

        VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &dps};
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl};
        VkDescriptorSet dset = VK_NULL_HANDLE;
        VK_CHK(vkAllocateDescriptorSets(dev, &dsai, &dset));
        VkDescriptorBufferInfo dbi{cs_ssbo.buf, 0, 64};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi};
        vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        const char* cs_src = R"(
            #version 450
            layout(local_size_x=1) in;
            layout(set=0, binding=0) buffer OutBuf { vec4 cols[4]; };
            layout(push_constant) uniform PC { uint slot; float r; float g; float b; };
            void main() { cols[slot] = vec4(r, g, b, 1.0); }
        )";
        VkShaderModule csm = make_mod(dev, cs_src, "comp");
        VkComputePipelineCreateInfo cpci_c{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci_c.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", nullptr};
        cpci_c.layout = pl;
        VkPipeline cs_pipe = VK_NULL_HANDLE;
        VK_CHK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci_c, nullptr, &cs_pipe));

        // Shared canonical VS across 8 heterogeneous FS pipelines!
        const char* shared_vs_src = R"(
            #version 450
            layout(location=0) in vec4 aPos;
            layout(location=1) in vec4 aCol;
            layout(location=0) out vec4 vCol;
            layout(location=1) out vec2 vUv;
            void main() { gl_Position = aPos; vCol = aCol; vUv = aPos.xy * 0.5 + 0.5; }
        )";
        VkShaderModule shared_vs = make_mod(dev, shared_vs_src, "vert");

        // Prepass depth-only pipeline
        PipeCfg c_pre;
        c_pre.write_mask = 0; c_pre.depth_test = VK_TRUE; c_pre.depth_write = VK_TRUE; c_pre.depth_op = VK_COMPARE_OP_LESS;
        c_pre.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; c_pre.prim_restart = VK_TRUE;
        VkPipeline p_pre = make_pipe(dev, rp, pl, shared_vs, VK_NULL_HANDLE, W, H, c_pre);

        // 4 EQUAL G-Buffer pipelines reading AppCS SSBO slots 0..3 (sharing canonical VS!)
        VkPipeline p_eq[4]{};
        VkShaderModule fs_eq[4]{};
        for (int i = 0; i < 4; ++i) {
            std::string s = "#version 450\n"
                            "layout(set=0, binding=0) readonly buffer Cols { vec4 cols[4]; };\n"
                            "layout(location=0) in vec4 vCol; layout(location=1) in vec2 vUv;\n"
                            "layout(location=0) out vec4 o;\n"
                            "void main() { o = cols[" + std::to_string(i) + "]; }\n";
            fs_eq[i] = make_mod(dev, s.c_str(), "frag");
            PipeCfg c_eq;
            c_eq.depth_test = VK_TRUE; c_eq.depth_write = VK_FALSE; c_eq.depth_op = VK_COMPARE_OP_EQUAL;
            c_eq.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; c_eq.prim_restart = VK_TRUE;
            p_eq[i] = make_pipe(dev, rp, pl, shared_vs, fs_eq[i], W, H, c_eq);
        }

        // 2 Discard Nanite Multi-FS pipelines (sp_discard, sharing canonical VS!)
        VkPipeline p_disc[2]{};
        VkShaderModule fs_disc[2]{};
        for (int i = 0; i < 2; ++i) {
            std::string s = "#version 450\n"
                            "layout(location=0) in vec4 vCol; layout(location=1) in vec2 vUv;\n"
                            "layout(location=0) out vec4 o;\n"
                            "void main() {\n"
                            "  if (" + std::string(i == 0 ? "vUv.x > 0.75" : "vUv.y < 0.75") + ") discard;\n"
                            "  o = vCol;\n"
                            "}\n";
            fs_disc[i] = make_mod(dev, s.c_str(), "frag");
            PipeCfg c_d;
            c_d.depth_test = VK_TRUE; c_d.depth_write = VK_TRUE; c_d.depth_op = VK_COMPARE_OP_LESS;
            p_disc[i] = make_pipe(dev, rp, pl, shared_vs, fs_disc[i], W, H, c_d);
        }

        // 2 Blend Nanite Multi-FS pipelines (sp_blend, sharing canonical VS!)
        VkPipeline p_bl[2]{};
        VkShaderModule fs_bl[2]{};
        for (int i = 0; i < 2; ++i) {
            std::string s = "#version 450\n"
                            "layout(location=0) in vec4 vCol; layout(location=1) in vec2 vUv;\n"
                            "layout(location=0) out vec4 o;\n"
                            "void main() { o = vec4(vCol.rgb, " + std::string(i == 0 ? "0.5" : "0.5") + "); }\n";
            fs_bl[i] = make_mod(dev, s.c_str(), "frag");
            PipeCfg c_b;
            c_b.depth_test = VK_FALSE; c_b.depth_write = VK_FALSE; c_b.blend = VK_TRUE;
            p_bl[i] = make_pipe(dev, rp, pl, shared_vs, fs_bl[i], W, H, c_b);
        }

        // Build vertices & uint16 indices:
        //  - Strip A (NO 0xFFFF sentinels -> seen_sent == 0!): 8x2 subdivided strip over top-left [0..64, 0..64] at z=0.4
        //  - Strip B (WITH real 0xFFFF sentinels!): 3 disjoint quads across top-right [64..128, 0..64] at z=0.4,
        //    leaving a clear gap in the middle [88..104, 0..64] (no bridge tri allowed!)
        //  - Bottom-left [0..64, 64..128]: 2 overlapping discard; materials (front discards right half so back shows!)
        //  - Bottom-right [64..128, 64..128]: 2 interleaved blend materials
        std::vector<Vtx> verts;
        std::vector<uint16_t> idxs;

        // Strip A (no sentinel, 34 indices = 32 tris -> triggers IdxScan + seen_sent == 0!)
        uint32_t idx_sa_off = (uint32_t)idxs.size();
        uint16_t base_a = (uint16_t)verts.size();
        for (int i = 0; i <= 16; ++i) {
            float x = -1.0f + (float)i / 16.0f; // [-1 .. 0]
            verts.push_back({{x, -1.0f, 0.4f, 1.0f}, {1,1,1,1}});
            verts.push_back({{x,  0.0f, 0.4f, 1.0f}, {1,1,1,1}});
            idxs.push_back((uint16_t)(base_a + i * 2));
            idxs.push_back((uint16_t)(base_a + i * 2 + 1));
        }
        uint32_t idx_sa_cnt = (uint32_t)idxs.size() - idx_sa_off;

        // Strip B (WITH real 0xFFFF sentinels separating 2 disjoint quads in top-right: [0.0..0.375] and [0.625..1.0], gap [0.375..0.625]!)
        uint32_t idx_sb_off = (uint32_t)idxs.size();
        auto add_strip_quad = [&](float x0, float y0, float x1, float y1, float z) {
            uint16_t b = (uint16_t)verts.size();
            verts.push_back({{x0,y0,z,1},{1,1,1,1}});
            verts.push_back({{x0,y1,z,1},{1,1,1,1}});
            verts.push_back({{x1,y0,z,1},{1,1,1,1}});
            verts.push_back({{x1,y1,z,1},{1,1,1,1}});
            idxs.push_back(b); idxs.push_back(b+1); idxs.push_back(b+2); idxs.push_back(b+3);
        };
        // Repeat quads with 0xFFFF breaks so >24 tris (exercises IdxScan Mode 0/1 with real sentinels!)
        for (int r = 0; r < 6; ++r) {
            add_strip_quad(0.0f, -1.0f, 0.375f, 0.0f, 0.4f);
            idxs.push_back(0xFFFFu);
            add_strip_quad(0.625f, -1.0f, 1.0f, 0.0f, 0.4f);
            if (r < 5) idxs.push_back(0xFFFFu);
        }
        uint32_t idx_sb_cnt = (uint32_t)idxs.size() - idx_sb_off;

        // Discard quads in bottom-left [0..64, 64..128] (vUv.x in [0..0.5], vUv.y in [0.5..1.0]):
        //   Back quad (mat 1, discards vUv.y < 0.75 -> visible on y in [96..128]) at z=0.6, green (0.1, 0.9, 0.1)
        //   Front quad (mat 0, discards vUv.x > 0.75 -> never discards in BL, wait: let's make mat 0 cover BL+BR
        //   so vUv.x > 0.75 discards on x in [96..128], and let's put both in [64..128, 64..128]!)
        // Even cleaner: place discard pair in bottom-right [64..128, 64..128] (vUv.x in [0.5..1.0], vUv.y in [0.5..1.0]):
        //   Front mat 0 (z=0.3, blue 0.1,0.2,0.95): discards vUv.x > 0.75 (x > 96) -> covers [64..96, 64..128]!
        //   Back  mat 1 (z=0.6, yellow 0.95,0.9,0.1): discards vUv.y < 0.75 (y < 96) -> visible at [96..128, 96..128]!
        // Use 2x2 non-overlapping grids (8 tris each, 1 layer per material -> 2 total layers <= sp_k=3!)
        uint32_t off_d0 = (uint32_t)verts.size();
        for (int gx = 0; gx < 2; ++gx) for (int gy = 0; gy < 2; ++gy) {
            float x0 = 0.0f + gx * 0.5f, x1 = x0 + 0.5f;
            float y0 = 0.0f + gy * 0.5f, y1 = y0 + 0.5f;
            Vtx a{{x0,y0,0.3f,1},{0.1f,0.2f,0.95f,1}}, b0{{x1,y0,0.3f,1},{0.1f,0.2f,0.95f,1}},
                c0{{x0,y1,0.3f,1},{0.1f,0.2f,0.95f,1}}, d0{{x1,y1,0.3f,1},{0.1f,0.2f,0.95f,1}};
            verts.push_back(a); verts.push_back(b0); verts.push_back(c0);
            verts.push_back(b0); verts.push_back(d0); verts.push_back(c0);
        }
        uint32_t cnt_d0 = (uint32_t)verts.size() - off_d0;

        uint32_t off_d1 = (uint32_t)verts.size();
        for (int gx = 0; gx < 2; ++gx) for (int gy = 0; gy < 2; ++gy) {
            float x0 = 0.0f + gx * 0.5f, x1 = x0 + 0.5f;
            float y0 = 0.0f + gy * 0.5f, y1 = y0 + 0.5f;
            Vtx a{{x0,y0,0.6f,1},{0.95f,0.9f,0.1f,1}}, b0{{x1,y0,0.6f,1},{0.95f,0.9f,0.1f,1}},
                c0{{x0,y1,0.6f,1},{0.95f,0.9f,0.1f,1}}, d0{{x1,y1,0.6f,1},{0.95f,0.9f,0.1f,1}};
            verts.push_back(a); verts.push_back(b0); verts.push_back(c0);
            verts.push_back(b0); verts.push_back(d0); verts.push_back(c0);
        }
        uint32_t cnt_d1 = (uint32_t)verts.size() - off_d1;

        // Interleaved 2-material blend in bottom-left [0..64, 64..128]:
        //   Clear is (0,0,0,1). Draw mat0 (red 1,0,0 a=0.5) -> (0.5, 0, 0). Then mat1 (green 0,1,0 a=0.5) -> (0.25, 0.5, 0)!
        uint32_t off_b0 = (uint32_t)verts.size();
        for (int k = 0; k < 2; ++k) { // 4 tris (>2 -> Nanite blend pool!)
            Vtx a{{-1,0,0.5f,1},{1,0,0,0.5f}}, b0{{0,0,0.5f,1},{1,0,0,0.5f}},
                c0{{-1,1,0.5f,1},{1,0,0,0.5f}}, d0{{0,1,0.5f,1},{1,0,0,0.5f}};
            verts.push_back(a); verts.push_back(b0); verts.push_back(c0);
            verts.push_back(b0); verts.push_back(d0); verts.push_back(c0);
        }
        uint32_t cnt_b0 = (uint32_t)verts.size() - off_b0;
        // Wait: 2 identical overlapping blend quads would blend TWICE! Use a 2x2 grid (8 non-overlapping tris) instead!
        verts.resize(off_b0);
        for (int gx = 0; gx < 2; ++gx) for (int gy = 0; gy < 2; ++gy) {
            float x0 = -1.0f + gx * 0.5f, x1 = x0 + 0.5f;
            float y0 =  0.0f + gy * 0.5f, y1 = y0 + 0.5f;
            Vtx a{{x0,y0,0.5f,1},{1,0,0,0.5f}}, b0{{x1,y0,0.5f,1},{1,0,0,0.5f}},
                c0{{x0,y1,0.5f,1},{1,0,0,0.5f}}, d0{{x1,y1,0.5f,1},{1,0,0,0.5f}};
            verts.push_back(a); verts.push_back(b0); verts.push_back(c0);
            verts.push_back(b0); verts.push_back(d0); verts.push_back(c0);
        }
        cnt_b0 = (uint32_t)verts.size() - off_b0;

        uint32_t off_b1 = (uint32_t)verts.size();
        for (int gx = 0; gx < 2; ++gx) for (int gy = 0; gy < 2; ++gy) {
            float x0 = -1.0f + gx * 0.5f, x1 = x0 + 0.5f;
            float y0 =  0.0f + gy * 0.5f, y1 = y0 + 0.5f;
            Vtx a{{x0,y0,0.5f,1},{0,1,0,0.5f}}, b0{{x1,y0,0.5f,1},{0,1,0,0.5f}},
                c0{{x0,y1,0.5f,1},{0,1,0,0.5f}}, d0{{x1,y1,0.5f,1},{0,1,0,0.5f}};
            verts.push_back(a); verts.push_back(b0); verts.push_back(c0);
            verts.push_back(b0); verts.push_back(d0); verts.push_back(c0);
        }
        uint32_t cnt_b1 = (uint32_t)verts.size() - off_b1;

        BufObj vb4 = make_buf(pd, dev, verts.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb4.ptr, verts.data(), verts.size() * sizeof(Vtx));
        BufObj ib4 = make_buf(pd, dev, idxs.size() * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        memcpy(ib4.ptr, idxs.data(), idxs.size() * sizeof(uint16_t));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));

        // 4A: 4 back-to-back independent AppCS dispatches (tests no unnecessary serialization + proper barrier before RP!)
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        struct CsPC { uint32_t slot; float r, g, b; };
        CsPC cvals[4] = {
            {0, 0.8f, 0.2f, 0.3f}, // Top-left EQUAL strip A
            {1, 0.2f, 0.7f, 0.9f}, // Top-right EQUAL strip B
            {2, 0.9f, 0.5f, 0.1f},
            {3, 0.3f, 0.9f, 0.4f},
        };
        for (int i = 0; i < 4; ++i) {
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, &cvals[i]);
            vkCmdDispatch(cb, 1, 1, 1);
        }
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

        VkClearValue cv[2]; cv[0].color = {{0,0,0,1}}; cv[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cv};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb4.buf, &off);
        vkCmdBindIndexBuffer(cb, ib4.buf, 0, VK_INDEX_TYPE_UINT16);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dset, 0, nullptr);

        // 4B/4C: Depth Pre-Pass for Strip A (no sentinel) + Strip B (0xFFFF sentinels)
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_pre);
        vkCmdDrawIndexed(cb, idx_sa_cnt, 1, idx_sa_off, 0, 0);
        vkCmdDrawIndexed(cb, idx_sb_cnt, 1, idx_sb_off, 0, 0);

        // EQUAL 16-ULP Hi-Z G-Buffer pass across heterogeneous pipelines sharing canonical VS!
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_eq[0]);
        vkCmdDrawIndexed(cb, idx_sa_cnt, 1, idx_sa_off, 0, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_eq[1]);
        vkCmdDrawIndexed(cb, idx_sb_cnt, 1, idx_sb_off, 0, 0);

        // 4D: Multi-material discard; Nanite Multi-FS (sp_discard, s_mat_id, 8x4 sub-tile)
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_disc[0]);
        vkCmdDraw(cb, cnt_d0, 1, off_d0, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_disc[1]);
        vkCmdDraw(cb, cnt_d1, 1, off_d1, 0);

        // 4D: Multi-material strict-order alpha-blend Nanite Multi-FS (sp_blend)
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_bl[0]);
        vkCmdDraw(cb, cnt_b0, 1, off_b0, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_bl[1]);
        vkCmdDraw(cb, cnt_b1, 1, off_b1, 0);

        vkCmdEndRenderPass(cb);
        copy_img_to_buf(cb, col.img, rb.buf, W, H, VK_IMAGE_ASPECT_COLOR_BIT);
        VK_CHK(vkEndCommandBuffer(cb));
        submit_and_wait(dev, q, cb, fence);

        const uint8_t* px = (const uint8_t*)rb.ptr;
        bool t4_ok = true;
        // Strip A (no sentinel, EQUAL Hi-Z, AppCS slot 0 = 204, 51, 77, 255)
        t4_ok &= px_near(px, W, 32, 32, 204, 51, 77, 255, 2, "4C_stripA_nosent");
        // Strip B left lobe [64..88, 0..64] (AppCS slot 1 = 51, 179, 230, 255)
        t4_ok &= px_near(px, W, 76, 32, 51, 179, 230, 255, 2, "4C_stripB_left");
        // Strip B GAP [88..104, 0..64] MUST be black (0,0,0,255) — NO bridge triangle across 0xFFFF!
        t4_ok &= px_near(px, W, 96, 32, 0, 0, 0, 255, 1, "4C_stripB_gap");
        // Strip B right lobe [104..128, 0..64]
        t4_ok &= px_near(px, W, 116, 32, 51, 179, 230, 255, 2, "4C_stripB_right");
        // Discard front blue [64..96, 64..128] -> (26, 51, 242, 255)
        t4_ok &= px_near(px, W, 80, 80, 26, 51, 242, 255, 2, "4D_disc_front");
        // Discard top-right of BR [96..128, 64..96] (BOTH mat 0 & mat 1 discard -> stays black 0,0,0,255!)
        t4_ok &= px_near(px, W, 112, 80, 0, 0, 0, 255, 1, "4D_disc_both_cut");
        // Discard bot-right of BR [96..128, 96..128] (mat 0 discards -> mat 1 yellow 242,230,26,255 shows!)
        t4_ok &= px_near(px, W, 112, 112, 242, 230, 26, 255, 2, "4D_disc_back_yellow");
        // Blend BL [0..64, 64..128]: red 0.5 over black -> (0.5,0,0), then green 0.5 over that -> (0.25, 0.5, 0) = (64, 128, 0; alpha=128)!
        t4_ok &= px_near(px, W, 32, 96, 64, 128, 0, 128, 3, "4D_blend_order");

        append_dump(dump_bytes, px, (size_t)W * H * 4);
        printf("[Test 4] AppCS+CanonicalVS+EQUAL-HiZ+seen_sent+Nanite(discard/blend): %s (hash=0x%08x)\n",
               t4_ok ? "PASS" : "FAIL", fnv1a(px, (size_t)W * H * 4));
        all_ok &= t4_ok;

        vkDestroyPipeline(dev, cs_pipe, nullptr); vkDestroyShaderModule(dev, csm, nullptr);
        vkDestroyPipeline(dev, p_pre, nullptr);   vkDestroyShaderModule(dev, shared_vs, nullptr);
        for (int i = 0; i < 4; ++i) { vkDestroyPipeline(dev, p_eq[i], nullptr); vkDestroyShaderModule(dev, fs_eq[i], nullptr); }
        for (int i = 0; i < 2; ++i) {
            vkDestroyPipeline(dev, p_disc[i], nullptr); vkDestroyShaderModule(dev, fs_disc[i], nullptr);
            vkDestroyPipeline(dev, p_bl[i], nullptr);   vkDestroyShaderModule(dev, fs_bl[i], nullptr);
        }
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyDescriptorPool(dev, dpool, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        destroy_buf(dev, cs_ssbo); destroy_buf(dev, vb4); destroy_buf(dev, ib4);
        vkDestroyFramebuffer(dev, fb, nullptr); vkDestroyRenderPass(dev, rp, nullptr);
        destroy_img(dev, col); destroy_img(dev, dep); destroy_buf(dev, rb);
    }

    // =========================================================================
    // TEST 5 (v1.9): Coalesced Deferred Lighting Stencil-Volume + Additive Shade
    //   20 overlapping indexed cube light volumes (per-light UBOs -> VS BDA + FS BDA,
    //   10+ overlapping lights on center pixels -> 5-bit sp_k multi-layer vis_buf,
    //   foreground/background/sky stencil & depth rejection, near-plane clipping,
    //   plus exact final stencil buffer readback!)
    // =========================================================================
    {
        const uint32_t W = 128, H = 128;
        const uint32_t N_LIGHTS = 20;
        ImgObj col = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT_S8_UINT,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        BufObj rb_col = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        BufObj rb_stn = make_buf(pd, dev, (VkDeviceSize)W * H, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkRenderPass rp = make_rp(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT_S8_UINT, true, true);
        VkFramebuffer fb = make_fb(dev, rp, W, H, col.view, dep.view);

        // Descriptor set layout: set 0, binding 0 = per-light UBO (used in BOTH VS and FS!)
        VkDescriptorSetLayoutBinding dslb{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                                          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dslb};
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));
        VkPipelineLayoutCreateInfo pl_plain_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkPipelineLayout pl_plain = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &pl_plain_ci, nullptr, &pl_plain));

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, N_LIGHTS};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, N_LIGHTS, 1, &dps};
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

        struct LightUbo {
            float xy_minmax[4]; // x0, y0, x1, y1 in NDC
            float z_minmax[4];  // z0, z1, 0, 0
            float color[4];     // additive RGBA
        };
        std::vector<BufObj> ubos(N_LIGHTS);
        std::vector<VkDescriptorSet> dsets(N_LIGHTS, VK_NULL_HANDLE);
        std::vector<LightUbo> ldata(N_LIGHTS);
        for (uint32_t i = 0; i < N_LIGHTS; ++i) {
            LightUbo u{};
            if (i < 16u) {
                // 4x4 overlapping grid covering [0..112, 0..112] (each tile spans 0.90 in NDC so center gets ~12 hits!)
                uint32_t gx = i % 4u, gy = i / 4u;
                float cx = -0.60f + gx * 0.36f;
                float cy = -0.60f + gy * 0.36f;
                u.xy_minmax[0] = cx - 0.50f; u.xy_minmax[1] = cy - 0.50f;
                u.xy_minmax[2] = cx + 0.50f; u.xy_minmax[3] = cy + 0.50f;
                u.z_minmax[0] = 0.25f; u.z_minmax[1] = 0.75f;
                u.color[0] = 0.03f + 0.005f * (float)gx;
                u.color[1] = 0.02f + 0.005f * (float)gy;
                u.color[2] = 0.015f;
                u.color[3] = 0.0f;
            } else if (i < 19u) {
                // 3 extra overlapping central lights covering [-0.45..0.45]^2
                float d = (float)(i - 16u) * 0.05f;
                u.xy_minmax[0] = -0.45f + d; u.xy_minmax[1] = -0.45f + d;
                u.xy_minmax[2] =  0.45f + d; u.xy_minmax[3] =  0.45f + d;
                u.z_minmax[0] = 0.28f; u.z_minmax[1] = 0.72f;
                u.color[0] = 0.04f; u.color[1] = 0.05f; u.color[2] = 0.06f; u.color[3] = 0.0f;
            } else {
                // Light 19: camera-inside-volume near-plane clipped cube (z_min = -0.20, z_max = 0.78) on [-0.30..0.35]^2
                u.xy_minmax[0] = -0.30f; u.xy_minmax[1] = -0.30f;
                u.xy_minmax[2] =  0.35f; u.xy_minmax[3] =  0.35f;
                u.z_minmax[0] = -0.20f; u.z_minmax[1] = 0.78f;
                u.color[0] = 0.12f; u.color[1] = 0.04f; u.color[2] = 0.08f; u.color[3] = 0.0f;
            }
            ldata[i] = u;
            ubos[i] = make_buf(pd, dev, sizeof(LightUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            memcpy(ubos[i].ptr, &u, sizeof(LightUbo));
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl};
            VK_CHK(vkAllocateDescriptorSets(dev, &dsai, &dsets[i]));
            VkDescriptorBufferInfo dbi{ubos[i].buf, 0, sizeof(LightUbo)};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[i], 0, 0, 1,
                                     VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
            vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);
        }

        const char* vs_scene = R"(
            #version 450
            layout(location=0) in vec4 aPos;
            void main() { gl_Position = aPos; }
        )";
        const char* fs_scene = R"(
            #version 450
            layout(location=0) out vec4 oCol;
            void main() { oCol = vec4(0.05, 0.05, 0.08, 1.0); }
        )";
        const char* vs_light = R"(
            #version 450
            layout(location=0) in vec4 aPos; // unit cube in [0..1]^3
            layout(set=0, binding=0) uniform LU {
                vec4 xy_minmax;
                vec4 z_minmax;
                vec4 color;
            } u;
            void main() {
                float x = mix(u.xy_minmax.x, u.xy_minmax.z, aPos.x);
                float y = mix(u.xy_minmax.y, u.xy_minmax.w, aPos.y);
                float z = mix(u.z_minmax.x,  u.z_minmax.y,  aPos.z);
                gl_Position = vec4(x, y, z, 1.0);
            }
        )";
        const char* fs_light = R"(
            #version 450
            layout(set=0, binding=0) uniform LU {
                vec4 xy_minmax;
                vec4 z_minmax;
                vec4 color;
            } u;
            layout(location=0) out vec4 oCol;
            void main() { oCol = u.color; }
        )";
        VkShaderModule sm_vs_sc = make_mod(dev, vs_scene, "vert");
        VkShaderModule sm_fs_sc = make_mod(dev, fs_scene, "frag");
        VkShaderModule sm_vs_lt = make_mod(dev, vs_light, "vert");
        VkShaderModule sm_fs_lt = make_mod(dev, fs_light, "frag");

        // Scene G-Buffer prepass: writes depth + sets stencil bit 2 (0x04)
        PipeCfg cfg_sc;
        cfg_sc.vb_stride = 16; cfg_sc.vb_pos_only = true;
        cfg_sc.depth_test = VK_TRUE; cfg_sc.depth_write = VK_TRUE; cfg_sc.depth_op = VK_COMPARE_OP_ALWAYS;
        cfg_sc.stencil_test = VK_TRUE;
        cfg_sc.stn_front = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xFF, 0x04, 0x04};
        cfg_sc.stn_back  = cfg_sc.stn_front;
        VkPipeline p_scene = make_pipe(dev, rp, pl_plain, sm_vs_sc, sm_fs_sc, W, H, cfg_sc);

        // Light Mark A_p: cull=FRONT (back faces at z1), GREATER depth test, pass=REPLACE(1) dfail=ZERO wm=0x01, write_mask=0
        PipeCfg cfg_mark;
        cfg_mark.vb_stride = 16; cfg_mark.vb_pos_only = true;
        cfg_mark.cull = VK_CULL_MODE_FRONT_BIT;
        cfg_mark.depth_test = VK_TRUE; cfg_mark.depth_write = VK_FALSE; cfg_mark.depth_op = VK_COMPARE_OP_GREATER;
        cfg_mark.stencil_test = VK_TRUE;
        cfg_mark.stn_front = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_ZERO, VK_COMPARE_OP_ALWAYS, 0xFF, 0x01, 0x01};
        cfg_mark.stn_back  = cfg_mark.stn_front;
        cfg_mark.write_mask = 0x0;
        VkPipeline p_mark = make_pipe(dev, rp, pl, sm_vs_lt, VK_NULL_HANDLE, W, H, cfg_mark);

        // Light Shade B_p: cull=BACK (front faces at z0), LESS depth test, EQUAL(0x05) cm=0x05 wm=0, additive ONE+ONE
        PipeCfg cfg_shade;
        cfg_shade.vb_stride = 16; cfg_shade.vb_pos_only = true;
        cfg_shade.cull = VK_CULL_MODE_BACK_BIT;
        cfg_shade.depth_test = VK_TRUE; cfg_shade.depth_write = VK_FALSE; cfg_shade.depth_op = VK_COMPARE_OP_LESS;
        cfg_shade.stencil_test = VK_TRUE;
        cfg_shade.stn_front = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0x05, 0x00, 0x05};
        cfg_shade.stn_back  = cfg_shade.stn_front;
        cfg_shade.blend = VK_TRUE; cfg_shade.additive_blend = true;
        VkPipeline p_shade = make_pipe(dev, rp, pl, sm_vs_lt, sm_fs_lt, W, H, cfg_shade);

        // Scene quads: main [0..96, 0..96] z=0.50, foreground [0..32, 0..32] z=0.15, background [0..32, 64..96] z=0.85
        auto push_quad = [](std::vector<float>& v, float x0, float y0, float x1, float y1, float z) {
            float q[6][4] = {
                {x0,y0,z,1}, {x0,y1,z,1}, {x1,y0,z,1},
                {x1,y0,z,1}, {x0,y1,z,1}, {x1,y1,z,1}
            };
            for (int k = 0; k < 6; ++k) v.insert(v.end(), q[k], q[k] + 4);
        };
        std::vector<float> sc_v;
        push_quad(sc_v, -1.0f, -1.0f,  0.5f,  0.5f, 0.50f); // [0..96, 0..96] z=0.50
        push_quad(sc_v, -1.0f, -1.0f, -0.5f, -0.5f, 0.15f); // [0..32, 0..32] z=0.15 (foreground!)
        push_quad(sc_v, -1.0f,  0.0f, -0.5f,  0.5f, 0.85f); // [0..32, 64..96] z=0.85 (background!)
        BufObj vb_sc = make_buf(pd, dev, sc_v.size() * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb_sc.ptr, sc_v.data(), sc_v.size() * sizeof(float));

        // Indexed unit cube [0..1]^3 with CCW outward-facing triangles in Vulkan NDC (+Y down):
        // Front face (z=0): (0,0,0),(0,1,0),(1,1,0) has cross((0,1),(1,1)) = -1 < 0 -> wait, check Vulkan CCW with +Y down:
        // In screen coords (x right, y down), cross = (s1.x-s0.x)*(s2.y-s0.y) - (s1.y-s0.y)*(s2.x-s0.x).
        // Front face is CCW when area < 0! (0,0)->(1,0)->(0,1) has (1)*(1) - 0 = +1 (CW); (0,0)->(0,1)->(1,0) has 0 - 1 = -1 (CCW!).
        const float cube_v[8][4] = {
            {0,0,0,1}, {1,0,0,1}, {1,1,0,1}, {0,1,0,1}, // z=0 (front, near)
            {0,0,1,1}, {1,0,1,1}, {1,1,1,1}, {0,1,1,1}, // z=1 (back, far)
        };
        // Outward-facing CCW (front face z=0 is CCW from -Z; back face z=1 is CW from -Z so culled by BACK, kept by FRONT!)
        const uint16_t cube_i[36] = {
            0,3,2, 0,2,1, // z=0 (front: CCW -> area < 0 -> FRONT face!)
            4,5,6, 4,6,7, // z=1 (back:  CW  -> area > 0 -> BACK face!)
            0,4,7, 0,7,3, // x=0 (left)
            1,2,6, 1,6,5, // x=1 (right)
            0,1,5, 0,5,4, // y=0 (top)
            3,7,6, 3,6,2  // y=1 (bottom)
        };
        BufObj vb_cube = make_buf(pd, dev, sizeof(cube_v), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb_cube.ptr, cube_v, sizeof(cube_v));
        BufObj ib_cube = make_buf(pd, dev, sizeof(cube_i), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        memcpy(ib_cube.ptr, cube_i, sizeof(cube_i));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cv[2]; cv[0].color = {{0,0,0,1}}; cv[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cv};
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize off = 0;

        // 1) Scene geometry prepass
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_scene);
        vkCmdBindVertexBuffers(cb, 0, 1, &vb_sc.buf, &off);
        vkCmdDraw(cb, (uint32_t)(sc_v.size() / 4), 1, 0, 0);

        // 2) 20 consecutive (Mark A_p, Shade B_p) deferred light volume pairs!
        vkCmdBindVertexBuffers(cb, 0, 1, &vb_cube.buf, &off);
        vkCmdBindIndexBuffer(cb, ib_cube.buf, 0, VK_INDEX_TYPE_UINT16);
        for (uint32_t i = 0; i < N_LIGHTS; ++i) {
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dsets[i], 0, nullptr);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_mark);
            vkCmdDrawIndexed(cb, 36, 1, 0, 0, 0);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_shade);
            vkCmdDrawIndexed(cb, 36, 1, 0, 0, 0);
        }

        vkCmdEndRenderPass(cb);
        copy_img_to_buf(cb, col.img, rb_col.buf, W, H, VK_IMAGE_ASPECT_COLOR_BIT);
        copy_img_to_buf(cb, dep.img, rb_stn.buf, W, H, VK_IMAGE_ASPECT_STENCIL_BIT);
        VK_CHK(vkEndCommandBuffer(cb));
        submit_and_wait(dev, q, cb, fence);

        const uint8_t* px = (const uint8_t*)rb_col.ptr;
        const uint8_t* st = (const uint8_t*)rb_stn.ptr;
        bool t5_ok = true;
        // Compute exact expected additive color at any scene pixel (x, y)
        auto exp_col_at = [&](uint32_t x, uint32_t y, float z_sc, bool has_geo, float out_c[3]) {
            out_c[0] = has_geo ? 0.05f : 0.0f;
            out_c[1] = has_geo ? 0.05f : 0.0f;
            out_c[2] = has_geo ? 0.08f : 0.0f;
            if (!has_geo) return;
            float nx = ((float)x + 0.5f) / (float)W * 2.0f - 1.0f;
            float ny = ((float)y + 0.5f) / (float)H * 2.0f - 1.0f;
            for (uint32_t i = 0; i < N_LIGHTS; ++i) {
                const auto& u = ldata[i];
                if (nx >= u.xy_minmax[0] && nx <= u.xy_minmax[2] &&
                    ny >= u.xy_minmax[1] && ny <= u.xy_minmax[3]) {
                    bool mark_pass = (u.z_minmax[1] > z_sc);
                    // Light 19 has z0 = -0.20 (behind near plane z=0 -> clipped out on front face? Wait: cube z=0 front face is at z=-0.20 -> clipped!)
                    bool shade_z = (u.z_minmax[0] >= 0.0f) && (u.z_minmax[0] < z_sc);
                    if (mark_pass && shade_z) {
                        out_c[0] += u.color[0]; out_c[1] += u.color[1]; out_c[2] += u.color[2];
                    }
                }
            }
        };
        float ec[3];
        // Foreground (16, 16) z=0.15 -> unlit base scene (13, 13, 20, 255)
        t5_ok &= px_near(px, W, 16, 16, 13, 13, 20, 255, 2, "5_foreground_unlit");
        // Background (16, 80) z=0.85 -> unlit base scene (13, 13, 20, 255)
        t5_ok &= px_near(px, W, 16, 80, 13, 13, 20, 255, 2, "5_background_unlit");
        // Sky (112, 112) -> black (0, 0, 0, 255) and stencil == 0x00!
        t5_ok &= px_near(px, W, 112, 112, 0, 0, 0, 255, 1, "5_sky_unlit");
        if (st[112 * W + 112] != 0x00u) {
            fprintf(stderr, "  STENCIL MISMATCH [5_sky_stn]: got=0x%02x exp=0x00\n", st[112 * W + 112]);
            t5_ok = false;
        }
        // Center (64, 64) z=0.50 -> lit by ~12+ overlapping lights + final stencil == 0x05 (from Light 19 back face at z=0.78!)
        exp_col_at(64, 64, 0.50f, true, ec);
        t5_ok &= px_near(px, W, 64, 64, (int)lroundf(ec[0]*255), (int)lroundf(ec[1]*255), (int)lroundf(ec[2]*255), 255, 4, "5_center_multi_lit");
        if (st[64 * W + 64] != 0x05u) {
            fprintf(stderr, "  STENCIL MISMATCH [5_center_stn]: got=0x%02x exp=0x05\n", st[64 * W + 64]);
            t5_ok = false;
        }
        // Background (16, 80) z=0.85 -> final stencil == 0x04 (bit 0 cleared to 0 by depthFail=ZERO, bit 2 preserved!)
        if (st[80 * W + 16] != 0x04u) {
            fprintf(stderr, "  STENCIL MISMATCH [5_bg_stn]: got=0x%02x exp=0x04\n", st[80 * W + 16]);
            t5_ok = false;
        }
        // Expand stencil to RGBA for 0-diff dump verification against Reference & PTX=0!
        std::vector<uint8_t> st_rgba((size_t)W * H * 4);
        for (size_t i = 0; i < (size_t)W * H; ++i) {
            st_rgba[i*4+0] = st[i]; st_rgba[i*4+1] = st[i]; st_rgba[i*4+2] = st[i]; st_rgba[i*4+3] = 255;
        }
        append_dump(dump_bytes, px, (size_t)W * H * 4);
        append_dump(dump_bytes, st_rgba.data(), st_rgba.size());
        printf("[Test 5] v1.9 Coalesced Deferred Lighting (20 Lights + Multi-Layer + Stencil): %s (col=0x%08x stn=0x%08x)\n",
               t5_ok ? "PASS" : "FAIL", fnv1a(px, (size_t)W * H * 4), fnv1a(st, (size_t)W * H));
        all_ok &= t5_ok;

        vkDestroyPipeline(dev, p_scene, nullptr);
        vkDestroyPipeline(dev, p_mark, nullptr);
        vkDestroyPipeline(dev, p_shade, nullptr);
        vkDestroyShaderModule(dev, sm_vs_sc, nullptr); vkDestroyShaderModule(dev, sm_fs_sc, nullptr);
        vkDestroyShaderModule(dev, sm_vs_lt, nullptr); vkDestroyShaderModule(dev, sm_fs_lt, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr); vkDestroyPipelineLayout(dev, pl_plain, nullptr);
        vkDestroyDescriptorPool(dev, dpool, nullptr); vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        for (auto& u : ubos) destroy_buf(dev, u);
        destroy_buf(dev, vb_sc); destroy_buf(dev, vb_cube); destroy_buf(dev, ib_cube);
        vkDestroyFramebuffer(dev, fb, nullptr); vkDestroyRenderPass(dev, rp, nullptr);
        destroy_img(dev, col); destroy_img(dev, dep); destroy_buf(dev, rb_col); destroy_buf(dev, rb_stn);
    }

    if (!dump_path.empty()) {
        FILE* f = fopen(dump_path.c_str(), "wb");
        if (!f) { fprintf(stderr, "Cannot open dump path %s\n", dump_path.c_str()); return 1; }
        fwrite(dump_bytes.data(), 1, dump_bytes.size(), f);
        fclose(f);
    }

    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, cp, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    printf("[v1.6] Overall: %s (total_dump_hash=0x%08x)\n",
           all_ok ? "ALL PASS" : "FAILED", fnv1a(dump_bytes.data(), dump_bytes.size()));
    return all_ok ? 0 : 1;
}
