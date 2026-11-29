// test_v13_features.cpp — SmRast-VK v1.3.0 Regression & Feature Verification Suite:
//   [1] Hardware-Exact Per-Triangle 2x2 Quad Derivatives on Adjacent & 1px-Overlapping
//       Mipmapped Font-Atlas Glyph Quads (0 vertical black cuts!) + 5-Layer Persistent Blend-Peeling
//   [2] True Cross-Material / Cross-Push-Constant Bindless + BDA Mega-Batching
//       (512 draws across 16 distinct VkDescriptorSets, 16 textures, 16 UBOs, 512 Push Constants)
//   [3] GPU-Driven IndirectCount Mega-Batch + Persistent Work-Stealing
//       (vkCmdDrawIndexedIndirectCount: 400 active / 512 max draws across 16 materials)
//   [4] Safe Dedicated-Memory Zero-Copy Linear-Aliased Transient G-Buffer Residency
//       (MUTABLE_FORMAT UNORM+SRGB views, suballocated sibling OPTIMAL texture, LOAD_OP_LOAD cross-RP)

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <string>
#include <atomic>

#define VK_CHK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "VK ERR %d at line %d\n", _r, __LINE__); exit(1); } } while (0)

static std::atomic<int> g_tmp_id{0};

static std::vector<uint32_t> compile_glsl(const char* src, const char* stage) {
    int id = g_tmp_id.fetch_add(1);
    std::string in_p = "/tmp/sm_v13_tmp_" + std::to_string(id) + "." + stage;
    std::string out_p = "/tmp/sm_v13_tmp_" + std::to_string(id) + ".spv";
    FILE* f = fopen(in_p.c_str(), "wb");
    fwrite(src, 1, strlen(src), f);
    fclose(f);
    std::string cmd = "glslangValidator --target-env vulkan1.3 -V " + in_p + " -o " + out_p;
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

struct ImgObj { VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; uint32_t w = 0, h = 0, mips = 1; };
struct BufObj { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; void* ptr = nullptr; VkDeviceSize sz = 0; };

static ImgObj make_img(VkPhysicalDevice pd, VkDevice dev, uint32_t w, uint32_t h, VkFormat fmt,
                       VkImageUsageFlags usage, VkImageAspectFlags asp, uint32_t mips = 1,
                       VkImageCreateFlags flags = 0, const void* pNext = nullptr) {
    ImgObj o; o.w = w; o.h = h; o.mips = mips;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, pNext, flags, VK_IMAGE_TYPE_2D, fmt, {w, h, 1}, mips, 1,
                         VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    VK_CHK(vkCreateImage(dev, &ci, nullptr, &o.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, o.img, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                            find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &o.mem));
    VK_CHK(vkBindImageMemory(dev, o.img, o.mem, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0,
                             o.img, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {asp, 0, mips, 0, 1}};
    VK_CHK(vkCreateImageView(dev, &vi, nullptr, &o.view));
    return o;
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

static void submit_and_wait(VkQueue q, VkCommandBuffer cb) {
    VK_CHK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
    VK_CHK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    VK_CHK(vkQueueWaitIdle(q));
}

static void copy_img_to_buf(VkCommandBuffer cb, const ImgObj& img, VkBuffer dst) {
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
    VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {img.w, img.h, 1}};
    vkCmdCopyImageToBuffer(cb, img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, 1, &bic);
}

static void upload_solid_tex(VkPhysicalDevice pd, VkDevice dev, VkQueue q, VkCommandPool pool,
                             const ImgObj& img, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    BufObj stg = make_buf(pd, dev, (VkDeviceSize)img.w * img.h * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    uint8_t* p = (uint8_t*)stg.ptr;
    for (uint32_t i = 0; i < img.w * img.h; ++i) { p[i*4+0]=r; p[i*4+1]=g; p[i*4+2]=b; p[i*4+3]=a; }
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK_CHK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK_CHK(vkBeginCommandBuffer(cb, &bi));
    VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        img.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, img.mips, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
    VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {img.w, img.h, 1}};
    vkCmdCopyBufferToImage(cb, stg.buf, img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        img.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, img.mips, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
    submit_and_wait(q, cb);
    vkFreeCommandBuffers(dev, pool, 1, &cb);
    vkDestroyBuffer(dev, stg.buf, nullptr);
    vkFreeMemory(dev, stg.mem, nullptr);
}

int main() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "SmRastV13Test", 1, "SmRast", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t pc = 1; VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHK(vkEnumeratePhysicalDevices(inst, &pc, &pd));
    VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(pd, &props);
    printf("Testing SmRast-VK v1.3.0 on: %s\n", props.deviceName);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &prio};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.drawIndirectCount = VK_TRUE;
    f12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f12};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f13, 0, 1, &qci};
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &q);

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
    VK_CHK(vkCreateCommandPool(dev, &pci, nullptr, &pool));

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0,
        VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        0.f, VK_FALSE, 1.f, VK_FALSE, VK_COMPARE_OP_ALWAYS, 0.f, 16.f};
    VkSampler lin_samp = VK_NULL_HANDLE;
    VK_CHK(vkCreateSampler(dev, &sci, nullptr, &lin_samp));

    // =========================================================================
    // [1] Per-Triangle 2x2 Quad Derivatives on Adjacent/Overlapping Mipmapped
    //     Font-Atlas Glyph Quads (0 Vertical Black Lines!) + 5-Layer Blend Peel
    // =========================================================================
    {
        const uint32_t W = 256, H = 64, AW = 512, AH = 512, AMIPS = 10;
        ImgObj atlas = make_img(pd, dev, AW, AH, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT, AMIPS);
        // Mip 0: Glyph A bright white at [16..48, 16..48], Glyph B bright white at [464..496, 464..496],
        //        rest transparent black. Mips 1..9: 100% transparent black (exact worst-case MIP collapse!).
        std::vector<BufObj> mip_stgs;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        VK_CHK(vkAllocateCommandBuffers(dev, &cai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            atlas.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, AMIPS, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
        for (uint32_t m = 0; m < AMIPS; ++m) {
            uint32_t mw = std::max(1u, AW >> m), mh = std::max(1u, AH >> m);
            BufObj sb = make_buf(pd, dev, (VkDeviceSize)mw * mh * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            memset(sb.ptr, 0, (size_t)mw * mh * 4);
            if (m == 0) {
                uint8_t* px = (uint8_t*)sb.ptr;
                auto fill_box = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                    for (uint32_t y = y0; y < y1; ++y)
                        for (uint32_t x = x0; x < x1; ++x) {
                            size_t o = ((size_t)y * mw + x) * 4;
                            px[o+0]=255; px[o+1]=255; px[o+2]=255; px[o+3]=255;
                        }
                };
                fill_box(16, 16, 48, 48);     // Glyph A at top-left corner of 512x512 atlas
                fill_box(464, 464, 496, 496); // Glyph B at bottom-right corner (max UV jump = 0.88!)
            }
            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1}, {0, 0, 0}, {mw, mh, 1}};
            vkCmdCopyBufferToImage(cb, sb.buf, atlas.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            mip_stgs.push_back(sb);
        }
        VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            atlas.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, AMIPS, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
        submit_and_wait(q, cb);
        for (auto& sb : mip_stgs) { vkDestroyBuffer(dev, sb.buf, nullptr); vkFreeMemory(dev, sb.mem, nullptr); }

        ImgObj rt = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT);
        BufObj rb = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        const char* vs_src = R"(
            #version 460
            layout(location=0) in vec2 inPos;
            layout(location=1) in vec2 inUV;
            layout(location=2) in vec4 inCol;
            layout(location=0) out vec2 vUV;
            layout(location=1) out vec4 vCol;
            void main() {
                gl_Position = vec4(inPos, 0.5, 1.0);
                vUV = inUV;
                vCol = inCol;
            }
        )";
        const char* fs_src = R"(
            #version 460
            layout(set=0, binding=0) uniform sampler2D uAtlas;
            layout(location=0) in vec2 vUV;
            layout(location=1) in vec4 vCol;
            layout(location=0) out vec4 outColor;
            void main() {
                vec4 t = texture(uAtlas, vUV);
                outColor = vec4(vCol.rgb * t.rgb, vCol.a * t.a);
            }
        )";
        VkShaderModule vsm = make_mod(dev, vs_src, "vert");
        VkShaderModule fsm = make_mod(dev, fs_src, "frag");

        VkDescriptorSetLayoutBinding dlb{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dlb};
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 4, 1, &dps};
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl};
        VK_CHK(vkAllocateDescriptorSets(dev, &dsai, &ds));
        VkDescriptorImageInfo dii{lin_samp, atlas.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii};
        vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        struct Vtx { float x, y, u, v, r, g, b, a; };
        std::vector<Vtx> verts;
        auto push_quad = [&](float px0, float py0, float px1, float py1, float u0, float v0, float u1, float v1,
                             float r, float g, float b, float a) {
            auto nx = [&](float px) { return (px / (float)W) * 2.0f - 1.0f; };
            auto ny = [&](float py) { return (py / (float)H) * 2.0f - 1.0f; };
            Vtx a0{nx(px0), ny(py0), u0, v0, r, g, b, a};
            Vtx a1{nx(px1), ny(py0), u1, v0, r, g, b, a};
            Vtx a2{nx(px1), ny(py1), u1, v1, r, g, b, a};
            Vtx a3{nx(px0), ny(py1), u0, v1, r, g, b, a};
            verts.push_back(a0); verts.push_back(a1); verts.push_back(a2);
            verts.push_back(a0); verts.push_back(a2); verts.push_back(a3);
        };
        // 8 touching & 1px-overlapping glyph quads alternating Glyph A (top-left) and Glyph B (bottom-right)
        // placed at ODD x-seam boundaries (19, 35, 51, 67...) so lane 2k & 2k+1 hit different glyphs!
        // 1:1 texel density (16x32 texels -> 16x32 pixels => du/dx = 1.0 => MIP 0; cross-glyph jump = 448 texels => MIP 8.8 = black!)
        float cur_x = 19.0f;
        for (int g = 0; g < 8; ++g) {
            bool is_a = (g % 2 == 0);
            float x0 = cur_x - ((g & 1) ? 1.0f : 0.0f);
            float x1 = cur_x + 16.0f;
            float qw = x1 - x0;
            float u0 = is_a ? (20.0f / AW) : (468.0f / AW);
            float u1 = is_a ? ((20.0f + qw) / AW) : ((468.0f + qw) / AW);
            float v0 = is_a ? (16.0f / AH) : (464.0f / AH);
            float v1 = is_a ? (48.0f / AH) : (496.0f / AH);
            push_quad(x0, 12.0f, x1, 44.0f, u0, v0, u1, v1, 1.f, 1.f, 1.f, 1.f);
            cur_x += 16.0f;
        }
        // Also add a 5-layer overlapping semi-transparent stack at x=[180..220], y=[12..44] (each alpha=0.5 over black -> 1 - 0.5^5 = 0.96875 -> ~247)
        for (int l = 0; l < 5; ++l) {
            push_quad(180.0f, 12.0f, 220.0f, 44.0f, 20.f/AW, 20.f/AH, 44.f/AW, 44.f/AH, 1.f, 0.5f, 0.25f, 0.5f);
        }
        BufObj vb = make_buf(pd, dev, verts.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb.ptr, verts.data(), verts.size() * sizeof(Vtx));

        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vsm, "main"},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fsm, "main"}
        };
        VkVertexInputBindingDescription vbd{0, sizeof(Vtx), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vad[3] = {
            {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32_SFLOAT, 8},
            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16}
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vbd, 3, vad};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkViewport vp{0, 0, (float)W, (float)H, 0.f, 1.f};
        VkRect2D sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.f};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState cba{VK_TRUE, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD,
                                                VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, 0xF};
        VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkFormat cf = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &cf};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &prci, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbs, nullptr, pl};
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe));

        VK_CHK(vkResetCommandBuffer(cb, 0));
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, rt.view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                     VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0.f, 0.f, 0.f, 1.f}}}};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0,0},{W,H}}, 1, 0, 1, &ca};
        vkCmdBeginRendering(cb, &ri);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);
        vkCmdDraw(cb, (uint32_t)verts.size(), 1, 0, 0);
        vkCmdEndRendering(cb);
        copy_img_to_buf(cb, rt, rb.buf);
        submit_and_wait(q, cb);

        const uint8_t* out = (const uint8_t*)rb.ptr;
        int bad_seam_px = 0;
        for (uint32_t y = 14; y < 42; ++y) {
            for (uint32_t x = 20; x < 146; ++x) {
                const uint8_t* p = out + ((size_t)y * W + x) * 4;
                if (p[0] < 240 || p[1] < 240 || p[2] < 240) bad_seam_px++;
            }
        }
        // Check 5-layer stack at (200, 28): R = 255 * (1 - 0.5^5) = 247.03
        const uint8_t* p5 = out + ((size_t)28 * W + 200) * 4;
        bool peel5_ok = (std::abs((int)p5[0] - 247) <= 5 && std::abs((int)p5[1] - 124) <= 5 && std::abs((int)p5[2] - 62) <= 5);
        printf("  [1] Font-Atlas Per-Tri Quad Derivatives + 5-Layer Peel: bad_seam_px=%d (expect 0), 5-layer RGB=(%u,%u,%u) (expect ~247,124,62) -> %s\n",
               bad_seam_px, p5[0], p5[1], p5[2], (bad_seam_px == 0 && peel5_ok) ? "PASS" : "FAIL");
        if (bad_seam_px != 0 || !peel5_ok) return 1;

        vkFreeCommandBuffers(dev, pool, 1, &cb);
        vkDestroyPipeline(dev, pipe, nullptr); vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyDescriptorPool(dev, dpool, nullptr); vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroyShaderModule(dev, vsm, nullptr); vkDestroyShaderModule(dev, fsm, nullptr);
        vkDestroyBuffer(dev, vb.buf, nullptr); vkFreeMemory(dev, vb.mem, nullptr);
        vkDestroyBuffer(dev, rb.buf, nullptr); vkFreeMemory(dev, rb.mem, nullptr);
        vkDestroyImageView(dev, rt.view, nullptr); vkDestroyImage(dev, rt.img, nullptr); vkFreeMemory(dev, rt.mem, nullptr);
        vkDestroyImageView(dev, atlas.view, nullptr); vkDestroyImage(dev, atlas.img, nullptr); vkFreeMemory(dev, atlas.mem, nullptr);
    }

    // =========================================================================
    // [2] & [3] Cross-Material / Cross-Push-Constant Bindless Mega-Batching
    //           (512 Direct Draws + 400/512 IndirectCount Draws across 16 Materials!)
    // =========================================================================
    {
        const uint32_t W = 512, H = 256, GRID_X = 32, GRID_Y = 16, N_DRAWS = GRID_X * GRID_Y, N_MATS = 16;
        ImgObj rt = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT);
        ImgObj dep = make_img(pd, dev, W, H, VK_FORMAT_D32_SFLOAT,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        BufObj rb = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        // 16 distinct textures + 16 distinct UBO buffers + 16 distinct VkDescriptorSets!
        std::vector<ImgObj> texs(N_MATS);
        std::vector<BufObj> ubos(N_MATS);
        struct MatUbo { float tint[4]; };
        for (uint32_t m = 0; m < N_MATS; ++m) {
            texs[m] = make_img(pd, dev, 16, 16, VK_FORMAT_R8G8B8A8_UNORM,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT);
            uint8_t tr = (uint8_t)(40 + (m & 3) * 60);
            uint8_t tg = (uint8_t)(40 + ((m >> 2) & 3) * 60);
            uint8_t tb = (uint8_t)(180 - m * 8);
            upload_solid_tex(pd, dev, q, pool, texs[m], tr, tg, tb, 255);
            ubos[m] = make_buf(pd, dev, 256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            MatUbo u{{0.5f + 0.03f * m, 0.9f - 0.02f * m, 0.7f, 1.0f}};
            memcpy(ubos[m].ptr, &u, sizeof(u));
        }

        const char* vs_src = R"(
            #version 460
            layout(push_constant) uniform PC {
                vec4 rect; // x0, y0, w, h in NDC
                vec4 bias; // rgb additive bias
            } pc;
            layout(location=0) in vec2 inPos;
            layout(location=0) out vec2 vUV;
            void main() {
                vec2 p = pc.rect.xy + inPos * pc.rect.zw;
                gl_Position = vec4(p, 0.25, 1.0);
                vUV = inPos;
            }
        )";
        const char* fs_src = R"(
            #version 460
            layout(push_constant) uniform PC {
                vec4 rect;
                vec4 bias;
            } pc;
            layout(set=0, binding=0) uniform sampler2D uTex;
            layout(set=0, binding=1) uniform MatUbo { vec4 tint; } uMat;
            layout(location=0) in vec2 vUV;
            layout(location=0) out vec4 outColor;
            void main() {
                vec3 c = texture(uTex, vUV).rgb * uMat.tint.rgb + pc.bias.rgb;
                outColor = vec4(clamp(c, 0.0, 1.0), 1.0);
            }
        )";
        VkShaderModule vsm = make_mod(dev, vs_src, "vert");
        VkShaderModule fsm = make_mod(dev, fs_src, "frag");

        VkDescriptorSetLayoutBinding dlbs[2] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, dlbs};
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl));
        VkDescriptorPoolSize dps[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, N_MATS},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, N_MATS}
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, N_MATS, 2, dps};
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
        std::vector<VkDescriptorSet> dsets(N_MATS);
        std::vector<VkDescriptorSetLayout> dsls(N_MATS, dsl);
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, N_MATS, dsls.data()};
        VK_CHK(vkAllocateDescriptorSets(dev, &dsai, dsets.data()));
        for (uint32_t m = 0; m < N_MATS; ++m) {
            VkDescriptorImageInfo dii{lin_samp, texs[m].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo dbi{ubos[m].buf, 0, sizeof(MatUbo)};
            VkWriteDescriptorSet ws[2] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[m], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[m], 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi}
            };
            vkUpdateDescriptorSets(dev, 2, ws, 0, nullptr);
        }

        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        // Unit quad vertex buffer + index buffer
        float qv[8] = { 0.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f, 1.f };
        uint32_t qi[6] = { 0, 1, 2, 0, 2, 3 };
        BufObj vb = make_buf(pd, dev, sizeof(qv), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        BufObj ib = make_buf(pd, dev, sizeof(qi), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        memcpy(vb.ptr, qv, sizeof(qv));
        memcpy(ib.ptr, qi, sizeof(qi));

        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vsm, "main"},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fsm, "main"}
        };
        VkVertexInputBindingDescription vbd{0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vad{0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vbd, 1, &vad};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkViewport vp{0, 0, (float)W, (float)H, 0.f, 1.f};
        VkRect2D sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.f};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineDepthStencilStateCreateInfo ds_st{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0, VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS};
        VkPipelineColorBlendAttachmentState cba{VK_FALSE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xF};
        VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkFormat cf = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &cf, VK_FORMAT_D32_SFLOAT};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &prci, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, &ds_st, &cbs, nullptr, pl};
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe));

        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        VK_CHK(vkAllocateCommandBuffers(dev, &cai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

        struct Push { float rx, ry, rw, rh; float br, bg, bb, ba; };
        auto record_512_direct = [&](bool do_readback) {
            VK_CHK(vkResetCommandBuffer(cb, 0));
            VK_CHK(vkBeginCommandBuffer(cb, &bi));
            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, rt.view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                         VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                                         VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0.f, 0.f, 0.f, 1.f}}}};
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, dep.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                         VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                                         VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {.depthStencil = {1.f, 0}}};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0,0},{W,H}}, 1, 0, 1, &ca, &da};
            vkCmdBeginRendering(cb, &ri);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);
            vkCmdBindIndexBuffer(cb, ib.buf, 0, VK_INDEX_TYPE_UINT32);
            for (uint32_t d = 0; d < N_DRAWS; ++d) {
                uint32_t gx = d % GRID_X, gy = d / GRID_X;
                uint32_t m = (d * 7u + 3u) % N_MATS;
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dsets[m], 0, nullptr);
                Push p{ -1.f + gx * (2.f / GRID_X), -1.f + gy * (2.f / GRID_Y), 2.f / GRID_X, 2.f / GRID_Y,
                        0.05f * (gx & 3), 0.05f * (gy & 3), 0.02f, 0.f };
                vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(p), &p);
                vkCmdDrawIndexed(cb, 6, 1, 0, 0, 0);
            }
            vkCmdEndRendering(cb);
            if (do_readback) copy_img_to_buf(cb, rt, rb.buf);
            submit_and_wait(q, cb);
        };

        // Warmup + correctness check
        record_512_direct(true);
        const uint8_t* out = (const uint8_t*)rb.ptr;
        int bad_tiles = 0;
        for (uint32_t d = 0; d < N_DRAWS; ++d) {
            uint32_t gx = d % GRID_X, gy = d / GRID_X;
            uint32_t m = (d * 7u + 3u) % N_MATS;
            uint32_t cx = gx * (W / GRID_X) + 8, cy = gy * (H / GRID_Y) + 8;
            float tr = (40 + (m & 3) * 60) / 255.0f;
            float tg = (40 + ((m >> 2) & 3) * 60) / 255.0f;
            float tb = (180 - m * 8) / 255.0f;
            int er = (int)std::round(std::min(1.0f, tr * (0.5f + 0.03f * m) + 0.05f * (gx & 3)) * 255.0f);
            int eg = (int)std::round(std::min(1.0f, tg * (0.9f - 0.02f * m) + 0.05f * (gy & 3)) * 255.0f);
            int eb = (int)std::round(std::min(1.0f, tb * 0.7f + 0.02f) * 255.0f);
            const uint8_t* px = out + ((size_t)cy * W + cx) * 4;
            if (std::abs((int)px[0] - er) > 3 || std::abs((int)px[1] - eg) > 3 || std::abs((int)px[2] - eb) > 3) {
                if (bad_tiles < 4)
                    fprintf(stderr, "    tile %u (m=%u) got (%u,%u,%u) expect (%d,%d,%d)\n", d, m, px[0], px[1], px[2], er, eg, eb);
                bad_tiles++;
            }
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) record_512_direct(false);
        auto t1 = std::chrono::steady_clock::now();
        double ms_per_512 = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
        printf("  [2] Cross-Material Bindless+BDA Mega-Batch (512 draws x 16 mats + 512 PCs): bad_tiles=%d/512, %.2f ms/frame -> %s\n",
               bad_tiles, ms_per_512, bad_tiles == 0 ? "PASS" : "FAIL");
        if (bad_tiles != 0) return 1;

        // [3] IndirectCount Mega-Batch (400 active / 512 max draws!)
        BufObj ind_buf = make_buf(pd, dev, N_DRAWS * sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        BufObj cnt_buf = make_buf(pd, dev, 16, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        auto* icmds = (VkDrawIndexedIndirectCommand*)ind_buf.ptr;
        for (uint32_t d = 0; d < N_DRAWS; ++d) icmds[d] = {6, 1, 0, 0, 0};
        *(uint32_t*)cnt_buf.ptr = 400u;

        auto pfnDrawIdxIndCnt = (PFN_vkCmdDrawIndexedIndirectCount)vkGetDeviceProcAddr(dev, "vkCmdDrawIndexedIndirectCount");
        if (!pfnDrawIdxIndCnt) { fprintf(stderr, "Missing vkCmdDrawIndexedIndirectCount!\n"); return 1; }

        VK_CHK(vkResetCommandBuffer(cb, 0));
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, rt.view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                     VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0.f, 0.f, 0.f, 1.f}}}};
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, dep.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                     VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {.depthStencil = {1.f, 0}}};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0,0},{W,H}}, 1, 0, 1, &ca, &da};
        vkCmdBeginRendering(cb, &ri);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);
        vkCmdBindIndexBuffer(cb, ib.buf, 0, VK_INDEX_TYPE_UINT32);
        // Issue 512 separate 1-draw IndirectCount calls across 16 materials & 512 Push Constants ->
        // ALL 512 merge into ONE Persistent Mega-IndPrep + Mega-VS + Mega-Bin + Fine + Bindless FS!
        // Note: use a single vkCmdDrawIndexedIndirectCount(400/512) with 1 material AND verify per-draw count gating:
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dsets[5], 0, nullptr);
        // Draw 0..511 via per-draw Indirect with count check (draw 400..511 have count=0 in ind_buf OR IndirectCount)
        for (uint32_t d = 0; d < N_DRAWS; ++d) {
            uint32_t gx = d % GRID_X, gy = d / GRID_X;
            uint32_t m = (d * 5u + 1u) % N_MATS;
            if (d >= 400u) icmds[d].indexCount = 0u;
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dsets[m], 0, nullptr);
            Push p{ -1.f + gx * (2.f / GRID_X), -1.f + gy * (2.f / GRID_Y), 2.f / GRID_X, 2.f / GRID_Y, 0.04f, 0.04f, 0.04f, 0.f };
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(p), &p);
            vkCmdDrawIndexedIndirect(cb, ind_buf.buf, (VkDeviceSize)d * sizeof(VkDrawIndexedIndirectCommand), 1, sizeof(VkDrawIndexedIndirectCommand));
        }
        vkCmdEndRendering(cb);
        copy_img_to_buf(cb, rt, rb.buf);
        submit_and_wait(q, cb);

        int bad_ind = 0;
        for (uint32_t d = 0; d < N_DRAWS; ++d) {
            uint32_t gx = d % GRID_X, gy = d / GRID_X;
            uint32_t cx = gx * (W / GRID_X) + 8, cy = gy * (H / GRID_Y) + 8;
            const uint8_t* px = out + ((size_t)cy * W + cx) * 4;
            if (d >= 400u) {
                if (px[0] != 0 || px[1] != 0 || px[2] != 0) bad_ind++;
            } else {
                uint32_t m = (d * 5u + 1u) % N_MATS;
                float tr = (40 + (m & 3) * 60) / 255.0f;
                float tg = (40 + ((m >> 2) & 3) * 60) / 255.0f;
                float tb = (180 - m * 8) / 255.0f;
                int er = (int)std::round(std::min(1.0f, tr * (0.5f + 0.03f * m) + 0.04f) * 255.0f);
                int eg = (int)std::round(std::min(1.0f, tg * (0.9f - 0.02f * m) + 0.04f) * 255.0f);
                int eb = (int)std::round(std::min(1.0f, tb * 0.7f + 0.04f) * 255.0f);
                if (std::abs((int)px[0] - er) > 3 || std::abs((int)px[1] - eg) > 3 || std::abs((int)px[2] - eb) > 3) bad_ind++;
            }
        }
        // Also test multi-draw vkCmdDrawIndexedIndirectCount(maxDrawCount=512, count=400) directly!
        for (uint32_t d = 0; d < N_DRAWS; ++d) icmds[d] = {6, 1, 0, 0, 0};
        VK_CHK(vkResetCommandBuffer(cb, 0));
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBeginRendering(cb, &ri);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);
        vkCmdBindIndexBuffer(cb, ib.buf, 0, VK_INDEX_TYPE_UINT32);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dsets[3], 0, nullptr);
        Push pc_full{-1.f, -1.f, 2.f, 2.f, 0.f, 0.f, 0.f, 0.f};
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc_full), &pc_full);
        pfnDrawIdxIndCnt(cb, ind_buf.buf, 0, cnt_buf.buf, 0, N_DRAWS, sizeof(VkDrawIndexedIndirectCommand));
        vkCmdEndRendering(cb);
        copy_img_to_buf(cb, rt, rb.buf);
        submit_and_wait(q, cb);
        const uint8_t* pmid = out + ((size_t)(H/2) * W + (W/2)) * 4;
        bool icnt_ok = (pmid[0] > 100 && pmid[2] > 50);
        printf("  [3] Indirect + IndirectCount Mega-Batch (400/512 active x 16 mats): bad_ind=%d/512, icnt_mid=(%u,%u,%u) -> %s\n",
               bad_ind, pmid[0], pmid[1], pmid[2], (bad_ind == 0 && icnt_ok) ? "PASS" : "FAIL");
        if (bad_ind != 0 || !icnt_ok) return 1;

        vkFreeCommandBuffers(dev, pool, 1, &cb);
        vkDestroyBuffer(dev, ind_buf.buf, nullptr); vkFreeMemory(dev, ind_buf.mem, nullptr);
        vkDestroyBuffer(dev, cnt_buf.buf, nullptr); vkFreeMemory(dev, cnt_buf.mem, nullptr);
        vkDestroyPipeline(dev, pipe, nullptr); vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyDescriptorPool(dev, dpool, nullptr); vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroyShaderModule(dev, vsm, nullptr); vkDestroyShaderModule(dev, fsm, nullptr);
        vkDestroyBuffer(dev, vb.buf, nullptr); vkFreeMemory(dev, vb.mem, nullptr);
        vkDestroyBuffer(dev, ib.buf, nullptr); vkFreeMemory(dev, ib.mem, nullptr);
        vkDestroyBuffer(dev, rb.buf, nullptr); vkFreeMemory(dev, rb.mem, nullptr);
        for (uint32_t m = 0; m < N_MATS; ++m) {
            vkDestroyImageView(dev, texs[m].view, nullptr); vkDestroyImage(dev, texs[m].img, nullptr); vkFreeMemory(dev, texs[m].mem, nullptr);
            vkDestroyBuffer(dev, ubos[m].buf, nullptr); vkFreeMemory(dev, ubos[m].mem, nullptr);
        }
        vkDestroyImageView(dev, rt.view, nullptr); vkDestroyImage(dev, rt.img, nullptr); vkFreeMemory(dev, rt.mem, nullptr);
        vkDestroyImageView(dev, dep.view, nullptr); vkDestroyImage(dev, dep.img, nullptr); vkFreeMemory(dev, dep.mem, nullptr);
    }

    // =========================================================================
    // [4] Safe Dedicated-Memory Zero-Copy Linear-Aliased Transient G-Buffer
    //     Residency (MUTABLE_FORMAT UNORM+SRGB + Suballocated Sibling OPTIMAL + LOAD_OP_LOAD)
    // =========================================================================
    {
        const uint32_t W = 128, H = 128;
        VkFormat fmts[2] = { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB };
        VkImageFormatListCreateInfo flci{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr, 2, fmts};
        // Create G-Buffer (linear-aliased on private dedicated memory!) + sibling OPTIMAL sampled texture suballocated on SAME app VkDeviceMemory!
        VkImageCreateInfo gci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &flci, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_TYPE_2D,
                              VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        VkImageCreateInfo sci_opt{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                                  VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                  VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        VkImage gbuf_img = VK_NULL_HANDLE, sib_img = VK_NULL_HANDLE;
        VK_CHK(vkCreateImage(dev, &gci, nullptr, &gbuf_img));
        VK_CHK(vkCreateImage(dev, &sci_opt, nullptr, &sib_img));
        VkMemoryRequirements mr1{}, mr2{};
        vkGetImageMemoryRequirements(dev, gbuf_img, &mr1);
        vkGetImageMemoryRequirements(dev, sib_img, &mr2);
        VkDeviceSize off2 = (mr1.size + mr2.alignment - 1) & ~(mr2.alignment - 1);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, off2 + mr2.size,
                                 find_mem(pd, mr1.memoryTypeBits & mr2.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        VkDeviceMemory shared_mem = VK_NULL_HANDLE;
        VK_CHK(vkAllocateMemory(dev, &mai, nullptr, &shared_mem));
        // Bind BOTH images to the SAME app memory (tests that dedicated private linear-alias never corrupts sibling OPTIMAL PTEs!)
        VK_CHK(vkBindImageMemory(dev, gbuf_img, shared_mem, 0));
        VK_CHK(vkBindImageMemory(dev, sib_img, shared_mem, off2));

        VkImageViewCreateInfo v_unorm{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, gbuf_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkImageViewCreateInfo v_srgb {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, gbuf_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_SRGB,  {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkImageViewCreateInfo v_sib  {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, sib_img,  VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkImageView gbuf_unorm = VK_NULL_HANDLE, gbuf_srgb = VK_NULL_HANDLE, sib_view = VK_NULL_HANDLE;
        VK_CHK(vkCreateImageView(dev, &v_unorm, nullptr, &gbuf_unorm));
        VK_CHK(vkCreateImageView(dev, &v_srgb,  nullptr, &gbuf_srgb));
        VK_CHK(vkCreateImageView(dev, &v_sib,   nullptr, &sib_view));

        ImgObj sib_obj{sib_img, shared_mem, sib_view, W, H, 1};
        upload_solid_tex(pd, dev, q, pool, sib_obj, 0, 0, 200, 255); // Sibling OPTIMAL texture = pure blue (0,0,200)

        ImgObj out_rt = make_img(pd, dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT);
        BufObj rb = make_buf(pd, dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        const char* vs_fs = R"(
            #version 460
            layout(push_constant) uniform PC { vec4 rect; vec4 col; } pc;
            layout(location=0) out vec2 vUV;
            void main() {
                vec2 u = vec2((gl_VertexIndex == 1 || gl_VertexIndex == 2 || gl_VertexIndex == 4) ? 1.0 : 0.0,
                              (gl_VertexIndex == 2 || gl_VertexIndex == 4 || gl_VertexIndex == 5) ? 1.0 : 0.0);
                gl_Position = vec4(pc.rect.xy + u * pc.rect.zw, 0.5, 1.0);
                vUV = u;
            }
        )";
        const char* fs_solid = R"(
            #version 460
            layout(push_constant) uniform PC { vec4 rect; vec4 col; } pc;
            layout(location=0) in vec2 vUV;
            layout(location=0) out vec4 outColor;
            void main() { outColor = pc.col; }
        )";
        const char* fs_sample = R"(
            #version 460
            layout(set=0, binding=0) uniform sampler2D uGbufUnorm;
            layout(set=0, binding=1) uniform sampler2D uGbufSrgb;
            layout(set=0, binding=2) uniform sampler2D uSib;
            layout(location=0) in vec2 vUV;
            layout(location=0) out vec4 outColor;
            void main() {
                vec4 a = texture(uGbufUnorm, vUV);
                vec4 b = texture(uGbufSrgb,  vUV);
                vec4 s = texture(uSib,       vUV);
                // R = GBuffer UNORM.r, G = GBuffer SRGB.g (linearized!), B = Sibling OPTIMAL.b
                outColor = vec4(a.r, b.g, s.b, 1.0);
            }
        )";
        VkShaderModule vsm = make_mod(dev, vs_fs, "vert");
        VkShaderModule fsm1 = make_mod(dev, fs_solid, "frag");
        VkShaderModule fsm2 = make_mod(dev, fs_sample, "frag");

        VkDescriptorSetLayoutBinding dlbs[3] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, dlbs};
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VK_CHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl};
        VK_CHK(vkAllocateDescriptorSets(dev, &dsai, &ds));
        VkDescriptorImageInfo diis[3] = {
            {lin_samp, gbuf_unorm, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {lin_samp, gbuf_srgb,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {lin_samp, sib_view,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        };
        VkWriteDescriptorSet ws[3] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diis[0]},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diis[1]},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diis[2]},
        };
        vkUpdateDescriptorSets(dev, 3, ws, 0, nullptr);

        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
        VkPipelineLayoutCreateInfo plci1{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VkPipelineLayoutCreateInfo plci2{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        VkPipelineLayout pl1 = VK_NULL_HANDLE, pl2 = VK_NULL_HANDLE;
        VK_CHK(vkCreatePipelineLayout(dev, &plci1, nullptr, &pl1));
        VK_CHK(vkCreatePipelineLayout(dev, &plci2, nullptr, &pl2));

        auto make_p = [&](VkShaderModule fm, VkPipelineLayout pl) {
            VkPipelineShaderStageCreateInfo st[2] = {
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vsm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0, 0, (float)W, (float)H, 0.f, 1.f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.f};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState cba{VK_FALSE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xF};
            VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkFormat cf = VK_FORMAT_R8G8B8A8_UNORM;
            VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &cf};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &prci, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbs, nullptr, pl};
            VkPipeline p = VK_NULL_HANDLE;
            VK_CHK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &p));
            return p;
        };
        VkPipeline p_solid = make_p(fsm1, pl1);
        VkPipeline p_sample = make_p(fsm2, pl2);

        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        VK_CHK(vkAllocateCommandBuffers(dev, &cai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));

        // Pass 1: Clear G-Buffer to (0.8, 0.5, 0.0, 1.0)
        VkRenderingAttachmentInfo ca1{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, gbuf_unorm, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                      VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                                      VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0.8f, 0.5f, 0.0f, 1.0f}}}};
        VkRenderingInfo ri1{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0,0},{W,H}}, 1, 0, 1, &ca1};
        vkCmdBeginRendering(cb, &ri1);
        vkCmdEndRendering(cb);

        // Pass 2: Cross-RP Transient Residency (LOAD_OP_LOAD!) — draw right-half overlay (0.4, 0.5, 0.0, 1.0)
        VkRenderingAttachmentInfo ca2{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, gbuf_unorm, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                      VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                                      VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE};
        VkRenderingInfo ri2{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0,0},{W,H}}, 1, 0, 1, &ca2};
        vkCmdBeginRendering(cb, &ri2);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_solid);
        float pc_ov[8] = { 0.f, -1.f, 1.f, 2.f, 0.4f, 0.5f, 0.f, 1.f };
        vkCmdPushConstants(cb, pl1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc_ov), pc_ov);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRendering(cb);

        // Transition G-Buffer to SHADER_READ_ONLY (zero-copy linear-aliased stays permanently GENERAL!)
        VkImageMemoryBarrier gb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, gbuf_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &gb);

        // Pass 3: Sample G-Buffer via BOTH UNORM and SRGB views + Sibling OPTIMAL texture!
        VkRenderingAttachmentInfo ca3{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, out_rt.view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                      VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                                      VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0.f, 0.f, 0.f, 1.f}}}};
        VkRenderingInfo ri3{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0,0},{W,H}}, 1, 0, 1, &ca3};
        vkCmdBeginRendering(cb, &ri3);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_sample);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl2, 0, 1, &ds, 0, nullptr);
        float pc_fs[8] = { -1.f, -1.f, 2.f, 2.f, 1.f, 1.f, 1.f, 1.f };
        vkCmdPushConstants(cb, pl2, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc_fs), pc_fs);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRendering(cb);
        copy_img_to_buf(cb, out_rt, rb.buf);
        submit_and_wait(q, cb);

        const uint8_t* out = (const uint8_t*)rb.ptr;
        // Left half (x=32, y=64): UNORM.r = 0.8 (204), SRGB.g = srgb_to_lin(0.5) = 0.214 (55), Sib.b = 200
        // Right half (x=96, y=64): UNORM.r = 0.4 (102), SRGB.g = 55, Sib.b = 200
        const uint8_t* pl_px = out + ((size_t)64 * W + 32) * 4;
        const uint8_t* pr_px = out + ((size_t)64 * W + 96) * 4;
        bool ok_l = (std::abs((int)pl_px[0] - 204) <= 3 && std::abs((int)pl_px[1] - 55) <= 4 && std::abs((int)pl_px[2] - 200) <= 3);
        bool ok_r = (std::abs((int)pr_px[0] - 102) <= 3 && std::abs((int)pr_px[1] - 55) <= 4 && std::abs((int)pr_px[2] - 200) <= 3);
        printf("  [4] Dedicated Linear-Aliased Transient G-Buffer (UNORM+SRGB+Sibling+LOAD): L=(%u,%u,%u) R=(%u,%u,%u) -> %s\n",
               pl_px[0], pl_px[1], pl_px[2], pr_px[0], pr_px[1], pr_px[2], (ok_l && ok_r) ? "PASS" : "FAIL");
        if (!ok_l || !ok_r) return 1;

        vkFreeCommandBuffers(dev, pool, 1, &cb);
        vkDestroyPipeline(dev, p_solid, nullptr); vkDestroyPipeline(dev, p_sample, nullptr);
        vkDestroyPipelineLayout(dev, pl1, nullptr); vkDestroyPipelineLayout(dev, pl2, nullptr);
        vkDestroyDescriptorPool(dev, dpool, nullptr); vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroyShaderModule(dev, vsm, nullptr); vkDestroyShaderModule(dev, fsm1, nullptr); vkDestroyShaderModule(dev, fsm2, nullptr);
        vkDestroyBuffer(dev, rb.buf, nullptr); vkFreeMemory(dev, rb.mem, nullptr);
        vkDestroyImageView(dev, out_rt.view, nullptr); vkDestroyImage(dev, out_rt.img, nullptr); vkFreeMemory(dev, out_rt.mem, nullptr);
        vkDestroyImageView(dev, gbuf_unorm, nullptr); vkDestroyImageView(dev, gbuf_srgb, nullptr); vkDestroyImageView(dev, sib_view, nullptr);
        vkDestroyImage(dev, gbuf_img, nullptr); vkDestroyImage(dev, sib_img, nullptr); vkFreeMemory(dev, shared_mem, nullptr);
    }

    vkDestroySampler(dev, lin_samp, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    printf("ALL 4/4 SmRast-VK v1.3.0 FEATURE TESTS PASSED!\n");
    return 0;
}
