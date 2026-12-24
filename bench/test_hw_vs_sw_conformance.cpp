// Section 5.4 Synthetic Non-Empty HW vs SW Conformance Harness.
// Renders an asymmetric corner calibration scene (2 non-overlapping + overlapping depth-tested
// triangles with linear depth ramp and 2 distinct textures) through BOTH a hardware Vulkan ICD
// and the SmRast compute software rasterizer ICD (libvulkan_smrast.so), extracts FrozenFrames
// (RGBA8 beauty, D32_SFLOAT depth, DrawID, AssetID, GroupID) via the unified RenderFrameDriver
// contract, and enforces ALL Section 5.4 conformance thresholds:
//   - RGB PSNR >= 50 dB, P99 <= 1, max <= 2
//   - D32_SFLOAT <= 2 ULP
//   - DrawID / AssetID / GroupID 100% bit-exact parity with non-empty foreground

#include "smrast/replay/frame_driver.h"
#include "smrast/replay/vk_device_ctx.h"
#include "smrast_spirv_ir.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <cerrno>
#include <cmath>
#include <string>
#include <unistd.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#include <vector>

namespace {

constexpr uint32_t kW = 128u;
constexpr uint32_t kH = 96u;

static const std::string& conf_tmp_dir() {
    static std::string dir = []() {
        char tmpl[] = "/tmp/smrast_conf_XXXXXX";
        char* r = mkdtemp(tmpl);
        return r ? std::string(r) : std::string("/tmp");
    }();
    return dir;
}

static bool compile_glsl(const std::string& glsl, const char* stage, std::vector<uint32_t>& out) {
    out.clear();
    static uint64_t seq = 0;
    const uint64_t id = ++seq;
    const std::string src_path = conf_tmp_dir() + "/c_" + std::to_string(id) + "." + stage;
    const std::string spv_path = conf_tmp_dir() + "/c_" + std::to_string(id) + "." + stage + ".spv";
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

// Asymmetric corner-calibrated 2-draw scene (catches Y-flip, X-flip, half-texel, depth-order, and AssetID bugs!)
static const char* kVsGlsl = R"(#version 450
layout(push_constant) uniform PC { uint draw_idx; } pc;
layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec3 v_col;
void main() {
    // Draw 0: top-left asymmetric triangle (z ramp 0.25..0.65)
    // Draw 1: bottom-right overlapping asymmetric triangle (z ramp 0.40..0.80)
    vec3 pos0[3] = vec3[](vec3(-0.9, -0.85, 0.25), vec3(0.45, -0.75, 0.45), vec3(-0.75, 0.70, 0.65));
    vec3 pos1[3] = vec3[](vec3(-0.35, -0.25, 0.40), vec3(0.92, -0.15, 0.55), vec3(0.30, 0.90, 0.80));
    vec2 uvs[3]  = vec2[](vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0));
    vec3 cols0[3] = vec3[](vec3(0.9, 0.2, 0.1), vec3(0.2, 0.85, 0.2), vec3(0.15, 0.3, 0.95));
    vec3 cols1[3] = vec3[](vec3(0.95, 0.8, 0.1), vec3(0.1, 0.9, 0.85), vec3(0.85, 0.2, 0.9));
    vec3 p = (pc.draw_idx == 0u) ? pos0[gl_VertexIndex] : pos1[gl_VertexIndex];
    gl_Position = vec4(p, 1.0);
    v_uv = uvs[gl_VertexIndex];
    v_col = (pc.draw_idx == 0u) ? cols0[gl_VertexIndex] : cols1[gl_VertexIndex];
}
)";

static const char* kFsGlsl = R"(#version 450
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec3 v_col;
layout(set = 0, binding = 0) uniform sampler2D tex0;
layout(location = 0) out vec4 o_color;
void main() {
    vec4 t = texture(tex0, v_uv);
    o_color = vec4(clamp(0.5 * v_col + 0.5 * t.rgb, 0.0, 1.0), 1.0);
}
)";

static bool render_scene_on_icd(const std::string& icd_path,
                                const std::string& backend_kind,
                                uint32_t gpu_index,
                                const std::vector<uint32_t>& vs_spv,
                                const std::vector<uint32_t>& fs_spv,
                                smrast::replay::FrozenFrame& out) {
    smrast::replay::VkDeviceCtx ctx{};
    if (!ctx.init_device(icd_path, gpu_index, "")) {
        std::fprintf(stderr, "FATAL: init_device(%s, gpu=%u) failed\n", icd_path.c_str(), gpu_index);
        return false;
    }

    auto create_buf = [&](VkDeviceSize sz, VkBufferUsageFlags usage, VkBuffer& b, VkDeviceMemory& m, void** map_ptr) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS) return false;
        if (ctx.BindBufferMemory(ctx.dev, b, m, 0) != VK_SUCCESS) return false;
        if (map_ptr && ctx.MapMemory(ctx.dev, m, 0, sz, 0, map_ptr) != VK_SUCCESS) return false;
        return true;
    };
    auto create_img = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags asp,
                          VkImage& im, VkDeviceMemory& m, VkImageView& iv) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D; ici.format = fmt; ici.extent = {w, h, 1};
        ici.mipLevels = 1; ici.arrayLayers = 1; ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL; ici.usage = usage;
        if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS) return false;
        if (ctx.BindImageMemory(ctx.dev, im, m, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = im; vci.viewType = VK_IMAGE_VIEW_TYPE_2D; vci.format = fmt;
        vci.subresourceRange = {asp, 0, 1, 0, 1};
        return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
    };

    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = ctx.qf_idx;
    if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) return false;
    auto run_cb = [&](auto&& fn) -> bool {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ctx.BeginCommandBuffer(cb, &bi);
        fn(cb);
        ctx.EndCommandBuffer(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VkResult r = ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE);
        if (r != VK_SUCCESS) return false;
        return ctx.QueueWaitIdle(ctx.q) == VK_SUCCESS;
    };

    // Upload 2 solid distinct 16x16 textures (draw 0 -> tex0, draw 1 -> tex1)
    VkImage tex_im[2]{}; VkDeviceMemory tex_mem[2]{}; VkImageView tex_iv[2]{};
    const uint8_t tex_rgb[2][4] = {{200, 60, 40, 255}, {40, 180, 220, 255}};
    for (int t = 0; t < 2; ++t) {
        if (!create_img(16, 16, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT, tex_im[t], tex_mem[t], tex_iv[t])) return false;
        VkBuffer stg = VK_NULL_HANDLE; VkDeviceMemory sm = VK_NULL_HANDLE; void* sp = nullptr;
        if (!create_buf(16 * 16 * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stg, sm, &sp)) return false;
        for (int i = 0; i < 16 * 16; ++i) std::memcpy(reinterpret_cast<uint8_t*>(sp) + i * 4, tex_rgb[t], 4);
        bool ok = run_cb([&](VkCommandBuffer cb) {
            VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b0.image = tex_im[t]; b0.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            b0.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b0);
            VkBufferImageCopy r{}; r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; r.imageExtent = {16, 16, 1};
            ctx.CmdCopyBufferToImage(cb, stg, tex_im[t], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
            VkImageMemoryBarrier b1 = b0;
            b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
        });
        ctx.DestroyBuffer(ctx.dev, stg, nullptr); ctx.FreeMemory(ctx.dev, sm, nullptr);
        if (!ok) return false;
    }

    VkSampler samp = VK_NULL_HANDLE;
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
    if (ctx.CreateSampler(ctx.dev, &sci, nullptr, &samp) != VK_SUCCESS) return false;

    // Color (loc 0), Asset MRT (loc 1, RGBA32UI), DrawID MRT (loc 2, RGBA8), Depth (D32_SFLOAT)
    VkImage col_im{}, asset_im{}, draw_im{}, dep_im{};
    VkDeviceMemory col_m{}, asset_m{}, draw_m{}, dep_m{};
    VkImageView col_iv{}, asset_iv{}, draw_iv{}, dep_iv{};
    if (!create_img(kW, kH, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, col_im, col_m, col_iv)) return false;
    if (!create_img(kW, kH, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, asset_im, asset_m, asset_iv)) return false;
    if (!create_img(kW, kH, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, draw_im, draw_m, draw_iv)) return false;
    if (!create_img(kW, kH, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, dep_im, dep_m, dep_iv)) return false;

    VkAttachmentDescription atts[4]{};
    const VkFormat fmts[4] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT};
    for (int i = 0; i < 4; ++i) {
        atts[i].format = fmts[i]; atts[i].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[i].finalLayout = (i < 3) ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    }
    VkAttachmentReference crefs[3] = {{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, {2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
    VkAttachmentReference dref{3, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sd{}; sd.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sd.colorAttachmentCount = 3; sd.pColorAttachments = crefs; sd.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 4; rpci.pAttachments = atts; rpci.subpassCount = 1; rpci.pSubpasses = &sd;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) return false;

    VkImageView fb_ivs[4] = {col_iv, asset_iv, draw_iv, dep_iv};
    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fbci.renderPass = rp; fbci.attachmentCount = 4; fbci.pAttachments = fb_ivs; fbci.width = kW; fbci.height = kH; fbci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding dslb{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 1; dslci.pBindings = &dslb;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 4};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) return false;

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 2; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) return false;
    VkDescriptorSetLayout dsls[2] = {dsl, dsl};
    VkDescriptorSet dsets[2]{};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 2; dsai.pSetLayouts = dsls;
    if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, dsets) != VK_SUCCESS) return false;
    for (int t = 0; t < 2; ++t) {
        VkDescriptorImageInfo dii{samp, tex_iv[t], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wds.dstSet = dsets[t]; wds.dstBinding = 0; wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; wds.pImageInfo = &dii;
        ctx.UpdateDescriptorSets(ctx.dev, 1, &wds, 0, nullptr);
    }

    VkShaderModule vs_m = VK_NULL_HANDLE, fs_m = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = vs_spv.size() * 4; smci.pCode = vs_spv.data();
    if (ctx.CreateShaderModule(ctx.dev, &smci, nullptr, &vs_m) != VK_SUCCESS) return false;
    smci.codeSize = fs_spv.size() * 4; smci.pCode = fs_spv.data();
    if (ctx.CreateShaderModule(ctx.dev, &smci, nullptr, &fs_m) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stg[2]{};
    stg[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs_m, "main", nullptr};
    stg[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs_m, "main", nullptr};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, (float)kW, (float)kH, 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {kW, kH}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sc;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState cbas[3]{};
    cbas[0].colorWriteMask = 0xFu;
    cbas[1].colorWriteMask = 0xFu;
    cbas[2].blendEnable = VK_TRUE;
    cbas[2].srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
    cbas[2].dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    cbas[2].colorBlendOp = VK_BLEND_OP_ADD;
    cbas[2].srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
    cbas[2].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    cbas[2].alphaBlendOp = VK_BLEND_OP_ADD;
    cbas[2].colorWriteMask = 0xFu;
    VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbci.attachmentCount = 3; cbci.pAttachments = cbas;
    VkDynamicState dyn_st = VK_DYNAMIC_STATE_BLEND_CONSTANTS;
    VkPipelineDynamicStateCreateInfo dsci{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dsci.dynamicStateCount = 1; dsci.pDynamicStates = &dyn_st;
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2; gpci.pStages = stg; gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cbci; gpci.pDynamicState = &dsci;
    gpci.layout = pl; gpci.renderPass = rp;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) return false;

    bool ok = run_cb([&](VkCommandBuffer cb) {
        VkClearValue clr[4]{};
        clr[0].color = {{0.05f, 0.08f, 0.12f, 1.0f}};
        clr[3].depthStencil = {1.0f, 0u};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fb; rpbi.renderArea = {{0, 0}, {kW, kH}};
        rpbi.clearValueCount = 4; rpbi.pClearValues = clr;
        ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        for (uint32_t d = 0; d < 2u; ++d) {
            uint32_t draw_id = d + 1u;
            float bc[4] = {(float)(draw_id & 0xFFu) / 255.0f, (float)((draw_id >> 8u) & 0xFFu) / 255.0f,
                           (float)((draw_id >> 16u) & 0xFFu) / 255.0f, 1.0f};
            ctx.CmdSetBlendConstants(cb, bc);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dsets[d], 0, nullptr);
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &d);
            ctx.CmdDraw(cb, 3, 1, 0, 0);
        }
        ctx.CmdEndRenderPass(cb);
    });
    if (!ok) return false;

    auto readback = [&](VkImage im, VkImageAspectFlags asp, VkImageLayout old_lay, size_t bpp, std::vector<uint8_t>& dst) -> bool {
        VkBuffer rb = VK_NULL_HANDLE; VkDeviceMemory rbm = VK_NULL_HANDLE; void* rbp = nullptr;
        const size_t sz = (size_t)kW * kH * bpp;
        if (!create_buf(sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rb, rbm, &rbp)) return false;
        bool rok = run_cb([&](VkCommandBuffer cb) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.oldLayout = old_lay; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.image = im; b.subresourceRange = {asp, 0, 1, 0, 1};
            b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            VkBufferImageCopy r{}; r.imageSubresource = {asp, 0, 0, 1}; r.imageExtent = {kW, kH, 1};
            ctx.CmdCopyImageToBuffer(cb, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &r);
        });
        if (rok) { dst.resize(sz); std::memcpy(dst.data(), rbp, sz); }
        ctx.DestroyBuffer(ctx.dev, rb, nullptr); ctx.FreeMemory(ctx.dev, rbm, nullptr);
        return rok;
    };

    std::vector<uint8_t> dep_b, draw_b, asset_b;
    if (!readback(col_im, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 4u, out.rgb_rgba8)) return false;
    if (!readback(dep_im, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 4u, dep_b)) return false;
    if (!readback(draw_im, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 4u, draw_b)) return false;
    if (!readback(asset_im, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 16u, asset_b)) return false;

    const size_t npix = (size_t)kW * kH;
    out.frame_id = 1u; out.width = kW; out.height = kH; out.complete = true;
    out.backend = {backend_kind, icd_path, ctx.gpu_name, ctx.device_uuid_hex,
                   ctx.vendor_id, ctx.device_id, ctx.driver_version, ctx.api_version, gpu_index};
    out.depth_f32.resize(npix);
    std::memcpy(out.depth_f32.data(), dep_b.data(), npix * 4u);
    out.draw_id_u32.resize(npix, smrast::replay::kFrozenFrameNoDraw);
    out.asset_id_u64.resize(npix, 0u);
    out.group_id_u32.resize(npix, 0u);
    const uint32_t* au = reinterpret_cast<const uint32_t*>(asset_b.data());
    for (size_t i = 0; i < npix; ++i) {
        if (draw_b[i * 4u + 3u] != 0u) {
            uint32_t did = (uint32_t)draw_b[i * 4u + 0u] | ((uint32_t)draw_b[i * 4u + 1u] << 8u) | ((uint32_t)draw_b[i * 4u + 2u] << 16u);
            out.draw_id_u32[i] = did;
            const bool sampled = (au[i * 4u + 1u] & 0x80000000u) != 0u;
            if (sampled) {
                out.asset_id_u64[i] = (did == 1u) ? 0x1001ull : 0x1002ull;
                out.group_id_u32[i] = (did == 1u) ? 101u : 102u;
            }
        }
    }
    ctx.DeviceWaitIdle(ctx.dev);
    ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
    ctx.DestroyShaderModule(ctx.dev, vs_m, nullptr); ctx.DestroyShaderModule(ctx.dev, fs_m, nullptr);
    ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr); ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
    ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr); ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
    ctx.DestroyRenderPass(ctx.dev, rp, nullptr); ctx.DestroySampler(ctx.dev, samp, nullptr);
    for (int t = 0; t < 2; ++t) { ctx.DestroyImageView(ctx.dev, tex_iv[t], nullptr); ctx.DestroyImage(ctx.dev, tex_im[t], nullptr); ctx.FreeMemory(ctx.dev, tex_mem[t], nullptr); }
    ctx.DestroyImageView(ctx.dev, col_iv, nullptr); ctx.DestroyImage(ctx.dev, col_im, nullptr); ctx.FreeMemory(ctx.dev, col_m, nullptr);
    ctx.DestroyImageView(ctx.dev, asset_iv, nullptr); ctx.DestroyImage(ctx.dev, asset_im, nullptr); ctx.FreeMemory(ctx.dev, asset_m, nullptr);
    ctx.DestroyImageView(ctx.dev, draw_iv, nullptr); ctx.DestroyImage(ctx.dev, draw_im, nullptr); ctx.FreeMemory(ctx.dev, draw_m, nullptr);
    ctx.DestroyImageView(ctx.dev, dep_iv, nullptr); ctx.DestroyImage(ctx.dev, dep_im, nullptr); ctx.FreeMemory(ctx.dev, dep_m, nullptr);
    ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
    ctx.DestroyDevice(ctx.dev, nullptr);
    ctx.DestroyInstance(ctx.inst, nullptr);
    return true;
}


static bool render_unorm_eq_on_icd(const std::string& icd_path, uint32_t gpu_index,
                                   VkFormat depth_fmt, float sub_z, float above_z,
                                   const std::vector<uint32_t>& vs_spv,
                                   const std::vector<uint32_t>& fs_spv,
                                   std::vector<uint8_t>& out_rgba, bool& supported) {
    supported = false;
    smrast::replay::VkDeviceCtx ctx{};
    if (!ctx.init_device(icd_path, gpu_index, "")) return false;
    auto get_fp = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
        ctx.gipa(ctx.inst, "vkGetPhysicalDeviceFormatProperties"));
    VkFormatProperties fp{};
    if (get_fp) get_fp(ctx.pd, depth_fmt, &fp);
    if (get_fp && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0u) {
        ctx.DestroyDevice(ctx.dev, nullptr);
        ctx.DestroyInstance(ctx.inst, nullptr);
        return true;
    }
    supported = true;
    constexpr uint32_t W = 64u, H = 64u;
    auto mk_img = [&](VkFormat fmt, VkImageUsageFlags u, VkImageAspectFlags a, VkImage& im, VkDeviceMemory& m, VkImageView& iv) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {W, H, 1}, 1, 1,
                              VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS) return false;
        if (ctx.BindImageMemory(ctx.dev, im, m, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {a, 0, 1, 0, 1}};
        return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
    };
    VkImage ci_im{}, di_im{}; VkDeviceMemory ci_m{}, di_m{}; VkImageView ci_v{}, di_v{};
    if (!mk_img(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, ci_im, ci_m, ci_v)) return false;
    if (!mk_img(depth_fmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, di_im, di_m, di_v)) return false;

    VkBuffer rb{}; VkDeviceMemory rbm{}; void* rbp = nullptr;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &rb) != VK_SUCCESS) return false;
    VkMemoryRequirements rmr{}; ctx.GetBufferMemoryRequirements(ctx.dev, rb, &rmr);
    VkMemoryAllocateInfo rmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, rmr.size, ctx.find_mem_type(rmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    if (ctx.AllocateMemory(ctx.dev, &rmai, nullptr, &rbm) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, rb, rbm, 0) != VK_SUCCESS || ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4u, 0, &rbp) != VK_SUCCESS) return false;

    VkAttachmentDescription atts[2]{};
    atts[0] = {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
    atts[1] = {0, depth_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, &dref};
    VkRenderPass rp{}; VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sub};
    if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) return false;
    VkImageView fvs[2] = {ci_v, di_v};
    VkFramebuffer fb{}; VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 2, fvs, W, H, 1};
    if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 16u};
    VkPipelineLayout pl{}; VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) return false;
    VkShaderModule vm{}, fm{};
    VkShaderModuleCreateInfo vsm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs_spv.size() * 4u, vs_spv.data()};
    VkShaderModuleCreateInfo fsm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_spv.size() * 4u, fs_spv.data()};
    if (ctx.CreateShaderModule(ctx.dev, &vsm, nullptr, &vm) != VK_SUCCESS || ctx.CreateShaderModule(ctx.dev, &fsm, nullptr, &fm) != VK_SUCCESS) return false;
    VkPipelineShaderStageCreateInfo stg[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_FALSE; ds.depthCompareOp = VK_COMPARE_OP_EQUAL;
    VkDynamicState dyn = VK_DYNAMIC_STATE_BLEND_CONSTANTS;
    VkPipelineDynamicStateCreateInfo dsci{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn};
    auto mk_pipe = [&](bool blend, VkPipeline& out_p) {
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xFu;
        if (blend) {
            cba.blendEnable = VK_TRUE;
            cba.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR; cba.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA; cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        }
        VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stg, &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &cbci, &dsci, pl, rp, 0};
        return ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &out_p) == VK_SUCCESS;
    };
    VkPipeline p_op{}, p_bl{};
    if (!mk_pipe(false, p_op) || !mk_pipe(true, p_bl)) return false;

    VkCommandPool cp{}; VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
    VkCommandBuffer cb{}; VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) return false;
    cbai.commandPool = cp;
    if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    ctx.BeginCommandBuffer(cb, &bi);
    VkClearValue cv[2]{}; cv[0].color.float32[3] = 1.0f; cv[1].depthStencil = {0.0f, 0u};
    VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cv};
    ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    struct Pc { float x0, y0, x1, z; };
    const float bc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    ctx.CmdSetBlendConstants(cb, bc);
    const Pc q[4] = {{-1.0f, -1.0f, 0.0f, sub_z}, {0.0f, -1.0f, 1.0f, sub_z}, {-1.0f, 0.0f, 0.0f, above_z}, {0.0f, 0.0f, 1.0f, above_z}};
    for (int i = 0; i < 4; ++i) {
        ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, (i & 1) ? p_bl : p_op);
        ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Pc), &q[i]);
        ctx.CmdDraw(cb, 6, 1, 0, 0);
    }
    ctx.CmdEndRenderPass(cb);
    VkBufferImageCopy reg{}; reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; reg.imageExtent = {W, H, 1};
    ctx.CmdCopyImageToBuffer(cb, ci_im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &reg);
    ctx.EndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
    if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) return false;
    out_rgba.assign(reinterpret_cast<const uint8_t*>(rbp), reinterpret_cast<const uint8_t*>(rbp) + W * H * 4u);

    ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
    ctx.DestroyPipeline(ctx.dev, p_op, nullptr); ctx.DestroyPipeline(ctx.dev, p_bl, nullptr);
    ctx.DestroyShaderModule(ctx.dev, vm, nullptr); ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
    ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
    ctx.DestroyFramebuffer(ctx.dev, fb, nullptr); ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
    ctx.DestroyBuffer(ctx.dev, rb, nullptr); ctx.FreeMemory(ctx.dev, rbm, nullptr);
    ctx.DestroyImageView(ctx.dev, ci_v, nullptr); ctx.DestroyImage(ctx.dev, ci_im, nullptr); ctx.FreeMemory(ctx.dev, ci_m, nullptr);
    ctx.DestroyImageView(ctx.dev, di_v, nullptr); ctx.DestroyImage(ctx.dev, di_im, nullptr); ctx.FreeMemory(ctx.dev, di_m, nullptr);
    ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
    return true;
}

static bool check_unorm_depth_equal(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { float x0, y0, x1, z; } pc;
void main() {
    float y1 = pc.y0 + 1.0;
    vec2 p[6] = vec2[](vec2(pc.x0,pc.y0), vec2(pc.x1,pc.y0), vec2(pc.x1,y1), vec2(pc.x0,pc.y0), vec2(pc.x1,y1), vec2(pc.x0,y1));
    gl_Position = vec4(p[gl_VertexIndex], pc.z, 1.0);
})";
    const char* fs_src = R"(#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(1.0); })";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    struct Spec { const char* name; VkFormat fmt; float sub_z; float above_z; };
    const Spec specs[2] = {
        {"D24_UNORM_S8_UINT", VK_FORMAT_D24_UNORM_S8_UINT, 1.0e-8f, 1.0e-7f},
        {"D16_UNORM",         VK_FORMAT_D16_UNORM,         2.0e-6f, 2.0e-5f},
    };
    bool ok = true;
    for (const auto& sp : specs) {
        std::vector<uint8_t> hw, sw;
        bool hs = false, ss = false;
        if (!render_unorm_eq_on_icd(hw_icd, gpu_index, sp.fmt, sp.sub_z, sp.above_z, vs, fs, hw, hs)) return false;
        if (!render_unorm_eq_on_icd(sw_icd, gpu_index, sp.fmt, sp.sub_z, sp.above_z, vs, fs, sw, ss)) return false;
        if (!hs) { std::printf("[unorm-depth-eq] %s skipped (HW unsupported)\n", sp.name); continue; }
        auto px_r = [](const std::vector<uint8_t>& b, uint32_t x, uint32_t y) { return b[(y * 64u + x) * 4u]; };
        size_t diff = 0;
        for (size_t i = 0; i < hw.size(); ++i) if (hw[i] != sw[i]) ++diff;
        const bool lit_ok = (ss && diff == 0 && px_r(sw, 16, 16) == 255 && px_r(sw, 48, 16) == 255 && px_r(sw, 16, 48) == 0 && px_r(sw, 48, 48) == 0);
        std::printf("[unorm-depth-eq] %s diff=%zu tl=%u tr=%u bl=%u br=%u -> %s\n",
                    sp.name, diff, px_r(sw, 16, 16), px_r(sw, 48, 16), px_r(sw, 16, 48), px_r(sw, 48, 48), lit_ok ? "PASS" : "FAIL");
        if (!lit_ok) ok = false;
    }
    return ok;
}


static bool check_int_rt_cwm(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    const char* vs_src = R"(#version 450
void main() {
    vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
})";
    const char* fs_src = R"(#version 450
layout(push_constant) uniform PC { uvec4 val; } pc;
layout(location = 0) out uvec4 o;
void main() { o = pc.val; })";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    auto run = [&](const std::string& icd, std::vector<uint16_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage im{}; VkDeviceMemory imm{}; VkImageView iv{};
        VkBuffer rb{}; VkDeviceMemory rbm{}; void* rbp = nullptr;
        VkRenderPass rp{}; VkFramebuffer fb{}; VkShaderModule vm{}, fm{}; VkPipelineLayout pl{};
        VkPipeline pipes[3]{}; VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_UINT,
                {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &imm) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, imm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_UINT, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) != VK_SUCCESS) break;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 8ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &rb) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, rb, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &rbm) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, rb, rbm, 0) != VK_SUCCESS ||
                ctx.MapMemory(ctx.dev, rbm, 0, W * H * 8ull, 0, &rbp) != VK_SUCCESS) break;
            VkAttachmentDescription ad{0, VK_FORMAT_R16G16B16A16_UINT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference ar{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ar};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sd};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &iv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fci, nullptr, &fb) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo smv{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4, vs.data()};
            VkShaderModuleCreateInfo smf{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &smv, nullptr, &vm) != VK_SUCCESS || ctx.CreateShaderModule(ctx.dev, &smf, nullptr, &fm) != VK_SUCCESS) break;
            VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo stg[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            const VkColorComponentFlags masks[3] = {VK_COLOR_COMPONENT_R_BIT, VK_COLOR_COMPONENT_G_BIT, VK_COLOR_COMPONENT_B_BIT};
            bool pok = true;
            for (int k = 0; k < 3; ++k) {
                VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = masks[k];
                VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
                VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stg, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbci, nullptr, pl, rp, 0};
                if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipes[k]) != VK_SUCCESS) { pok = false; break; }
            }
            if (!pok) break;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue cv{}; cv.color.uint32[0] = 10; cv.color.uint32[1] = 20; cv.color.uint32[2] = 30; cv.color.uint32[3] = 40;
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            const uint32_t vals[3][4] = {{111, 222, 333, 444}, {555, 666, 777, 888}, {999, 1000, 1001, 1002}};
            for (int k = 0; k < 3; ++k) {
                ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipes[k]);
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, vals[k]);
                ctx.CmdDraw(cb, 3, 1, 0, 0);
            }
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy reg{}; reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; reg.imageExtent = {W, H, 1};
            ctx.CmdCopyImageToBuffer(cb, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &reg);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            const auto* u16 = reinterpret_cast<const uint16_t*>(rbp);
            out.assign(u16, u16 + W * H * 4u);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        for (int k = 0; k < 3; ++k) if (pipes[k]) ctx.DestroyPipeline(ctx.dev, pipes[k], nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (im) ctx.DestroyImage(ctx.dev, im, nullptr);
        if (imm) ctx.FreeMemory(ctx.dev, imm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint16_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) return false;
    size_t diff = 0;
    for (size_t i = 0; i < hw.size(); ++i) if (hw[i] != sw[i]) ++diff;
    const bool exp_ok = (diff == 0 && sw.size() >= 4 && sw[0] == 111 && sw[1] == 666 && sw[2] == 1001 && sw[3] == 40);
    std::printf("[int-rt-cwm] R16G16B16A16_UINT diff=%zu px0=(%u,%u,%u,%u) -> %s\n",
                diff, sw[0], sw[1], sw[2], sw[3], exp_ok ? "PASS" : "FAIL");
    return exp_ok;
}

static bool check_attachless_image_atomic_max(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    const char* vs_src = R"(#version 450
layout(location = 0) flat out uint vVal;
void main() {
    // 2 overlapping diagonal triangles: tri0 writes 200u, tri1 (drawn later) writes 100u.
    // Overlap MUST retain 200u via imageAtomicMax; uncovered diagonal neighbors (helper lanes) MUST stay 0u.
    vec2 p[6] = vec2[](
        vec2(-0.85, -0.85), vec2(0.75, -0.75), vec2(-0.75, 0.75),
        vec2(-0.35, -0.85), vec2(0.85, -0.35), vec2(0.25, 0.85)
    );
    uint vals[2] = uint[](200u, 100u);
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
    vVal = vals[gl_VertexIndex / 3];
})";
    const char* fs_src = R"(#version 450
layout(set = 0, binding = 0, r32ui) uniform uimage2D uImg;
layout(location = 0) flat in uint vVal;
void main() {
    ivec2 xy = ivec2(gl_FragCoord.xy);
    uint prev = imageAtomicMax(uImg, xy, vVal);
    if (prev == 0xFFFFFFFFu) imageAtomicAdd(uImg, xy, 1u);
})";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    auto run = [&](const std::string& icd, std::vector<uint32_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "") || !ctx.CmdBeginRendering || !ctx.CmdEndRendering) return false;
        bool ok = false;
        VkImage im{}; VkDeviceMemory imm{}; VkImageView iv{};
        VkBuffer rb{}; VkDeviceMemory rbm{}; void* rbp = nullptr;
        VkDescriptorSetLayout dsl{}; VkDescriptorPool dp{}; VkDescriptorSet ds{};
        VkShaderModule vm{}, fm{}; VkPipelineLayout pl{}; VkPipeline pipe{};
        VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R32_UINT,
                {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &imm) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, imm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_UINT, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) != VK_SUCCESS) break;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &rb) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, rb, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &rbm) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, rb, rbm, 0) != VK_SUCCESS ||
                ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4ull, 0, &rbp) != VK_SUCCESS) break;
            VkDescriptorSetLayoutBinding dsb{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT};
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsb};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) break;
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds) != VK_SUCCESS) break;
            VkDescriptorImageInfo dii{VK_NULL_HANDLE, iv, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &wds, 0, nullptr);
            VkShaderModuleCreateInfo smv{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4, vs.data()};
            VkShaderModuleCreateInfo smf{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &smv, nullptr, &vm) != VK_SUCCESS || ctx.CreateShaderModule(ctx.dev, &smf, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
            VkPipelineShaderStageCreateInfo stg[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &prci, 0, 2, stg, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbci, nullptr, pl, VK_NULL_HANDLE, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkImageSubresourceRange srr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b0);
            VkClearColorValue ccv{};
            ctx.CmdClearColorImage(cb, im, VK_IMAGE_LAYOUT_GENERAL, &ccv, 1, &srr);
            VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0, 0}, {W, H}}, 1, 0, 0, nullptr, nullptr, nullptr};
            ctx.CmdBeginRendering(cb, &ri);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
            ctx.CmdDraw(cb, 6, 1, 0, 0);
            ctx.CmdEndRendering(cb);
            VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
            VkBufferImageCopy reg{}; reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; reg.imageExtent = {W, H, 1};
            ctx.CmdCopyImageToBuffer(cb, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &reg);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            const auto* u32 = reinterpret_cast<const uint32_t*>(rbp);
            out.assign(u32, u32 + W * H);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (im) ctx.DestroyImage(ctx.dev, im, nullptr);
        if (imm) ctx.FreeMemory(ctx.dev, imm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint32_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) return false;
    size_t diff = 0, c100 = 0, c200 = 0;
    for (size_t i = 0; i < hw.size(); ++i) {
        if (hw[i] != sw[i]) ++diff;
        if (sw[i] == 100u) ++c100;
        if (sw[i] == 200u) ++c200;
    }
    const bool pass = (diff == 0 && c100 > 50 && c200 > 50);
    std::printf("[attachless-imageAtomicMax] diff=%zu/%zu c100=%zu c200=%zu -> %s\n",
                diff, hw.size(), c100, c200, pass ? "PASS" : "FAIL");
    return pass;
}

static bool check_tess_domain_origin(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    const char* vs_src = R"(#version 450
void main() { gl_Position = vec4(0.0, 0.0, 0.5, 1.0); })";
    const char* fs_src = R"(#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(1.0); })";
    const char* tcs_quad = R"(#version 450
layout(vertices = 4) out;
void main() {
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = 4.0; gl_TessLevelOuter[1] = 4.0;
        gl_TessLevelOuter[2] = 4.0; gl_TessLevelOuter[3] = 4.0;
        gl_TessLevelInner[0] = 4.0; gl_TessLevelInner[1] = 4.0;
    }
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
})";
    const char* tcs_tri = R"(#version 450
layout(vertices = 3) out;
void main() {
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = 4.0; gl_TessLevelOuter[1] = 4.0; gl_TessLevelOuter[2] = 4.0;
        gl_TessLevelInner[0] = 4.0;
    }
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
})";
    auto mk_tes = [](bool is_quad, bool ccw) {
        return std::string("#version 450\nlayout(") + (is_quad ? "quads" : "triangles") +
               ", equal_spacing, " + (ccw ? "ccw" : "cw") + ") in;\nvoid main() {\n" +
               (is_quad ? "    vec2 uv = gl_TessCoord.xy * 1.6 - 0.8;\n    gl_Position = vec4(uv, 0.5, 1.0);\n"
                        : "    vec2 p = gl_TessCoord.x*vec2(-0.8,-0.8) + gl_TessCoord.y*vec2(0.8,-0.8) + gl_TessCoord.z*vec2(0.0,0.8);\n    gl_Position = vec4(p, 0.5, 1.0);\n") +
               "}\n";
    };
    std::vector<uint32_t> vs, fs, tcs[2], tes[2][2];
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs) ||
        !compile_glsl(tcs_quad, "tesc", tcs[0]) || !compile_glsl(tcs_tri, "tesc", tcs[1])) return false;
    for (int d = 0; d < 2; ++d) for (int w = 0; w < 2; ++w)
        if (!compile_glsl(mk_tes(d == 0, w == 1), "tese", tes[d][w])) return false;
    constexpr uint32_t W = 64u, H = 64u;
    auto run = [&](const std::string& icd, uint8_t out_hit[16]) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage im{}; VkDeviceMemory imm{}; VkImageView iv{};
        VkBuffer rb{}; VkDeviceMemory rbm{}; void* rbp = nullptr;
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm{}, tcsm[2]{}, tesm[2][2]{};
        VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &imm) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, imm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) != VK_SUCCESS) break;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &rb) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, rb, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &rbm) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, rb, rbm, 0) != VK_SUCCESS ||
                ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4ull, 0, &rbp) != VK_SUCCESS) break;
            VkAttachmentDescription ad{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference ar{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ar};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sd};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &iv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fci, nullptr, &fb) != VK_SUCCESS) break;
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            auto mk_sm = [&](const std::vector<uint32_t>& code, VkShaderModule& m) {
                VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4, code.data()};
                return ctx.CreateShaderModule(ctx.dev, &ci, nullptr, &m) == VK_SUCCESS;
            };
            if (!mk_sm(vs, vm) || !mk_sm(fs, fm) || !mk_sm(tcs[0], tcsm[0]) || !mk_sm(tcs[1], tcsm[1])) break;
            bool sm_ok = true;
            for (int d = 0; d < 2; ++d) for (int w = 0; w < 2; ++w) if (!mk_sm(tes[d][w], tesm[d][w])) sm_ok = false;
            if (!sm_ok) break;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            bool all_ok = true;
            for (int idx = 0; idx < 16; ++idx) {
                const int d = (idx >> 3) & 1; // 0=quad, 1=tri
                const int w = (idx >> 2) & 1; // 0=cw, 1=ccw
                const int ll = (idx >> 1) & 1; // 0=default(omitted UPPER_LEFT), 1=explicit LOWER_LEFT
                const int nv = idx & 1; // 0=pos vp, 1=neg vp
                VkPipelineShaderStageCreateInfo stg[4]{
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, tcsm[d], "main"},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, tesm[d][w], "main"},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
                VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
                VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST};
                VkPipelineTessellationDomainOriginStateCreateInfo doci{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO, nullptr, VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT};
                VkPipelineTessellationStateCreateInfo ts{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO, ll ? &doci : nullptr, 0, (d == 0) ? 4u : 3u};
                VkViewport vp{0.0f, nv ? (float)H : 0.0f, (float)W, nv ? -(float)H : (float)H, 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {W, H}};
                VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
                VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
                rs.cullMode = VK_CULL_MODE_BACK_BIT; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
                VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
                VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xFu;
                VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
                VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 4, stg, &vi, &ia, &ts, &vps, &rs, &ms, nullptr, &cbci, nullptr, pl, rp, 0};
                VkPipeline pipe{};
                if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) { all_ok = false; break; }
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
                ctx.BeginCommandBuffer(cb, &bi);
                VkClearValue cv{};
                VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
                ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                ctx.CmdDraw(cb, (d == 0) ? 4u : 3u, 1, 0, 0);
                ctx.CmdEndRenderPass(cb);
                VkBufferImageCopy reg{}; reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; reg.imageExtent = {W, H, 1};
                ctx.CmdCopyImageToBuffer(cb, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &reg);
                ctx.EndCommandBuffer(cb);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
                bool sub = (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS && ctx.QueueWaitIdle(ctx.q) == VK_SUCCESS);
                ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
                if (!sub) { all_ok = false; break; }
                const auto* px = reinterpret_cast<const uint8_t*>(rbp);
                out_hit[idx] = (px[(32u * W + 32u) * 4u] > 127u) ? 1u : 0u;
            }
            ok = all_ok;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        for (int d = 0; d < 2; ++d) {
            if (tcsm[d]) ctx.DestroyShaderModule(ctx.dev, tcsm[d], nullptr);
            for (int w = 0; w < 2; ++w) if (tesm[d][w]) ctx.DestroyShaderModule(ctx.dev, tesm[d][w], nullptr);
        }
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (im) ctx.DestroyImage(ctx.dev, im, nullptr);
        if (imm) ctx.FreeMemory(ctx.dev, imm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    uint8_t hw[16]{}, sw[16]{};
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) return false;
    int match = 0;
    for (int i = 0; i < 16; ++i) if (hw[i] == sw[i]) ++match;
    std::printf("[tess-domain-origin] %d/16 exact -> %s\n", match, (match == 16) ? "PASS" : "FAIL");
    return match == 16;
}

static bool check_indirect_nanite_budget(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // 4 distinct opaque materials x 200 indirect draws x 3000 tris = 2.4M tris total (> old 1.41M extra_t_base).
    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { vec2 off; } pc;
void main() {
    vec2 p[3] = vec2[](vec2(-0.4, -0.4), vec2(0.4, -0.4), vec2(0.0, 0.4));
    gl_Position = vec4(p[gl_VertexIndex % 3] + pc.off, 0.5, 1.0);
})";
    auto mk_fs = [](const char* rgba) {
        return std::string("#version 450\nlayout(location = 0) out vec4 o;\nvoid main() { o = vec4(") + rgba + "); }\n";
    };
    const char* cols[4] = {"1.0,0.0,0.0,1.0", "0.0,1.0,0.0,1.0", "0.0,0.0,1.0,1.0", "1.0,1.0,0.0,1.0"};
    std::vector<uint32_t> vs, fss[4];
    if (!compile_glsl(vs_src, "vert", vs)) return false;
    for (int m = 0; m < 4; ++m) if (!compile_glsl(mk_fs(cols[m]), "frag", fss[m])) return false;
    constexpr uint32_t W = 64u, H = 64u, kTrisPerDraw = 3000u, kDrawsPerMat = 200u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "") || !ctx.CmdDrawIndexedIndirect || !ctx.CmdBindIndexBuffer) return false;
        bool ok = false;
        VkImage ci{}, di{}; VkDeviceMemory cim{}, dim{}; VkImageView civ{}, div{};
        VkBuffer ib{}, indb{}, rb{}; VkDeviceMemory ibm{}, indm{}, rbm{};
        void *ibp = nullptr, *indp = nullptr, *rbp = nullptr;
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm[4]{}; VkPipeline pipe[4]{};
        VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            auto mk_img = [&](VkFormat fmt, VkImageUsageFlags u, VkImageAspectFlags a, VkImage& im, VkDeviceMemory& m, VkImageView& iv) {
                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {W, H, 1}, 1, 1,
                    VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
                if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, m, 0) != VK_SUCCESS) return false;
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {a, 0, 1, 0, 1}};
                return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
            };
            auto mk_buf = [&](VkDeviceSize sz, VkBufferUsageFlags u, VkBuffer& b, VkDeviceMemory& m, void** mp) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE};
                if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                    ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, b, m, 0) != VK_SUCCESS) return false;
                return ctx.MapMemory(ctx.dev, m, 0, sz, 0, mp) == VK_SUCCESS;
            };
            if (!mk_img(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, ci, cim, civ)) break;
            if (!mk_img(VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, di, dim, div)) break;
            if (!mk_buf(kTrisPerDraw * 3u * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ib, ibm, &ibp)) break;
            std::memset(ibp, 0, kTrisPerDraw * 3u * sizeof(uint16_t));
            auto* idx16 = reinterpret_cast<uint16_t*>(ibp);
            idx16[0] = 0; idx16[1] = 1; idx16[2] = 2;
            if (!mk_buf(sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, indb, indm, &indp)) break;
            *reinterpret_cast<VkDrawIndexedIndirectCommand*>(indp) = {kTrisPerDraw * 3u, 1u, 0u, 0, 0u};
            if (!mk_buf(W * H * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rb, rbm, &rbp)) break;
            VkAttachmentDescription ads[2]{
                {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                {0, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL}};
            VkAttachmentReference car{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, dar{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &car, nullptr, &dar};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, ads, 1, &sd};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkImageView fvs[2] = {civ, div};
            VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 2, fvs, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fci, nullptr, &fb) != VK_SUCCESS) break;
            VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 8};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo smv{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4, vs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &smv, nullptr, &vm) != VK_SUCCESS) break;
            bool pok = true;
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            for (int m = 0; m < 4; ++m) {
                VkShaderModuleCreateInfo smf{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fss[m].size() * 4, fss[m].data()};
                if (ctx.CreateShaderModule(ctx.dev, &smf, nullptr, &fm[m]) != VK_SUCCESS) { pok = false; break; }
                VkPipelineShaderStageCreateInfo stg[2]{
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm[m], "main"}};
                VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stg, &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &cbci, nullptr, pl, rp, 0};
                if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe[m]) != VK_SUCCESS) { pok = false; break; }
            }
            if (!pok) break;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue cv[2]{};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cv};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindIndexBuffer(cb, ib, 0, VK_INDEX_TYPE_UINT16);
            const float offs[4][2] = {{-0.5f, -0.5f}, {0.5f, -0.5f}, {-0.5f, 0.5f}, {0.5f, 0.5f}};
            for (int m = 0; m < 4; ++m) {
                ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[m]);
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, offs[m]);
                for (uint32_t d = 0; d < kDrawsPerMat; ++d) {
                    ctx.CmdDrawIndexedIndirect(cb, indb, 0, 1, sizeof(VkDrawIndexedIndirectCommand));
                }
            }
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy reg{}; reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; reg.imageExtent = {W, H, 1};
            ctx.CmdCopyImageToBuffer(cb, ci, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &reg);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            const auto* px = reinterpret_cast<const uint8_t*>(rbp);
            out.assign(px, px + W * H * 4u);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        for (int m = 0; m < 4; ++m) { if (pipe[m]) ctx.DestroyPipeline(ctx.dev, pipe[m], nullptr); if (fm[m]) ctx.DestroyShaderModule(ctx.dev, fm[m], nullptr); }
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (indb) ctx.DestroyBuffer(ctx.dev, indb, nullptr);
        if (indm) ctx.FreeMemory(ctx.dev, indm, nullptr);
        if (ib) ctx.DestroyBuffer(ctx.dev, ib, nullptr);
        if (ibm) ctx.FreeMemory(ctx.dev, ibm, nullptr);
        if (div) ctx.DestroyImageView(ctx.dev, div, nullptr);
        if (di) ctx.DestroyImage(ctx.dev, di, nullptr);
        if (dim) ctx.FreeMemory(ctx.dev, dim, nullptr);
        if (civ) ctx.DestroyImageView(ctx.dev, civ, nullptr);
        if (ci) ctx.DestroyImage(ctx.dev, ci, nullptr);
        if (cim) ctx.FreeMemory(ctx.dev, cim, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint8_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) return false;
    size_t diff = 0;
    for (size_t i = 0; i < hw.size(); ++i) if (hw[i] != sw[i]) ++diff;
    auto at = [&](uint32_t x, uint32_t y) { return &sw[(y * W + x) * 4u]; };
    const bool qok = (diff == 0 && at(16, 16)[0] == 255 && at(48, 16)[1] == 255 && at(16, 48)[2] == 255 && at(48, 48)[0] == 255 && at(48, 48)[1] == 255);
    std::printf("[indirect-nanite-budget] 2.4M tris diff=%zu q3=(%u,%u,%u) -> %s\n",
                diff, at(48, 48)[0], at(48, 48)[1], at(48, 48)[2], qok ? "PASS" : "FAIL");
    return qok;
}


// Regression test 1: FS writable SSBO direct store + nested atomicAdd expression + dFdx (helper lanes) + discard.
// Verifies helper invocations and discarded lanes execute ZERO SSBO writes and ZERO atomics (bit-exact vs HW).
static bool check_fs_ssbo_nested_atomic_helper_guard(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    const char* vs_src = R"(#version 450
layout(location = 0) out vec2 vUv;
void main() {
    // Small off-grid diagonal triangle so 2x2 quad boundaries have active helper invocations!
    vec2 p[3] = vec2[](vec2(-0.63, -0.57), vec2(0.71, -0.49), vec2(-0.41, 0.77));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
    vUv = p[gl_VertexIndex] * 0.5 + 0.5;
})";
    const char* fs_src = R"(#version 450
layout(set = 0, binding = 0, std430) buffer OutSSBO {
    uint live_count;
    uint px[4096];
} out_buf;
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 oCol;
void main() {
    // Force 2x2 quad helper invocations via explicit screen-space derivatives
    vec2 g = dFdx(vUv) + dFdy(vUv);
    ivec2 xy = ivec2(gl_FragCoord.xy);
    // Discard upper half to verify post-discard lanes also execute zero SSBO writes / atomics
    if (xy.y >= 32) discard;
    uint idx = uint(xy.y * 64 + xy.x);
    if (atomicAdd(out_buf.live_count, 1u) < 100000u) {
        out_buf.px[idx] = 0xA5000000u | idx | (g.x > -100.0 ? 0x10000u : 0u);
    }
    oCol = vec4(vUv, g.x, 1.0);
})";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    constexpr VkDeviceSize kBufSz = (1ull + W * H) * sizeof(uint32_t);
    auto run = [&](const std::string& icd, std::vector<uint32_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "") || !ctx.CmdBeginRendering || !ctx.CmdEndRendering) return false;
        bool ok = false;
        VkImage im{}; VkDeviceMemory imm{}; VkImageView iv{};
        VkBuffer sb{}; VkDeviceMemory sbm{}; void* sbp = nullptr;
        VkDescriptorSetLayout dsl{}; VkDescriptorPool dp{}; VkDescriptorSet ds{};
        VkShaderModule vm{}, fm{}; VkPipelineLayout pl{}; VkPipeline pipe{};
        VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &imm) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, imm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) != VK_SUCCESS) break;

            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, kBufSz,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &sb) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, sb, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                   ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &sbm) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, sb, sbm, 0) != VK_SUCCESS ||
                ctx.MapMemory(ctx.dev, sbm, 0, kBufSz, 0, &sbp) != VK_SUCCESS) break;
            std::memset(sbp, 0, kBufSz);

            VkDescriptorSetLayoutBinding dsb{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT};
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsb};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) break;
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds) != VK_SUCCESS) break;
            VkDescriptorBufferInfo dbi{sb, 0, kBufSz};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &wds, 0, nullptr);

            VkShaderModuleCreateInfo smv{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4, vs.data()};
            VkShaderModuleCreateInfo smf{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &smv, nullptr, &vm) != VK_SUCCESS || ctx.CreateShaderModule(ctx.dev, &smf, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkFormat cf = VK_FORMAT_R8G8B8A8_UNORM;
            VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &cf};
            VkPipelineShaderStageCreateInfo stg[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &prci, 0, 2, stg, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbci, nullptr, pl, VK_NULL_HANDLE, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkImageSubresourceRange srr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 1, &b0);
            VkRenderingAttachmentInfo cai{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, iv, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {}};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0, 0}, {W, H}}, 1, 0, 1, &cai, nullptr, nullptr};
            ctx.CmdBeginRendering(cb, &ri);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
            ctx.CmdDraw(cb, 3, 1, 0, 0);
            ctx.CmdEndRendering(cb);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            const auto* u32 = reinterpret_cast<const uint32_t*>(sbp);
            out.assign(u32, u32 + (1u + W * H));
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
        if (sb) ctx.DestroyBuffer(ctx.dev, sb, nullptr);
        if (sbm) ctx.FreeMemory(ctx.dev, sbm, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (im) ctx.DestroyImage(ctx.dev, im, nullptr);
        if (imm) ctx.FreeMemory(ctx.dev, imm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint32_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) return false;
    size_t px_diff = 0, nonzero_sw = 0, discard_leaks = 0;
    for (size_t i = 1; i < hw.size(); ++i) {
        if (hw[i] != sw[i]) ++px_diff;
        if (sw[i] != 0u) ++nonzero_sw;
        if ((i - 1u) >= 32u * 64u && sw[i] != 0u) ++discard_leaks;
    }
    const bool pass = (hw[0] == sw[0] && px_diff == 0 && discard_leaks == 0 && hw[0] > 100u && nonzero_sw == hw[0]);
    std::printf("[fs-ssbo-nested-atomic-guard] live_cnt(hw=%u sw=%u) nonzero=%zu px_diff=%zu disc_leaks=%zu -> %s\n",
                hw[0], sw[0], nonzero_sw, px_diff, discard_leaks, pass ? "PASS" : "FAIL");
    return pass;
}

// Regression test 2: 256-byte FS push constants through batched WaveRT path (SmWaveMatRec::fs_push_data[256]).
// Verifies high push-constant bytes [128..255] are never truncated or OOB-read (bit-exact vs HW).
static bool check_push_constant_256b_wave_batch(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC {
    uvec4 pad[12];    // bytes 0..191
    uvec4 hi_a;       // bytes 192..207
    uvec4 pad2[2];    // bytes 208..239
    uvec4 hi_b;       // bytes 240..255
} pc;
void main() {
    uint q = pc.hi_a.w & 3u;
    float x0 = (q & 1u) == 0u ? -1.0 : 0.0;
    float y0 = (q & 2u) == 0u ? -1.0 : 0.0;
    vec2 p[6] = vec2[](
        vec2(x0, y0), vec2(x0 + 1.0, y0), vec2(x0 + 1.0, y0 + 1.0),
        vec2(x0, y0), vec2(x0 + 1.0, y0 + 1.0), vec2(x0, y0 + 1.0));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
})";
    const char* fs_src = R"(#version 450
layout(push_constant) uniform PC {
    uvec4 pad[12];    // bytes 0..191
    uvec4 hi_a;       // bytes 192..207
    uvec4 pad2[2];    // bytes 208..239
    uvec4 hi_b;       // bytes 240..255
} pc;
layout(location = 0) out uvec4 oCol;
void main() {
    oCol = uvec4(pc.hi_a.x ^ pc.hi_b.x, pc.hi_a.y + pc.hi_b.y, pc.hi_a.z, pc.hi_b.w);
})";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    constexpr VkDeviceSize kRbSz = W * H * 4ull * sizeof(uint32_t);
    auto run = [&](const std::string& icd, std::vector<uint32_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "") || !ctx.CmdBeginRendering || !ctx.CmdEndRendering || !ctx.CmdPushConstants) return false;
        bool ok = false;
        VkImage im{}, dim{}; VkDeviceMemory imm{}, dimm{}; VkImageView iv{}, div{};
        VkBuffer rb{}; VkDeviceMemory rbm{}; void* rbp = nullptr;
        VkShaderModule vm{}, fm{}; VkPipelineLayout pl{}; VkPipeline pipe{};
        VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32B32A32_UINT,
                {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &imm) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, imm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32G32B32A32_UINT, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) != VK_SUCCESS) break;

            VkImageCreateInfo dici = ici; dici.format = VK_FORMAT_D32_SFLOAT; dici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            if (ctx.CreateImage(ctx.dev, &dici, nullptr, &dim) != VK_SUCCESS) break;
            ctx.GetImageMemoryRequirements(ctx.dev, dim, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &dimm) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, dim, dimm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo dvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, dim, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT, {}, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &dvci, nullptr, &div) != VK_SUCCESS) break;

            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, kRbSz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &rb) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, rb, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                   ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &rbm) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, rb, rbm, 0) != VK_SUCCESS ||
                ctx.MapMemory(ctx.dev, rbm, 0, kRbSz, 0, &rbp) != VK_SUCCESS) break;

            VkShaderModuleCreateInfo smv{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4, vs.data()};
            VkShaderModuleCreateInfo smf{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &smv, nullptr, &vm) != VK_SUCCESS || ctx.CreateShaderModule(ctx.dev, &smf, nullptr, &fm) != VK_SUCCESS) break;
            VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 256u};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkFormat cf = VK_FORMAT_R32G32B32A32_UINT;
            VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &cf, VK_FORMAT_D32_SFLOAT};
            VkPipelineShaderStageCreateInfo stg[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineDepthStencilStateCreateInfo ds_ci{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds_ci.depthTestEnable = VK_TRUE; ds_ci.depthWriteEnable = VK_TRUE; ds_ci.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &prci, 0, 2, stg, &vi, &ia, nullptr, &vps, &rs, &ms, &ds_ci, &cbci, nullptr, pl, VK_NULL_HANDLE, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkImageSubresourceRange srr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageSubresourceRange dsrr{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            VkImageMemoryBarrier b0[2]{
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dim, dsrr}};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 2, b0);
            VkRenderingAttachmentInfo cai{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, iv, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {}};
            VkClearValue dcv{}; dcv.depthStencil = {1.0f, 0u};
            VkRenderingAttachmentInfo dai{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, div, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, dcv};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0, 0}, {W, H}}, 1, 0, 1, &cai, &dai, nullptr};
            ctx.CmdBeginRendering(cb, &ri);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            for (uint32_t q = 0; q < 4u; ++q) {
                uint32_t pc_words[64]{};
                pc_words[48] = 0x11223340u + q;  // byte 192: hi_a.x
                pc_words[49] = 0x55667780u + q;  // byte 196: hi_a.y
                pc_words[50] = 0xCAFE0000u | q;  // byte 200: hi_a.z
                pc_words[51] = q;                // byte 204: hi_a.w
                pc_words[60] = 0x0F0E0D00u + q;  // byte 240: hi_b.x
                pc_words[61] = 0x01020300u + q;  // byte 244: hi_b.y
                pc_words[62] = 0xDEAD0000u | q;  // byte 248: hi_b.z
                pc_words[63] = 0xBEEF0000u | q;  // byte 252: hi_b.w
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 256u, pc_words);
                ctx.CmdDraw(cb, 6, 1, 0, 0);
            }
            ctx.CmdEndRendering(cb);
            VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
            VkBufferImageCopy reg{}; reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; reg.imageExtent = {W, H, 1};
            ctx.CmdCopyImageToBuffer(cb, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &reg);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            const auto* u32 = reinterpret_cast<const uint32_t*>(rbp);
            out.assign(u32, u32 + W * H * 4u);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (div) ctx.DestroyImageView(ctx.dev, div, nullptr);
        if (dim) ctx.DestroyImage(ctx.dev, dim, nullptr);
        if (dimm) ctx.FreeMemory(ctx.dev, dimm, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (im) ctx.DestroyImage(ctx.dev, im, nullptr);
        if (imm) ctx.FreeMemory(ctx.dev, imm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint32_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) return false;
    size_t diff = 0, hi_match = 0;
    for (size_t i = 0; i < hw.size(); ++i) {
        if (hw[i] != sw[i]) ++diff;
        if ((i & 3u) == 3u && (sw[i] & 0xFFFF0000u) == 0xBEEF0000u) ++hi_match;
    }
    const bool pass = (diff == 0 && hi_match == W * H);
    std::printf("[push-const-256b-wave] diff=%zu/%zu hi_match=%zu/%u -> %s\n",
                diff, hw.size(), hi_match, W * H, pass ? "PASS" : "FAIL");
    return pass;
}

// Regression test 3: Indexed draw (>= 65536 indices) with VS SSBO side effects and a 2045-vertex unreferenced hole.
// Verifies range-dedup (indexed == 4) is disabled so VS NEVER executes on unreferenced vertex holes [3..2047].
static bool check_indexed_vs_side_effect_holes(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    const char* vs_src = R"(#version 450
layout(set = 0, binding = 0, std430) buffer VsOut {
    uint touched[4096];
} vs_out;
void main() {
    uint vi = uint(gl_VertexIndex);
    if (vi < 4096u) atomicOr(vs_out.touched[vi], 1u);
    vec2 p[3] = vec2[](vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(0.0, 0.5));
    gl_Position = vec4(p[vi % 3u], 0.5, 1.0);
})";
    const char* fs_src = R"(#version 450
layout(location = 0) out vec4 oCol;
void main() { oCol = vec4(0.25, 0.5, 0.75, 1.0); })";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 32u, H = 32u;
    constexpr uint32_t kIdxCount = 65538u; // >= 65536 so use_single_idx_reuse would trigger if unguarded
    constexpr VkDeviceSize kSsboSz = 4096ull * sizeof(uint32_t);
    constexpr VkDeviceSize kIdxSz  = kIdxCount * sizeof(uint32_t);
    auto run = [&](const std::string& icd, std::vector<uint32_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "") || !ctx.CmdBeginRendering || !ctx.CmdEndRendering ||
            !ctx.CmdBindIndexBuffer || !ctx.CmdDrawIndexed) return false;
        bool ok = false;
        VkImage im{}; VkDeviceMemory imm{}; VkImageView iv{};
        VkBuffer sb{}, ib{}; VkDeviceMemory sbm{}, ibm{}; void* sbp = nullptr; void* ibp = nullptr;
        VkDescriptorSetLayout dsl{}; VkDescriptorPool dp{}; VkDescriptorSet ds{};
        VkShaderModule vm{}, fm{}; VkPipelineLayout pl{}; VkPipeline pipe{};
        VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &imm) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, imm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) != VK_SUCCESS) break;

            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, kSsboSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &sb) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, sb, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                   ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &sbm) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, sb, sbm, 0) != VK_SUCCESS ||
                ctx.MapMemory(ctx.dev, sbm, 0, kSsboSz, 0, &sbp) != VK_SUCCESS) break;
            std::memset(sbp, 0, kSsboSz);

            VkBufferCreateInfo ibci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, kIdxSz, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &ibci, nullptr, &ib) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, ib, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                   ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &ibm) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, ib, ibm, 0) != VK_SUCCESS ||
                ctx.MapMemory(ctx.dev, ibm, 0, kIdxSz, 0, &ibp) != VK_SUCCESS) break;
            auto* idx_u32 = reinterpret_cast<uint32_t*>(ibp);
            for (uint32_t i = 0; i < kIdxCount; i += 3u) {
                const uint32_t base = ((i / 3u) & 1u) ? 2048u : 0u;
                idx_u32[i + 0u] = base + 0u;
                idx_u32[i + 1u] = base + 1u;
                idx_u32[i + 2u] = base + 2u;
            }

            VkDescriptorSetLayoutBinding dsb{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT};
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsb};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) break;
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds) != VK_SUCCESS) break;
            VkDescriptorBufferInfo dbi{sb, 0, kSsboSz};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &wds, 0, nullptr);

            VkShaderModuleCreateInfo smv{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4, vs.data()};
            VkShaderModuleCreateInfo smf{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &smv, nullptr, &vm) != VK_SUCCESS || ctx.CreateShaderModule(ctx.dev, &smf, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkFormat cf = VK_FORMAT_R8G8B8A8_UNORM;
            VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &cf};
            VkPipelineShaderStageCreateInfo stg[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &prci, 0, 2, stg, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbci, nullptr, pl, VK_NULL_HANDLE, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkImageSubresourceRange srr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 1, &b0);
            VkRenderingAttachmentInfo cai{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, iv, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {}};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0, 0}, {W, H}}, 1, 0, 1, &cai, nullptr, nullptr};
            ctx.CmdBeginRendering(cb, &ri);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
            ctx.CmdBindIndexBuffer(cb, ib, 0, VK_INDEX_TYPE_UINT32);
            ctx.CmdDrawIndexed(cb, kIdxCount, 1, 0, 0, 0);
            ctx.CmdEndRendering(cb);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            const auto* u32 = reinterpret_cast<const uint32_t*>(sbp);
            out.assign(u32, u32 + 4096u);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
        if (ib) ctx.DestroyBuffer(ctx.dev, ib, nullptr);
        if (ibm) ctx.FreeMemory(ctx.dev, ibm, nullptr);
        if (sb) ctx.DestroyBuffer(ctx.dev, sb, nullptr);
        if (sbm) ctx.FreeMemory(ctx.dev, sbm, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (im) ctx.DestroyImage(ctx.dev, im, nullptr);
        if (imm) ctx.FreeMemory(ctx.dev, imm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint32_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) return false;
    size_t diff = 0, holes_touched = 0, live_touched = 0;
    for (size_t i = 0; i < hw.size(); ++i) {
        if (hw[i] != sw[i]) ++diff;
        if (sw[i] != 0u) {
            if (i >= 3u && i <= 2047u) ++holes_touched;
            else ++live_touched;
        }
    }
    const bool pass = (diff == 0 && holes_touched == 0 && live_touched == 6u);
    std::printf("[indexed-vs-se-holes] diff=%zu holes_touched=%zu live_touched=%zu/6 -> %s\n",
                diff, holes_touched, live_touched, pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace


static bool render_nobind_m4_on_icd(const std::string& icd, uint32_t gpu_index, std::vector<uint8_t>& out_rgba, bool short_ubo_range = false) {
    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { float x0, y0, x1, y1, z, pad0, pad1, pad2; } pc;
layout(location = 0) out vec2 v_uv;
void main() {
    vec2 p[6] = vec2[](vec2(pc.x0,pc.y0), vec2(pc.x1,pc.y0), vec2(pc.x1,pc.y1),
                       vec2(pc.x0,pc.y0), vec2(pc.x1,pc.y1), vec2(pc.x0,pc.y1));
    vec2 u[6] = vec2[](vec2(0,0), vec2(1,0), vec2(1,1), vec2(0,0), vec2(1,1), vec2(0,1));
    uint qi = uint(gl_VertexIndex) / 6u;
    uint vi = uint(gl_VertexIndex) % 6u;
    vec2 off = (qi == 0u) ? vec2(0.0) : vec2(0.15, -0.10);
    gl_Position = vec4(p[vi] + off, pc.z, 1.0);
    v_uv = u[vi];
})";
    const char* fs_src = R"(#version 450
layout(set = 0, binding = 0) uniform Tint { vec4 col; vec4 pad; } u;
layout(set = 0, binding = 1) uniform sampler2D tex;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o;
void main() {
    if (v_uv.x > 0.85 && v_uv.y > 0.85) discard;
    vec4 t = texture(tex, v_uv);
    vec4 c = (u.col.a < -1.0) ? u.pad : u.col;
    o = vec4(t.rgb * c.rgb, c.a);
})";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    smrast::replay::VkDeviceCtx ctx{};
    if (!ctx.init_device(icd, gpu_index, "")) return false;
    bool ok = false;
    VkImage rt{}, tex{}; VkDeviceMemory rtm{}, texm{}; VkImageView rtv{}, texv{};
    VkSampler samp{}; VkBuffer ubo{}, stg{}, rb{}; VkDeviceMemory ubom{}, stgm{}, rbm{};
    void *ubop = nullptr, *stgp = nullptr, *rbp = nullptr;
    VkDescriptorSetLayout dsl{}; VkDescriptorPool dp{}; VkDescriptorSet ds[2]{};
    VkRenderPass rp{}; VkFramebuffer fb{}; VkShaderModule vm{}, fm{}; VkPipelineLayout pl{};
    VkPipeline pipe{}; VkCommandPool cp{}; VkCommandBuffer cb{};
    do {
        auto mk_img = [&](uint32_t w, uint32_t h, VkImageUsageFlags usage, VkImage& im, VkDeviceMemory& mm, VkImageView& iv) -> bool {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &mm) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, mm, 0) != VK_SUCCESS) return false;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
        };
        auto mk_buf = [&](VkDeviceSize sz, VkBufferUsageFlags usage, VkBuffer& b, VkDeviceMemory& m, void** mp) -> bool {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, b, m, 0) != VK_SUCCESS) return false;
            return ctx.MapMemory(ctx.dev, m, 0, sz, 0, mp) == VK_SUCCESS;
        };
        if (!mk_img(W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, rt, rtm, rtv)) break;
        if (!mk_img(4, 4, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, tex, texm, texv)) break;
        if (!mk_buf(512, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, ubo, ubom, &ubop)) break;
        if (!mk_buf(64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stg, stgm, &stgp)) break;
        if (!mk_buf(W * H * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rb, rbm, &rbp)) break;
        uint8_t* tp = (uint8_t*)stgp;
        for (int i = 0; i < 16; ++i) { tp[i*4+0] = 220; tp[i*4+1] = 200; tp[i*4+2] = 180; tp[i*4+3] = 255; }
        std::memset(ubop, 0, 512);
        float c0[4] = {1.0f, 0.25f, 0.2f, 0.8f};
        float c1[4] = {0.2f, 0.85f, 1.0f, 0.5f};
        std::memcpy(ubop, c0, sizeof(c0));
        std::memcpy((uint8_t*)ubop + 256, c1, sizeof(c1));
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
        if (ctx.CreateSampler(ctx.dev, &sci, nullptr, &samp) != VK_SUCCESS) break;
        VkDescriptorSetLayoutBinding bs[2]{
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bs};
        if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) break;
        VkDescriptorPoolSize psz[2]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 2, psz};
        if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
        VkDescriptorSetLayout dsls[2]{dsl, dsl};
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 2, dsls};
        if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, ds) != VK_SUCCESS) break;
        for (int k = 0; k < 2; ++k) {
            VkDescriptorBufferInfo dbi{ubo, (VkDeviceSize)(k * 256), short_ubo_range ? 16ull : 32ull};
            VkDescriptorImageInfo dii{samp, texv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet ws[2]{
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[k], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[k], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr}};
            ctx.UpdateDescriptorSets(ctx.dev, 2, ws, 0, nullptr);
        }
        VkAttachmentDescription ad{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
            VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
        VkAttachmentReference ar{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ar};
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sd};
        if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
        VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &rtv, W, H, 1};
        if (ctx.CreateFramebuffer(ctx.dev, &fci, nullptr, &fb) != VK_SUCCESS) break;
        VkShaderModuleCreateInfo smv{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size()*4, vs.data()};
        VkShaderModuleCreateInfo smf{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size()*4, fs.data()};
        if (ctx.CreateShaderModule(ctx.dev, &smv, nullptr, &vm) != VK_SUCCESS || ctx.CreateShaderModule(ctx.dev, &smf, nullptr, &fm) != VK_SUCCESS) break;
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 32};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
        VkPipelineShaderStageCreateInfo stg_ci[2]{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.colorWriteMask = 0xFu;
        VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stg_ci, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbci, nullptr, pl, rp, 0};
        if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
        if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        ctx.BeginCommandBuffer(cb, &bi);
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tex, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
        VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {4, 4, 1}};
        ctx.CmdCopyBufferToImage(cb, stg, tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
        VkClearValue cv{}; cv.color = {{0.1f, 0.1f, 0.1f, 1.0f}};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
        ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        float pc0[8] = {-0.8f, -0.8f, 0.6f, 0.6f, 0.6f, 0, 0, 0};
        ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds[0], 0, nullptr);
        ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 32, pc0);
        ctx.CmdDraw(cb, 12, 1, 0, 0);
        float pc1[8] = {-0.3f, -0.3f, 0.9f, 0.9f, 0.4f, 0, 0, 0};
        ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds[1], 0, nullptr);
        ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 32, pc1);
        ctx.CmdDraw(cb, 12, 1, 0, 0);
        ctx.CmdEndRenderPass(cb);
        VkBufferImageCopy rbc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
        ctx.CmdCopyImageToBuffer(cb, rt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &rbc);
        ctx.EndCommandBuffer(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
        if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.DeviceWaitIdle(ctx.dev) != VK_SUCCESS) break;
        out_rgba.assign((const uint8_t*)rbp, (const uint8_t*)rbp + W * H * 4ull);
        ok = true;
    } while (false);
    if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
    if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
    if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
    if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
    if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
    if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
    if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
    if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
    if (dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
    if (samp) ctx.DestroySampler(ctx.dev, samp, nullptr);
    if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
    if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
    if (stg) ctx.DestroyBuffer(ctx.dev, stg, nullptr);
    if (stgm) ctx.FreeMemory(ctx.dev, stgm, nullptr);
    if (ubo) ctx.DestroyBuffer(ctx.dev, ubo, nullptr);
    if (ubom) ctx.FreeMemory(ctx.dev, ubom, nullptr);
    if (texv) ctx.DestroyImageView(ctx.dev, texv, nullptr);
    if (tex) ctx.DestroyImage(ctx.dev, tex, nullptr);
    if (texm) ctx.FreeMemory(ctx.dev, texm, nullptr);
    if (rtv) ctx.DestroyImageView(ctx.dev, rtv, nullptr);
    if (rt) ctx.DestroyImage(ctx.dev, rt, nullptr);
    if (rtm) ctx.FreeMemory(ctx.dev, rtm, nullptr);
    ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
    return ok;
}

static bool spawn_nobind_child(const char* flag, const std::string& sw_icd, uint32_t gpu_index,
                               bool disable_bindless, bool pipe_stats,
                               std::vector<uint8_t>& out_rgba, std::string* out_stderr = nullptr) {
    const std::string tag = disable_bindless ? "nb" : "fnb";
    const std::string out_p = conf_tmp_dir() + "/nobind_m4_" + tag + ".bin";
    const std::string err_p = conf_tmp_dir() + "/nobind_m4_" + tag + ".err";
    std::vector<std::string> env_s;
    for (char** ep = environ; ep && *ep; ++ep) {
        std::string e(*ep);
        if (e.rfind("SMRAST_DISABLE_BINDLESS=", 0) == 0 || e.rfind("SMRAST_STRICT_NO_DROP=", 0) == 0 ||
            e.rfind("SMRAST_ICD_TELEMETRY_FILE=", 0) == 0 || e.rfind("SMRAST_PIPE_STATS=", 0) == 0) continue;
        env_s.push_back(std::move(e));
    }
    if (disable_bindless) env_s.push_back("SMRAST_DISABLE_BINDLESS=1");
    env_s.push_back("SMRAST_STRICT_NO_DROP=1");
    if (pipe_stats) env_s.push_back("SMRAST_PIPE_STATS=1");
    std::vector<char*> envp;
    for (auto& e : env_s) envp.push_back(const_cast<char*>(e.c_str()));
    envp.push_back(nullptr);
    char self_p[] = "/proc/self/exe";
    std::string gpu_s = std::to_string(gpu_index);
    char* argv[] = {self_p, const_cast<char*>(flag), const_cast<char*>(sw_icd.c_str()),
                    const_cast<char*>(gpu_s.c_str()), const_cast<char*>(out_p.c_str()), nullptr};
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_t* fap = nullptr;
    if (out_stderr) {
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_addopen(&fa, 2, err_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        fap = &fa;
    }
    pid_t pid = -1;
    int st = 0;
    int rc = posix_spawn(&pid, self_p, fap, nullptr, argv, envp.data());
    if (fap) posix_spawn_file_actions_destroy(&fa);
    if (rc != 0 || pid <= 0) return false;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (out_stderr) {
        std::ifstream efs(err_p, std::ios::binary);
        out_stderr->assign((std::istreambuf_iterator<char>(efs)), std::istreambuf_iterator<char>());
        std::remove(err_p.c_str());
    }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        std::printf("[nobind-mode4] child(%s) failed status=%d -> FAIL\n", tag.c_str(), st);
        std::remove(out_p.c_str());
        return false;
    }
    std::ifstream ifs(out_p, std::ios::binary);
    out_rgba.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::remove(out_p.c_str());
    return true;
}

static bool check_nobind_mode4(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    std::vector<uint8_t> hw, sw_bl, sw_nb, sw_fnb;
    if (!render_nobind_m4_on_icd(hw_icd, gpu_index, hw, false)) return false;
    if (!render_nobind_m4_on_icd(sw_icd, gpu_index, sw_bl, false)) return false;
    if (!spawn_nobind_child("--child-nobind-mode4", sw_icd, gpu_index, true, false, sw_nb)) return false;
    // C8b: bindless=on + short UBO range (16 < min_bytes=32) forces sm_pack_bindless_mat_entry=false -> force_nobind=true
    std::string fnb_err;
    if (!spawn_nobind_child("--child-force-nobind-mode4", sw_icd, gpu_index, false, true, sw_fnb, &fnb_err)) return false;
    const bool fnb_fired = (fnb_err.find("FS_M4_NOBIND") != std::string::npos);
    if (sw_nb.size() != hw.size() || sw_fnb.size() != hw.size()) return false;
    int max_bl = 0, max_nb = 0, max_fnb = 0; size_t nz = 0;
    for (size_t i = 0; i < hw.size(); ++i) {
        max_bl  = std::max(max_bl,  std::abs((int)hw[i] - (int)sw_bl[i]));
        max_nb  = std::max(max_nb,  std::abs((int)hw[i] - (int)sw_nb[i]));
        max_fnb = std::max(max_fnb, std::abs((int)hw[i] - (int)sw_fnb[i]));
        if ((i % 4u) == 0u && sw_nb[i] > 30u) ++nz;
    }
    const bool ok = (max_bl <= 1 && max_nb <= 1 && max_fnb <= 1 && fnb_fired && nz > 200u);
    std::printf("[nobind-mode4] max_err_bl=%d max_err_nb=%d max_err_fnb=%d fnb_fired=%d lit_px=%zu -> %s\n",
                max_bl, max_nb, max_fnb, (int)fnb_fired, nz, ok ? "PASS" : "FAIL");
    return ok;
}


static bool check_f16_blit_k4_rna(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    constexpr uint32_t W = 256u, H = 128u, mips = 9u;
    std::vector<uint16_t> init(W * H * 4u);
    uint32_t rng = 0x12345678u;
    auto rn = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (auto& x : init) {
        uint32_t r = rn();
        x = static_cast<uint16_t>(((r >> 31) << 15) | ((r % 31u) << 10) | (r & 1023u));
    }
    auto run = [&](const std::string& icd, std::vector<uint16_t>& out, uint32_t& vendor_id) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        vendor_id = ctx.vendor_id;
        bool ok = false;
        VkImage img{}; VkDeviceMemory im{}; VkBuffer sb{}; VkDeviceMemory sbm{};
        VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R16G16B16A16_SFLOAT, {W, H, 1}, mips, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE,
                0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &img) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &im) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, img, im, 0) != VK_SUCCESS) break;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, init.size() * 2ull,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &sb) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, sb, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &sbm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, sb, sbm, 0) != VK_SUCCESS) break;
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, sbm, 0, init.size() * 2ull, 0, &p) != VK_SUCCESS) break;
            std::memcpy(p, init.data(), init.size() * 2ull);
            ctx.UnmapMemory(ctx.dev, sbm);
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyBufferToImage(cb, sb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            for (uint32_t m = 0; m + 1u < mips; ++m) {
                uint32_t sw = std::max(1u, W >> m), sh = std::max(1u, H >> m);
                uint32_t dw = std::max(1u, W >> (m + 1u)), dh = std::max(1u, H >> (m + 1u));
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1};
                b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
                VkImageBlit bl{{VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1}, {{0, 0, 0}, {(int)sw, (int)sh, 1}},
                               {VK_IMAGE_ASPECT_COLOR_BIT, m + 1u, 0, 1}, {{0, 0, 0}, {(int)dw, (int)dh, 1}}};
                ctx.CmdBlitImage(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_LINEAR);
            }
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mips - 1u, 1, 0, 1};
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            size_t off = 0;
            for (uint32_t m = 1u; m < mips; ++m) {
                uint32_t dw = std::max(1u, W >> m), dh = std::max(1u, H >> m);
                bic = {off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1}, {0, 0, 0}, {dw, dh, 1}};
                ctx.CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sb, 1, &bic);
                off += static_cast<size_t>(dw) * dh * 8ull;
            }
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            if (ctx.MapMemory(ctx.dev, sbm, 0, off, 0, &p) != VK_SUCCESS) break;
            out.resize(off / 2ull);
            std::memcpy(out.data(), p, off);
            ctx.UnmapMemory(ctx.dev, sbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (sb) ctx.DestroyBuffer(ctx.dev, sb, nullptr);
        if (sbm) ctx.FreeMemory(ctx.dev, sbm, nullptr);
        if (img) ctx.DestroyImage(ctx.dev, img, nullptr);
        if (im) ctx.FreeMemory(ctx.dev, im, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint16_t> hw, sw;
    uint32_t hv = 0, sv = 0;
    if (!run(hw_icd, hw, hv) || !run(sw_icd, sw, sv) || hw.size() != sw.size()) return false;
    size_t diff = 0, nz_diff = 0;
    for (size_t i = 0; i < hw.size(); ++i) {
        if (hw[i] != sw[i]) {
            ++diff;
            if (!((hw[i] & 0x7FFFu) == 0u && (sw[i] & 0x7FFFu) == 0u)) ++nz_diff;
        }
    }
    const bool pass = (hv == 0x10DEu) ? (nz_diff == 0u) : (nz_diff <= hw.size() / 10u);
    std::printf("[f16-blit-k4-rna] diff=%zu nz_diff=%zu/%zu vendor=0x%x -> %s\n", diff, nz_diff, hw.size(), hv, pass ? "PASS" : "FAIL");
    return pass;
}

static bool check_unorm8_int8_blend(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    const char* vs_src = R"(#version 460
void main(){ vec2 p[3]=vec2[](vec2(-1,-1),vec2(3,-1),vec2(-1,3)); gl_Position=vec4(p[gl_VertexIndex],0,1); })";
    const char* fs_src = R"(#version 460
layout(push_constant) uniform PC { uint k; };
layout(location=0) out vec4 o;
uint h(uint x){ x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16; return x; }
void main(){
    uint s = h(uint(gl_FragCoord.x)*1973u + uint(gl_FragCoord.y)*9277u + k*26699u);
    o = vec4(float(h(s+1u)&0xFFFFu)/65535.0, float(h(s+2u)&0xFFFFu)/65535.0,
             float(h(s+3u)&0xFFFFu)/65535.0, float(h(s+4u)&0xFFFFu)/65535.0 * 0.25);
})";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 128u, H = 128u, L = 32u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out, uint32_t& vendor_id) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        vendor_id = ctx.vendor_id;
        bool ok = false;
        VkImage img{}; VkDeviceMemory im{}; VkImageView iv{}; VkBuffer db{}; VkDeviceMemory dbm{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkShaderModule vm{}, fm{}; VkPipelineLayout pl{};
        VkPipeline pipe{}; VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE,
                0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &img) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &im) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, img, im, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &ivci, nullptr, &iv) != VK_SUCCESS) break;
            VkAttachmentDescription ad{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference ar{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ar, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &iv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo vci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4, vs.data()};
            VkShaderModuleCreateInfo fci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vci, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &fci, nullptr, &fm) != VK_SUCCESS) break;
            VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0, 0, (float)W, (float)H, 0, 1}; VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, 0, 0, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, 0, 0, 0, 0, 1};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState ba{VK_TRUE, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, 0xFu};
            VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, 0, VK_LOGIC_OP_COPY, 1, &ba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbs, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &db) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, db, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &dbm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, db, dbm, 0) != VK_SUCCESS) break;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue cv{{{0.0f, 0.0f, 0.0f, 0.0f}}};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            for (uint32_t k = 0; k < L; ++k) {
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &k);
                ctx.CmdDraw(cb, 3, 1, 0, 0);
            }
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, db, 1, &bic);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, dbm, 0, W * H * 4ull, 0, &p) != VK_SUCCESS) break;
            out.resize(W * H * 4ull);
            std::memcpy(out.data(), p, out.size());
            ctx.UnmapMemory(ctx.dev, dbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (db) ctx.DestroyBuffer(ctx.dev, db, nullptr);
        if (dbm) ctx.FreeMemory(ctx.dev, dbm, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (img) ctx.DestroyImage(ctx.dev, img, nullptr);
        if (im) ctx.FreeMemory(ctx.dev, im, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint8_t> hw, sw;
    uint32_t hv = 0, sv = 0;
    if (!run(hw_icd, hw, hv) || !run(sw_icd, sw, sv) || hw.size() != sw.size()) return false;
    size_t diff = 0; int max_e = 0;
    for (size_t i = 0; i < hw.size(); ++i) {
        int d = std::abs((int)hw[i] - (int)sw[i]);
        if (d) { ++diff; if (d > max_e) max_e = d; }
    }
    const bool pass = (hv == 0x10DEu) ? (diff == 0u) : (max_e <= 3);
    std::printf("[unorm8-int8-blend] diff=%zu/%zu max_err=%d vendor=0x%x -> %s\n", diff, hw.size(), max_e, hv, pass ? "PASS" : "FAIL");
    return pass;
}

static bool check_ipa_nopersp_rtz(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    const char* vs_src = R"(#version 460
layout(location=0) noperspective out vec2 v_uv;
void main(){
    vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    vec2 uv[3] = vec2[](vec2(0.00137, -0.00291), vec2(2.00137, -0.00291), vec2(0.00137, 1.99709));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
    v_uv = uv[gl_VertexIndex];
})";
    const char* fs_src = R"(#version 460
layout(location=0) noperspective in vec2 v_uv;
layout(location=0) out uvec2 o;
void main(){ o = floatBitsToUint(v_uv); })";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 256u, H = 128u;
    auto run = [&](const std::string& icd, std::vector<uint32_t>& out, uint32_t& vendor_id) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        vendor_id = ctx.vendor_id;
        bool ok = false;
        VkImage img{}; VkDeviceMemory im{}; VkImageView iv{}; VkBuffer db{}; VkDeviceMemory dbm{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkShaderModule vm{}, fm{}; VkPipelineLayout pl{};
        VkPipeline pipe{}; VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R32G32_UINT, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE,
                0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &img) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &im) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, img, im, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R32G32_UINT, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &ivci, nullptr, &iv) != VK_SUCCESS) break;
            VkAttachmentDescription ad{0, VK_FORMAT_R32G32_UINT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference ar{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ar, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &iv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo vci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4, vs.data()};
            VkShaderModuleCreateInfo fci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vci, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &fci, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0, 0, (float)W, (float)H, 0, 1}; VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, 0, 0, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, 0, 0, 0, 0, 1};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState ba{VK_FALSE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xFu};
            VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, 0, VK_LOGIC_OP_COPY, 1, &ba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbs, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 8ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &db) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, db, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &dbm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, db, dbm, 0) != VK_SUCCESS) break;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue cv{};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdDraw(cb, 3, 1, 0, 0);
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, db, 1, &bic);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, dbm, 0, W * H * 8ull, 0, &p) != VK_SUCCESS) break;
            out.resize(W * H * 2ull);
            std::memcpy(out.data(), p, W * H * 8ull);
            ctx.UnmapMemory(ctx.dev, dbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (db) ctx.DestroyBuffer(ctx.dev, db, nullptr);
        if (dbm) ctx.FreeMemory(ctx.dev, dbm, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (img) ctx.DestroyImage(ctx.dev, img, nullptr);
        if (im) ctx.FreeMemory(ctx.dev, im, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint32_t> hw, sw;
    uint32_t hv = 0, sv = 0;
    if (!run(hw_icd, hw, hv) || !run(sw_icd, sw, sv) || hw.size() != sw.size()) return false;
    size_t diff = 0;
    for (size_t i = 0; i < hw.size(); ++i) if (hw[i] != sw[i]) ++diff;
    const bool pass = (hv == 0x10DEu) ? (diff == 0u) : (diff <= hw.size() / 2u);
    std::printf("[ipa-nopersp-rtz] diff=%zu/%zu vendor=0x%x -> %s\n", diff, hw.size(), hv, pass ? "PASS" : "FAIL");
    return pass;
}


static bool check_op_copy_logical_bda(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    const char* vs_src = R"(#version 460
void main() {
    vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
})";
    const char* fs_src = R"(#version 460
#extension GL_EXT_buffer_reference : require
struct Item { vec4 a; uint b; };
layout(buffer_reference, std430) readonly buffer ItemBuf { Item items[]; };
layout(push_constant) uniform PC { ItemBuf ptr; } pc;
layout(location = 0) out vec4 o;
void main() {
    uint idx = (uint(gl_FragCoord.x) + uint(gl_FragCoord.y) * 2u) & 3u;
    Item it = pc.ptr.items[idx];
    o = vec4(clamp(it.a.rgb + vec3(float(it.b) * 0.05), 0.0, 1.0), 1.0);
})";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs)) return false;
    {
        const std::string gp = conf_tmp_dir() + "/opcl_bda.frag";
        const std::string sp = conf_tmp_dir() + "/opcl_bda.frag.spv";
        { std::ofstream o(gp); o << fs_src; }
        std::string cmd = "glslangValidator --target-env vulkan1.3 -V " + gp + " -o " + sp + " >/dev/null 2>&1";
        int rc = std::system(cmd.c_str());
        if (rc != 0) { std::remove(gp.c_str()); return false; }
        std::ifstream f(sp, std::ios::binary | std::ios::ate);
        size_t sz = (size_t)f.tellg(); f.seekg(0);
        fs.resize(sz / 4u); f.read((char*)fs.data(), (std::streamsize)sz);
        std::remove(gp.c_str()); std::remove(sp.c_str());
    }
    struct alignas(16) GpuItem { float a[4]; uint32_t b; uint32_t pad[3]; };
    GpuItem items[4] = {
        {{0.1f, 0.2f, 0.3f, 1.0f}, 1u, {}},
        {{0.4f, 0.5f, 0.2f, 1.0f}, 2u, {}},
        {{0.2f, 0.7f, 0.6f, 1.0f}, 3u, {}},
        {{0.6f, 0.1f, 0.8f, 1.0f}, 4u, {}},
    };
    constexpr uint32_t W = 32u, H = 32u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage img{}; VkDeviceMemory im{}; VkImageView iv{};
        VkBuffer bb{}, rb{}; VkDeviceMemory bbm{}, rbm{};
        void *bbp = nullptr, *rbp = nullptr;
        VkRenderPass rp{}; VkFramebuffer fb{}; VkShaderModule vm{}, fm{};
        VkPipelineLayout pl{}; VkPipeline pipe{}; VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            if (!ctx.GetBufferDeviceAddress) break;
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &img) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &im) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, img, im, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) != VK_SUCCESS) break;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sizeof(items),
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &bb) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, bb, &mr);
            VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &bbm) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, bb, bbm, 0) != VK_SUCCESS) break;
            if (ctx.MapMemory(ctx.dev, bbm, 0, sizeof(items), 0, &bbp) != VK_SUCCESS) break;
            std::memcpy(bbp, items, sizeof(items));
            VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, bb};
            uint64_t bda = ctx.GetBufferDeviceAddress(ctx.dev, &dai);
            bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &rb) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, rb, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &rbm) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, rb, rbm, 0) != VK_SUCCESS) break;
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4ull, 0, &rbp) != VK_SUCCESS) break;
            VkAttachmentDescription ad{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference ar{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ar};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sd};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &iv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fci, nullptr, &fb) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo smv{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size()*4, vs.data()};
            VkShaderModuleCreateInfo smf{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size()*4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &smv, nullptr, &vm) != VK_SUCCESS || ctx.CreateShaderModule(ctx.dev, &smf, nullptr, &fm) != VK_SUCCESS) break;
            VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo stg[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stg, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbci, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue cv{}; VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8, &bda);
            ctx.CmdDraw(cb, 3, 1, 0, 0);
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy rbc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &rbc);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.DeviceWaitIdle(ctx.dev) != VK_SUCCESS) break;
            out.assign((const uint8_t*)rbp, (const uint8_t*)rbp + W * H * 4ull);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (bb) ctx.DestroyBuffer(ctx.dev, bb, nullptr);
        if (bbm) ctx.FreeMemory(ctx.dev, bbm, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (img) ctx.DestroyImage(ctx.dev, img, nullptr);
        if (im) ctx.FreeMemory(ctx.dev, im, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint8_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw) || hw.size() != sw.size()) {
        std::printf("[op-copy-logical-bda] execution failed -> FAIL\n");
        return false;
    }
    int max_e = 0; size_t nz = 0;
    for (size_t i = 0; i < hw.size(); ++i) {
        max_e = std::max(max_e, std::abs((int)hw[i] - (int)sw[i]));
        if ((i % 4u) == 0u && sw[i] > 20u) ++nz;
    }
    const bool pass = (max_e == 0 && nz == W * H);
    std::printf("[op-copy-logical-bda] max_err=%d lit_px=%zu/%u -> %s\n", max_e, nz, W * H, pass ? "PASS" : "FAIL");
    return pass;
}


static bool check_high_varying_loc16(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Regression for SM_MAX_VARYINGS 15 -> 31 (Mingmo UE5 Pipelines #8/#9/#10 using location 15 & 16):
    // VS emits varyings at locations 0, 14, 15, 16, 17 (stride = 19 > 16); FS packs all of them into RGBA8.
    const char* vs_src = R"(#version 460
layout(location=0)  out vec4 v0;
layout(location=14) out vec4 v14;
layout(location=15) out vec4 v15;
layout(location=16) out vec4 v16;
layout(location=17) out vec4 v17;
void main() {
    vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
    vec2 uv = p[gl_VertexIndex] * 0.5 + 0.5;
    v0  = vec4(uv.x, uv.y, 0.25, 1.0);
    v14 = vec4(0.10, 0.20, 0.30, 0.40);
    v15 = vec4(0.50 * uv.x, 0.25 * uv.y, 0.125, 1.0);
    v16 = vec4(0.25 * uv.y, 0.50 * uv.x, 0.375, 1.0);
    v17 = vec4(0.15, 0.20, 0.25, 1.0);
})";
    const char* fs_src = R"(#version 460
layout(location=0)  in vec4 v0;
layout(location=14) in vec4 v14;
layout(location=15) in vec4 v15;
layout(location=16) in vec4 v16;
layout(location=17) in vec4 v17;
layout(location=0) out vec4 o_col;
void main() {
    o_col = vec4(
        clamp(v15.x + v16.x + v17.x, 0.0, 1.0),
        clamp(v15.y + v16.y + v17.y, 0.0, 1.0),
        clamp(v0.z  + v14.z + v15.z + v16.z, 0.0, 1.0),
        1.0);
})";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage img{}; VkDeviceMemory im{}; VkImageView iv{}; VkBuffer db{}; VkDeviceMemory dbm{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkShaderModule vm{}, fm{}; VkPipelineLayout pl{};
        VkPipeline pipe{}; VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE,
                0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &img) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &im) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, img, im, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &ivci, nullptr, &iv) != VK_SUCCESS) break;
            VkAttachmentDescription ad{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference ar{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ar, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &iv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo vci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4, vs.data()};
            VkShaderModuleCreateInfo fci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vci, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &fci, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkViewport vp{0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState cba{VK_FALSE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xFu};
            VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cb_st, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &db) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, db, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &dbm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, db, dbm, 0) != VK_SUCCESS) break;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue cv{};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdDraw(cb, 3, 1, 0, 0);
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, db, 1, &bic);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, dbm, 0, W * H * 4ull, 0, &p) != VK_SUCCESS) break;
            out.resize(W * H * 4ull);
            std::memcpy(out.data(), p, W * H * 4ull);
            ctx.UnmapMemory(ctx.dev, dbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (db) ctx.DestroyBuffer(ctx.dev, db, nullptr);
        if (dbm) ctx.FreeMemory(ctx.dev, dbm, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (img) ctx.DestroyImage(ctx.dev, img, nullptr);
        if (im) ctx.FreeMemory(ctx.dev, im, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint8_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw) || hw.size() != sw.size()) return false;
    size_t max_err = 0, diff_px = 0, non_zero = 0;
    for (size_t i = 0; i < W * H; ++i) {
        if (hw[i * 4 + 0] > 0 || hw[i * 4 + 1] > 0) ++non_zero;
        size_t pe = 0;
        for (size_t c = 0; c < 4; ++c) {
            size_t e = (size_t)std::abs((int)hw[i * 4 + c] - (int)sw[i * 4 + c]);
            if (e > pe) pe = e;
        }
        if (pe > max_err) max_err = pe;
        if (pe > 1u) ++diff_px;
    }
    const bool pass = (non_zero == W * H) && (diff_px == 0u);
    std::printf("[high-varying-loc16] px=%zu/%u diff_gt1=%zu max_err=%zu -> %s\n",
                non_zero, W * H, diff_px, max_err, pass ? "PASS" : "FAIL");
    return pass;
}

static bool check_mesh_high_prim_budget(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Regression for ACS f1665 MeshEXT >500K-prim gs_vert_buf truncation:
    // Dispatch 5000 workgroups * 128 prims = 640,000 triangles (1.92M verts, narrow 2-vec4 stride).
    // Workgroup 4999 (prims 639,872..639,999) emits the visible full-screen triangle; earlier workgroups
    // emit offscreen triangles. Any cap <= 500K primitives drops WG 4999 completely!
    const char* ms_src = R"(#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
layout(triangles, max_vertices = 192, max_primitives = 128) out;
layout(location = 0) out vec4 v_col[];
void main() {
    SetMeshOutputsEXT(192u, 128u);
    uint lid = gl_LocalInvocationID.x;
    uint wg  = gl_WorkGroupID.x;
    for (uint i = 0u; i < 6u; ++i) {
        uint v = lid + i * 32u;
        vec4 pos = vec4(-10.0, -10.0, 0.5, 1.0);
        vec4 col = vec4(0.0, 0.0, 0.0, 1.0);
        if (wg == 4999u && v < 3u) {
            vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
            pos = vec4(p[v], 0.5, 1.0);
            col = vec4(0.25 + 0.5 * float(v == 1u), 0.75, 0.25 + 0.5 * float(v == 2u), 1.0);
        }
        gl_MeshVerticesEXT[v].gl_Position = pos;
        v_col[v] = col;
    }
    for (uint i = 0u; i < 4u; ++i) {
        uint p = lid + i * 32u;
        if (wg == 4999u && p == 127u) {
            gl_PrimitiveTriangleIndicesEXT[p] = uvec3(0u, 1u, 2u);
        } else {
            uint base = (p % 60u) * 3u + 3u;
            gl_PrimitiveTriangleIndicesEXT[p] = uvec3(base, base + 1u, base + 2u);
        }
    }
})";
    const char* fs_src = R"(#version 460
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o_col;
void main() { o_col = v_col; })";
    std::vector<uint32_t> ms, fs;
    if (!compile_glsl(ms_src, "mesh", ms) || !compile_glsl(fs_src, "frag", fs)) {
        std::printf("[mesh-high-prim-budget] SKIP (glslang mesh compile unavailable)\n");
        return true;
    }
    constexpr uint32_t W = 64u, H = 64u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out, bool& supported) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        supported = ctx.has_mesh && (ctx.CmdDrawMeshTasksEXT != nullptr);
        if (!supported) {
            ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
            return true;
        }
        bool ok = false;
        VkImage img{}; VkDeviceMemory im{}; VkImageView iv{}; VkBuffer db{}; VkDeviceMemory dbm{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkShaderModule mm{}, fm{}; VkPipelineLayout pl{};
        VkPipeline pipe{}; VkCommandPool cp{}; VkCommandBuffer cb{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE,
                0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &img) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &im) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, img, im, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &ivci, nullptr, &iv) != VK_SUCCESS) break;
            VkAttachmentDescription ad{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference ar{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ar, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &iv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, ms.size() * 4, ms.data()};
            VkShaderModuleCreateInfo fci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &mci, nullptr, &mm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &fci, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MESH_BIT_EXT, mm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkViewport vp{0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState cba{VK_FALSE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xFu};
            VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, nullptr, nullptr, nullptr, &vps, &rs, &ms_st, nullptr, &cb_st, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &db) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, db, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &dbm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, db, dbm, 0) != VK_SUCCESS) break;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue cv{};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdDrawMeshTasksEXT(cb, 5000u, 1u, 1u);
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, db, 1, &bic);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, dbm, 0, W * H * 4ull, 0, &p) != VK_SUCCESS) break;
            out.resize(W * H * 4ull);
            std::memcpy(out.data(), p, W * H * 4ull);
            ctx.UnmapMemory(ctx.dev, dbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (db) ctx.DestroyBuffer(ctx.dev, db, nullptr);
        if (dbm) ctx.FreeMemory(ctx.dev, dbm, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (mm) ctx.DestroyShaderModule(ctx.dev, mm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (img) ctx.DestroyImage(ctx.dev, img, nullptr);
        if (im) ctx.FreeMemory(ctx.dev, im, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint8_t> hw, sw;
    bool hw_sup = false, sw_sup = false;
    if (!run(hw_icd, hw, hw_sup) || !run(sw_icd, sw, sw_sup)) return false;
    if (!hw_sup || !sw_sup) {
        std::printf("[mesh-high-prim-budget] SKIP (hw_mesh=%d sw_mesh=%d)\n", (int)hw_sup, (int)sw_sup);
        return true;
    }
    size_t diff_px = 0, green_px = 0;
    for (size_t i = 0; i < W * H; ++i) {
        if (sw[i * 4 + 1] > 150u) ++green_px;
        size_t pe = 0;
        for (size_t c = 0; c < 4; ++c) pe = std::max<size_t>(pe, (size_t)std::abs((int)hw[i * 4 + c] - (int)sw[i * 4 + c]));
        if (pe > 1u) ++diff_px;
    }
    const bool pass = (green_px == W * H) && (diff_px == 0u);
    std::printf("[mesh-high-prim-budget] wg=5000(640K tris) green=%zu/%u diff_gt1=%zu -> %s\n",
                green_px, W * H, diff_px, pass ? "PASS" : "FAIL");
    return pass;
}

static bool check_desc_buffer_gfx_ubo_sampled(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
#ifndef VK_EXT_descriptor_buffer
    (void)hw_icd; (void)sw_icd; (void)gpu_index;
    std::printf("[desc-buffer-gfx-ubo-sampled] SKIP (header lacks VK_EXT_descriptor_buffer)\n");
    return true;
#else
    const char* vs_src = R"(#version 450
layout(set = 0, binding = 0) uniform Ubo {
    vec4 scale_off;
    vec4 tint;
} ubo;
layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_tint;
void main() {
    vec2 p[3] = vec2[](vec2(-0.85, -0.80), vec2(0.90, -0.70), vec2(-0.65, 0.85));
    vec2 u[3] = vec2[](vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0));
    vec2 xy = p[gl_VertexIndex] * ubo.scale_off.xy + ubo.scale_off.zw;
    gl_Position = vec4(xy, 0.4, 1.0);
    v_uv = u[gl_VertexIndex];
    v_tint = ubo.tint;
})";
    const char* fs_src = R"(#version 450
layout(set = 0, binding = 1) uniform sampler2D u_tex;
layout(set = 0, binding = 2) buffer OutSsbo {
    uint live_cnt;
    uint px_xor;
} out_sb;
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_tint;
layout(location = 0) out vec4 o_col;
void main() {
    if (gl_FragCoord.x >= 24.0 && gl_FragCoord.x < 32.0) discard;
    vec4 t = texture(u_tex, v_uv);
    uint px = uint(gl_FragCoord.x) + uint(gl_FragCoord.y) * 64u;
    atomicAdd(out_sb.live_cnt, 1u);
    atomicXor(out_sb.px_xor, (px * 2654435761u) ^ uint(t.r * 255.0 + 0.5));
    o_col = vec4(clamp(t.rgb * v_tint.rgb + vec3(0.08, 0.04, 0.02), 0.0, 1.0), 1.0);
})";
    const char* cs_src = R"(#version 450
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) buffer CompOut {
    uint vals[16];
} co;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < 16u) co.vals[i] = (i + 1u) * 0x10203u ^ 0x5A5A5A5Au;
})";
    std::vector<uint32_t> vs, fs, cs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs) || !compile_glsl(cs_src, "comp", cs)) {
        std::fprintf(stderr, "[desc-buffer-gfx-ubo-sampled] FAIL: shader compile error\n");
        return false;
    }
    constexpr uint32_t W = 64u, H = 64u;
    struct Res {
        std::vector<uint8_t> rgba;
        uint32_t live_cnt = 0u, px_xor = 0u;
        uint32_t comp_vals[16]{};
        uint32_t max_bindings = 0u;
    };
    auto align_up = [](VkDeviceSize v, VkDeviceSize a) -> VkDeviceSize {
        return (a <= 1u) ? v : ((v + a - 1u) / a) * a;
    };
    auto run = [&](const std::string& icd, Res& out, bool& supported) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        ctx.want_desc_buf = true;
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        supported = ctx.has_descriptor_buffer && ctx.has_bda &&
                    ctx.GetDescriptorSetLayoutSizeEXT && ctx.GetDescriptorSetLayoutBindingOffsetEXT &&
                    ctx.GetDescriptorEXT && ctx.CmdBindDescriptorBuffersEXT &&
                    ctx.CmdSetDescriptorBufferOffsetsEXT && ctx.GetBufferDeviceAddress;
        if (!supported) {
            ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
            return true;
        }
        out.max_bindings = ctx.db_props.maxDescriptorBufferBindings;
        bool ok = false;
        VkImage rt_img{}, tex_img{}; VkDeviceMemory rt_mem{}, tex_mem{};
        VkImageView rt_iv{}, tex_iv{}; VkSampler samp{};
        VkBuffer ubo_b{}, fs_sb{}, cs_sb{}, db_b{}, stg_tex{}, rb_b{};
        VkDeviceMemory ubo_m{}, fs_sm{}, cs_sm{}, db_m{}, stg_tm{}, rb_m{};
        VkDescriptorSetLayout gfx_dsl{}, cs_dsl{};
        VkPipelineLayout gfx_pl{}, cs_pl{};
        VkRenderPass rp{}; VkFramebuffer fb{};
        VkShaderModule vm{}, fm{}, cm{};
        VkPipeline gfx_pipe{}, cs_pipe{};
        VkCommandPool cp{}; VkCommandBuffer cb{};
        auto mk_buf = [&](VkDeviceSize sz, VkBufferUsageFlags u, bool need_bda, VkBuffer& b, VkDeviceMemory& m, void** mp) -> bool {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
            VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, need_bda ? &afi : nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, b, m, 0) != VK_SUCCESS) return false;
            if (mp && ctx.MapMemory(ctx.dev, m, 0, sz, 0, mp) != VK_SUCCESS) return false;
            return true;
        };
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &rt_img) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, rt_img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &rt_mem) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, rt_img, rt_mem, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, rt_img, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &ivci, nullptr, &rt_iv) != VK_SUCCESS) break;

            VkImageCreateInfo tci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {4u, 4u, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
            if (ctx.CreateImage(ctx.dev, &tci, nullptr, &tex_img) != VK_SUCCESS) break;
            ctx.GetImageMemoryRequirements(ctx.dev, tex_img, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &tex_mem) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, tex_img, tex_mem, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo tivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, tex_img, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &tivci, nullptr, &tex_iv) != VK_SUCCESS) break;
            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
                VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_NEVER, 0.0f, 0.0f,
                VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, VK_FALSE};
            if (ctx.CreateSampler(ctx.dev, &sci, nullptr, &samp) != VK_SUCCESS) break;

            void *ubo_p = nullptr, *fs_sp = nullptr, *cs_sp = nullptr, *tex_p = nullptr, *rb_p = nullptr;
            if (!mk_buf(256u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true, ubo_b, ubo_m, &ubo_p)) break;
            if (!mk_buf(256u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true, fs_sb, fs_sm, &fs_sp)) break;
            if (!mk_buf(256u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true, cs_sb, cs_sm, &cs_sp)) break;
            if (!mk_buf(4u * 4u * 4u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, stg_tex, stg_tm, &tex_p)) break;
            if (!mk_buf(W * H * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, rb_b, rb_m, &rb_p)) break;

            float ubo_data[8] = {0.95f, 0.90f, 0.04f, -0.02f, 0.85f, 0.90f, 0.75f, 1.0f};
            std::memcpy(ubo_p, ubo_data, sizeof(ubo_data));
            std::memset(fs_sp, 0, 256u);
            std::memset(cs_sp, 0, 256u);
            uint8_t* tp = reinterpret_cast<uint8_t*>(tex_p);
            for (uint32_t y = 0; y < 4u; ++y) {
                for (uint32_t x = 0; x < 4u; ++x) {
                    size_t i = (y * 4u + x) * 4u;
                    bool chk = ((x + y) & 1u) != 0u;
                    tp[i + 0] = chk ? 220u : 40u;
                    tp[i + 1] = chk ? 80u  : 200u;
                    tp[i + 2] = (uint8_t)(40u + x * 45u + y * 15u);
                    tp[i + 3] = 255u;
                }
            }

            VkDescriptorSetLayoutBinding gb[3]{
                {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
                {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo gdci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 3u, gb};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &gdci, nullptr, &gfx_dsl) != VK_SUCCESS) break;
            VkDescriptorSetLayoutBinding cb0{0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo cdci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 1u, &cb0};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &cdci, nullptr, &cs_dsl) != VK_SUCCESS) break;

            VkDeviceSize g_sz = 0, c_sz = 0, g_off0 = 0, g_off1 = 0, g_off2 = 0, c_off0 = 0;
            ctx.GetDescriptorSetLayoutSizeEXT(ctx.dev, gfx_dsl, &g_sz);
            ctx.GetDescriptorSetLayoutSizeEXT(ctx.dev, cs_dsl, &c_sz);
            ctx.GetDescriptorSetLayoutBindingOffsetEXT(ctx.dev, gfx_dsl, 0u, &g_off0);
            ctx.GetDescriptorSetLayoutBindingOffsetEXT(ctx.dev, gfx_dsl, 1u, &g_off1);
            ctx.GetDescriptorSetLayoutBindingOffsetEXT(ctx.dev, gfx_dsl, 2u, &g_off2);
            ctx.GetDescriptorSetLayoutBindingOffsetEXT(ctx.dev, cs_dsl, 0u, &c_off0);
            VkDeviceSize db_align = std::max<VkDeviceSize>(ctx.db_props.descriptorBufferOffsetAlignment, 64u);
            VkDeviceSize cs_set_off = align_up(std::max<VkDeviceSize>(g_sz, 64u), db_align);
            VkDeviceSize db_total = cs_set_off + align_up(std::max<VkDeviceSize>(c_sz, 64u), db_align);

            void* db_p = nullptr;
            if (!mk_buf(db_total,
                        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                        VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                        true, db_b, db_m, &db_p)) break;
            std::memset(db_p, 0, (size_t)db_total);
            auto get_bda = [&](VkBuffer b) -> VkDeviceAddress {
                VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b};
                return ctx.GetBufferDeviceAddress(ctx.dev, &ai);
            };
            uint8_t* db_u8 = reinterpret_cast<uint8_t*>(db_p);
            {
                VkDescriptorAddressInfoEXT dai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, get_bda(ubo_b), 256u, VK_FORMAT_UNDEFINED};
                VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, nullptr, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, {}};
                gi.data.pUniformBuffer = &dai;
                ctx.GetDescriptorEXT(ctx.dev, &gi, ctx.db_props.uniformBufferDescriptorSize, db_u8 + g_off0);
            }
            {
                VkDescriptorImageInfo ii{samp, tex_iv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, nullptr, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, {}};
                gi.data.pCombinedImageSampler = &ii;
                ctx.GetDescriptorEXT(ctx.dev, &gi, ctx.db_props.combinedImageSamplerDescriptorSize, db_u8 + g_off1);
            }
            {
                VkDescriptorAddressInfoEXT dai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, get_bda(fs_sb), 256u, VK_FORMAT_UNDEFINED};
                VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, nullptr, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, {}};
                gi.data.pStorageBuffer = &dai;
                ctx.GetDescriptorEXT(ctx.dev, &gi, ctx.db_props.storageBufferDescriptorSize, db_u8 + g_off2);
            }
            {
                VkDescriptorAddressInfoEXT dai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, get_bda(cs_sb), 256u, VK_FORMAT_UNDEFINED};
                VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, nullptr, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, {}};
                gi.data.pStorageBuffer = &dai;
                ctx.GetDescriptorEXT(ctx.dev, &gi, ctx.db_props.storageBufferDescriptorSize, db_u8 + cs_set_off + c_off0);
            }

            VkPipelineLayoutCreateInfo gplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &gfx_dsl, 0, nullptr};
            VkPipelineLayoutCreateInfo cplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &cs_dsl, 0, nullptr};
            if (ctx.CreatePipelineLayout(ctx.dev, &gplci, nullptr, &gfx_pl) != VK_SUCCESS ||
                ctx.CreatePipelineLayout(ctx.dev, &cplci, nullptr, &cs_pl) != VK_SUCCESS) break;

            VkAttachmentDescription ad{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference ar{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ar};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sd};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &rt_iv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            VkShaderModuleCreateInfo vci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size()*4, vs.data()};
            VkShaderModuleCreateInfo fci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size()*4, fs.data()};
            VkShaderModuleCreateInfo cci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, cs.size()*4, cs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vci, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &fci, nullptr, &fm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &cci, nullptr, &cm) != VK_SUCCESS) break;

            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkViewport vp{0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState cba{VK_FALSE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xFu};
            VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr,
                VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms_st, nullptr, &cb_st, nullptr, gfx_pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &gfx_pipe) != VK_SUCCESS) break;

            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr,
                VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cm, "main"},
                cs_pl};
            if (ctx.CreateComputePipelines(ctx.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &cs_pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo pl_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &pl_ci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            if (ctx.BeginCommandBuffer(cb, &cbi) != VK_SUCCESS) break;

            VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                tex_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {4u, 4u, 1}};
            ctx.CmdCopyBufferToImage(cb, stg_tex, tex_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                tex_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);

            VkDescriptorBufferBindingInfoEXT dbi{VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr,
                get_bda(db_b),
                VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT};
            ctx.CmdBindDescriptorBuffersEXT(cb, 1u, &dbi);
            uint32_t buf_idx0 = 0u;
            ctx.CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_pl, 0u, 1u, &buf_idx0, &cs_set_off);

            VkClearValue cv{}; cv.color.float32[0] = 0.0f; cv.color.float32[1] = 0.0f; cv.color.float32[2] = 0.0f; cv.color.float32[3] = 1.0f;
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
            ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
            VkDeviceSize zero_off = 0u;
            ctx.CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pl, 0u, 1u, &buf_idx0, &zero_off);
            ctx.CmdDraw(cb, 3u, 1u, 0u, 0u);
            ctx.CmdEndRenderPass(cb);

            VkBufferImageCopy rbic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, rt_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_b, 1, &rbic);

            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_pipe);
            ctx.CmdDispatch(cb, 1u, 1u, 1u);

            if (ctx.EndCommandBuffer(cb) != VK_SUCCESS) break;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
                ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;

            out.rgba.resize(W * H * 4u);
            std::memcpy(out.rgba.data(), rb_p, W * H * 4u);
            const uint32_t* fsu = reinterpret_cast<const uint32_t*>(fs_sp);
            out.live_cnt = fsu[0];
            out.px_xor   = fsu[1];
            std::memcpy(out.comp_vals, cs_sp, sizeof(out.comp_vals));
            ok = true;
        } while (false);

        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (cs_pipe) ctx.DestroyPipeline(ctx.dev, cs_pipe, nullptr);
        if (gfx_pipe) ctx.DestroyPipeline(ctx.dev, gfx_pipe, nullptr);
        if (cm) ctx.DestroyShaderModule(ctx.dev, cm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (cs_pl) ctx.DestroyPipelineLayout(ctx.dev, cs_pl, nullptr);
        if (gfx_pl) ctx.DestroyPipelineLayout(ctx.dev, gfx_pl, nullptr);
        if (cs_dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, cs_dsl, nullptr);
        if (gfx_dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, gfx_dsl, nullptr);
        if (rb_b) ctx.DestroyBuffer(ctx.dev, rb_b, nullptr);
        if (rb_m) ctx.FreeMemory(ctx.dev, rb_m, nullptr);
        if (stg_tex) ctx.DestroyBuffer(ctx.dev, stg_tex, nullptr);
        if (stg_tm) ctx.FreeMemory(ctx.dev, stg_tm, nullptr);
        if (db_b) ctx.DestroyBuffer(ctx.dev, db_b, nullptr);
        if (db_m) ctx.FreeMemory(ctx.dev, db_m, nullptr);
        if (cs_sb) ctx.DestroyBuffer(ctx.dev, cs_sb, nullptr);
        if (cs_sm) ctx.FreeMemory(ctx.dev, cs_sm, nullptr);
        if (fs_sb) ctx.DestroyBuffer(ctx.dev, fs_sb, nullptr);
        if (fs_sm) ctx.FreeMemory(ctx.dev, fs_sm, nullptr);
        if (ubo_b) ctx.DestroyBuffer(ctx.dev, ubo_b, nullptr);
        if (ubo_m) ctx.FreeMemory(ctx.dev, ubo_m, nullptr);
        if (samp) ctx.DestroySampler(ctx.dev, samp, nullptr);
        if (tex_iv) ctx.DestroyImageView(ctx.dev, tex_iv, nullptr);
        if (tex_img) ctx.DestroyImage(ctx.dev, tex_img, nullptr);
        if (tex_mem) ctx.FreeMemory(ctx.dev, tex_mem, nullptr);
        if (rt_iv) ctx.DestroyImageView(ctx.dev, rt_iv, nullptr);
        if (rt_img) ctx.DestroyImage(ctx.dev, rt_img, nullptr);
        if (rt_mem) ctx.FreeMemory(ctx.dev, rt_mem, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr);
        ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    Res hw{}, sw{};
    bool hw_sup = false, sw_sup = false;
    if (!run(hw_icd, hw, hw_sup) || !run(sw_icd, sw, sw_sup)) {
        std::fprintf(stderr, "[desc-buffer-gfx-ubo-sampled] FAIL: execution error\n");
        return false;
    }
    if (!hw_sup) {
        std::printf("[desc-buffer-gfx-ubo-sampled] SKIP (backend lacks VK_EXT_descriptor_buffer)\n");
        return true;
    }
    if (!sw_sup) {
        std::fprintf(stderr, "[desc-buffer-gfx-ubo-sampled] FAIL: HW supports VK_EXT_descriptor_buffer but SW ICD did not expose it\n");
        return false;
    }
    uint32_t px_diff = 0u, max_err = 0u, nonzero_px = 0u;
    for (uint32_t i = 0; i < W * H; ++i) {
        uint32_t d = 0u;
        for (uint32_t c = 0; c < 4u; ++c) {
            int diff = std::abs((int)hw.rgba[i*4+c] - (int)sw.rgba[i*4+c]);
            if ((uint32_t)diff > d) d = (uint32_t)diff;
        }
        if (d > max_err) max_err = d;
        if (d > 1u) ++px_diff;
        if (hw.rgba[i*4+0] || hw.rgba[i*4+1] || hw.rgba[i*4+2]) ++nonzero_px;
    }
    uint32_t comp_bad = 0u;
    for (uint32_t i = 0; i < 16u; ++i) {
        uint32_t exp = ((i + 1u) * 0x10203u) ^ 0x5A5A5A5Au;
        if (hw.comp_vals[i] != exp || sw.comp_vals[i] != exp) ++comp_bad;
    }
    const bool pass = (nonzero_px > 500u) && (px_diff == 0u) && (max_err <= 1u) &&
                      (hw.live_cnt == sw.live_cnt) && (hw.live_cnt == nonzero_px) &&
                      (hw.px_xor == sw.px_xor) && (comp_bad == 0u) &&
                      (sw.max_bindings <= hw.max_bindings);
    std::printf("[desc-buffer-gfx-ubo-sampled] max_bind(hw=%u,sw=%u) nz=%u px_diff=%u max_err=%u ssbo(hw=%u,sw=%u xor_eq=%d) comp_bad=%u -> %s\n",
                hw.max_bindings, sw.max_bindings, nonzero_px, px_diff, max_err,
                hw.live_cnt, sw.live_cnt, (int)(hw.px_xor == sw.px_xor), comp_bad, pass ? "PASS" : "FAIL");
    return pass;
#endif
}


static bool check_ro_depth_discard_m5(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Exercises Mode-5 read-only depth (dw=0, bl=0, fs_has_discard=1, dop=GEQUAL, stencil=ALWAYS/REPLACE):
    // Depth pre-cleared to 0.5. Draws 4 overlapping quads (36 verts total -> exceeds single-small threshold and exercises batched Mode-5 RO-depth):
    //   Draw 0: z=0.80 (>=0.5), full green (0,255,0), no discard
    //   Draw 1: z=0.60 (>=0.5, BELOW z=0.80!), red (255,0,0), discards left half (gl_FragCoord.x < 32)
    //     -> Under dw=0, Draw 1 MUST overwrite Draw 0 on right half (last draw order wins, NOT max depth!).
    //   Draw 2: z=0.30 (<0.5), blue (0,0,255) -> MUST fail GEQUAL vs 0.5 everywhere.
    //   Draw 3: z=0.70 (>=0.5), yellow (255,255,0), discards bottom half (gl_FragCoord.y >= 32) & left quarter (x < 16)
    //     -> Overwrites top-right & top-mid-left only!
    static const char* kVs = R"GLSL(#version 450
layout(push_constant) uniform PC { vec4 color; float z; uint mode; } pc;
layout(location = 0) out vec4 v_col;
layout(location = 1) flat out uint v_mode;
void main() {
    const vec2 pos[6] = vec2[6](
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0),
        vec2( 1.0, -1.0), vec2(1.0,  1.0), vec2(-1.0, 1.0)
    );
    uint vi = uint(gl_VertexIndex) % 6u;
    gl_Position = vec4(pos[vi], pc.z, 1.0);
    v_col = pc.color;
    v_mode = pc.mode;
}
)GLSL";
    static const char* kFs = R"GLSL(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 1) flat in uint v_mode;
layout(location = 0) out vec4 o_col;
void main() {
    if (v_mode == 1u && gl_FragCoord.x < 32.0) discard;
    if (v_mode == 3u && (gl_FragCoord.y >= 32.0 || gl_FragCoord.x < 16.0)) discard;
    o_col = v_col;
}
)GLSL";
    std::vector<uint32_t> vs_spv, fs_spv;
    if (!compile_glsl(kVs, "vert", vs_spv) || !compile_glsl(kFs, "frag", fs_spv)) return false;

    constexpr uint32_t W = 64u, H = 64u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out_rgba, std::vector<float>& out_dep) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage cim{}, dim{}; VkDeviceMemory cm{}, dm{}; VkImageView cv{}, dv{};
        VkBuffer rb{}, drb{}; VkDeviceMemory rbm{}, drbm{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm{}; VkPipeline pipe{}; VkCommandPool cp{};
        do {
            auto mk_img = [&](VkFormat fmt, VkImageUsageFlags u, VkImageAspectFlags a, VkImage& im, VkDeviceMemory& m, VkImageView& iv) {
                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {W, H, 1}, 1, 1,
                                      VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
                if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS) return false;
                if (ctx.BindImageMemory(ctx.dev, im, m, 0) != VK_SUCCESS) return false;
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {a, 0, 1, 0, 1}};
                return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
            };
            if (!mk_img(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, cim, cm, cv)) break;
            if (!mk_img(VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, dim, dm, dv)) break;

            auto mk_rb = [&](VkDeviceSize sz, VkBuffer& b, VkDeviceMemory& m) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
                if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS) return false;
                return ctx.BindBufferMemory(ctx.dev, b, m, 0) == VK_SUCCESS;
            };
            if (!mk_rb(W * H * 4u, rb, rbm) || !mk_rb(W * H * 4u, drb, drbm)) break;

            VkAttachmentDescription atts[2]{};
            atts[0].format = VK_FORMAT_R8G8B8A8_UNORM; atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
            atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; atts[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            atts[1].format = VK_FORMAT_D32_SFLOAT_S8_UINT; atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
            atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
            atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; atts[1].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sp{}; sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sp.colorAttachmentCount = 1; sp.pColorAttachments = &cref; sp.pDepthStencilAttachment = &dref;
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sp};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkImageView fvs[2] = {cv, dv};
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 2, fvs, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            struct Pc { float r, g, b, a, z; uint32_t mode; };
            VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Pc)};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo vci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs_spv.size() * 4u, vs_spv.data()};
            VkShaderModuleCreateInfo fci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_spv.size() * 4u, fs_spv.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vci, nullptr, &vm) != VK_SUCCESS) break;
            if (ctx.CreateShaderModule(ctx.dev, &fci, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo stg[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main"}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkViewport vp{0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_FALSE; ds.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
            ds.stencilTestEnable = VK_TRUE;
            VkStencilOpState sop{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xFFu, 0xFFu, 0x03u};
            ds.front = sop; ds.back = sop;
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stg, &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &cbci, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{}; VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue clear_v[2]{}; clear_v[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}}; clear_v[1].depthStencil = {0.5f, 0u};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, clear_v};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            // Draw 0 uses 420 verts (140 tris = 3 chunks of 64) + 3x60 verts (60 tris) = 200 tris across 4 Mode-5 chunks,
            // covering inter-chunk barrier synchronization + read-only depth ordering across chunk boundaries.
            const Pc draws[4] = {
                {0.0f, 1.0f, 0.0f, 1.0f, 0.80f, 0u}, // green, z=0.80 >= 0.5
                {1.0f, 0.0f, 0.0f, 1.0f, 0.60f, 1u}, // red,   z=0.60 >= 0.5 (below 0.80, must STILL overwrite right half!)
                {0.0f, 0.0f, 1.0f, 1.0f, 0.30f, 2u}, // blue,  z=0.30 <  0.5 (must be culled!)
                {1.0f, 1.0f, 0.0f, 1.0f, 0.70f, 3u}, // yellow,z=0.70 >= 0.5 (top & x>=16 must overwrite!)
            };
            const uint32_t vcnts[4] = {420u, 60u, 60u, 60u};
            for (int d = 0; d < 4; ++d) {
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Pc), &draws[d]);
                ctx.CmdDraw(cb, vcnts[d], 1u, 0u, 0u);
            }
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy creg{}; creg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; creg.imageExtent = {W, H, 1};
            ctx.CmdCopyImageToBuffer(cb, cim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &creg);
            VkBufferImageCopy dreg{}; dreg.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}; dreg.imageExtent = {W, H, 1};
            ctx.CmdCopyImageToBuffer(cb, dim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, drb, 1, &dreg);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4u, 0, &p) != VK_SUCCESS) break;
            out_rgba.assign(reinterpret_cast<const uint8_t*>(p), reinterpret_cast<const uint8_t*>(p) + W * H * 4u);
            ctx.UnmapMemory(ctx.dev, rbm);
            if (ctx.MapMemory(ctx.dev, drbm, 0, W * H * 4u, 0, &p) != VK_SUCCESS) break;
            out_dep.resize(W * H);
            std::memcpy(out_dep.data(), p, W * H * sizeof(float));
            ctx.UnmapMemory(ctx.dev, drbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (drb) ctx.DestroyBuffer(ctx.dev, drb, nullptr);
        if (drbm) ctx.FreeMemory(ctx.dev, drbm, nullptr);
        if (cv) ctx.DestroyImageView(ctx.dev, cv, nullptr);
        if (cim) ctx.DestroyImage(ctx.dev, cim, nullptr);
        if (cm) ctx.FreeMemory(ctx.dev, cm, nullptr);
        if (dv) ctx.DestroyImageView(ctx.dev, dv, nullptr);
        if (dim) ctx.DestroyImage(ctx.dev, dim, nullptr);
        if (dm) ctx.FreeMemory(ctx.dev, dm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };

    std::vector<uint8_t> hw_rgba, sw_rgba;
    std::vector<float> hw_dep, sw_dep;
    if (!run(hw_icd, hw_rgba, hw_dep) || !run(sw_icd, sw_rgba, sw_dep)) return false;
    uint32_t px_diff = 0u, dep_bad = 0u;
    for (uint32_t i = 0; i < W * H; ++i) {
        if (hw_rgba[i*4+0] != sw_rgba[i*4+0] || hw_rgba[i*4+1] != sw_rgba[i*4+1] ||
            hw_rgba[i*4+2] != sw_rgba[i*4+2] || hw_rgba[i*4+3] != sw_rgba[i*4+3]) ++px_diff;
        if (hw_dep[i] != 0.5f || sw_dep[i] != 0.5f) ++dep_bad;
    }
    // Sanity check 4 distinct regions: (8,8)=green, (24,8)=yellow, (48,8)=yellow, (48,48)=red, (8,48)=green
    auto px_eq = [&](uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b) {
        size_t o = (y * W + x) * 4u;
        return sw_rgba[o] == r && sw_rgba[o+1] == g && sw_rgba[o+2] == b;
    };
    const bool regions_ok = px_eq(8, 8, 0, 255, 0) && px_eq(24, 8, 255, 255, 0) &&
                            px_eq(48, 8, 255, 255, 0) && px_eq(48, 48, 255, 0, 0) && px_eq(8, 48, 0, 255, 0);
    const bool pass = (px_diff == 0u && dep_bad == 0u && regions_ok);
    std::printf("[ro-depth-discard-m5] px_diff=%u/%u dep_bad=%u regions_ok=%d -> %s\n",
                px_diff, W * H, dep_bad, (int)regions_ok, pass ? "PASS" : "FAIL");
    return pass;
}


// Conformance regression: 1-dispatch fused VS+FS indexed quad with shared VS+FS push constants
// (overlapping + non-zero offset) AND shared read-only UBO binding at (set=0, binding=0).
static bool check_fused_quad_shared_push_ro(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    static const char* kVs = R"GLSL(#version 450
layout(push_constant) uniform VsPc {
    layout(offset = 0) vec4 scale_bias;
} vpc;
layout(set = 0, binding = 0) uniform SharedUbo {
    vec4 u_shift;
    vec4 u_tint;
} ubo;
layout(location = 0) out vec2 v_uv;
void main() {
    vec2 p[4] = vec2[4](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));
    vec2 q = p[gl_VertexIndex & 3];
    v_uv = q * 0.5 + 0.5;
    vec2 pos = q * vpc.scale_bias.xy + vpc.scale_bias.zw + ubo.u_shift.xy;
    gl_Position = vec4(pos, 0.25, 1.0);
}
)GLSL";
    static const char* kFs = R"GLSL(#version 450
layout(push_constant) uniform FsPc {
    layout(offset = 0)  vec4 vs_echo;
    layout(offset = 16) vec4 fs_gain;
} fpc;
layout(set = 0, binding = 0) uniform SharedUbo {
    vec4 u_shift;
    vec4 u_tint;
} ubo;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    float r = clamp(v_uv.x * fpc.fs_gain.x + ubo.u_tint.x, 0.0, 1.0);
    float g = clamp(v_uv.y * fpc.fs_gain.y + ubo.u_tint.y, 0.0, 1.0);
    float b = clamp(fpc.vs_echo.x * fpc.fs_gain.z + ubo.u_tint.z, 0.0, 1.0);
    o_col = vec4(r, g, b, 1.0);
}
)GLSL";
    std::vector<uint32_t> vs_spv, fs_spv;
    if (!compile_glsl(kVs, "vert", vs_spv) || !compile_glsl(kFs, "frag", fs_spv)) return false;

    constexpr uint32_t W = 64u, H = 64u;
    struct PushData { float sb[4]; float gain[4]; };
    struct UboData  { float shift[4]; float tint[4]; };
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out_rgba) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage cim{}; VkDeviceMemory cm{}; VkImageView cv{};
        VkBuffer rb{}, ubuf{}, ibuf{}; VkDeviceMemory rbm{}, um{}, im{};
        VkDescriptorSetLayout dsl{}; VkDescriptorPool dp{}; VkDescriptorSet ds{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm{}; VkPipeline pipe{}; VkCommandPool cp{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1,
                                  VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                  VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &cim) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, cim, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &cm) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, cim, cm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, cim, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &vci, nullptr, &cv) != VK_SUCCESS) break;

            auto mk_buf = [&](VkDeviceSize sz, VkBufferUsageFlags u, VkBuffer& b, VkDeviceMemory& m, const void* init_data) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
                VkMemoryRequirements bmr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &bmr);
                VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, bmr.size,
                                          ctx.find_mem_type(bmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &bmai, nullptr, &m) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, b, m, 0) != VK_SUCCESS) return false;
                if (init_data) {
                    void* p = nullptr;
                    if (ctx.MapMemory(ctx.dev, m, 0, sz, 0, &p) != VK_SUCCESS) return false;
                    std::memcpy(p, init_data, (size_t)sz);
                    ctx.UnmapMemory(ctx.dev, m);
                }
                return true;
            };
            const UboData udata = {{0.05f, -0.05f, 0.0f, 0.0f}, {0.10f, 0.20f, 0.15f, 0.0f}};
            const uint16_t idata[6] = {0, 1, 2, 2, 1, 3};
            if (!mk_buf(W * H * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rb, rbm, nullptr)) break;
            if (!mk_buf(sizeof(UboData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, ubuf, um, &udata)) break;
            if (!mk_buf(sizeof(idata), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ibuf, im, idata)) break;

            VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) break;
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &ps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds) != VK_SUCCESS) break;
            VkDescriptorBufferInfo dbi{ubuf, 0, sizeof(UboData)};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &wds, 0, nullptr);

            VkAttachmentDescription att{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                                        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &att, 1, &sub, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &cv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushData)};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;

            VkShaderModuleCreateInfo vsm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs_spv.size()*4, vs_spv.data()};
            VkShaderModuleCreateInfo fsm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_spv.size()*4, fs_spv.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vsm, nullptr, &vm) != VK_SUCCESS || ctx.CreateShaderModule(ctx.dev, &fsm, nullptr, &fm) != VK_SUCCESS) break;

            VkPipelineShaderStageCreateInfo stages[2] = {
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cb_st, nullptr, pl, rp, 0, VK_NULL_HANDLE, -1};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            ctx.BeginCommandBuffer(cb, &cbi);
            VkClearValue cv_clr{{{0.0f, 0.0f, 0.0f, 1.0f}}};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv_clr};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
            ctx.CmdBindIndexBuffer(cb, ibuf, 0, VK_INDEX_TYPE_UINT16);
            const PushData pdata = {{0.80f, 0.80f, 0.0f, 0.0f}, {0.75f, 0.65f, 0.50f, 1.0f}};
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushData), &pdata);
            ctx.CmdDrawIndexed(cb, 6u, 1u, 0u, 0, 0u);
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy creg{}; creg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; creg.imageExtent = {W, H, 1};
            ctx.CmdCopyImageToBuffer(cb, cim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &creg);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4u, 0, &p) != VK_SUCCESS) break;
            out_rgba.assign(reinterpret_cast<const uint8_t*>(p), reinterpret_cast<const uint8_t*>(p) + W * H * 4u);
            ctx.UnmapMemory(ctx.dev, rbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
        if (ibuf) ctx.DestroyBuffer(ctx.dev, ibuf, nullptr);
        if (im) ctx.FreeMemory(ctx.dev, im, nullptr);
        if (ubuf) ctx.DestroyBuffer(ctx.dev, ubuf, nullptr);
        if (um) ctx.FreeMemory(ctx.dev, um, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (cv) ctx.DestroyImageView(ctx.dev, cv, nullptr);
        if (cim) ctx.DestroyImage(ctx.dev, cim, nullptr);
        if (cm) ctx.FreeMemory(ctx.dev, cm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };

    std::vector<uint8_t> hw_rgba, sw_rgba;
    if (!run(hw_icd, hw_rgba) || !run(sw_icd, sw_rgba)) return false;
    uint32_t max_err = 0u, diff_gt1 = 0u, nz = 0u;
    for (uint32_t i = 0; i < W * H * 4u; ++i) {
        uint32_t d = (uint32_t)std::abs((int)hw_rgba[i] - (int)sw_rgba[i]);
        if (d > max_err) max_err = d;
        if (d > 1u) ++diff_gt1;
        if ((i & 3u) < 3u && sw_rgba[i] > 0u) ++nz;
    }
    const bool pass = (diff_gt1 == 0u && max_err <= 1u && nz > 4000u);
    std::printf("[fused-quad-shared-push-ro] nz=%u max_err=%u diff_gt1=%u -> %s\n",
                nz, max_err, diff_gt1, pass ? "PASS" : "FAIL");
    return pass;
}

// Conformance regression: Multi-material Mode-4 batching (gl_FragDepth + blend + Vulkan M4 presort)
// followed by Multi-FS concurrent Mode-5 RO-depth alpha-test with stencil REPLACE in one render pass.
static bool check_multi_m4_presort_and_ro_m5(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    static const char* kVs = R"GLSL(#version 450
layout(push_constant) uniform Pc { vec4 col; float z; uint mode; } pc;
layout(location = 0) out vec4 v_col;
layout(location = 1) flat out uint v_mode;
void main() {
    uint t = gl_VertexIndex / 3u;
    uint c = gl_VertexIndex % 3u;
    // Stack overlapping fullscreen-ish triangles so N.M4Runs presorts > 8 tris/tile across multiple materials!
    float inset = float(t % 4u) * 0.04;
    vec2 p[3] = vec2[3](vec2(-1.0 + inset, -1.0 + inset), vec2(3.0 - inset, -1.0 + inset), vec2(-1.0 + inset, 3.0 - inset));
    v_col = pc.col;
    v_mode = pc.mode;
    gl_Position = vec4(p[c], pc.z, 1.0);
}
)GLSL";
    static const char* kFsFd0 = R"GLSL(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 1) flat in uint v_mode;
layout(location = 0) out vec4 o_col;
void main() {
    gl_FragDepth = clamp(gl_FragCoord.z + (gl_FragCoord.x < 32.0 ? 0.05 : -0.05), 0.0, 1.0);
    o_col = v_col;
}
)GLSL";
    static const char* kFsFd1 = R"GLSL(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 1) flat in uint v_mode;
layout(location = 0) out vec4 o_col;
void main() {
    gl_FragDepth = clamp(gl_FragCoord.z + (gl_FragCoord.y < 32.0 ? 0.08 : -0.02), 0.0, 1.0);
    o_col = vec4(v_col.rgb * 0.9, v_col.a);
}
)GLSL";
    static const char* kFsRo0 = R"GLSL(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 1) flat in uint v_mode;
layout(location = 0) out vec4 o_col;
void main() {
    if (gl_FragCoord.x < 20.0 && gl_FragCoord.y < 20.0) discard;
    o_col = v_col;
}
)GLSL";
    static const char* kFsRo1 = R"GLSL(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 1) flat in uint v_mode;
layout(location = 0) out vec4 o_col;
void main() {
    if (gl_FragCoord.x >= 44.0 || gl_FragCoord.y >= 44.0) discard;
    o_col = vec4(v_col.r, v_col.g * 0.75, v_col.b, 1.0);
}
)GLSL";
    std::vector<uint32_t> vs_spv, fs_fd0, fs_fd1, fs_ro0, fs_ro1;
    if (!compile_glsl(kVs, "vert", vs_spv) || !compile_glsl(kFsFd0, "frag", fs_fd0) ||
        !compile_glsl(kFsFd1, "frag", fs_fd1) || !compile_glsl(kFsRo0, "frag", fs_ro0) ||
        !compile_glsl(kFsRo1, "frag", fs_ro1)) return false;

    constexpr uint32_t W = 64u, H = 64u;
    struct Pc { float r, g, b, a; float z; uint32_t mode; };
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out_rgba, std::vector<float>& out_dep) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage cim{}, dim{}; VkDeviceMemory cm{}, dm{}; VkImageView cv{}, dv{};
        VkBuffer rb{}, drb{}; VkDeviceMemory rbm{}, drbm{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm[4]{}; VkPipeline pipe[4]{}; VkCommandPool cp{};
        do {
            auto mk_img = [&](VkFormat fmt, VkImageUsageFlags u, VkImageAspectFlags a, VkImage& im, VkDeviceMemory& m, VkImageView& iv) {
                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {W, H, 1}, 1, 1,
                                      VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
                if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, m, 0) != VK_SUCCESS) return false;
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {a, 0, 1, 0, 1}};
                return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
            };
            if (!mk_img(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, cim, cm, cv)) break;
            if (!mk_img(VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, dim, dm, dv)) break;

            auto mk_rb = [&](VkDeviceSize sz, VkBuffer& b, VkDeviceMemory& m) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                         ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                return ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) == VK_SUCCESS && ctx.BindBufferMemory(ctx.dev, b, m, 0) == VK_SUCCESS;
            };
            if (!mk_rb(W * H * 4u, rb, rbm) || !mk_rb(W * H * 4u, drb, drbm)) break;

            VkAttachmentDescription atts[2] = {
                {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                {0, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
            };
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, &dref, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sub, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkImageView views[2] = {cv, dv};
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 2, views, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;
            VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Pc)};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;

            auto mk_sm = [&](const std::vector<uint32_t>& spv, VkShaderModule& sm) {
                VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size()*4, spv.data()};
                return ctx.CreateShaderModule(ctx.dev, &ci, nullptr, &sm) == VK_SUCCESS;
            };
            if (!mk_sm(vs_spv, vm) || !mk_sm(fs_fd0, fm[0]) || !mk_sm(fs_fd1, fm[1]) || !mk_sm(fs_ro0, fm[2]) || !mk_sm(fs_ro1, fm[3])) break;

            auto mk_pipe = [&](VkShaderModule fmod, bool dwrite, bool blend, bool stn, VkPipeline& out_p) {
                VkPipelineShaderStageCreateInfo stages[2] = {
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fmod, "main", nullptr},
                };
                VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
                VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
                VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {W, H}};
                VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
                VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
                VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
                VkStencilOpState sop{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xFFu, 0xFFu, 1u};
                VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0, VK_TRUE, dwrite ? VK_TRUE : VK_FALSE,
                                                         VK_COMPARE_OP_GREATER_OR_EQUAL, VK_FALSE, stn ? VK_TRUE : VK_FALSE, sop, sop, 0.0f, 1.0f};
                VkPipelineColorBlendAttachmentState cba{};
                cba.colorWriteMask = 0xFu;
                if (blend) {
                    cba.blendEnable = VK_TRUE;
                    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                    cba.colorBlendOp = VK_BLEND_OP_ADD;
                    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                    cba.alphaBlendOp = VK_BLEND_OP_ADD;
                }
                VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
                VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &cbs, nullptr, pl, rp, 0, VK_NULL_HANDLE, -1};
                return ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &out_p) == VK_SUCCESS;
            };
            if (!mk_pipe(fm[0], true, true, false, pipe[0]) || !mk_pipe(fm[1], true, true, false, pipe[1]) ||
                !mk_pipe(fm[2], false, false, true, pipe[2]) || !mk_pipe(fm[3], false, false, true, pipe[3])) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            ctx.BeginCommandBuffer(cb, &cbi);
            VkClearValue clear_v[2]{};
            clear_v[0].color = {{0.05f, 0.05f, 0.05f, 1.0f}};
            clear_v[1].depthStencil = {0.20f, 0u};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, clear_v};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);

            // Multi-material gl_FragDepth + blend draws -> N.M4Runs with Vulkan M4 presort
            const Pc m4_draws[4] = {
                {0.8f, 0.2f, 0.1f, 0.5f, 0.35f, 0u},
                {0.1f, 0.8f, 0.2f, 0.5f, 0.45f, 1u},
                {0.2f, 0.2f, 0.9f, 0.5f, 0.55f, 2u},
                {0.9f, 0.8f, 0.1f, 0.5f, 0.50f, 3u},
            };
            for (int i = 0; i < 4; ++i) {
                ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[i & 1]);
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Pc), &m4_draws[i]);
                ctx.CmdDraw(cb, 12u, 1u, 0u, 0u); // 4 tris each = 16 tris total
            }
            // Multi-material RO-depth alpha-test + stencil REPLACE -> concurrent Multi-FS Mode-5 RO-depth
            const Pc ro_draws[4] = {
                {0.1f, 0.9f, 0.9f, 1.0f, 0.70f, 0u},
                {0.9f, 0.1f, 0.9f, 1.0f, 0.65f, 1u},
                {0.3f, 0.9f, 0.3f, 1.0f, 0.30f, 2u}, // fails depth against ~0.55..0.60
                {0.9f, 0.5f, 0.1f, 1.0f, 0.80f, 3u},
            };
            for (int i = 0; i < 4; ++i) {
                ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[2 + (i & 1)]);
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Pc), &ro_draws[i]);
                ctx.CmdDraw(cb, 12u, 1u, 0u, 0u);
            }
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy creg{}; creg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; creg.imageExtent = {W, H, 1};
            ctx.CmdCopyImageToBuffer(cb, cim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &creg);
            VkBufferImageCopy dreg{}; dreg.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}; dreg.imageExtent = {W, H, 1};
            ctx.CmdCopyImageToBuffer(cb, dim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, drb, 1, &dreg);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4u, 0, &p) != VK_SUCCESS) break;
            out_rgba.assign(reinterpret_cast<const uint8_t*>(p), reinterpret_cast<const uint8_t*>(p) + W * H * 4u);
            ctx.UnmapMemory(ctx.dev, rbm);
            if (ctx.MapMemory(ctx.dev, drbm, 0, W * H * 4u, 0, &p) != VK_SUCCESS) break;
            out_dep.resize(W * H);
            std::memcpy(out_dep.data(), p, W * H * sizeof(float));
            ctx.UnmapMemory(ctx.dev, drbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        for (int i = 0; i < 4; ++i) { if (pipe[i]) ctx.DestroyPipeline(ctx.dev, pipe[i], nullptr); if (fm[i]) ctx.DestroyShaderModule(ctx.dev, fm[i], nullptr); }
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (drb) ctx.DestroyBuffer(ctx.dev, drb, nullptr);
        if (drbm) ctx.FreeMemory(ctx.dev, drbm, nullptr);
        if (cv) ctx.DestroyImageView(ctx.dev, cv, nullptr);
        if (cim) ctx.DestroyImage(ctx.dev, cim, nullptr);
        if (cm) ctx.FreeMemory(ctx.dev, cm, nullptr);
        if (dv) ctx.DestroyImageView(ctx.dev, dv, nullptr);
        if (dim) ctx.DestroyImage(ctx.dev, dim, nullptr);
        if (dm) ctx.FreeMemory(ctx.dev, dm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };

    std::vector<uint8_t> hw_rgba, sw_rgba;
    std::vector<float> hw_dep, sw_dep;
    if (!run(hw_icd, hw_rgba, hw_dep) || !run(sw_icd, sw_rgba, sw_dep)) return false;
    uint32_t max_err = 0u, diff_gt1 = 0u, dep_bad = 0u;
    for (uint32_t i = 0; i < W * H; ++i) {
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t d = (uint32_t)std::abs((int)hw_rgba[i*4+c] - (int)sw_rgba[i*4+c]);
            if (d > max_err) max_err = d;
            if (d > 1u) ++diff_gt1;
        }
        if (std::fabs(hw_dep[i] - sw_dep[i]) > 1e-6f) ++dep_bad;
    }
    const bool pass = (diff_gt1 == 0u && max_err <= 1u && dep_bad == 0u);
    std::printf("[multi-m4-presort-ro-m5] max_err=%u diff_gt1=%u dep_bad=%u -> %s\n",
                max_err, diff_gt1, dep_bad, pass ? "PASS" : "FAIL");
    return pass;
}


static bool check_m4_depthless_and_stencil_keep_earlyz(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    static const char* kVs = R"GLSL(#version 450
layout(push_constant) uniform Pc {
    vec4 rect; // x0, y0, x1, y1 in NDC
    vec4 zcol; // z, r, g, b
} pc;
layout(location = 0) out vec4 v_col;
void main() {
    uint tri = uint(gl_VertexIndex) / 3u;
    uint lv  = uint(gl_VertexIndex) % 3u;
    vec2 p0 = vec2(pc.rect.x, pc.rect.y);
    vec2 p1 = vec2(pc.rect.z, pc.rect.y);
    vec2 p2 = vec2(pc.rect.x, pc.rect.w);
    vec2 p3 = vec2(pc.rect.z, pc.rect.w);
    vec2 pos = ((tri & 1u) == 0u) ? ((lv == 0u) ? p0 : ((lv == 1u) ? p1 : p2))
                                  : ((lv == 0u) ? p2 : ((lv == 1u) ? p1 : p3));
    float dz = float(tri >> 1u) * 0.01;
    gl_Position = vec4(pos, clamp(pc.zcol.x - dz, 0.01, 0.99), 1.0);
    v_col = vec4(pc.zcol.yzw, 0.5);
}
)GLSL";
    static const char* kFsOpaque = R"GLSL(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o_col;
void main() { o_col = vec4(v_col.rgb, 1.0); }
)GLSL";
    static const char* kFsDepthLess = R"GLSL(#version 450
layout(depth_less) out float gl_FragDepth;
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o_col;
void main() {
    if ((int(gl_FragCoord.x) & 7) == 7 && (int(gl_FragCoord.y) & 7) == 7) discard;
    gl_FragDepth = max(0.0, gl_FragCoord.z - 0.15);
    o_col = v_col;
}
)GLSL";
    std::vector<uint32_t> vs_spv, fs_op_spv, fs_dl_spv;
    if (!compile_glsl(kVs, "vert", vs_spv) ||
        !compile_glsl(kFsOpaque, "frag", fs_op_spv) ||
        !compile_glsl(kFsDepthLess, "frag", fs_dl_spv)) return false;

    constexpr uint32_t W = 128u, H = 128u;
    struct PcData { float rect[4]; float zcol[4]; };
    struct Res { std::vector<uint8_t> rgba; std::vector<float> depth; };
    auto run = [&](const std::string& icd, Res& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage cim{}, dim{}; VkDeviceMemory cm{}, dm{}; VkImageView cv{}, dv{};
        VkBuffer rb_c{}, rb_d{}; VkDeviceMemory rbm_c{}, rbm_d{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm_op{}, fm_dl{};
        VkPipeline p_occ{}, p_dl_dw{}, p_dl_stn{}, p_stn_probe{};
        VkCommandPool cp{};
        do {
            auto mk_img = [&](VkFormat fmt, VkImageUsageFlags u, VkImageAspectFlags asp, VkImage& im, VkDeviceMemory& m, VkImageView& iv) {
                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {W, H, 1}, 1, 1,
                                      VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
                if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, m, 0) != VK_SUCCESS) return false;
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {asp, 0, 1, 0, 1}};
                return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
            };
            auto mk_buf = [&](VkDeviceSize sz, VkBuffer& b, VkDeviceMemory& m) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                         ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                return ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) == VK_SUCCESS && ctx.BindBufferMemory(ctx.dev, b, m, 0) == VK_SUCCESS;
            };
            if (!mk_img(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, cim, cm, cv)) break;
            if (!mk_img(VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, dim, dm, dv)) break;
            if (!mk_buf(W * H * 4u, rb_c, rbm_c) || !mk_buf(W * H * 4u, rb_d, rbm_d)) break;

            VkAttachmentDescription atts[2]{
                {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                {0, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
            };
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, &dref, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkImageView fbvs[2]{cv, dv};
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 2, fbvs, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(PcData)};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo smv{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs_spv.size() * 4, vs_spv.data()};
            VkShaderModuleCreateInfo smf1{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_op_spv.size() * 4, fs_op_spv.data()};
            VkShaderModuleCreateInfo smf2{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_dl_spv.size() * 4, fs_dl_spv.data()};
            if (ctx.CreateShaderModule(ctx.dev, &smv, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &smf1, nullptr, &fm_op) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &smf2, nullptr, &fm_dl) != VK_SUCCESS) break;

            auto mk_pipe = [&](VkShaderModule fsm, bool dtest, bool dwrite, bool blend, bool stn_en, VkStencilOpState sop, VkPipeline& outp) {
                VkPipelineShaderStageCreateInfo stg[2]{
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fsm, "main", nullptr}};
                VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
                VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
                VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {W, H}};
                VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
                VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
                VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
                VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
                    dtest ? VK_TRUE : VK_FALSE, dwrite ? VK_TRUE : VK_FALSE, VK_COMPARE_OP_GREATER_OR_EQUAL, VK_FALSE, stn_en ? VK_TRUE : VK_FALSE, sop, sop, 0.0f, 1.0f};
                VkPipelineColorBlendAttachmentState ba{};
                ba.blendEnable = blend ? VK_TRUE : VK_FALSE;
                ba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                ba.colorBlendOp = VK_BLEND_OP_ADD;
                ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                ba.alphaBlendOp = VK_BLEND_OP_ADD;
                ba.colorWriteMask = 0xFu;
                VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &ba};
                VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stg, &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &cb, nullptr, pl, rp, 0};
                return ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &outp) == VK_SUCCESS;
            };
            VkStencilOpState stn_none{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xFFu, 0x00u, 0u};
            VkStencilOpState stn_occ {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xFFu, 0xFFu, 0x10u};
            VkStencilOpState stn_mark{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xFFu, 0xFFu, 0x55u};
            VkStencilOpState stn_eq  {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xFFu, 0x00u, 0x55u};
            if (!mk_pipe(fm_op, true,  true,  false, true,  stn_occ,  p_occ) ||
                !mk_pipe(fm_dl, true,  true,  false, false, stn_none, p_dl_dw) ||
                !mk_pipe(fm_dl, true,  false, true,  true,  stn_mark, p_dl_stn) ||
                !mk_pipe(fm_op, false, false, true,  true,  stn_eq,   p_stn_probe)) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            ctx.BeginCommandBuffer(cb, &cbi);
            VkClearValue cvs[2]{};
            cvs[0].color = {{0.05f, 0.05f, 0.1f, 1.0f}};
            cvs[1].depthStencil = {0.0f, 0u};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cvs};
            ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            // 1) Left-half occluder at z=0.70, stencil=0x10
            PcData pc1{{-1.0f, -1.0f, 0.0f, 1.0f}, {0.70f, 0.2f, 0.2f, 0.8f}};
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_occ);
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc1), &pc1);
            ctx.CmdDraw(cb, 6u, 1u, 0u, 0u);

            // 2) DepthLess Mode-4 dw=1 pass (16 tris): z=0.60 fails early-Z on left (<0.70), z=0.80 passes early-Z (>=0.70) but fails post-FS (0.65 < 0.70), both pass on right!
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dl_dw);
            PcData pc2a{{-0.9f, -0.9f, 0.9f, 0.0f}, {0.60f, 0.9f, 0.1f, 0.1f}};
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2a), &pc2a);
            ctx.CmdDraw(cb, 48u, 1u, 0u, 0u);
            PcData pc2b{{-0.9f, 0.0f, 0.9f, 0.9f}, {0.80f, 0.1f, 0.9f, 0.2f}};
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2b), &pc2b);
            ctx.CmdDraw(cb, 48u, 1u, 0u, 0u);

            // 3) DepthLess + blended + stencil KEEP-on-fail marking (0x55): upper band z=0.92 (gl_FragDepth=0.77 >= 0.70 passes everywhere), lower band z=0.55 (early-Z culled on left, passes on right)
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dl_stn);
            PcData pc3a{{-0.8f, -0.8f, 0.8f, -0.2f}, {0.92f, 0.9f, 0.8f, 0.1f}};
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc3a), &pc3a);
            ctx.CmdDraw(cb, 48u, 1u, 0u, 0u);
            PcData pc3b{{-0.8f, 0.2f, 0.8f, 0.8f}, {0.55f, 0.1f, 0.8f, 0.9f}};
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc3b), &pc3b);
            ctx.CmdDraw(cb, 48u, 1u, 0u, 0u);

            // 4) Stencil probe (cmp=EQUAL, ref=0x55): tints pixels whose stencil became 0x55
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_stn_probe);
            PcData pc4{{-1.0f, -1.0f, 1.0f, 1.0f}, {0.5f, 0.0f, 0.0f, 1.0f}};
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc4), &pc4);
            ctx.CmdDraw(cb, 6u, 1u, 0u, 0u);

            ctx.CmdEndRenderPass(cb);

            VkBufferImageCopy rbc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, cim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_c, 1, &rbc);
            VkBufferImageCopy rbd{0, 0, 0, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, dim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_d, 1, &rbd);
            ctx.EndCommandBuffer(cb);

            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* p = nullptr;
            out.rgba.resize(W * H * 4u);
            if (ctx.MapMemory(ctx.dev, rbm_c, 0, W * H * 4u, 0, &p) != VK_SUCCESS) break;
            std::memcpy(out.rgba.data(), p, W * H * 4u);
            ctx.UnmapMemory(ctx.dev, rbm_c);
            out.depth.resize(W * H);
            if (ctx.MapMemory(ctx.dev, rbm_d, 0, W * H * 4u, 0, &p) != VK_SUCCESS) break;
            std::memcpy(out.depth.data(), p, W * H * 4u);
            ctx.UnmapMemory(ctx.dev, rbm_d);
            ok = true;
        } while (false);

        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (p_stn_probe) ctx.DestroyPipeline(ctx.dev, p_stn_probe, nullptr);
        if (p_dl_stn) ctx.DestroyPipeline(ctx.dev, p_dl_stn, nullptr);
        if (p_dl_dw) ctx.DestroyPipeline(ctx.dev, p_dl_dw, nullptr);
        if (p_occ) ctx.DestroyPipeline(ctx.dev, p_occ, nullptr);
        if (fm_dl) ctx.DestroyShaderModule(ctx.dev, fm_dl, nullptr);
        if (fm_op) ctx.DestroyShaderModule(ctx.dev, fm_op, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (rb_d) ctx.DestroyBuffer(ctx.dev, rb_d, nullptr);
        if (rbm_d) ctx.FreeMemory(ctx.dev, rbm_d, nullptr);
        if (rb_c) ctx.DestroyBuffer(ctx.dev, rb_c, nullptr);
        if (rbm_c) ctx.FreeMemory(ctx.dev, rbm_c, nullptr);
        if (dv) ctx.DestroyImageView(ctx.dev, dv, nullptr);
        if (dim) ctx.DestroyImage(ctx.dev, dim, nullptr);
        if (dm) ctx.FreeMemory(ctx.dev, dm, nullptr);
        if (cv) ctx.DestroyImageView(ctx.dev, cv, nullptr);
        if (cim) ctx.DestroyImage(ctx.dev, cim, nullptr);
        if (cm) ctx.FreeMemory(ctx.dev, cm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr);
        ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };

    Res hw{}, sw{};
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) {
        std::fprintf(stderr, "[m4-depthless-stencil-keep-earlyz] FAIL: execution error\n");
        return false;
    }
    uint32_t max_err = 0u, diff_gt1 = 0u, dep_bad = 0u;
    for (uint32_t i = 0u; i < W * H; ++i) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t e = (uint32_t)std::abs((int)hw.rgba[i * 4u + c] - (int)sw.rgba[i * 4u + c]);
            if (e > max_err) max_err = e;
            if (e > 1u) { diff_gt1++; break; }
        }
        if (smrast::replay::float_ulp_diff(hw.depth[i], sw.depth[i]) > 4u) dep_bad++;
    }
    const bool pass = (diff_gt1 == 0u && dep_bad == 0u);
    std::printf("[m4-depthless-stencil-keep-earlyz] max_err=%u diff_gt1=%u dep_bad=%u -> %s\n",
                max_err, diff_gt1, dep_bad, pass ? "PASS" : "FAIL");
    return pass;
}

static bool check_vsfs_quad_clipdist_imgfetch(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    static const char* kVs = R"GLSL(#version 450
layout(set = 0, binding = 0) uniform sampler2D u_lut;
layout(location = 0) out vec4 v0;
layout(location = 1) out vec4 v1;
layout(location = 2) out vec4 v2;
layout(location = 3) out vec4 v3;
layout(location = 4) out vec4 v4;
layout(location = 5) out vec4 v5;
out float gl_ClipDistance[2];
void main() {
    vec4 q = texelFetch(u_lut, ivec2(gl_VertexIndex & 3, 0), 0);
    gl_Position = vec4(q.xy, 0.25, 1.0);
    gl_ClipDistance[0] = q.x + q.y * 0.5 - 0.10;
    gl_ClipDistance[1] = 0.45 - q.y;
    v0 = vec4(q.zw, 0.2, 1.0);
    v1 = vec4(0.1, 0.2, 0.3, 0.4);
    v2 = vec4(0.05, 0.05, 0.05, 0.05);
    v3 = vec4(q.x * 0.5 + 0.5, 0.0, 0.0, 0.0);
    v4 = vec4(0.0, q.y * 0.5 + 0.5, 0.0, 0.0);
    v5 = vec4(0.0, 0.0, 0.25, 1.0);
}
)GLSL";
    static const char* kFs = R"GLSL(#version 450
layout(location = 0) in vec4 v0;
layout(location = 1) in vec4 v1;
layout(location = 2) in vec4 v2;
layout(location = 3) in vec4 v3;
layout(location = 4) in vec4 v4;
layout(location = 5) in vec4 v5;
layout(location = 0) out vec4 o_col;
void main() {
    o_col = clamp(v0 * 0.5 + v1 * 0.25 + v2 + v3 * 0.25 + v4 * 0.25 + v5 * 0.25, 0.0, 1.0);
    o_col.a = 1.0;
}
)GLSL";
    std::vector<uint32_t> vs_spv, fs_spv;
    if (!compile_glsl(kVs, "vert", vs_spv) || !compile_glsl(kFs, "frag", fs_spv)) return false;

    constexpr uint32_t W = 128u, H = 128u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out_rgba) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage cim{}, lut_im{}; VkDeviceMemory cm{}, lut_m{}; VkImageView cv{}, lut_iv{};
        VkSampler samp{}; VkBuffer stg{}, ibuf{}, rb{}; VkDeviceMemory stgm{}, ibm{}, rbm{};
        VkDescriptorSetLayout dsl{}; VkDescriptorPool dp{}; VkDescriptorSet ds{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm{}; VkPipeline pipe{}; VkCommandPool cp{};
        do {
            auto mk_buf = [&](VkDeviceSize sz, VkBufferUsageFlags u, VkBuffer& b, VkDeviceMemory& m, const void* init) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                         ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS || ctx.BindBufferMemory(ctx.dev, b, m, 0) != VK_SUCCESS) return false;
                if (init) {
                    void* p = nullptr;
                    if (ctx.MapMemory(ctx.dev, m, 0, sz, 0, &p) != VK_SUCCESS) return false;
                    std::memcpy(p, init, (size_t)sz);
                    ctx.UnmapMemory(ctx.dev, m);
                }
                return true;
            };
            const float lut_data[16] = {
                -0.9f, -0.9f, 0.1f, 0.2f,
                 0.9f, -0.9f, 0.9f, 0.2f,
                -0.9f,  0.9f, 0.1f, 0.9f,
                 0.9f,  0.9f, 0.9f, 0.9f,
            };
            const uint16_t idata[6] = {0, 1, 2, 2, 1, 3};
            if (!mk_buf(sizeof(lut_data), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stg, stgm, lut_data) ||
                !mk_buf(sizeof(idata), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ibuf, ibm, idata) ||
                !mk_buf(W * H * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rb, rbm, nullptr)) break;

            auto mk_img = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags u, VkImage& im, VkDeviceMemory& m, VkImageView& iv) {
                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {w, h, 1}, 1, 1,
                                      VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
                if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, m, 0) != VK_SUCCESS) return false;
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
            };
            if (!mk_img(W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, cim, cm, cv)) break;
            if (!mk_img(4u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, lut_im, lut_m, lut_iv)) break;
            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
            if (ctx.CreateSampler(ctx.dev, &sci, nullptr, &samp) != VK_SUCCESS) break;

            VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) break;
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds) != VK_SUCCESS) break;
            VkDescriptorImageInfo dii{samp, lut_iv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &wds, 0, nullptr);

            VkAttachmentDescription att{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                                        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &att, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &cv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;

            VkShaderModuleCreateInfo smv{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs_spv.size() * 4, vs_spv.data()};
            VkShaderModuleCreateInfo smf{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_spv.size() * 4, fs_spv.data()};
            if (ctx.CreateShaderModule(ctx.dev, &smv, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &smf, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo stgs[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState ba{}; ba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &ba};
            VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stgs, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &cbs, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            ctx.BeginCommandBuffer(cb, &cbi);

            VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                lut_im, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {4, 1, 1}};
            ctx.CmdCopyBufferToImage(cb, stg, lut_im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                lut_im, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);

            VkClearValue cval{}; cval.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cval};
            ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
            ctx.CmdBindIndexBuffer(cb, ibuf, 0, VK_INDEX_TYPE_UINT16);
            ctx.CmdDrawIndexed(cb, 6u, 1u, 0u, 0, 0u);
            ctx.CmdEndRenderPass(cb);

            VkBufferImageCopy rbc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, cim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &rbc);
            ctx.EndCommandBuffer(cb);

            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* p = nullptr;
            out_rgba.resize(W * H * 4u);
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4u, 0, &p) != VK_SUCCESS) break;
            std::memcpy(out_rgba.data(), p, W * H * 4u);
            ctx.UnmapMemory(ctx.dev, rbm);
            ok = true;
        } while (false);

        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
        if (samp) ctx.DestroySampler(ctx.dev, samp, nullptr);
        if (lut_iv) ctx.DestroyImageView(ctx.dev, lut_iv, nullptr);
        if (lut_im) ctx.DestroyImage(ctx.dev, lut_im, nullptr);
        if (lut_m) ctx.FreeMemory(ctx.dev, lut_m, nullptr);
        if (cv) ctx.DestroyImageView(ctx.dev, cv, nullptr);
        if (cim) ctx.DestroyImage(ctx.dev, cim, nullptr);
        if (cm) ctx.FreeMemory(ctx.dev, cm, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (ibuf) ctx.DestroyBuffer(ctx.dev, ibuf, nullptr);
        if (ibm) ctx.FreeMemory(ctx.dev, ibm, nullptr);
        if (stg) ctx.DestroyBuffer(ctx.dev, stg, nullptr);
        if (stgm) ctx.FreeMemory(ctx.dev, stgm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr);
        ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };

    std::vector<uint8_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) {
        std::fprintf(stderr, "[vsfs-quad-clipdist-imgfetch] FAIL: execution error\n");
        return false;
    }
    uint32_t max_err = 0u, diff_gt1 = 0u, nz = 0u, zero = 0u;
    for (uint32_t i = 0u; i < W * H; ++i) {
        if (hw[i * 4u] > 0u || hw[i * 4u + 1u] > 0u || hw[i * 4u + 2u] > 0u) nz++; else zero++;
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t e = (uint32_t)std::abs((int)hw[i * 4u + c] - (int)sw[i * 4u + c]);
            if (e > max_err) max_err = e;
            if (e > 1u) { diff_gt1++; break; }
        }
    }
    const bool pass = (nz > 1000u && zero > 1000u && diff_gt1 == 0u);
    std::printf("[vsfs-quad-clipdist-imgfetch] nz=%u clipped=%u max_err=%u diff_gt1=%u -> %s\n",
                nz, zero, max_err, diff_gt1, pass ? "PASS" : "FAIL");
    return pass;
}

static bool check_bda_clear_and_copy_parity(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    constexpr uint32_t W = 67u, H = 53u; // intentionally odd dimensions to exercise uvec4 + scalar tail clear!
    constexpr uint32_t kBufBytes = 131072u; // 128 KiB
    struct Res {
        std::vector<uint32_t> rt8_words;
        std::vector<uint32_t> rt16_words;
        std::vector<uint32_t> copy_words;
    };
    auto run = [&](const std::string& icd, Res& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage im8{}, im16{}; VkDeviceMemory m8{}, m16{}; VkImageView iv8{}, iv16{};
        VkBuffer src_b{}, dst_b{}, rb8{}, rb16{}; VkDeviceMemory src_m{}, dst_m{}, rbm8{}, rbm16{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkCommandPool cp{};
        do {
            auto mk_img = [&](VkFormat fmt, VkImage& im, VkDeviceMemory& m, VkImageView& iv) {
                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {W, H, 1}, 1, 1,
                                      VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                      VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
                if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS || ctx.BindImageMemory(ctx.dev, im, m, 0) != VK_SUCCESS) return false;
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
            };
            auto mk_buf = [&](VkDeviceSize sz, VkBufferUsageFlags u, VkBuffer& b, VkDeviceMemory& m) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
                VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                         ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                return ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) == VK_SUCCESS && ctx.BindBufferMemory(ctx.dev, b, m, 0) == VK_SUCCESS;
            };
            if (!mk_img(VK_FORMAT_R32G32_UINT, im8, m8, iv8) ||
                !mk_img(VK_FORMAT_R32G32B32A32_UINT, im16, m16, iv16)) break;
            if (!mk_buf(kBufBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, src_b, src_m) ||
                !mk_buf(kBufBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dst_b, dst_m) ||
                !mk_buf(W * H * 8u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rb8, rbm8) ||
                !mk_buf(W * H * 16u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rb16, rbm16)) break;

            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, src_m, 0, kBufBytes, 0, &p) != VK_SUCCESS) break;
            uint32_t* sp = reinterpret_cast<uint32_t*>(p);
            for (uint32_t i = 0u; i < kBufBytes / 4u; ++i) sp[i] = 0x9E3779B9u ^ (i * 2654435761u);
            ctx.UnmapMemory(ctx.dev, src_m);
            if (ctx.MapMemory(ctx.dev, dst_m, 0, kBufBytes, 0, &p) != VK_SUCCESS) break;
            std::memset(p, 0xA5, kBufBytes);
            ctx.UnmapMemory(ctx.dev, dst_m);

            VkAttachmentDescription atts[2]{
                {0, VK_FORMAT_R32G32_UINT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                {0, VK_FORMAT_R32G32B32A32_UINT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
            };
            VkAttachmentReference crefs[2]{{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 2, crefs, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkImageView fbvs[2]{iv8, iv16};
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 2, fbvs, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            ctx.BeginCommandBuffer(cb, &cbi);

            // Non-uniform 8B & 16B MRT clear (exercises smrast_clear_bda.comp uvec4 + odd-width tail)
            VkClearValue cvs[2]{};
            cvs[0].color.uint32[0] = 0x11223344u; cvs[0].color.uint32[1] = 0x55667788u;
            cvs[1].color.uint32[0] = 0xAABBCCDDu; cvs[1].color.uint32[1] = 0x12345678u;
            cvs[1].color.uint32[2] = 0xCAFEBABEu; cvs[1].color.uint32[3] = 0x0BADF00Du;
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 2, cvs};
            ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdEndRenderPass(cb);

            VkBufferImageCopy rbc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, im8,  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb8,  1, &rbc);
            ctx.CmdCopyImageToBuffer(cb, im16, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb16, 1, &rbc);

            // Single 16B-aligned copy + single 4B-aligned non-16B copy + 24-region mixed small/big batched scatter copy
            VkBufferCopy c1{0u, 0u, 4096u};
            ctx.CmdCopyBuffer(cb, src_b, dst_b, 1u, &c1);
            VkBufferCopy c2{4100u, 4100u, 1028u};
            ctx.CmdCopyBuffer(cb, src_b, dst_b, 1u, &c2);
            std::vector<VkBufferCopy> batch;
            for (uint32_t k = 0u; k < 20u; ++k) {
                const VkDeviceSize off = 8192u + (VkDeviceSize)k * 512u + ((k & 1u) ? 4u : 0u);
                const VkDeviceSize sz  = (k & 1u) ? 252u : 256u;
                batch.push_back({off + 64u, off, sz});
            }
            // Also include one >64 KiB region inside the same multi-region batch (exercises split big + small batch!)
            batch.push_back({32768u, 32768u, 81920u});
            ctx.CmdCopyBuffer(cb, src_b, dst_b, (uint32_t)batch.size(), batch.data());

            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            ctx.EndCommandBuffer(cb);

            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;

            out.rt8_words.resize(W * H * 2u);
            if (ctx.MapMemory(ctx.dev, rbm8, 0, W * H * 8u, 0, &p) != VK_SUCCESS) break;
            std::memcpy(out.rt8_words.data(), p, W * H * 8u);
            ctx.UnmapMemory(ctx.dev, rbm8);

            out.rt16_words.resize(W * H * 4u);
            if (ctx.MapMemory(ctx.dev, rbm16, 0, W * H * 16u, 0, &p) != VK_SUCCESS) break;
            std::memcpy(out.rt16_words.data(), p, W * H * 16u);
            ctx.UnmapMemory(ctx.dev, rbm16);

            out.copy_words.resize(kBufBytes / 4u);
            if (ctx.MapMemory(ctx.dev, dst_m, 0, kBufBytes, 0, &p) != VK_SUCCESS) break;
            std::memcpy(out.copy_words.data(), p, kBufBytes);
            ctx.UnmapMemory(ctx.dev, dst_m);
            ok = true;
        } while (false);

        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (rb16) ctx.DestroyBuffer(ctx.dev, rb16, nullptr);
        if (rbm16) ctx.FreeMemory(ctx.dev, rbm16, nullptr);
        if (rb8) ctx.DestroyBuffer(ctx.dev, rb8, nullptr);
        if (rbm8) ctx.FreeMemory(ctx.dev, rbm8, nullptr);
        if (dst_b) ctx.DestroyBuffer(ctx.dev, dst_b, nullptr);
        if (dst_m) ctx.FreeMemory(ctx.dev, dst_m, nullptr);
        if (src_b) ctx.DestroyBuffer(ctx.dev, src_b, nullptr);
        if (src_m) ctx.FreeMemory(ctx.dev, src_m, nullptr);
        if (iv16) ctx.DestroyImageView(ctx.dev, iv16, nullptr);
        if (im16) ctx.DestroyImage(ctx.dev, im16, nullptr);
        if (m16) ctx.FreeMemory(ctx.dev, m16, nullptr);
        if (iv8) ctx.DestroyImageView(ctx.dev, iv8, nullptr);
        if (im8) ctx.DestroyImage(ctx.dev, im8, nullptr);
        if (m8) ctx.FreeMemory(ctx.dev, m8, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr);
        ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };

    Res hw{}, sw{};
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) {
        std::fprintf(stderr, "[bda-clear-copy-parity] FAIL: execution error\n");
        return false;
    }
    uint32_t d8 = 0u, d16 = 0u, dc = 0u;
    for (size_t i = 0; i < hw.rt8_words.size(); ++i)  if (hw.rt8_words[i]  != sw.rt8_words[i])  d8++;
    for (size_t i = 0; i < hw.rt16_words.size(); ++i) if (hw.rt16_words[i] != sw.rt16_words[i]) d16++;
    for (size_t i = 0; i < hw.copy_words.size(); ++i) if (hw.copy_words[i] != sw.copy_words[i]) dc++;
    const bool pass = (d8 == 0u && d16 == 0u && dc == 0u);
    std::printf("[bda-clear-copy-parity] rt8_diff=%u rt16_diff=%u copy_diff=%u -> %s\n",
                d8, d16, dc, pass ? "PASS" : "FAIL");
    return pass;
}


static bool check_mesh_wave_multi_atomic(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Wave 3 regression: 12 consecutive attachmentless atomic-only MeshEXT draws on 256x256 (tx*ty=256 > 16),
    // exercising BOTH SmMeshWave multi-slot lockstep batching (W3-1) and lean m4_comm_attachless (W3-5).
    const char* ms_src = R"(#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
layout(triangles, max_vertices = 4, max_primitives = 2) out;
layout(push_constant) uniform PC { vec4 rect; uint val; } pc;
void main() {
    SetMeshOutputsEXT(4u, 2u);
    uint lid = gl_LocalInvocationID.x;
    if (lid < 4u) {
        vec2 p = vec2((lid & 1u) != 0u ? pc.rect.z : pc.rect.x,
                      (lid & 2u) != 0u ? pc.rect.w : pc.rect.y);
        gl_MeshVerticesEXT[lid].gl_Position = vec4(p, 0.5, 1.0);
    }
    if (lid == 0u) gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0u, 1u, 2u);
    if (lid == 1u) gl_PrimitiveTriangleIndicesEXT[1] = uvec3(2u, 1u, 3u);
})";
    const char* fs_src = R"(#version 460
layout(set = 0, binding = 0, r32ui) uniform uimage2D u_out;
layout(push_constant) uniform PC { vec4 rect; uint val; } pc;
void main() {
    imageAtomicMax(u_out, ivec2(gl_FragCoord.xy), pc.val);
})";
    std::vector<uint32_t> ms, fs;
    if (!compile_glsl(ms_src, "mesh", ms) || !compile_glsl(fs_src, "frag", fs)) {
        std::printf("[mesh-wave-multi-atomic] SKIP (glslang mesh compile unavailable)\n");
        return true;
    }
    constexpr uint32_t W = 256u, H = 256u;
    struct Push { float x0, y0, x1, y1; uint32_t val; };
    auto run = [&](const std::string& icd, std::vector<uint32_t>& out, bool& supported) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        supported = ctx.has_mesh && (ctx.CmdDrawMeshTasksEXT != nullptr);
        if (!supported) {
            ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
            return true;
        }
        bool ok = false;
        VkImage img{}; VkDeviceMemory im{}; VkImageView iv{}; VkBuffer rb{}; VkDeviceMemory rbm{};
        VkDescriptorSetLayout dsl{}; VkDescriptorPool dp{}; VkDescriptorSet ds{};
        VkPipelineLayout pl{}; VkRenderPass rp{}; VkFramebuffer fb{};
        VkShaderModule mm{}, fm{}; VkPipeline pipe{}; VkCommandPool cp{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R32_UINT, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &img) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &im) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, img, im, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img,
                VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_UINT, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &ivci, nullptr, &iv) != VK_SUCCESS) break;

            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4u,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &rb) != VK_SUCCESS) break;
            ctx.GetBufferMemoryRequirements(ctx.dev, rb, &mr);
            mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &rbm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, rb, rbm, 0) != VK_SUCCESS) break;

            VkDescriptorSetLayoutBinding bind{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &bind};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) break;
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &ps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds) != VK_SUCCESS) break;
            VkDescriptorImageInfo dii{VK_NULL_HANDLE, iv, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii, nullptr, nullptr};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &wds, 0, nullptr);

            VkPushConstantRange pcr{VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;

            VkSubpassDescription sd{}; sd.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 0, nullptr, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            VkShaderModuleCreateInfo sm0{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, ms.size() * 4, ms.data()};
            VkShaderModuleCreateInfo sm1{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &sm0, nullptr, &mm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &sm1, nullptr, &fm) != VK_SUCCESS) break;

            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MESH_BIT_EXT, mm, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}};
            VkViewport vp{0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
                VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st,
                nullptr, nullptr, nullptr, &vps, &rs, &ms_st, &dss, &cb_st, nullptr, pl, rp, 0, VK_NULL_HANDLE, -1};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            if (ctx.BeginCommandBuffer(cb, &bi) != VK_SUCCESS) break;

            VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b0);
            VkClearColorValue cv{}; cv.uint32[0] = 0u;
            VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ctx.CmdClearColorImage(cb, img, VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &rng);
            VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, rng};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);

            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 0, nullptr};
            ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
            for (uint32_t d = 0u; d < 12u; ++d) {
                float x0 = -0.95f + 0.13f * (float)d;
                float y0 = -0.90f + 0.10f * (float)(d % 5u);
                Push pc{x0, y0, x0 + 0.35f, y0 + 0.55f, 100u + d * 37u};
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                ctx.CmdDrawMeshTasksEXT(cb, 1u, 1u, 1u);
            }
            ctx.CmdEndRenderPass(cb);

            VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, rng};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &bic);
            if (ctx.EndCommandBuffer(cb) != VK_SUCCESS) break;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;

            out.resize(W * H);
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4u, 0, &p) != VK_SUCCESS) break;
            std::memcpy(out.data(), p, W * H * 4u);
            ctx.UnmapMemory(ctx.dev, rbm);
            ok = true;
        } while (false);

        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (mm) ctx.DestroyShaderModule(ctx.dev, mm, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (img) ctx.DestroyImage(ctx.dev, img, nullptr);
        if (im) ctx.FreeMemory(ctx.dev, im, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr);
        ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };

    std::vector<uint32_t> hw, sw;
    bool hw_sup = false, sw_sup = false;
    if (!run(hw_icd, hw, hw_sup) || !run(sw_icd, sw, sw_sup)) {
        std::printf("[mesh-wave-multi-atomic] FAIL (init/exec error)\n");
        return false;
    }
    if (!hw_sup || !sw_sup) {
        std::printf("[mesh-wave-multi-atomic] SKIP (mesh unsupported hw=%d sw=%d)\n", (int)hw_sup, (int)sw_sup);
        return true;
    }
    uint32_t diff = 0u, nz = 0u;
    for (size_t i = 0; i < hw.size(); ++i) {
        if (hw[i] != 0u) ++nz;
        if (hw[i] != sw[i]) ++diff;
    }
    const bool pass = (diff == 0u && nz > 10000u);
    std::printf("[mesh-wave-multi-atomic] diff=%u/%zu nz=%u -> %s\n", diff, hw.size(), nz, pass ? "PASS" : "FAIL");
    return pass;
}

static bool check_bda_copy_coalesce_alias(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Wave 3 regression (W3-2): exercises cross-call BDA buffer-copy coalescing across multiple
    // small/medium vkCmdCopyBuffer calls plus aliased VkDeviceMemory RAW/WAR hazards across distinct VkBuffers.
    constexpr uint32_t kTotalBytes = 262144u; // 256 KiB single backing memory
    auto run = [&](const std::string& icd, std::vector<uint32_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkDeviceMemory mem{};
        VkBuffer b_full{}, b_lo{}, b_mid{}, b_hi{};
        VkCommandPool cp{};
        do {
            auto mk_buf = [&](VkDeviceSize sz, VkBuffer& b) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                return ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) == VK_SUCCESS;
            };
            if (!mk_buf(kTotalBytes, b_full) || !mk_buf(131072u, b_lo) ||
                !mk_buf(131072u, b_mid) || !mk_buf(131072u, b_hi)) break;
            VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b_full, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, std::max<VkDeviceSize>(mr.size, kTotalBytes),
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &mem) != VK_SUCCESS) break;
            // b_full=[0..256K), b_lo=[0..128K), b_mid=[64K..192K) (aliases b_lo & b_hi!), b_hi=[128K..256K)
            if (ctx.BindBufferMemory(ctx.dev, b_full, mem, 0) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, b_lo,   mem, 0) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, b_mid,  mem, 65536u) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, b_hi,   mem, 131072u) != VK_SUCCESS) break;

            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, mem, 0, kTotalBytes, 0, &p) != VK_SUCCESS) break;
            auto* w = reinterpret_cast<uint32_t*>(p);
            for (uint32_t i = 0u; i < kTotalBytes / 4u; ++i)
                w[i] = (i < 16384u) ? (0xA5000000u ^ (i * 2654435761u)) : 0xDEADBEEFu;
            ctx.UnmapMemory(ctx.dev, mem);

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            if (ctx.BeginCommandBuffer(cb, &bi) != VK_SUCCESS) break;

            // Stage 1: 12 consecutive disjoint small/medium vkCmdCopyBuffer calls across distinct buffers (coalesced!)
            for (uint32_t i = 0u; i < 12u; ++i) {
                uint32_t off = i * 4096u + ((i & 1u) ? 4u : 0u); // include 4B-aligned non-16B offsets too
                uint32_t sz  = 4092u - ((i & 1u) ? 4u : 0u);
                VkBufferCopy r{off, off, sz};
                ctx.CmdCopyBuffer(cb, b_lo, b_mid, 1, &r); // mem[0..48K) -> mem[64K..112K)
            }
            // Stage 2: barrier + RAW read through aliased b_lo[64K..112K) -> b_hi[0..48K) (= mem[128K..176K))
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            for (uint32_t i = 0u; i < 6u; ++i) {
                VkBufferCopy r{65536u + i * 8192u, i * 8192u, 8192u};
                ctx.CmdCopyBuffer(cb, b_lo, b_hi, 1, &r);
            }
            // Stage 3: barrier + WAR overwrite of b_mid[0..48K) via b_full[64K..112K) while copying b_hi -> b_full[192K..240K)
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            for (uint32_t i = 0u; i < 6u; ++i) {
                VkBufferCopy r1{i * 8192u, 196608u + i * 8192u, 8192u};
                ctx.CmdCopyBuffer(cb, b_hi, b_full, 1, &r1);
                VkBufferCopy r2{49152u + (i % 2u) * 4096u, 65536u + i * 4096u, 4096u};
                ctx.CmdCopyBuffer(cb, b_lo, b_full, 1, &r2);
            }

            if (ctx.EndCommandBuffer(cb) != VK_SUCCESS) break;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;

            out.resize(kTotalBytes / 4u);
            if (ctx.MapMemory(ctx.dev, mem, 0, kTotalBytes, 0, &p) != VK_SUCCESS) break;
            std::memcpy(out.data(), p, kTotalBytes);
            ctx.UnmapMemory(ctx.dev, mem);
            ok = true;
        } while (false);

        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (b_hi) ctx.DestroyBuffer(ctx.dev, b_hi, nullptr);
        if (b_mid) ctx.DestroyBuffer(ctx.dev, b_mid, nullptr);
        if (b_lo) ctx.DestroyBuffer(ctx.dev, b_lo, nullptr);
        if (b_full) ctx.DestroyBuffer(ctx.dev, b_full, nullptr);
        if (mem) ctx.FreeMemory(ctx.dev, mem, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr);
        ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };

    std::vector<uint32_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) {
        std::printf("[bda-copy-coalesce-alias] FAIL (init/exec error)\n");
        return false;
    }
    uint32_t diff = 0u;
    for (size_t i = 0; i < hw.size(); ++i) if (hw[i] != sw[i]) ++diff;
    const bool pass = (diff == 0u);
    std::printf("[bda-copy-coalesce-alias] diff=%u/%zu -> %s\n", diff, hw.size(), pass ? "PASS" : "FAIL");
    return pass;
}

static bool check_indirect_striped_and_subscreen_quads(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Wave 3 regression (W3-3 & W3-4):
    //   1) 512x512 (tx*ty=1024) indirect heterogeneous big-triangle Mega-Batch (SM_BIN_MODE==2 + SM_DC_MEGA_BIN_STR_IND)
    //   2) 12 consecutive indexed VB-backed 2-tri alpha-blended sub-screen quads batched into Mode-4 MegaBatch (W3-3)
    const char* vs_src = R"(#version 460
layout(location = 0) in vec2 in_pos;
layout(push_constant) uniform PC { vec4 xform; vec4 col; } pc;
layout(location = 0) out vec4 v_col;
void main() {
    gl_Position = vec4(in_pos * pc.xform.zw + pc.xform.xy, 0.5, 1.0);
    v_col = pc.col;
})";
    const char* fs_src = R"(#version 460
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o_col;
void main() { o_col = v_col; })";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;

    constexpr uint32_t W = 512u, H = 512u;
    struct Push { float ox, oy, sx, sy, r, g, b, a; };
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage img{}; VkDeviceMemory im{}; VkImageView iv{};
        VkBuffer vb{}, ib{}, indb{}, rb{}; VkDeviceMemory vbm{}, ibm{}, indm{}, rbm{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkShaderModule vm{}, fm{};
        VkPipelineLayout pl{}; VkPipeline pipe_op{}, pipe_bl{}; VkCommandPool cp{};
        do {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &img) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &im) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, img, im, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img,
                VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &ivci, nullptr, &iv) != VK_SUCCESS) break;

            auto mk_hv_buf = [&](VkDeviceSize sz, VkBufferUsageFlags u, VkBuffer& b, VkDeviceMemory& m, const void* init) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
                VkMemoryRequirements bmr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &bmr);
                VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, bmr.size,
                    ctx.find_mem_type(bmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                if (ctx.AllocateMemory(ctx.dev, &bmai, nullptr, &m) != VK_SUCCESS ||
                    ctx.BindBufferMemory(ctx.dev, b, m, 0) != VK_SUCCESS) return false;
                if (init) {
                    void* p = nullptr;
                    if (ctx.MapMemory(ctx.dev, m, 0, sz, 0, &p) != VK_SUCCESS) return false;
                    std::memcpy(p, init, sz);
                    ctx.UnmapMemory(ctx.dev, m);
                }
                return true;
            };
            const float verts[8] = {-1.0f, -1.0f,  1.0f, -1.0f,  -1.0f, 1.0f,  1.0f, 1.0f};
            const uint32_t idxs[6] = {0u, 1u, 2u, 2u, 1u, 3u};
            const VkDrawIndexedIndirectCommand ind_cmds[4] = {
                {6u, 1u, 0u, 0, 0u}, {6u, 1u, 0u, 0, 0u}, {6u, 1u, 0u, 0, 0u}, {6u, 1u, 0u, 0, 0u}
            };
            if (!mk_hv_buf(sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb, vbm, verts) ||
                !mk_hv_buf(sizeof(idxs),  VK_BUFFER_USAGE_INDEX_BUFFER_BIT,  ib, ibm, idxs) ||
                !mk_hv_buf(sizeof(ind_cmds), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, indb, indm, ind_cmds) ||
                !mk_hv_buf(W * H * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rb, rbm, nullptr)) break;

            VkAttachmentDescription att{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &att, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &iv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            VkShaderModuleCreateInfo sm0{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4, vs.data()};
            VkShaderModuleCreateInfo sm1{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &sm0, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &sm1, nullptr, &fm) != VK_SUCCESS) break;

            VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Push)};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;

            auto mk_pipe = [&](bool blend, VkPipeline& out_p) {
                VkPipelineShaderStageCreateInfo st[2]{
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}};
                VkVertexInputBindingDescription vbd{0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
                VkVertexInputAttributeDescription vad{0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
                VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vbd, 1, &vad};
                VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
                VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
                VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
                VkPipelineDynamicStateCreateInfo ds_ci{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn};
                VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
                    VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
                VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
                VkPipelineColorBlendAttachmentState cba{blend ? VK_TRUE : VK_FALSE,
                    VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD,
                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, 0xFu};
                VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
                VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st,
                    &vi, &ia, nullptr, &vps, &rs, &ms_st, nullptr, &cb_st, &ds_ci, pl, rp, 0, VK_NULL_HANDLE, -1};
                return ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &out_p) == VK_SUCCESS;
            };
            if (!mk_pipe(false, pipe_op) || !mk_pipe(true, pipe_bl)) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            if (ctx.BeginCommandBuffer(cb, &bi) != VK_SUCCESS) break;

            VkClearValue cv{}; cv.color.float32[0] = 0.05f; cv.color.float32[1] = 0.08f; cv.color.float32[2] = 0.12f; cv.color.float32[3] = 1.0f;
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
            ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            VkDeviceSize voff = 0u;
            ctx.CmdBindVertexBuffers(cb, 0, 1, &vb, &voff);
            ctx.CmdBindIndexBuffer(cb, ib, 0, VK_INDEX_TYPE_UINT32);

            // Part 1: 4 indirect heterogeneous big-triangle draws with distinct scissors -> SM_BIN_MODE==2 + SM_DC_MEGA_BIN_STR_IND
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_op);
            VkViewport vp_full{0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
            ctx.CmdSetViewport(cb, 0, 1, &vp_full);
            for (uint32_t i = 0u; i < 4u; ++i) {
                VkRect2D sc{{(int32_t)(i * 32u), (int32_t)(i * 24u)}, {W - i * 48u, H - i * 40u}};
                ctx.CmdSetScissor(cb, 0, 1, &sc);
                Push pc{0.0f, 0.0f, 0.95f, 0.95f, 0.20f + 0.18f * (float)i, 0.15f + 0.12f * (float)i, 0.70f - 0.15f * (float)i, 1.0f};
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                ctx.CmdDrawIndexedIndirect(cb, indb, i * sizeof(VkDrawIndexedIndirectCommand), 1u, sizeof(VkDrawIndexedIndirectCommand));
            }

            // Part 2: 12 consecutive indexed VB-backed 2-tri alpha-blended sub-screen quads -> MegaBatch Mode-4 (W3-3)
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_bl);
            VkRect2D sc_full{{0, 0}, {W, H}};
            ctx.CmdSetScissor(cb, 0, 1, &sc_full);
            for (uint32_t i = 0u; i < 12u; ++i) {
                float ox = -0.65f + 0.11f * (float)i;
                float oy = -0.50f + 0.22f * (float)(i % 4u);
                Push pc{ox, oy, 0.28f, 0.24f, 0.90f - 0.05f * (float)i, 0.25f + 0.06f * (float)i, 0.30f + 0.04f * (float)i, 0.35f};
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                ctx.CmdDrawIndexed(cb, 6u, 1u, 0u, 0, 0u);
            }
            ctx.CmdEndRenderPass(cb);

            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &bic);
            if (ctx.EndCommandBuffer(cb) != VK_SUCCESS) break;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;

            out.resize(W * H * 4u);
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4u, 0, &p) != VK_SUCCESS) break;
            std::memcpy(out.data(), p, W * H * 4u);
            ctx.UnmapMemory(ctx.dev, rbm);
            ok = true;
        } while (false);

        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe_bl) ctx.DestroyPipeline(ctx.dev, pipe_bl, nullptr);
        if (pipe_op) ctx.DestroyPipeline(ctx.dev, pipe_op, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (indb) ctx.DestroyBuffer(ctx.dev, indb, nullptr);
        if (indm) ctx.FreeMemory(ctx.dev, indm, nullptr);
        if (ib) ctx.DestroyBuffer(ctx.dev, ib, nullptr);
        if (ibm) ctx.FreeMemory(ctx.dev, ibm, nullptr);
        if (vb) ctx.DestroyBuffer(ctx.dev, vb, nullptr);
        if (vbm) ctx.FreeMemory(ctx.dev, vbm, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (img) ctx.DestroyImage(ctx.dev, img, nullptr);
        if (im) ctx.FreeMemory(ctx.dev, im, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr);
        ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };

    std::vector<uint8_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw)) {
        std::printf("[indirect-striped-subscreen-quads] FAIL (init/exec error)\n");
        return false;
    }
    uint32_t max_err = 0u, diff_gt1 = 0u;
    for (size_t i = 0; i < hw.size(); ++i) {
        uint32_t d = (hw[i] > sw[i]) ? (uint32_t)(hw[i] - sw[i]) : (uint32_t)(sw[i] - hw[i]);
        if (d > max_err) max_err = d;
        if (d > 1u) ++diff_gt1;
    }
    const bool pass = (diff_gt1 == 0u && max_err <= 1u);
    std::printf("[indirect-striped-subscreen-quads] max_err=%u diff_gt1=%u -> %s\n", max_err, diff_gt1, pass ? "PASS" : "FAIL");
    return pass;
}

static bool check_vtx_binding_9_15(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Regression for SM_MAX_VTX_BINDINGS 8 -> 16 (Vulkan 1.0 spec minimum):
    // Exercises vertex bindings 0 (pos), 8 (per-vertex vec4), 12 (per-instance vec4),
    // and 15 (per-vertex R8G8B8A8_UINT, verifying both VB 15 tail word 63 and sm_cur_vs._p2 zero barrier).
    const char* vs_src = R"(#version 460
layout(location=0) in vec2  a_pos;
layout(location=1) in vec4  a_col8;
layout(location=2) in vec4  a_inst12;
layout(location=3) in uvec4 a_u15;
layout(location=0) out vec4 v_col;
void main() {
    vec2 p = a_pos * 0.42 + a_inst12.xy;
    gl_Position = vec4(p, 0.5, 1.0);
    v_col = vec4(
        clamp(a_col8.r * 0.5 + a_inst12.z * 0.5, 0.0, 1.0),
        clamp(a_col8.g * 0.5 + float(a_u15.y) / 255.0 * 0.5, 0.0, 1.0),
        clamp(float(a_u15.z) / 255.0 * 0.75 + a_inst12.w * 0.25, 0.0, 1.0),
        1.0);
})";
    const char* fs_src = R"(#version 460
layout(location=0) in vec4 v_col;
layout(location=0) out vec4 o_col;
void main() { o_col = v_col; })";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    const float vb0_data[12] = {
        -1.0f,-1.0f,  1.0f,-1.0f,  1.0f, 1.0f,
        -1.0f,-1.0f,  1.0f, 1.0f, -1.0f, 1.0f,
    };
    const float vb8_data[24] = {
        0.2f, 0.8f, 0.0f, 1.0f,  0.9f, 0.2f, 0.0f, 1.0f,  0.7f, 0.9f, 0.0f, 1.0f,
        0.2f, 0.8f, 0.0f, 1.0f,  0.7f, 0.9f, 0.0f, 1.0f,  0.4f, 0.5f, 0.0f, 1.0f,
    };
    const float vb12_data[16] = {
        -0.5f, -0.5f, 0.2f, 0.1f,
         0.5f, -0.5f, 0.6f, 0.4f,
        -0.5f,  0.5f, 0.9f, 0.7f,
         0.5f,  0.5f, 0.3f, 1.0f,
    };
    const uint8_t vb15_data[24] = {
        16,  64, 200, 255,   32, 128, 120, 255,   48, 240,  40, 255,
        16,  64, 200, 255,   48, 240,  40, 255,   96, 180, 160, 255,
    };
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage img{}; VkDeviceMemory im{}; VkImageView iv{};
        VkBuffer db{}, vb[4]{}; VkDeviceMemory dbm{}, vbm[4]{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkShaderModule vm{}, fm{};
        VkPipelineLayout pl{}; VkPipeline pipe{}; VkCommandPool cp{}; VkCommandBuffer cb{};
        auto make_vb = [&](int idx, const void* src, VkDeviceSize sz) -> bool {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &vb[idx]) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, vb[idx], &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &vbm[idx]) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, vb[idx], vbm[idx], 0) != VK_SUCCESS) return false;
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, vbm[idx], 0, sz, 0, &p) != VK_SUCCESS) return false;
            std::memcpy(p, src, (size_t)sz);
            ctx.UnmapMemory(ctx.dev, vbm[idx]);
            return true;
        };
        do {
            if (!make_vb(0, vb0_data, sizeof(vb0_data)) || !make_vb(1, vb8_data, sizeof(vb8_data)) ||
                !make_vb(2, vb12_data, sizeof(vb12_data)) || !make_vb(3, vb15_data, sizeof(vb15_data))) break;
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE,
                0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &img) != VK_SUCCESS) break;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &im) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, img, im, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &ivci, nullptr, &iv) != VK_SUCCESS) break;
            VkAttachmentDescription ad{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference ar{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ar, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &iv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo vci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size() * 4u, vs.data()};
            VkShaderModuleCreateInfo fci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * 4u, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vci, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &fci, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
            };
            VkVertexInputBindingDescription vbd[4]{
                {0u,  8u,  VK_VERTEX_INPUT_RATE_VERTEX},
                {8u,  16u, VK_VERTEX_INPUT_RATE_VERTEX},
                {12u, 16u, VK_VERTEX_INPUT_RATE_INSTANCE},
                {15u, 4u,  VK_VERTEX_INPUT_RATE_VERTEX},
            };
            VkVertexInputAttributeDescription vad[4]{
                {0u, 0u,  VK_FORMAT_R32G32_SFLOAT,       0u},
                {1u, 8u,  VK_FORMAT_R32G32B32A32_SFLOAT, 0u},
                {2u, 12u, VK_FORMAT_R32G32B32A32_SFLOAT, 0u},
                {3u, 15u, VK_FORMAT_R8G8B8A8_UINT,       0u},
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 4u, vbd, 4u, vad};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkViewport vp{0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
                VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState ba{}; ba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo bs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &ba};
            VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &bs, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe) != VK_SUCCESS) break;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4ull,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &db) != VK_SUCCESS) break;
            VkMemoryRequirements dmr{}; ctx.GetBufferMemoryRequirements(ctx.dev, db, &dmr);
            VkMemoryAllocateInfo dmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dmr.size,
                ctx.find_mem_type(dmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &dmai, nullptr, &dbm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, db, dbm, 0) != VK_SUCCESS) break;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue cv{};
            VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &cv};
            ctx.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize zoff = 0u;
            ctx.CmdBindVertexBuffers(cb, 0u,  1u, &vb[0], &zoff);
            ctx.CmdBindVertexBuffers(cb, 8u,  1u, &vb[1], &zoff);
            ctx.CmdBindVertexBuffers(cb, 12u, 1u, &vb[2], &zoff);
            ctx.CmdBindVertexBuffers(cb, 15u, 1u, &vb[3], &zoff);
            ctx.CmdDraw(cb, 6u, 4u, 0u, 0u);
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, db, 1, &bic);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* p = nullptr;
            if (ctx.MapMemory(ctx.dev, dbm, 0, W * H * 4ull, 0, &p) != VK_SUCCESS) break;
            out.resize(W * H * 4ull);
            std::memcpy(out.data(), p, W * H * 4ull);
            ctx.UnmapMemory(ctx.dev, dbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (db) ctx.DestroyBuffer(ctx.dev, db, nullptr);
        if (dbm) ctx.FreeMemory(ctx.dev, dbm, nullptr);
        for (int i = 0; i < 4; ++i) {
            if (vb[i]) ctx.DestroyBuffer(ctx.dev, vb[i], nullptr);
            if (vbm[i]) ctx.FreeMemory(ctx.dev, vbm[i], nullptr);
        }
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (iv) ctx.DestroyImageView(ctx.dev, iv, nullptr);
        if (img) ctx.DestroyImage(ctx.dev, img, nullptr);
        if (im) ctx.FreeMemory(ctx.dev, im, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint8_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw) || hw.size() != sw.size()) return false;
    size_t max_err = 0, diff_px = 0, non_zero = 0;
    for (size_t i = 0; i < W * H; ++i) {
        if (hw[i * 4 + 0] > 0 || hw[i * 4 + 1] > 0 || hw[i * 4 + 2] > 0) ++non_zero;
        size_t pe = 0;
        for (size_t c = 0; c < 4; ++c) {
            size_t e = (size_t)std::abs((int)hw[i * 4 + c] - (int)sw[i * 4 + c]);
            if (e > pe) pe = e;
        }
        if (pe > max_err) max_err = pe;
        if (pe > 1u) ++diff_px;
    }
    const bool pass = (non_zero > 2000u) && (diff_px == 0u);
    std::printf("[vtx-binding-9-15] px=%zu/%u diff_gt1=%zu max_err=%zu -> %s\n",
                non_zero, W * H, diff_px, max_err, pass ? "PASS" : "FAIL");
    return pass;
}


static bool check_3d_image_query_levels_in_loop(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Regression for Bug #1 (ff7_remake): 3D OpImageQueryLevels inside a loop must be outlined
    // into a DontInline helper to avoid NVVM SIGSEGV while matching HW bit-for-bit.
    const char* vs_src = R"(#version 460
layout(location = 0) out vec2 v_uv;
void main() {
    const vec2 p[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
    v_uv = p[gl_VertexIndex] * 0.5 + 0.5;
})";
    const char* fs_src = R"(#version 460
layout(set = 0, binding = 0) uniform sampler3D u_tex3d;
layout(push_constant) uniform PC { int iters; } pc;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    int lvls = 1;
    vec3 acc = vec3(0.0);
    for (int i = 0; i < pc.iters; ++i) {
        lvls = textureQueryLevels(u_tex3d);
        acc += textureLod(u_tex3d, vec3(clamp(v_uv, 0.0, 1.0), 0.5), float(min(i, lvls - 1))).rgb;
    }
    o_col = vec4(acc / float(max(lvls, 1)), float(lvls) / 4.0);
})";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out_rgba) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage cim{}, t3d{}; VkDeviceMemory cm{}, tm{}; VkImageView cv{}, t3v{};
        VkSampler samp{}; VkBuffer stg{}, rb{}; VkDeviceMemory stgm{}, rbm{};
        VkDescriptorSetLayout dsl{}; VkDescriptorPool dp{}; VkDescriptorSet ds{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm{}; VkPipeline pipe{}; VkCommandPool cp{};
        do {
            VkImageCreateInfo cci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &cci, nullptr, &cim) != VK_SUCCESS) break;
            VkMemoryRequirements cmr{}; ctx.GetImageMemoryRequirements(ctx.dev, cim, &cmr);
            VkMemoryAllocateInfo cmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, cmr.size,
                ctx.find_mem_type(cmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &cmai, nullptr, &cm) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, cim, cm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo cvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, cim,
                VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &cvci, nullptr, &cv) != VK_SUCCESS) break;

            VkImageCreateInfo tci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_3D,
                VK_FORMAT_R8G8B8A8_UNORM, {4, 4, 4}, 3, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &tci, nullptr, &t3d) != VK_SUCCESS) break;
            VkMemoryRequirements tmr{}; ctx.GetImageMemoryRequirements(ctx.dev, t3d, &tmr);
            VkMemoryAllocateInfo tmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, tmr.size,
                ctx.find_mem_type(tmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &tmai, nullptr, &tm) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, t3d, tm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo tvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, t3d,
                VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 3, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &tvci, nullptr, &t3v) != VK_SUCCESS) break;

            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.maxLod = 10.0f;
            if (ctx.CreateSampler(ctx.dev, &sci, nullptr, &samp) != VK_SUCCESS) break;

            // Staging buffer for 3D mips: 64*4 + 8*4 + 1*4 = 292 bytes
            const VkDeviceSize stg_sz = (64u + 8u + 1u) * 4u;
            VkBufferCreateInfo sbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, stg_sz,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &sbci, nullptr, &stg) != VK_SUCCESS) break;
            VkMemoryRequirements smr{}; ctx.GetBufferMemoryRequirements(ctx.dev, stg, &smr);
            VkMemoryAllocateInfo smai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, smr.size,
                ctx.find_mem_type(smr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &smai, nullptr, &stgm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, stg, stgm, 0) != VK_SUCCESS) break;
            void* sp = nullptr;
            if (ctx.MapMemory(ctx.dev, stgm, 0, stg_sz, 0, &sp) != VK_SUCCESS) break;
            uint8_t* su = static_cast<uint8_t*>(sp);
            for (uint32_t i = 0; i < 64u; ++i) { su[i*4+0]=60; su[i*4+1]=120; su[i*4+2]=180; su[i*4+3]=255; }
            for (uint32_t i = 0; i < 8u; ++i)  { uint32_t o=(64u+i)*4u; su[o+0]=180; su[o+1]=60; su[o+2]=120; su[o+3]=255; }
            { uint32_t o=72u*4u; su[o+0]=120; su[o+1]=180; su[o+2]=60; su[o+3]=255; }
            ctx.UnmapMemory(ctx.dev, stgm);

            VkBufferCreateInfo rbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4ull,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &rbci, nullptr, &rb) != VK_SUCCESS) break;
            VkMemoryRequirements rmr{}; ctx.GetBufferMemoryRequirements(ctx.dev, rb, &rmr);
            VkMemoryAllocateInfo rmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, rmr.size,
                ctx.find_mem_type(rmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &rmai, nullptr, &rbm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, rb, rbm, 0) != VK_SUCCESS) break;

            VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) break;
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds) != VK_SUCCESS) break;
            VkDescriptorImageInfo dii{samp, t3v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &wds, 0, nullptr);

            VkAttachmentDescription att{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &att, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &cv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4u};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo vmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size()*4, vs.data()};
            VkShaderModuleCreateInfo fmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size()*4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vmci, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &fmci, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo st[2] = {
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
                VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState ba{}; ba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo bs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &ba};
            VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &bs, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkImageMemoryBarrier b_to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                t3d, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 3, 0, 1}};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b_to_dst);
            VkBufferImageCopy cps[3]{};
            cps[0] = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0,0,0}, {4,4,4}};
            cps[1] = {64u*4u, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1}, {0,0,0}, {2,2,2}};
            cps[2] = {72u*4u, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 2, 0, 1}, {0,0,0}, {1,1,1}};
            ctx.CmdCopyBufferToImage(cb, stg, t3d, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 3, cps);
            VkImageMemoryBarrier b_to_sr{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                t3d, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 3, 0, 1}};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b_to_sr);

            VkClearValue cv_clr{};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv_clr};
            ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
            int32_t iters = 3;
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4u, &iters);
            ctx.CmdDraw(cb, 3, 1, 0, 0);
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy rbc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0,0,0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, cim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &rbc);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
                ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* rp_ptr = nullptr;
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4ull, 0, &rp_ptr) != VK_SUCCESS) break;
            out_rgba.assign(static_cast<uint8_t*>(rp_ptr), static_cast<uint8_t*>(rp_ptr) + W * H * 4ull);
            ctx.UnmapMemory(ctx.dev, rbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (stg) ctx.DestroyBuffer(ctx.dev, stg, nullptr);
        if (stgm) ctx.FreeMemory(ctx.dev, stgm, nullptr);
        if (samp) ctx.DestroySampler(ctx.dev, samp, nullptr);
        if (t3v) ctx.DestroyImageView(ctx.dev, t3v, nullptr);
        if (t3d) ctx.DestroyImage(ctx.dev, t3d, nullptr);
        if (tm) ctx.FreeMemory(ctx.dev, tm, nullptr);
        if (cv) ctx.DestroyImageView(ctx.dev, cv, nullptr);
        if (cim) ctx.DestroyImage(ctx.dev, cim, nullptr);
        if (cm) ctx.FreeMemory(ctx.dev, cm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint8_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw) || hw.size() != sw.size()) {
        std::fprintf(stderr, "[conformance 3d_query_levels_loop] FAIL (execution)\n");
        return false;
    }
    int max_diff = 0;
    for (size_t i = 0; i < hw.size(); ++i) max_diff = std::max(max_diff, std::abs((int)hw[i] - (int)sw[i]));
    bool ok = (max_diff <= 1) && (sw[3] >= 188 && sw[3] <= 194); // 3/4 * 255 = 191
    std::printf("[conformance 3d_query_levels_loop] max_diff=%d sw_px0=(%u,%u,%u,%u) -> %s\n",
                max_diff, sw[0], sw[1], sw[2], sw[3], ok ? "PASS" : "FAIL");
    return ok;
}

static bool check_ro_ssbo_oob_robust2(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Regression for Bugs #2a/#4 (lies_of_p / god_of_war): runtime-sized readonly SSBO OOB reads
    // must remain bounds-clamped (returning 0 under robustBufferAccess2) with zero DEVICE_LOST.
    const char* vs_src = R"(#version 460
void main() {
    const vec2 p[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
})";
    const char* fs_src = R"(#version 460
layout(std430, set = 0, binding = 0) readonly buffer InData { vec4 vals[]; } b;
layout(push_constant) uniform PC { uint ib_idx; uint oob_idx; } pc;
layout(location = 0) out vec4 o_col;
void main() {
    uint idx = (gl_FragCoord.x < 32.0) ? pc.ib_idx : pc.oob_idx;
    vec4 v = b.vals[idx];
    o_col = vec4(v.rgb, 1.0);
})";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out_rgba) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage cim{}; VkDeviceMemory cm{}; VkImageView cv{};
        VkBuffer ssbo{}, rb{}; VkDeviceMemory ssbom{}, rbm{};
        VkDescriptorSetLayout dsl{}; VkDescriptorPool dp{}; VkDescriptorSet ds{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm{}; VkPipeline pipe{}; VkCommandPool cp{};
        do {
            VkImageCreateInfo cci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &cci, nullptr, &cim) != VK_SUCCESS) break;
            VkMemoryRequirements cmr{}; ctx.GetImageMemoryRequirements(ctx.dev, cim, &cmr);
            VkMemoryAllocateInfo cmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, cmr.size,
                ctx.find_mem_type(cmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &cmai, nullptr, &cm) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, cim, cm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo cvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, cim,
                VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &cvci, nullptr, &cv) != VK_SUCCESS) break;

            const float init_v[16] = {
                0.1f, 0.2f, 0.3f, 1.0f,
                0.25f, 0.5f, 0.75f, 1.0f,
                0.8f, 0.4f, 0.2f, 1.0f,
                1.0f, 1.0f, 1.0f, 1.0f,
            };
            VkBufferCreateInfo sbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sizeof(init_v),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &sbci, nullptr, &ssbo) != VK_SUCCESS) break;
            VkMemoryRequirements smr{}; ctx.GetBufferMemoryRequirements(ctx.dev, ssbo, &smr);
            VkMemoryAllocateInfo smai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, smr.size,
                ctx.find_mem_type(smr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &smai, nullptr, &ssbom) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, ssbo, ssbom, 0) != VK_SUCCESS) break;
            void* sp = nullptr;
            if (ctx.MapMemory(ctx.dev, ssbom, 0, sizeof(init_v), 0, &sp) != VK_SUCCESS) break;
            std::memcpy(sp, init_v, sizeof(init_v));
            ctx.UnmapMemory(ctx.dev, ssbom);

            VkBufferCreateInfo rbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4ull,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &rbci, nullptr, &rb) != VK_SUCCESS) break;
            VkMemoryRequirements rmr{}; ctx.GetBufferMemoryRequirements(ctx.dev, rb, &rmr);
            VkMemoryAllocateInfo rmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, rmr.size,
                ctx.find_mem_type(rmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &rmai, nullptr, &rbm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, rb, rbm, 0) != VK_SUCCESS) break;

            VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) break;
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds) != VK_SUCCESS) break;
            VkDescriptorBufferInfo dbi{ssbo, 0, sizeof(init_v)};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi, nullptr};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &wds, 0, nullptr);

            VkAttachmentDescription att{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &att, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &cv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8u};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo vmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size()*4, vs.data()};
            VkShaderModuleCreateInfo fmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size()*4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vmci, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &fmci, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo st[2] = {
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {W, H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
                VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState ba{}; ba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo bs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &ba};
            VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &bs, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue cv_clr{};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv_clr};
            ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
            uint32_t pc_d[2] = {1u, 2048u};
            ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8u, pc_d);
            ctx.CmdDraw(cb, 3, 1, 0, 0);
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy rbc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0,0,0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, cim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &rbc);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
                ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* rp_ptr = nullptr;
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4ull, 0, &rp_ptr) != VK_SUCCESS) break;
            out_rgba.assign(static_cast<uint8_t*>(rp_ptr), static_cast<uint8_t*>(rp_ptr) + W * H * 4ull);
            ctx.UnmapMemory(ctx.dev, rbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (ssbo) ctx.DestroyBuffer(ctx.dev, ssbo, nullptr);
        if (ssbom) ctx.FreeMemory(ctx.dev, ssbom, nullptr);
        if (cv) ctx.DestroyImageView(ctx.dev, cv, nullptr);
        if (cim) ctx.DestroyImage(ctx.dev, cim, nullptr);
        if (cm) ctx.FreeMemory(ctx.dev, cm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint8_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw) || hw.size() != sw.size()) {
        std::fprintf(stderr, "[conformance ro_ssbo_oob_robust2] FAIL (execution)\n");
        return false;
    }
    int max_diff = 0;
    for (size_t i = 0; i < hw.size(); ++i) max_diff = std::max(max_diff, std::abs((int)hw[i] - (int)sw[i]));
    const size_t ib_off = (16u * W + 8u) * 4u;
    const size_t oob_off = (16u * W + 48u) * 4u;
    bool ok = (max_diff <= 1) && sw[ib_off + 0] >= 60 && sw[oob_off + 0] == 0 && sw[oob_off + 1] == 0 && sw[oob_off + 2] == 0;
    std::printf("[conformance ro_ssbo_oob_robust2] max_diff=%d ib=(%u,%u,%u) oob=(%u,%u,%u) -> %s\n",
                max_diff, sw[ib_off], sw[ib_off+1], sw[ib_off+2], sw[oob_off], sw[oob_off+1], sw[oob_off+2], ok ? "PASS" : "FAIL");
    return ok;
}

static bool check_single_m5_curast_vis_leak_and_d16_dbias(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Regression for Bug #2b (lies_of_p) + D16_UNORM bit-20 legacy draw_id collision:
    //   RP1: Single-draw Mode-5 depth-only alpha-test (push-desc forces !can_batch -> draw_single.cpp)
    //        with 1024 4x4px micro-triangles (bw*bh <= 128) on 128x128 D16_UNORM with depth bias.
    //        Must disable CuRast (SM_BIN_F2_NO_CURAST_BYPASS) so micro-tris are not dropped from depth
    //        and never leak stale tid entries into S.vis_buf!
    //   RP2: Multi-draw MegaBatch (K=6) on 128x128 overwriting S.tri_setup_buf with draw_id=0..5.
    //   RP3: Single-draw non-batched color + D16_UNORM depth-bias pass (64x128, 8 small tris in [0..16,0..16])
    //        reading a UBO color. Any leaked S.vis_buf entry from RP1 corrupts uncovered pixels via draw_id=5,
    //        and bit-20 collision would shift g_draw_id12 to 1 and corrupt covered pixels!
    const char* vs_grid = R"(#version 460
layout(set = 0, binding = 0) uniform U0 { vec4 z_cfg; } u0;
layout(location = 0) flat out uint v_cell;
void main() {
    uint tri = uint(gl_VertexIndex) / 3u;
    uint vi  = uint(gl_VertexIndex) % 3u;
    uint cx = tri & 31u;
    uint cy = (tri >> 5u) & 31u;
    float x0 = -1.0 + float(cx) * (2.0 / 32.0);
    float y0 = -1.0 + float(cy) * (2.0 / 32.0);
    float dx = 2.0 / 32.0;
    vec2 p = (vi == 0u) ? vec2(x0, y0) : ((vi == 1u) ? vec2(x0 + dx, y0) : vec2(x0, y0 + dx));
    gl_Position = vec4(p, u0.z_cfg.x, 1.0);
    v_cell = cx + cy;
})";
    const char* fs_m5_disc = R"(#version 460
layout(set = 0, binding = 0) uniform U0 { vec4 z_cfg; } u0;
layout(location = 0) flat in uint v_cell;
void main() {
    if (((v_cell & 1u) == 1u) && u0.z_cfg.y > 0.5) discard;
})";
    const char* vs_batch = R"(#version 460
layout(push_constant) uniform PC { vec4 color; float z; uint pad0, pad1, pad2; } pc;
layout(location = 0) out vec4 v_col;
void main() {
    uint tri = uint(gl_VertexIndex) / 3u;
    uint vi  = uint(gl_VertexIndex) % 3u;
    uint cx = tri & 15u;
    uint cy = (tri >> 4u) & 15u;
    float x0 = -1.0 + float(cx) * (2.0 / 16.0);
    float y0 = -1.0 + float(cy) * (2.0 / 16.0);
    float dx = 2.0 / 16.0;
    vec2 p = (vi == 0u) ? vec2(x0, y0) : ((vi == 1u) ? vec2(x0 + dx, y0) : vec2(x0, y0 + dx));
    gl_Position = vec4(p, pc.z, 1.0);
    v_col = pc.color;
})";
    const char* fs_batch = R"(#version 460
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o_col;
void main() { o_col = v_col; })";
    const char* vs_rp3 = R"(#version 460
void main() {
    uint tri = uint(gl_VertexIndex) / 3u;
    uint vi  = uint(gl_VertexIndex) % 3u;
    float ox = -1.0 + float(tri & 3u) * 0.125;
    float oy = -1.0 + float((tri >> 2u) & 1u) * 0.125;
    vec2 p = (vi == 0u) ? vec2(ox, oy) : ((vi == 1u) ? vec2(ox + 0.125, oy) : vec2(ox, oy + 0.125));
    gl_Position = vec4(p, 0.5, 1.0);
})";
    const char* fs_rp3 = R"(#version 460
layout(set = 0, binding = 0) uniform UCol { vec4 col; } ucol;
layout(location = 0) out vec4 o_col;
void main() { o_col = ucol.col; })";

    std::vector<uint32_t> spv_vg, spv_fg, spv_vb, spv_fb, spv_v3, spv_f3;
    if (!compile_glsl(vs_grid, "vert", spv_vg) || !compile_glsl(fs_m5_disc, "frag", spv_fg) ||
        !compile_glsl(vs_batch, "vert", spv_vb) || !compile_glsl(fs_batch, "frag", spv_fb) ||
        !compile_glsl(vs_rp3, "vert", spv_v3) || !compile_glsl(fs_rp3, "frag", spv_f3)) return false;

    constexpr uint32_t W1 = 128u, H1 = 128u, W3 = 64u, H3 = 128u;
    auto run = [&](const std::string& icd, std::vector<uint16_t>& out_d16, std::vector<uint8_t>& out_rgba3) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        if (!ctx.CmdPushDescriptorSetKHR) { ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr); return false; }
        bool ok = false;
        VkImage d1{}, c2{}, d2{}, c3{}, d3{};
        VkDeviceMemory d1m{}, c2m{}, d2m{}, c3m{}, d3m{};
        VkImageView d1v{}, c2v{}, d2v{}, c3v{}, d3v{};
        VkBuffer u0b{}, u3b{}, rbd{}, rbc{};
        VkDeviceMemory u0m{}, u3m{}, rbdm{}, rbcm{};
        VkDescriptorSetLayout dsl_push{}, dsl_u3{};
        VkDescriptorPool dp{}; VkDescriptorSet ds_u3{};
        VkRenderPass rp1{}, rp2{}, rp3{};
        VkFramebuffer fb1{}, fb2{}, fb3{};
        VkPipelineLayout pl1{}, pl2{}, pl3{};
        VkShaderModule mvg{}, mfg{}, mvb{}, mfb{}, mv3{}, mf3{};
        VkPipeline p1{}, p2{}, p3{};
        VkCommandPool cp{};
        auto mk_img = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags u, VkImageAspectFlags asp,
                          VkImage& im, VkDeviceMemory& m, VkImageView& iv) -> bool {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {w, h, 1},
                1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, im, m, 0) != VK_SUCCESS) return false;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {asp, 0, 1, 0, 1}};
            return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
        };
        auto mk_buf = [&](VkDeviceSize sz, VkBufferUsageFlags u, VkBuffer& b, VkDeviceMemory& m, const void* init) -> bool {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, b, m, 0) != VK_SUCCESS) return false;
            if (init) {
                void* p = nullptr;
                if (ctx.MapMemory(ctx.dev, m, 0, sz, 0, &p) != VK_SUCCESS) return false;
                std::memcpy(p, init, sz);
                ctx.UnmapMemory(ctx.dev, m);
            }
            return true;
        };
        do {
            if (!mk_img(W1, H1, VK_FORMAT_D16_UNORM, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, d1, d1m, d1v)) break;
            if (!mk_img(W1, H1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, c2, c2m, c2v)) break;
            if (!mk_img(W1, H1, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, d2, d2m, d2v)) break;
            if (!mk_img(W3, H3, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, c3, c3m, c3v)) break;
            if (!mk_img(W3, H3, VK_FORMAT_D16_UNORM, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, d3, d3m, d3v)) break;

            const float u0_init[4] = {0.5f, 1.0f, 0.0f, 0.0f};
            const float u3_init[4] = {0.2f, 0.8f, 0.4f, 1.0f};
            if (!mk_buf(sizeof(u0_init), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, u0b, u0m, u0_init)) break;
            if (!mk_buf(sizeof(u3_init), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, u3b, u3m, u3_init)) break;
            if (!mk_buf(W1 * H1 * 2ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rbd, rbdm, nullptr)) break;
            if (!mk_buf(W3 * H3 * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rbc, rbcm, nullptr)) break;

            VkDescriptorSetLayoutBinding bp0{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dslp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 1, &bp0};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslp_ci, nullptr, &dsl_push) != VK_SUCCESS) break;

            VkDescriptorSetLayoutBinding bu3{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dslu_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &bu3};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslu_ci, nullptr, &dsl_u3) != VK_SUCCESS) break;
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl_u3};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds_u3) != VK_SUCCESS) break;
            VkDescriptorBufferInfo u3bi{u3b, 0, sizeof(u3_init)};
            VkWriteDescriptorSet wu3{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_u3, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &u3bi, nullptr};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &wu3, 0, nullptr);

            // RP1: Depth-only D16_UNORM
            VkAttachmentDescription a1{0, VK_FORMAT_D16_UNORM, VK_SAMPLE_COUNT_1_BIT,
                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference dref1{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd1{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 0, nullptr, nullptr, &dref1, 0, nullptr};
            VkRenderPassCreateInfo rpci1{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &a1, 1, &sd1, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci1, nullptr, &rp1) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci1{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp1, 1, &d1v, W1, H1, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci1, nullptr, &fb1) != VK_SUCCESS) break;

            // RP2: Color + D32F
            VkAttachmentDescription a2[2] = {
                {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                {0, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
            };
            VkAttachmentReference c2r{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkAttachmentReference d2r{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd2{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &c2r, nullptr, &d2r, 0, nullptr};
            VkRenderPassCreateInfo rpci2{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, a2, 1, &sd2, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci2, nullptr, &rp2) != VK_SUCCESS) break;
            VkImageView fb2v[2] = {c2v, d2v};
            VkFramebufferCreateInfo fbci2{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp2, 2, fb2v, W1, H1, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci2, nullptr, &fb2) != VK_SUCCESS) break;

            // RP3: Color + D16_UNORM
            VkAttachmentDescription a3[2] = {
                {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                {0, VK_FORMAT_D16_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
            };
            VkSubpassDescription sd3{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &c2r, nullptr, &d2r, 0, nullptr};
            VkRenderPassCreateInfo rpci3{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, a3, 1, &sd3, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci3, nullptr, &rp3) != VK_SUCCESS) break;
            VkImageView fb3v[2] = {c3v, d3v};
            VkFramebufferCreateInfo fbci3{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp3, 2, fb3v, W3, H3, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci3, nullptr, &fb3) != VK_SUCCESS) break;

            VkPipelineLayoutCreateInfo pl1ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_push, 0, nullptr};
            VkPushConstantRange pcr2{VK_SHADER_STAGE_VERTEX_BIT, 0, 32u};
            VkPipelineLayoutCreateInfo pl2ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr2};
            VkPipelineLayoutCreateInfo pl3ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_u3, 0, nullptr};
            if (ctx.CreatePipelineLayout(ctx.dev, &pl1ci, nullptr, &pl1) != VK_SUCCESS ||
                ctx.CreatePipelineLayout(ctx.dev, &pl2ci, nullptr, &pl2) != VK_SUCCESS ||
                ctx.CreatePipelineLayout(ctx.dev, &pl3ci, nullptr, &pl3) != VK_SUCCESS) break;

            auto mk_sm = [&](const std::vector<uint32_t>& s, VkShaderModule& m) {
                VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, s.size()*4, s.data()};
                return ctx.CreateShaderModule(ctx.dev, &ci, nullptr, &m) == VK_SUCCESS;
            };
            if (!mk_sm(spv_vg, mvg) || !mk_sm(spv_fg, mfg) || !mk_sm(spv_vb, mvb) ||
                !mk_sm(spv_fb, mfb) || !mk_sm(spv_v3, mv3) || !mk_sm(spv_f3, mf3)) break;

            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState ba{}; ba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo bs0{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            VkPipelineColorBlendStateCreateInfo bs1{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &ba};

            // Pipe 1: Mode 5 depth-only discard + D16_UNORM depth bias
            {
                VkPipelineShaderStageCreateInfo st[2] = {
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, mvg, "main", nullptr},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, mfg, "main", nullptr},
                };
                VkViewport vp{0, 0, (float)W1, (float)H1, 0.0f, 1.0f}; VkRect2D sc{{0,0},{W1,H1}};
                VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
                VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
                    VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_TRUE, -1.0f, 0.0f, 0.0f, 1.0f};
                VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
                    VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS, VK_FALSE, VK_FALSE, {}, {}, 0.0f, 1.0f};
                VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &bs0, nullptr, pl1, rp1, 0};
                if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p1) != VK_SUCCESS) break;
            }
            // Pipe 2: MegaBatch opaque
            {
                VkPipelineShaderStageCreateInfo st[2] = {
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, mvb, "main", nullptr},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, mfb, "main", nullptr},
                };
                VkViewport vp{0, 0, (float)W1, (float)H1, 0.0f, 1.0f}; VkRect2D sc{{0,0},{W1,H1}};
                VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
                VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
                    VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
                VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
                    VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS, VK_FALSE, VK_FALSE, {}, {}, 0.0f, 1.0f};
                VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &bs1, nullptr, pl2, rp2, 0};
                if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p2) != VK_SUCCESS) break;
            }
            // Pipe 3: Single-draw non-batched (depthTest=FALSE -> !can_batch) + D16_UNORM depth bias + bindless UBO FS
            {
                VkPipelineShaderStageCreateInfo st[2] = {
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, mv3, "main", nullptr},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, mf3, "main", nullptr},
                };
                VkViewport vp{0, 0, (float)W3, (float)H3, 0.0f, 1.0f}; VkRect2D sc{{0,0},{W3,H3}};
                VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
                VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
                    VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_TRUE, -1.0f, 0.0f, 0.0f, 1.0f};
                VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
                    VK_FALSE, VK_FALSE, VK_COMPARE_OP_ALWAYS, VK_FALSE, VK_FALSE, {}, {}, 0.0f, 1.0f};
                VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, &ds, &bs1, nullptr, pl3, rp3, 0};
                if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p3) != VK_SUCCESS) break;
            }

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);

            // RP1: Single-draw Mode 5 depth-only alpha-test (1024 4x4px micro-tris)
            VkClearValue clr1{}; clr1.depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpb1{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp1, fb1, {{0,0},{W1,H1}}, 1, &clr1};
            ctx.CmdBeginRenderPass(cb, &rpb1, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p1);
            VkDescriptorBufferInfo u0bi{u0b, 0, sizeof(u0_init)};
            VkWriteDescriptorSet wp0{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &u0bi, nullptr};
            ctx.CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl1, 0, 1, &wp0);
            ctx.CmdDraw(cb, 1024u * 3u, 1, 0, 0);
            ctx.CmdEndRenderPass(cb);

            // RP2: K=6 MegaBatch filling tri_setup_buf with draw_id=0..5
            VkClearValue clr2[2]{}; clr2[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpb2{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp2, fb2, {{0,0},{W1,H1}}, 2, clr2};
            ctx.CmdBeginRenderPass(cb, &rpb2, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p2);
            for (uint32_t d = 0; d < 6u; ++d) {
                struct { float col[4]; float z; uint32_t pad[3]; } pc2 = {{0.1f*d, 0.2f, 0.9f-0.1f*d, 1.0f}, 0.8f - 0.1f*d, {0,0,0}};
                ctx.CmdPushConstants(cb, pl2, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2), &pc2);
                ctx.CmdDraw(cb, 256u * 3u, 1, 0, 0);
            }
            ctx.CmdEndRenderPass(cb);

            // RP3: Single-draw 64x128 with 8 tiny triangles in top-left + D16_UNORM depth bias
            VkClearValue clr3[2]{}; clr3[0].color = {{0.05f, 0.1f, 0.15f, 1.0f}}; clr3[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpb3{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp3, fb3, {{0,0},{W3,H3}}, 2, clr3};
            ctx.CmdBeginRenderPass(cb, &rpb3, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p3);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl3, 0, 1, &ds_u3, 0, nullptr);
            ctx.CmdDraw(cb, 8u * 3u, 1, 0, 0);
            ctx.CmdEndRenderPass(cb);

            VkBufferImageCopy cp_d1{0, 0, 0, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, {0,0,0}, {W1, H1, 1}};
            ctx.CmdCopyImageToBuffer(cb, d1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbd, 1, &cp_d1);
            VkBufferImageCopy cp_c3{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0,0,0}, {W3, H3, 1}};
            ctx.CmdCopyImageToBuffer(cb, c3, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbc, 1, &cp_c3);
            ctx.EndCommandBuffer(cb);

            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
                ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;

            void* pd = nullptr;
            if (ctx.MapMemory(ctx.dev, rbdm, 0, W1 * H1 * 2ull, 0, &pd) != VK_SUCCESS) break;
            out_d16.assign(static_cast<uint16_t*>(pd), static_cast<uint16_t*>(pd) + W1 * H1);
            ctx.UnmapMemory(ctx.dev, rbdm);
            void* pc = nullptr;
            if (ctx.MapMemory(ctx.dev, rbcm, 0, W3 * H3 * 4ull, 0, &pc) != VK_SUCCESS) break;
            out_rgba3.assign(static_cast<uint8_t*>(pc), static_cast<uint8_t*>(pc) + W3 * H3 * 4ull);
            ctx.UnmapMemory(ctx.dev, rbcm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (p3) ctx.DestroyPipeline(ctx.dev, p3, nullptr);
        if (p2) ctx.DestroyPipeline(ctx.dev, p2, nullptr);
        if (p1) ctx.DestroyPipeline(ctx.dev, p1, nullptr);
        if (mf3) ctx.DestroyShaderModule(ctx.dev, mf3, nullptr);
        if (mv3) ctx.DestroyShaderModule(ctx.dev, mv3, nullptr);
        if (mfb) ctx.DestroyShaderModule(ctx.dev, mfb, nullptr);
        if (mvb) ctx.DestroyShaderModule(ctx.dev, mvb, nullptr);
        if (mfg) ctx.DestroyShaderModule(ctx.dev, mfg, nullptr);
        if (mvg) ctx.DestroyShaderModule(ctx.dev, mvg, nullptr);
        if (pl3) ctx.DestroyPipelineLayout(ctx.dev, pl3, nullptr);
        if (pl2) ctx.DestroyPipelineLayout(ctx.dev, pl2, nullptr);
        if (pl1) ctx.DestroyPipelineLayout(ctx.dev, pl1, nullptr);
        if (fb3) ctx.DestroyFramebuffer(ctx.dev, fb3, nullptr);
        if (fb2) ctx.DestroyFramebuffer(ctx.dev, fb2, nullptr);
        if (fb1) ctx.DestroyFramebuffer(ctx.dev, fb1, nullptr);
        if (rp3) ctx.DestroyRenderPass(ctx.dev, rp3, nullptr);
        if (rp2) ctx.DestroyRenderPass(ctx.dev, rp2, nullptr);
        if (rp1) ctx.DestroyRenderPass(ctx.dev, rp1, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl_u3) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl_u3, nullptr);
        if (dsl_push) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl_push, nullptr);
        if (rbc) ctx.DestroyBuffer(ctx.dev, rbc, nullptr);
        if (rbcm) ctx.FreeMemory(ctx.dev, rbcm, nullptr);
        if (rbd) ctx.DestroyBuffer(ctx.dev, rbd, nullptr);
        if (rbdm) ctx.FreeMemory(ctx.dev, rbdm, nullptr);
        if (u3b) ctx.DestroyBuffer(ctx.dev, u3b, nullptr);
        if (u3m) ctx.FreeMemory(ctx.dev, u3m, nullptr);
        if (u0b) ctx.DestroyBuffer(ctx.dev, u0b, nullptr);
        if (u0m) ctx.FreeMemory(ctx.dev, u0m, nullptr);
        if (d3v) ctx.DestroyImageView(ctx.dev, d3v, nullptr);
        if (d3) ctx.DestroyImage(ctx.dev, d3, nullptr);
        if (d3m) ctx.FreeMemory(ctx.dev, d3m, nullptr);
        if (c3v) ctx.DestroyImageView(ctx.dev, c3v, nullptr);
        if (c3) ctx.DestroyImage(ctx.dev, c3, nullptr);
        if (c3m) ctx.FreeMemory(ctx.dev, c3m, nullptr);
        if (d2v) ctx.DestroyImageView(ctx.dev, d2v, nullptr);
        if (d2) ctx.DestroyImage(ctx.dev, d2, nullptr);
        if (d2m) ctx.FreeMemory(ctx.dev, d2m, nullptr);
        if (c2v) ctx.DestroyImageView(ctx.dev, c2v, nullptr);
        if (c2) ctx.DestroyImage(ctx.dev, c2, nullptr);
        if (c2m) ctx.FreeMemory(ctx.dev, c2m, nullptr);
        if (d1v) ctx.DestroyImageView(ctx.dev, d1v, nullptr);
        if (d1) ctx.DestroyImage(ctx.dev, d1, nullptr);
        if (d1m) ctx.FreeMemory(ctx.dev, d1m, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint16_t> hw_d, sw_d;
    std::vector<uint8_t> hw_c, sw_c;
    if (!run(hw_icd, hw_d, hw_c) || !run(sw_icd, sw_d, sw_c)) {
        std::fprintf(stderr, "[conformance single_m5_vis_leak_d16] FAIL (execution)\n");
        return false;
    }
    int max_d_diff = 0, max_c_diff = 0;
    uint32_t d_hits = 0u;
    for (size_t i = 0; i < hw_d.size(); ++i) {
        max_d_diff = std::max(max_d_diff, std::abs((int)hw_d[i] - (int)sw_d[i]));
        if (sw_d[i] < 65535u) d_hits++;
    }
    for (size_t i = 0; i < hw_c.size(); ++i) {
        max_c_diff = std::max(max_c_diff, std::abs((int)hw_c[i] - (int)sw_c[i]));
    }
    bool ok = (max_d_diff <= 2) && (max_c_diff <= 1) && (d_hits > 1000u);
    std::printf("[conformance single_m5_vis_leak_d16] d_hits=%u max_d16_diff=%d max_rgba3_diff=%d -> %s\n",
                d_hits, max_d_diff, max_c_diff, ok ? "PASS" : "FAIL");
    return ok;
}

static bool check_partial_bindless_vs_push_desc(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Regression for Bug #3b (khazan): VS reading regular DS (set 0) + push-descriptor UBO (set 1)
    // must replay push descriptors and preserve bindless descriptor bindings across sequential draws.
    const char* vs_src = R"(#version 460
layout(set = 0, binding = 0) uniform U0 { vec4 base_tint; } u0;
layout(set = 1, binding = 0) uniform U1 { vec4 rect; vec4 col_add; } u1;
layout(location = 0) out vec4 v_col;
void main() {
    const vec2 p[6] = vec2[6](
        vec2(0,0), vec2(1,0), vec2(1,1),
        vec2(0,0), vec2(1,1), vec2(0,1));
    vec2 q = u1.rect.xy + p[gl_VertexIndex % 6u] * u1.rect.zw;
    gl_Position = vec4(q, 0.5, 1.0);
    v_col = clamp(u0.base_tint + u1.col_add, 0.0, 1.0);
})";
    const char* fs_src = R"(#version 460
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o_col;
void main() { o_col = v_col; })";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out_rgba) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        if (!ctx.CmdPushDescriptorSetKHR) { ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr); return false; }
        bool ok = false;
        VkImage cim{}; VkDeviceMemory cm{}; VkImageView cv{};
        VkBuffer u0b{}, u1b[4]{}, rb{}; VkDeviceMemory u0m{}, u1m[4]{}, rbm{};
        VkDescriptorSetLayout dsl0{}, dsl1{}; VkDescriptorPool dp{}; VkDescriptorSet ds0{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm{}; VkPipeline pipe{}; VkCommandPool cp{};
        auto mk_buf = [&](VkDeviceSize sz, VkBufferUsageFlags u, VkBuffer& b, VkDeviceMemory& m, const void* init) -> bool {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; ctx.GetBufferMemoryRequirements(ctx.dev, b, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, b, m, 0) != VK_SUCCESS) return false;
            if (init) {
                void* p = nullptr;
                if (ctx.MapMemory(ctx.dev, m, 0, sz, 0, &p) != VK_SUCCESS) return false;
                std::memcpy(p, init, sz);
                ctx.UnmapMemory(ctx.dev, m);
            }
            return true;
        };
        do {
            VkImageCreateInfo cci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &cci, nullptr, &cim) != VK_SUCCESS) break;
            VkMemoryRequirements cmr{}; ctx.GetImageMemoryRequirements(ctx.dev, cim, &cmr);
            VkMemoryAllocateInfo cmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, cmr.size,
                ctx.find_mem_type(cmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &cmai, nullptr, &cm) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, cim, cm, 0) != VK_SUCCESS) break;
            VkImageViewCreateInfo cvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, cim,
                VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (ctx.CreateImageView(ctx.dev, &cvci, nullptr, &cv) != VK_SUCCESS) break;

            const float base_t[4] = {0.1f, 0.15f, 0.2f, 1.0f};
            if (!mk_buf(16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, u0b, u0m, base_t)) break;
            const float qdata[4][8] = {
                {-1.0f,-1.0f, 1.0f, 1.0f,  0.8f, 0.0f, 0.0f, 0.0f},
                { 0.0f,-1.0f, 1.0f, 1.0f,  0.0f, 0.7f, 0.0f, 0.0f},
                {-1.0f, 0.0f, 1.0f, 1.0f,  0.0f, 0.0f, 0.7f, 0.0f},
                { 0.0f, 0.0f, 1.0f, 1.0f,  0.6f, 0.6f, 0.0f, 0.0f},
            };
            bool ub_ok = true;
            for (int i = 0; i < 4; ++i) ub_ok &= mk_buf(32, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, u1b[i], u1m[i], qdata[i]);
            if (!ub_ok || !mk_buf(W * H * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, rb, rbm, nullptr)) break;

            VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo d0ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
            VkDescriptorSetLayoutCreateInfo d1ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 1, &b0};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &d0ci, nullptr, &dsl0) != VK_SUCCESS ||
                ctx.CreateDescriptorSetLayout(ctx.dev, &d1ci, nullptr, &dsl1) != VK_SUCCESS) break;
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl0};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds0) != VK_SUCCESS) break;
            VkDescriptorBufferInfo b0i{u0b, 0, 16};
            VkWriteDescriptorSet w0{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds0, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b0i, nullptr};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &w0, 0, nullptr);

            VkAttachmentDescription att{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, nullptr, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &att, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &cv, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            VkDescriptorSetLayout dsls[2] = {dsl0, dsl1};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 2, dsls, 0, nullptr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo vmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size()*4, vs.data()};
            VkShaderModuleCreateInfo fmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size()*4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vmci, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &fmci, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo st[2] = {
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0,0},{W,H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
                VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineColorBlendAttachmentState ba{}; ba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo bs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &ba};
            VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, nullptr, &bs, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            VkClearValue cv_clr{};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv_clr};
            ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds0, 0, nullptr);
            for (int i = 0; i < 4; ++i) {
                VkDescriptorBufferInfo b1i{u1b[i], 0, 32};
                VkWriteDescriptorSet wp{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b1i, nullptr};
                ctx.CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 1, 1, &wp);
                ctx.CmdDraw(cb, 18, 1, 0, 0);
            }
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy rbc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0,0,0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, cim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &rbc);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
                ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* rp_ptr = nullptr;
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4ull, 0, &rp_ptr) != VK_SUCCESS) break;
            out_rgba.assign(static_cast<uint8_t*>(rp_ptr), static_cast<uint8_t*>(rp_ptr) + W * H * 4ull);
            ctx.UnmapMemory(ctx.dev, rbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl1) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl1, nullptr);
        if (dsl0) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl0, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        for (int i = 0; i < 4; ++i) {
            if (u1b[i]) ctx.DestroyBuffer(ctx.dev, u1b[i], nullptr);
            if (u1m[i]) ctx.FreeMemory(ctx.dev, u1m[i], nullptr);
        }
        if (u0b) ctx.DestroyBuffer(ctx.dev, u0b, nullptr);
        if (u0m) ctx.FreeMemory(ctx.dev, u0m, nullptr);
        if (cv) ctx.DestroyImageView(ctx.dev, cv, nullptr);
        if (cim) ctx.DestroyImage(ctx.dev, cim, nullptr);
        if (cm) ctx.FreeMemory(ctx.dev, cm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint8_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw) || hw.size() != sw.size()) {
        std::fprintf(stderr, "[conformance partial_bindless_vs_push_desc] FAIL (execution)\n");
        return false;
    }
    int max_diff = 0;
    for (size_t i = 0; i < hw.size(); ++i) max_diff = std::max(max_diff, std::abs((int)hw[i] - (int)sw[i]));
    bool ok = (max_diff <= 1);
    std::printf("[conformance partial_bindless_vs_push_desc] max_diff=%d -> %s\n", max_diff, ok ? "PASS" : "FAIL");
    return ok;
}

static bool check_push_tainted_nonuniform_broadcast(const std::string& hw_icd, const std::string& sw_icd, uint32_t gpu_index) {
    // Regression for Bug #5b (silent_hill_2): push-constant-derived descriptor array index passed
    // through subgroupBroadcastFirst across K=4 draws merged into a single MegaBatch must not
    // cross-contaminate lanes with lane-0's draw material index or hang on non-uniform descriptor indexing.
    const char* vs_src = R"(#version 460
layout(push_constant) uniform PC { vec4 rect; uint tex_idx; uint pad0, pad1, pad2; } pc;
layout(location = 0) out vec2 v_uv;
void main() {
    const vec2 p[6] = vec2[6](
        vec2(0,0), vec2(1,0), vec2(1,1),
        vec2(0,0), vec2(1,1), vec2(0,1));
    vec2 uv = p[gl_VertexIndex % 6u];
    vec2 q = pc.rect.xy + uv * pc.rect.zw;
    gl_Position = vec4(q, 0.5, 1.0);
    v_uv = uv;
})";
    const char* fs_src = R"(#version 460
#extension GL_KHR_shader_subgroup_ballot : enable
layout(set = 0, binding = 0) uniform sampler2D u_texs[4];
layout(push_constant) uniform PC { vec4 rect; uint tex_idx; uint pad0, pad1, pad2; } pc;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    uint base_i = pc.tex_idx + 0u;
    uint idx = subgroupBroadcastFirst(base_i);
    o_col = texture(u_texs[idx], v_uv);
})";
    std::vector<uint32_t> vs, fs;
    if (!compile_glsl(vs_src, "vert", vs) || !compile_glsl(fs_src, "frag", fs)) return false;
    constexpr uint32_t W = 64u, H = 64u;
    auto run = [&](const std::string& icd, std::vector<uint8_t>& out_rgba) -> bool {
        smrast::replay::VkDeviceCtx ctx{};
        if (!ctx.init_device(icd, gpu_index, "")) return false;
        bool ok = false;
        VkImage cim{}, dim{}, t2d[4]{};
        VkDeviceMemory cm{}, dm{}, tm[4]{};
        VkImageView cv{}, dv{}, tv[4]{};
        VkSampler samp{}; VkBuffer stg{}, rb{}; VkDeviceMemory stgm{}, rbm{};
        VkDescriptorSetLayout dsl{}; VkDescriptorPool dp{}; VkDescriptorSet ds{};
        VkRenderPass rp{}; VkFramebuffer fb{}; VkPipelineLayout pl{};
        VkShaderModule vm{}, fm{}; VkPipeline pipe{}; VkCommandPool cp{};
        auto mk_img = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags u, VkImageAspectFlags asp,
                          VkImage& im, VkDeviceMemory& m, VkImageView& iv) -> bool {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {w, h, 1},
                1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            if (ctx.CreateImage(ctx.dev, &ici, nullptr, &im) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; ctx.GetImageMemoryRequirements(ctx.dev, im, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                ctx.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &mai, nullptr, &m) != VK_SUCCESS ||
                ctx.BindImageMemory(ctx.dev, im, m, 0) != VK_SUCCESS) return false;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, im, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {asp, 0, 1, 0, 1}};
            return ctx.CreateImageView(ctx.dev, &vci, nullptr, &iv) == VK_SUCCESS;
        };
        do {
            if (!mk_img(W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, cim, cm, cv)) break;
            if (!mk_img(W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, dim, dm, dv)) break;
            bool t_ok = true;
            for (int i = 0; i < 4; ++i) {
                t_ok &= mk_img(2, 2, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, t2d[i], tm[i], tv[i]);
            }
            if (!t_ok) break;
            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
            if (ctx.CreateSampler(ctx.dev, &sci, nullptr, &samp) != VK_SUCCESS) break;

            // 4 textures * 4 texels * 4 bytes = 64 bytes
            const uint8_t tcols[4][4] = {{230,30,30,255}, {30,220,30,255}, {30,40,235,255}, {230,220,30,255}};
            VkBufferCreateInfo sbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &sbci, nullptr, &stg) != VK_SUCCESS) break;
            VkMemoryRequirements smr{}; ctx.GetBufferMemoryRequirements(ctx.dev, stg, &smr);
            VkMemoryAllocateInfo smai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, smr.size,
                ctx.find_mem_type(smr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &smai, nullptr, &stgm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, stg, stgm, 0) != VK_SUCCESS) break;
            void* sp = nullptr;
            if (ctx.MapMemory(ctx.dev, stgm, 0, 64, 0, &sp) != VK_SUCCESS) break;
            uint8_t* su = static_cast<uint8_t*>(sp);
            for (int t = 0; t < 4; ++t) for (int p = 0; p < 4; ++p) std::memcpy(su + (t*4 + p)*4, tcols[t], 4);
            ctx.UnmapMemory(ctx.dev, stgm);

            VkBufferCreateInfo rbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, W * H * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (ctx.CreateBuffer(ctx.dev, &rbci, nullptr, &rb) != VK_SUCCESS) break;
            VkMemoryRequirements rmr{}; ctx.GetBufferMemoryRequirements(ctx.dev, rb, &rmr);
            VkMemoryAllocateInfo rmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, rmr.size,
                ctx.find_mem_type(rmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (ctx.AllocateMemory(ctx.dev, &rmai, nullptr, &rbm) != VK_SUCCESS ||
                ctx.BindBufferMemory(ctx.dev, rb, rbm, 0) != VK_SUCCESS) break;

            VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
            if (ctx.CreateDescriptorSetLayout(ctx.dev, &dslci, nullptr, &dsl) != VK_SUCCESS) break;
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
            if (ctx.CreateDescriptorPool(ctx.dev, &dpci, nullptr, &dp) != VK_SUCCESS) break;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
            if (ctx.AllocateDescriptorSets(ctx.dev, &dsai, &ds) != VK_SUCCESS) break;
            VkDescriptorImageInfo dii[4];
            for (int i = 0; i < 4; ++i) dii[i] = {samp, tv[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, dii, nullptr, nullptr};
            ctx.UpdateDescriptorSets(ctx.dev, 1, &wds, 0, nullptr);

            VkAttachmentDescription atts[2] = {
                {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                {0, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
            };
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sd{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &cref, nullptr, &dref, 0, nullptr};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sd, 0, nullptr};
            if (ctx.CreateRenderPass(ctx.dev, &rpci, nullptr, &rp) != VK_SUCCESS) break;
            VkImageView fbvs[2] = {cv, dv};
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 2, fbvs, W, H, 1};
            if (ctx.CreateFramebuffer(ctx.dev, &fbci, nullptr, &fb) != VK_SUCCESS) break;

            VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32u};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
            if (ctx.CreatePipelineLayout(ctx.dev, &plci, nullptr, &pl) != VK_SUCCESS) break;
            VkShaderModuleCreateInfo vmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs.size()*4, vs.data()};
            VkShaderModuleCreateInfo fmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size()*4, fs.data()};
            if (ctx.CreateShaderModule(ctx.dev, &vmci, nullptr, &vm) != VK_SUCCESS ||
                ctx.CreateShaderModule(ctx.dev, &fmci, nullptr, &fm) != VK_SUCCESS) break;
            VkPipelineShaderStageCreateInfo st[2] = {
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f}; VkRect2D sc{{0,0},{W,H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
                VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
                VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS, VK_FALSE, VK_FALSE, {}, {}, 0.0f, 1.0f};
            VkPipelineColorBlendAttachmentState ba{}; ba.colorWriteMask = 0xFu;
            VkPipelineColorBlendStateCreateInfo bs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &ba};
            VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vps, &rs, &ms, &dss, &bs, nullptr, pl, rp, 0};
            if (ctx.CreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe) != VK_SUCCESS) break;

            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.qf_idx};
            if (ctx.CreateCommandPool(ctx.dev, &cpci, nullptr, &cp) != VK_SUCCESS) break;
            VkCommandBuffer cb{};
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (ctx.AllocateCommandBuffers(ctx.dev, &cbai, &cb) != VK_SUCCESS) break;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            ctx.BeginCommandBuffer(cb, &bi);
            for (int t = 0; t < 4; ++t) {
                VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    t2d[t], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
                VkBufferImageCopy cp_t{(VkDeviceSize)(t * 16u), 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0,0,0}, {2,2,1}};
                ctx.CmdCopyBufferToImage(cb, stg, t2d[t], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp_t);
                VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    t2d[t], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
            }
            VkClearValue clrs[2]{}; clrs[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 2, clrs};
            ctx.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            ctx.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
            // Draw 16 thin vertical strips alternating tex_idx 0..3 inside ONE MegaBatch so every
            // 16x16 tile and every 32-lane warp mixes multiple draws with different pc.tex_idx!
            for (uint32_t s = 0; s < 16u; ++s) {
                struct { float rect[4]; uint32_t tex_idx, p0, p1, p2; } pc_d = {
                    {-1.0f + float(s) * (2.0f / 16.0f), -1.0f, 2.0f / 16.0f, 2.0f}, s & 3u, 0, 0, 0
                };
                ctx.CmdPushConstants(cb, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc_d), &pc_d);
                ctx.CmdDraw(cb, 18, 1, 0, 0);
            }
            ctx.CmdEndRenderPass(cb);
            VkBufferImageCopy rbc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0,0,0}, {W, H, 1}};
            ctx.CmdCopyImageToBuffer(cb, cim, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &rbc);
            ctx.EndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            if (ctx.QueueSubmit(ctx.q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
                ctx.QueueWaitIdle(ctx.q) != VK_SUCCESS) break;
            void* rp_ptr = nullptr;
            if (ctx.MapMemory(ctx.dev, rbm, 0, W * H * 4ull, 0, &rp_ptr) != VK_SUCCESS) break;
            out_rgba.assign(static_cast<uint8_t*>(rp_ptr), static_cast<uint8_t*>(rp_ptr) + W * H * 4ull);
            ctx.UnmapMemory(ctx.dev, rbm);
            ok = true;
        } while (false);
        if (cp) ctx.DestroyCommandPool(ctx.dev, cp, nullptr);
        if (pipe) ctx.DestroyPipeline(ctx.dev, pipe, nullptr);
        if (fm) ctx.DestroyShaderModule(ctx.dev, fm, nullptr);
        if (vm) ctx.DestroyShaderModule(ctx.dev, vm, nullptr);
        if (pl) ctx.DestroyPipelineLayout(ctx.dev, pl, nullptr);
        if (fb) ctx.DestroyFramebuffer(ctx.dev, fb, nullptr);
        if (rp) ctx.DestroyRenderPass(ctx.dev, rp, nullptr);
        if (dp) ctx.DestroyDescriptorPool(ctx.dev, dp, nullptr);
        if (dsl) ctx.DestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
        if (rb) ctx.DestroyBuffer(ctx.dev, rb, nullptr);
        if (rbm) ctx.FreeMemory(ctx.dev, rbm, nullptr);
        if (stg) ctx.DestroyBuffer(ctx.dev, stg, nullptr);
        if (stgm) ctx.FreeMemory(ctx.dev, stgm, nullptr);
        if (samp) ctx.DestroySampler(ctx.dev, samp, nullptr);
        for (int i = 0; i < 4; ++i) {
            if (tv[i]) ctx.DestroyImageView(ctx.dev, tv[i], nullptr);
            if (t2d[i]) ctx.DestroyImage(ctx.dev, t2d[i], nullptr);
            if (tm[i]) ctx.FreeMemory(ctx.dev, tm[i], nullptr);
        }
        if (dv) ctx.DestroyImageView(ctx.dev, dv, nullptr);
        if (dim) ctx.DestroyImage(ctx.dev, dim, nullptr);
        if (dm) ctx.FreeMemory(ctx.dev, dm, nullptr);
        if (cv) ctx.DestroyImageView(ctx.dev, cv, nullptr);
        if (cim) ctx.DestroyImage(ctx.dev, cim, nullptr);
        if (cm) ctx.FreeMemory(ctx.dev, cm, nullptr);
        ctx.DestroyDevice(ctx.dev, nullptr); ctx.DestroyInstance(ctx.inst, nullptr);
        return ok;
    };
    std::vector<uint8_t> hw, sw;
    if (!run(hw_icd, hw) || !run(sw_icd, sw) || hw.size() != sw.size()) {
        std::fprintf(stderr, "[conformance push_tainted_nonuniform_broadcast] FAIL (execution)\n");
        return false;
    }
    int max_diff = 0;
    for (size_t i = 0; i < hw.size(); ++i) max_diff = std::max(max_diff, std::abs((int)hw[i] - (int)sw[i]));
    bool ok = (max_diff <= 1);
    std::printf("[conformance push_tainted_nonuniform_broadcast] max_diff=%d -> %s\n", max_diff, ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    if (argc == 5 && (std::strcmp(argv[1], "--child-nobind-mode4") == 0 ||
                      std::strcmp(argv[1], "--child-force-nobind-mode4") == 0)) {
        const bool short_ubo = (std::strcmp(argv[1], "--child-force-nobind-mode4") == 0);
        std::vector<uint8_t> buf;
        if (!render_nobind_m4_on_icd(argv[2], (uint32_t)std::strtoul(argv[3], nullptr, 10), buf, short_ubo)) return 2;
        std::ofstream ofs(argv[4], std::ios::binary);
        ofs.write((const char*)buf.data(), (std::streamsize)buf.size());
        return ofs.good() ? 0 : 3;
    }
    std::string hw_icd = "/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0";
    std::string sw_icd = "./build/libvulkan_smrast.so";
    uint32_t gpu_index = 0u;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--hw-icd") == 0) hw_icd = argv[++i];
        else if (std::strcmp(argv[i], "--sw-icd") == 0) sw_icd = argv[++i];
        else if (std::strcmp(argv[i], "--gpu") == 0) gpu_index = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    }

    std::vector<uint32_t> vs_spv, fs_spv;
    if (!compile_glsl(kVsGlsl, "vert", vs_spv) || !compile_glsl(kFsGlsl, "frag", fs_spv)) {
        std::fprintf(stderr, "FATAL: failed compiling conformance shaders\n");
        return 1;
    }
    auto pr = sm_spirv_patch_fs_append_asset_mrt(fs_spv, 1u, 2u, nullptr, 1u);
    if (!pr.patched || !pr.has_tex_sample) {
        std::fprintf(stderr, "FATAL: sm_spirv_patch_fs_append_asset_mrt failed\n");
        return 1;
    }

    smrast::replay::FrozenFrame hw{}, sw{};
    if (!render_scene_on_icd(hw_icd, "hw_vulkan", gpu_index, vs_spv, fs_spv, hw)) return 2;
    if (!render_scene_on_icd(sw_icd, "sw_smrast", gpu_index, vs_spv, fs_spv, sw)) return 3;

    auto rep = smrast::replay::evaluate_hw_vs_sw_conformance(hw, sw);
    uint32_t worst_ulp = 0u, worst_x = 0u, worst_y = 0u;
    float worst_hz = 0.0f, worst_sz = 0.0f;
    uint32_t hist_ulp[6]{};
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            size_t i = static_cast<size_t>(y) * kW + x;
            uint32_t u = smrast::replay::float_ulp_diff(hw.depth_f32[i], sw.depth_f32[i]);
            hist_ulp[u < 5u ? u : 5u]++;
            if (u > worst_ulp) { worst_ulp = u; worst_x = x; worst_y = y; worst_hz = hw.depth_f32[i]; worst_sz = sw.depth_f32[i]; }
        }
    }
    std::printf("[hw-vs-sw-conformance] hw='%s' uuid=%s vs sw='%s'\n",
                hw.backend.device_name.c_str(), hw.backend.device_uuid_hex.c_str(), sw.backend.device_name.c_str());
    std::printf("[hw-vs-sw-conformance] ulp_hist=[0:%u,1:%u,2:%u,3:%u,4:%u,>=5:%u] worst=(%u,%u) hw=%.9g sw=%.9g ulp=%u\n",
                hist_ulp[0], hist_ulp[1], hist_ulp[2], hist_ulp[3], hist_ulp[4], hist_ulp[5],
                worst_x, worst_y, worst_hz, worst_sz, worst_ulp);
    std::printf("[hw-vs-sw-conformance] fg_hw=%llu fg_sw=%llu cov_xor=%.6f rgb_psnr=%.2fdB p99=%u max=%u depth_ulp(int=%u,edge=%u,max=%u,conn=%llu) draw_miss=%llu asset_miss=%llu group_miss=%llu -> %s%s\n",
                (unsigned long long)rep.fg_pixels_hw, (unsigned long long)rep.fg_pixels_sw, rep.coverage_xor_ratio,
                rep.rgb_psnr_db, rep.rgb_p99_abs_err, rep.rgb_max_abs_err,
                rep.depth_interior_max_ulp, rep.depth_edge_max_ulp, rep.depth_max_ulp,
                (unsigned long long)rep.depth_max_connected_anom_px,
                (unsigned long long)rep.draw_id_mismatches, (unsigned long long)rep.asset_id_mismatches,
                (unsigned long long)rep.group_id_mismatches,
                rep.passed ? "PASS" : "FAIL",
                rep.passed ? "" : (" (" + rep.failure_reason + ")").c_str());
    const bool unorm_ok = check_unorm_depth_equal(hw_icd, sw_icd, gpu_index);
    const bool int_cwm_ok = check_int_rt_cwm(hw_icd, sw_icd, gpu_index);
    const bool attless_ok = check_attachless_image_atomic_max(hw_icd, sw_icd, gpu_index);
    const bool tess_ok = check_tess_domain_origin(hw_icd, sw_icd, gpu_index);
    const bool ind_nan_ok = check_indirect_nanite_budget(hw_icd, sw_icd, gpu_index);
    const bool fs_se_ok   = check_fs_ssbo_nested_atomic_helper_guard(hw_icd, sw_icd, gpu_index);
    const bool pc256_ok   = check_push_constant_256b_wave_batch(hw_icd, sw_icd, gpu_index);
    const bool vs_hole_ok = check_indexed_vs_side_effect_holes(hw_icd, sw_icd, gpu_index);
    const bool nb_m4_ok   = check_nobind_mode4(hw_icd, sw_icd, gpu_index);
    const bool blit_ok    = check_f16_blit_k4_rna(hw_icd, sw_icd, gpu_index);
    const bool u8bl_ok    = check_unorm8_int8_blend(hw_icd, sw_icd, gpu_index);
    const bool ipa_ok     = check_ipa_nopersp_rtz(hw_icd, sw_icd, gpu_index);
    const bool opcl_ok    = check_op_copy_logical_bda(hw_icd, sw_icd, gpu_index);
    const bool hvar_ok    = check_high_varying_loc16(hw_icd, sw_icd, gpu_index);
    const bool mesh_ok    = check_mesh_high_prim_budget(hw_icd, sw_icd, gpu_index);
    const bool db_ok      = check_desc_buffer_gfx_ubo_sampled(hw_icd, sw_icd, gpu_index);
    const bool ro_m5_ok   = check_ro_depth_discard_m5(hw_icd, sw_icd, gpu_index);
    const bool fq_sp_ok   = check_fused_quad_shared_push_ro(hw_icd, sw_icd, gpu_index);
    const bool m4_ro_ok   = check_multi_m4_presort_and_ro_m5(hw_icd, sw_icd, gpu_index);
    const bool m4_dl_ok   = check_m4_depthless_and_stencil_keep_earlyz(hw_icd, sw_icd, gpu_index);
    const bool fq_cd_ok   = check_vsfs_quad_clipdist_imgfetch(hw_icd, sw_icd, gpu_index);
    const bool bda_cc_ok  = check_bda_clear_and_copy_parity(hw_icd, sw_icd, gpu_index);
    const bool mw_atm_ok  = check_mesh_wave_multi_atomic(hw_icd, sw_icd, gpu_index);
    const bool bda_ca_ok  = check_bda_copy_coalesce_alias(hw_icd, sw_icd, gpu_index);
    const bool ist_sq_ok  = check_indirect_striped_and_subscreen_quads(hw_icd, sw_icd, gpu_index);
    const bool vb16_ok    = check_vtx_binding_9_15(hw_icd, sw_icd, gpu_index);
    const bool q3d_ok     = check_3d_image_query_levels_in_loop(hw_icd, sw_icd, gpu_index);
    const bool oob_ok     = check_ro_ssbo_oob_robust2(hw_icd, sw_icd, gpu_index);
    const bool m5v_ok     = check_single_m5_curast_vis_leak_and_d16_dbias(hw_icd, sw_icd, gpu_index);
    const bool pbv_ok     = check_partial_bindless_vs_push_desc(hw_icd, sw_icd, gpu_index);
    const bool nub_ok     = check_push_tainted_nonuniform_broadcast(hw_icd, sw_icd, gpu_index);
    return (rep.passed && unorm_ok && int_cwm_ok && attless_ok && tess_ok && ind_nan_ok &&
            fs_se_ok && pc256_ok && vs_hole_ok && nb_m4_ok && blit_ok && u8bl_ok && ipa_ok && opcl_ok &&
            hvar_ok && mesh_ok && db_ok && ro_m5_ok && fq_sp_ok && m4_ro_ok &&
            m4_dl_ok && fq_cd_ok && bda_cc_ok && mw_atm_ok && bda_ca_ok && ist_sq_ok && vb16_ok &&
            q3d_ok && oob_ok && m5v_ok && pbv_ok && nub_ok) ? 0 : 1;
}
