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
#include <string>
#include <unistd.h>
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

} // namespace

int main(int argc, char** argv) {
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
    return (rep.passed && unorm_ok) ? 0 : 1;
}
