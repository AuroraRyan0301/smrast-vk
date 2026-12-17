// bench/gen_smcl_contract.cpp — Minimal deterministic 2-frame Vulkan 1.2 producer
// used under VK_LAYER_SMRAST_calllog to generate tests/fixtures/smcl_contract/.
// Covers: basic opaque raster + depth, BDA vertex buffer (GL_EXT_buffer_reference),
// dynamic UBO updated between frames 1 and 2, staging buffer -> image copy + sampling,
// alpha-test discard, alpha blend, offscreen -> swapchain blit/copy, vkQueuePresentKHR.
#define VK_USE_PLATFORM_XLIB_KHR
#include <X11/Xlib.h>
#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define VK_CHK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { \
        std::fprintf(stderr, "VK_CHK failed %d at %s:%d: %s\n", (int)_r, __FILE__, __LINE__, #expr); \
        std::exit(2); \
    } \
} while (0)

static VkShaderModule compile_glsl(VkDevice dev, const char* tag, const char* stage, const char* src) {
    std::string sp = std::string("/tmp/smcl_c_") + tag + "." + stage;
    std::string bp = sp + ".spv";
    { std::ofstream f(sp); f << src; }
    std::string cmd = "glslangValidator --target-env vulkan1.2 -V \"" + sp + "\" -o \"" + bp + "\" >/dev/null";
    if (std::system(cmd.c_str()) != 0) {
        std::fprintf(stderr, "glslangValidator failed for %s\n", sp.c_str());
        std::exit(3);
    }
    std::ifstream bf(bp, std::ios::binary | std::ios::ate);
    size_t sz = (size_t)bf.tellg();
    bf.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    bf.read(reinterpret_cast<char*>(code.data()), (std::streamsize)sz);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code.size() * 4;
    ci.pCode = code.data();
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHK(vkCreateShaderModule(dev, &ci, nullptr, &m));
    return m;
}

static uint32_t find_mt(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    std::fprintf(stderr, "No memory type bits=0x%x req=0x%x\n", bits, (unsigned)req);
    std::exit(4);
}

struct Buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceSize sz = 0;
    uint64_t bda = 0;
};

static Buf make_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, VkDeviceSize sz,
                    VkBufferUsageFlags usage, VkMemoryPropertyFlags props, bool bda) {
    Buf out{};
    out.sz = sz;
    if (bda) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = sz; ci.usage = usage; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHK(vkCreateBuffer(dev, &ci, nullptr, &out.b));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, out.b, &mr);
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT | VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_mt(mp, mr.memoryTypeBits, props);
    if (bda) ai.pNext = &afi;
    VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &out.m));
    VK_CHK(vkBindBufferMemory(dev, out.b, out.m, 0));
    if (bda) {
        VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        dai.buffer = out.b;
        out.bda = vkGetBufferDeviceAddress(dev, &dai);
    }
    return out;
}

static void free_buf(VkDevice dev, Buf& b) {
    if (b.b) vkDestroyBuffer(dev, b.b, nullptr);
    if (b.m) vkFreeMemory(dev, b.m, nullptr);
    b = {};
}

struct Img {
    VkImage im = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkImageView v = VK_NULL_HANDLE;
};

static Img make_img(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, uint32_t w, uint32_t h,
                    VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags asp) {
    Img out{};
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D; ci.format = fmt;
    ci.extent = {w, h, 1}; ci.mipLevels = 1; ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHK(vkCreateImage(dev, &ci, nullptr, &out.im));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, out.im, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_mt(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &out.m));
    VK_CHK(vkBindImageMemory(dev, out.im, out.m, 0));
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = out.im; vci.viewType = VK_IMAGE_VIEW_TYPE_2D; vci.format = fmt;
    vci.subresourceRange = {asp, 0, 1, 0, 1};
    VK_CHK(vkCreateImageView(dev, &vci, nullptr, &out.v));
    return out;
}

static void free_img(VkDevice dev, Img& i) {
    if (i.v) vkDestroyImageView(dev, i.v, nullptr);
    if (i.im) vkDestroyImage(dev, i.im, nullptr);
    if (i.m) vkFreeMemory(dev, i.m, nullptr);
    i = {};
}

struct BdaVert { float x, y, z, r, g, b, a, pad; };
struct alignas(256) DynUbo {
    uint64_t bda_ptr;
    uint32_t pad0, pad1;
    float tint[4];
    float shift[4];
};

int main() {
    constexpr uint32_t W = 64, H = 64;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "smcl_contract";
    app.apiVersion = VK_API_VERSION_1_2;
    Display* dpy = XOpenDisplay(nullptr);
    if (!dpy) { std::fprintf(stderr, "XOpenDisplay failed (set DISPLAY or run under Xvfb)\n"); return 5; }
    Window win = XCreateSimpleWindow(dpy, DefaultRootWindow(dpy), 0, 0, W, H, 0, 0, 0);
    XMapWindow(dpy, win); XSync(dpy, False);
    const char* iexts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_XLIB_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2; ici.ppEnabledExtensionNames = iexts;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHK(vkCreateInstance(&ici, nullptr, &inst));
    VkXlibSurfaceCreateInfoKHR xsci{VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR};
    xsci.dpy = dpy; xsci.window = win;
    VkSurfaceKHR surf = VK_NULL_HANDLE;
    VK_CHK(vkCreateXlibSurfaceKHR(inst, &xsci, nullptr, &surf));

    uint32_t n_pd = 0;
    VK_CHK(vkEnumeratePhysicalDevices(inst, &n_pd, nullptr));
    std::vector<VkPhysicalDevice> pds(n_pd);
    VK_CHK(vkEnumeratePhysicalDevices(inst, &n_pd, pds.data()));
    VkPhysicalDevice pd = pds[0];
    uint32_t n_qf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qfp(n_qf);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, qfp.data());
    uint32_t qfi = UINT32_MAX;
    for (uint32_t i = 0; i < n_qf; ++i) {
        VkBool32 sup = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surf, &sup);
        if ((qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && sup) { qfi = i; break; }
    }
    if (qfi == UINT32_MAX) { std::fprintf(stderr, "No graphics+present queue\n"); return 6; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.bufferDeviceAddress = VK_TRUE;
    f12.bufferDeviceAddressCaptureReplay = VK_TRUE;
    VkPhysicalDeviceFeatures f10{};
    const char* dexts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f12; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = dexts;
    dci.pEnabledFeatures = &f10;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfi, 0, &q);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surf; sci.minImageCount = 3;
    sci.imageFormat = VK_FORMAT_R8G8B8A8_UNORM;
    sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sci.imageExtent = {W, H}; sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    VK_CHK(vkCreateSwapchainKHR(dev, &sci, nullptr, &sc));
    uint32_t sc_cnt = 0;
    VK_CHK(vkGetSwapchainImagesKHR(dev, sc, &sc_cnt, nullptr));
    std::vector<VkImage> sc_imgs(sc_cnt);
    VK_CHK(vkGetSwapchainImagesKHR(dev, sc, &sc_cnt, sc_imgs.data()));

    Img col = make_img(dev, mp, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                       VK_IMAGE_ASPECT_COLOR_BIT);
    Img dep = make_img(dev, mp, W, H, VK_FORMAT_D32_SFLOAT,
                       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    Img tex = make_img(dev, mp, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);

    // 8x8 deterministic checkerboard texture (alpha 255 vs 0)
    Buf stg = make_buf(dev, mp, 8 * 8 * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
    {
        uint8_t* p = nullptr;
        VK_CHK(vkMapMemory(dev, stg.m, 0, stg.sz, 0, (void**)&p));
        for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) {
            bool on = ((x ^ y) & 1) == 0;
            uint8_t* qpx = p + (y * 8 + x) * 4;
            qpx[0] = on ? 40 : 0; qpx[1] = on ? 220 : 0; qpx[2] = on ? 90 : 0; qpx[3] = on ? 255 : 0;
        }
        vkUnmapMemory(dev, stg.m);
    }

    // BDA vertex buffer (3 verts opaque triangle at z=0.6)
    const BdaVert verts[3] = {
        {-0.75f,  0.70f, 0.6f, 0.90f, 0.20f, 0.15f, 1.0f, 0.0f},
        { 0.75f,  0.70f, 0.6f, 0.15f, 0.35f, 0.95f, 1.0f, 0.0f},
        { 0.00f, -0.75f, 0.6f, 0.95f, 0.85f, 0.15f, 1.0f, 0.0f},
    };
    Buf bda_vbo = make_buf(dev, mp, sizeof(verts), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    {
        void* p = nullptr;
        VK_CHK(vkMapMemory(dev, bda_vbo.m, 0, bda_vbo.sz, 0, &p));
        std::memcpy(p, verts, sizeof(verts));
        vkUnmapMemory(dev, bda_vbo.m);
    }

    // Dynamic UBO (2 slots of 256 B)
    Buf ubo = make_buf(dev, mp, 2 * sizeof(DynUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
    DynUbo* ubo_map = nullptr;
    VK_CHK(vkMapMemory(dev, ubo.m, 0, ubo.sz, 0, (void**)&ubo_map));
    std::memset(ubo_map, 0, ubo.sz);

    VkSamplerCreateInfo smci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    smci.magFilter = VK_FILTER_NEAREST; smci.minFilter = VK_FILTER_NEAREST;
    smci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    smci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    smci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkSampler samp = VK_NULL_HANDLE;
    VK_CHK(vkCreateSampler(dev, &smci, nullptr, &samp));

    VkDescriptorSetLayoutBinding bnd[2]{};
    bnd[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bnd[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 2; dslci.pBindings = bnd;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    VkDescriptorPoolSize dps[2] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 2; dpci.pPoolSizes = dps;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VK_CHK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi{ubo.b, 0, sizeof(DynUbo)};
    VkDescriptorImageInfo dii{samp, tex.v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wr[2]{};
    wr[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &dbi, nullptr};
    wr[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
    vkUpdateDescriptorSets(dev, 2, wr, 0, nullptr);

    VkAttachmentDescription att[2]{};
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM; att[0].samples = VK_SAMPLE_COUNT_1_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    att[1].format = VK_FORMAT_D32_SFLOAT; att[1].samples = VK_SAMPLE_COUNT_1_BIT;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; att[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = 1; sp.pColorAttachments = &cref; sp.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 2; rpci.pAttachments = att; rpci.subpassCount = 1; rpci.pSubpasses = &sp;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHK(vkCreateRenderPass(dev, &rpci, nullptr, &rp));
    VkImageView fbv[2] = {col.v, dep.v};
    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fbci.renderPass = rp; fbci.attachmentCount = 2; fbci.pAttachments = fbv;
    fbci.width = W; fbci.height = H; fbci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHK(vkCreateFramebuffer(dev, &fbci, nullptr, &fb));

    const char* vs_bda_src = R"(#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer VertBuf { vec4 data[]; };
layout(set=0, binding=0) uniform UBO {
    uint64_t bda_ptr;
    uint pad0, pad1;
    vec4 tint;
    vec4 shift;
} u;
layout(location=0) out vec4 v_col;
void main() {
    VertBuf vb = VertBuf(u.bda_ptr);
    vec4 vp = vb.data[gl_VertexIndex * 2];
    vec4 vc = vb.data[gl_VertexIndex * 2 + 1];
    gl_Position = vec4(vp.xy + u.shift.xy, vp.z, 1.0);
    v_col = vc * u.tint;
}
)";
    const char* fs_col_src = R"(#version 450
layout(location=0) in vec4 v_col;
layout(location=0) out vec4 o_col;
void main() { o_col = v_col; }
)";
    const char* vs_quad_src = R"(#version 450
layout(set=0, binding=0) uniform UBO {
    uvec4 ptr_pad;
    vec4 tint;
    vec4 shift;
} u;
layout(location=0) out vec2 v_uv;
void main() {
    const vec2 pos[6] = vec2[](
        vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5),
        vec2(-0.5,  0.5), vec2(0.5, -0.5), vec2( 0.5, 0.5));
    const vec2 uv[6] = vec2[](
        vec2(0,0), vec2(1,0), vec2(0,1),
        vec2(0,1), vec2(1,0), vec2(1,1));
    gl_Position = vec4(pos[gl_VertexIndex] + u.shift.xy * 0.5, 0.4, 1.0);
    v_uv = uv[gl_VertexIndex];
}
)";
    const char* fs_disc_src = R"(#version 450
layout(set=0, binding=1) uniform sampler2D u_tex;
layout(location=0) in vec2 v_uv;
layout(location=0) out vec4 o_col;
void main() {
    vec4 c = texture(u_tex, v_uv);
    if (c.a < 0.5) discard;
    o_col = c;
}
)";
    const char* vs_bl_src = R"(#version 450
layout(location=0) out vec4 v_col;
void main() {
    const vec2 pos[3] = vec2[](vec2(-0.2, -0.8), vec2(0.85, 0.2), vec2(-0.2, 0.8));
    gl_Position = vec4(pos[gl_VertexIndex], 0.2, 1.0);
    v_col = vec4(0.1, 0.7, 1.0, 0.5);
}
)";
    VkShaderModule m_vs_bda = compile_glsl(dev, "vs_bda", "vert", vs_bda_src);
    VkShaderModule m_fs_col = compile_glsl(dev, "fs_col", "frag", fs_col_src);
    VkShaderModule m_vs_q   = compile_glsl(dev, "vs_q",   "vert", vs_quad_src);
    VkShaderModule m_fs_d   = compile_glsl(dev, "fs_d",   "frag", fs_disc_src);
    VkShaderModule m_vs_bl  = compile_glsl(dev, "vs_bl",  "vert", vs_bl_src);

    auto make_pipe = [&](VkShaderModule vs, VkShaderModule fs, bool dwrite, bool blend) {
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
        st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f};
        VkRect2D sr{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sr;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds_s{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds_s.depthTestEnable = VK_TRUE; ds_s.depthWriteEnable = dwrite ? VK_TRUE : VK_FALSE;
        ds_s.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        if (blend) {
            cba.blendEnable = VK_TRUE;
            cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.colorBlendOp = VK_BLEND_OP_ADD;
            cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            cba.alphaBlendOp = VK_BLEND_OP_ADD;
        }
        VkPipelineColorBlendStateCreateInfo cb_s{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb_s.attachmentCount = 1; cb_s.pAttachments = &cba;
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pci.stageCount = 2; pci.pStages = st; pci.pVertexInputState = &vi;
        pci.pInputAssemblyState = &ia; pci.pViewportState = &vps; pci.pRasterizationState = &rs;
        pci.pMultisampleState = &ms; pci.pDepthStencilState = &ds_s; pci.pColorBlendState = &cb_s;
        pci.layout = pl; pci.renderPass = rp;
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
        return p;
    };
    VkPipeline p_opaque = make_pipe(m_vs_bda, m_fs_col, true, false);
    VkPipeline p_disc   = make_pipe(m_vs_q,   m_fs_d,   true, false);
    VkPipeline p_blend  = make_pipe(m_vs_bl,  m_fs_col, false, true);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qfi; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cp = VK_NULL_HANDLE;
    VK_CHK(vkCreateCommandPool(dev, &cpci, nullptr, &cp));
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VK_CHK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkSemaphoreCreateInfo semci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore sem_acq = VK_NULL_HANDLE, sem_ren = VK_NULL_HANDLE;
    VK_CHK(vkCreateSemaphore(dev, &semci, nullptr, &sem_acq));
    VK_CHK(vkCreateSemaphore(dev, &semci, nullptr, &sem_ren));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fn = VK_NULL_HANDLE;
    VK_CHK(vkCreateFence(dev, &fci, nullptr, &fn));

    // Upload 8x8 texture once
    {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b1.image = tex.im;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {8, 8, 1};
        vkCmdCopyBufferToImage(cb, stg.b, tex.im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
        VK_CHK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VK_CHK(vkQueueSubmit(q, 1, &si, fn));
        VK_CHK(vkWaitForFences(dev, 1, &fn, VK_TRUE, UINT64_MAX));
        VK_CHK(vkResetFences(dev, 1, &fn));
    }

    for (uint32_t f = 0; f < 2; ++f) {
        ubo_map[f].bda_ptr = bda_vbo.bda;
        ubo_map[f].tint[0] = (f == 0) ? 1.0f : 0.6f;
        ubo_map[f].tint[1] = (f == 0) ? 1.0f : 1.0f;
        ubo_map[f].tint[2] = (f == 0) ? 1.0f : 0.8f;
        ubo_map[f].tint[3] = 1.0f;
        ubo_map[f].shift[0] = (f == 0) ? 0.0f : 0.12f;
        ubo_map[f].shift[1] = (f == 0) ? 0.0f : -0.08f;

        uint32_t img_idx = 0;
        VK_CHK(vkAcquireNextImageKHR(dev, sc, UINT64_MAX, sem_acq, VK_NULL_HANDLE, &img_idx));
        VK_CHK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue cv[2]{};
        cv[0].color = {{0.08f, 0.08f, 0.14f, 1.0f}};
        cv[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rbi.renderPass = rp; rbi.framebuffer = fb; rbi.renderArea = {{0, 0}, {W, H}};
        rbi.clearValueCount = 2; rbi.pClearValues = cv;
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        uint32_t doff = f * (uint32_t)sizeof(DynUbo);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 1, &doff);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_opaque);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_disc);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_blend);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(cb);

        VkImageMemoryBarrier sb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        sb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; sb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        sb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; sb.image = sc_imgs[img_idx];
        sb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &sb);
        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.extent = {W, H, 1};
        vkCmdCopyImage(cb, col.im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sc_imgs[img_idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
        sb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; sb.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        sb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; sb.dstAccessMask = 0;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &sb);
        VK_CHK(vkEndCommandBuffer(cb));

        VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1; si.pWaitSemaphores = &sem_acq; si.pWaitDstStageMask = &ws;
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        si.signalSemaphoreCount = 1; si.pSignalSemaphores = &sem_ren;
        VK_CHK(vkQueueSubmit(q, 1, &si, fn));
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &sem_ren;
        pi.swapchainCount = 1; pi.pSwapchains = &sc; pi.pImageIndices = &img_idx;
        VK_CHK(vkQueuePresentKHR(q, &pi));
        VK_CHK(vkWaitForFences(dev, 1, &fn, VK_TRUE, UINT64_MAX));
        VK_CHK(vkResetFences(dev, 1, &fn));
    }

    vkDeviceWaitIdle(dev);
    vkDestroyFence(dev, fn, nullptr);
    vkDestroySemaphore(dev, sem_acq, nullptr);
    vkDestroySemaphore(dev, sem_ren, nullptr);
    vkDestroyCommandPool(dev, cp, nullptr);
    vkDestroyPipeline(dev, p_opaque, nullptr);
    vkDestroyPipeline(dev, p_disc, nullptr);
    vkDestroyPipeline(dev, p_blend, nullptr);
    vkDestroyShaderModule(dev, m_vs_bda, nullptr);
    vkDestroyShaderModule(dev, m_fs_col, nullptr);
    vkDestroyShaderModule(dev, m_vs_q, nullptr);
    vkDestroyShaderModule(dev, m_fs_d, nullptr);
    vkDestroyShaderModule(dev, m_vs_bl, nullptr);
    vkDestroyFramebuffer(dev, fb, nullptr);
    vkDestroyRenderPass(dev, rp, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroySampler(dev, samp, nullptr);
    free_buf(dev, ubo);
    free_buf(dev, bda_vbo);
    free_buf(dev, stg);
    free_img(dev, tex);
    free_img(dev, dep);
    free_img(dev, col);
    vkDestroySwapchainKHR(dev, sc, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroySurfaceKHR(inst, surf, nullptr);
    vkDestroyInstance(inst, nullptr);
    XDestroyWindow(dpy, win); XCloseDisplay(dpy);
    std::printf("[gen_smcl_contract] 2 frames recorded OK (bda=0x%llx)\n", 0ULL);
    return 0;
}
