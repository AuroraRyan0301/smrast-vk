// bench/test_dx12_perf.cpp — DX12 / vkd3d-proton Submission-Shape Differential Test & Benchmark
// Verifies 0-diff vs Native Vulkan ICD AND measures speedup across the 3 DX12 bottlenecks:
//   1. MDI > 2048 draws (vkCmdDrawIndexedIndirectCount maxDrawCount=4096, 90% empty culled draws,
//      with visible geometry at draw indices > 2048 to prove zero silent clamp!)
//   2. DX12 Placed Resources (VK_IMAGE_CREATE_ALIAS_BIT non-overlapping heap) + UAV+RTV (STORAGE_BIT)
//      + Dynamic Rendering (LOAD_OP_LOAD) + explicit vkCmdPipelineBarrier2 compute-write invalidation
//   3. Global DX12 Bindless Descriptor Heap (>64 images & buffers -> imgs_overflow & bufs_overflow)
//      interleaved with 16 Dynamic Rendering passes + 32 Compute Dispatches (Wave Engine concurrency!)

#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#define VK_CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "VK_CHECK failed (%d) at line %d: %s\n", (int)_r, __LINE__, #x); exit(1); } } while (0)

static std::vector<uint32_t> load_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> v(sz / 4);
    f.read((char*)v.data(), sz);
    return v;
}

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    fprintf(stderr, "No memory type for bits=0x%x req=0x%x\n", bits, req);
    exit(1);
}

struct Buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    void* ptr = nullptr;
    VkDeviceSize sz = 0;
};

static Buf mk_buf(VkDevice dev, VkPhysicalDevice pd, VkDeviceSize sz, VkBufferUsageFlags u,
                  VkMemoryPropertyFlags pf, const void* init = nullptr) {
    Buf o{}; o.sz = sz;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE};
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &o.b));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, o.b, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, find_mem(pd, mr.memoryTypeBits, pf)};
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &o.m));
    VK_CHECK(vkBindBufferMemory(dev, o.b, o.m, 0));
    if (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        VK_CHECK(vkMapMemory(dev, o.m, 0, sz, 0, &o.ptr));
        if (init) memcpy(o.ptr, init, sz);
    }
    return o;
}

int main(int argc, char** argv) {
    const char* dump_path = nullptr;
    for (int i = 1; i + 1 < argc; ++i)
        if (strcmp(argv[i], "--dump") == 0) dump_path = argv[++i];

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "test_dx12_perf", 1, "smrast", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t pdc = 0;
    vkEnumeratePhysicalDevices(inst, &pdc, nullptr);
    std::vector<VkPhysicalDevice> pds(pdc);
    vkEnumeratePhysicalDevices(inst, &pdc, pds.data());
    VkPhysicalDevice pd = pds[0];
    VkPhysicalDeviceProperties pdp{};
    vkGetPhysicalDeviceProperties(pd, &pdp);
    printf("[test_dx12_perf] GPU: %s\n", pdp.deviceName);

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, nullptr);
    std::vector<VkQueueFamilyProperties> qfps(qfc);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfps.data());
    uint32_t qfi = 0;
    for (uint32_t i = 0; i < qfc; ++i)
        if ((qfps[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) { qfi = i; break; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfi, 1, &prio};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    f12.drawIndirectCount = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    f2.features.multiDrawIndirect = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci};
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfi, 0, &q);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfi};
    VkCommandPool cp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cp));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    const uint32_t W = 256, H = 256;
    const VkMemoryPropertyFlags host_pf = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    // 1. Build 8x8 grid of colored quads (128 triangles = 384 indices), scattered across 4096 MDI slots
    //    with slots 2048..4095 holding the bottom half of the grid (verifies NO 2048 clamp!)
    struct Vtx { float x, y, r, g, b; };
    std::vector<Vtx> verts;
    std::vector<uint32_t> idxs;
    std::vector<VkDrawIndexedIndirectCommand> mdi(4096, {0, 0, 0, 0, 0});
    for (uint32_t gy = 0; gy < 8; ++gy) {
        for (uint32_t gx = 0; gx < 8; ++gx) {
            uint32_t cell = gy * 8 + gx;
            float x0 = -0.95f + gx * (1.90f / 8.0f) + 0.015f;
            float x1 = x0 + (1.90f / 8.0f) - 0.03f;
            float y0 = -0.95f + gy * (1.90f / 8.0f) + 0.015f;
            float y1 = y0 + (1.90f / 8.0f) - 0.03f;
            float r = (gx + 1) / 8.0f, g = (gy + 1) / 8.0f, b = ((cell & 1) ? 0.85f : 0.25f);
            uint32_t base_v = (uint32_t)verts.size();
            uint32_t base_i = (uint32_t)idxs.size();
            verts.push_back({x0, y0, r, g, b});
            verts.push_back({x1, y0, r, g, b});
            verts.push_back({x1, y1, r, g, b});
            verts.push_back({x0, y1, r, g, b});
            idxs.push_back(base_v + 0); idxs.push_back(base_v + 1); idxs.push_back(base_v + 2);
            idxs.push_back(base_v + 0); idxs.push_back(base_v + 2); idxs.push_back(base_v + 3);
            // Place cells 0..31 in slots 0..2000, cells 32..63 in slots 2100..4090!
            uint32_t slot = (cell < 32) ? (cell * 60 + 13) : (2100 + (cell - 32) * 62);
            mdi[slot] = {6, 1, base_i, 0, 0};
        }
    }
    uint32_t draw_cnt_val = 4096;
    Buf vb = mk_buf(dev, pd, verts.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_pf, verts.data());
    Buf ib = mk_buf(dev, pd, idxs.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host_pf, idxs.data());
    Buf mdi_b = mk_buf(dev, pd, mdi.size() * sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, host_pf, mdi.data());
    Buf cnt_b = mk_buf(dev, pd, 16, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, host_pf, &draw_cnt_val);
    Buf rb_b = mk_buf(dev, pd, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_pf);

    // 2. Create 8 DX12 Placed-Resource RTs (ALIAS_BIT + COLOR_ATTACHMENT + STORAGE + SAMPLED + TRANSFER_SRC)
    //    suballocated at NON-OVERLAPPING offsets inside ONE shared VkDeviceMemory heap!
    const uint32_t N_RTS = 8;
    VkImage rts[N_RTS]{};
    VkImageView rt_views[N_RTS]{};
    VkMemoryRequirements rt_mr{};
    for (uint32_t i = 0; i < N_RTS; ++i) {
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr,
            VK_IMAGE_CREATE_ALIAS_BIT, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1,
            VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        VK_CHECK(vkCreateImage(dev, &imci, nullptr, &rts[i]));
        vkGetImageMemoryRequirements(dev, rts[i], &rt_mr);
    }
    VkDeviceSize rt_stride = (rt_mr.size + rt_mr.alignment - 1) & ~(rt_mr.alignment - 1);
    VkMemoryAllocateInfo rmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, rt_stride * N_RTS,
        find_mem(pd, rt_mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VkDeviceMemory rt_heap = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &rmai, nullptr, &rt_heap));
    for (uint32_t i = 0; i < N_RTS; ++i) {
        VK_CHECK(vkBindImageMemory(dev, rts[i], rt_heap, rt_stride * i));
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, rts[i],
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &rt_views[i]));
    }

    VkImage dep_img = VK_NULL_HANDLE;
    VkDeviceMemory dep_mem = VK_NULL_HANDLE;
    VkImageView dep_view = VK_NULL_HANDLE;
    {
        VkImageCreateInfo dci_i{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr,
            VK_IMAGE_CREATE_ALIAS_BIT, VK_IMAGE_TYPE_2D, VK_FORMAT_D32_SFLOAT, {W, H, 1}, 1, 1,
            VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        VK_CHECK(vkCreateImage(dev, &dci_i, nullptr, &dep_img));
        VkMemoryRequirements dmr{};
        vkGetImageMemoryRequirements(dev, dep_img, &dmr);
        VkMemoryAllocateInfo dmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dmr.size,
            find_mem(pd, dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        VK_CHECK(vkAllocateMemory(dev, &dmai, nullptr, &dep_mem));
        VK_CHECK(vkBindImageMemory(dev, dep_img, dep_mem, 0));
        VkImageViewCreateInfo divci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, dep_img,
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT, {}, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
        VK_CHECK(vkCreateImageView(dev, &divci, nullptr, &dep_view));
    }

    // 3. Create a DX12-style Global Bindless Descriptor Heap (>64 storage images & >64 SSBOs -> imgs_overflow & bufs_overflow!)
    const uint32_t N_BIND = 72;
    std::vector<Buf> dummy_bufs;
    for (uint32_t i = 0; i < N_BIND; ++i)
        dummy_bufs.push_back(mk_buf(dev, pd, 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));

    VkDescriptorSetLayoutBinding b_bind[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, N_BIND, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, N_BIND, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b_bind};
    VkDescriptorSetLayout bl_dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &bl_dsl));
    VkPushConstantRange comp_pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo cplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &bl_dsl, 1, &comp_pcr};
    VkPipelineLayout comp_pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &cplci, nullptr, &comp_pl));

    VkDescriptorPoolSize dps[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, N_BIND},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, N_BIND},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, dps};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &bl_dsl};
    VkDescriptorSet bl_ds = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &bl_ds));

    std::vector<VkDescriptorImageInfo> dii(N_BIND);
    std::vector<VkDescriptorBufferInfo> dbi(N_BIND);
    for (uint32_t i = 0; i < N_BIND; ++i) {
        dii[i] = {VK_NULL_HANDLE, rt_views[i % N_RTS], VK_IMAGE_LAYOUT_GENERAL};
        dbi[i] = {dummy_bufs[i].b, 0, 256};
    }
    VkWriteDescriptorSet ws[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bl_ds, 0, 0, N_BIND, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, dii.data(), nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bl_ds, 1, 0, N_BIND, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, dbi.data(), nullptr},
    };
    vkUpdateDescriptorSets(dev, 2, ws, 0, nullptr);

    // 4. Graphics & Compute Pipelines (Dynamic Rendering)
    auto vs_spv = load_spv("bench/dx12_perf.vert.spv");
    auto fs_spv = load_spv("bench/dx12_perf.frag.spv");
    auto cs_spv = load_spv("bench/dx12_perf.comp.spv");
    auto mk_sm = [&](const std::vector<uint32_t>& s) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, s.size() * 4, s.data()};
        VkShaderModule m = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(dev, &ci, nullptr, &m));
        return m;
    };
    VkShaderModule vsm = mk_sm(vs_spv), fsm = mk_sm(fs_spv), csm = mk_sm(cs_spv);

    VkPipelineLayoutCreateInfo gplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout gfx_pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &gplci, nullptr, &gfx_pl));

    VkVertexInputBindingDescription vbd{0, sizeof(Vtx), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vad[2] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 8},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vbd, 2, vad};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkViewport vp{0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds_st{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
        VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS_OR_EQUAL, VK_FALSE, VK_FALSE};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkFormat cf = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &cf, VK_FORMAT_D32_SFLOAT};
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vsm, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fsm, "main"},
    };
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &prci, 0, 2, stages, &vi, &ia, nullptr, &vps, &rs, &ms, &ds_st, &cbs, nullptr, gfx_pl, VK_NULL_HANDLE, 0};
    VkPipeline gfx_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &gfx_pipe));

    VkComputePipelineCreateInfo cpci2{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main"},
        comp_pl, VK_NULL_HANDLE, -1};
    VkPipeline comp_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci2, nullptr, &comp_pipe));

    auto run_frame = [&]() {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));

        // Transition all 8 Placed-Resource RTs UNDEFINED -> GENERAL
        VkImageMemoryBarrier2 ibs[N_RTS]{};
        for (uint32_t i = 0; i < N_RTS; ++i) {
            ibs[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rts[i], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        }
        VkDependencyInfo dep0{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, N_RTS, ibs};
        vkCmdPipelineBarrier2(cb, &dep0);

        // Pass A: Render 4096-slot MDI (90% empty, real cells across 0..4090) into all 8 RTs interleaved with Bindless Compute!
        for (uint32_t i = 0; i < N_RTS; ++i) {
            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, rt_views[i],
                VK_IMAGE_LAYOUT_GENERAL, VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0.05f, 0.08f, 0.12f, 1.0f}}}};
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, dep_view,
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{1.0f, 0.0f}}}};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0, 0}, {W, H}}, 1, 0, 1, &ca, &da};
            vkCmdBeginRendering(cb, &ri);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
            VkDeviceSize voff = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &vb.b, &voff);
            vkCmdBindIndexBuffer(cb, ib.b, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexedIndirectCount(cb, mdi_b.b, 0, cnt_b.b, 0, 4096, sizeof(VkDrawIndexedIndirectCommand));
            vkCmdEndRendering(cb);

            // Unrelated bindless compute dispatch touching OTHER buffer/image slots (must NOT kill Wave Engine!)
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pl, 0, 1, &bl_ds, 0, nullptr);
            uint32_t pc_noop[2] = {0u, 0u}; // mode 0: write only dummy SSBO
            vkCmdPushConstants(cb, comp_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc_noop);
            vkCmdDispatch(cb, 1, 1, 1);
        }

        // Pass B: Explicit vkCmdPipelineBarrier2 on RT[0] -> Bindless Compute UAV tint stripe -> Barrier2 -> Dynamic Rendering LOAD_OP_LOAD!
        VkImageMemoryBarrier2 b_to_cs{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rts[0], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo dep1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &b_to_cs};
        vkCmdPipelineBarrier2(cb, &dep1);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pl, 0, 1, &bl_ds, 0, nullptr);
        uint32_t pc_tint[2] = {1u, 0u}; // mode 1: invert center 64x64 patch of rt[0] via storage image!
        vkCmdPushConstants(cb, comp_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc_tint);
        vkCmdDispatch(cb, 8, 8, 1);

        VkImageMemoryBarrier2 b_to_rt{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rts[0], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo dep2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &b_to_rt};
        vkCmdPipelineBarrier2(cb, &dep2);

        // Pass C: Dynamic Rendering LOAD_OP_LOAD on RT[0] (must preserve Compute UAV patch + draw 1 top-left marker!)
        VkRenderingAttachmentInfo ca_load{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, rt_views[0],
            VK_IMAGE_LAYOUT_GENERAL, VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, {}};
        VkRenderingAttachmentInfo da_load{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, dep_view,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{1.0f, 0.0f}}}};
        VkRenderingInfo ri_load{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0, 0}, {W, H}}, 1, 0, 1, &ca_load, &da_load};
        vkCmdBeginRendering(cb, &ri_load);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
        VkDeviceSize voff = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.b, &voff);
        vkCmdBindIndexBuffer(cb, ib.b, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cb, 6, 1, 0, 0, 0);
        vkCmdEndRendering(cb);

        // Copy RT[0] -> host readback buffer
        VkImageMemoryBarrier2 b_to_cpy{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rts[0], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo dep3{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &b_to_cpy};
        vkCmdPipelineBarrier2(cb, &dep3);

        VkBufferImageCopy bic{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
        vkCmdCopyImageToBuffer(cb, rts[0], VK_IMAGE_LAYOUT_GENERAL, rb_b.b, 1, &bic);

        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
        VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(q));
    };

    run_frame();
    auto t0 = std::chrono::high_resolution_clock::now();
    const int ITERS = 30;
    for (int i = 0; i < ITERS; ++i) run_frame();
    auto t1 = std::chrono::high_resolution_clock::now();
    double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    const uint8_t* px = (const uint8_t*)rb_b.ptr;
    uint64_t hash = 14695981039346656037ULL;
    uint32_t bot_lit = 0, center_inv = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            uint32_t idx = (y * W + x) * 4;
            hash = (hash ^ px[idx + 0]) * 1099511628211ULL;
            hash = (hash ^ px[idx + 1]) * 1099511628211ULL;
            hash = (hash ^ px[idx + 2]) * 1099511628211ULL;
            if (y > 160 && (px[idx + 0] > 40 || px[idx + 1] > 40)) bot_lit++;
            if (x >= 100 && x < 156 && y >= 100 && y < 156 && px[idx + 2] > 180) center_inv++;
        }
    }
    printf("[test_dx12_perf] 32768 MDI draws + 8 Placed RTs + Bindless CS | avg=%.3f ms/f | bot_gt2048=%u center_cs=%u | hash=%016llx\n",
           avg_ms, bot_lit, center_inv, (unsigned long long)hash);
    if (dump_path) {
        std::ofstream of(dump_path, std::ios::binary);
        of.write((const char*)px, (size_t)W * H * 4);
    }
    bool ok = (bot_lit > 8000 && center_inv > 200);
    printf("[test_dx12_perf] %s\n", ok ? "PASS" : "FAIL");
    fflush(stdout);
    vkDeviceWaitIdle(dev);
    auto rm_buf = [&](const Buf& b) {
        if (b.b) vkDestroyBuffer(dev, b.b, nullptr);
        if (b.m) vkFreeMemory(dev, b.m, nullptr);
    };
    vkDestroyPipeline(dev, gfx_pipe, nullptr);
    vkDestroyPipeline(dev, comp_pipe, nullptr);
    vkDestroyPipelineLayout(dev, gfx_pl, nullptr);
    vkDestroyPipelineLayout(dev, comp_pl, nullptr);
    vkDestroyShaderModule(dev, vsm, nullptr);
    vkDestroyShaderModule(dev, fsm, nullptr);
    vkDestroyShaderModule(dev, csm, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyDescriptorSetLayout(dev, bl_dsl, nullptr);
    for (uint32_t i = 0; i < N_RTS; ++i) {
        if (rt_views[i]) vkDestroyImageView(dev, rt_views[i], nullptr);
        if (rts[i]) vkDestroyImage(dev, rts[i], nullptr);
    }
    if (rt_heap) vkFreeMemory(dev, rt_heap, nullptr);
    if (dep_view) vkDestroyImageView(dev, dep_view, nullptr);
    if (dep_img) vkDestroyImage(dev, dep_img, nullptr);
    if (dep_mem) vkFreeMemory(dev, dep_mem, nullptr);
    for (const auto& db : dummy_bufs) rm_buf(db);
    rm_buf(rb_b); rm_buf(cnt_b); rm_buf(mdi_b); rm_buf(ib); rm_buf(vb);
    vkDestroyCommandPool(dev, cp, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return ok ? 0 : 1;
}
