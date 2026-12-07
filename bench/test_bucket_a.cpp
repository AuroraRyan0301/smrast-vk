// test_bucket_a.cpp — Comprehensive Bucket A Conformance & GT Parity Test Suite
// Compares RTX PRO 5000 Native HW Vulkan GT vs RTX SmRast-VK vs H20 SmRast-VK.
//
// Usage:
//   ./build/test_bucket_a                      # self-check assertions only
//   ./build/test_bucket_a --dump-gt <dir>      # self-check + dump GT reference bins
//   ./build/test_bucket_a --verify-gt <dir>    # self-check + exact compare vs GT bins
//
// Wave A1 tests:
//   A1_01_barycentric             VK_KHR_fragment_shader_barycentric (BaryCoord, NoPersp, PerVertex, CW/CCW, Strip, LastPV)
//   A1_02_depth_bias_control      VK_EXT_depth_bias_control (FORMAT vs FORCE_UNORM vs FLOAT on D32F)
//   A1_03_color_write_enable      VK_EXT_color_write_enable (static + dynamic MRT write masks + depth preserved)
//   A1_04_multi_draw              VK_EXT_multi_draw (DrawMulti + DrawMultiIndexed custom stride + pVertexOffset)
//   A1_05_discard_rectangles      VK_EXT_discard_rectangles v2 (INCLUSIVE/EXCLUSIVE + dynamic toggle + depth-only)
//   A1_06_alpha_to_one            core alphaToOne (4x MSAA alpha forced to 1.0 before blend)
//   A1_07_variable_multisample    core variableMultisampleRate (attachmentless 4x MSAA sampleShading)
//   A1_08_queries_pstats_pgen     pipelineStatisticsQuery + inheritedQueries + VK_EXT_primitives_generated_query + CopyQueryPoolResults
//   A1_09_nested_cb               VK_EXT_nested_command_buffer (3-level nested secondary CBs + simultaneous reuse)
//   A1_10_vertex_input_dynamic    VK_EXT_vertex_input_dynamic_state (pVertexInputState=null, switching layouts + instancing)
// Wave A2 tests:
//   A2_01_conservative_rast       VK_EXT_conservative_rasterization (OVERESTIMATE + extra + UNDERESTIMATE + FullyCovered)
//   A2_02_sample_locations        VK_EXT_sample_locations (1x static+dynamic, 4x clustered vs split, MultisampleProps)
//   A2_03_fragment_interlock      VK_EXT_fragment_shader_interlock (16 overlapping tris strict ordered non-commutative RMW)
//   A2_04_post_depth_coverage     VK_EXT_post_depth_coverage (4x MSAA early-Z partial sample occlusion -> gl_SampleMaskIn[0])
//   A2_05_fragment_shading_rate   VK_KHR_fragment_shading_rate (Attachment R8_UINT + Dynamic + Primitive + Combiners + Fine Depth)
//   A2_06_blend_op_advanced       VK_EXT_blend_operation_advanced (16 ops: Porter-Duff, RGB, HSL, Disjoint/Conjoint, Coherent 2-tri)
//   A2_07_dyn_rendering_local_rd  VK_KHR_dynamic_rendering_local_read (AttachmentLocations swap + BY_REGION barrier + subpassLoad)

#include <vulkan/vulkan.h>
#ifndef VK_KHR_dynamic_rendering_local_read
#define VK_KHR_dynamic_rendering_local_read 1
#define VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME "VK_KHR_dynamic_rendering_local_read"
#define VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR ((VkImageLayout)1000232000)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR ((VkStructureType)1000232000)
#define VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR ((VkStructureType)1000232001)
#define VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR ((VkStructureType)1000232002)
typedef struct VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR {
    VkStructureType sType; void* pNext; VkBool32 dynamicRenderingLocalRead;
} VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR;
typedef struct VkRenderingAttachmentLocationInfoKHR {
    VkStructureType sType; const void* pNext; uint32_t colorAttachmentCount; const uint32_t* pColorAttachmentLocations;
} VkRenderingAttachmentLocationInfoKHR;
typedef struct VkRenderingInputAttachmentIndexInfoKHR {
    VkStructureType sType; const void* pNext; uint32_t colorAttachmentCount;
    const uint32_t* pColorAttachmentInputIndices; const uint32_t* pDepthInputAttachmentIndex; const uint32_t* pStencilInputAttachmentIndex;
} VkRenderingInputAttachmentIndexInfoKHR;
typedef void (VKAPI_PTR *PFN_vkCmdSetRenderingAttachmentLocationsKHR)(VkCommandBuffer, const VkRenderingAttachmentLocationInfoKHR*);
typedef void (VKAPI_PTR *PFN_vkCmdSetRenderingInputAttachmentIndicesKHR)(VkCommandBuffer, const VkRenderingInputAttachmentIndexInfoKHR*);
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <atomic>
#include <algorithm>
#include <sys/stat.h>
#include <unistd.h>

#define VK_CHK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "VK ERR %d at %s:%d\n", (int)_r, __FILE__, __LINE__); exit(1); } } while (0)

static std::string g_dump_dir;
static std::string g_verify_dir;
static int g_pass_cnt = 0;
static int g_fail_cnt = 0;
static std::atomic<int> g_tmp_id{0};

static void ensure_dir(const std::string& d) {
    if (!d.empty()) mkdir(d.c_str(), 0755);
}

static uint64_t fnv1a_str(const char* a, const char* b) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const unsigned char* p = (const unsigned char*)a; *p; ++p) { h ^= *p; h *= 0x100000001b3ULL; }
    h ^= 0xFFu; h *= 0x100000001b3ULL;
    for (const unsigned char* p = (const unsigned char*)b; *p; ++p) { h ^= *p; h *= 0x100000001b3ULL; }
    return h;
}

static std::vector<uint32_t> compile_glsl(const char* src, const char* stage) {
    char hbuf[32];
    snprintf(hbuf, sizeof(hbuf), "spv_%016llx.spv", (unsigned long long)fnv1a_str(stage, src));
    if (!g_verify_dir.empty()) {
        std::string cached = g_verify_dir + "/" + hbuf;
        FILE* cf = fopen(cached.c_str(), "rb");
        if (cf) {
            fseek(cf, 0, SEEK_END);
            size_t sz = (size_t)ftell(cf);
            fseek(cf, 0, SEEK_SET);
            std::vector<uint32_t> spv(sz / 4);
            if (sz > 0 && fread(spv.data(), 1, sz, cf) == sz) { fclose(cf); return spv; }
            fclose(cf);
        }
    }
    int id = g_tmp_id.fetch_add(1);
    std::string in_p = "/tmp/sm_ba_tmp_" + std::to_string(getpid()) + "_" + std::to_string(id) + "." + stage;
    std::string out_p = "/tmp/sm_ba_tmp_" + std::to_string(getpid()) + "_" + std::to_string(id) + ".spv";
    FILE* f = fopen(in_p.c_str(), "wb");
    if (!f) { fprintf(stderr, "fopen failed %s\n", in_p.c_str()); exit(1); }
    fwrite(src, 1, strlen(src), f);
    fclose(f);
    const char* glslang = getenv("GLSLANG_BIN");
    if (!glslang || !glslang[0]) glslang = "glslangValidator";
    std::string cmd = std::string(glslang) + " --target-env vulkan1.3 -V " + in_p + " -o " + out_p + " >/dev/null";
    if (system(cmd.c_str()) != 0) {
        fprintf(stderr, "glslangValidator FAILED (%s):\n%s\n", stage, src);
        std::string cmd2 = std::string(glslang) + " --target-env vulkan1.3 -V " + in_p + " -o " + out_p;
        int ign = system(cmd2.c_str()); (void)ign;
        exit(1);
    }
    f = fopen(out_p.c_str(), "rb");
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> spv(sz / 4);
    if (fread(spv.data(), 1, sz, f) != sz) { fprintf(stderr, "fread spv failed\n"); exit(1); }
    fclose(f);
    remove(in_p.c_str());
    remove(out_p.c_str());
    if (!g_dump_dir.empty()) {
        std::string cached = g_dump_dir + "/" + hbuf;
        FILE* cf = fopen(cached.c_str(), "wb");
        if (cf) { fwrite(spv.data(), 1, sz, cf); fclose(cf); }
    }
    return spv;
}

static VkShaderModule make_mod(VkDevice dev, const char* src, const char* stage) {
    auto spv = compile_glsl(src, stage);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHK(vkCreateShaderModule(dev, &ci, nullptr, &m));
    return m;
}

static bool gt_compare_u8(const char* name, const uint8_t* data, size_t nbytes, int tol = 1) {
    if (!g_dump_dir.empty()) {
        std::string p = g_dump_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "wb");
        if (!f) { fprintf(stderr, "FAIL: cannot write GT %s\n", p.c_str()); return false; }
        fwrite(data, 1, nbytes, f);
        fclose(f);
        printf("  [GT-DUMP] %s (%zu bytes)\n", name, nbytes);
        return true;
    }
    if (!g_verify_dir.empty()) {
        std::string p = g_verify_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "  [GT-ERR] missing GT file %s\n", p.c_str()); return false; }
        std::vector<uint8_t> ref(nbytes);
        size_t got = fread(ref.data(), 1, nbytes, f);
        fclose(f);
        if (got != nbytes) { fprintf(stderr, "  [GT-ERR] size mismatch %s: got %zu vs %zu\n", name, got, nbytes); return false; }
        int max_d = 0;
        size_t mism = 0, exact_mism = 0;
        size_t first_idx = 0;
        for (size_t i = 0; i < nbytes; ++i) {
            int d = std::abs((int)data[i] - (int)ref[i]);
            if (d > 0) exact_mism++;
            if (d > max_d) max_d = d;
            if (d > tol) {
                if (mism == 0) first_idx = i;
                mism++;
            }
        }
        printf("  [GT-CMP] %-28s max_diff=%d exact_mism=%zu/%zu over_tol(%d)=%zu",
               name, max_d, exact_mism, nbytes, tol, mism);
        if (mism > 0) {
            printf(" FIRST@byte %zu: got=%u ref=%u\n", first_idx, data[first_idx], ref[first_idx]);
            return false;
        }
        printf(" OK\n");
    }
    return true;
}

static bool gt_compare_f32(const char* name, const float* data, size_t nfloats, float tol = 1e-5f) {
    size_t nbytes = nfloats * sizeof(float);
    if (!g_dump_dir.empty()) {
        std::string p = g_dump_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "wb");
        if (!f) { fprintf(stderr, "FAIL: cannot write GT %s\n", p.c_str()); return false; }
        fwrite(data, 1, nbytes, f);
        fclose(f);
        printf("  [GT-DUMP] %s (%zu floats)\n", name, nfloats);
        return true;
    }
    if (!g_verify_dir.empty()) {
        std::string p = g_verify_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "  [GT-ERR] missing GT file %s\n", p.c_str()); return false; }
        std::vector<float> ref(nfloats);
        size_t got = fread(ref.data(), 1, nbytes, f);
        fclose(f);
        if (got != nbytes) { fprintf(stderr, "  [GT-ERR] size mismatch %s\n", name); return false; }
        float max_d = 0.0f;
        size_t mism = 0, first_i = 0;
        for (size_t i = 0; i < nfloats; ++i) {
            float d = std::fabs(data[i] - ref[i]);
            if (std::isnan(d) || d > max_d) max_d = d;
            if (std::isnan(d) || d > tol) {
                if (mism == 0) first_i = i;
                mism++;
            }
        }
        printf("  [GT-CMP] %-28s max_diff=%.7g over_tol(%.1e)=%zu/%zu",
               name, max_d, tol, mism, nfloats);
        if (mism > 0) {
            printf(" FIRST@%zu: got=%.7g ref=%.7g\n", first_i, data[first_i], ref[first_i]);
            return false;
        }
        printf(" OK\n");
    }
    return true;
}

static bool gt_compare_u32(const char* name, const uint32_t* data, size_t n) {
    size_t nbytes = n * sizeof(uint32_t);
    if (!g_dump_dir.empty()) {
        std::string p = g_dump_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "wb");
        fwrite(data, 1, nbytes, f);
        fclose(f);
        printf("  [GT-DUMP] %s (%zu u32s)\n", name, n);
        return true;
    }
    if (!g_verify_dir.empty()) {
        std::string p = g_verify_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "  [GT-ERR] missing GT file %s\n", p.c_str()); return false; }
        std::vector<uint32_t> ref(n);
        size_t got = fread(ref.data(), 1, nbytes, f);
        fclose(f);
        if (got != nbytes) return false;
        size_t mism = 0, first_i = 0;
        for (size_t i = 0; i < n; ++i) {
            if (data[i] != ref[i]) {
                if (mism == 0) first_i = i;
                mism++;
            }
        }
        printf("  [GT-CMP] %-28s mism=%zu/%zu", name, mism, n);
        if (mism > 0) {
            printf(" FIRST@%zu: got=0x%x ref=0x%x\n", first_i, data[first_i], ref[first_i]);
            return false;
        }
        printf(" EXACT\n");
    }
    return true;
}

struct VkCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    bool has_dbias_float = false;

    // Wave A1 function pointers
    PFN_vkCmdSetDepthBias2EXT pfnCmdSetDepthBias2EXT = nullptr;
    PFN_vkCmdSetColorWriteEnableEXT pfnCmdSetColorWriteEnableEXT = nullptr;
    PFN_vkCmdDrawMultiEXT pfnCmdDrawMultiEXT = nullptr;
    PFN_vkCmdDrawMultiIndexedEXT pfnCmdDrawMultiIndexedEXT = nullptr;
    PFN_vkCmdSetDiscardRectangleEXT pfnCmdSetDiscardRectangleEXT = nullptr;
    PFN_vkCmdSetDiscardRectangleEnableEXT pfnCmdSetDiscardRectangleEnableEXT = nullptr;
    PFN_vkCmdSetDiscardRectangleModeEXT pfnCmdSetDiscardRectangleModeEXT = nullptr;
    PFN_vkCmdSetVertexInputEXT pfnCmdSetVertexInputEXT = nullptr;
    PFN_vkCmdBeginQueryIndexedEXT pfnCmdBeginQueryIndexedEXT = nullptr;
    PFN_vkCmdEndQueryIndexedEXT pfnCmdEndQueryIndexedEXT = nullptr;

    // Wave A2 function pointers & capability flags
    PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT pfnGetPhysicalDeviceMultisamplePropertiesEXT = nullptr;
    PFN_vkCmdSetSampleLocationsEXT pfnCmdSetSampleLocationsEXT = nullptr;
    PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR pfnGetPhysicalDeviceFragmentShadingRatesKHR = nullptr;
    PFN_vkCmdSetFragmentShadingRateKHR pfnCmdSetFragmentShadingRateKHR = nullptr;
    PFN_vkCmdSetRenderingAttachmentLocationsKHR pfnCmdSetRenderingAttachmentLocationsKHR = nullptr;
    PFN_vkCmdSetRenderingInputAttachmentIndicesKHR pfnCmdSetRenderingInputAttachmentIndicesKHR = nullptr;
    bool has_cons_under = false;
    bool has_cons_fully_cov = false;
    float max_cons_extra = 0.0f;
};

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
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags asp = 0;
};

struct BufObj {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* ptr = nullptr;
    VkDeviceSize sz = 0;
};

static ImgObj make_img(VkCtx& c, uint32_t w, uint32_t h, VkFormat fmt,
                       VkImageUsageFlags usage, VkImageAspectFlags asp,
                       VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT) {
    ImgObj o; o.w = w; o.h = h; o.fmt = fmt; o.asp = asp;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {w, h, 1}, 1, 1,
                         samples, VK_IMAGE_TILING_OPTIMAL, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    VK_CHK(vkCreateImage(c.dev, &ci, nullptr, &o.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(c.dev, o.img, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                            find_mem(c.pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VK_CHK(vkAllocateMemory(c.dev, &ai, nullptr, &o.mem));
    VK_CHK(vkBindImageMemory(c.dev, o.img, o.mem, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0,
                             o.img, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {asp, 0, 1, 0, 1}};
    VK_CHK(vkCreateImageView(c.dev, &vi, nullptr, &o.view));
    return o;
}

static void destroy_img(VkCtx& c, ImgObj& o) {
    if (o.view) vkDestroyImageView(c.dev, o.view, nullptr);
    if (o.img)  vkDestroyImage(c.dev, o.img, nullptr);
    if (o.mem)  vkFreeMemory(c.dev, o.mem, nullptr);
    o = {};
}

static BufObj make_buf(VkCtx& c, VkDeviceSize sz, VkBufferUsageFlags usage, const void* init_data = nullptr) {
    BufObj o; o.sz = sz;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE};
    VK_CHK(vkCreateBuffer(c.dev, &ci, nullptr, &o.buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(c.dev, o.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                            find_mem(c.pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    VK_CHK(vkAllocateMemory(c.dev, &ai, nullptr, &o.mem));
    VK_CHK(vkBindBufferMemory(c.dev, o.buf, o.mem, 0));
    VK_CHK(vkMapMemory(c.dev, o.mem, 0, sz, 0, &o.ptr));
    if (init_data) memcpy(o.ptr, init_data, (size_t)sz);
    else memset(o.ptr, 0, (size_t)sz);
    return o;
}

static void destroy_buf(VkCtx& c, BufObj& o) {
    if (o.ptr) vkUnmapMemory(c.dev, o.mem);
    if (o.buf) vkDestroyBuffer(c.dev, o.buf, nullptr);
    if (o.mem) vkFreeMemory(c.dev, o.mem, nullptr);
    o = {};
}

static VkCommandBuffer begin_one_time(VkCtx& c) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, c.cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHK(vkAllocateCommandBuffers(c.dev, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_CHK(vkBeginCommandBuffer(cb, &bi));
    return cb;
}

static void end_and_wait(VkCtx& c, VkCommandBuffer cb) {
    VK_CHK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
    VK_CHK(vkQueueSubmit(c.q, 1, &si, VK_NULL_HANDLE));
    VK_CHK(vkQueueWaitIdle(c.q));
    vkFreeCommandBuffers(c.dev, c.cp, 1, &cb);
}

static void readback_img(VkCtx& c, const ImgObj& img, VkImageLayout cur_layout, void* dst, size_t nbytes) {
    BufObj staging = make_buf(c, nbytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    VkCommandBuffer cb = begin_one_time(c);
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT, cur_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img.img, {img.asp, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    VkBufferImageCopy reg{};
    reg.imageSubresource = {img.asp, 0, 0, 1};
    reg.imageExtent = {img.w, img.h, 1};
    vkCmdCopyImageToBuffer(cb, img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buf, 1, &reg);
    end_and_wait(c, cb);
    memcpy(dst, staging.ptr, nbytes);
    destroy_buf(c, staging);
}

static VkRenderPass make_rp_color_depth(VkCtx& c, uint32_t num_color, VkFormat color_fmt,
                                        bool has_depth, VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT,
                                        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT,
                                        bool resolve = false) {
    std::vector<VkAttachmentDescription> atts;
    std::vector<VkAttachmentReference> crefs, rrefs;
    for (uint32_t i = 0; i < num_color; ++i) {
        VkAttachmentDescription a{};
        a.format = color_fmt;
        a.samples = samples;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        a.storeOp = resolve ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        crefs.push_back({(uint32_t)atts.size(), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
        atts.push_back(a);
    }
    if (resolve) {
        for (uint32_t i = 0; i < num_color; ++i) {
            VkAttachmentDescription a{};
            a.format = color_fmt;
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            rrefs.push_back({(uint32_t)atts.size(), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
            atts.push_back(a);
        }
    }
    VkAttachmentReference dref{};
    if (has_depth) {
        VkAttachmentDescription d{};
        d.format = depth_fmt;
        d.samples = samples;
        d.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        d.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        d.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        d.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        d.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        d.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dref = {(uint32_t)atts.size(), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        atts.push_back(d);
    }
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = (uint32_t)crefs.size();
    sp.pColorAttachments = crefs.empty() ? nullptr : crefs.data();
    sp.pResolveAttachments = rrefs.empty() ? nullptr : rrefs.data();
    sp.pDepthStencilAttachment = has_depth ? &dref : nullptr;

    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0,
        (uint32_t)atts.size(), atts.empty() ? nullptr : atts.data(), 1, &sp, 0, nullptr};
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHK(vkCreateRenderPass(c.dev, &rpci, nullptr, &rp));
    return rp;
}

static VkFramebuffer make_fb(VkCtx& c, VkRenderPass rp, const std::vector<VkImageView>& views, uint32_t w, uint32_t h) {
    VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp,
        (uint32_t)views.size(), views.empty() ? nullptr : views.data(), w, h, 1};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHK(vkCreateFramebuffer(c.dev, &ci, nullptr, &fb));
    return fb;
}

static void record_test(const char* name, bool ok) {
    if (ok) { printf("[PASS] %s\n", name); g_pass_cnt++; }
    else    { printf("[FAIL] %s\n", name); g_fail_cnt++; }
}

// ============================================================================
// A1_01: VK_KHR_fragment_shader_barycentric
// ============================================================================
static void test_a1_01_barycentric(VkCtx& c) {
    const uint32_t W = 128, H = 128;
    ImgObj color = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {color.view}, W, H);

    // 4 quadrants:
    //   Q0 (TL): TRIANGLE_LIST, CCW, perspective w=(1.0, 2.5, 0.7), output gl_BaryCoordEXT
    //   Q1 (TR): TRIANGLE_LIST, CW,  perspective w=(1.0, 2.5, 0.7), output gl_BaryCoordNoPerspEXT
    //   Q2 (BL): TRIANGLE_STRIP (4 verts = 2 tris), CCW, output PerVertexEXT non-symmetric mix
    //   Q3 (BR): TRIANGLE_LIST, LAST_VERTEX provoking mode, output v_pv[0] (provoking vertex!)
    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { uint mode; } pc;
layout(location = 0) out vec3 v_col;
void main() {
    if (pc.mode == 0u || pc.mode == 1u) {
        // Slanted perspective triangle (distinct w per vertex!)
        vec4 pts[3];
        if (pc.mode == 0u) {
            pts[0] = vec4(-0.8 * 1.0, -0.8 * 1.0, 0.2 * 1.0, 1.0);
            pts[1] = vec4( 0.8 * 2.5, -0.6 * 2.5, 0.5 * 2.5, 2.5);
            pts[2] = vec4(-0.1 * 0.7,  0.85 * 0.7, 0.8 * 0.7, 0.7);
        } else {
            // Reversed winding for CW frontFace test
            pts[0] = vec4(-0.8 * 1.0, -0.8 * 1.0, 0.2 * 1.0, 1.0);
            pts[1] = vec4(-0.1 * 0.7,  0.85 * 0.7, 0.8 * 0.7, 0.7);
            pts[2] = vec4( 0.8 * 2.5, -0.6 * 2.5, 0.5 * 2.5, 2.5);
        }
        gl_Position = pts[gl_VertexIndex];
        v_col = vec3(float(gl_VertexIndex == 0), float(gl_VertexIndex == 1), float(gl_VertexIndex == 2));
    } else if (pc.mode == 2u) {
        // TRIANGLE_STRIP: 4 verts -> tri 0 = (0,1,2), tri 1 = (1,3,2) in VK_FALSE provoking order
        vec2 p[4] = vec2[4](vec2(-0.85, -0.85), vec2(0.85, -0.85), vec2(-0.85, 0.85), vec2(0.85, 0.85));
        vec3 col[4] = vec3[4](vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0), vec3(1.0, 1.0, 0.0));
        gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
        v_col = col[gl_VertexIndex];
    } else {
        // TRIANGLE_LIST with LAST_VERTEX provoking: v0=red, v1=green, v2=blue -> provoking is v2=blue!
        vec2 p[3] = vec2[3](vec2(-0.85, -0.85), vec2(0.85, -0.85), vec2(0.0, 0.85));
        vec3 col[3] = vec3[3](vec3(1.0, 0.1, 0.1), vec3(0.1, 1.0, 0.1), vec3(0.1, 0.2, 1.0));
        gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
        v_col = col[gl_VertexIndex];
    }
}
)";
    const char* fs_src = R"(#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(push_constant) uniform PC { uint mode; } pc;
layout(location = 0) pervertexEXT in vec3 v_col[];
layout(location = 0) out vec4 out_c;
void main() {
    if (pc.mode == 0u) {
        out_c = vec4(gl_BaryCoordEXT, 1.0);
    } else if (pc.mode == 1u) {
        out_c = vec4(gl_BaryCoordNoPerspEXT, 1.0);
    } else if (pc.mode == 2u) {
        // Strictly non-symmetric weights on PerVertexEXT[0,1,2] + barycentric blend
        vec3 c = v_col[0] * 0.55 + v_col[1] * 0.30 + v_col[2] * 0.15;
        out_c = vec4(mix(c, gl_BaryCoordEXT, 0.25), 1.0);
    } else {
        // LAST_VERTEX provoking: v_col[0] must be vertex 2 (blue), v_col[1]=v0 (red), v_col[2]=v1 (green)
        out_c = vec4(v_col[0] * 0.7 + v_col[1] * 0.2 + v_col[2] * 0.1, 1.0);
    }
}
)";

    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkDynamicState dyns[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyns};

    auto make_pipe = [&](VkPrimitiveTopology topo, VkFrontFace ff, VkProvokingVertexModeEXT pvm) {
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, topo, VK_FALSE};
        VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pv{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT, nullptr, pvm};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, &pv, 0,
            VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, ff, VK_FALSE, 0, 0, 0, 1.0f};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages,
            &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, &ds, pl, rp, 0};
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
        return p;
    };

    VkPipeline p0 = make_pipe(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
    VkPipeline p1 = make_pipe(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FRONT_FACE_CLOCKWISE, VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
    VkPipeline p2 = make_pipe(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
    VkPipeline p3 = make_pipe(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    auto draw_quad = [&](VkPipeline p, uint32_t mode, uint32_t ox, uint32_t oy, uint32_t vc) {
        VkViewport v{(float)ox, (float)oy, 64.0f, 64.0f, 0.0f, 1.0f};
        VkRect2D sc{{(int32_t)ox, (int32_t)oy}, {64, 64}};
        vkCmdSetViewport(cmd, 0, 1, &v);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &mode);
        vkCmdDraw(cmd, vc, 1, 0, 0);
    };
    draw_quad(p0, 0, 0,  0,  3);
    draw_quad(p1, 1, 64, 0,  3);
    draw_quad(p2, 2, 0,  64, 4);
    draw_quad(p3, 3, 64, 64, 3);

    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    // Self-check Q3 (TRIANGLE_LIST + LAST_VERTEX provoking): Vulkan spec keeps PerVertexEXT[0,1,2]=(v0,v1,v2)!
    // v0=(1.0,0.1,0.1)*0.7 + v1*(0.2) + v2*(0.1) = (0.73, 0.29, 0.19) = (186, 74, 48)
    const uint8_t* q3p = &pix[(96 * W + 96) * 4];
    bool ok = (q3p[0] > 160 && q3p[1] < 100 && q3p[2] < 100);
    if (!ok) printf("  [ERR] Q3 LAST_VERTEX center=(%u,%u,%u)\n", q3p[0], q3p[1], q3p[2]);
    // Self-check Q0 center pixel (32, 32): barycentric sum ~ 255
    const uint8_t* q0p = &pix[(32 * W + 32) * 4];
    int bsum = (int)q0p[0] + q0p[1] + q0p[2];
    if (std::abs(bsum - 255) > 3) { printf("  [ERR] Q0 bary sum=%d (%u,%u,%u)\n", bsum, q0p[0], q0p[1], q0p[2]); ok = false; }
    // Verify Q0 != Q1 (perspective vs nopersp distinct because w=(1.0,2.5,0.7))
    const uint8_t* q1p = &pix[(32 * W + 96) * 4];
    if (std::abs((int)q0p[1] - (int)q1p[2]) < 15) {
        printf("  [ERR] Q0 vs Q1 persp/nopersp too close: Q0=(%u,%u,%u) Q1=(%u,%u,%u)\n",
               q0p[0], q0p[1], q0p[2], q1p[0], q1p[1], q1p[2]);
        ok = false;
    }

    ok = gt_compare_u8("A1_01_barycentric", pix.data(), pix.size(), 1) && ok;
    record_test("A1_01_barycentric", ok);

    vkDestroyPipeline(c.dev, p0, nullptr); vkDestroyPipeline(c.dev, p1, nullptr);
    vkDestroyPipeline(c.dev, p2, nullptr); vkDestroyPipeline(c.dev, p3, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, color);
}

// ============================================================================
// A1_02: VK_EXT_depth_bias_control
// ============================================================================
static void test_a1_02_depth_bias_control(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj depth = make_img(c, W, H, VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 0, VK_FORMAT_UNDEFINED, true, VK_FORMAT_D32_SFLOAT);
    VkFramebuffer fb = make_fb(c, rp, {depth.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 rect; float zval; } pc;
void main() {
    vec2 u[3] = vec2[3](vec2(pc.rect.x, pc.rect.y), vec2(pc.rect.z, pc.rect.y), vec2(pc.rect.x, pc.rect.w));
    vec2 u2[3] = vec2[3](vec2(pc.rect.z, pc.rect.y), vec2(pc.rect.z, pc.rect.w), vec2(pc.rect.x, pc.rect.w));
    vec2 p = (gl_VertexIndex < 3) ? u[gl_VertexIndex] : u2[gl_VertexIndex - 3];
    gl_Position = vec4(p, pc.zval, 1.0);
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 20};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_TRUE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
        VK_TRUE, VK_TRUE, VK_COMPARE_OP_ALWAYS};
    VkDynamicState dyn = VK_DYNAMIC_STATE_DEPTH_BIAS;
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 1, &st,
        &vi, &ia, nullptr, &vp, &rs, &ms, &ds, nullptr, &dyni, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);

    struct PC { float x0, y0, x1, y1, z; };
    auto draw_strip = [&](float x0, float x1, float z, float cf, VkDepthBiasRepresentationEXT repr) {
        VkDepthBiasRepresentationInfoEXT ri{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT, nullptr, repr, VK_FALSE};
        VkDepthBiasInfoEXT dbi{VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT, &ri, cf, 0.0f, 0.0f};
        c.pfnCmdSetDepthBias2EXT(cmd, &dbi);
        PC pc{x0, -1.0f, x1, 1.0f, z};
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(cmd, 6, 1, 0, 0);
    };
    // At z = 0.125:
    //   FORMAT (D32F):       r = 2^(exp(0.125)-23) = 2^(-3-23) = 2^-26 -> +100000*2^-26 ≈ +0.001490116 -> 0.1264901
    //   FORCE_UNORM (D24):   r = 2^-24                                 -> +100000*2^-24 ≈ +0.005960464 -> 0.1309605
    //   FLOAT:               r = 1.0                                   -> +0.05                        -> 0.1750000
    draw_strip(-1.0f, -0.34f, 0.125f, 100000.0f, VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT);
    draw_strip(-0.34f, 0.34f, 0.125f, 100000.0f, VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT);
    if (c.has_dbias_float) {
        draw_strip( 0.34f, 1.0f,  0.125f, 0.05f, VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT);
    }

    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<float> dbuf(W * H);
    readback_img(c, depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, dbuf.data(), dbuf.size() * sizeof(float));

    float d_fmt = dbuf[32 * W + 10];
    float d_unorm = dbuf[32 * W + 32];
    float d_flt = dbuf[32 * W + 54];
    printf("  depth_bias samples @z=0.125: FORMAT=%.7f FORCE_UNORM=%.7f FLOAT(%s)=%.7f\n",
           d_fmt, d_unorm, c.has_dbias_float ? "on" : "n/a", d_flt);
    bool ok = (std::fabs(d_fmt - (0.125f + 100000.0f * ldexpf(1.0f, -26))) < 1e-4f) &&
              (std::fabs(d_unorm - (0.125f + 100000.0f * ldexpf(1.0f, -24))) < 1e-4f);
    if (c.has_dbias_float) ok = ok && (std::fabs(d_flt - 0.175f) < 1e-5f);
    // Compare left + middle strips (x < 40) against GT (right strip only active when floatRepresentation=1)
    std::vector<float> cmp_buf;
    cmp_buf.reserve(H * 40);
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < 40; ++x) cmp_buf.push_back(dbuf[y * W + x]);
    ok = gt_compare_f32("A1_02_depth_bias_control", cmp_buf.data(), cmp_buf.size(), 1e-5f) && ok;
    record_test("A1_02_depth_bias_control", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, depth);
}

// ============================================================================
// A1_03: VK_EXT_color_write_enable
// ============================================================================
static void test_a1_03_color_write_enable(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj rt0 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj rt1 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj dep = make_img(c, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 2, VK_FORMAT_R8G8B8A8_UNORM, true, VK_FORMAT_D32_SFLOAT);
    VkFramebuffer fb = make_fb(c, rp, {rt0.view, rt1.view, dep.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 rect; float zval; } pc;
void main() {
    vec2 p[6] = vec2[6](vec2(pc.rect.x,pc.rect.y), vec2(pc.rect.z,pc.rect.y), vec2(pc.rect.x,pc.rect.w),
                        vec2(pc.rect.z,pc.rect.y), vec2(pc.rect.z,pc.rect.w), vec2(pc.rect.x,pc.rect.w));
    gl_Position = vec4(p[gl_VertexIndex], pc.zval, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    o0 = vec4(0.0, 1.0, 0.0, 1.0); // green
    o1 = vec4(1.0, 1.0, 0.0, 1.0); // yellow
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 20};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
        VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS};
    VkPipelineColorBlendAttachmentState cbas[2]{}; cbas[0].colorWriteMask = 0xF; cbas[1].colorWriteMask = 0xF;

    // Pipe 1: static ColorWriteEnable {TRUE, FALSE}
    VkBool32 st_en[2] = {VK_TRUE, VK_FALSE};
    VkPipelineColorWriteCreateInfoEXT cw_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT, nullptr, 2, st_en};
    VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, &cw_st, 0, VK_FALSE, VK_LOGIC_OP_COPY, 2, cbas};
    VkGraphicsPipelineCreateInfo pci1{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb_st, nullptr, pl, rp, 0};
    VkPipeline p_static = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci1, nullptr, &p_static));

    // Pipe 2: dynamic VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT
    VkPipelineColorBlendStateCreateInfo cb_dyn{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 2, cbas};
    VkDynamicState dyn_s = VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT;
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn_s};
    VkGraphicsPipelineCreateInfo pci2{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb_dyn, &dyni, pl, rp, 0};
    VkPipeline p_dyn = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci2, nullptr, &p_dyn));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cvs[3]{};
    cvs[0].color = {{1.0f, 0.0f, 0.0f, 1.0f}}; // RT0 clear red
    cvs[1].color = {{0.0f, 0.0f, 1.0f, 1.0f}}; // RT1 clear blue
    cvs[2].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 3, cvs};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    struct PC { float x0, y0, x1, y1, z; };
    // Left half: static {TRUE, FALSE} @ z=0.5
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_static);
    PC pc1{-1.0f, -1.0f, 0.0f, 1.0f, 0.5f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Top-right: dynamic {FALSE, TRUE} @ z=0.25
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dyn);
    VkBool32 en_tr[2] = {VK_FALSE, VK_TRUE};
    c.pfnCmdSetColorWriteEnableEXT(cmd, 2, en_tr);
    PC pc2{0.0f, -1.0f, 1.0f, 0.0f, 0.25f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2), &pc2);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Bottom-right: dynamic {FALSE, FALSE} @ z=0.1 -> colors untouched, depth STILL 0.1!
    VkBool32 en_br[2] = {VK_FALSE, VK_FALSE};
    c.pfnCmdSetColorWriteEnableEXT(cmd, 2, en_br);
    PC pc3{0.0f, 0.0f, 1.0f, 1.0f, 0.1f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc3), &pc3);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> b0(W * H * 4), b1(W * H * 4);
    std::vector<float> bd(W * H);
    readback_img(c, rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, b0.data(), b0.size());
    readback_img(c, rt1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, b1.data(), b1.size());
    readback_img(c, dep, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, bd.data(), bd.size() * sizeof(float));

    auto px_eq = [&](const std::vector<uint8_t>& b, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t bl) {
        const uint8_t* p = &b[(y * W + x) * 4];
        return p[0] == r && p[1] == g && p[2] == bl;
    };
    bool ok = px_eq(b0, 16, 32, 0, 255, 0) && px_eq(b1, 16, 32, 0, 0, 255) && std::fabs(bd[32*W+16] - 0.5f) < 1e-5f &&
              px_eq(b0, 48, 16, 255, 0, 0) && px_eq(b1, 48, 16, 255, 255, 0) && std::fabs(bd[16*W+48] - 0.25f) < 1e-5f &&
              px_eq(b0, 48, 48, 255, 0, 0) && px_eq(b1, 48, 48, 0, 0, 255) && std::fabs(bd[48*W+48] - 0.1f) < 1e-5f;
    ok = gt_compare_u8("A1_03_cwe_rt0", b0.data(), b0.size(), 0) && ok;
    ok = gt_compare_u8("A1_03_cwe_rt1", b1.data(), b1.size(), 0) && ok;
    ok = gt_compare_f32("A1_03_cwe_depth", bd.data(), bd.size(), 1e-6f) && ok;
    record_test("A1_03_color_write_enable", ok);

    vkDestroyPipeline(c.dev, p_static, nullptr); vkDestroyPipeline(c.dev, p_dyn, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, rt0); destroy_img(c, rt1); destroy_img(c, dep);
}

// ============================================================================
// A1_04: VK_EXT_multi_draw
// ============================================================================
static void test_a1_04_multi_draw(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj color = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {color.view}, W, H);

    struct Vtx { float x, y, r, g, b; };
    std::vector<Vtx> verts;
    auto push_quad = [&](float x0, float y0, float x1, float y1, float r, float g, float b) {
        verts.push_back({x0, y0, r, g, b});
        verts.push_back({x1, y0, r, g, b});
        verts.push_back({x0, y1, r, g, b});
        verts.push_back({x1, y0, r, g, b});
        verts.push_back({x1, y1, r, g, b});
        verts.push_back({x0, y1, r, g, b});
    };
    // 4 non-indexed quads in top half (each 6 verts)
    push_quad(-0.95f, -0.95f, -0.55f, -0.1f, 1.0f, 0.2f, 0.2f);
    push_quad(-0.45f, -0.95f, -0.05f, -0.1f, 0.2f, 1.0f, 0.2f);
    push_quad( 0.05f, -0.95f,  0.45f, -0.1f, 0.2f, 0.2f, 1.0f);
    push_quad( 0.55f, -0.95f,  0.95f, -0.1f, 1.0f, 1.0f, 0.2f);
    // 3 indexed quads in bottom half (each 4 verts starting at base 24, 28, 32)
    auto push_4v = [&](float x0, float y0, float x1, float y1, float r, float g, float b) {
        verts.push_back({x0, y0, r, g, b});
        verts.push_back({x1, y0, r, g, b});
        verts.push_back({x1, y1, r, g, b});
        verts.push_back({x0, y1, r, g, b});
    };
    push_4v(-0.95f, 0.1f, -0.38f, 0.95f, 1.0f, 0.0f, 1.0f);
    push_4v(-0.28f, 0.1f,  0.28f, 0.95f, 0.0f, 1.0f, 1.0f);
    push_4v( 0.38f, 0.1f,  0.95f, 0.95f, 1.0f, 0.5f, 0.0f);
    uint32_t indices[6] = {0, 1, 2, 0, 2, 3};

    BufObj vb = make_buf(c, verts.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts.data());
    BufObj ib = make_buf(c, sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices);

    const char* vs_src = R"(#version 460
layout(location = 0) in vec2 pos;
layout(location = 1) in vec3 col;
layout(location = 0) out vec3 v_col;
void main() {
    gl_Position = vec4(pos, 0.5, 1.0);
    // Encode gl_DrawID slightly into blue/green to prove gl_DrawID works cleanly
    v_col = col * (0.6 + 0.1 * float(gl_DrawID));
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) in vec3 v_col;
layout(location = 0) out vec4 o;
void main() { o = vec4(clamp(v_col, 0.0, 1.0), 1.0); }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkVertexInputBindingDescription vbd{0, sizeof(Vtx), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vad[2] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 8}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vbd, 2, vad};
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    struct PaddedMulti { VkMultiDrawInfoEXT info; uint32_t pad[3]; };
    PaddedMulti mdraws[4] = {
        {{0, 6}, {1,2,3}}, {{6, 6}, {4,5,6}}, {{12, 6}, {7,8,9}}, {{18, 6}, {10,11,12}}
    };
    struct PaddedMultiIdx { VkMultiDrawIndexedInfoEXT info; uint32_t pad[3]; };
    PaddedMultiIdx midraws[2] = {
        {{0, 6, 24}, {1,2,3}}, {{0, 6, 28}, {4,5,6}}
    };
    PaddedMultiIdx midraw_ovr[1] = {{{0, 6, 0}, {7,8,9}}};
    int32_t ovr_voff = 32;

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb.buf, &off);
    vkCmdBindIndexBuffer(cmd, ib.buf, 0, VK_INDEX_TYPE_UINT32);
    c.pfnCmdDrawMultiEXT(cmd, 4, &mdraws[0].info, 1, 0, sizeof(PaddedMulti));
    c.pfnCmdDrawMultiIndexedEXT(cmd, 2, &midraws[0].info, 1, 0, sizeof(PaddedMultiIdx), nullptr);
    c.pfnCmdDrawMultiIndexedEXT(cmd, 1, &midraw_ovr[0].info, 1, 0, sizeof(PaddedMultiIdx), &ovr_voff);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    // Check all 7 boxes are non-black!
    auto nonblk = [&](uint32_t x, uint32_t y) {
        const uint8_t* p = &pix[(y * W + x) * 4];
        return (p[0] + p[1] + p[2]) > 50;
    };
    bool ok = nonblk(8, 16) && nonblk(24, 16) && nonblk(40, 16) && nonblk(56, 16) &&
              nonblk(10, 48) && nonblk(32, 48) && nonblk(54, 48);
    ok = gt_compare_u8("A1_04_multi_draw", pix.data(), pix.size(), 1) && ok;
    record_test("A1_04_multi_draw", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_buf(c, vb); destroy_buf(c, ib); destroy_img(c, color);
}

// ============================================================================
// A1_05: VK_EXT_discard_rectangles (v2: static, dynamic, INCLUSIVE/EXCLUSIVE, depth-only)
// ============================================================================
static void test_a1_05_discard_rectangles(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj dep = make_img(c, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, true, VK_FORMAT_D32_SFLOAT);
    VkFramebuffer fb = make_fb(c, rp, {col.view, dep.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 color; float zval; } pc;
void main() {
    vec2 p[6] = vec2[6](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,-1), vec2(1,1), vec2(-1,1));
    gl_Position = vec4(p[gl_VertexIndex], pc.zval, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 color; float zval; } pc;
layout(location = 0) out vec4 o;
void main() { o = pc.color; }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 20};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
        VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};

    // Pipe 1: Static EXCLUSIVE 2 rects
    VkRect2D st_rects[2] = {{{8, 8}, {16, 16}}, {{40, 8}, {16, 16}}};
    VkPipelineDiscardRectangleStateCreateInfoEXT dr_st{
        VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT, nullptr, 0,
        VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT, 2, st_rects};
    VkGraphicsPipelineCreateInfo pci1{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &dr_st, 0, 2, stages,
        &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb, nullptr, pl, rp, 0};
    VkPipeline p_st = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci1, nullptr, &p_st));

    // Pipe 2: Dynamic discard rects + mode + enable
    VkPipelineDiscardRectangleStateCreateInfoEXT dr_dyn{
        VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT, nullptr, 0,
        VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT, 1, nullptr};
    VkDynamicState dyns[3] = {
        VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT,
        VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT,
        VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT
    };
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 3, dyns};
    VkGraphicsPipelineCreateInfo pci2{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &dr_dyn, 0, 2, stages,
        &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb, &dyni, pl, rp, 0};
    VkPipeline p_dyn = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci2, nullptr, &p_dyn));

    // Pipe 3: Null-FS depth-only with static EXCLUSIVE rect [24..40, 24..40]
    VkRect2D d_rect{{24, 24}, {16, 16}};
    VkPipelineDiscardRectangleStateCreateInfoEXT dr_dep{
        VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT, nullptr, 0,
        VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT, 1, &d_rect};
    VkGraphicsPipelineCreateInfo pci3{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &dr_dep, 0, 1, stages,
        &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb, nullptr, pl, rp, 0};
    VkPipeline p_deponly = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci3, nullptr, &p_deponly));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cvs[2]{};
    cvs[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    cvs[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 2, cvs};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    struct PC { float r, g, b, a, z; };
    // Pass 1: Static EXCLUSIVE -> cuts two 16x16 holes in red @ z=0.5
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_st);
    PC pc1{1.0f, 0.0f, 0.0f, 1.0f, 0.5f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Pass 2: Dynamic INCLUSIVE rect [16..48, 36..56] -> paints green @ z=0.25 ONLY inside rect
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dyn);
    VkRect2D inc_r{{16, 36}, {32, 20}};
    c.pfnCmdSetDiscardRectangleEnableEXT(cmd, VK_TRUE);
    c.pfnCmdSetDiscardRectangleModeEXT(cmd, VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT);
    c.pfnCmdSetDiscardRectangleEXT(cmd, 0, 1, &inc_r);
    PC pc2{0.0f, 1.0f, 0.0f, 1.0f, 0.25f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc2), &pc2);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Pass 3: Dynamic Enable=FALSE -> fills entire screen with blue ONLY where z=0.4 < existing depth (so fills the two static holes where z==1.0, leaves red z=0.5 covered, leaves green z=0.25 untouched!)
    c.pfnCmdSetDiscardRectangleEnableEXT(cmd, VK_FALSE);
    PC pc3{0.0f, 0.0f, 1.0f, 1.0f, 0.4f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc3), &pc3);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Pass 4: Depth-only (null FS) EXCLUSIVE [24..40, 24..40] @ z=0.1 -> depth becomes 0.1 OUTSIDE [24..40, 24..40], untouched INSIDE!
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_deponly);
    PC pc4{0,0,0,0, 0.1f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc4), &pc4);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> bc(W * H * 4);
    std::vector<float> bd(W * H);
    readback_img(c, col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, bc.data(), bc.size());
    readback_img(c, dep, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, bd.data(), bd.size() * sizeof(float));

    // Check inside static hole (16, 16): pass 1 discarded -> z remained 1.0 -> pass 3 drew blue -> pass 4 drew z=0.1
    // Check inside green+deponly hole (32, 38): pass 2 drew green @ z=0.25 -> pass 3 failed depth (0.4 > 0.25) -> pass 4 discarded [24..40,24..40] -> z stays 0.25!
    // Check inside deponly hole outside green (32, 30): pass 1 red @ 0.5 -> pass 3 blue @ 0.4 -> pass 4 discarded -> z stays 0.4!
    const uint8_t* p_green = &bc[(38 * W + 32) * 4];
    const uint8_t* p_blue  = &bc[(16 * W + 16) * 4];
    bool ok = (p_green[1] == 255 && p_green[0] == 0) && (p_blue[2] == 255 && p_blue[0] == 0) &&
              std::fabs(bd[38 * W + 32] - 0.25f) < 1e-5f &&
              std::fabs(bd[30 * W + 32] - 0.40f) < 1e-5f &&
              std::fabs(bd[16 * W + 16] - 0.10f) < 1e-5f;
    if (!ok) {
        printf("  [ERR] drect: g=(%u,%u,%u) b=(%u,%u,%u) z_g=%.3f z_h=%.3f z_o=%.3f\n",
               p_green[0], p_green[1], p_green[2], p_blue[0], p_blue[1], p_blue[2],
               bd[38*W+32], bd[30*W+32], bd[16*W+16]);
    }
    ok = gt_compare_u8("A1_05_drect_color", bc.data(), bc.size(), 0) && ok;
    ok = gt_compare_f32("A1_05_drect_depth", bd.data(), bd.size(), 1e-6f) && ok;
    record_test("A1_05_discard_rectangles", ok);

    vkDestroyPipeline(c.dev, p_st, nullptr); vkDestroyPipeline(c.dev, p_dyn, nullptr); vkDestroyPipeline(c.dev, p_deponly, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, col); destroy_img(c, dep);
}

// ============================================================================
// A1_06: core alphaToOne (4x MSAA)
// ============================================================================
static void test_a1_06_alpha_to_one(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj msaa = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, VK_SAMPLE_COUNT_4_BIT);
    ImgObj res  = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, VK_SAMPLE_COUNT_1_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_4_BIT, true);
    VkFramebuffer fb = make_fb(c, rp, {msaa.view, res.view}, W, H);

    const char* vs_src = R"(#version 450
void main() {
    vec2 p[3] = vec2[3](vec2(-0.8,-0.8), vec2(0.8,-0.8), vec2(0.0,0.8));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(0.8, 0.4, 0.2, 0.0); } // alpha=0 -> alphaToOne MUST force it to 1.0 BEFORE SRC_ALPHA blend!
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0,
        VK_SAMPLE_COUNT_4_BIT, VK_FALSE, 0.0f, nullptr, VK_FALSE, VK_TRUE /* alphaToOneEnable */};
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0.2f, 0.2f, 0.2f, 0.0f}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    const uint8_t* p = &pix[(32 * W + 32) * 4];
    bool ok = (std::abs((int)p[0] - 204) <= 2 && std::abs((int)p[1] - 102) <= 2 &&
               std::abs((int)p[2] - 51) <= 2 && p[3] == 255);
    if (!ok) printf("  [ERR] alphaToOne center=(%u,%u,%u,%u)\n", p[0], p[1], p[2], p[3]);
    ok = gt_compare_u8("A1_06_alpha_to_one", pix.data(), pix.size(), 1) && ok;
    record_test("A1_06_alpha_to_one", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, msaa); destroy_img(c, res);
}

// ============================================================================
// A1_07: core variableMultisampleRate (attachmentless 4x MSAA sampleShading)
// ============================================================================
static void test_a1_07_variable_multisample(VkCtx& c) {
    const uint32_t W = 16, H = 16;
    // Attachmentless render pass
    VkRenderPass rp = make_rp_color_depth(c, 0, VK_FORMAT_UNDEFINED, false);
    VkFramebuffer fb = make_fb(c, rp, {}, W, H);
    BufObj ssbo = make_buf(c, W * H * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds_set = VK_NULL_HANDLE;
    VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds_set));
    VkDescriptorBufferInfo dbi{ssbo.buf, 0, W * H * sizeof(uint32_t)};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi, nullptr};
    vkUpdateDescriptorSets(c.dev, 1, &wds, 0, nullptr);

    const char* vs_src = R"(#version 450
void main() {
    vec2 p[6] = vec2[6](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,-1), vec2(1,1), vec2(-1,1));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(set = 0, binding = 0) buffer Out { uint mask[]; } out_b;
void main() {
    uvec2 xy = uvec2(gl_FragCoord.xy);
    if (xy.x < 16u && xy.y < 16u) {
        atomicOr(out_b.mask[xy.y * 16u + xy.x], 1u << uint(gl_SampleID));
    }
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0,
        VK_SAMPLE_COUNT_4_BIT, VK_TRUE, 1.0f};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer cmd = begin_one_time(c);
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 0, nullptr};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds_set, 0, nullptr);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    const uint32_t* masks = reinterpret_cast<const uint32_t*>(ssbo.ptr);
    uint32_t bad = 0;
    for (uint32_t i = 0; i < W * H; ++i) if (masks[i] != 0xFu) bad++;
    bool ok = (bad == 0);
    if (!ok) printf("  [ERR] variableMultisampleRate: %u/%u pixels != 0xF (px0=0x%x)\n", bad, W * H, masks[0]);
    ok = gt_compare_u32("A1_07_variable_msaa", masks, W * H) && ok;
    record_test("A1_07_variable_multisample", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_buf(c, ssbo);
}

// ============================================================================
// A1_08: pipelineStatisticsQuery + inheritedQueries + VK_EXT_primitives_generated_query
// ============================================================================
static void test_a1_08_queries(VkCtx& c) {
    const uint32_t W = 32, H = 32;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {col.view}, W, H);

    const char* vs_src = R"(#version 450
void main() {
    // 2 triangles covering exact center 16x16 pixels ([-0.5, 0.5]^2 in 32x32)
    vec2 p[6] = vec2[6](vec2(-0.5,-0.5), vec2(0.5,-0.5), vec2(-0.5,0.5),
                        vec2( 0.5,-0.5), vec2(0.5, 0.5), vec2(-0.5,0.5));
    gl_Position = vec4(p[gl_VertexIndex % 6], 0.5, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(0.3, 0.6, 0.9, 1.0); }
)";
    const char* cs_src = R"(#version 450
layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;
void main() { }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkShaderModule cm = make_mod(c.dev, cs_src, "comp");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline gpipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &gpipe));

    // Rasterizer-discard pipeline for PRIMITIVES_GENERATED_EXT test
    VkPipelineRasterizationStateCreateInfo rs_disc = rs;
    rs_disc.rasterizerDiscardEnable = VK_TRUE;
    VkGraphicsPipelineCreateInfo pci_d = pci; pci_d.pRasterizationState = &rs_disc;
    VkPipeline gpipe_disc = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci_d, nullptr, &gpipe_disc));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cm, "main", nullptr}, pl};
    VkPipeline cpipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &cpipe));

    VkQueryPipelineStatisticFlags pflags =
        VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
        VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
        VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
        VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
        VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
        VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
        VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
    VkQueryPoolCreateInfo qpci_ps{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_PIPELINE_STATISTICS, 3, pflags};
    VkQueryPool qp_ps = VK_NULL_HANDLE;
    VK_CHK(vkCreateQueryPool(c.dev, &qpci_ps, nullptr, &qp_ps));

    VkQueryPoolCreateInfo qpci_pg{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT, 2, 0};
    VkQueryPool qp_pg = VK_NULL_HANDLE;
    VK_CHK(vkCreateQueryPool(c.dev, &qpci_pg, nullptr, &qp_pg));

    VkQueryPoolCreateInfo qpci_occ{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_OCCLUSION, 1, 0};
    VkQueryPool qp_occ = VK_NULL_HANDLE;
    VK_CHK(vkCreateQueryPool(c.dev, &qpci_occ, nullptr, &qp_occ));

    // Secondary CB for inheritedQueries test
    VkCommandBufferAllocateInfo sai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, c.cp, VK_COMMAND_BUFFER_LEVEL_SECONDARY, 1};
    VkCommandBuffer sec = VK_NULL_HANDLE;
    VK_CHK(vkAllocateCommandBuffers(c.dev, &sai, &sec));
    VkCommandBufferInheritanceInfo inh{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, nullptr, rp, 0, fb, VK_TRUE, VK_QUERY_CONTROL_PRECISE_BIT, pflags};
    VkCommandBufferBeginInfo sbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT, &inh};
    VK_CHK(vkBeginCommandBuffer(sec, &sbi));
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);
    vkCmdDraw(sec, 6, 1, 0, 0);
    VK_CHK(vkEndCommandBuffer(sec));

    BufObj copy_buf = make_buf(c, 512, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    VkCommandBuffer cmd = begin_one_time(c);
    vkCmdResetQueryPool(cmd, qp_ps, 0, 3);
    vkCmdResetQueryPool(cmd, qp_pg, 0, 2);
    vkCmdResetQueryPool(cmd, qp_occ, 0, 1);

    // Query 1 (compute): 8*4*1 * 3*5*2 = 960 invocations
    vkCmdBeginQuery(cmd, qp_ps, 1, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cpipe);
    vkCmdDispatch(cmd, 3, 5, 2);
    vkCmdEndQuery(cmd, qp_ps, 1);

    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    // Query 0 (direct draw 6 verts = 2 tris = 256 pixels) + PRIMITIVES_GENERATED_EXT[0]
    vkCmdBeginQuery(cmd, qp_ps, 0, 0);
    c.pfnCmdBeginQueryIndexedEXT(cmd, qp_pg, 0, 0, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    c.pfnCmdEndQueryIndexedEXT(cmd, qp_pg, 0, 0);
    vkCmdEndQuery(cmd, qp_ps, 0);

    // PRIMITIVES_GENERATED_EXT[1] with rasterizerDiscardEnable = VK_TRUE (15 verts = 5 tris)
    c.pfnCmdBeginQueryIndexedEXT(cmd, qp_pg, 1, 0, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe_disc);
    vkCmdDraw(cmd, 15, 1, 0, 0);
    c.pfnCmdEndQueryIndexedEXT(cmd, qp_pg, 1, 0);

    vkCmdEndRenderPass(cmd);

    // Second render pass with secondary CB inheriting active pstats[2] + occlusion[0]
    vkCmdBeginQuery(cmd, qp_ps, 2, 0);
    vkCmdBeginQuery(cmd, qp_occ, 0, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    vkCmdExecuteCommands(cmd, 1, &sec);
    vkCmdEndRenderPass(cmd);
    vkCmdEndQuery(cmd, qp_occ, 0);
    vkCmdEndQuery(cmd, qp_ps, 2);

    // Copy qp_ps[0..2] (7 counters + availability = 8 uint64s = 64B per query) + qp_pg[0..1] (32-bit + avail = 8B each)
    vkCmdCopyQueryPoolResults(cmd, qp_ps, 0, 3, copy_buf.buf, 0, 64, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_WAIT_BIT);
    vkCmdCopyQueryPoolResults(cmd, qp_pg, 0, 2, copy_buf.buf, 256, 8, VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_WAIT_BIT);

    end_and_wait(c, cmd);

    uint64_t ps_host[3][7]{};
    VK_CHK(vkGetQueryPoolResults(c.dev, qp_ps, 0, 3, sizeof(ps_host), ps_host, sizeof(ps_host[0]), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    uint64_t pg_host[2]{};
    VK_CHK(vkGetQueryPoolResults(c.dev, qp_pg, 0, 2, sizeof(pg_host), pg_host, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    uint64_t occ_host = 0;
    VK_CHK(vkGetQueryPoolResults(c.dev, qp_occ, 0, 1, sizeof(occ_host), &occ_host, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));

    const uint64_t* cp_ps = reinterpret_cast<const uint64_t*>(copy_buf.ptr);
    const uint32_t* cp_pg = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(copy_buf.ptr) + 256);

    printf("  pstats[0] (gfx): IA_V=%llu IA_P=%llu VS=%llu CLIP_I=%llu CLIP_P=%llu FS=%llu CS=%llu (avail=%llu)\n",
           (unsigned long long)ps_host[0][0], (unsigned long long)ps_host[0][1], (unsigned long long)ps_host[0][2],
           (unsigned long long)ps_host[0][3], (unsigned long long)ps_host[0][4], (unsigned long long)ps_host[0][5],
           (unsigned long long)ps_host[0][6], (unsigned long long)cp_ps[7]);
    printf("  pstats[1] (cs) : CS=%llu (copy=%llu avail=%llu)\n",
           (unsigned long long)ps_host[1][6], (unsigned long long)cp_ps[8 + 6], (unsigned long long)cp_ps[8 + 7]);
    printf("  pstats[2] (inh): IA_V=%llu IA_P=%llu FS=%llu | occ=%llu | pgen=(%llu, %llu) copy32=(%u/%u, %u/%u)\n",
           (unsigned long long)ps_host[2][0], (unsigned long long)ps_host[2][1], (unsigned long long)ps_host[2][5],
           (unsigned long long)occ_host, (unsigned long long)pg_host[0], (unsigned long long)pg_host[1],
           cp_pg[0], cp_pg[1], cp_pg[2], cp_pg[3]);

    bool ok = (ps_host[0][0] == 6 && ps_host[0][1] == 2 && ps_host[0][2] >= 6 &&
               ps_host[0][3] == 2 && ps_host[0][4] == 2 && ps_host[0][5] >= 256 && ps_host[0][6] == 0) &&
              (ps_host[1][6] == 960 && cp_ps[8 + 6] == 960 && cp_ps[8 + 7] == 1 && cp_ps[7] == 1) &&
              (ps_host[2][0] == 6 && ps_host[2][1] == 2 && ps_host[2][5] >= 256 && occ_host == 256) &&
              (pg_host[0] == 2 && pg_host[1] == 5) &&
              (cp_pg[0] == 2 && cp_pg[1] == 1 && cp_pg[2] == 5 && cp_pg[3] == 1);
    // Verify copy matches host for all 7 counters of q0 & q2
    for (int k = 0; k < 7; ++k) {
        if (cp_ps[k] != ps_host[0][k] || cp_ps[16 + k] != ps_host[2][k]) ok = false;
    }
    // Store deterministic query summary (excluding HW-dependent quad helper overcount on FS inv) for GT compare
    uint32_t qsum[10] = {
        (uint32_t)ps_host[0][0], (uint32_t)ps_host[0][1], (uint32_t)ps_host[0][3], (uint32_t)ps_host[0][4],
        (uint32_t)ps_host[1][6], (uint32_t)ps_host[2][0], (uint32_t)ps_host[2][1], (uint32_t)occ_host,
        (uint32_t)pg_host[0], (uint32_t)pg_host[1]
    };
    ok = gt_compare_u32("A1_08_queries", qsum, 10) && ok;
    record_test("A1_08_queries_pstats_pgen", ok);

    vkFreeCommandBuffers(c.dev, c.cp, 1, &sec);
    vkDestroyQueryPool(c.dev, qp_ps, nullptr); vkDestroyQueryPool(c.dev, qp_pg, nullptr); vkDestroyQueryPool(c.dev, qp_occ, nullptr);
    vkDestroyPipeline(c.dev, gpipe, nullptr); vkDestroyPipeline(c.dev, gpipe_disc, nullptr); vkDestroyPipeline(c.dev, cpipe, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr); vkDestroyShaderModule(c.dev, cm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_buf(c, copy_buf); destroy_img(c, col);
}

// ============================================================================
// A1_09: VK_EXT_nested_command_buffer (3-level nested secondary CBs + reuse)
// ============================================================================
static void test_a1_09_nested_cb(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {col.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 rect; vec4 col; } pc;
void main() {
    vec2 p[6] = vec2[6](vec2(pc.rect.x,pc.rect.y), vec2(pc.rect.z,pc.rect.y), vec2(pc.rect.x,pc.rect.w),
                        vec2(pc.rect.z,pc.rect.y), vec2(pc.rect.z,pc.rect.w), vec2(pc.rect.x,pc.rect.w));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 rect; vec4 col; } pc;
layout(location = 0) out vec4 o;
void main() { o = pc.col; }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkDynamicState dyns[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyns};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, &dyni, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer secs[4]{};
    VkCommandBufferAllocateInfo sai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, c.cp, VK_COMMAND_BUFFER_LEVEL_SECONDARY, 4};
    VK_CHK(vkAllocateCommandBuffers(c.dev, &sai, secs));
    VkCommandBuffer sec3a = secs[0], sec3b = secs[1], sec2 = secs[2], sec1 = secs[3];

    struct PC { float x0, y0, x1, y1, r, g, b, a; };
    VkCommandBufferInheritanceInfo inh{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, nullptr, rp, 0, fb};
    VkCommandBufferBeginInfo sbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
        VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT | VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, &inh};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};

    auto rec_leaf = [&](VkCommandBuffer s, PC pc) {
        VK_CHK(vkBeginCommandBuffer(s, &sbi));
        vkCmdSetViewport(s, 0, 1, &vp0);
        vkCmdSetScissor(s, 0, 1, &sc0);
        vkCmdBindPipeline(s, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdPushConstants(s, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(s, 6, 1, 0, 0);
        VK_CHK(vkEndCommandBuffer(s));
    };
    // Level 3 leaves: TL red, TR green
    rec_leaf(sec3a, {-0.9f, -0.9f, -0.1f, -0.1f, 1, 0, 0, 1});
    rec_leaf(sec3b, { 0.1f, -0.9f,  0.9f, -0.1f, 0, 1, 0, 1});

    // Level 2: executes sec3a & sec3b, then draws BL blue
    VK_CHK(vkBeginCommandBuffer(sec2, &sbi));
    VkCommandBuffer l3[2] = {sec3a, sec3b};
    vkCmdExecuteCommands(sec2, 2, l3);
    vkCmdSetViewport(sec2, 0, 1, &vp0); vkCmdSetScissor(sec2, 0, 1, &sc0);
    vkCmdBindPipeline(sec2, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    PC pc_bl{-0.9f, 0.1f, -0.1f, 0.9f, 0, 0, 1, 1};
    vkCmdPushConstants(sec2, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc_bl), &pc_bl);
    vkCmdDraw(sec2, 6, 1, 0, 0);
    VK_CHK(vkEndCommandBuffer(sec2));

    // Level 1: executes sec2, AND draws BR yellow, AND re-executes sec3a (simultaneous reuse!)
    VK_CHK(vkBeginCommandBuffer(sec1, &sbi));
    vkCmdExecuteCommands(sec1, 1, &sec2);
    vkCmdSetViewport(sec1, 0, 1, &vp0); vkCmdSetScissor(sec1, 0, 1, &sc0);
    vkCmdBindPipeline(sec1, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    PC pc_br{0.1f, 0.1f, 0.9f, 0.9f, 1, 1, 0, 1};
    vkCmdPushConstants(sec1, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc_br), &pc_br);
    vkCmdDraw(sec1, 6, 1, 0, 0);
    vkCmdExecuteCommands(sec1, 1, &sec3a);
    VK_CHK(vkEndCommandBuffer(sec1));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    vkCmdExecuteCommands(cmd, 1, &sec1);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());
    auto eq = [&](uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b) {
        const uint8_t* p = &pix[(y * W + x) * 4];
        return p[0] == r && p[1] == g && p[2] == b;
    };
    bool ok = eq(16, 16, 255, 0, 0) && eq(48, 16, 0, 255, 0) && eq(16, 48, 0, 0, 255) && eq(48, 48, 255, 255, 0);
    ok = gt_compare_u8("A1_09_nested_cb", pix.data(), pix.size(), 0) && ok;
    record_test("A1_09_nested_cb", ok);

    vkFreeCommandBuffers(c.dev, c.cp, 4, secs);
    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, col);
}

// ============================================================================
// A1_10: VK_EXT_vertex_input_dynamic_state
// ============================================================================
static void test_a1_10_vertex_input_dynamic(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {col.view}, W, H);

    // Layout A: 2 separate streams: binding 0 = vec2 pos (per-vertex), binding 1 = R8G8B8A8_UNORM color (per-instance, 2 instances)
    float pos_a[12] = {-0.9f,-0.9f, -0.1f,-0.9f, -0.9f,-0.1f,  -0.1f,-0.9f, -0.1f,-0.1f, -0.9f,-0.1f};
    uint8_t col_a[8] = {255, 64, 32, 255,  32, 220, 255, 255};
    // Layout B: 1 interleaved stream: vec2 pos + vec4 color (stride 24)
    struct VtxB { float x, y, r, g, b, a; };
    VtxB vtx_b[6] = {
        {0.1f,-0.9f, 0.2f,1.0f,0.2f,1.0f}, {0.9f,-0.9f, 0.2f,0.2f,1.0f,1.0f}, {0.1f,0.9f, 1.0f,1.0f,0.2f,1.0f},
        {0.9f,-0.9f, 0.2f,0.2f,1.0f,1.0f}, {0.9f, 0.9f, 1.0f,0.2f,1.0f,1.0f}, {0.1f,0.9f, 1.0f,1.0f,0.2f,1.0f}
    };
    BufObj vb_a0 = make_buf(c, sizeof(pos_a), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, pos_a);
    BufObj vb_a1 = make_buf(c, sizeof(col_a), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, col_a);
    BufObj vb_b  = make_buf(c, sizeof(vtx_b), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vtx_b);

    const char* vs_src = R"(#version 450
layout(location = 0) in vec2 pos;
layout(location = 1) in vec4 col;
layout(location = 0) out vec4 v_col;
void main() {
    vec2 p = pos + vec2(0.0, float(gl_InstanceIndex) * 1.0);
    gl_Position = vec4(p, 0.5, 1.0);
    v_col = col;
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o;
void main() { o = v_col; }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkDynamicState dyn = VK_DYNAMIC_STATE_VERTEX_INPUT_EXT;
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn};
    // NOTE: pVertexInputState = nullptr per VK_EXT_vertex_input_dynamic_state spec!
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages,
        nullptr, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, &dyni, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);

    // Draw 1: Layout A (2 bindings, instanced R8G8B8A8_UNORM)
    VkVertexInputBindingDescription2EXT b_a[2] = {
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, 0, 8, VK_VERTEX_INPUT_RATE_VERTEX, 1},
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, 1, 4, VK_VERTEX_INPUT_RATE_INSTANCE, 1}
    };
    VkVertexInputAttributeDescription2EXT a_a[2] = {
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, 0}
    };
    c.pfnCmdSetVertexInputEXT(cmd, 2, b_a, 2, a_a);
    VkBuffer vbs_a[2] = {vb_a0.buf, vb_a1.buf};
    VkDeviceSize offs_a[2] = {0, 0};
    vkCmdBindVertexBuffers(cmd, 0, 2, vbs_a, offs_a);
    vkCmdDraw(cmd, 6, 2, 0, 0);

    // Draw 2: Layout B (1 interleaved binding, R32G32B32A32_SFLOAT) on SAME pipeline!
    VkVertexInputBindingDescription2EXT b_b[1] = {
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, 0, sizeof(VtxB), VK_VERTEX_INPUT_RATE_VERTEX, 1}
    };
    VkVertexInputAttributeDescription2EXT a_b[2] = {
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 8}
    };
    c.pfnCmdSetVertexInputEXT(cmd, 1, b_b, 2, a_b);
    VkDeviceSize off0 = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb_b.buf, &off0);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    const uint8_t* tl = &pix[(16 * W + 16) * 4];
    const uint8_t* bl = &pix[(48 * W + 16) * 4];
    const uint8_t* rt = &pix[(32 * W + 48) * 4];
    bool ok = (tl[0] == 255 && tl[1] == 64 && tl[2] == 32) &&
              (bl[0] == 32 && bl[1] == 220 && bl[2] == 255) &&
              (rt[0] + rt[1] + rt[2] > 200);
    if (!ok) printf("  [ERR] dyn_vtx: tl=(%u,%u,%u) bl=(%u,%u,%u) rt=(%u,%u,%u)\n",
                    tl[0],tl[1],tl[2], bl[0],bl[1],bl[2], rt[0],rt[1],rt[2]);
    ok = gt_compare_u8("A1_10_vertex_input_dyn", pix.data(), pix.size(), 1) && ok;
    record_test("A1_10_vertex_input_dynamic", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_buf(c, vb_a0); destroy_buf(c, vb_a1); destroy_buf(c, vb_b); destroy_img(c, col);
}

// ============================================================================
// A2_01: VK_EXT_conservative_rasterization
// ============================================================================
static void test_a2_01_conservative_rast(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {col.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { uint mode; } pc;
void main() {
    vec2 p = vec2(0.0);
    if (pc.mode == 0u) {
        // Thin diagonal sliver in left half (width < 0.6 px)
        vec2 tri[3] = vec2[3](vec2(-0.85, -0.80), vec2(-0.835, -0.80), vec2(-0.15, 0.75));
        p = tri[gl_VertexIndex];
    } else if (pc.mode == 1u) {
        // Sub-pixel triangle centered at pixel (48, 16) -> NDC (0.5 + 0.5/32, -0.5 + 0.5/32)
        // Pixel (48,16) spans x=[48,49], y=[16,17]; center=(48.5,16.5). Put tiny tri at (48.1..48.3, 16.1..16.3)
        // missing pixel center (48.5,16.5) so normal rasterizer skips it completely, OVERESTIMATE hits it!
        float x0 = 48.10 / 32.0 - 1.0, x1 = 48.35 / 32.0 - 1.0;
        float y0 = 16.10 / 32.0 - 1.0, y1 = 16.35 / 32.0 - 1.0;
        vec2 tri[3] = vec2[3](vec2(x0, y0), vec2(x1, y0), vec2(x0, y1));
        p = tri[gl_VertexIndex];
    } else {
        // Large triangle in bottom-right for UNDERESTIMATE + gl_FragFullyCoveredNV check
        vec2 tri[3] = vec2[3](vec2(0.10, 0.10), vec2(0.90, 0.10), vec2(0.50, 0.90));
        p = tri[gl_VertexIndex];
    }
    gl_Position = vec4(p, 0.5, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(push_constant) uniform PC { uint mode; } pc;
layout(location = 0) out vec4 o;
void main() {
    if (pc.mode == 0u)      o = vec4(1.0, 0.25, 0.0, 1.0);
    else if (pc.mode == 1u) o = vec4(0.0, 1.0, 0.5, 1.0);
    else                    o = vec4(0.2, 0.6, 1.0, 1.0);
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    auto make_cons_pipe = [&](VkConservativeRasterizationModeEXT mode, float extra) -> VkPipeline {
        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
        VkPipelineRasterizationConservativeStateCreateInfoEXT crci{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT, nullptr, 0, mode, extra};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, &crci, 0,
            VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
        return p;
    };

    VkPipeline p_over_ex = make_cons_pipe(VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT, std::min(0.25f, c.max_cons_extra));
    VkPipeline p_over0   = make_cons_pipe(VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT, 0.0f);
    VkPipeline p_under   = make_cons_pipe(c.has_cons_under ? VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT
                                                           : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT, 0.0f);

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    uint32_t m = 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_over_ex);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &m);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    m = 1u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_over0);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &m);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    m = 2u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_under);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &m);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    // Self-check: thin sliver hit many pixels (>40), subpixel tri hit (48,16), underestimate hit interior (48,44) and missed edge (35,35)
    int sliver_cnt = 0, under_cnt = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const uint8_t* p = &pix[(y * W + x) * 4];
            if (x < 32 && p[0] > 200) sliver_cnt++;
            if (x >= 32 && y >= 32 && p[2] > 200) under_cnt++;
        }
    }
    const uint8_t* subpx = &pix[(16 * W + 48) * 4];
    const uint8_t* u_in  = &pix[(44 * W + 48) * 4];
    const uint8_t* u_edg = &pix[(35 * W + 35) * 4];
    bool ok = (sliver_cnt >= 45) && (subpx[1] == 255) && (under_cnt >= 150) && (u_in[2] == 255) && (u_edg[2] == 0);
    printf("  cons: sliver_px=%d subpx_g=%u under_px=%d u_in_b=%u u_edg_b=%u\n",
           sliver_cnt, subpx[1], under_cnt, u_in[2], u_edg[2]);
    // Note: NVIDIA HW uses a fixed-point diamond/uncertainty snapping pad of 1/256 px on grazing edges; compare exact GT!
    ok = gt_compare_u8("A2_01_conservative_rast", pix.data(), pix.size(), 0) && ok;
    record_test("A2_01_conservative_rast", ok);

    vkDestroyPipeline(c.dev, p_over_ex, nullptr); vkDestroyPipeline(c.dev, p_over0, nullptr); vkDestroyPipeline(c.dev, p_under, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, col);
}

// ============================================================================
// A2_02: VK_EXT_sample_locations (1x static+dynamic, 4x clustered vs split)
// ============================================================================
static void test_a2_02_sample_locations(VkCtx& c) {
    VkMultisamplePropertiesEXT mp1{VK_STRUCTURE_TYPE_MULTISAMPLE_PROPERTIES_EXT};
    VkMultisamplePropertiesEXT mp4{VK_STRUCTURE_TYPE_MULTISAMPLE_PROPERTIES_EXT};
    c.pfnGetPhysicalDeviceMultisamplePropertiesEXT(c.pd, VK_SAMPLE_COUNT_1_BIT, &mp1);
    c.pfnGetPhysicalDeviceMultisamplePropertiesEXT(c.pd, VK_SAMPLE_COUNT_4_BIT, &mp4);
    bool prop_ok = (mp1.maxSampleLocationGridSize.width >= 1 && mp1.maxSampleLocationGridSize.height >= 1 &&
                    mp4.maxSampleLocationGridSize.width >= 1 && mp4.maxSampleLocationGridSize.height >= 1);

    const uint32_t W = 64, H = 64;
    // Subtest A: 1x MSAA with static (0.875,0.25) on top half & dynamic (0.125,0.75) on bottom half
    // Vertical edge at x = 32.5 -> NDC x = (32.5/32.0 - 1.0) = +0.015625
    ImgObj col1 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp1 = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb1 = make_fb(c, rp1, {col1.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { float y0, y1; } pc;
void main() {
    float x0 = 32.5 / 32.0 - 1.0;
    float x1 = 60.0 / 32.0 - 1.0;
    vec2 pts[6] = vec2[6](vec2(x0, pc.y0), vec2(x1, pc.y0), vec2(x0, pc.y1),
                          vec2(x1, pc.y0), vec2(x1, pc.y1), vec2(x0, pc.y1));
    gl_Position = vec4(pts[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fs1_src = R"(#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(gl_SamplePosition.x, gl_SamplePosition.y, 1.0, 1.0); }
)";
    const char* fs4_src = R"(#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(1.0, 1.0, 1.0, 1.0); }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm1 = make_mod(c.dev, fs1_src, "frag");
    VkShaderModule fm4 = make_mod(c.dev, fs4_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 8};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    auto make_sl_pipe = [&](VkRenderPass rp, VkShaderModule fm, VkSampleCountFlagBits samples,
                            bool is_dyn, const VkSampleLocationEXT* locs, uint32_t loc_cnt) -> VkPipeline {
        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
            VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
        VkPipelineSampleLocationsStateCreateInfoEXT slci{VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT, nullptr,
            VK_TRUE, {VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, samples, {1u, 1u}, loc_cnt, locs}};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, &slci, 0, samples};
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkDynamicState dyn_s = VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT;
        VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn_s};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb,
            is_dyn ? &dyni : nullptr, pl, rp, 0};
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
        return p;
    };

    VkSampleLocationEXT loc1_top = {0.875f, 0.25f};
    VkSampleLocationEXT loc1_bot = {0.125f, 0.75f};
    VkPipeline p1_static = make_sl_pipe(rp1, fm1, VK_SAMPLE_COUNT_1_BIT, false, &loc1_top, 1);
    VkPipeline p1_dyn    = make_sl_pipe(rp1, fm1, VK_SAMPLE_COUNT_1_BIT, true,  &loc1_top, 1);

    // Subtest B: 4x MSAA resolve with clustered (all x=0.875) vs split (2 at 0.125, 2 at 0.875)
    ImgObj ms4 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, VK_SAMPLE_COUNT_4_BIT);
    ImgObj res4 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp4 = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT, true);
    VkFramebuffer fb4 = make_fb(c, rp4, {ms4.view, res4.view}, W, H);
    VkSampleLocationEXT loc4_right[4] = {{0.875f,0.125f},{0.875f,0.375f},{0.875f,0.625f},{0.875f,0.875f}};
    VkSampleLocationEXT loc4_split[4] = {{0.125f,0.25f},{0.875f,0.25f},{0.125f,0.75f},{0.875f,0.75f}};
    VkPipeline p4_dyn = make_sl_pipe(rp4, fm4, VK_SAMPLE_COUNT_4_BIT, true, loc4_right, 4);

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi1{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp1, fb1, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi1, VK_SUBPASS_CONTENTS_INLINE);
    float ytop[2] = {-0.9f, -0.05f}, ybot[2] = {0.05f, 0.9f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p1_static);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, ytop);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p1_dyn);
    VkSampleLocationsInfoEXT sli1{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, VK_SAMPLE_COUNT_1_BIT, {1,1}, 1, &loc1_bot};
    c.pfnCmdSetSampleLocationsEXT(cmd, &sli1);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, ybot);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(cmd);

    VkClearValue cv4[2]{}; cv4[0].color = {{0,0,0,1}}; cv4[1].color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi4{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp4, fb4, {{0,0},{W,H}}, 2, cv4};
    vkCmdBeginRenderPass(cmd, &rpbi4, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p4_dyn);
    VkSampleLocationsInfoEXT sli4a{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, VK_SAMPLE_COUNT_4_BIT, {1,1}, 4, loc4_right};
    c.pfnCmdSetSampleLocationsEXT(cmd, &sli4a);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, ytop);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    VkSampleLocationsInfoEXT sli4b{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, VK_SAMPLE_COUNT_4_BIT, {1,1}, 4, loc4_split};
    c.pfnCmdSetSampleLocationsEXT(cmd, &sli4b);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, ybot);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> p1(W * H * 4), p4(W * H * 4);
    readback_img(c, col1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, p1.data(), p1.size());
    readback_img(c, res4, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, p4.data(), p4.size());

    const uint8_t* t32 = &p1[(16 * W + 32) * 4]; // covered (32.875 >= 32.5), samplePos=(0.875,0.25)->(223,64,255)
    const uint8_t* b32 = &p1[(48 * W + 32) * 4]; // NOT covered (32.125 < 32.5) -> (0,0,0)
    const uint8_t* b33 = &p1[(48 * W + 33) * 4]; // covered (33.125 >= 32.5), samplePos=(0.125,0.75)->(32,191,255)
    const uint8_t* m4t = &p4[(16 * W + 32) * 4]; // 4/4 samples -> 255
    const uint8_t* m4b = &p4[(48 * W + 32) * 4]; // 2/4 samples -> 128
    bool ok = prop_ok &&
              (std::abs((int)t32[0] - 223) <= 1 && std::abs((int)t32[1] - 64) <= 1 && t32[2] == 255) &&
              (b32[0] == 0 && b32[1] == 0 && b32[2] == 0) &&
              (std::abs((int)b33[0] - 32) <= 1 && std::abs((int)b33[1] - 191) <= 1 && b33[2] == 255) &&
              (m4t[0] == 255 && std::abs((int)m4b[0] - 128) <= 1);
    printf("  sloc: t32=(%u,%u,%u) b32=(%u,%u,%u) b33=(%u,%u,%u) ms4=(%u,%u)\n",
           t32[0],t32[1],t32[2], b32[0],b32[1],b32[2], b33[0],b33[1],b33[2], m4t[0], m4b[0]);
    ok = gt_compare_u8("A2_02_sample_locs_1x", p1.data(), p1.size(), 1) && ok;
    ok = gt_compare_u8("A2_02_sample_locs_4x", p4.data(), p4.size(), 1) && ok;
    record_test("A2_02_sample_locations", ok);

    vkDestroyPipeline(c.dev, p1_static, nullptr); vkDestroyPipeline(c.dev, p1_dyn, nullptr); vkDestroyPipeline(c.dev, p4_dyn, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm1, nullptr); vkDestroyShaderModule(c.dev, fm4, nullptr);
    vkDestroyFramebuffer(c.dev, fb1, nullptr); vkDestroyRenderPass(c.dev, rp1, nullptr);
    vkDestroyFramebuffer(c.dev, fb4, nullptr); vkDestroyRenderPass(c.dev, rp4, nullptr);
    destroy_img(c, col1); destroy_img(c, ms4); destroy_img(c, res4);
}

// ============================================================================
// A2_03: VK_EXT_fragment_shader_interlock (16 overlapping tris strict ordered RMW)
// ============================================================================
static void test_a2_03_fragment_interlock(VkCtx& c) {
    const uint32_t W = 32, H = 32;
    ImgObj simg = make_img(c, W, H, VK_FORMAT_R32_UINT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 0, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {}, W, H);

    const char* vs_src = R"(#version 450
layout(location = 0) flat out uint v_tri_id;
void main() {
    uint tid = uint(gl_VertexIndex) / 3u;
    uint vid = uint(gl_VertexIndex) % 3u;
    vec2 p[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(p[vid], 0.5, 1.0);
    v_tri_id = tid + 1u;
}
)";
    const char* fs_src = R"(#version 450
#extension GL_ARB_fragment_shader_interlock : require
layout(pixel_interlock_ordered) in;
layout(location = 0) flat in uint v_tri_id;
layout(set = 0, binding = 0, r32ui) uniform coherent uimage2D uImg;
void main() {
    ivec2 xy = ivec2(gl_FragCoord.xy);
    beginInvocationInterlockARB();
    uint v = imageLoad(uImg, xy).r;
    imageStore(uImg, xy, uvec4(v * 3u + v_tri_id, 0u, 0u, 0u));
    endInvocationInterlockARB();
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");

    VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
    VkDescriptorImageInfo dii{VK_NULL_HANDLE, simg.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii};
    vkUpdateDescriptorSets(c.dev, 1, &wds, 0, nullptr);

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));
    VkPipelineShaderStageCreateInfo st[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer cmd = begin_one_time(c);
    VkImageMemoryBarrier b_init{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        simg.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b_init);
    VkClearColorValue zero{}; VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, simg.img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    VkImageMemoryBarrier b_fs{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, simg.img, rng};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b_fs);

    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 0, nullptr};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
    vkCmdDraw(cmd, 16 * 3, 1, 0, 0); // 16 overlapping triangles in a single draw!
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint32_t> vals(W * H, 0u);
    readback_img(c, simg, VK_IMAGE_LAYOUT_GENERAL, vals.data(), vals.size() * 4);

    uint32_t expected = 0u;
    for (uint32_t i = 1u; i <= 16u; ++i) expected = expected * 3u + i;
    uint32_t bad = 0u;
    for (uint32_t v : vals) if (v != expected) bad++;
    printf("  interlock: expected=%u got[0]=%u bad=%u/%u\n", expected, vals[0], bad, W * H);
    bool ok = (bad == 0u);
    ok = gt_compare_u32("A2_03_interlock", vals.data(), vals.size()) && ok;
    record_test("A2_03_fragment_interlock", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, simg);
}

// ============================================================================
// A2_04: VK_EXT_post_depth_coverage (4x MSAA partial depth occlusion -> gl_SampleMaskIn[0])
// ============================================================================
static void test_a2_04_post_depth_coverage(VkCtx& c) {
    const uint32_t W = 32, H = 32;
    ImgObj dep = make_img(c, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_SAMPLE_COUNT_4_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 0, VK_FORMAT_R8G8B8A8_UNORM, true, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT);
    VkFramebuffer fb = make_fb(c, rp, {dep.view}, W, H);
    BufObj out_buf = make_buf(c, W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { float x0, z; } pc;
void main() {
    vec2 p[6] = vec2[6](vec2(pc.x0,-1.0), vec2(1.0,-1.0), vec2(pc.x0,1.0),
                        vec2(1.0,-1.0), vec2(1.0,1.0), vec2(pc.x0,1.0));
    gl_Position = vec4(p[gl_VertexIndex], pc.z, 1.0);
}
)";
    const char* fs_pdc = R"(#version 450
#extension GL_EXT_post_depth_coverage : require
layout(early_fragment_tests, post_depth_coverage) in;
layout(set = 0, binding = 0) buffer OutBuf { uint masks[]; };
void main() {
    ivec2 xy = ivec2(gl_FragCoord.xy);
    if (xy.x >= 0 && xy.x < 32 && xy.y >= 0 && xy.y < 32) {
        atomicOr(masks[xy.y * 32 + xy.x], uint(gl_SampleMaskIn[0]));
    }
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_pdc, "frag");

    VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi{out_buf.buf, 0, out_buf.sz};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi};
    vkUpdateDescriptorSets(c.dev, 1, &wds, 0, nullptr);

    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 8};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    // Use explicit 4x sample locations {(0.25,0.25),(0.75,0.25),(0.25,0.75),(0.75,0.75)} so samples 1 & 3 are strictly > 0.5!
    VkSampleLocationEXT sl4[4] = {{0.25f,0.25f},{0.75f,0.25f},{0.25f,0.75f},{0.75f,0.75f}};
    VkPipelineSampleLocationsStateCreateInfoEXT slci{VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT, nullptr,
        VK_TRUE, {VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, VK_SAMPLE_COUNT_4_BIT, {1,1}, 4, sl4}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, &slci, 0, VK_SAMPLE_COUNT_4_BIT};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};

    // Pass 1: depth-only occluder (with tiny dummy FS so custom sample locations run in Mode 4 too!)
    const char* fs_occ = R"(#version 450
void main() {}
)";
    VkShaderModule fm_occ = make_mod(c.dev, fs_occ, "frag");
    VkPipelineShaderStageCreateInfo st_occ[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm_occ, "main", nullptr}
    };
    VkPipelineDepthStencilStateCreateInfo ds_occ{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0, VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS};
    VkGraphicsPipelineCreateInfo pci_occ{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st_occ, &vi, &ia, nullptr, &vp, &rs, &ms, &ds_occ, &cb, nullptr, pl, rp, 0};
    VkPipeline p_occ = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci_occ, nullptr, &p_occ));

    // Pass 2: post_depth_coverage reader (depthTest=TRUE, depthWrite=FALSE, LESS)
    VkPipelineShaderStageCreateInfo st_pdc[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineDepthStencilStateCreateInfo ds_pdc{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0, VK_TRUE, VK_FALSE, VK_COMPARE_OP_LESS};
    VkGraphicsPipelineCreateInfo pci_pdc{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st_pdc, &vi, &ia, nullptr, &vp, &rs, &ms, &ds_pdc, &cb, nullptr, pl, rp, 0};
    VkPipeline p_pdc = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci_pdc, nullptr, &p_pdc));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    // Occluder edge at x = 16.5 -> NDC x = 16.5/16.0 - 1.0 = +0.03125, z = 0.2
    float pc1[2] = {16.5f / 16.0f - 1.0f, 0.2f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_occ);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc1);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    // Fullscreen quad at z = 0.5 -> column x=16 has ONLY samples 0 (0.25,0.25) and 2 (0.25,0.75) pass -> mask=0x5!
    float pc2[2] = {-1.0f, 0.5f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_pdc);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc2);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    const uint32_t* m = reinterpret_cast<const uint32_t*>(out_buf.ptr);
    uint32_t ml = m[16 * W + 8], me = m[16 * W + 16], mr = m[16 * W + 24];
    printf("  pdc: left=0x%x edge=0x%x right=0x%x (expect 0xf, 0x5, 0x0)\n", ml, me, mr);
    bool ok = (ml == 0xFu && me == 0x5u && mr == 0x0u);
    ok = gt_compare_u32("A2_04_post_depth_cov", m, W * H) && ok;
    record_test("A2_04_post_depth_coverage", ok);

    vkDestroyPipeline(c.dev, p_occ, nullptr); vkDestroyPipeline(c.dev, p_pdc, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr); vkDestroyShaderModule(c.dev, fm_occ, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_buf(c, out_buf); destroy_img(c, dep);
}

// ============================================================================
// A2_05: VK_KHR_fragment_shading_rate (Attachment + Dynamic + Primitive + Fine Depth)
// ============================================================================
static void test_a2_05_fragment_shading_rate(VkCtx& c) {
    uint32_t rcnt = 0;
    VK_CHK(c.pfnGetPhysicalDeviceFragmentShadingRatesKHR(c.pd, &rcnt, nullptr));
    std::vector<VkPhysicalDeviceFragmentShadingRateKHR> rates(rcnt, {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR});
    VK_CHK(c.pfnGetPhysicalDeviceFragmentShadingRatesKHR(c.pd, &rcnt, rates.data()));
    bool has_4x4 = false, has_2x2 = false, has_1x1 = false;
    for (const auto& r : rates) {
        if (r.fragmentSize.width == 4 && r.fragmentSize.height == 4) has_4x4 = true;
        if (r.fragmentSize.width == 2 && r.fragmentSize.height == 2) has_2x2 = true;
        if (r.fragmentSize.width == 1 && r.fragmentSize.height == 1) has_1x1 = true;
    }

    const uint32_t W = 64, H = 64, TW = 16, TH = 16;
    const uint32_t VW = W / TW, VH = H / TH; // 4x4 texels
    ImgObj colA = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj vrsImg = make_img(c, VW, VH, VK_FORMAT_R8_UINT,
        VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    uint8_t vrs_tex[16] = {
        0, 0, 5, 5,   // TL=1x1(0), TR=2x2(5)
        0, 0, 5, 5,
        9, 9, 10, 10, // BL=4x2(9), BR=4x4(10)
        9, 9, 10, 10
    };
    BufObj vrs_stg = make_buf(c, sizeof(vrs_tex), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, vrs_tex);
    BufObj cnt_buf = make_buf(c, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // RenderPass2 with VkFragmentShadingRateAttachmentInfoKHR
    VkAttachmentDescription2 atts[2]{};
    atts[0] = {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, nullptr, 0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
               VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    atts[1] = {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, nullptr, 0, VK_FORMAT_R8_UINT, VK_SAMPLE_COUNT_1_BIT,
               VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
               VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR, VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR};
    VkAttachmentReference2 cref{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT};
    VkAttachmentReference2 vref{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 1, VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR, VK_IMAGE_ASPECT_COLOR_BIT};
    VkFragmentShadingRateAttachmentInfoKHR vrs_ai{VK_STRUCTURE_TYPE_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR, nullptr, &vref, {TW, TH}};
    VkSubpassDescription2 sp{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, &vrs_ai, 0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 0, nullptr, 1, &cref};
    VkRenderPassCreateInfo2 rpci2{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2, nullptr, 0, 2, atts, 1, &sp, 0, nullptr};
    VkRenderPass rpA = VK_NULL_HANDLE;
    VK_CHK(vkCreateRenderPass2(c.dev, &rpci2, nullptr, &rpA));
    VkFramebuffer fbA = make_fb(c, rpA, {colA.view, vrsImg.view}, W, H);

    const char* vsA = R"(#version 450
void main() {
    vec2 p[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fsA = R"(#version 450
#extension GL_EXT_fragment_shading_rate : require
layout(set = 0, binding = 0) buffer CntBuf { uint cnt[4]; };
layout(location = 0) out vec4 o;
void main() {
    uint qx = (gl_FragCoord.x >= 32.0) ? 1u : 0u;
    uint qy = (gl_FragCoord.y >= 32.0) ? 1u : 0u;
    atomicAdd(cnt[qy * 2u + qx], 1u);
    int r = gl_ShadingRateEXT;
    o = vec4(float(r) / 15.0, float((r >> 2) & 3) / 3.0, float(r & 3) / 3.0, 1.0);
}
)";
    // Subtest B: Primitive VRS (4x2) + fine-pixel depth silhouette
    ImgObj colB = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj depB = make_img(c, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    VkRenderPass rpB = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, true);
    VkFramebuffer fbB = make_fb(c, rpB, {colB.view, depB.view}, W, H);

    const char* vsB = R"(#version 450
#extension GL_EXT_fragment_shading_rate : require
void main() {
    vec2 p[3] = vec2[3](vec2(-0.8, -0.8), vec2(0.8, -0.4), vec2(-0.2, 0.85));
    float z[3] = float[3](0.2, 0.6, 0.8);
    gl_Position = vec4(p[gl_VertexIndex], z[gl_VertexIndex], 1.0);
    gl_PrimitiveShadingRateEXT = gl_ShadingRateFlag4HorizontalPixelsEXT | gl_ShadingRateFlag2VerticalPixelsEXT;
}
)";
    const char* fsB = R"(#version 450
#extension GL_EXT_fragment_shading_rate : require
layout(location = 0) out vec4 o;
void main() {
    o = vec4(float(gl_ShadingRateEXT) / 15.0, 0.5, 1.0, 1.0);
}
)";
    VkShaderModule vmA = make_mod(c.dev, vsA, "vert"), fmA = make_mod(c.dev, fsA, "frag");
    VkShaderModule vmB = make_mod(c.dev, vsB, "vert"), fmB = make_mod(c.dev, fsB, "frag");

    VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi{cnt_buf.buf, 0, cnt_buf.sz};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi};
    vkUpdateDescriptorSets(c.dev, 1, &wds, 0, nullptr);

    VkPipelineLayoutCreateInfo plciA{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout plA = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plciA, nullptr, &plA));
    VkPipelineLayoutCreateInfo plciB{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout plB = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plciB, nullptr, &plB));

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkDynamicState dyn_vrs = VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR;
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn_vrs};

    VkPipelineShaderStageCreateInfo stA[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vmA, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fmA, "main", nullptr}
    };
    VkGraphicsPipelineCreateInfo pciA{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stA, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, &dyni, plA, rpA, 0};
    VkPipeline pA = VK_NULL_HANDLE; VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pciA, nullptr, &pA));

    VkPipelineShaderStageCreateInfo stB[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vmB, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fmB, "main", nullptr}
    };
    VkPipelineDepthStencilStateCreateInfo dsB{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0, VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS};
    VkPipelineFragmentShadingRateStateCreateInfoKHR vrs_stB{VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR, nullptr,
        {1,1}, {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR}};
    VkGraphicsPipelineCreateInfo pciB{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &vrs_stB, 0, 2, stB, &vi, &ia, nullptr, &vp, &rs, &ms, &dsB, &cb, nullptr, plB, rpB, 0};
    VkPipeline pB = VK_NULL_HANDLE; VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pciB, nullptr, &pB));

    VkCommandBuffer cmd = begin_one_time(c);
    // Upload VRS attachment
    VkImageMemoryBarrier bv0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        vrsImg.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bv0);
    VkBufferImageCopy bic{}; bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; bic.imageExtent = {VW, VH, 1};
    vkCmdCopyBufferToImage(cmd, vrs_stg.buf, vrsImg.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    VkImageMemoryBarrier bv1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        vrsImg.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR, 0, 0, nullptr, 0, nullptr, 1, &bv1);

    VkClearValue cvA{}; cvA.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbiA{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rpA, fbA, {{0,0},{W,H}}, 1, &cvA};
    vkCmdBeginRenderPass(cmd, &rpbiA, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pA);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plA, 0, 1, &ds, 0, nullptr);
    VkExtent2D fsz{2, 2};
    VkFragmentShadingRateCombinerOpKHR cops[2] = {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR};
    c.pfnCmdSetFragmentShadingRateKHR(cmd, &fsz, cops);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);

    VkClearValue cvB[2]{}; cvB[0].color = {{0,0,0,1}}; cvB[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbiB{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rpB, fbB, {{0,0},{W,H}}, 2, cvB};
    vkCmdBeginRenderPass(cmd, &rpbiB, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pB);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pixA(W * H * 4), pixB(W * H * 4);
    std::vector<float> dep_f(W * H);
    readback_img(c, colA, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pixA.data(), pixA.size());
    readback_img(c, colB, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pixB.data(), pixB.size());
    readback_img(c, depB, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, dep_f.data(), dep_f.size() * 4);
    const uint32_t* cnt = reinterpret_cast<const uint32_t*>(cnt_buf.ptr);
    printf("  vrs: rates=%u (4x4=%d,2x2=%d,1x1=%d) inv_cnt=(%u,%u,%u,%u) expect=(1024,256,128,64)\n",
           rcnt, (int)has_4x4, (int)has_2x2, (int)has_1x1, cnt[0], cnt[1], cnt[2], cnt[3]);
    bool ok = has_4x4 && has_2x2 && has_1x1 &&
              (cnt[0] == 1024 && cnt[1] == 256 && cnt[2] == 128 && cnt[3] == 64);
    ok = gt_compare_u8("A2_05_vrs_att", pixA.data(), pixA.size(), 1) && ok;
    ok = gt_compare_u8("A2_05_vrs_prim", pixB.data(), pixB.size(), 1) && ok;
    ok = gt_compare_f32("A2_05_vrs_depth", dep_f.data(), dep_f.size(), 1e-5f) && ok;
    record_test("A2_05_fragment_shading_rate", ok);

    vkDestroyPipeline(c.dev, pA, nullptr); vkDestroyPipeline(c.dev, pB, nullptr);
    vkDestroyPipelineLayout(c.dev, plA, nullptr); vkDestroyPipelineLayout(c.dev, plB, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, vmA, nullptr); vkDestroyShaderModule(c.dev, fmA, nullptr);
    vkDestroyShaderModule(c.dev, vmB, nullptr); vkDestroyShaderModule(c.dev, fmB, nullptr);
    vkDestroyFramebuffer(c.dev, fbA, nullptr); vkDestroyRenderPass(c.dev, rpA, nullptr);
    vkDestroyFramebuffer(c.dev, fbB, nullptr); vkDestroyRenderPass(c.dev, rpB, nullptr);
    destroy_buf(c, vrs_stg); destroy_buf(c, cnt_buf);
    destroy_img(c, colA); destroy_img(c, vrsImg); destroy_img(c, colB); destroy_img(c, depB);
}

// ============================================================================
// A2_06: VK_EXT_blend_operation_advanced (16 ops + overlap + coherent 2-tri)
// ============================================================================
static void test_a2_06_blend_op_advanced(VkCtx& c) {
    const uint32_t W = 128, H = 32;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {col.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { float x0, x1; } pc;
layout(location = 0) out vec4 v_col;
void main() {
    // 2 quads (12 verts): first covers full height y=[-1,1], second overlaps bottom half y=[0,1] (coherent test!)
    uint q = uint(gl_VertexIndex) / 6u;
    uint v = uint(gl_VertexIndex) % 6u;
    float y0 = (q == 0u) ? -1.0 : 0.0;
    vec2 pts[6] = vec2[6](vec2(pc.x0, y0), vec2(pc.x1, y0), vec2(pc.x0, 1.0),
                          vec2(pc.x1, y0), vec2(pc.x1, 1.0), vec2(pc.x0, 1.0));
    gl_Position = vec4(pts[v], 0.5, 1.0);
    // Premultiplied colors (rgb <= a) for exact spec behavior
    v_col = (q == 0u) ? vec4(0.54, 0.24, 0.12, 0.60) : vec4(0.10, 0.42, 0.24, 0.50);
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o;
void main() { o = v_col; }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 8};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    struct Case { VkBlendOp op; VkBlendOverlapEXT ov; };
    const Case cases[16] = {
        {VK_BLEND_OP_SRC_OVER_EXT,       VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_XOR_EXT,            VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_MULTIPLY_EXT,       VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_SCREEN_EXT,         VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_OVERLAY_EXT,        VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_COLORDODGE_EXT,     VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_COLORBURN_EXT,      VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_HARDLIGHT_EXT,      VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_SOFTLIGHT_EXT,      VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_DIFFERENCE_EXT,     VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_EXCLUSION_EXT,      VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_HSL_HUE_EXT,        VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_HSL_SATURATION_EXT, VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_HSL_COLOR_EXT,      VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_SRC_OVER_EXT,       VK_BLEND_OVERLAP_DISJOINT_EXT},
        {VK_BLEND_OP_SRC_OVER_EXT,       VK_BLEND_OVERLAP_CONJOINT_EXT},
    };
    VkPipeline pipes[16]{};
    for (int i = 0; i < 16; ++i) {
        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
            VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = VK_TRUE;
        cba.colorBlendOp = cases[i].op;
        cba.alphaBlendOp = cases[i].op;
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendAdvancedStateCreateInfoEXT adv{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_ADVANCED_STATE_CREATE_INFO_EXT, nullptr, VK_TRUE, VK_TRUE, cases[i].ov};
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, &adv, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
        VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipes[i]));
    }

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0.21f, 0.42f, 0.56f, 0.70f}}; // premultiplied dst (rgb <= a)
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    for (int i = 0; i < 16; ++i) {
        float xs[2] = {-1.0f + (float)i * (2.0f / 16.0f), -1.0f + (float)(i + 1) * (2.0f / 16.0f)};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipes[i]);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, xs);
        vkCmdDraw(cmd, 12, 1, 0, 0);
    }
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    // Sanity check SRC_OVER (strip 0) vs XOR (strip 1) vs MULTIPLY (strip 2) vs HSL_HUE (strip 11)
    const uint8_t* p_over = &pix[(8 * W + 4) * 4];
    const uint8_t* p_xor  = &pix[(8 * W + 12) * 4];
    const uint8_t* p_mul  = &pix[(8 * W + 20) * 4];
    bool ok = (p_over[3] > 215 && p_xor[3] < 130 && p_mul[0] < p_over[0]);
    printf("  adv_blend: over=(%u,%u,%u,%u) xor=(%u,%u,%u,%u) mul=(%u,%u,%u,%u)\n",
           p_over[0],p_over[1],p_over[2],p_over[3], p_xor[0],p_xor[1],p_xor[2],p_xor[3], p_mul[0],p_mul[1],p_mul[2],p_mul[3]);
    ok = gt_compare_u8("A2_06_adv_blend", pix.data(), pix.size(), 1) && ok;
    record_test("A2_06_blend_op_advanced", ok);

    for (int i = 0; i < 16; ++i) vkDestroyPipeline(c.dev, pipes[i], nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, col);
}

// ============================================================================
// A2_07: VK_KHR_dynamic_rendering_local_read (Location swap + BY_REGION barrier + subpassLoad)
// ============================================================================
static void test_a2_07_dyn_rendering_local_read(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj img0 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj img1 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);

    const char* vs_src = R"(#version 450
void main() {
    vec2 p[6] = vec2[6](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,-1), vec2(1,1), vec2(-1,1));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fs_p1 = R"(#version 450
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    float t = gl_FragCoord.x / 64.0;
    o0 = vec4(1.0, 0.25, t * 0.5, 1.0);   // remapped to img1!
    o1 = vec4(0.0, 0.5, 1.0 - t * 0.5, 1.0); // remapped to img0!
}
)";
    const char* fs_p2 = R"(#version 450
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput in0;
layout(input_attachment_index = 1, set = 0, binding = 1) uniform subpassInput in1;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    vec4 a = subpassLoad(in0); // img0 (sky blue)
    vec4 b = subpassLoad(in1); // img1 (orange)
    o0 = 0.5 * a + 0.5 * b;
    o1 = abs(b - a);
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm1 = make_mod(c.dev, fs_p1, "frag");
    VkShaderModule fm2 = make_mod(c.dev, fs_p2, "frag");

    VkDescriptorSetLayoutBinding bs[2] = {
        {0, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bs};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 2};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE; VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
    VkDescriptorImageInfo dii[2] = {
        {VK_NULL_HANDLE, img0.view, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR},
        {VK_NULL_HANDLE, img1.view, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR}
    };
    VkWriteDescriptorSet wds[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, &dii[0]},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, &dii[1]}
    };
    vkUpdateDescriptorSets(c.dev, 2, wds, 0, nullptr);

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkFormat fmts[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 2, fmts, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba[2]{}; cba[0].colorWriteMask = 0xF; cba[1].colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 2, cba};

    uint32_t loc_swap[2] = {1u, 0u};
    VkRenderingAttachmentLocationInfoKHR p1_loc{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, &prci, 2, loc_swap};
    VkPipelineShaderStageCreateInfo st1[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm1, "main", nullptr}
    };
    VkGraphicsPipelineCreateInfo pci1{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &p1_loc, 0, 2, st1, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, VK_NULL_HANDLE, 0};
    VkPipeline p1 = VK_NULL_HANDLE; VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci1, nullptr, &p1));

    uint32_t loc_id[2] = {0u, 1u};
    VkRenderingInputAttachmentIndexInfoKHR p2_in{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR, &prci, 2, loc_id, nullptr, nullptr};
    VkRenderingAttachmentLocationInfoKHR p2_loc{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, &p2_in, 2, loc_id};
    VkPipelineShaderStageCreateInfo st2[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm2, "main", nullptr}
    };
    VkGraphicsPipelineCreateInfo pci2{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &p2_loc, 0, 2, st2, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, VK_NULL_HANDLE, 0};
    VkPipeline p2 = VK_NULL_HANDLE; VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci2, nullptr, &p2));

    VkCommandBuffer cmd = begin_one_time(c);
    VkImageMemoryBarrier2 b_in[2]{};
    for (int i = 0; i < 2; ++i) {
        b_in[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            (i == 0 ? img0.img : img1.img), {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    }
    VkDependencyInfo dep_in{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 2, b_in};
    vkCmdPipelineBarrier2(cmd, &dep_in);

    VkRenderingAttachmentInfo r_atts[2]{};
    for (int i = 0; i < 2; ++i) {
        r_atts[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, (i == 0 ? img0.view : img1.view),
            VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR, VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0,0,0,1}}}};
    }
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0,0},{W,H}}, 1, 0, 2, r_atts};
    vkCmdBeginRendering(cmd, &ri);

    // Pass 1: swapped attachment locations {1, 0}
    VkRenderingAttachmentLocationInfoKHR dyn_swap{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, nullptr, 2, loc_swap};
    c.pfnCmdSetRenderingAttachmentLocationsKHR(cmd, &dyn_swap);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p1);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Local-read BY_REGION memory barrier inside dynamic rendering!
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT};
    VkDependencyInfo dep_lr{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, VK_DEPENDENCY_BY_REGION_BIT, 1, &mb};
    vkCmdPipelineBarrier2(cmd, &dep_lr);

    // Pass 2: identity locations {0, 1} + input attachment indices {0, 1} + subpassLoad
    VkRenderingAttachmentLocationInfoKHR dyn_id{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, nullptr, 2, loc_id};
    VkRenderingInputAttachmentIndexInfoKHR dyn_in{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR, nullptr, 2, loc_id, nullptr, nullptr};
    c.pfnCmdSetRenderingAttachmentLocationsKHR(cmd, &dyn_id);
    c.pfnCmdSetRenderingInputAttachmentIndicesKHR(cmd, &dyn_in);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p2);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRendering(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> d0(W * H * 4), d1(W * H * 4);
    readback_img(c, img0, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR, d0.data(), d0.size());
    readback_img(c, img1, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR, d1.data(), d1.size());
    // At x=0 (t≈0): a=(0, 0.5, 1.0, 1), b=(1, 0.25, 0, 1) -> o0=(0.5, 0.375, 0.5, 1)≈(128,96,128), o1=(1, 0.25, 1, 0)≈(255,64,255)
    const uint8_t* p0 = &d0[(32 * W + 0) * 4];
    const uint8_t* q1 = &d1[(32 * W + 0) * 4];
    bool ok = (std::abs((int)p0[0] - 128) <= 2 && std::abs((int)p0[1] - 96) <= 2 && std::abs((int)p0[2] - 128) <= 2) &&
              (q1[0] >= 253 && std::abs((int)q1[1] - 64) <= 2 && q1[2] >= 250);
    printf("  local_read: img0=(%u,%u,%u,%u) img1=(%u,%u,%u,%u)\n", p0[0],p0[1],p0[2],p0[3], q1[0],q1[1],q1[2],q1[3]);
    ok = gt_compare_u8("A2_07_local_read_img0", d0.data(), d0.size(), 1) && ok;
    ok = gt_compare_u8("A2_07_local_read_img1", d1.data(), d1.size(), 1) && ok;
    record_test("A2_07_dyn_rendering_local_read", ok);

    vkDestroyPipeline(c.dev, p1, nullptr); vkDestroyPipeline(c.dev, p2, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm1, nullptr); vkDestroyShaderModule(c.dev, fm2, nullptr);
    destroy_img(c, img0); destroy_img(c, img1);
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dump-gt") == 0 && i + 1 < argc) { g_dump_dir = argv[++i]; ensure_dir(g_dump_dir); }
        else if (strcmp(argv[i], "--verify-gt") == 0 && i + 1 < argc) { g_verify_dir = argv[++i]; }
    }

    VkCtx c{};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "test_bucket_a", 1, "smrast", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
    VK_CHK(vkCreateInstance(&ici, nullptr, &c.inst));

    uint32_t pd_cnt = 0;
    VK_CHK(vkEnumeratePhysicalDevices(c.inst, &pd_cnt, nullptr));
    std::vector<VkPhysicalDevice> pds(pd_cnt);
    VK_CHK(vkEnumeratePhysicalDevices(c.inst, &pd_cnt, pds.data()));
    c.pd = pds[0];
    vkGetPhysicalDeviceProperties(c.pd, &c.props);
    printf("=== test_bucket_a on [%s] (API %u.%u.%u) ===\n",
           c.props.deviceName, VK_VERSION_MAJOR(c.props.apiVersion),
           VK_VERSION_MINOR(c.props.apiVersion), VK_VERSION_PATCH(c.props.apiVersion));

    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &qf_cnt, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
    vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &qf_cnt, qfs.data());
    for (uint32_t i = 0; i < qf_cnt; ++i) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            c.qfam = i; break;
        }
    }

    // Check advertised Wave A1 + Wave A2 extensions & properties
    const char* req_exts[] = {
        VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
        VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME,
        VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME,
        VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME,
        VK_EXT_MULTI_DRAW_EXTENSION_NAME,
        VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME,
        VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
        VK_EXT_PRIMITIVES_GENERATED_QUERY_EXTENSION_NAME,
        VK_EXT_NESTED_COMMAND_BUFFER_EXTENSION_NAME,
        VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME,
        VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
        VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME,
        VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME,
        VK_EXT_POST_DEPTH_COVERAGE_EXTENSION_NAME,
        VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME,
        VK_EXT_BLEND_OPERATION_ADVANCED_EXTENSION_NAME,
        VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME,
    };
    uint32_t ext_cnt = 0;
    VK_CHK(vkEnumerateDeviceExtensionProperties(c.pd, nullptr, &ext_cnt, nullptr));
    std::vector<VkExtensionProperties> exts(ext_cnt);
    VK_CHK(vkEnumerateDeviceExtensionProperties(c.pd, nullptr, &ext_cnt, exts.data()));
    for (const char* req : req_exts) {
        bool found = false;
        for (const auto& e : exts) if (strcmp(e.extensionName, req) == 0) { found = true; break; }
        if (!found) { fprintf(stderr, "MISSING REQUIRED EXTENSION: %s\n", req); return 2; }
    }

    // Query Wave A2 properties
    VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT p_adv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_PROPERTIES_EXT, nullptr};
    VkPhysicalDeviceFragmentShadingRatePropertiesKHR p_vrs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR, &p_adv};
    VkPhysicalDeviceSampleLocationsPropertiesEXT p_sl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT, &p_vrs};
    VkPhysicalDeviceConservativeRasterizationPropertiesEXT p_cr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT, &p_sl};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p_cr};
    vkGetPhysicalDeviceProperties2(c.pd, &p2);
    c.has_cons_under = (p_cr.primitiveUnderestimation == VK_TRUE);
    c.has_cons_fully_cov = (p_cr.fullyCoveredFragmentShaderInputVariable == VK_TRUE);
    c.max_cons_extra = p_cr.maxExtraPrimitiveOverestimationSize;
    printf("  a2_props: cons=(over=%.4f maxEx=%.2f under=%u fullCov=%u) sloc=(cnt=0x%x var=%u) vrs=(max=%ux%u tex=%ux%u..%ux%u) adv=(all=%u corr=%u)\n",
           p_cr.primitiveOverestimationSize, p_cr.maxExtraPrimitiveOverestimationSize, p_cr.primitiveUnderestimation, p_cr.fullyCoveredFragmentShaderInputVariable,
           p_sl.sampleLocationSampleCounts, p_sl.variableSampleLocations,
           p_vrs.maxFragmentSize.width, p_vrs.maxFragmentSize.height,
           p_vrs.minFragmentShadingRateAttachmentTexelSize.width, p_vrs.minFragmentShadingRateAttachmentTexelSize.height,
           p_vrs.maxFragmentShadingRateAttachmentTexelSize.width, p_vrs.maxFragmentShadingRateAttachmentTexelSize.height,
           p_adv.advancedBlendAllOperations, p_adv.advancedBlendCorrelatedOverlap);

    // Query & verify Wave A1 + Wave A2 feature structs
    VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR f_lr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR, nullptr};
    VkPhysicalDeviceBlendOperationAdvancedFeaturesEXT f_adv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT, &f_lr};
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR f_vrs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR, &f_adv};
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT f_int{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT, &f_vrs};
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT f_vid{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT, &f_int};
    VkPhysicalDeviceNestedCommandBufferFeaturesEXT f_ncb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT, &f_vid};
    VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT f_pgq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT, &f_ncb};
    VkPhysicalDeviceMultiDrawFeaturesEXT f_md{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT, &f_pgq};
    VkPhysicalDeviceColorWriteEnableFeaturesEXT f_cwe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT, &f_md};
    VkPhysicalDeviceDepthBiasControlFeaturesEXT f_dbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT, &f_cwe};
    VkPhysicalDeviceProvokingVertexFeaturesEXT f_pv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT, &f_dbc};
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR f_bary{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR, &f_pv};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f_bary};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f13};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    vkGetPhysicalDeviceFeatures2(c.pd, &f2);
    printf("  feats: bary=%u pv=%u dbc=(%u,%u,%u,%u) cwe=%u md=%u pgq=(%u,%u) ncb=(%u,%u,%u) vid=%u | int=(%u,%u,%u) vrs=(%u,%u,%u) advC=%u lr=%u\n",
           f_bary.fragmentShaderBarycentric, f_pv.provokingVertexLast,
           f_dbc.depthBiasControl, f_dbc.leastRepresentableValueForceUnormRepresentation, f_dbc.floatRepresentation, f_dbc.depthBiasExact,
           f_cwe.colorWriteEnable, f_md.multiDraw,
           f_pgq.primitivesGeneratedQuery, f_pgq.primitivesGeneratedQueryWithRasterizerDiscard,
           f_ncb.nestedCommandBuffer, f_ncb.nestedCommandBufferRendering, f_ncb.nestedCommandBufferSimultaneousUse,
           f_vid.vertexInputDynamicState,
           f_int.fragmentShaderPixelInterlock, f_int.fragmentShaderSampleInterlock, f_int.fragmentShaderShadingRateInterlock,
           f_vrs.pipelineFragmentShadingRate, f_vrs.primitiveFragmentShadingRate, f_vrs.attachmentFragmentShadingRate,
           f_adv.advancedBlendCoherentOperations, f_lr.dynamicRenderingLocalRead);
    c.has_dbias_float = (f_dbc.floatRepresentation == VK_TRUE);
    if (!f_bary.fragmentShaderBarycentric || !f_pv.provokingVertexLast ||
        !f_dbc.depthBiasControl || !f_dbc.leastRepresentableValueForceUnormRepresentation ||
        !f_cwe.colorWriteEnable || !f_md.multiDraw ||
        !f_pgq.primitivesGeneratedQuery || !f_pgq.primitivesGeneratedQueryWithRasterizerDiscard ||
        !f_ncb.nestedCommandBuffer || !f_ncb.nestedCommandBufferRendering || !f_ncb.nestedCommandBufferSimultaneousUse ||
        !f_vid.vertexInputDynamicState ||
        !f2.features.alphaToOne || !f2.features.variableMultisampleRate || !f2.features.pipelineStatisticsQuery || !f2.features.inheritedQueries ||
        !f_int.fragmentShaderPixelInterlock || !f_vrs.pipelineFragmentShadingRate || !f_vrs.primitiveFragmentShadingRate || !f_vrs.attachmentFragmentShadingRate ||
        !f_adv.advancedBlendCoherentOperations || !f_lr.dynamicRenderingLocalRead) {
        fprintf(stderr, "REQUIRED WAVE A1/A2 FEATURE NOT SUPPORTED!\n");
        return 4;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, c.qfam, 1, &prio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci, 0, nullptr,
                           (uint32_t)(sizeof(req_exts)/sizeof(req_exts[0])), req_exts, nullptr};
    VK_CHK(vkCreateDevice(c.pd, &dci, nullptr, &c.dev));
    vkGetDeviceQueue(c.dev, c.qfam, 0, &c.q);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, c.qfam};
    VK_CHK(vkCreateCommandPool(c.dev, &cpci, nullptr, &c.cp));

    c.pfnCmdSetDepthBias2EXT = (PFN_vkCmdSetDepthBias2EXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetDepthBias2EXT");
    c.pfnCmdSetColorWriteEnableEXT = (PFN_vkCmdSetColorWriteEnableEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetColorWriteEnableEXT");
    c.pfnCmdDrawMultiEXT = (PFN_vkCmdDrawMultiEXT)vkGetDeviceProcAddr(c.dev, "vkCmdDrawMultiEXT");
    c.pfnCmdDrawMultiIndexedEXT = (PFN_vkCmdDrawMultiIndexedEXT)vkGetDeviceProcAddr(c.dev, "vkCmdDrawMultiIndexedEXT");
    c.pfnCmdSetDiscardRectangleEXT = (PFN_vkCmdSetDiscardRectangleEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetDiscardRectangleEXT");
    c.pfnCmdSetDiscardRectangleEnableEXT = (PFN_vkCmdSetDiscardRectangleEnableEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetDiscardRectangleEnableEXT");
    c.pfnCmdSetDiscardRectangleModeEXT = (PFN_vkCmdSetDiscardRectangleModeEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetDiscardRectangleModeEXT");
    c.pfnCmdSetVertexInputEXT = (PFN_vkCmdSetVertexInputEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetVertexInputEXT");
    c.pfnCmdBeginQueryIndexedEXT = (PFN_vkCmdBeginQueryIndexedEXT)vkGetDeviceProcAddr(c.dev, "vkCmdBeginQueryIndexedEXT");
    c.pfnCmdEndQueryIndexedEXT = (PFN_vkCmdEndQueryIndexedEXT)vkGetDeviceProcAddr(c.dev, "vkCmdEndQueryIndexedEXT");
    c.pfnGetPhysicalDeviceMultisamplePropertiesEXT = (PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT)vkGetInstanceProcAddr(c.inst, "vkGetPhysicalDeviceMultisamplePropertiesEXT");
    c.pfnCmdSetSampleLocationsEXT = (PFN_vkCmdSetSampleLocationsEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetSampleLocationsEXT");
    c.pfnGetPhysicalDeviceFragmentShadingRatesKHR = (PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR)vkGetInstanceProcAddr(c.inst, "vkGetPhysicalDeviceFragmentShadingRatesKHR");
    c.pfnCmdSetFragmentShadingRateKHR = (PFN_vkCmdSetFragmentShadingRateKHR)vkGetDeviceProcAddr(c.dev, "vkCmdSetFragmentShadingRateKHR");
    c.pfnCmdSetRenderingAttachmentLocationsKHR = (PFN_vkCmdSetRenderingAttachmentLocationsKHR)vkGetDeviceProcAddr(c.dev, "vkCmdSetRenderingAttachmentLocationsKHR");
    c.pfnCmdSetRenderingInputAttachmentIndicesKHR = (PFN_vkCmdSetRenderingInputAttachmentIndicesKHR)vkGetDeviceProcAddr(c.dev, "vkCmdSetRenderingInputAttachmentIndicesKHR");

    if (!c.pfnCmdSetDepthBias2EXT || !c.pfnCmdSetColorWriteEnableEXT || !c.pfnCmdDrawMultiEXT ||
        !c.pfnCmdDrawMultiIndexedEXT || !c.pfnCmdSetDiscardRectangleEXT || !c.pfnCmdSetDiscardRectangleEnableEXT ||
        !c.pfnCmdSetDiscardRectangleModeEXT || !c.pfnCmdSetVertexInputEXT ||
        !c.pfnCmdBeginQueryIndexedEXT || !c.pfnCmdEndQueryIndexedEXT ||
        !c.pfnGetPhysicalDeviceMultisamplePropertiesEXT || !c.pfnCmdSetSampleLocationsEXT ||
        !c.pfnGetPhysicalDeviceFragmentShadingRatesKHR || !c.pfnCmdSetFragmentShadingRateKHR ||
        !c.pfnCmdSetRenderingAttachmentLocationsKHR || !c.pfnCmdSetRenderingInputAttachmentIndicesKHR) {
        fprintf(stderr, "MISSING REQUIRED DEVICE/INSTANCE PROC ADDR!\n");
        return 3;
    }

    // Wave A1 (10 tests)
    test_a1_01_barycentric(c);
    test_a1_02_depth_bias_control(c);
    test_a1_03_color_write_enable(c);
    test_a1_04_multi_draw(c);
    test_a1_05_discard_rectangles(c);
    test_a1_06_alpha_to_one(c);
    test_a1_07_variable_multisample(c);
    test_a1_08_queries(c);
    test_a1_09_nested_cb(c);
    test_a1_10_vertex_input_dynamic(c);
    // Wave A2 (7 tests)
    test_a2_01_conservative_rast(c);
    test_a2_02_sample_locations(c);
    test_a2_03_fragment_interlock(c);
    test_a2_04_post_depth_coverage(c);
    test_a2_05_fragment_shading_rate(c);
    test_a2_06_blend_op_advanced(c);
    test_a2_07_dyn_rendering_local_read(c);

    vkDestroyCommandPool(c.dev, c.cp, nullptr);
    vkDestroyDevice(c.dev, nullptr);
    vkDestroyInstance(c.inst, nullptr);

    printf("=== Wave A1+A2 Summary: %d PASSED, %d FAILED ===\n", g_pass_cnt, g_fail_cnt);
    return g_fail_cnt ? 1 : 0;
}
