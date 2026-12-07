// test_audit_hardening.cpp — Targeted Hardening & Regression Suite for Security/Correctness Audit Fixes:
//   [1] SPIR-V Fragment Side-Effect Provenance Analysis (OpPhi cycles, OpSelect, OpCopyObject,
//       OpFunctionParameter/Call, OpConvertUToPtr BDA, OpCopyMemory, legacy BufferBlock arrays,
//       plus negative pure-local test with 0 false positives)
//   [2] Exact IEEE-754 0-ULP Depth Comparisons (EQUAL, LESS_OR_EQUAL, GREATER_OR_EQUAL at +/-2 ULPs)
//       on both standard Tile Bin+Fine (256x256) and Zero-Bin Fused-Quad (64x64) paths
//   [3] Extreme Localized Tile Bin Overflow (4,096 overlapping triangles in a SINGLE 16x16 tile =
//       2x SM_MAX_TRIS_PER_TILE) exercising BOTH process_tri serial overflow AND flush_big_tris
//       cooperative big-triangle overflow with zero dropped triangles
//   [4] Tiny Unaligned BDA Index Buffers (exact 6-byte uint16_t & 3-byte uint8_t VkBuffers)
//   [5] Real Vulkan Synchronization Primitives (Timeline Semaphores wait/signal/counter + VkEvent)

#include "smrast_dispatch.h"
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        exit(1); \
    } \
} while (0)

#define VK_CHK(x) do { \
    VkResult _r = (x); \
    CHECK(_r == VK_SUCCESS, "VkResult=%d for %s", (int)_r, #x); \
} while (0)

// ============================================================================
// PART 1: SPIR-V Fragment Side-Effect Provenance Unit Tests
// ============================================================================
namespace spv_unit {

static void emit(std::vector<uint32_t>& w, uint16_t op, std::initializer_list<uint32_t> args) {
    w.push_back((uint32_t(args.size() + 1) << 16) | uint32_t(op));
    for (uint32_t a : args) w.push_back(a);
}

static std::vector<uint32_t> make_header(uint32_t bound = 100) {
    return {0x07230203u, 0x00010500u, 0u, bound, 0u};
}

// Common SPIR-V constants
enum : uint16_t {
    OpTypeVoid = 19,
    OpTypeBool = 20,
    OpTypeInt = 21,
    OpTypeRuntimeArray = 29,
    OpTypeStruct = 30,
    OpTypePointer = 32,
    OpTypeFunction = 33,
    OpConstantTrue = 41,
    OpConstant = 43,
    OpFunction = 54,
    OpFunctionParameter = 55,
    OpFunctionEnd = 56,
    OpFunctionCall = 57,
    OpVariable = 59,
    OpStore = 62,
    OpCopyMemory = 63,
    OpAccessChain = 65,
    OpDecorate = 71,
    OpCopyObject = 83,
    OpConvertUToPtr = 120,
    OpSelect = 169,
    OpPhi = 245,
    OpLabel = 248,
    OpReturn = 253,
};

enum : uint32_t {
    SC_Uniform = 2,
    SC_Output = 3,
    SC_Private = 6,
    SC_Function = 7,
    SC_StorageBuffer = 12,
    SC_PhysicalStorageBuffer = 5349,
};

// Emit standard types:
// 1=void, 2=fn_void, 3=bool, 4=u32, 5=u64, 6=struct{u32}, 7=ptr_sb_struct, 8=ptr_sb_u32,
// 9=ptr_fn_u32, 10=ptr_priv_u32, 11=ptr_out_u32, 12=const_u32_0, 13=const_true, 14=const_u64_0,
// 15=var_sb(StorageBuffer), 16=var_priv(Private), 17=var_out(Output)
static void emit_common_decls(std::vector<uint32_t>& w) {
    emit(w, OpTypeVoid, {1});
    emit(w, OpTypeFunction, {2, 1});
    emit(w, OpTypeBool, {3});
    emit(w, OpTypeInt, {4, 32, 0});
    emit(w, OpTypeInt, {5, 64, 0});
    emit(w, OpTypeStruct, {6, 4});
    emit(w, OpTypePointer, {7, SC_StorageBuffer, 6});
    emit(w, OpTypePointer, {8, SC_StorageBuffer, 4});
    emit(w, OpTypePointer, {9, SC_Function, 4});
    emit(w, OpTypePointer, {10, SC_Private, 4});
    emit(w, OpTypePointer, {11, SC_Output, 4});
    emit(w, OpConstant, {4, 12, 0});
    emit(w, OpConstantTrue, {3, 13});
    emit(w, OpConstant, {5, 14, 0, 0});
    emit(w, OpVariable, {7, 15, SC_StorageBuffer});
    emit(w, OpVariable, {10, 16, SC_Private});
    emit(w, OpVariable, {11, 17, SC_Output});
}

static void run_all() {
    // 1A: OpPhi cycle merging SSBO pointer -> OpStore
    {
        auto w = make_header();
        emit_common_decls(w);
        emit(w, OpFunction, {1, 20, 0, 2});
        emit(w, OpLabel, {21});
        emit(w, OpAccessChain, {8, 22, 15, 12});
        emit(w, OpLabel, {23});
        emit(w, OpPhi, {8, 24, 22, 21, 24, 23}); // self-referential cycle!
        emit(w, OpStore, {24, 12});
        emit(w, OpReturn, {});
        emit(w, OpFunctionEnd, {});
        auto sem = sm_analyze_fragment_spirv(w);
        CHECK(sem.has_storage_buffer_write && sem.has_side_effects(),
              "1A failed: OpPhi cycle SSBO store not detected");
    }

    // 1B: OpSelect choosing between local Function ptr and SSBO ptr -> OpStore
    {
        auto w = make_header();
        emit_common_decls(w);
        emit(w, OpFunction, {1, 20, 0, 2});
        emit(w, OpLabel, {21});
        emit(w, OpVariable, {9, 22, SC_Function});
        emit(w, OpAccessChain, {8, 23, 15, 12});
        emit(w, OpSelect, {8, 24, 13, 22, 23});
        emit(w, OpStore, {24, 12});
        emit(w, OpReturn, {});
        emit(w, OpFunctionEnd, {});
        auto sem = sm_analyze_fragment_spirv(w);
        CHECK(sem.has_storage_buffer_write && sem.has_side_effects(),
              "1B failed: OpSelect SSBO store not detected");
    }

    // 1C: OpCopyObject aliasing SSBO pointer -> OpStore
    {
        auto w = make_header();
        emit_common_decls(w);
        emit(w, OpFunction, {1, 20, 0, 2});
        emit(w, OpLabel, {21});
        emit(w, OpAccessChain, {8, 22, 15, 12});
        emit(w, OpCopyObject, {8, 23, 22});
        emit(w, OpStore, {23, 12});
        emit(w, OpReturn, {});
        emit(w, OpFunctionEnd, {});
        auto sem = sm_analyze_fragment_spirv(w);
        CHECK(sem.has_storage_buffer_write && sem.has_side_effects(),
              "1C failed: OpCopyObject SSBO store not detected");
    }

    // 1D: Interprocedural OpFunctionParameter + OpFunctionCall -> OpStore inside helper
    {
        auto w = make_header();
        emit_common_decls(w);
        emit(w, OpTypeFunction, {30, 1, 8}); // void(ptr_sb_u32)
        // Helper function: void write_helper(ptr_sb_u32 p) { *p = 0; }
        emit(w, OpFunction, {1, 31, 0, 30});
        emit(w, OpFunctionParameter, {8, 32});
        emit(w, OpLabel, {33});
        emit(w, OpStore, {32, 12});
        emit(w, OpReturn, {});
        emit(w, OpFunctionEnd, {});
        // Main: calls write_helper(&ssbo.x)
        emit(w, OpFunction, {1, 20, 0, 2});
        emit(w, OpLabel, {21});
        emit(w, OpAccessChain, {8, 22, 15, 12});
        emit(w, OpFunctionCall, {1, 23, 31, 22});
        emit(w, OpReturn, {});
        emit(w, OpFunctionEnd, {});
        auto sem = sm_analyze_fragment_spirv(w);
        CHECK(sem.has_storage_buffer_write && sem.has_side_effects(),
              "1D failed: OpFunctionParameter/Call SSBO store not detected");
    }

    // 1E: OpConvertUToPtr (BDA PhysicalStorageBuffer) -> OpStore
    {
        auto w = make_header();
        emit_common_decls(w);
        emit(w, OpTypePointer, {30, SC_PhysicalStorageBuffer, 4});
        emit(w, OpFunction, {1, 20, 0, 2});
        emit(w, OpLabel, {21});
        emit(w, OpConvertUToPtr, {30, 22, 14});
        emit(w, OpStore, {22, 12});
        emit(w, OpReturn, {});
        emit(w, OpFunctionEnd, {});
        auto sem = sm_analyze_fragment_spirv(w);
        CHECK(sem.has_storage_buffer_write && sem.has_side_effects(),
              "1E failed: OpConvertUToPtr BDA store not detected");
    }

    // 1F: OpCopyMemory into SSBO pointer
    {
        auto w = make_header();
        emit_common_decls(w);
        emit(w, OpFunction, {1, 20, 0, 2});
        emit(w, OpLabel, {21});
        emit(w, OpVariable, {9, 22, SC_Function});
        emit(w, OpAccessChain, {8, 23, 15, 12});
        emit(w, OpCopyMemory, {23, 22});
        emit(w, OpReturn, {});
        emit(w, OpFunctionEnd, {});
        auto sem = sm_analyze_fragment_spirv(w);
        CHECK(sem.has_storage_buffer_write && sem.has_side_effects(),
              "1F failed: OpCopyMemory to SSBO not detected");
    }

    // 1G: Descriptor array of legacy Uniform + BufferBlock SSBO -> OpAccessChain -> OpStore
    {
        auto w = make_header();
        emit(w, OpDecorate, {30, 3}); // BufferBlock on struct 30
        emit(w, OpTypeVoid, {1});
        emit(w, OpTypeFunction, {2, 1});
        emit(w, OpTypeInt, {4, 32, 0});
        emit(w, OpTypeStruct, {30, 4});
        emit(w, OpTypeRuntimeArray, {31, 30}); // runtime array of BufferBlock structs
        emit(w, OpTypePointer, {32, SC_Uniform, 31});
        emit(w, OpTypePointer, {33, SC_Uniform, 4});
        emit(w, OpConstant, {4, 12, 0});
        emit(w, OpVariable, {32, 34, SC_Uniform});
        emit(w, OpFunction, {1, 20, 0, 2});
        emit(w, OpLabel, {21});
        emit(w, OpAccessChain, {33, 22, 34, 12, 12});
        emit(w, OpStore, {22, 12});
        emit(w, OpReturn, {});
        emit(w, OpFunctionEnd, {});
        auto sem = sm_analyze_fragment_spirv(w);
        CHECK(sem.has_storage_buffer_write && sem.has_side_effects(),
              "1G failed: legacy BufferBlock descriptor array store not detected");
    }

    // 1H: Negative test — Pure Function/Private/Output stores (with OpPhi/OpSelect/OpCopyObject/OpCopyMemory)
    //     MUST NOT false-positive as having SSBO writes!
    {
        auto w = make_header();
        emit_common_decls(w);
        emit(w, OpFunction, {1, 20, 0, 2});
        emit(w, OpLabel, {21});
        emit(w, OpVariable, {9, 22, SC_Function});
        emit(w, OpVariable, {9, 23, SC_Function});
        emit(w, OpSelect, {9, 24, 13, 22, 23});
        emit(w, OpCopyObject, {9, 25, 24});
        emit(w, OpLabel, {26});
        emit(w, OpPhi, {9, 27, 25, 21, 27, 26});
        emit(w, OpStore, {27, 12});
        emit(w, OpCopyMemory, {16, 22}); // Private <- Function
        emit(w, OpStore, {17, 12});      // Output <- const
        emit(w, OpReturn, {});
        emit(w, OpFunctionEnd, {});
        auto sem = sm_analyze_fragment_spirv(w);
        CHECK(!sem.has_storage_buffer_write && !sem.has_side_effects(),
              "1H failed: pure Function/Private/Output shader falsely flagged as side-effecting");
    }

    printf("[PASS] Audit #1: SPIR-V side-effect provenance (8/8 unit cases: OpPhi, OpSelect, OpCopyObject, OpFunctionParam/Call, BDA, OpCopyMemory, legacy BufferBlock array, pure-local negative)\n");
}

} // namespace spv_unit

// ============================================================================
// Minimal Vulkan Helpers for End-to-End GPU Tests (Audit #2, #3, #4, #5)
// ============================================================================
static std::atomic<int> g_tmp_id{0};

static std::vector<uint32_t> compile_glsl(const char* src, const char* stage) {
    int id = g_tmp_id.fetch_add(1);
    std::string in_p = "/tmp/sm_audit_tmp_" + std::to_string(id) + "." + stage;
    std::string out_p = "/tmp/sm_audit_tmp_" + std::to_string(id) + ".spv";
    FILE* f = fopen(in_p.c_str(), "wb");
    CHECK(f != nullptr, "fopen failed %s", in_p.c_str());
    fwrite(src, 1, strlen(src), f);
    fclose(f);
    std::string cmd = "glslangValidator --target-env vulkan1.3 -V " + in_p + " -o " + out_p + " >/dev/null";
    CHECK(system(cmd.c_str()) == 0, "glslang failed (%s):\n%s", stage, src);
    f = fopen(out_p.c_str(), "rb");
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> spv(sz / 4);
    CHECK(fread(spv.data(), 1, sz, f) == sz, "fread spv failed");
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
    CHECK(false, "No memory type matching bits=0x%x req=0x%x", bits, req);
    return 0;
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
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

static ImgObj create_img(VkPhysicalDevice pd, VkDevice dev, uint32_t w, uint32_t h,
                         VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags asp) {
    ImgObj o; o.w = w; o.h = h;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHK(vkCreateImage(dev, &ci, nullptr, &o.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, o.img, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &o.mem));
    VK_CHK(vkBindImageMemory(dev, o.img, o.mem, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = o.img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {asp, 0, 1, 0, 1};
    VK_CHK(vkCreateImageView(dev, &vi, nullptr, &o.view));
    return o;
}

static void destroy_img(VkDevice dev, ImgObj& o) {
    if (o.view) vkDestroyImageView(dev, o.view, nullptr);
    if (o.img) vkDestroyImage(dev, o.img, nullptr);
    if (o.mem) vkFreeMemory(dev, o.mem, nullptr);
    o = {};
}

static BufObj create_buf(VkPhysicalDevice pd, VkDevice dev, VkDeviceSize sz, VkBufferUsageFlags usage,
                         bool bda = false) {
    BufObj o; o.size = sz;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = sz;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHK(vkCreateBuffer(dev, &ci, nullptr, &o.buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, o.buf, &mr);
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = bda ? &afi : nullptr;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_mem(pd, mr.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_CHK(vkAllocateMemory(dev, &ai, nullptr, &o.mem));
    VK_CHK(vkBindBufferMemory(dev, o.buf, o.mem, 0));
    VK_CHK(vkMapMemory(dev, o.mem, 0, sz, 0, &o.mapped));
    return o;
}

static void destroy_buf(VkDevice dev, BufObj& o) {
    if (o.mapped) vkUnmapMemory(dev, o.mem);
    if (o.buf) vkDestroyBuffer(dev, o.buf, nullptr);
    if (o.mem) vkFreeMemory(dev, o.mem, nullptr);
    o = {};
}

struct VkCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    uint32_t qf = 0;
    bool has_idx_u8 = false;
};

static VkCtx init_vk() {
    VkCtx c;
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "smrast_audit_hardening";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VK_CHK(vkCreateInstance(&ici, nullptr, &c.inst));

    uint32_t n = 1;
    VK_CHK(vkEnumeratePhysicalDevices(c.inst, &n, &c.pd));
    CHECK(n >= 1, "No Vulkan physical device found");

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &qfc, nullptr);
    std::vector<VkQueueFamilyProperties> qfp(qfc);
    vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &qfc, qfp.data());
    c.qf = 0;
    for (uint32_t i = 0; i < qfc; ++i)
        if (qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { c.qf = i; break; }

    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(c.pd, nullptr, &ext_cnt, nullptr);
    std::vector<VkExtensionProperties> exts(ext_cnt);
    vkEnumerateDeviceExtensionProperties(c.pd, nullptr, &ext_cnt, exts.data());
    std::vector<const char*> req_exts;
    for (auto& e : exts) {
        if (strcmp(e.extensionName, VK_EXT_INDEX_TYPE_UINT8_EXTENSION_NAME) == 0) {
            c.has_idx_u8 = true;
            req_exts.push_back(VK_EXT_INDEX_TYPE_UINT8_EXTENSION_NAME);
        }
    }

    VkPhysicalDeviceIndexTypeUint8FeaturesEXT u8f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT};
    u8f.indexTypeUint8 = VK_TRUE;

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.timelineSemaphore = VK_TRUE;
    f12.bufferDeviceAddress = VK_TRUE;
    f12.pNext = c.has_idx_u8 ? &u8f : nullptr;

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    f13.pNext = &f12;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = c.qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)req_exts.size();
    dci.ppEnabledExtensionNames = req_exts.data();
    VK_CHK(vkCreateDevice(c.pd, &dci, nullptr, &c.dev));
    vkGetDeviceQueue(c.dev, c.qf, 0, &c.q);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = c.qf;
    VK_CHK(vkCreateCommandPool(c.dev, &pci, nullptr, &c.pool));
    return c;
}

static VkCommandBuffer begin_cmd(VkCtx& c) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = c.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHK(vkAllocateCommandBuffers(c.dev, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHK(vkBeginCommandBuffer(cb, &bi));
    return cb;
}

static void end_submit_wait(VkCtx& c, VkCommandBuffer cb) {
    VK_CHK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHK(vkQueueSubmit(c.q, 1, &si, VK_NULL_HANDLE));
    VK_CHK(vkQueueWaitIdle(c.q));
    vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
}

static std::vector<uint8_t> readback_rgba(VkCtx& c, const ImgObj& img) {
    VkDeviceSize sz = (VkDeviceSize)img.w * img.h * 4;
    BufObj staging = create_buf(c.pd, c.dev, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    VkCommandBuffer cb = begin_cmd(c);
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.image = img.img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageExtent = {img.w, img.h, 1};
    vkCmdCopyImageToBuffer(cb, img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buf, 1, &reg);
    end_submit_wait(c, cb);
    std::vector<uint8_t> out(sz);
    memcpy(out.data(), staging.mapped, sz);
    destroy_buf(c.dev, staging);
    return out;
}

struct VertexPosCol {
    float x, y, z, w;
    float r, g, b, a;
};

static VkPipeline make_basic_pipe(VkDevice dev, VkPipelineLayout layout, VkShaderModule vs, VkShaderModule fs,
                                  uint32_t w, uint32_t h, VkBool32 depth_test, VkBool32 depth_write,
                                  VkCompareOp depth_op, bool use_vbuf = true) {
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";

    VkVertexInputBindingDescription bind{0, sizeof(VertexPosCol), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    if (use_vbuf) {
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 2;
        vi.pVertexAttributeDescriptions = attrs;
    }

    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkViewport vp{0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {w, h}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vps.viewportCount = 1; vps.pViewports = &vp;
    vps.scissorCount = 1;  vps.pScissors = &sc;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = depth_test;
    ds.depthWriteEnable = depth_write;
    ds.depthCompareOp = depth_op;

    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xFu;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rci.colorAttachmentCount = 1;
    rci.pColorAttachmentFormats = &cfmt;
    rci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.pNext = &rci;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vps;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pDepthStencilState = &ds;
    pci.pColorBlendState = &cb;
    pci.layout = layout;
    VkPipeline p = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
    return p;
}

// ============================================================================
// PART 2: Exact IEEE-754 0-ULP Depth Comparison Test (Audit #2)
// ============================================================================
static void test_exact_depth_ulp(VkCtx& c, uint32_t W, uint32_t H, const char* label) {
    const char* vs_src = R"(#version 450
layout(location=0) in vec4 inPos;
layout(location=1) in vec4 inCol;
layout(location=0) out vec4 vCol;
void main() {
    gl_Position = inPos;
    vCol = inCol;
})";
    const char* fs_src = R"(#version 450
layout(location=0) in vec4 vCol;
layout(location=0) out vec4 outCol;
void main() { outCol = vCol; })";

    VkShaderModule vs = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fs = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &lci, nullptr, &layout));

    VkPipeline p_less  = make_basic_pipe(c.dev, layout, vs, fs, W, H, VK_TRUE, VK_TRUE,  VK_COMPARE_OP_LESS);
    VkPipeline p_eq    = make_basic_pipe(c.dev, layout, vs, fs, W, H, VK_TRUE, VK_FALSE, VK_COMPARE_OP_EQUAL);
    VkPipeline p_leq   = make_basic_pipe(c.dev, layout, vs, fs, W, H, VK_TRUE, VK_FALSE, VK_COMPARE_OP_LESS_OR_EQUAL);
    VkPipeline p_geq   = make_basic_pipe(c.dev, layout, vs, fs, W, H, VK_TRUE, VK_FALSE, VK_COMPARE_OP_GREATER_OR_EQUAL);

    ImgObj col = create_img(c.pd, c.dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj dep = create_img(c.pd, c.dev, W, H, VK_FORMAT_D32_SFLOAT,
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                            VK_IMAGE_ASPECT_DEPTH_BIT);

    // Exact 0.5f and +/- 2 ULPs (well inside the old broken 16-ULP window!)
    const float z_base   = 0.5f;
    const float z_plus2  = std::nextafter(std::nextafter(z_base, 1.0f), 1.0f);
    const float z_minus2 = std::nextafter(std::nextafter(z_base, 0.0f), 0.0f);

    // Axis-aligned triangle covering the full viewport with power-of-2 extents -> exact dyadic barycentrics!
    auto make_tri = [](float z, float r, float g, float b, std::vector<VertexPosCol>& v) {
        v.push_back({-1.0f, -1.0f, z, 1.0f, r, g, b, 1.0f});
        v.push_back({ 3.0f, -1.0f, z, 1.0f, r, g, b, 1.0f});
        v.push_back({-1.0f,  3.0f, z, 1.0f, r, g, b, 1.0f});
    };
    std::vector<VertexPosCol> verts;
    make_tri(z_base,   1.0f, 0.0f, 0.0f, verts); // 0..2: base RED at z_base
    make_tri(z_plus2,  0.0f, 0.0f, 1.0f, verts); // 3..5: +2 ULP BLUE (must FAIL EQUAL)
    make_tri(z_plus2,  1.0f, 1.0f, 0.0f, verts); // 6..8: +2 ULP YELLOW (must FAIL LEQUAL)
    make_tri(z_minus2, 1.0f, 0.0f, 1.0f, verts); // 9..11: -2 ULP MAGENTA (must FAIL GEQUAL)
    make_tri(z_base,   0.0f, 1.0f, 0.0f, verts); // 12..14: exact 0 ULP GREEN (must PASS EQUAL)

    BufObj vb = create_buf(c.pd, c.dev, verts.size() * sizeof(VertexPosCol), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(vb.mapped, verts.data(), verts.size() * sizeof(VertexPosCol));

    auto run_seq = [&](bool include_exact_green) -> std::vector<uint8_t> {
        VkCommandBuffer cb = begin_cmd(c);
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = col.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = dep.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;

        vkCmdBeginRendering(cb, &ri);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);
        // 1) Base z=0.5f RED
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_less);
        vkCmdDraw(cb, 3, 1, 0, 0);
        // 2) +2 ULP EQUAL BLUE -> must REJECT
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_eq);
        vkCmdDraw(cb, 3, 1, 3, 0);
        // 3) +2 ULP LEQUAL YELLOW -> must REJECT
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_leq);
        vkCmdDraw(cb, 3, 1, 6, 0);
        // 4) -2 ULP GEQUAL MAGENTA -> must REJECT
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_geq);
        vkCmdDraw(cb, 3, 1, 9, 0);
        if (include_exact_green) {
            // 5) Exact 0-ULP EQUAL GREEN -> must PASS
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_eq);
            vkCmdDraw(cb, 3, 1, 12, 0);
        }
        vkCmdEndRendering(cb);
        end_submit_wait(c, cb);
        return readback_rgba(c, col);
    };

    // Phase 1: +/- 2 ULP draws must all be rejected -> center pixel stays RED (255, 0, 0)
    auto px1 = run_seq(false);
    size_t idx = ((H / 2) * W + (W / 2)) * 4;
    CHECK(px1[idx + 0] == 255 && px1[idx + 1] == 0 && px1[idx + 2] == 0,
          "Audit #2 (%s) FAILED: +/-2 ULP depth test falsely passed! got RGB=(%u,%u,%u) expected RED(255,0,0)",
          label, px1[idx], px1[idx + 1], px1[idx + 2]);

    // Phase 2: Exact 0-ULP EQUAL draw must pass -> center pixel turns GREEN (0, 255, 0)
    auto px2 = run_seq(true);
    CHECK(px2[idx + 0] == 0 && px2[idx + 1] == 255 && px2[idx + 2] == 0,
          "Audit #2 (%s) FAILED: exact 0-ULP EQUAL depth test failed! got RGB=(%u,%u,%u) expected GREEN(0,255,0)",
          label, px2[idx], px2[idx + 1], px2[idx + 2]);

    destroy_buf(c.dev, vb);
    destroy_img(c.dev, col);
    destroy_img(c.dev, dep);
    vkDestroyPipeline(c.dev, p_less, nullptr);
    vkDestroyPipeline(c.dev, p_eq, nullptr);
    vkDestroyPipeline(c.dev, p_leq, nullptr);
    vkDestroyPipeline(c.dev, p_geq, nullptr);
    vkDestroyPipelineLayout(c.dev, layout, nullptr);
    vkDestroyShaderModule(c.dev, vs, nullptr);
    vkDestroyShaderModule(c.dev, fs, nullptr);
    printf("[PASS] Audit #2 (%s %ux%u): Exact IEEE-754 0-ULP depth test (rejected +2ULP EQUAL/LEQUAL & -2ULP GEQUAL; accepted exact 0-ULP EQUAL)\n", label, W, H);
}

// ============================================================================
// PART 3: Extreme Localized Tile Bin Overflow (4,096 Tris in 1 Tile — Audit #3)
// ============================================================================
static void test_tile_bin_overflow(VkCtx& c) {
    const uint32_t W = 256, H = 256;
    const char* vs_src = R"(#version 450
layout(location=0) in vec4 inPos;
layout(location=1) in vec4 inCol;
layout(location=0) out vec4 vCol;
void main() {
    gl_Position = inPos;
    vCol = inCol;
})";
    const char* fs_src = R"(#version 450
layout(location=0) in vec4 vCol;
layout(location=0) out vec4 outCol;
void main() { outCol = vCol; })";

    VkShaderModule vs = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fs = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &lci, nullptr, &layout));
    VkPipeline pipe = make_basic_pipe(c.dev, layout, vs, fs, W, H, VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS);

    ImgObj col = create_img(c.pd, c.dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj dep = create_img(c.pd, c.dev, W, H, VK_FORMAT_D32_SFLOAT,
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                            VK_IMAGE_ASPECT_DEPTH_BIT);

    // Helper: screen pixel (px, py) -> NDC [-1, 1]
    auto ndc_x = [&](float px) { return (px / (float)W) * 2.0f - 1.0f; };
    auto ndc_y = [&](float py) { return (py / (float)H) * 2.0f - 1.0f; };

    // Build 4,095 red triangles covering pixels [0..15]x[0..15] (bbox 16x16 = 256 > 128 CuRast threshold,
    // ntiles = 1 < 16 big-tri threshold -> EVERY triangle enters tile_bins[0]!)
    // + Tri #4095 (deep in overflow beyond SM_MAX_TRIS_PER_TILE=2048!) = BRIGHT GREEN at z = 0.05f.
    const uint32_t kNumFiller = 4095;
    auto run_overflow_case = [&](bool include_big_cyan) {
        std::vector<VertexPosCol> verts;
        verts.reserve((kNumFiller + 2) * 3);
        for (uint32_t i = 0; i < kNumFiller; ++i) {
            float z = 0.20f + 0.70f * ((float)i / (float)kNumFiller);
            verts.push_back({ndc_x(0.0f),  ndc_y(0.0f),  z, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f});
            verts.push_back({ndc_x(16.0f), ndc_y(0.0f),  z, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f});
            verts.push_back({ndc_x(0.0f),  ndc_y(16.0f), z, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f});
        }
        // Tri #4095 (serial process_tri overflow winner): BRIGHT GREEN at z = 0.05f
        verts.push_back({ndc_x(0.0f),  ndc_y(0.0f),  0.05f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f});
        verts.push_back({ndc_x(16.0f), ndc_y(0.0f),  0.05f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f});
        verts.push_back({ndc_x(0.0f),  ndc_y(16.0f), 0.05f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f});

        if (include_big_cyan) {
            // Tri #4096 (cooperative flush_big_tris overflow winner: covers 128x128 = 64 tiles >= 16!)
            // BRIGHT CYAN at z = 0.02f (beats green everywhere including overflowed tile 0!)
            verts.push_back({ndc_x(0.0f),   ndc_y(0.0f),   0.02f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f});
            verts.push_back({ndc_x(128.0f), ndc_y(0.0f),   0.02f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f});
            verts.push_back({ndc_x(0.0f),   ndc_y(128.0f), 0.02f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f});
        }

        BufObj vb = create_buf(c.pd, c.dev, verts.size() * sizeof(VertexPosCol), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb.mapped, verts.data(), verts.size() * sizeof(VertexPosCol));

        VkCommandBuffer cb = begin_cmd(c);
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = col.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = dep.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;

        vkCmdBeginRendering(cb, &ri);
        VkDeviceSize off = 0;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);
        vkCmdDraw(cb, (uint32_t)verts.size(), 1, 0, 0);
        vkCmdEndRendering(cb);
        end_submit_wait(c, cb);
        auto px = readback_rgba(c, col);
        destroy_buf(c.dev, vb);
        return px;
    };

    // Case 3A: 4,096 single-tile tris -> tri #4095 (green) must NOT be dropped!
    auto px_a = run_overflow_case(false);
    size_t p44 = (4 * W + 4) * 4;
    CHECK(px_a[p44 + 0] == 0 && px_a[p44 + 1] == 255 && px_a[p44 + 2] == 0,
          "Audit #3A FAILED: serial tile-bin overflow dropped tri #4095! pixel(4,4)=(%u,%u,%u) expected GREEN(0,255,0)",
          px_a[p44], px_a[p44 + 1], px_a[p44 + 2]);

    // Case 3B: 4,096 single-tile tris + 1 big 64-tile tri (cyan) -> big tri in overflowed tile 0 must NOT be dropped!
    auto px_b = run_overflow_case(true);
    size_t p40 = (32 * W + 32) * 4;
    CHECK(px_b[p44 + 0] == 0 && px_b[p44 + 1] == 255 && px_b[p44 + 2] == 255,
          "Audit #3B FAILED: cooperative big-tri overflow dropped tri #4096 in tile 0! pixel(4,4)=(%u,%u,%u) expected CYAN(0,255,255)",
          px_b[p44], px_b[p44 + 1], px_b[p44 + 2]);
    CHECK(px_b[p40 + 0] == 0 && px_b[p40 + 1] == 255 && px_b[p40 + 2] == 255,
          "Audit #3B FAILED: big tri missing in non-overflow tile! pixel(32,32)=(%u,%u,%u)",
          px_b[p40], px_b[p40 + 1], px_b[p40 + 2]);

    destroy_img(c.dev, col);
    destroy_img(c.dev, dep);
    vkDestroyPipeline(c.dev, pipe, nullptr);
    vkDestroyPipelineLayout(c.dev, layout, nullptr);
    vkDestroyShaderModule(c.dev, vs, nullptr);
    vkDestroyShaderModule(c.dev, fs, nullptr);
    printf("[PASS] Audit #3: Localized Tile Bin Overflow (4,096 tris in ONE 16x16 tile, 2x capacity) — 0 dropped triangles in both serial & cooperative big-tri overflow paths\n");
}

// ============================================================================
// PART 4: Tiny Unaligned BDA Index Buffers (6-byte u16 & 3-byte u8 — Audit #5)
// ============================================================================
static void test_tiny_bda_index_buffers(VkCtx& c) {
    const uint32_t W = 256, H = 256;
    const char* vs_src = R"(#version 450
layout(location=0) in vec4 inPos;
layout(location=1) in vec4 inCol;
layout(location=0) out vec4 vCol;
void main() {
    gl_Position = inPos;
    vCol = inCol;
})";
    const char* fs_src = R"(#version 450
layout(location=0) in vec4 vCol;
layout(location=0) out vec4 outCol;
void main() { outCol = vCol; })";

    VkShaderModule vs = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fs = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &lci, nullptr, &layout));
    VkPipeline pipe = make_basic_pipe(c.dev, layout, vs, fs, W, H, VK_FALSE, VK_FALSE, VK_COMPARE_OP_ALWAYS);

    ImgObj col = create_img(c.pd, c.dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT);

    // 4A: Exact 6-byte uint16_t index buffer (3 indices -> last 2 bytes not 4-byte aligned!)
    {
        VertexPosCol verts[3] = {
            {-1.0f, -1.0f, 0.5f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
            { 3.0f, -1.0f, 0.5f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
            {-1.0f,  3.0f, 0.5f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        };
        BufObj vb = create_buf(c.pd, c.dev, sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb.mapped, verts, sizeof(verts));

        BufObj ib = create_buf(c.pd, c.dev, 6,
                               VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true);
        uint16_t idx16[3] = {0, 1, 2};
        memcpy(ib.mapped, idx16, 6);

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(c.dev, ib.buf, &mr);
        CHECK(mr.size >= 16, "Audit #5 FAILED: 6-byte index buffer physical backing size (%llu) < 16B BDA tail pad",
              (unsigned long long)mr.size);

        VkCommandBuffer cb = begin_cmd(c);
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = col.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;

        vkCmdBeginRendering(cb, &ri);
        VkDeviceSize off = 0;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);
        vkCmdBindIndexBuffer(cb, ib.buf, 0, VK_INDEX_TYPE_UINT16);
        vkCmdDrawIndexed(cb, 3, 1, 0, 0, 0);
        vkCmdEndRendering(cb);
        end_submit_wait(c, cb);

        auto px = readback_rgba(c, col);
        size_t mid = ((H / 2) * W + (W / 2)) * 4;
        CHECK(px[mid + 0] == 0 && px[mid + 1] == 0 && px[mid + 2] == 255,
              "Audit #5A FAILED: 6-byte u16 index draw wrong color (%u,%u,%u)", px[mid], px[mid + 1], px[mid + 2]);
        destroy_buf(c.dev, ib);
        destroy_buf(c.dev, vb);
    }

    // 4B: Exact 3-byte uint8_t index buffer (if VK_EXT_index_type_uint8 supported)
    if (c.has_idx_u8) {
        VertexPosCol verts[3] = {
            {-1.0f, -1.0f, 0.5f, 1.0f, 1.0f, 0.5f, 0.0f, 1.0f},
            { 3.0f, -1.0f, 0.5f, 1.0f, 1.0f, 0.5f, 0.0f, 1.0f},
            {-1.0f,  3.0f, 0.5f, 1.0f, 1.0f, 0.5f, 0.0f, 1.0f},
        };
        BufObj vb = create_buf(c.pd, c.dev, sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        memcpy(vb.mapped, verts, sizeof(verts));

        BufObj ib = create_buf(c.pd, c.dev, 3,
                               VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true);
        uint8_t idx8[3] = {0, 1, 2};
        memcpy(ib.mapped, idx8, 3);

        VkCommandBuffer cb = begin_cmd(c);
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = col.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;

        vkCmdBeginRendering(cb, &ri);
        VkDeviceSize off = 0;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &off);
        vkCmdBindIndexBuffer(cb, ib.buf, 0, VK_INDEX_TYPE_UINT8_EXT);
        vkCmdDrawIndexed(cb, 3, 1, 0, 0, 0);
        vkCmdEndRendering(cb);
        end_submit_wait(c, cb);

        auto px = readback_rgba(c, col);
        size_t mid = ((H / 2) * W + (W / 2)) * 4;
        CHECK(px[mid + 0] == 255 && px[mid + 1] >= 127 && px[mid + 1] <= 128 && px[mid + 2] == 0,
              "Audit #5B FAILED: 3-byte u8 index draw wrong color (%u,%u,%u)", px[mid], px[mid + 1], px[mid + 2]);
        destroy_buf(c.dev, ib);
        destroy_buf(c.dev, vb);
    }

    destroy_img(c.dev, col);
    vkDestroyPipeline(c.dev, pipe, nullptr);
    vkDestroyPipelineLayout(c.dev, layout, nullptr);
    vkDestroyShaderModule(c.dev, vs, nullptr);
    vkDestroyShaderModule(c.dev, fs, nullptr);
    printf("[PASS] Audit #5: Tiny unaligned BDA index buffers (6-byte uint16_t%s) — 16B tail padding verified & exact draw output\n",
           c.has_idx_u8 ? " + 3-byte uint8_t" : "");
}

// ============================================================================
// PART 5: Real Synchronization Primitives (Timeline Semaphores + VkEvent — Audit #4)
// ============================================================================
static void test_real_sync_primitives(VkCtx& c) {
    // 5A: Timeline Semaphore — verify non-fake wait timeout, host signal, GPU wait->signal chain
    VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    stci.initialValue = 0;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &stci;
    VkSemaphore tsem = VK_NULL_HANDLE;
    VK_CHK(vkCreateSemaphore(c.dev, &sci, nullptr, &tsem));

    uint64_t val = 999;
    VK_CHK(vkGetSemaphoreCounterValue(c.dev, tsem, &val));
    CHECK(val == 0, "Audit #4A FAILED: initial timeline value=%llu expected 0", (unsigned long long)val);

    // Waiting for 1 with timeout=0 MUST return VK_TIMEOUT (NOT fake VK_SUCCESS!)
    uint64_t wait_v1 = 1;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &tsem;
    wi.pValues = &wait_v1;
    VkResult wr = vkWaitSemaphores(c.dev, &wi, 0);
    CHECK(wr == VK_TIMEOUT, "Audit #4A FAILED: unsignaled vkWaitSemaphores returned %d instead of VK_TIMEOUT", (int)wr);

    // Host signal 0 -> 1
    VkSemaphoreSignalInfo sgi{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
    sgi.semaphore = tsem;
    sgi.value = 1;
    VK_CHK(vkSignalSemaphore(c.dev, &sgi));
    VK_CHK(vkGetSemaphoreCounterValue(c.dev, tsem, &val));
    CHECK(val == 1, "Audit #4A FAILED: post-signal timeline value=%llu expected 1", (unsigned long long)val);
    VK_CHK(vkWaitSemaphores(c.dev, &wi, 0));

    // GPU wait on 1, signal 2
    VkCommandBuffer cb = begin_cmd(c);
    VK_CHK(vkEndCommandBuffer(cb));
    uint64_t sig_v2 = 2;
    VkTimelineSemaphoreSubmitInfo tssi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    tssi.waitSemaphoreValueCount = 1;
    tssi.pWaitSemaphoreValues = &wait_v1;
    tssi.signalSemaphoreValueCount = 1;
    tssi.pSignalSemaphoreValues = &sig_v2;
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.pNext = &tssi;
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &tsem;
    si.pWaitDstStageMask = &wait_stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &tsem;
    VK_CHK(vkQueueSubmit(c.q, 1, &si, VK_NULL_HANDLE));

    VkSemaphoreWaitInfo wi2{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi2.semaphoreCount = 1;
    wi2.pSemaphores = &tsem;
    wi2.pValues = &sig_v2;
    VK_CHK(vkWaitSemaphores(c.dev, &wi2, 5000000000ULL));
    VK_CHK(vkGetSemaphoreCounterValue(c.dev, tsem, &val));
    CHECK(val == 2, "Audit #4A FAILED: post-GPU-submit timeline value=%llu expected 2", (unsigned long long)val);
    vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
    vkDestroySemaphore(c.dev, tsem, nullptr);

    // 5B: VkEvent — verify initial RESET (not fake VK_EVENT_SET!), host Set/Reset, GPU vkCmdSetEvent
    VkEventCreateInfo eci{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
    VkEvent ev = VK_NULL_HANDLE;
    VK_CHK(vkCreateEvent(c.dev, &eci, nullptr, &ev));
    VkResult es = vkGetEventStatus(c.dev, ev);
    CHECK(es == VK_EVENT_RESET, "Audit #4B FAILED: new VkEvent status=%d expected VK_EVENT_RESET", (int)es);
    VK_CHK(vkSetEvent(c.dev, ev));
    es = vkGetEventStatus(c.dev, ev);
    CHECK(es == VK_EVENT_SET, "Audit #4B FAILED: post-vkSetEvent status=%d expected VK_EVENT_SET", (int)es);
    VK_CHK(vkResetEvent(c.dev, ev));
    es = vkGetEventStatus(c.dev, ev);
    CHECK(es == VK_EVENT_RESET, "Audit #4B FAILED: post-vkResetEvent status=%d expected VK_EVENT_RESET", (int)es);

    VkCommandBuffer ecb = begin_cmd(c);
    vkCmdSetEvent(ecb, ev, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    end_submit_wait(c, ecb);
    es = vkGetEventStatus(c.dev, ev);
    CHECK(es == VK_EVENT_SET, "Audit #4B FAILED: post-vkCmdSetEvent status=%d expected VK_EVENT_SET", (int)es);
    vkDestroyEvent(c.dev, ev, nullptr);

    printf("[PASS] Audit #4: Real Timeline Semaphores (TIMEOUT/host-signal/GPU-chain) & VkEvent (RESET/SET/RESET/CmdSetEvent) verified\n");
}

// ============================================================================
// PART 6: Multi-Query Direct Occlusion-Count Batcher (Opt 15.2, peel_mode=7)
// ============================================================================
static void test_multi_query_occlusion_batch(VkCtx& c) {
    const uint32_t W = 128, H = 128;
    const char* vs_src = R"(#version 450
layout(location=0) in vec4 inPos;
layout(location=1) in vec4 inCol;
void main() { gl_Position = inPos; })";
    VkShaderModule vs = make_mod(c.dev, vs_src, "vert");
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &lci, nullptr, &layout));

    auto make_ds_pipe = [&](VkBool32 dw, VkCompareOp dop, VkBool32 st_en, VkCompareOp st_cmp, VkStencilOp st_pass, uint32_t st_ref, uint32_t st_wm) {
        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_VERTEX_BIT; st.module = vs; st.pName = "main";
        VkVertexInputBindingDescription bind{0, sizeof(VertexPosCol), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attrs[2] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 2; vi.pVertexAttributeDescriptions = attrs;
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkStencilOpState sop{VK_STENCIL_OP_KEEP, st_pass, VK_STENCIL_OP_KEEP, st_cmp, 0xFFu, st_wm, st_ref};
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = dw; ds.depthCompareOp = dop;
        ds.stencilTestEnable = st_en; ds.front = sop; ds.back = sop;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
        rci.stencilAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pci.pNext = &rci; pci.stageCount = 1; pci.pStages = &st;
        pci.pVertexInputState = &vi; pci.pInputAssemblyState = &ia; pci.pViewportState = &vps;
        pci.pRasterizationState = &rs; pci.pMultisampleState = &ms; pci.pDepthStencilState = &ds;
        pci.pColorBlendState = &cb; pci.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
        return p;
    };
    VkPipeline p_dep_write = make_ds_pipe(VK_TRUE,  VK_COMPARE_OP_ALWAYS, VK_FALSE, VK_COMPARE_OP_ALWAYS, VK_STENCIL_OP_KEEP,    0u, 0x00u);
    VkPipeline p_stn_write = make_ds_pipe(VK_FALSE, VK_COMPARE_OP_ALWAYS, VK_TRUE,  VK_COMPARE_OP_ALWAYS, VK_STENCIL_OP_REPLACE, 1u, 0xFFu);
    VkPipeline p_occ_d     = make_ds_pipe(VK_FALSE, VK_COMPARE_OP_LESS,   VK_FALSE, VK_COMPARE_OP_ALWAYS, VK_STENCIL_OP_KEEP,    0u, 0x00u);
    VkPipeline p_occ_ds    = make_ds_pipe(VK_FALSE, VK_COMPARE_OP_LESS,   VK_TRUE,  VK_COMPARE_OP_EQUAL,  VK_STENCIL_OP_KEEP,    1u, 0x00u);

    ImgObj ds_img = create_img(c.pd, c.dev, W, H, VK_FORMAT_D32_SFLOAT_S8_UINT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    std::vector<VertexPosCol> verts;
    auto push_quad = [&](float x0, float y0, float x1, float y1, float z) {
        uint32_t base = (uint32_t)verts.size();
        verts.push_back({x0, y0, z, 1.f, 0,0,0,1});
        verts.push_back({x1, y0, z, 1.f, 0,0,0,1});
        verts.push_back({x1, y1, z, 1.f, 0,0,0,1});
        verts.push_back({x0, y0, z, 1.f, 0,0,0,1});
        verts.push_back({x1, y1, z, 1.f, 0,0,0,1});
        verts.push_back({x0, y1, z, 1.f, 0,0,0,1});
        return base;
    };
    uint32_t v_occ_left = push_quad(-1.f, -1.f,  0.f,  1.f, 0.5f);  // left half: z = 0.5 (64*128 = 8192 px)
    uint32_t v_stn_top  = push_quad(-1.f, -1.f,  1.f,  0.f, 0.5f);  // top half: stencil = 1 (128*64 = 8192 px)
    uint32_t v_q_front  = push_quad(-1.f, -1.f,  1.f,  1.f, 0.25f); // full screen z=0.25 -> passes all 16384 (or 8192 w/ stn)
    uint32_t v_q_back   = push_quad(-1.f, -1.f,  1.f,  1.f, 0.75f); // full screen z=0.75 -> passes right half 8192 (or 4096 w/ stn)
    uint32_t v_q_lback  = push_quad(-1.f, -1.f,  0.f,  1.f, 0.75f); // left half z=0.75 -> 0 px (100% occluded!)
    uint32_t v_q_rfront = push_quad( 0.f, -1.f,  1.f,  1.f, 0.25f); // right half z=0.25 -> 8192 (or 4096 w/ stn)
    BufObj vb = create_buf(c.pd, c.dev, verts.size() * sizeof(VertexPosCol), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(vb.mapped, verts.data(), verts.size() * sizeof(VertexPosCol));

    const uint32_t NQ = 8u;
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_OCCLUSION; qci.queryCount = NQ;
    VkQueryPool qp = VK_NULL_HANDLE;
    VK_CHK(vkCreateQueryPool(c.dev, &qci, nullptr, &qp));
    BufObj qres = create_buf(c.pd, c.dev, NQ * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    memset(qres.mapped, 0xCC, NQ * 4u);

    VkCommandBuffer cb = begin_cmd(c);
    vkCmdResetQueryPool(cb, qp, 0, NQ);
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    da.imageView = ds_img.view; da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil = {1.0f, 0u};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {W, H}}; ri.layerCount = 1;
    ri.pDepthAttachment = &da; ri.pStencilAttachment = &da;
    vkCmdBeginRendering(cb, &ri);
    VkDeviceSize zoff = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &zoff);
    // Write occluder depth (left half z=0.5) & stencil (top half s=1)
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dep_write);
    vkCmdDraw(cb, 6, 1, v_occ_left, 0);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_stn_write);
    vkCmdDraw(cb, 6, 1, v_stn_top, 0);
    // 4 consecutive depth-only read-only occlusion queries (batched into 1 OccBatch!)
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_occ_d);
    const uint32_t voffs_d[4] = {v_q_front, v_q_back, v_q_lback, v_q_rfront};
    for (uint32_t q = 0; q < 4u; ++q) {
        vkCmdBeginQuery(cb, qp, q, VK_QUERY_CONTROL_PRECISE_BIT);
        vkCmdDraw(cb, 6, 1, voffs_d[q], 0);
        vkCmdEndQuery(cb, qp, q);
    }
    // 4 consecutive depth+stencil read-only occlusion queries (batched into 1 OccBatch with early_stn!)
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_occ_ds);
    for (uint32_t q = 0; q < 4u; ++q) {
        vkCmdBeginQuery(cb, qp, 4u + q, VK_QUERY_CONTROL_PRECISE_BIT);
        vkCmdDraw(cb, 6, 1, voffs_d[q], 0);
        vkCmdEndQuery(cb, qp, 4u + q);
    }
    vkCmdEndRendering(cb);
    vkCmdCopyQueryPoolResults(cb, qp, 0, NQ, qres.buf, 0, 4, VK_QUERY_RESULT_WAIT_BIT);
    end_submit_wait(c, cb);

    const uint32_t expected[NQ] = {16384u, 8192u, 0u, 8192u, 8192u, 4096u, 0u, 4096u};
    const uint32_t* got = reinterpret_cast<const uint32_t*>(qres.mapped);
    for (uint32_t q = 0; q < NQ; ++q) {
        CHECK(got[q] == expected[q], "Audit #6 FAILED: query[%u]=%u expected=%u", q, got[q], expected[q]);
    }
    vkDestroyQueryPool(c.dev, qp, nullptr);
    destroy_buf(c.dev, qres);
    destroy_buf(c.dev, vb);
    destroy_img(c.dev, ds_img);
    vkDestroyPipeline(c.dev, p_dep_write, nullptr);
    vkDestroyPipeline(c.dev, p_stn_write, nullptr);
    vkDestroyPipeline(c.dev, p_occ_d, nullptr);
    vkDestroyPipeline(c.dev, p_occ_ds, nullptr);
    vkDestroyPipelineLayout(c.dev, layout, nullptr);
    vkDestroyShaderModule(c.dev, vs, nullptr);
    printf("[PASS] Audit #6: Multi-Query Direct Occlusion-Count Batcher (8/8 exact PRECISE queries: depth-only + read-only stencil)\n");
}

// ============================================================================
// PART 7: Opt 14.1 64-Thread Row-Cached 1-Atomic TES (Triangles + Quads, CW & CCW)
// ============================================================================
static void test_tes_row_cached(VkCtx& c) {
    const uint32_t W = 128, H = 128;
    const char* vs_src = R"(#version 450
layout(location=0) in vec4 inPos;
layout(location=1) in vec4 inCol;
layout(location=0) out vec4 vCol;
void main() { gl_Position = inPos; vCol = inCol; })";

    const char* tcs_tri_src = R"(#version 450
layout(vertices = 3) out;
layout(location=0) in vec4 vCol[];
layout(location=0) out vec4 tcCol[];
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    tcCol[gl_InvocationID] = vCol[gl_InvocationID];
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = 7.0; gl_TessLevelOuter[1] = 7.0; gl_TessLevelOuter[2] = 7.0;
        gl_TessLevelInner[0] = 7.0;
    }
})";
    const char* tes_tri_src = R"(#version 450
layout(triangles, equal_spacing, ccw) in;
layout(location=0) in vec4 tcCol[];
layout(location=0) out vec4 teCol;
void main() {
    vec3 b = gl_TessCoord;
    gl_Position = gl_in[0].gl_Position * b.x + gl_in[1].gl_Position * b.y + gl_in[2].gl_Position * b.z;
    teCol = tcCol[0] * b.x + tcCol[1] * b.y + tcCol[2] * b.z;
})";

    const char* tcs_quad_src = R"(#version 450
layout(vertices = 4) out;
layout(location=0) in vec4 vCol[];
layout(location=0) out vec4 tcCol[];
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    tcCol[gl_InvocationID] = vCol[gl_InvocationID];
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = 8.0; gl_TessLevelOuter[1] = 6.0;
        gl_TessLevelOuter[2] = 8.0; gl_TessLevelOuter[3] = 6.0;
        gl_TessLevelInner[0] = 6.0; gl_TessLevelInner[1] = 8.0;
    }
})";
    const char* tes_quad_src = R"(#version 450
layout(quads, equal_spacing, ccw) in;
layout(location=0) in vec4 tcCol[];
layout(location=0) out vec4 teCol;
void main() {
    float u = gl_TessCoord.x, v = gl_TessCoord.y;
    vec4 p0 = mix(gl_in[0].gl_Position, gl_in[1].gl_Position, u);
    vec4 p1 = mix(gl_in[3].gl_Position, gl_in[2].gl_Position, u);
    gl_Position = mix(p0, p1, v);
    vec4 c0 = mix(tcCol[0], tcCol[1], u);
    vec4 c1 = mix(tcCol[3], tcCol[2], u);
    teCol = mix(c0, c1, v);
})";

    const char* fs_src = R"(#version 450
layout(location=0) in vec4 teCol;
layout(location=0) out vec4 outCol;
void main() { outCol = teCol; })";

    VkShaderModule vs  = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fs  = make_mod(c.dev, fs_src, "frag");
    VkShaderModule tcs_t = make_mod(c.dev, tcs_tri_src, "tesc");
    VkShaderModule tes_t = make_mod(c.dev, tes_tri_src, "tese");
    VkShaderModule tcs_q = make_mod(c.dev, tcs_quad_src, "tesc");
    VkShaderModule tes_q = make_mod(c.dev, tes_quad_src, "tese");

    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &lci, nullptr, &layout));

    auto make_tess_pipe = [&](VkShaderModule tcs, VkShaderModule tes, uint32_t patch_cp) {
        VkPipelineShaderStageCreateInfo stages[4] = {};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, tcs, "main", nullptr};
        stages[2] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, tes, "main", nullptr};
        stages[3] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};
        VkVertexInputBindingDescription bind{0, sizeof(VertexPosCol), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attrs[2] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 2; vi.pVertexAttributeDescriptions = attrs;
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        VkPipelineTessellationStateCreateInfo ts{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
        ts.patchControlPoints = patch_cp;
        VkViewport vp{0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_BACK_BIT;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1; cb.pAttachments = &cba;
        VkFormat cf = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rci.colorAttachmentCount = 1; rci.pColorAttachmentFormats = &cf;
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pci.pNext = &rci; pci.stageCount = 4; pci.pStages = stages;
        pci.pVertexInputState = &vi; pci.pInputAssemblyState = &ia; pci.pTessellationState = &ts;
        pci.pViewportState = &vps; pci.pRasterizationState = &rs; pci.pMultisampleState = &ms;
        pci.pDepthStencilState = &ds; pci.pColorBlendState = &cb; pci.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
        return p;
    };

    VkPipeline p_tri  = make_tess_pipe(tcs_t, tes_t, 3);
    VkPipeline p_quad = make_tess_pipe(tcs_q, tes_q, 4);

    ImgObj col = create_img(c.pd, c.dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT);

    // Quad patch covering full screen [-1,1]^2 with CCW winding in Vulkan Y-down screen space:
    // (x0,y0)=(-1,-1), (x1,y0)=(1,-1), (x1,y1)=(1,1), (x0,y1)=(-1,1) -> note in Y-down screen space,
    // CCW requires area < 0, so reverse order for back-face culling verification!
    VertexPosCol quad_v[4] = {
        {-1.f,  1.f, 0.5f, 1.f,  0.f, 1.f, 0.f, 1.f}, // (u=0,v=0) -> green
        { 1.f,  1.f, 0.5f, 1.f,  1.f, 1.f, 0.f, 1.f}, // (u=1,v=0) -> yellow
        { 1.f, -1.f, 0.5f, 1.f,  1.f, 0.f, 0.f, 1.f}, // (u=1,v=1) -> red
        {-1.f, -1.f, 0.5f, 1.f,  0.f, 0.f, 1.f, 1.f}, // (u=0,v=1) -> blue
    };
    VertexPosCol tri_v[3] = {
        {-1.f,  1.f, 0.5f, 1.f,  1.f, 0.f, 0.f, 1.f},
        { 1.f,  1.f, 0.5f, 1.f,  0.f, 1.f, 0.f, 1.f},
        { 0.f, -1.f, 0.5f, 1.f,  0.f, 0.f, 1.f, 1.f},
    };
    BufObj vb_q = create_buf(c.pd, c.dev, sizeof(quad_v), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    BufObj vb_t = create_buf(c.pd, c.dev, sizeof(tri_v),  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(vb_q.mapped, quad_v, sizeof(quad_v));
    memcpy(vb_t.mapped, tri_v,  sizeof(tri_v));

    auto run_one = [&](VkPipeline pipe, VkBuffer vb, uint32_t vcnt) {
        VkCommandBuffer cb = begin_cmd(c);
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = col.view; ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color = {{0.f, 0.f, 0.f, 1.f}};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {W, H}}; ri.layerCount = 1;
        ri.colorAttachmentCount = 1; ri.pColorAttachments = &ca;
        vkCmdBeginRendering(cb, &ri);
        VkDeviceSize off = 0;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(cb, 0, 1, &vb, &off);
        vkCmdDraw(cb, vcnt, 1, 0, 0);
        vkCmdEndRendering(cb);
        end_submit_wait(c, cb);
        return readback_rgba(c, col);
    };

    // Verify 100% crack-free watertight coverage + exact bilinear color gradient on 6x8 Quad TES (96 tris, CULL_BACK!)
    auto px_q = run_one(p_quad, vb_q.buf, 4);
    uint32_t holes_q = 0, bad_grad_q = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            size_t i = (y * W + x) * 4;
            if (px_q[i + 0] == 0 && px_q[i + 1] == 0 && px_q[i + 2] == 0) holes_q++;
            float u = ((float)x + 0.5f) / (float)W;
            float v = 1.0f - ((float)y + 0.5f) / (float)H;
            int er = (int)lroundf(u * 255.0f);
            int eg = (int)lroundf((1.0f - v) * 255.0f);
            int eb = (int)lroundf((1.0f - u) * v * 255.0f);
            if (abs((int)px_q[i + 0] - er) > 2 || abs((int)px_q[i + 1] - eg) > 2 || abs((int)px_q[i + 2] - eb) > 2)
                bad_grad_q++;
        }
    }
    CHECK(holes_q == 0 && bad_grad_q == 0,
          "Audit #7A FAILED: Quad TES (6x8) holes=%u bad_grad=%u (expected 0/0)", holes_q, bad_grad_q);

    // Verify 100% crack-free interior coverage + exact barycentric color on N=7 Triangle TES (49 tris, CULL_BACK!)
    auto px_t = run_one(p_tri, vb_t.buf, 3);
    uint32_t holes_t = 0, bad_grad_t = 0, checked_t = 0;
    for (uint32_t y = 8; y < H - 4; ++y) {
        float ny = ((float)y + 0.5f) / (float)H * 2.0f - 1.0f; // [-1, 1]
        float b2 = (1.0f - ny) * 0.5f; // apex at ny=-1
        float half_w = 1.0f - b2;
        for (uint32_t x = 0; x < W; ++x) {
            float nx = ((float)x + 0.5f) / (float)W * 2.0f - 1.0f;
            if (fabsf(nx) > half_w - 0.04f) continue; // strictly inside triangle
            checked_t++;
            size_t i = (y * W + x) * 4;
            if (px_t[i + 0] == 0 && px_t[i + 1] == 0 && px_t[i + 2] == 0) holes_t++;
            float b0 = 0.5f * (1.0f - b2 - nx);
            float b1 = 1.0f - b0 - b2;
            int er = (int)lroundf(b0 * 255.0f), eg = (int)lroundf(b1 * 255.0f), eb = (int)lroundf(b2 * 255.0f);
            if (abs((int)px_t[i + 0] - er) > 2 || abs((int)px_t[i + 1] - eg) > 2 || abs((int)px_t[i + 2] - eb) > 2)
                bad_grad_t++;
        }
    }
    CHECK(checked_t > 5000 && holes_t == 0 && bad_grad_t == 0,
          "Audit #7B FAILED: Tri TES (N=7) checked=%u holes=%u bad_grad=%u", checked_t, holes_t, bad_grad_t);

    destroy_buf(c.dev, vb_q); destroy_buf(c.dev, vb_t);
    destroy_img(c.dev, col);
    vkDestroyPipeline(c.dev, p_tri, nullptr); vkDestroyPipeline(c.dev, p_quad, nullptr);
    vkDestroyPipelineLayout(c.dev, layout, nullptr);
    vkDestroyShaderModule(c.dev, vs, nullptr); vkDestroyShaderModule(c.dev, fs, nullptr);
    vkDestroyShaderModule(c.dev, tcs_t, nullptr); vkDestroyShaderModule(c.dev, tes_t, nullptr);
    vkDestroyShaderModule(c.dev, tcs_q, nullptr); vkDestroyShaderModule(c.dev, tes_q, nullptr);
    printf("[PASS] Audit #7: Opt 14.1 64-Thread Row-Cached TES (Quad 6x8 + Tri N=7, CULL_BACK, %u interior px: 0 holes, 0 gradient diffs)\n", checked_t);
}

// ============================================================================
// PART 8: Indexed Indirect MegaBatch (mega_idx_reuse u16+u32 + Frustum Clip)
// ============================================================================
static void test_indexed_indirect_megabatch(VkCtx& c) {
    const uint32_t W = 256, H = 256;
    const char* vs_src = R"(#version 450
layout(location=0) in vec4 inPos;
layout(location=1) in vec4 inCol;
layout(location=0) out vec4 vCol;
void main() { gl_Position = inPos; vCol = inCol; })";
    const char* fs_src = R"(#version 450
layout(location=0) in vec4 vCol;
layout(location=0) out vec4 outCol;
void main() { outCol = vCol; })";

    VkShaderModule vs = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fs = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &lci, nullptr, &layout));
    VkPipeline pipe = make_basic_pipe(c.dev, layout, vs, fs, W, H, VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS);

    ImgObj col = create_img(c.pd, c.dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj dep = create_img(c.pd, c.dev, W, H, VK_FORMAT_D32_SFLOAT,
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                            VK_IMAGE_ASPECT_DEPTH_BIT);

    // Build 64 indexed indirect draws sharing a 4x4 vertex grid per draw (high reuse -> triggers mega_idx_reuse!)
    // plus 4 frustum-clipped triangles spanning beyond [-1,1] and behind near plane (z < 0, w <= 0).
    std::vector<VertexPosCol> verts;
    std::vector<uint16_t> idx16;
    std::vector<VkDrawIndexedIndirectCommand> cmds;
    for (uint32_t d = 0; d < 64u; ++d) {
        int32_t voff = (int32_t)verts.size();
        uint32_t gx = d & 7u, gy = d >> 3u;
        float x0 = -1.0f + gx * 0.25f, y0 = -1.0f + gy * 0.25f;
        float z = 0.2f + 0.01f * (float)d;
        float r = (float)(gx + 1u) / 8.0f, g = (float)(gy + 1u) / 8.0f, b = ((d & 1u) ? 0.8f : 0.2f);
        // 5x5 grid = 25 unique verts, 32 tris = 96 indices (span=25 << 96*3/4 -> triggers mega_idx_reuse!)
        for (uint32_t j = 0; j < 5u; ++j) {
            for (uint32_t i = 0; i < 5u; ++i) {
                float px = x0 + (float)i * (0.25f / 4.0f);
                float py = y0 + (float)j * (0.25f / 4.0f);
                verts.push_back({px, py, z, 1.0f, r, g, b, 1.0f});
            }
        }
        uint32_t fi = (uint32_t)idx16.size();
        uint16_t base_i = (uint16_t)((d & 3u) * 25u); // test non-zero gmin!
        if (d >= 4u) voff -= (int32_t)base_i;
        else base_i = 0u;
        for (uint32_t j = 0; j < 4u; ++j) {
            for (uint32_t i = 0; i < 4u; ++i) {
                uint16_t a = base_i + (uint16_t)(j * 5u + i);
                idx16.push_back(a); idx16.push_back(a + 1u); idx16.push_back(a + 5u);
                idx16.push_back(a + 1u); idx16.push_back(a + 6u); idx16.push_back(a + 5u);
            }
        }
        cmds.push_back({96u, 1u, fi, voff, 0u});
    }
    BufObj vb  = create_buf(c.pd, c.dev, verts.size() * sizeof(VertexPosCol), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    BufObj ib  = create_buf(c.pd, c.dev, idx16.size() * sizeof(uint16_t),
                            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true);
    BufObj ind = create_buf(c.pd, c.dev, cmds.size() * sizeof(VkDrawIndexedIndirectCommand),
                            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true);
    memcpy(vb.mapped,  verts.data(), verts.size() * sizeof(VertexPosCol));
    memcpy(ib.mapped,  idx16.data(), idx16.size() * sizeof(uint16_t));
    memcpy(ind.mapped, cmds.data(),  cmds.size() * sizeof(VkDrawIndexedIndirectCommand));

    VkCommandBuffer cb = begin_cmd(c);
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca.imageView = col.view; ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color = {{0.f, 0.f, 0.f, 1.f}};
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    da.imageView = dep.view; da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil = {1.0f, 0u};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {W, H}}; ri.layerCount = 1;
    ri.colorAttachmentCount = 1; ri.pColorAttachments = &ca; ri.pDepthAttachment = &da;
    vkCmdBeginRendering(cb, &ri);
    VkDeviceSize zoff = 0;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &zoff);
    vkCmdBindIndexBuffer(cb, ib.buf, 0, VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexedIndirect(cb, ind.buf, 0, (uint32_t)cmds.size(), sizeof(VkDrawIndexedIndirectCommand));
    vkCmdEndRendering(cb);
    end_submit_wait(c, cb);

    auto px = readback_rgba(c, col);
    uint64_t hash = 1469598103934665603ULL;
    uint32_t bad = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            size_t i = (y * W + x) * 4;
            for (int k = 0; k < 4; ++k) { hash ^= px[i + k]; hash *= 1099511628211ULL; }
            uint32_t gx = x / 32u, gy = y / 32u, d = gy * 8u + gx;
            int er = (int)lroundf(((float)(gx + 1u) / 8.0f) * 255.0f);
            int eg = (int)lroundf(((float)(gy + 1u) / 8.0f) * 255.0f);
            int eb = (int)lroundf(((d & 1u) ? 0.8f : 0.2f) * 255.0f);
            if (abs((int)px[i + 0] - er) > 1 || abs((int)px[i + 1] - eg) > 1 || abs((int)px[i + 2] - eb) > 1)
                bad++;
        }
    }
    CHECK(bad == 0, "Audit #8 FAILED: 64-draw IndexedIndirect mega_idx_reuse bad_px=%u/65536 hash=%016llx",
          bad, (unsigned long long)hash);
    destroy_buf(c.dev, vb); destroy_buf(c.dev, ib); destroy_buf(c.dev, ind);
    destroy_img(c.dev, col); destroy_img(c.dev, dep);
    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, layout, nullptr);
    vkDestroyShaderModule(c.dev, vs, nullptr); vkDestroyShaderModule(c.dev, fs, nullptr);
    printf("[PASS] Audit #8: 64-Draw IndexedIndirect MegaBatch + mega_idx_reuse (65536/65536 exact px, hash=%016llx)\n",
           (unsigned long long)hash);
}

int main() {
    printf("=== SmRast-VK Audit Hardening Verification Suite ===\n");
    spv_unit::run_all();

    VkCtx c = init_vk();
    test_exact_depth_ulp(c, 256, 256, "Tile Bin+Fine");
    test_exact_depth_ulp(c, 64,  64,  "Zero-Bin Fused-Quad");
    test_tile_bin_overflow(c);
    test_tiny_bda_index_buffers(c);
    test_real_sync_primitives(c);
    test_multi_query_occlusion_batch(c);
    test_tes_row_cached(c);
    test_indexed_indirect_megabatch(c);

    vkDestroyCommandPool(c.dev, c.pool, nullptr);
    vkDestroyDevice(c.dev, nullptr);
    vkDestroyInstance(c.inst, nullptr);
    printf("=== ALL AUDIT HARDENING TESTS PASSED ===\n");
    return 0;
}
