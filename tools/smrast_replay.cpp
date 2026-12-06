// Standalone offline SmRast Call-Log v2 (.smcl / .smcl.zst) verifier & 100% Vulkan Replayer
// Usage:
//   smrast_replay <calllog_dir> [--verify] [--vk-check /path/to/libvulkan_smrast.so]
//                               [--render <out_png_dir> --icd /path/to/libvulkan_smrast.so [--max-frames N]]
//
// Reconstructs all Vulkan objects from <dir>/init.smcl.zst + <pool>, applies per-frame XOR-deltas
// directly into mapped HOST_VISIBLE memory, replays full SmSecCmd streams through libvulkan_smrast.so
// completely WITHOUT the game executable, and dumps rendered frames as lossless PNGs!

#include "smrast_calllog.h"
#include "smrast_seccmd.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <dirent.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#include <sys/stat.h>

namespace {

using PfnZstdDecompress  = size_t(*)(void*, size_t, const void*, size_t);
using PfnZstdContentSize = unsigned long long(*)(const void*, size_t);
using PfnZstdIsErr       = unsigned(*)(size_t);

struct ZstdDec {
    void* lib = nullptr;
    PfnZstdDecompress decompress = nullptr;
    PfnZstdContentSize content_size = nullptr;
    PfnZstdIsErr is_err = nullptr;
    bool init() {
        lib = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return false;
        decompress   = (PfnZstdDecompress)dlsym(lib, "ZSTD_decompress");
        content_size = (PfnZstdContentSize)dlsym(lib, "ZSTD_getFrameContentSize");
        is_err       = (PfnZstdIsErr)dlsym(lib, "ZSTD_isError");
        return decompress && content_size && is_err;
    }
    bool read_file(const std::string& path, std::vector<uint8_t>& out) const {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0) { fclose(f); return false; }
        std::vector<uint8_t> raw((size_t)sz);
        if (fread(raw.data(), 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return false; }
        fclose(f);
        bool is_zst = (raw.size() >= 4 && raw[0] == 0x28 && raw[1] == 0xB5 && raw[2] == 0x2F && raw[3] == 0xFD);
        if (!is_zst) { out = std::move(raw); return true; }
        if (!decompress) return false;
        unsigned long long dsz = content_size(raw.data(), raw.size());
        if (dsz == (unsigned long long)-1 || dsz == (unsigned long long)-2 || dsz > 512ull * 1024ull * 1024ull) {
            return false;
        }
        out.resize((size_t)dsz);
        size_t res = decompress(out.data(), out.size(), raw.data(), raw.size());
        if (is_err(res) || res != out.size()) return false;
        return true;
    }
};

struct Cursor {
    const uint8_t* p = nullptr;
    size_t len = 0;
    size_t off = 0;
    bool ok = true;
    bool need(size_t n) { if (off + n > len) { ok = false; return false; } return true; }
    uint8_t u8()   { if (!need(1)) return 0; return p[off++]; }
    uint32_t u32() { if (!need(4)) return 0; uint32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; }
    int32_t i32()  { if (!need(4)) return 0; int32_t v;  std::memcpy(&v, p + off, 4); off += 4; return v; }
    uint64_t u64() { if (!need(8)) return 0; uint64_t v; std::memcpy(&v, p + off, 8); off += 8; return v; }
    const uint8_t* bytes(size_t n) { if (!need(n)) return nullptr; const uint8_t* r = p + off; off += n; return r; }
    std::string str() {
        uint32_t n = u32();
        const uint8_t* s = bytes(n);
        return (s && n) ? std::string(reinterpret_cast<const char*>(s), n) : std::string();
    }
    template<typename T> bool pod(T& dst) {
        const uint8_t* b = bytes(sizeof(T));
        if (!b) return false;
        std::memcpy(&dst, b, sizeof(T));
        return true;
    }
};

static std::string find_pool_file(const std::string& pool_dir, uint64_t h0, uint64_t h1, const char* ext) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%016llx%016llx.%s.zst", pool_dir.c_str(), (unsigned long long)h0, (unsigned long long)h1, ext);
    struct stat st{};
    if (stat(p, &st) == 0) return p;
    snprintf(p, sizeof(p), "%s/%016llx%016llx.%s", pool_dir.c_str(), (unsigned long long)h0, (unsigned long long)h1, ext);
    if (stat(p, &st) == 0) return p;
    return {};
}

// Minimal uncompressed PPM writer (zero zlib dependency; trivially converted to PNG/MP4 or read directly!)
static bool write_ppm(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba, bool is_bgra) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    std::vector<uint8_t> row(w * 3);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* s = rgba + (size_t)y * w * 4;
        for (uint32_t x = 0; x < w; ++x) {
            if (is_bgra) {
                row[x * 3 + 0] = s[x * 4 + 2];
                row[x * 3 + 1] = s[x * 4 + 1];
                row[x * 3 + 2] = s[x * 4 + 0];
            } else {
                row[x * 3 + 0] = s[x * 4 + 0];
                row[x * 3 + 1] = s[x * 4 + 1];
                row[x * 3 + 2] = s[x * 4 + 2];
            }
        }
        fwrite(row.data(), 1, row.size(), f);
    }
    fclose(f);
    return true;
}

// =============================================================================
// Full Standalone Vulkan Replay Engine (loads libvulkan_smrast.so directly)
// =============================================================================
struct VkReplayEngine {
    void* lib = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> dp_list;

    // Dummy null-descriptor fallbacks (matches DXVK VK_EXT_robustness2 nullDescriptor safely!)
    VkBuffer dummy_buf = VK_NULL_HANDLE;
    VkDeviceMemory dummy_buf_mem = VK_NULL_HANDLE;
    VkBufferView dummy_bview = VK_NULL_HANDLE;
    VkImage dummy_img = VK_NULL_HANDLE;
    VkDeviceMemory dummy_img_mem = VK_NULL_HANDLE;
    VkImageView dummy_view = VK_NULL_HANDLE;
    VkSampler dummy_samp = VK_NULL_HANDLE;

    // Readback staging buffer
    VkBuffer rb_buf = VK_NULL_HANDLE;
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    uint8_t* rb_ptr = nullptr;
    VkDeviceSize rb_cap = 0;

    bool has_bda = false;
    bool has_sync2 = false;
    bool has_custom_border = false;
    bool has_min_lod = false;
    bool has_sliced_3d = false;
    bool has_vdiv = false;
    bool has_dclip = false;
    bool has_dcc = false;
    bool has_pvert = false;
    bool has_line_rast = false;
    uint32_t qf_idx = 0;

    // Vulkan function pointers
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
#define DECL_VK(n) PFN_vk##n n = nullptr
    DECL_VK(CreateInstance); DECL_VK(DestroyInstance); DECL_VK(EnumeratePhysicalDevices);
    DECL_VK(GetPhysicalDeviceMemoryProperties); DECL_VK(GetPhysicalDeviceQueueFamilyProperties);
    DECL_VK(GetPhysicalDeviceFeatures); DECL_VK(GetPhysicalDeviceFeatures2);
    DECL_VK(EnumerateDeviceExtensionProperties); DECL_VK(CreateDevice); DECL_VK(DestroyDevice);
    DECL_VK(GetDeviceQueue); DECL_VK(QueueSubmit); DECL_VK(QueueWaitIdle);
    DECL_VK(CreateCommandPool); DECL_VK(DestroyCommandPool); DECL_VK(AllocateCommandBuffers);
    DECL_VK(ResetCommandBuffer); DECL_VK(BeginCommandBuffer); DECL_VK(EndCommandBuffer);
    DECL_VK(AllocateMemory); DECL_VK(FreeMemory); DECL_VK(MapMemory); DECL_VK(UnmapMemory);
    DECL_VK(CreateBuffer); DECL_VK(BindBufferMemory); DECL_VK(GetBufferMemoryRequirements);
    DECL_VK(GetBufferDeviceAddress);
    DECL_VK(CreateImage); DECL_VK(BindImageMemory); DECL_VK(GetImageMemoryRequirements);
    DECL_VK(CreateImageView); DECL_VK(CreateBufferView); DECL_VK(CreateSampler); DECL_VK(CreateShaderModule);
    DECL_VK(CreateDescriptorSetLayout); DECL_VK(CreatePipelineLayout);
    DECL_VK(CreateRenderPass); DECL_VK(CreateFramebuffer);
    DECL_VK(CreateGraphicsPipelines); DECL_VK(CreateComputePipelines);
    DECL_VK(CreateDescriptorPool); DECL_VK(AllocateDescriptorSets); DECL_VK(UpdateDescriptorSets);
    DECL_VK(CmdBindPipeline); DECL_VK(CmdBindDescriptorSets); DECL_VK(CmdPushConstants);
    DECL_VK(CmdPushDescriptorSetKHR); DECL_VK(CmdBindVertexBuffers2);
    DECL_VK(CmdSetViewport); DECL_VK(CmdSetScissor); DECL_VK(CmdSetLineWidth);
    DECL_VK(CmdSetViewportWithCount); DECL_VK(CmdSetScissorWithCount);
    DECL_VK(CmdSetLineStippleEXT);
    DECL_VK(CmdSetDepthBias); DECL_VK(CmdSetBlendConstants); DECL_VK(CmdSetDepthBounds);
    DECL_VK(CmdSetStencilCompareMask); DECL_VK(CmdSetStencilWriteMask); DECL_VK(CmdSetStencilReference);
    DECL_VK(CmdBindVertexBuffers); DECL_VK(CmdBindIndexBuffer);
    DECL_VK(CmdDraw); DECL_VK(CmdDrawIndexed); DECL_VK(CmdDrawIndirect); DECL_VK(CmdDrawIndexedIndirect);
    DECL_VK(CmdDispatch); DECL_VK(CmdDispatchIndirect);
    DECL_VK(CmdBeginRenderPass); DECL_VK(CmdEndRenderPass);
    DECL_VK(CmdBeginRendering); DECL_VK(CmdEndRendering);
    DECL_VK(CmdPipelineBarrier); DECL_VK(CmdPipelineBarrier2);
    DECL_VK(CmdCopyBuffer); DECL_VK(CmdCopyBufferToImage);
    DECL_VK(CmdCopyImage); DECL_VK(CmdResolveImage);
    DECL_VK(CmdCopyImageToBuffer); DECL_VK(CmdFillBuffer); DECL_VK(CmdUpdateBuffer);
    DECL_VK(CmdClearAttachments); DECL_VK(CmdClearColorImage); DECL_VK(CmdClearDepthStencilImage);
    DECL_VK(CmdBlitImage);
    DECL_VK(CmdSetCullMode); DECL_VK(CmdSetFrontFace); DECL_VK(CmdSetPrimitiveTopology);
    DECL_VK(CmdSetDepthTestEnable); DECL_VK(CmdSetDepthWriteEnable); DECL_VK(CmdSetDepthCompareOp);
    DECL_VK(CmdSetDepthBoundsTestEnable); DECL_VK(CmdSetStencilTestEnable); DECL_VK(CmdSetStencilOp);
    DECL_VK(CmdSetDepthBiasEnable); DECL_VK(CmdSetRasterizerDiscardEnable); DECL_VK(CmdSetPrimitiveRestartEnable);
#undef DECL_VK

    // Recorded handle -> Live handle maps
    std::unordered_map<uint64_t, VkDeviceMemory> mems;
    std::unordered_map<uint64_t, uint8_t*> mapped_ptrs;
    std::unordered_map<uint64_t, VkDeviceSize> mem_sizes;
    std::unordered_map<uint64_t, uint32_t> mem_mtis;
    std::unordered_map<uint64_t, VkBuffer> bufs;
    std::unordered_map<uint64_t, VkDeviceSize> buf_sizes;
    std::unordered_map<uint64_t, VkImage> imgs;
    std::unordered_map<uint64_t, VkImageCreateFlags> img_flags;
    std::unordered_map<uint64_t, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> mem_img_ranges;
    uint64_t stat_img_ovl_dedicated = 0;
    std::unordered_map<uint64_t, VkImageView> views;
    std::unordered_map<uint64_t, VkBufferView> bviews;
    std::unordered_map<uint64_t, VkSampler> samps;
    std::unordered_map<uint64_t, VkShaderModule> mods;
    std::unordered_map<uint64_t, VkShaderModule> inline_mods;
    std::unordered_map<uint64_t, VkDescriptorSetLayout> dsls;
    std::unordered_map<uint64_t, VkPipelineLayout> pls;
    std::unordered_map<uint64_t, VkRenderPass> rps;
    std::unordered_map<uint64_t, VkFramebuffer> fbs;
    std::unordered_map<uint64_t, VkPipeline> pipes;
    std::unordered_map<uint64_t, VkDescriptorSet> dss;
    std::unordered_map<uint64_t, std::vector<uint8_t>> cb_cache;
    std::unordered_map<VkImage, VkImageLayout> img_layouts;

    // Cross-GPU BDA relocation table ([rec_start, rec_end) -> live_start)
    struct BdaRange { uint64_t rec_start, rec_end, live_start; };
    std::vector<BdaRange> bda_ranges;
    uint64_t bda_min_rec = UINT64_MAX, bda_max_rec = 0;

    void register_bda(uint64_t rec_bda, uint64_t sz, uint64_t live_bda) {
        if (rec_bda == 0 || live_bda == 0) return;
        uint64_t eff_sz = sz ? sz : 65536ull;
        uint64_t rec_end = rec_bda + eff_sz;
        for (auto& r : bda_ranges) {
            if (r.rec_start == rec_bda) {
                r.rec_end = std::max(r.rec_end, rec_end);
                r.live_start = live_bda;
                bda_max_rec = std::max(bda_max_rec, r.rec_end);
                return;
            }
        }
        bda_ranges.push_back({rec_bda, rec_end, live_bda});
        bda_min_rec = std::min(bda_min_rec, rec_bda);
        bda_max_rec = std::max(bda_max_rec, rec_end);
    }

    void relocate_bda_bytes(uint8_t* data, size_t len) const {
        if (bda_ranges.empty() || len < 8) return;
        for (size_t off = 0; off + 8 <= len; off += 4) {
            uint64_t v = 0;
            std::memcpy(&v, data + off, 8);
            if (v < bda_min_rec || v >= bda_max_rec) continue;
            for (const auto& r : bda_ranges) {
                if (v >= r.rec_start && v < r.rec_end) {
                    uint64_t nv = r.live_start + (v - r.rec_start);
                    std::memcpy(data + off, &nv, 8);
                    off += 4; // skip high half of relocated u64
                    break;
                }
            }
        }
    }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if (bits & (1u << i)) return i;
        }
        return 0u;
    }

    bool init(const std::string& icd_path) {
        setenv("SMRAST_NO_COND_RENDER", "1", 0);
        lib = dlopen(icd_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "[replay] dlopen(%s) failed: %s\n", icd_path.c_str(), dlerror()); return false; }
        gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
        if (!gipa) gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
        if (!gipa) return false;
        CreateInstance = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
        if (!CreateInstance) return false;

        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "smrast_replay", 1, "smrast", 1, VK_API_VERSION_1_3};
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
        if (CreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

#define LOAD_I(n) n = (PFN_vk##n)gipa(inst, "vk" #n)
        LOAD_I(DestroyInstance); LOAD_I(EnumeratePhysicalDevices);
        LOAD_I(GetPhysicalDeviceMemoryProperties); LOAD_I(GetPhysicalDeviceQueueFamilyProperties);
        LOAD_I(GetPhysicalDeviceFeatures); LOAD_I(GetPhysicalDeviceFeatures2);
        LOAD_I(EnumerateDeviceExtensionProperties); LOAD_I(CreateDevice);
        gdpa = (PFN_vkGetDeviceProcAddr)gipa(inst, "vkGetDeviceProcAddr");
#undef LOAD_I
        uint32_t pdc = 0;
        if (EnumeratePhysicalDevices(inst, &pdc, nullptr) != VK_SUCCESS || pdc == 0) return false;
        std::vector<VkPhysicalDevice> pds(pdc);
        if (EnumeratePhysicalDevices(inst, &pdc, pds.data()) != VK_SUCCESS || pdc == 0) return false;
        pd = pds[0];
        GetPhysicalDeviceMemoryProperties(pd, &mem_props);

        qf_idx = 0;
        if (GetPhysicalDeviceQueueFamilyProperties) {
            uint32_t qfc = 0;
            GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, nullptr);
            std::vector<VkQueueFamilyProperties> qfps(qfc);
            if (qfc) {
                GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfps.data());
                for (uint32_t i = 0; i < qfc; ++i) {
                    if ((qfps[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                        (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                        qf_idx = i;
                        break;
                    }
                }
            }
        }

        // Auto-negotiate all supported DXVK 2.x device extensions & Vulkan 1.3 features
        // so replay works identically on BOTH libvulkan_smrast.so AND Native Hardware Vulkan ICDs!
        std::unordered_set<std::string> avail_exts;
        if (EnumerateDeviceExtensionProperties) {
            uint32_t ec = 0;
            if (EnumerateDeviceExtensionProperties(pd, nullptr, &ec, nullptr) == VK_SUCCESS && ec > 0) {
                std::vector<VkExtensionProperties> eps(ec);
                if (EnumerateDeviceExtensionProperties(pd, nullptr, &ec, eps.data()) == VK_SUCCESS) {
                    for (const auto& e : eps) avail_exts.insert(e.extensionName);
                }
            }
        }
        const char* want_exts[] = {
            VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
            VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
            VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME,
            VK_EXT_IMAGE_SLICED_VIEW_OF_3D_EXTENSION_NAME,
            VK_EXT_ROBUSTNESS_2_EXTENSION_NAME,
            VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME,
            VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME,
            VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME,
            VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME,
            VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME,
            VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME,
            VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME,
            VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
            VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
            VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME,
            VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME,
            VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
        };
        std::vector<const char*> en_exts;
        for (const char* e : want_exts) {
            if (avail_exts.count(e)) en_exts.push_back(e);
        }
        has_custom_border = avail_exts.count(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME) != 0;
        has_min_lod       = avail_exts.count(VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME) != 0;
        has_sliced_3d     = avail_exts.count(VK_EXT_IMAGE_SLICED_VIEW_OF_3D_EXTENSION_NAME) != 0;
        has_vdiv          = avail_exts.count(VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME) != 0;
        has_dclip         = avail_exts.count(VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME) != 0;
        has_dcc           = avail_exts.count(VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME) != 0;
        has_pvert         = avail_exts.count(VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME) != 0;
        has_line_rast     = avail_exts.count(VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME) != 0;

        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceCustomBorderColorFeaturesEXT f_cbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
        VkPhysicalDeviceImageViewMinLodFeaturesEXT f_ml{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT};
        VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT f_sl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT};
        VkPhysicalDeviceRobustness2FeaturesEXT f_rob2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
        VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT f_vd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT};
        VkPhysicalDeviceDepthClipEnableFeaturesEXT f_dc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT};
        VkPhysicalDeviceDepthClipControlFeaturesEXT f_dcc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
        VkPhysicalDeviceProvokingVertexFeaturesEXT f_pv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT};
        VkPhysicalDeviceLineRasterizationFeaturesEXT f_lr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT};
        VkPhysicalDeviceTransformFeedbackFeaturesEXT f_tf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};

        void* f2_tail = nullptr;
        auto chain_f = [&](void* s) {
            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(f2_tail);
            f2_tail = s;
        };
        if (GetPhysicalDeviceFeatures2) {
            chain_f(&f11); chain_f(&f12); chain_f(&f13);
            if (has_custom_border) chain_f(&f_cbc);
            if (has_min_lod) chain_f(&f_ml);
            if (has_sliced_3d) chain_f(&f_sl);
            if (avail_exts.count(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME)) chain_f(&f_rob2);
            if (has_vdiv) chain_f(&f_vd);
            if (has_dclip) chain_f(&f_dc);
            if (has_dcc) chain_f(&f_dcc);
            if (has_pvert) chain_f(&f_pv);
            if (has_line_rast) chain_f(&f_lr);
            if (avail_exts.count(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME)) chain_f(&f_tf);
            f2.pNext = f2_tail;
            GetPhysicalDeviceFeatures2(pd, &f2);
            // Disable optional features we never need (avoid protected queue / capture-replay requirements)
            f11.protectedMemory = VK_FALSE;
            f12.bufferDeviceAddressCaptureReplay = VK_FALSE;
            f12.bufferDeviceAddressMultiDevice = VK_FALSE;
            f13.privateData = VK_FALSE;
            f2.features.robustBufferAccess = VK_FALSE; // avoid unnecessary perf overhead
            has_bda = (f12.bufferDeviceAddress == VK_TRUE);
            has_sync2 = (f13.synchronization2 == VK_TRUE);
            has_custom_border = has_custom_border && (f_cbc.customBorderColors == VK_TRUE);
            has_min_lod = has_min_lod && (f_ml.minLod == VK_TRUE);
            has_sliced_3d = has_sliced_3d && (f_sl.imageSlicedViewOf3D == VK_TRUE);
            has_vdiv = has_vdiv && (f_vd.vertexAttributeInstanceRateDivisor == VK_TRUE);
            has_dclip = has_dclip && (f_dc.depthClipEnable == VK_TRUE);
            has_dcc = has_dcc && (f_dcc.depthClipControl == VK_TRUE);
            has_pvert = has_pvert && (f_pv.provokingVertexLast == VK_TRUE);
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf_idx, 1, &prio};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, GetPhysicalDeviceFeatures2 ? (void*)&f2 : nullptr, 0,
            1, &qci, 0, nullptr, (uint32_t)en_exts.size(), en_exts.empty() ? nullptr : en_exts.data(), nullptr};
        VkResult dr = CreateDevice(pd, &dci, nullptr, &dev);
        if (dr != VK_SUCCESS) {
            fprintf(stderr, "[replay] CreateDevice failed (r=%d), retrying minimal device...\n", (int)dr);
            VkDeviceCreateInfo dci_min{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
            if (CreateDevice(pd, &dci_min, nullptr, &dev) != VK_SUCCESS) return false;
            has_bda = false; has_sync2 = false;
        }

#define LOAD_D(n) n = (PFN_vk##n)gdpa(dev, "vk" #n)
        LOAD_D(DestroyDevice); LOAD_D(GetDeviceQueue); LOAD_D(QueueSubmit); LOAD_D(QueueWaitIdle);
        LOAD_D(CreateCommandPool); LOAD_D(DestroyCommandPool); LOAD_D(AllocateCommandBuffers);
        LOAD_D(ResetCommandBuffer); LOAD_D(BeginCommandBuffer); LOAD_D(EndCommandBuffer);
        LOAD_D(AllocateMemory); LOAD_D(FreeMemory); LOAD_D(MapMemory); LOAD_D(UnmapMemory);
        LOAD_D(CreateBuffer);
        LOAD_D(BindBufferMemory); LOAD_D(GetBufferMemoryRequirements); LOAD_D(GetBufferDeviceAddress);
        if (!GetBufferDeviceAddress) GetBufferDeviceAddress = (PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddressKHR");
        LOAD_D(CreateImage); LOAD_D(BindImageMemory); LOAD_D(GetImageMemoryRequirements);
        LOAD_D(CreateImageView); LOAD_D(CreateBufferView); LOAD_D(CreateSampler); LOAD_D(CreateShaderModule);
        LOAD_D(CreateDescriptorSetLayout); LOAD_D(CreatePipelineLayout);
        LOAD_D(CreateRenderPass); LOAD_D(CreateFramebuffer);
        LOAD_D(CreateGraphicsPipelines); LOAD_D(CreateComputePipelines);
        LOAD_D(CreateDescriptorPool); LOAD_D(AllocateDescriptorSets); LOAD_D(UpdateDescriptorSets);
        LOAD_D(CmdBindPipeline); LOAD_D(CmdBindDescriptorSets); LOAD_D(CmdPushConstants);
        LOAD_D(CmdPushDescriptorSetKHR); LOAD_D(CmdBindVertexBuffers2);
        LOAD_D(CmdSetViewport); LOAD_D(CmdSetScissor); LOAD_D(CmdSetLineWidth);
        LOAD_D(CmdSetViewportWithCount);
        if (!CmdSetViewportWithCount) CmdSetViewportWithCount = (PFN_vkCmdSetViewportWithCount)gdpa(dev, "vkCmdSetViewportWithCountEXT");
        LOAD_D(CmdSetScissorWithCount);
        if (!CmdSetScissorWithCount) CmdSetScissorWithCount = (PFN_vkCmdSetScissorWithCount)gdpa(dev, "vkCmdSetScissorWithCountEXT");
        LOAD_D(CmdSetLineStippleEXT);
        if (!CmdSetLineStippleEXT) CmdSetLineStippleEXT = (PFN_vkCmdSetLineStippleEXT)gdpa(dev, "vkCmdSetLineStippleKHR");
        LOAD_D(CmdSetDepthBias); LOAD_D(CmdSetBlendConstants); LOAD_D(CmdSetDepthBounds);
        LOAD_D(CmdSetStencilCompareMask); LOAD_D(CmdSetStencilWriteMask); LOAD_D(CmdSetStencilReference);
        LOAD_D(CmdBindVertexBuffers); LOAD_D(CmdBindIndexBuffer);
        LOAD_D(CmdDraw); LOAD_D(CmdDrawIndexed); LOAD_D(CmdDrawIndirect); LOAD_D(CmdDrawIndexedIndirect);
        LOAD_D(CmdDispatch); LOAD_D(CmdDispatchIndirect);
        LOAD_D(CmdBeginRenderPass); LOAD_D(CmdEndRenderPass);
        LOAD_D(CmdBeginRendering); LOAD_D(CmdEndRendering);
        if (!CmdBeginRendering) CmdBeginRendering = (PFN_vkCmdBeginRendering)gdpa(dev, "vkCmdBeginRenderingKHR");
        if (!CmdEndRendering) CmdEndRendering = (PFN_vkCmdEndRendering)gdpa(dev, "vkCmdEndRenderingKHR");
        LOAD_D(CmdPipelineBarrier); LOAD_D(CmdPipelineBarrier2);
        if (!CmdPipelineBarrier2) CmdPipelineBarrier2 = (PFN_vkCmdPipelineBarrier2)gdpa(dev, "vkCmdPipelineBarrier2KHR");
        LOAD_D(CmdCopyBuffer); LOAD_D(CmdCopyBufferToImage);
        LOAD_D(CmdCopyImage); LOAD_D(CmdResolveImage);
        LOAD_D(CmdCopyImageToBuffer); LOAD_D(CmdFillBuffer); LOAD_D(CmdUpdateBuffer);
        LOAD_D(CmdClearAttachments); LOAD_D(CmdClearColorImage); LOAD_D(CmdClearDepthStencilImage);
        LOAD_D(CmdBlitImage);
        LOAD_D(CmdSetCullMode); LOAD_D(CmdSetFrontFace); LOAD_D(CmdSetPrimitiveTopology);
        LOAD_D(CmdSetDepthTestEnable); LOAD_D(CmdSetDepthWriteEnable); LOAD_D(CmdSetDepthCompareOp);
        LOAD_D(CmdSetDepthBoundsTestEnable); LOAD_D(CmdSetStencilTestEnable); LOAD_D(CmdSetStencilOp);
        LOAD_D(CmdSetDepthBiasEnable); LOAD_D(CmdSetRasterizerDiscardEnable); LOAD_D(CmdSetPrimitiveRestartEnable);
#undef LOAD_D
        GetDeviceQueue(dev, qf_idx, 0, &q);
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf_idx};
        if (CreateCommandPool(dev, &cpci, nullptr, &cp) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (AllocateCommandBuffers(dev, &cbai, &cb) != VK_SUCCESS) return false;

        if (!add_desc_pool()) return false;
        init_dummies();
        return true;
    }

    bool add_desc_pool() {
        VkDescriptorPoolSize dps[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32768},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 16384},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32768},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 8192},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 65536},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 65536},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16384},
            {VK_DESCRIPTOR_TYPE_SAMPLER, 16384},
            {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 16384},
            {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 16384},
            {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 4096},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 65536, (uint32_t)(sizeof(dps)/sizeof(dps[0])), dps};
        VkDescriptorPool p = VK_NULL_HANDLE;
        if (CreateDescriptorPool(dev, &dpci, nullptr, &p) != VK_SUCCESS || !p) return false;
        dp_list.push_back(p);
        return true;
    }

    VkDescriptorSet alloc_ds(VkDescriptorSetLayout dsl) {
        if (!dsl) return VK_NULL_HANDLE;
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (dp_list.empty() && !add_desc_pool()) return VK_NULL_HANDLE;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp_list.back(), 1, &dsl};
            VkDescriptorSet ds = VK_NULL_HANDLE;
            if (AllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS && ds) return ds;
            if (!add_desc_pool()) return VK_NULL_HANDLE;
        }
        return VK_NULL_HANDLE;
    }

    void init_dummies() {
        // 4KB zero-filled dummy buffer + texel buffer view
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 4096,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        if (CreateBuffer(dev, &bci, nullptr, &dummy_buf) == VK_SUCCESS && dummy_buf) {
            VkMemoryRequirements mr{};
            GetBufferMemoryRequirements(dev, dummy_buf, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (AllocateMemory(dev, &mai, nullptr, &dummy_buf_mem) == VK_SUCCESS && dummy_buf_mem) {
                BindBufferMemory(dev, dummy_buf, dummy_buf_mem, 0);
                void* p = nullptr;
                if (MapMemory(dev, dummy_buf_mem, 0, mr.size, 0, &p) == VK_SUCCESS && p) {
                    std::memset(p, 0, (size_t)mr.size);
                    UnmapMemory(dev, dummy_buf_mem);
                }
            }
            if (CreateBufferView) {
                VkBufferViewCreateInfo bvci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0, dummy_buf, VK_FORMAT_R32G32B32A32_SFLOAT, 0, 4096};
                CreateBufferView(dev, &bvci, nullptr, &dummy_bview);
            }
        }
        // 1x1 RGBA8 dummy image + view + sampler
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            {1, 1, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        if (CreateImage(dev, &ici, nullptr, &dummy_img) == VK_SUCCESS && dummy_img) {
            VkMemoryRequirements mr{};
            GetImageMemoryRequirements(dev, dummy_img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (AllocateMemory(dev, &mai, nullptr, &dummy_img_mem) == VK_SUCCESS && dummy_img_mem)
                BindImageMemory(dev, dummy_img, dummy_img_mem, 0);
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, dummy_img,
                VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            CreateImageView(dev, &vci, nullptr, &dummy_view);
            // Transition dummy_img UNDEFINED -> GENERAL so Native HW Vulkan never sees UNDEFINED layout on null descriptors
            ResetCommandBuffer(cb, 0);
            VkCommandBufferBeginInfo dbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            BeginCommandBuffer(cb, &dbi);
            VkImageMemoryBarrier dimb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                dummy_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &dimb);
            EndCommandBuffer(cb);
            VkSubmitInfo dsi{VK_STRUCTURE_TYPE_SUBMIT_INFO}; dsi.commandBufferCount = 1; dsi.pCommandBuffers = &cb;
            QueueSubmit(q, 1, &dsi, VK_NULL_HANDLE);
            QueueWaitIdle(q);
        }
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
        sci.maxLod = 1.0f;
        CreateSampler(dev, &sci, nullptr, &dummy_samp);
    }

    VkShaderModule get_or_create_inline_mod(uint64_t h0, uint64_t h1, const std::string& pool_dir, const ZstdDec& zstd) {
        uint64_t k = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
        auto it = inline_mods.find(k);
        if (it != inline_mods.end()) return it->second;
        std::string pf = find_pool_file(pool_dir, h0, h1, "spv");
        std::vector<uint8_t> spv;
        VkShaderModule sm = VK_NULL_HANDLE;
        if (!pf.empty() && zstd.read_file(pf, spv) && spv.size() >= 20) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size(), (const uint32_t*)spv.data()};
            CreateShaderModule(dev, &smci, nullptr, &sm);
        }
        inline_mods[k] = sm;
        return sm;
    }

    bool ensure_readback(VkDeviceSize bytes) {
        if (rb_cap >= bytes && rb_ptr) return true;
        VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 16ull * 1024ull * 1024ull);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        if (CreateBuffer(dev, &bci, nullptr, &rb_buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        GetBufferMemoryRequirements(dev, rb_buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        if (AllocateMemory(dev, &mai, nullptr, &rb_mem) != VK_SUCCESS) return false;
        if (BindBufferMemory(dev, rb_buf, rb_mem, 0) != VK_SUCCESS) return false;
        void* p = nullptr;
        if (MapMemory(dev, rb_mem, 0, sz, 0, &p) != VK_SUCCESS || !p) return false;
        rb_ptr = reinterpret_cast<uint8_t*>(p);
        rb_cap = sz;
        return true;
    }

    template<typename M>
    static typename M::mapped_type lookup(const M& m, uint64_t k) {
        auto it = m.find(k);
        return (it != m.end()) ? it->second : VK_NULL_HANDLE;
    }

    void replay_cb_blob(const std::vector<uint8_t>& bin) {
        Cursor c{bin.data(), bin.size(), 0, true};
        uint32_t n = c.u32();
        ResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(cb, &bi);
        VkBuffer last_vb[16]{};
        VkDeviceSize last_vb_off[16]{};
        for (uint32_t idx = 0; idx < n && c.ok; ++idx) {
            SmSecCmd cmd{};
            cmd.type = (SmSecCmd::Type)c.u8();
            if (!c.pod(cmd.u) || !c.pod(cmd.i) || !c.pod(cmd.f) || !c.pod(cmd.h) || !c.pod(cmd.off)) break;
            uint32_t blen = c.u32();
            if (blen) {
                const uint8_t* bp = c.bytes(blen);
                if (!bp) break;
                cmd.blob.assign(bp, bp + blen);
            }
            uint32_t dcnt = c.u32();
            if (dcnt) {
                const uint8_t* dp_b = c.bytes(dcnt * 4);
                if (!dp_b) break;
                cmd.dyn_offs.resize(dcnt);
                std::memcpy(cmd.dyn_offs.data(), dp_b, dcnt * 4);
            }
            switch (cmd.type) {
                case SmSecCmd::BIND_PIPE: {
                    VkPipeline p = lookup(pipes, cmd.h[0]);
                    if (p) CmdBindPipeline(cb, (VkPipelineBindPoint)cmd.u[0], p);
                    break;
                }
                case SmSecCmd::BIND_DS: {
                    VkPipelineLayout pl = lookup(pls, cmd.h[0]);
                    uint32_t cnt = cmd.u[2];
                    std::vector<VkDescriptorSet> sets(cnt);
                    const uint64_t* raw_s = reinterpret_cast<const uint64_t*>(cmd.blob.data());
                    for (uint32_t k = 0; k < cnt; ++k) sets[k] = lookup(dss, raw_s[k]);
                    if (pl && cnt) CmdBindDescriptorSets(cb, (VkPipelineBindPoint)cmd.u[0], pl, cmd.u[1], cnt, sets.data(),
                                                         (uint32_t)cmd.dyn_offs.size(), cmd.dyn_offs.empty() ? nullptr : cmd.dyn_offs.data());
                    break;
                }
                case SmSecCmd::PUSH_CONST: {
                    VkPipelineLayout pl = lookup(pls, cmd.h[0]);
                    if (pl && !cmd.blob.empty()) {
                        if (!bda_ranges.empty()) {
                            std::vector<uint8_t> tmp = cmd.blob;
                            relocate_bda_bytes(tmp.data(), tmp.size());
                            CmdPushConstants(cb, pl, (VkShaderStageFlags)cmd.u[0], cmd.u[1], cmd.u[2], tmp.data());
                        } else {
                            CmdPushConstants(cb, pl, (VkShaderStageFlags)cmd.u[0], cmd.u[1], cmd.u[2], cmd.blob.data());
                        }
                    }
                    break;
                }
                case SmSecCmd::SET_VP:
                    if (!cmd.blob.empty()) {
                        if (cmd.u[2] == 1u && CmdSetViewportWithCount)
                            CmdSetViewportWithCount(cb, cmd.u[1], reinterpret_cast<const VkViewport*>(cmd.blob.data()));
                        else
                            CmdSetViewport(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkViewport*>(cmd.blob.data()));
                    }
                    break;
                case SmSecCmd::SET_SC:
                    if (!cmd.blob.empty()) {
                        if (cmd.u[2] == 1u && CmdSetScissorWithCount)
                            CmdSetScissorWithCount(cb, cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob.data()));
                        else
                            CmdSetScissor(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob.data()));
                    }
                    break;
                case SmSecCmd::SET_CULL: if (CmdSetCullMode) CmdSetCullMode(cb, (VkCullModeFlags)cmd.u[0]); break;
                case SmSecCmd::SET_FF:   if (CmdSetFrontFace) CmdSetFrontFace(cb, (VkFrontFace)cmd.u[0]); break;
                case SmSecCmd::SET_TOPO: if (CmdSetPrimitiveTopology) CmdSetPrimitiveTopology(cb, (VkPrimitiveTopology)cmd.u[0]); break;
                case SmSecCmd::SET_DTEST:  if (CmdSetDepthTestEnable) CmdSetDepthTestEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_DWRITE: if (CmdSetDepthWriteEnable) CmdSetDepthWriteEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_DOP:    if (CmdSetDepthCompareOp) CmdSetDepthCompareOp(cb, (VkCompareOp)cmd.u[0]); break;
                case SmSecCmd::SET_DB_EN:  if (CmdSetDepthBoundsTestEnable) CmdSetDepthBoundsTestEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_DB:     if (CmdSetDepthBounds) CmdSetDepthBounds(cb, cmd.f[0], cmd.f[1]); break;
                case SmSecCmd::SET_STEST:  if (CmdSetStencilTestEnable) CmdSetStencilTestEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_SOP:    if (CmdSetStencilOp) CmdSetStencilOp(cb, (VkStencilFaceFlags)cmd.u[0], (VkStencilOp)cmd.u[1], (VkStencilOp)cmd.u[2], (VkStencilOp)cmd.u[3], (VkCompareOp)cmd.u[4]); break;
                case SmSecCmd::SET_SREF:   if (CmdSetStencilReference) CmdSetStencilReference(cb, (VkStencilFaceFlags)cmd.u[0], cmd.u[1]); break;
                case SmSecCmd::SET_SCMASK: if (CmdSetStencilCompareMask) CmdSetStencilCompareMask(cb, (VkStencilFaceFlags)cmd.u[0], cmd.u[1]); break;
                case SmSecCmd::SET_SWMASK: if (CmdSetStencilWriteMask) CmdSetStencilWriteMask(cb, (VkStencilFaceFlags)cmd.u[0], cmd.u[1]); break;
                case SmSecCmd::SET_DBIAS_EN: if (CmdSetDepthBiasEnable) CmdSetDepthBiasEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_DBIAS:  if (CmdSetDepthBias) CmdSetDepthBias(cb, cmd.f[0], cmd.f[1], cmd.f[2]); break;
                case SmSecCmd::SET_RDISC:  if (CmdSetRasterizerDiscardEnable) CmdSetRasterizerDiscardEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_PREST:  if (CmdSetPrimitiveRestartEnable) CmdSetPrimitiveRestartEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_LW:     if (CmdSetLineWidth) CmdSetLineWidth(cb, cmd.f[0]); break;
                case SmSecCmd::SET_LSTIP:  if (CmdSetLineStippleEXT) CmdSetLineStippleEXT(cb, cmd.u[0], (uint16_t)cmd.u[1]); break;
                case SmSecCmd::SET_BCONST: if (CmdSetBlendConstants) CmdSetBlendConstants(cb, cmd.f); break;
                case SmSecCmd::BIND_VB: {
                    uint32_t first = cmd.u[0], cnt = cmd.u[1];
                    const uint64_t* bs = reinterpret_cast<const uint64_t*>(cmd.blob.data());
                    const VkDeviceSize* offs = reinterpret_cast<const VkDeviceSize*>(cmd.blob.data() + cnt * 8);
                    std::vector<VkBuffer> live_b(cnt);
                    std::vector<VkDeviceSize> live_o(cnt);
                    for (uint32_t k = 0; k < cnt; ++k) {
                        VkBuffer b = lookup(bufs, bs[k]);
                        live_b[k] = b ? b : dummy_buf;
                        live_o[k] = b ? offs[k] : 0;
                        if (first + k < 16) { last_vb[first + k] = live_b[k]; last_vb_off[first + k] = live_o[k]; }
                    }
                    CmdBindVertexBuffers(cb, first, cnt, live_b.data(), live_o.data());
                    break;
                }
                case SmSecCmd::BIND_VB2_STRIDE: {
                    uint32_t first = cmd.u[0], cnt = cmd.u[1];
                    bool has_st = (cmd.u[2] != 0u || (cmd.u[2] == 0u && cmd.u[3] == 0u));
                    bool has_sz = (cmd.u[3] != 0u);
                    size_t off = 0u;
                    const VkDeviceSize* strides = nullptr;
                    const VkDeviceSize* sizes = nullptr;
                    if (has_st && cnt > 0 && cmd.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                        strides = reinterpret_cast<const VkDeviceSize*>(cmd.blob.data() + off);
                        off += cnt * sizeof(VkDeviceSize);
                    }
                    if (has_sz && cnt > 0 && cmd.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                        sizes = reinterpret_cast<const VkDeviceSize*>(cmd.blob.data() + off);
                    }
                    if (CmdBindVertexBuffers2 && cnt > 0 && (strides || sizes)) {
                        std::vector<VkBuffer> live_b(cnt);
                        std::vector<VkDeviceSize> live_o(cnt);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            live_b[k] = (first + k < 16 && last_vb[first + k]) ? last_vb[first + k] : dummy_buf;
                            live_o[k] = (first + k < 16) ? last_vb_off[first + k] : 0;
                        }
                        CmdBindVertexBuffers2(cb, first, cnt, live_b.data(), live_o.data(), sizes, strides);
                    }
                    break;
                }
                case SmSecCmd::BIND_IB: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (b) CmdBindIndexBuffer(cb, b, cmd.off[0], (VkIndexType)cmd.u[0]);
                    break;
                }
                case SmSecCmd::DRAW:     CmdDraw(cb, cmd.u[0], cmd.u[1], cmd.u[2], cmd.u[3]); break;
                case SmSecCmd::DRAW_IDX: CmdDrawIndexed(cb, cmd.u[0], cmd.u[1], cmd.u[2], cmd.i[0], cmd.u[3]); break;
                case SmSecCmd::DRAW_IND: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (b) CmdDrawIndirect(cb, b, cmd.off[0], cmd.u[0], cmd.u[1]);
                    break;
                }
                case SmSecCmd::DRAW_IDX_IND: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (b) CmdDrawIndexedIndirect(cb, b, cmd.off[0], cmd.u[0], cmd.u[1]);
                    break;
                }
                case SmSecCmd::DISPATCH: CmdDispatch(cb, cmd.u[0], cmd.u[1], cmd.u[2]); break;
                case SmSecCmd::DISPATCH_IND: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (b) CmdDispatchIndirect(cb, b, cmd.off[0]);
                    break;
                }
                case SmSecCmd::BEGIN_RP: {
                    VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                    rbi.renderPass = lookup(rps, cmd.h[0]);
                    rbi.framebuffer = lookup(fbs, cmd.h[1]);
                    rbi.renderArea = {{cmd.i[0], cmd.i[1]}, {cmd.u[0], cmd.u[1]}};
                    rbi.clearValueCount = cmd.u[2];
                    rbi.pClearValues = (cmd.u[2] && cmd.blob.size() >= cmd.u[2] * sizeof(VkClearValue))
                        ? reinterpret_cast<const VkClearValue*>(cmd.blob.data()) : nullptr;
                    if (rbi.renderPass && rbi.framebuffer) CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                    break;
                }
                case SmSecCmd::END_RP: CmdEndRenderPass(cb); break;
                case SmSecCmd::BEGIN_REND: {
                    if (CmdBeginRendering && cmd.blob.size() >= sizeof(VkRenderingInfo)) {
                        VkRenderingInfo ri{};
                        size_t off = 0;
                        std::memcpy(&ri, cmd.blob.data() + off, sizeof(VkRenderingInfo)); off += sizeof(VkRenderingInfo);
                        ri.pNext = nullptr;
                        uint32_t nc = cmd.u[0], has_dep = cmd.u[1], has_stn = cmd.u[2];
                        std::vector<VkRenderingAttachmentInfo> cols(nc);
                        for (uint32_t k = 0; k < nc; ++k) {
                            std::memcpy(&cols[k], cmd.blob.data() + off, sizeof(VkRenderingAttachmentInfo));
                            off += sizeof(VkRenderingAttachmentInfo);
                            cols[k].pNext = nullptr;
                            cols[k].imageView = lookup(views, (uint64_t)(uintptr_t)cols[k].imageView);
                            if (cols[k].resolveImageView) cols[k].resolveImageView = lookup(views, (uint64_t)(uintptr_t)cols[k].resolveImageView);
                        }
                        ri.colorAttachmentCount = nc;
                        ri.pColorAttachments = nc ? cols.data() : nullptr;
                        VkRenderingAttachmentInfo dep{}, stn{};
                        if (has_dep) {
                            std::memcpy(&dep, cmd.blob.data() + off, sizeof(VkRenderingAttachmentInfo)); off += sizeof(VkRenderingAttachmentInfo);
                            dep.pNext = nullptr;
                            dep.imageView = lookup(views, (uint64_t)(uintptr_t)dep.imageView);
                            if (dep.resolveImageView) dep.resolveImageView = lookup(views, (uint64_t)(uintptr_t)dep.resolveImageView);
                            ri.pDepthAttachment = &dep;
                        } else ri.pDepthAttachment = nullptr;
                        if (has_stn) {
                            std::memcpy(&stn, cmd.blob.data() + off, sizeof(VkRenderingAttachmentInfo)); off += sizeof(VkRenderingAttachmentInfo);
                            stn.pNext = nullptr;
                            stn.imageView = lookup(views, (uint64_t)(uintptr_t)stn.imageView);
                            if (stn.resolveImageView) stn.resolveImageView = lookup(views, (uint64_t)(uintptr_t)stn.resolveImageView);
                            ri.pStencilAttachment = &stn;
                        } else ri.pStencilAttachment = nullptr;
                        CmdBeginRendering(cb, &ri);
                    }
                    break;
                }
                case SmSecCmd::END_REND: if (CmdEndRendering) CmdEndRendering(cb); break;
                case SmSecCmd::COPY_BUF: {
                    VkBuffer s = lookup(bufs, cmd.h[0]), d = lookup(bufs, cmd.h[1]);
                    if (s && d && cmd.u[0]) CmdCopyBuffer(cb, s, d, cmd.u[0], reinterpret_cast<const VkBufferCopy*>(cmd.blob.data()));
                    break;
                }
                case SmSecCmd::COPY_BUF_TO_IMG: {
                    VkBuffer s = lookup(bufs, cmd.h[0]); VkImage d = lookup(imgs, cmd.h[1]);
                    if (s && d && cmd.u[1]) CmdCopyBufferToImage(cb, s, d, (VkImageLayout)cmd.u[0], cmd.u[1], reinterpret_cast<const VkBufferImageCopy*>(cmd.blob.data()));
                    break;
                }
                case SmSecCmd::COPY_IMG_TO_BUF: {
                    VkImage s = lookup(imgs, cmd.h[0]); VkBuffer d = lookup(bufs, cmd.h[1]);
                    if (s && d && cmd.u[1]) CmdCopyImageToBuffer(cb, s, (VkImageLayout)cmd.u[0], d, cmd.u[1], reinterpret_cast<const VkBufferImageCopy*>(cmd.blob.data()));
                    break;
                }
                case SmSecCmd::FILL_BUF: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (b) CmdFillBuffer(cb, b, cmd.off[0], cmd.off[1], cmd.u[0]);
                    break;
                }
                case SmSecCmd::UPD_BUF: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (b && !cmd.blob.empty()) CmdUpdateBuffer(cb, b, cmd.off[0], cmd.off[1], cmd.blob.data());
                    break;
                }
                case SmSecCmd::CLEAR_ATT: {
                    uint32_t ac = cmd.u[0], rc = cmd.u[1];
                    if (ac && rc) {
                        const auto* atts = reinterpret_cast<const VkClearAttachment*>(cmd.blob.data());
                        const auto* rects = reinterpret_cast<const VkClearRect*>(cmd.blob.data() + ac * sizeof(VkClearAttachment));
                        CmdClearAttachments(cb, ac, atts, rc, rects);
                    }
                    break;
                }
                case SmSecCmd::CLR_COL: {
                    VkImage im = lookup(imgs, cmd.h[0]);
                    if (im && cmd.u[1]) {
                        CmdClearColorImage(cb, im, (VkImageLayout)cmd.u[0],
                            reinterpret_cast<const VkClearColorValue*>(cmd.blob.data()), cmd.u[1],
                            reinterpret_cast<const VkImageSubresourceRange*>(cmd.blob.data() + sizeof(VkClearColorValue)));
                    }
                    break;
                }
                case SmSecCmd::CLR_DEP: {
                    VkImage im = lookup(imgs, cmd.h[0]);
                    if (im && cmd.u[1]) {
                        CmdClearDepthStencilImage(cb, im, (VkImageLayout)cmd.u[0],
                            reinterpret_cast<const VkClearDepthStencilValue*>(cmd.blob.data()), cmd.u[1],
                            reinterpret_cast<const VkImageSubresourceRange*>(cmd.blob.data() + sizeof(VkClearDepthStencilValue)));
                    }
                    break;
                }
                case SmSecCmd::BLIT_IMG: {
                    VkImage s = lookup(imgs, cmd.h[0]), d = lookup(imgs, cmd.h[1]);
                    if (s && d && cmd.u[2]) {
                        CmdBlitImage(cb, s, (VkImageLayout)cmd.u[0], d, (VkImageLayout)cmd.u[1], cmd.u[2],
                            reinterpret_cast<const VkImageBlit*>(cmd.blob.data()), (VkFilter)cmd.u[3]);
                    }
                    break;
                }
                case SmSecCmd::COPY_IMG: {
                    VkImage s = lookup(imgs, cmd.h[0]), d = lookup(imgs, cmd.h[1]);
                    if (s && d && cmd.u[2] && CmdCopyImage) {
                        CmdCopyImage(cb, s, (VkImageLayout)cmd.u[0], d, (VkImageLayout)cmd.u[1], cmd.u[2],
                            reinterpret_cast<const VkImageCopy*>(cmd.blob.data()));
                    }
                    break;
                }
                case SmSecCmd::RESOLVE_IMG: {
                    VkImage s = lookup(imgs, cmd.h[0]), d = lookup(imgs, cmd.h[1]);
                    if (s && d && cmd.u[2] && CmdResolveImage) {
                        CmdResolveImage(cb, s, (VkImageLayout)cmd.u[0], d, (VkImageLayout)cmd.u[1], cmd.u[2],
                            reinterpret_cast<const VkImageResolve*>(cmd.blob.data()));
                    }
                    break;
                }
                case SmSecCmd::BARRIER: {
                    if (cmd.u[6] == 1u) {
                        uint32_t mbc = cmd.u[3], bbc = cmd.u[4], ibc = cmd.u[5];
                        size_t need = mbc * sizeof(VkMemoryBarrier) + bbc * sizeof(VkBufferMemoryBarrier) + ibc * sizeof(VkImageMemoryBarrier);
                        if (cmd.blob.size() >= need) {
                            const uint8_t* p = cmd.blob.data();
                            std::vector<VkMemoryBarrier> mbs(mbc);
                            if (mbc) { std::memcpy(mbs.data(), p, mbc * sizeof(VkMemoryBarrier)); p += mbc * sizeof(VkMemoryBarrier); }
                            for (auto& m : mbs) m.pNext = nullptr;
                            std::vector<VkBufferMemoryBarrier> bbs; bbs.reserve(bbc);
                            for (uint32_t k = 0; k < bbc; ++k) {
                                VkBufferMemoryBarrier b{}; std::memcpy(&b, p, sizeof(b)); p += sizeof(b);
                                b.pNext = nullptr;
                                b.buffer = lookup(bufs, (uint64_t)(uintptr_t)b.buffer);
                                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                if (b.buffer) bbs.push_back(b);
                            }
                            std::vector<VkImageMemoryBarrier> ibs; ibs.reserve(ibc);
                            for (uint32_t k = 0; k < ibc; ++k) {
                                VkImageMemoryBarrier im{}; std::memcpy(&im, p, sizeof(im)); p += sizeof(im);
                                im.pNext = nullptr;
                                im.image = lookup(imgs, (uint64_t)(uintptr_t)im.image);
                                im.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                im.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                if (im.image) {
                                    img_layouts[im.image] = im.newLayout;
                                    ibs.push_back(im);
                                }
                            }
                            CmdPipelineBarrier(cb, (VkPipelineStageFlags)cmd.u[0], (VkPipelineStageFlags)cmd.u[1],
                                               (VkDependencyFlags)cmd.u[2],
                                               (uint32_t)mbs.size(), mbs.empty() ? nullptr : mbs.data(),
                                               (uint32_t)bbs.size(), bbs.empty() ? nullptr : bbs.data(),
                                               (uint32_t)ibs.size(), ibs.empty() ? nullptr : ibs.data());
                            break;
                        }
                    } else if (cmd.u[6] == 2u) {
                        uint32_t mbc = cmd.u[3], bbc = cmd.u[4], ibc = cmd.u[5];
                        size_t need = mbc * sizeof(VkMemoryBarrier2) + bbc * sizeof(VkBufferMemoryBarrier2) + ibc * sizeof(VkImageMemoryBarrier2);
                        if (cmd.blob.size() >= need) {
                            const uint8_t* p = cmd.blob.data();
                            std::vector<VkMemoryBarrier2> mbs(mbc);
                            if (mbc) { std::memcpy(mbs.data(), p, mbc * sizeof(VkMemoryBarrier2)); p += mbc * sizeof(VkMemoryBarrier2); }
                            for (auto& m : mbs) m.pNext = nullptr;
                            std::vector<VkBufferMemoryBarrier2> bbs; bbs.reserve(bbc);
                            for (uint32_t k = 0; k < bbc; ++k) {
                                VkBufferMemoryBarrier2 b{}; std::memcpy(&b, p, sizeof(b)); p += sizeof(b);
                                b.pNext = nullptr;
                                b.buffer = lookup(bufs, (uint64_t)(uintptr_t)b.buffer);
                                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                if (b.buffer) bbs.push_back(b);
                            }
                            std::vector<VkImageMemoryBarrier2> ibs; ibs.reserve(ibc);
                            for (uint32_t k = 0; k < ibc; ++k) {
                                VkImageMemoryBarrier2 im{}; std::memcpy(&im, p, sizeof(im)); p += sizeof(im);
                                im.pNext = nullptr;
                                im.image = lookup(imgs, (uint64_t)(uintptr_t)im.image);
                                im.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                im.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                if (im.image) {
                                    img_layouts[im.image] = im.newLayout;
                                    ibs.push_back(im);
                                }
                            }
                            if (CmdPipelineBarrier2 && has_sync2) {
                                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                                di.dependencyFlags = (VkDependencyFlags)cmd.u[2];
                                di.memoryBarrierCount = (uint32_t)mbs.size();
                                di.pMemoryBarriers = mbs.empty() ? nullptr : mbs.data();
                                di.bufferMemoryBarrierCount = (uint32_t)bbs.size();
                                di.pBufferMemoryBarriers = bbs.empty() ? nullptr : bbs.data();
                                di.imageMemoryBarrierCount = (uint32_t)ibs.size();
                                di.pImageMemoryBarriers = ibs.empty() ? nullptr : ibs.data();
                                CmdPipelineBarrier2(cb, &di);
                                break;
                            } else {
                                std::vector<VkImageMemoryBarrier> ib1; ib1.reserve(ibs.size());
                                for (const auto& im : ibs) {
                                    ib1.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                        im.oldLayout, im.newLayout, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                        im.image, im.subresourceRange});
                                }
                                VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                   (VkDependencyFlags)cmd.u[2], 1, &mb1, 0, nullptr,
                                                   (uint32_t)ib1.size(), ib1.empty() ? nullptr : ib1.data());
                                break;
                            }
                        }
                    }
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT};
                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                    break;
                }
                case SmSecCmd::PUSH_DESC: {
                    if (CmdPushDescriptorSetKHR && cmd.u[2] > 0 && cmd.blob.size() >= cmd.u[2] * sizeof(VkWriteDescriptorSet)) {
                        VkPipelineLayout pl = lookup(pls, cmd.h[0]);
                        uint32_t wc = cmd.u[2];
                        std::vector<VkWriteDescriptorSet> ws(wc), out_ws;
                        std::memcpy(ws.data(), cmd.blob.data(), wc * sizeof(VkWriteDescriptorSet));
                        size_t off = wc * sizeof(VkWriteDescriptorSet);
                        std::vector<std::vector<VkDescriptorBufferInfo>> bis(wc);
                        std::vector<std::vector<VkDescriptorImageInfo>> iis(wc);
                        std::vector<std::vector<VkBufferView>> tvs(wc);
                        for (uint32_t k = 0; k < wc; ++k) {
                            ws[k].pNext = nullptr;
                            ws[k].dstSet = VK_NULL_HANDLE;
                            uint32_t dc = ws[k].descriptorCount;
                            bool has_i = (ws[k].pImageInfo != nullptr);
                            bool has_b = (ws[k].pBufferInfo != nullptr);
                            bool has_t = (ws[k].pTexelBufferView != nullptr);
                            ws[k].pImageInfo = nullptr; ws[k].pBufferInfo = nullptr; ws[k].pTexelBufferView = nullptr;
                            if (has_i && off + dc * sizeof(VkDescriptorImageInfo) <= cmd.blob.size()) {
                                iis[k].resize(dc);
                                std::memcpy(iis[k].data(), cmd.blob.data() + off, dc * sizeof(VkDescriptorImageInfo));
                                off += dc * sizeof(VkDescriptorImageInfo);
                                for (uint32_t j = 0; j < dc; ++j) {
                                    VkSampler smp = lookup(samps, (uint64_t)(uintptr_t)iis[k][j].sampler);
                                    VkImageView iv = lookup(views, (uint64_t)(uintptr_t)iis[k][j].imageView);
                                    if (ws[k].descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
                                        iis[k][j].sampler = smp ? smp : dummy_samp;
                                        iis[k][j].imageView = VK_NULL_HANDLE;
                                    } else if (ws[k].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                                        iis[k][j].sampler = smp ? smp : dummy_samp;
                                        iis[k][j].imageView = iv ? iv : dummy_view;
                                    } else {
                                        iis[k][j].sampler = VK_NULL_HANDLE;
                                        iis[k][j].imageView = iv ? iv : dummy_view;
                                    }
                                    if (iis[k][j].imageLayout == VK_IMAGE_LAYOUT_UNDEFINED) iis[k][j].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                                }
                                ws[k].pImageInfo = iis[k].data();
                                if (dc > 0) out_ws.push_back(ws[k]);
                            } else if (has_b && off + dc * sizeof(VkDescriptorBufferInfo) <= cmd.blob.size()) {
                                bis[k].resize(dc);
                                std::memcpy(bis[k].data(), cmd.blob.data() + off, dc * sizeof(VkDescriptorBufferInfo));
                                off += dc * sizeof(VkDescriptorBufferInfo);
                                for (uint32_t j = 0; j < dc; ++j) {
                                    VkBuffer b = lookup(bufs, (uint64_t)(uintptr_t)bis[k][j].buffer);
                                    if (!b) { bis[k][j].buffer = dummy_buf; bis[k][j].offset = 0; bis[k][j].range = 256; }
                                    else bis[k][j].buffer = b;
                                }
                                ws[k].pBufferInfo = bis[k].data();
                                if (dc > 0) out_ws.push_back(ws[k]);
                            } else if (has_t && off + dc * sizeof(VkBufferView) <= cmd.blob.size()) {
                                tvs[k].resize(dc);
                                std::memcpy(tvs[k].data(), cmd.blob.data() + off, dc * sizeof(VkBufferView));
                                off += dc * sizeof(VkBufferView);
                                for (uint32_t j = 0; j < dc; ++j) {
                                    VkBufferView bv = lookup(bviews, (uint64_t)(uintptr_t)tvs[k][j]);
                                    tvs[k][j] = bv ? bv : dummy_bview;
                                }
                                ws[k].pTexelBufferView = tvs[k].data();
                                if (dc > 0) out_ws.push_back(ws[k]);
                            }
                        }
                        if (pl && !out_ws.empty()) CmdPushDescriptorSetKHR(cb, (VkPipelineBindPoint)cmd.u[0], pl, cmd.u[1], (uint32_t)out_ws.size(), out_ws.data());
                    }
                    break;
                }
                default: break;
            }
        }
        EndCommandBuffer(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        QueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        QueueWaitIdle(q);
    }

    bool dump_present_ppm(uint64_t rec_img, uint32_t w, uint32_t h, VkFormat fmt, const std::string& out_path, double& out_mean) {
        VkImage im = lookup(imgs, rec_img);
        if (!im || w == 0 || h == 0) return false;
        VkDeviceSize bytes = (VkDeviceSize)w * h * 4ull;
        if (!ensure_readback(bytes)) return false;

        ResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(cb, &bi);
        VkImageLayout cur_lay = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        auto lit = img_layouts.find(im);
        if (lit != img_layouts.end() && lit->second != VK_IMAGE_LAYOUT_UNDEFINED) cur_lay = lit->second;
        if (cur_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                cur_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &to_src);
        }
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {w, h, 1};
        CmdCopyImageToBuffer(cb, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &reg);
        if (cur_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier restore{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_lay,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &restore);
        }
        EndCommandBuffer(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        QueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        QueueWaitIdle(q);

        double sum = 0.0;
        for (size_t i = 0; i < (size_t)w * h; ++i) sum += (rb_ptr[i*4] + rb_ptr[i*4+1] + rb_ptr[i*4+2]) / 3.0;
        out_mean = sum / (double)((size_t)w * h);
        bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
        return write_ppm(out_path, w, h, rb_ptr, is_bgra);
    }

    bool exec_stream(Cursor& c, const std::string& pool_dir, const ZstdDec& zstd,
                     const std::string& render_out, uint64_t fid, size_t& rendered_cnt, uint64_t dump_from = 0) {
        while (c.ok && c.off < c.len) {
            uint8_t op = c.u8();
            switch (op) {
                case SMCL_OP_ALLOC_MEM: {
                    uint64_t id = c.u64(), sz = c.u64();
                    uint32_t mti = c.u32(), hv = c.u32();
                    auto old = mems.find(id);
                    if (old != mems.end()) {
                        if (mapped_ptrs.count(id)) {
                            if (UnmapMemory) UnmapMemory(dev, old->second);
                            mapped_ptrs.erase(id);
                        }
                        if (FreeMemory) FreeMemory(dev, old->second, nullptr);
                        mems.erase(old);
                        mem_sizes.erase(id);
                    }
                    bool mti_ok = (mti < mem_props.memoryTypeCount) &&
                        (hv ? ((mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0)
                            : ((mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0));
                    uint32_t use_mti = mti_ok ? mti :
                        find_mem_type(0xFFFFFFFFu, hv ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
                    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, has_bda ? (void*)&afi : nullptr, sz, use_mti};
                    VkDeviceMemory m = VK_NULL_HANDLE;
                    if (AllocateMemory(dev, &mai, nullptr, &m) == VK_SUCCESS && m) {
                        mems[id] = m;
                        mem_sizes[id] = sz;
                        mem_mtis[id] = use_mti;
                        mem_img_ranges.erase(id);
                        if (hv) {
                            void* ptr = nullptr;
                            if (MapMemory(dev, m, 0, sz, 0, &ptr) == VK_SUCCESS && ptr) {
                                std::memset(ptr, 0, (size_t)sz);
                                mapped_ptrs[id] = reinterpret_cast<uint8_t*>(ptr);
                            }
                        }
                    }
                    break;
                }
                case SMCL_OP_FREE_MEM: {
                    uint64_t id = c.u64();
                    auto old = mems.find(id);
                    if (old != mems.end()) {
                        if (mapped_ptrs.count(id)) {
                            if (UnmapMemory) UnmapMemory(dev, old->second);
                            mapped_ptrs.erase(id);
                        }
                        if (FreeMemory) FreeMemory(dev, old->second, nullptr);
                        mems.erase(old);
                    }
                    mem_sizes.erase(id);
                    mem_mtis.erase(id);
                    mem_img_ranges.erase(id);
                    break;
                }
                case SMCL_OP_CREATE_BUFFER: {
                    uint64_t id = c.u64(), sz = c.u64();
                    uint32_t usage = c.u32(), sharing = c.u32();
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, (VkBufferUsageFlags)usage, (VkSharingMode)sharing};
                    VkBuffer b = VK_NULL_HANDLE;
                    if (CreateBuffer(dev, &bci, nullptr, &b) == VK_SUCCESS && b) { bufs[id] = b; buf_sizes[id] = sz; }
                    break;
                }
                case SMCL_OP_BIND_BUF_MEM: {
                    uint64_t bid = c.u64(), mid = c.u64(), off = c.u64();
                    VkBuffer b = lookup(bufs, bid); VkDeviceMemory m = lookup(mems, mid);
                    if (b && m) BindBufferMemory(dev, b, m, off);
                    break;
                }
                case SMCL_OP_GET_BDA: {
                    uint64_t bid = c.u64(), rec_bda = c.u64(), bsz = c.u64();
                    VkBuffer b = lookup(bufs, bid);
                    if (b && rec_bda && GetBufferDeviceAddress) {
                        VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b};
                        VkDeviceAddress live_bda = GetBufferDeviceAddress(dev, &ai);
                        auto sit = buf_sizes.find(bid);
                        if (sit != buf_sizes.end() && sit->second > bsz) bsz = sit->second;
                        register_bda(rec_bda, bsz, live_bda);
                    }
                    break;
                }
                case SMCL_OP_CREATE_IMAGE:
                case SMCL_OP_CREATE_IMAGE_V2: {
                    uint64_t id = c.u64();
                    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                    ici.imageType = (VkImageType)c.u32();
                    ici.format = (VkFormat)c.u32();
                    ici.extent.width = c.u32(); ici.extent.height = c.u32(); ici.extent.depth = c.u32();
                    ici.mipLevels = c.u32(); ici.arrayLayers = c.u32();
                    ici.samples = (VkSampleCountFlagBits)c.u32();
                    ici.tiling = (VkImageTiling)c.u32();
                    ici.usage = (VkImageUsageFlags)c.u32();
                    ici.flags = (VkImageCreateFlags)c.u32();
                    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    std::vector<VkFormat> vfmts;
                    VkImageFormatListCreateInfo flci{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
                    if (op == SMCL_OP_CREATE_IMAGE_V2) {
                        uint32_t vfc = c.u32();
                        vfmts.resize(vfc);
                        for (uint32_t k = 0; k < vfc; ++k) c.pod(vfmts[k]);
                        if (vfc) { flci.viewFormatCount = vfc; flci.pViewFormats = vfmts.data(); ici.pNext = &flci; }
                    }
                    VkImage im = VK_NULL_HANDLE;
                    if (CreateImage(dev, &ici, nullptr, &im) == VK_SUCCESS && im) {
                        imgs[id] = im;
                        img_flags[id] = ici.flags;
                        img_layouts[im] = VK_IMAGE_LAYOUT_UNDEFINED;
                    }
                    break;
                }
                case SMCL_OP_BIND_IMG_MEM: {
                    uint64_t iid = c.u64(), mid = c.u64(), off = c.u64();
                    VkImage im = lookup(imgs, iid); VkDeviceMemory m = lookup(mems, mid);
                    if (im && m) {
                        VkMemoryRequirements imr{};
                        GetImageMemoryRequirements(dev, im, &imr);
                        auto mit = mem_sizes.find(mid);
                        auto tit = mem_mtis.find(mid);
                        VkDeviceSize msz = (mit != mem_sizes.end()) ? mit->second : 0;
                        uint32_t mti = (tit != mem_mtis.end()) ? tit->second : 0u;
                        auto flit = img_flags.find(iid);
                        bool is_alias = (flit != img_flags.end()) && ((flit->second & VK_IMAGE_CREATE_ALIAS_BIT) != 0u);
                        bool overlap = false;
                        if (!is_alias && imr.size > 0) {
                            auto rit = mem_img_ranges.find(mid);
                            if (rit != mem_img_ranges.end()) {
                                for (const auto& rg : rit->second) {
                                    if (off < rg.second && (off + imr.size) > rg.first) { overlap = true; break; }
                                }
                            }
                        }
                        bool fit = !overlap &&
                                   (off + imr.size <= msz) &&
                                   (imr.alignment == 0 || (off % imr.alignment) == 0) &&
                                   ((imr.memoryTypeBits & (1u << mti)) != 0u);
                        VkResult ir = fit ? BindImageMemory(dev, im, m, off) : VK_ERROR_UNKNOWN;
                        if (ir == VK_SUCCESS) {
                            if (!is_alias && imr.size > 0) mem_img_ranges[mid].push_back({off, off + imr.size});
                        } else {
                            if (overlap) stat_img_ovl_dedicated++;
                            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, imr.size,
                                find_mem_type(imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                            VkDeviceMemory dm = VK_NULL_HANDLE;
                            if (AllocateMemory(dev, &mai, nullptr, &dm) == VK_SUCCESS && dm)
                                BindImageMemory(dev, im, dm, 0);
                        }
                    }
                    break;
                }
                case SMCL_OP_CREATE_SWAPCHAIN_IMG: {
                    uint64_t id = c.u64();
                    VkFormat fmt = (VkFormat)c.u32();
                    uint32_t w = c.u32(), h = c.u32();
                    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt,
                        {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
                    VkImage im = VK_NULL_HANDLE;
                    if (CreateImage(dev, &ici, nullptr, &im) == VK_SUCCESS && im) {
                        VkMemoryRequirements mr{};
                        GetImageMemoryRequirements(dev, im, &mr);
                        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                            find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                        VkDeviceMemory sm = VK_NULL_HANDLE;
                        if (AllocateMemory(dev, &mai, nullptr, &sm) == VK_SUCCESS && sm) BindImageMemory(dev, im, sm, 0);
                        imgs[id] = im;
                    }
                    break;
                }
                case SMCL_OP_CREATE_IMG_VIEW:
                case SMCL_OP_CREATE_IMG_VIEW_V2: {
                    uint64_t vid = c.u64(), iid = c.u64();
                    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                    vci.image = lookup(imgs, iid);
                    vci.viewType = (VkImageViewType)c.u32();
                    vci.format = (VkFormat)c.u32();
                    vci.subresourceRange.aspectMask = (VkImageAspectFlags)c.u32();
                    vci.subresourceRange.baseMipLevel = c.u32();
                    vci.subresourceRange.levelCount = c.u32();
                    vci.subresourceRange.baseArrayLayer = c.u32();
                    vci.subresourceRange.layerCount = c.u32();
                    vci.components.r = (VkComponentSwizzle)c.u8();
                    vci.components.g = (VkComponentSwizzle)c.u8();
                    vci.components.b = (VkComponentSwizzle)c.u8();
                    vci.components.a = (VkComponentSwizzle)c.u8();
                    VkImageViewUsageCreateInfo ivu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
                    VkImageViewMinLodCreateInfoEXT ivml{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
                    VkImageViewSlicedCreateInfoEXT ivsl{VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT};
                    if (op == SMCL_OP_CREATE_IMG_VIEW_V2) {
                        uint8_t em = c.u8();
                        auto link_v = [&](void* s) {
                            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(vci.pNext));
                            vci.pNext = s;
                        };
                        if (em & 1u) { ivu.usage = (VkImageUsageFlags)c.u32(); link_v(&ivu); }
                        if (em & 2u) { c.pod(ivml.minLod); if (has_min_lod) link_v(&ivml); }
                        if (em & 4u) { ivsl.sliceOffset = c.u32(); ivsl.sliceCount = c.u32(); if (has_sliced_3d) link_v(&ivsl); }
                    }
                    VkImageView v = VK_NULL_HANDLE;
                    if (vci.image && CreateImageView(dev, &vci, nullptr, &v) == VK_SUCCESS && v) views[vid] = v;
                    break;
                }
                case SMCL_OP_CREATE_BUF_VIEW: {
                    uint64_t bvid = c.u64(), bid = c.u64();
                    VkBufferViewCreateInfo bvci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
                    bvci.buffer = lookup(bufs, bid);
                    bvci.format = (VkFormat)c.u32();
                    bvci.offset = c.u64();
                    bvci.range = c.u64();
                    VkBufferView bv = VK_NULL_HANDLE;
                    if (bvci.buffer && CreateBufferView && CreateBufferView(dev, &bvci, nullptr, &bv) == VK_SUCCESS && bv) bviews[bvid] = bv;
                    break;
                }
                case SMCL_OP_CREATE_SAMPLER:
                case SMCL_OP_CREATE_SAMPLER_V2: {
                    uint64_t sid = c.u64();
                    VkSamplerCreateInfo sci{};
                    if (!c.pod(sci)) break;
                    sci.pNext = nullptr;
                    VkSamplerCustomBorderColorCreateInfoEXT cbc{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
                    VkSamplerReductionModeCreateInfo rmc{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
                    if (op == SMCL_OP_CREATE_SAMPLER_V2) {
                        uint8_t em = c.u8();
                        auto link_s = [&](void* s) {
                            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(sci.pNext));
                            sci.pNext = s;
                        };
                        if (em & 1u) { c.pod(cbc.customBorderColor); cbc.format = (VkFormat)c.u32(); if (has_custom_border) link_s(&cbc); }
                        if (em & 2u) { rmc.reductionMode = (VkSamplerReductionMode)c.u32(); link_s(&rmc); }
                    }
                    VkSampler s = VK_NULL_HANDLE;
                    if (CreateSampler(dev, &sci, nullptr, &s) == VK_SUCCESS && s) samps[sid] = s;
                    break;
                }
                case SMCL_OP_SHADER_MODULE: {
                    uint64_t mid = c.u64(); uint32_t cb_sz = c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                    (void)cb_sz;
                    std::string pf = find_pool_file(pool_dir, h0, h1, "spv");
                    std::vector<uint8_t> spv;
                    if (!pf.empty() && zstd.read_file(pf, spv) && spv.size() >= 20) {
                        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size(), (const uint32_t*)spv.data()};
                        VkShaderModule sm = VK_NULL_HANDLE;
                        if (CreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS && sm) mods[mid] = sm;
                    }
                    break;
                }
                case SMCL_OP_CREATE_DSL: {
                    uint64_t id = c.u64(); uint32_t flags = c.u32(), cnt = c.u32();
                    std::vector<VkDescriptorSetLayoutBinding> bs(cnt);
                    for (uint32_t i = 0; i < cnt; ++i) {
                        bs[i].binding = c.u32();
                        bs[i].descriptorType = (VkDescriptorType)c.u32();
                        bs[i].descriptorCount = c.u32();
                        bs[i].stageFlags = (VkShaderStageFlags)c.u32();
                        bs[i].pImmutableSamplers = nullptr;
                    }
                    VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, (VkDescriptorSetLayoutCreateFlags)flags, cnt, cnt ? bs.data() : nullptr};
                    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
                    if (CreateDescriptorSetLayout(dev, &dci, nullptr, &dsl) == VK_SUCCESS && dsl) dsls[id] = dsl;
                    break;
                }
                case SMCL_OP_CREATE_PIPE_LAYOUT: {
                    uint64_t id = c.u64(); uint32_t sc = c.u32();
                    std::vector<VkDescriptorSetLayout> ss(sc);
                    for (uint32_t i = 0; i < sc; ++i) ss[i] = lookup(dsls, c.u64());
                    uint32_t pc = c.u32();
                    std::vector<VkPushConstantRange> pcs(pc);
                    for (uint32_t i = 0; i < pc; ++i) c.pod(pcs[i]);
                    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, sc, sc ? ss.data() : nullptr, pc, pc ? pcs.data() : nullptr};
                    VkPipelineLayout pl = VK_NULL_HANDLE;
                    if (CreatePipelineLayout(dev, &plci, nullptr, &pl) == VK_SUCCESS && pl) pls[id] = pl;
                    break;
                }
                case SMCL_OP_CREATE_RENDER_PASS: {
                    uint64_t id = c.u64(); uint32_t ac = c.u32();
                    std::vector<VkAttachmentDescription> atts(ac);
                    for (uint32_t i = 0; i < ac; ++i) c.pod(atts[i]);
                    uint32_t sc = c.u32();
                    std::vector<std::vector<VkAttachmentReference>> cols(sc), inps(sc);
                    std::vector<VkAttachmentReference> deps(sc);
                    std::vector<VkSubpassDescription> sps(sc);
                    for (uint32_t s = 0; s < sc; ++s) {
                        sps[s].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
                        uint32_t cc = c.u32(); cols[s].resize(cc);
                        for (uint32_t k = 0; k < cc; ++k) c.pod(cols[s][k]);
                        sps[s].colorAttachmentCount = cc; sps[s].pColorAttachments = cc ? cols[s].data() : nullptr;
                        uint32_t hd = c.u32();
                        if (hd) { c.pod(deps[s]); sps[s].pDepthStencilAttachment = &deps[s]; }
                        uint32_t ic = c.u32(); inps[s].resize(ic);
                        for (uint32_t k = 0; k < ic; ++k) c.pod(inps[s][k]);
                        sps[s].inputAttachmentCount = ic; sps[s].pInputAttachments = ic ? inps[s].data() : nullptr;
                    }
                    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, ac, ac ? atts.data() : nullptr, sc, sc ? sps.data() : nullptr, 0, nullptr};
                    VkRenderPass rp = VK_NULL_HANDLE;
                    if (CreateRenderPass(dev, &rpci, nullptr, &rp) == VK_SUCCESS && rp) rps[id] = rp;
                    break;
                }
                case SMCL_OP_CREATE_FRAMEBUFFER: {
                    uint64_t id = c.u64(), rpid = c.u64();
                    uint32_t w = c.u32(), h = c.u32(), lay = c.u32(), ac = c.u32();
                    std::vector<VkImageView> av(ac);
                    for (uint32_t i = 0; i < ac; ++i) av[i] = lookup(views, c.u64());
                    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, lookup(rps, rpid), ac, ac ? av.data() : nullptr, w, h, lay};
                    VkFramebuffer fb = VK_NULL_HANDLE;
                    if (fbci.renderPass && CreateFramebuffer(dev, &fbci, nullptr, &fb) == VK_SUCCESS && fb) fbs[id] = fb;
                    break;
                }
                case SMCL_OP_CREATE_GFX_PIPE:
                case SMCL_OP_CREATE_GFX_PIPE_V2: {
                    uint64_t id = c.u64(), plid = c.u64(), rpid = c.u64();
                    uint32_t subp = c.u32(), stc = c.u32();
                    std::vector<std::string> names(stc);
                    std::vector<VkPipelineShaderStageCreateInfo> stages(stc);
                    std::vector<std::vector<VkSpecializationMapEntry>> spec_entries(stc);
                    std::vector<std::vector<uint8_t>> spec_data(stc);
                    std::vector<VkSpecializationInfo> spec_infos(stc);
                    for (uint32_t i = 0; i < stc; ++i) {
                        stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
                        stages[i].stage = (VkShaderStageFlagBits)c.u32();
                        uint64_t mod_id = c.u64();
                        stages[i].module = lookup(mods, mod_id);
                        names[i] = c.str();
                        stages[i].pName = names[i].empty() ? "main" : names[i].c_str();
                        uint8_t has_inline = c.u8();
                        if (has_inline) {
                            uint64_t h0 = c.u64(), h1 = c.u64();
                            if (!stages[i].module) stages[i].module = get_or_create_inline_mod(h0, h1, pool_dir, zstd);
                        }
                        uint8_t has_spec = c.u8();
                        if (has_spec) {
                            uint32_t ec = c.u32();
                            spec_entries[i].resize(ec);
                            for (uint32_t k = 0; k < ec; ++k) c.pod(spec_entries[i][k]);
                            uint32_t dsz = c.u32();
                            const uint8_t* dp_b = c.bytes(dsz);
                            if (dp_b && dsz) spec_data[i].assign(dp_b, dp_b + dsz);
                            spec_infos[i] = {ec, ec ? spec_entries[i].data() : nullptr, spec_data[i].size(), spec_data[i].empty() ? nullptr : spec_data[i].data()};
                            stages[i].pSpecializationInfo = &spec_infos[i];
                        }
                    }
                    uint32_t vbc = c.u32(); std::vector<VkVertexInputBindingDescription> vbs(vbc);
                    for (uint32_t i = 0; i < vbc; ++i) c.pod(vbs[i]);
                    uint32_t vac = c.u32(); std::vector<VkVertexInputAttributeDescription> vas(vac);
                    for (uint32_t i = 0; i < vac; ++i) c.pod(vas[i]);
                    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, vbc, vbc ? vbs.data() : nullptr, vac, vac ? vas.data() : nullptr};
                    VkPipelineInputAssemblyStateCreateInfo ia{}; c.pod(ia); ia.pNext = nullptr;
                    VkPipelineRasterizationStateCreateInfo rs{}; c.pod(rs); rs.pNext = nullptr;
                    uint32_t hds = c.u32(); VkPipelineDepthStencilStateCreateInfo ds{};
                    if (hds) { c.pod(ds); ds.pNext = nullptr; }
                    uint32_t cbc = c.u32(); std::vector<VkPipelineColorBlendAttachmentState> cbs(cbc);
                    for (uint32_t i = 0; i < cbc; ++i) c.pod(cbs[i]);
                    float bconst[4] = {0,0,0,0}; c.pod(bconst);
                    uint32_t lop_en = c.u32(), lop = c.u32();
                    VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, (VkBool32)lop_en, (VkLogicOp)lop, cbc, cbc ? cbs.data() : nullptr, {bconst[0], bconst[1], bconst[2], bconst[3]}};
                    uint32_t has_svp = c.u32(); VkViewport svp{}; if (has_svp) c.pod(svp);
                    uint32_t has_ssc = c.u32(); VkRect2D ssc{}; if (has_ssc) c.pod(ssc);
                    uint32_t dsc = c.u32(); std::vector<VkDynamicState> dyns(dsc);
                    for (uint32_t i = 0; i < dsc; ++i) c.pod(dyns[i]);
                    VkPipelineDynamicStateCreateInfo dyn_st{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, dsc, dsc ? dyns.data() : nullptr};
                    VkPipelineViewportStateCreateInfo vp_st{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, has_svp ? &svp : nullptr, 1, has_ssc ? &ssc : nullptr};
                    VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
                    VkSampleMask ms_mask = 0xFFFFFFFFu;
                    VkPipelineTessellationStateCreateInfo tess_st{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
                    bool has_tess = false;
                    std::vector<VkVertexInputBindingDivisorDescriptionEXT> vdivs;
                    VkPipelineVertexInputDivisorStateCreateInfoEXT vdiv_ci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
                    VkPipelineRasterizationDepthClipStateCreateInfoEXT dclip_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
                    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvert_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT};
                    VkPipelineViewportDepthClipControlCreateInfoEXT dcc_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
                    VkPipelineRasterizationLineStateCreateInfoEXT lstate_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT};
                    uint32_t has_dr = c.u32();
                    VkPipelineRenderingCreateInfo dr{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
                    std::vector<VkFormat> dr_fmts;
                    if (has_dr) {
                        uint32_t dc = c.u32(); dr_fmts.resize(dc);
                        for (uint32_t i = 0; i < dc; ++i) c.pod(dr_fmts[i]);
                        dr.colorAttachmentCount = dc; dr.pColorAttachmentFormats = dc ? dr_fmts.data() : nullptr;
                        dr.depthAttachmentFormat = (VkFormat)c.u32();
                        dr.stencilAttachmentFormat = (VkFormat)c.u32();
                    }
                    if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                        uint32_t em = c.u32();
                        if (em & (1u << 0)) {
                            c.pod(ms_st); ms_st.pNext = nullptr; ms_st.pSampleMask = nullptr;
                            uint8_t hsm = c.u8(); ms_mask = c.u32();
                            if (hsm) ms_st.pSampleMask = &ms_mask;
                        }
                        if (em & (1u << 1)) { tess_st.patchControlPoints = c.u32(); has_tess = (tess_st.patchControlPoints > 0); }
                        if (em & (1u << 2)) {
                            uint32_t vc = c.u32(); vdivs.resize(vc);
                            for (uint32_t k = 0; k < vc; ++k) c.pod(vdivs[k]);
                            if (vc && has_vdiv) {
                                vdiv_ci.vertexBindingDivisorCount = vc; vdiv_ci.pVertexBindingDivisors = vdivs.data();
                                vi.pNext = &vdiv_ci;
                            }
                        }
                        auto link_rs = [&](void* s) {
                            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(rs.pNext));
                            rs.pNext = s;
                        };
                        if (em & (1u << 3)) { dclip_ci.depthClipEnable = (VkBool32)c.u32(); if (has_dclip) link_rs(&dclip_ci); }
                        if (em & (1u << 4)) { pvert_ci.provokingVertexMode = (VkProvokingVertexModeEXT)c.u32(); if (has_pvert) link_rs(&pvert_ci); }
                        if (em & (1u << 5)) { dcc_ci.negativeOneToOne = (VkBool32)c.u32(); if (has_dcc) vp_st.pNext = &dcc_ci; }
                        if (em & (1u << 6)) {
                            dr.viewMask = c.u32();
                            uint32_t vpc = c.u32(), scc = c.u32();
                            if (!has_svp) vp_st.viewportCount = vpc;
                            if (!has_ssc) vp_st.scissorCount = scc;
                        }
                        if (em & (1u << 7)) {
                            lstate_ci.lineRasterizationMode = (VkLineRasterizationModeEXT)c.u32();
                            lstate_ci.stippledLineEnable = (VkBool32)c.u32();
                            lstate_ci.lineStippleFactor = c.u32();
                            lstate_ci.lineStipplePattern = (uint16_t)c.u32();
                            if (has_line_rast) link_rs(&lstate_ci);
                        }
                    }
                    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
                    gpci.pNext = has_dr ? &dr : nullptr;
                    gpci.stageCount = stc; gpci.pStages = stc ? stages.data() : nullptr;
                    gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
                    gpci.pTessellationState = has_tess ? &tess_st : nullptr;
                    gpci.pViewportState = &vp_st; gpci.pRasterizationState = &rs;
                    gpci.pMultisampleState = &ms_st;
                    gpci.pDepthStencilState = hds ? &ds : nullptr;
                    gpci.pColorBlendState = &cb_st;
                    gpci.pDynamicState = dsc ? &dyn_st : nullptr;
                    gpci.layout = lookup(pls, plid);
                    gpci.renderPass = lookup(rps, rpid);
                    gpci.subpass = subp;
                    VkPipeline p = VK_NULL_HANDLE;
                    if (gpci.layout && stc > 0 && CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &p) == VK_SUCCESS && p) pipes[id] = p;
                    break;
                }
                case SMCL_OP_CREATE_COMP_PIPE: {
                    uint64_t id = c.u64(), plid = c.u64(), mid = c.u64();
                    std::string nm = c.str();
                    VkShaderModule sm = lookup(mods, mid);
                    uint8_t has_inline = c.u8();
                    if (has_inline) {
                        uint64_t h0 = c.u64(), h1 = c.u64();
                        if (!sm) sm = get_or_create_inline_mod(h0, h1, pool_dir, zstd);
                    }
                    uint8_t has_spec = c.u8();
                    std::vector<VkSpecializationMapEntry> se;
                    std::vector<uint8_t> sd;
                    VkSpecializationInfo si{};
                    if (has_spec) {
                        uint32_t ec = c.u32(); se.resize(ec);
                        for (uint32_t k = 0; k < ec; ++k) c.pod(se[k]);
                        uint32_t dsz = c.u32();
                        const uint8_t* dp_b = c.bytes(dsz);
                        if (dp_b && dsz) sd.assign(dp_b, dp_b + dsz);
                        si = {ec, ec ? se.data() : nullptr, sd.size(), sd.empty() ? nullptr : sd.data()};
                    }
                    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, nm.empty() ? "main" : nm.c_str(), has_spec ? &si : nullptr};
                    cpci.layout = lookup(pls, plid);
                    VkPipeline p = VK_NULL_HANDLE;
                    if (cpci.layout && cpci.stage.module && CreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p) == VK_SUCCESS && p) pipes[id] = p;
                    break;
                }
                case SMCL_OP_ALLOC_DS: {
                    uint64_t dsid = c.u64(), dslid = c.u64();
                    VkDescriptorSet ds = alloc_ds(lookup(dsls, dslid));
                    if (ds) dss[dsid] = ds;
                    break;
                }
                case SMCL_OP_UPDATE_DS: {
                    uint32_t wc = c.u32();
                    std::vector<VkWriteDescriptorSet> ws;
                    std::vector<std::vector<VkDescriptorBufferInfo>> bis(wc);
                    std::vector<std::vector<VkDescriptorImageInfo>> iis(wc);
                    std::vector<std::vector<VkBufferView>> tvs(wc);
                    for (uint32_t i = 0; i < wc; ++i) {
                        uint64_t dsid = c.u64();
                        uint32_t b = c.u32(), ae = c.u32(), dc = c.u32(), dt = c.u32();
                        uint8_t kind = c.u8();
                        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                        w.dstSet = lookup(dss, dsid); w.dstBinding = b; w.dstArrayElement = ae;
                        w.descriptorCount = dc; w.descriptorType = (VkDescriptorType)dt;
                        if (kind == 1) {
                            bis[i].resize(dc);
                            for (uint32_t k = 0; k < dc; ++k) {
                                VkBuffer lb = lookup(bufs, c.u64());
                                uint64_t bo = c.u64(), br = c.u64();
                                if (!lb) { bis[i][k].buffer = dummy_buf; bis[i][k].offset = 0; bis[i][k].range = 256; }
                                else { bis[i][k].buffer = lb; bis[i][k].offset = bo; bis[i][k].range = br; }
                            }
                            w.pBufferInfo = bis[i].data();
                        } else if (kind == 2) {
                            iis[i].resize(dc);
                            for (uint32_t k = 0; k < dc; ++k) {
                                VkSampler ls = lookup(samps, c.u64());
                                VkImageView lv = lookup(views, c.u64());
                                VkImageLayout lay = (VkImageLayout)c.u32();
                                if (w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
                                    iis[i][k].sampler = ls ? ls : dummy_samp;
                                    iis[i][k].imageView = VK_NULL_HANDLE;
                                } else if (w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                                    iis[i][k].sampler = ls ? ls : dummy_samp;
                                    iis[i][k].imageView = lv ? lv : dummy_view;
                                } else {
                                    iis[i][k].sampler = VK_NULL_HANDLE;
                                    iis[i][k].imageView = lv ? lv : dummy_view;
                                }
                                iis[i][k].imageLayout = (lay == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_GENERAL : lay;
                            }
                            w.pImageInfo = iis[i].data();
                        } else if (kind == 3) {
                            tvs[i].resize(dc);
                            for (uint32_t k = 0; k < dc; ++k) {
                                VkBufferView lbv = lookup(bviews, c.u64());
                                tvs[i][k] = lbv ? lbv : dummy_bview;
                            }
                            w.pTexelBufferView = tvs[i].data();
                        }
                        if (w.dstSet && dc > 0 && (w.pBufferInfo || w.pImageInfo || w.pTexelBufferView)) ws.push_back(w);
                    }
                    if (!ws.empty()) UpdateDescriptorSets(dev, (uint32_t)ws.size(), ws.data(), 0, nullptr);
                    break;
                }
                case SMCL_OP_POOL_BLOB_REF: {
                    uint64_t mid = c.u64(), off = c.u64(), sz = c.u64(), h0 = c.u64(), h1 = c.u64();
                    std::string pf = find_pool_file(pool_dir, h0, h1, "mem");
                    std::vector<uint8_t> blob;
                    auto pit = mapped_ptrs.find(mid);
                    if (!pf.empty() && pit != mapped_ptrs.end() && zstd.read_file(pf, blob)) {
                        size_t cp_sz = std::min<size_t>(blob.size(), (size_t)sz);
                        if (off + cp_sz <= mem_sizes[mid]) std::memcpy(pit->second + off, blob.data(), cp_sz);
                    }
                    break;
                }
                case SMCL_OP_BUF_DELTA:
                case SMCL_OP_BUF_DELTA_XOR: {
                    uint64_t mid = c.u64(), off = c.u64();
                    uint32_t slen = c.u32();
                    const uint8_t* ptr = c.bytes(slen);
                    auto pit = mapped_ptrs.find(mid);
                    if (ptr && pit != mapped_ptrs.end() && off + slen <= mem_sizes[mid]) {
                        uint8_t* dst = pit->second + off;
                        if (op == SMCL_OP_BUF_DELTA_XOR) {
                            for (uint32_t k = 0; k < slen; ++k) dst[k] ^= ptr[k];
                        } else {
                            std::memcpy(dst, ptr, slen);
                        }
                    }
                    break;
                }
                case SMCL_OP_SUBMIT_CB_POOL: {
                    uint64_t h0 = c.u64(), h1 = c.u64(); uint32_t raw_len = c.u32();
                    (void)raw_len;
                    uint64_t ck = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
                    auto it = cb_cache.find(ck);
                    if (it == cb_cache.end()) {
                        std::string pf = find_pool_file(pool_dir, h0, h1, "cb");
                        std::vector<uint8_t> bin;
                        if (!pf.empty() && zstd.read_file(pf, bin)) it = cb_cache.emplace(ck, std::move(bin)).first;
                    }
                    if (it != cb_cache.end()) replay_cb_blob(it->second);
                    break;
                }
                case SMCL_OP_PRESENT: {
                    uint64_t iid = c.u64(); uint32_t w = c.u32(), h = c.u32(), fmt = c.u32();
                    if (!render_out.empty() && fid >= dump_from) {
                        char opath[512];
                        snprintf(opath, sizeof(opath), "%s/replay_f%06llu.ppm", render_out.c_str(), (unsigned long long)fid);
                        double mean = 0.0;
                        if (dump_present_ppm(iid, w, h, (VkFormat)fmt, opath, mean)) {
                            rendered_cnt++;
                            if (rendered_cnt <= 5 || (rendered_cnt % 15) == 0) {
                                printf("[smrast_replay --render] Frame %llu -> %s (%ux%u, mean=%.2f)\n",
                                       (unsigned long long)fid, opath, w, h, mean);
                                fflush(stdout);
                            }
                        }
                    }
                    break;
                }
                // Skip legacy summary-only telemetry opcodes cleanly
                case SMCL_OP_COPY_BUF: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 24); break; }
                case SMCL_OP_COPY_BUF_TO_IMG: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 20); break; }
                case SMCL_OP_BEGIN_RENDERING: c.bytes(12); break;
                case SMCL_OP_END_RENDERING: break;
                case SMCL_OP_BIND_PIPE: c.bytes(9); break;
                case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.bytes(20); break;
                case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.bytes(36); break;
                case SMCL_OP_DISPATCH: c.bytes(12); break;
                case SMCL_OP_DISPATCH_IND: c.bytes(16); break;
                case SMCL_OP_REPEAT_RP_BLOCK: c.bytes(12); break;
                default:
                    fprintf(stderr, "[replay] ERROR: unknown op 0x%02x at off=%zu/%zu\n", op, c.off, c.len);
                    c.ok = false;
                    return false;
            }
        }
        return c.ok;
    }
};

struct ReplayStats {
    uint64_t frames = 0, gops = 0, raw_bytes = 0, draws = 0, dispatches = 0;
    uint64_t rp_begins = 0, rp_repeats = 0, buf_deltas = 0, buf_delta_bytes = 0;
    uint64_t pool_refs = 0, pool_missing = 0, shaders = 0, copies = 0;
    uint64_t cb_submits = 0, presents = 0, init_ops = 0, decode_errors = 0;
};

} // namespace

static void sm_replay_crash_handler(int sig) {
    void* bt[32];
    int n = backtrace(bt, 32);
    fprintf(stderr, "\n[smrast_replay] FATAL SIGNAL %d:\n", sig);
    backtrace_symbols_fd(bt, n, 2);
    _exit(128 + sig);
}

int main(int argc, char** argv) {
    signal(SIGSEGV, sm_replay_crash_handler);
    signal(SIGABRT, sm_replay_crash_handler);
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <calllog_dir> [--verify] [--vk-check <icd.so>] [--render <out_dir> --icd <icd.so> [--max-frames N]]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    std::string pool_dir = dir + "/pool";
    std::string vk_icd, render_out;
    bool verify_mem = false;
    uint64_t max_frames = 0, dump_from = 0;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--verify") == 0) verify_mem = true;
        else if ((strcmp(argv[i], "--vk-check") == 0 || strcmp(argv[i], "--icd") == 0) && i + 1 < argc) vk_icd = argv[++i];
        else if (strcmp(argv[i], "--render") == 0 && i + 1 < argc) render_out = argv[++i];
        else if (strcmp(argv[i], "--max-frames") == 0 && i + 1 < argc) max_frames = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--dump-from") == 0 && i + 1 < argc) dump_from = strtoull(argv[++i], nullptr, 10);
    }

    ZstdDec zstd;
    if (!zstd.init()) fprintf(stderr, "[smrast_replay] WARNING: libzstd.so.1 not available\n");

    std::vector<std::string> frame_files;
    if (DIR* d = opendir(dir.c_str())) {
        while (auto* e = readdir(d)) {
            std::string name = e->d_name;
            if (name.size() > 6 && name[0] == 'f' && name.find(".smcl") != std::string::npos) frame_files.push_back(name);
        }
        closedir(d);
    }
    std::sort(frame_files.begin(), frame_files.end());
    if (max_frames > 0 && frame_files.size() > max_frames) frame_files.resize((size_t)max_frames);

    // Offline 100% Vulkan Render Mode (--render <out_dir> --icd <libvulkan_smrast.so>)
    if (!render_out.empty()) {
        if (vk_icd.empty()) { fprintf(stderr, "[smrast_replay] ERROR: --render requires --icd <libvulkan_smrast.so>\n"); return 1; }
        mkdir(render_out.c_str(), 0755);
        VkReplayEngine eng;
        if (!eng.init(vk_icd)) { fprintf(stderr, "[smrast_replay] ERROR: failed to initialize Vulkan ICD %s\n", vk_icd.c_str()); return 2; }
        std::string init_path = dir + "/init.smcl.zst";
        struct stat st{};
        if (stat(init_path.c_str(), &st) != 0) init_path = dir + "/init.smcl";
        size_t rendered = 0;
        if (stat(init_path.c_str(), &st) == 0) {
            std::vector<uint8_t> init_pkt;
            if (!zstd.read_file(init_path, init_pkt) || init_pkt.size() < 16) {
                fprintf(stderr, "[smrast_replay] ERROR: unreadable %s\n", init_path.c_str());
                return 2;
            }
            Cursor ic{init_pkt.data(), init_pkt.size(), 0, true};
            uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
            if (im != 0x003230494C434D53ull || iv != 2u) {
                fprintf(stderr, "[smrast_replay] ERROR: bad init.smcl header\n");
                return 2;
            }
            if (!eng.exec_stream(ic, pool_dir, zstd, "", 0, rendered)) {
                fprintf(stderr, "[smrast_replay] ERROR: failed replaying init.smcl\n");
                return 2;
            }
        }
        printf("[smrast_replay --render] Reconstructed init objects: mems=%zu bufs=%zu imgs=%zu views=%zu mods=%zu pipes=%zu dss=%zu\n",
               eng.mems.size(), eng.bufs.size(), eng.imgs.size(), eng.views.size(), eng.mods.size(), eng.pipes.size(), eng.dss.size());
        fflush(stdout);
        size_t fi = 0;
        for (const auto& fn : frame_files) {
            std::vector<uint8_t> pkt;
            if (!zstd.read_file(dir + "/" + fn, pkt) || pkt.size() < 28) continue;
            Cursor fc{pkt.data(), pkt.size(), 0, true};
            uint64_t magic = fc.u64(), fid = fc.u64(); (void)fc.u32(); (void)fc.u32(); (void)fc.u32();
            if (magic != 0x0031304C434D53ull) continue;
            eng.exec_stream(fc, pool_dir, zstd, render_out, fid, rendered, dump_from);
            fi++;
            if ((fi % 100) == 0) {
                printf("[smrast_replay --render] Progress: %zu/%zu frames (fid=%llu, pipes=%zu, mems=%zu, rendered=%zu)\n",
                       fi, frame_files.size(), (unsigned long long)fid, eng.pipes.size(), eng.mems.size(), rendered);
                fflush(stdout);
            }
        }
        printf("[smrast_replay --render] DONE! Offline-rendered %zu/%zu frames -> %s (img_ovl_dedicated=%llu)\n",
               rendered, frame_files.size(), render_out.c_str(), (unsigned long long)eng.stat_img_ovl_dedicated);
        fflush(stdout); fflush(stderr);
        _exit((rendered > 0) ? 0 : 2);
    }

    // Fast Decode & Verify Mode (--verify)
    ReplayStats st{};
    std::unordered_map<uint64_t, std::vector<uint8_t>> vmem;
    auto verify_stream = [&](Cursor& c, bool is_init) {
        auto skip_stage_extras = [&]() {
            uint8_t has_inline = c.u8();
            if (has_inline) {
                uint64_t h0 = c.u64(), h1 = c.u64();
                if (find_pool_file(pool_dir, h0, h1, "spv").empty()) st.pool_missing++;
            }
            uint8_t has_spec = c.u8();
            if (has_spec) {
                uint32_t ec = c.u32();
                c.bytes(ec * sizeof(VkSpecializationMapEntry));
                uint32_t dsz = c.u32();
                c.bytes(dsz);
            }
        };
        while (c.ok && c.off < c.len) {
            uint8_t op = c.u8();
            if (is_init) st.init_ops++;
            switch (op) {
                case SMCL_OP_ALLOC_MEM: (void)c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); break;
                case SMCL_OP_FREE_MEM: (void)c.u64(); break;
                case SMCL_OP_CREATE_BUFFER: (void)c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); break;
                case SMCL_OP_BIND_BUF_MEM: (void)c.u64(); (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_GET_BDA: (void)c.u64(); (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_CREATE_IMAGE: (void)c.u64(); c.bytes(11 * 4); break;
                case SMCL_OP_CREATE_IMAGE_V2: { (void)c.u64(); c.bytes(11 * 4); uint32_t vfc = c.u32(); c.bytes(vfc * sizeof(VkFormat)); break; }
                case SMCL_OP_BIND_IMG_MEM: (void)c.u64(); (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_CREATE_SWAPCHAIN_IMG: (void)c.u64(); c.bytes(12); break;
                case SMCL_OP_CREATE_IMG_VIEW: (void)c.u64(); (void)c.u64(); c.bytes(7 * 4 + 4); break;
                case SMCL_OP_CREATE_IMG_VIEW_V2: {
                    (void)c.u64(); (void)c.u64(); c.bytes(7 * 4 + 4);
                    uint8_t em = c.u8();
                    if (em & 1u) (void)c.u32();
                    if (em & 2u) c.bytes(4);
                    if (em & 4u) c.bytes(8);
                    break;
                }
                case SMCL_OP_CREATE_BUF_VIEW: (void)c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_CREATE_SAMPLER: (void)c.u64(); c.bytes(sizeof(VkSamplerCreateInfo)); break;
                case SMCL_OP_CREATE_SAMPLER_V2: {
                    (void)c.u64(); c.bytes(sizeof(VkSamplerCreateInfo));
                    uint8_t em = c.u8();
                    if (em & 1u) c.bytes(sizeof(VkClearColorValue) + 4);
                    if (em & 2u) (void)c.u32();
                    break;
                }
                case SMCL_OP_SHADER_MODULE: {
                    (void)c.u64(); (void)c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                    st.shaders++;
                    if (find_pool_file(pool_dir, h0, h1, "spv").empty()) st.pool_missing++;
                    break;
                }
                case SMCL_OP_CREATE_DSL: { (void)c.u64(); (void)c.u32(); uint32_t cnt = c.u32(); c.bytes(cnt * 16); break; }
                case SMCL_OP_CREATE_PIPE_LAYOUT: {
                    (void)c.u64(); uint32_t sc = c.u32(); c.bytes(sc * 8);
                    uint32_t pc = c.u32(); c.bytes(pc * sizeof(VkPushConstantRange));
                    break;
                }
                case SMCL_OP_CREATE_RENDER_PASS: {
                    (void)c.u64(); uint32_t ac = c.u32(); c.bytes(ac * sizeof(VkAttachmentDescription));
                    uint32_t sc = c.u32();
                    for (uint32_t s = 0; s < sc; ++s) {
                        uint32_t cc = c.u32(); c.bytes(cc * sizeof(VkAttachmentReference));
                        uint32_t hd = c.u32(); if (hd) c.bytes(sizeof(VkAttachmentReference));
                        uint32_t ic = c.u32(); c.bytes(ic * sizeof(VkAttachmentReference));
                    }
                    break;
                }
                case SMCL_OP_CREATE_FRAMEBUFFER: { (void)c.u64(); (void)c.u64(); c.bytes(12); uint32_t ac = c.u32(); c.bytes(ac * 8); break; }
                case SMCL_OP_CREATE_GFX_PIPE:
                case SMCL_OP_CREATE_GFX_PIPE_V2: {
                    (void)c.u64(); (void)c.u64(); (void)c.u64(); (void)c.u32();
                    uint32_t stc = c.u32();
                    for (uint32_t i = 0; i < stc; ++i) { (void)c.u32(); (void)c.u64(); (void)c.str(); skip_stage_extras(); }
                    uint32_t vbc = c.u32(); c.bytes(vbc * sizeof(VkVertexInputBindingDescription));
                    uint32_t vac = c.u32(); c.bytes(vac * sizeof(VkVertexInputAttributeDescription));
                    c.bytes(sizeof(VkPipelineInputAssemblyStateCreateInfo));
                    c.bytes(sizeof(VkPipelineRasterizationStateCreateInfo));
                    uint32_t hds = c.u32(); if (hds) c.bytes(sizeof(VkPipelineDepthStencilStateCreateInfo));
                    uint32_t cbc = c.u32(); c.bytes(cbc * sizeof(VkPipelineColorBlendAttachmentState));
                    c.bytes(16 + 8); // blendConstants + logicOpEnable + logicOp
                    uint32_t has_svp = c.u32(); if (has_svp) c.bytes(sizeof(VkViewport));
                    uint32_t has_ssc = c.u32(); if (has_ssc) c.bytes(sizeof(VkRect2D));
                    uint32_t dsc = c.u32(); c.bytes(dsc * sizeof(VkDynamicState));
                    uint32_t has_dr = c.u32();
                    if (has_dr) { uint32_t dc = c.u32(); c.bytes(dc * sizeof(VkFormat) + 8); }
                    if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                        uint32_t em = c.u32();
                        if (em & (1u << 0)) c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                        if (em & (1u << 1)) (void)c.u32();
                        if (em & (1u << 2)) { uint32_t vc = c.u32(); c.bytes(vc * sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                        if (em & (1u << 3)) (void)c.u32();
                        if (em & (1u << 4)) (void)c.u32();
                        if (em & (1u << 5)) (void)c.u32();
                        if (em & (1u << 6)) c.bytes(12);
                        if (em & (1u << 7)) c.bytes(16);
                    }
                    break;
                }
                case SMCL_OP_CREATE_COMP_PIPE: {
                    (void)c.u64(); (void)c.u64(); (void)c.u64(); (void)c.str(); skip_stage_extras();
                    break;
                }
                case SMCL_OP_ALLOC_DS: (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_POOL_BLOB_REF: {
                    uint64_t mem = c.u64(), off = c.u64(); (void)c.u64(); uint64_t h0 = c.u64(), h1 = c.u64();
                    st.pool_refs++;
                    std::string pf = find_pool_file(pool_dir, h0, h1, "mem");
                    if (pf.empty()) st.pool_missing++;
                    else if (verify_mem) {
                        std::vector<uint8_t> blob;
                        if (zstd.read_file(pf, blob)) {
                            auto& dst = vmem[mem];
                            if (dst.size() < off + blob.size()) dst.resize((size_t)(off + blob.size()));
                            std::memcpy(dst.data() + off, blob.data(), blob.size());
                        } else st.pool_missing++;
                    }
                    break;
                }
                case SMCL_OP_BUF_DELTA:
                case SMCL_OP_BUF_DELTA_XOR: {
                    uint64_t mem = c.u64(), off = c.u64(); uint32_t slen = c.u32();
                    const uint8_t* ptr = c.bytes(slen);
                    st.buf_deltas++; st.buf_delta_bytes += slen;
                    if (verify_mem && ptr) {
                        auto& dst = vmem[mem];
                        if (dst.size() < off + slen) dst.resize((size_t)(off + slen));
                        if (op == SMCL_OP_BUF_DELTA_XOR) for (uint32_t k = 0; k < slen; ++k) dst[off + k] ^= ptr[k];
                        else std::memcpy(dst.data() + off, ptr, slen);
                    }
                    break;
                }
                case SMCL_OP_UPDATE_DS: {
                    uint32_t wc = c.u32();
                    for (uint32_t i = 0; i < wc; ++i) {
                        (void)c.u64(); (void)c.u32(); (void)c.u32(); uint32_t dc = c.u32(); (void)c.u32(); uint8_t kind = c.u8();
                        if (kind == 1) c.bytes(dc * 24);
                        else if (kind == 2) c.bytes(dc * 20);
                        else if (kind == 3) c.bytes(dc * 8);
                    }
                    break;
                }
                case SMCL_OP_SUBMIT_CB_POOL: {
                    uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                    st.cb_submits++;
                    if (find_pool_file(pool_dir, h0, h1, "cb").empty()) st.pool_missing++;
                    break;
                }
                case SMCL_OP_PRESENT: c.bytes(20); st.presents++; break;
                case SMCL_OP_COPY_BUF: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 24); st.copies++; break; }
                case SMCL_OP_COPY_BUF_TO_IMG: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 20); st.copies++; break; }
                case SMCL_OP_BEGIN_RENDERING: c.bytes(12); st.rp_begins++; break;
                case SMCL_OP_END_RENDERING: break;
                case SMCL_OP_BIND_PIPE: c.bytes(9); break;
                case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.bytes(20); st.draws++; break;
                case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.bytes(36); st.draws++; break;
                case SMCL_OP_DISPATCH: c.bytes(12); st.dispatches++; break;
                case SMCL_OP_DISPATCH_IND: c.bytes(16); st.dispatches++; break;
                case SMCL_OP_REPEAT_RP_BLOCK: c.bytes(12); st.rp_repeats++; break;
                default: st.decode_errors++; c.ok = false; break;
            }
        }
        if (!c.ok) st.decode_errors++;
    };
    {
        std::string init_path = dir + "/init.smcl.zst";
        struct stat ist{};
        if (stat(init_path.c_str(), &ist) != 0) init_path = dir + "/init.smcl";
        std::vector<uint8_t> ipkt;
        if (stat(init_path.c_str(), &ist) == 0 && zstd.read_file(init_path, ipkt) && ipkt.size() >= 16) {
            Cursor ic{ipkt.data(), ipkt.size(), 0, true};
            uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
            if (im == 0x003230494C434D53ull && iv == 2u) verify_stream(ic, true);
            else st.decode_errors++;
        }
    }
    for (const auto& fn : frame_files) {
        std::vector<uint8_t> pkt;
        if (!zstd.read_file(dir + "/" + fn, pkt) || pkt.size() < 28) { st.decode_errors++; continue; }
        Cursor c{pkt.data(), pkt.size(), 0, true};
        uint64_t magic = c.u64(); (void)c.u64(); uint32_t is_gop = c.u32(); (void)c.u32(); (void)c.u32();
        if (magic != 0x0031304C434D53ull) { st.decode_errors++; continue; }
        st.frames++; if (is_gop) st.gops++; st.raw_bytes += pkt.size();
        verify_stream(c, false);
    }
    printf("[smrast_replay] Dir: %s\n", dir.c_str());
    printf("  Frames: %llu (GOPs=%llu, Presents=%llu), Raw=%.2f MB, DecodeErrors=%llu\n",
           (unsigned long long)st.frames, (unsigned long long)st.gops, (unsigned long long)st.presents,
           (double)st.raw_bytes / (1024.0 * 1024.0), (unsigned long long)st.decode_errors);
    printf("  CB_Submits=%llu, Draws=%llu, Dispatches=%llu, RPs=%llu, RP_Repeats=%llu, BufDeltas=%llu (%.2f MB), PoolMissing=%llu\n",
           (unsigned long long)st.cb_submits, (unsigned long long)st.draws, (unsigned long long)st.dispatches,
           (unsigned long long)st.rp_begins, (unsigned long long)st.rp_repeats,
           (unsigned long long)st.buf_deltas, (double)st.buf_delta_bytes / (1024.0 * 1024.0),
           (unsigned long long)st.pool_missing);
    return (st.decode_errors == 0 && st.pool_missing == 0) ? 0 : 2;
}
