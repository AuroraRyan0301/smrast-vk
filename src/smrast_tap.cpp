#include "smrast_internal.h"
#include "smrast_tap.h"
#include "smrast/tap/visibility_provider.h"
#include "smrast/tap/async_writer.h"
#include "smrast/tap/output_pipeline.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <algorithm>
#include <unistd.h>
#include <sys/stat.h>

bool g_sm_tap_enabled = false;
std::atomic<int> g_sm_tap_mode{0};
static thread_local bool t_pass2_active = false;

namespace {

constexpr uint64_t kTapMagic = 0x0031305041544D53ull; // "SMTAP01\0"
constexpr VkDeviceSize kStagingCapacity = 512ull * 1024ull * 1024ull; // 512 MB staging pool

struct TapCopySlot {
    SmCommandBuffer* scb = nullptr;
    bool submitted = false;
    uint32_t rp_idx = 0;
    uint32_t att_idx = 0; // 0..7 color, 0xFFFF depth, 0xFFFE pre_ui_midpass
    uint32_t width = 0;
    uint32_t height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t bpp = 4;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    char tag[32]{};
};

struct TapRpLog {
    uint32_t rp_idx = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t color_count = 0;
    VkFormat color_fmts[SM_MAX_MRT]{};
    bool color_swapchain[SM_MAX_MRT]{};
    bool color_wrote[SM_MAX_MRT]{};
    VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
    bool depth_wrote = false;
    uint32_t draw_count = 0;
    uint64_t vert_count = 0;
    bool any_blend = false;
    bool any_depth_write = false;
    uint64_t first_vs = 0, first_fs = 0;
    uint64_t last_vs = 0, last_fs = 0;
    std::vector<uint64_t> uniq_fs;
};

struct TapDrawMeta {
    uint32_t draw_id = 0;
    uint32_t rp_idx = 0;
    uint64_t vs_hash = 0;
    uint64_t fs_hash = 0;
    uint32_t cnt = 0;
    uint32_t inst = 0;
    uint8_t  indexed = 0;
    uint64_t vb0_key = 0;
    uint64_t ib_key = 0;
    uint64_t ind_key = 0;
};

struct TapState {
    std::mutex mtx;
    std::string dir;
    bool inited = false;
    bool continuous = false;
    uint64_t auto_probe_frame = 0;
    smrast::tap::AsyncTapWriter async_writer;

    // Configured capture filters (env or tap.req)
    int32_t preui_rp = -1;
    uint64_t preui_first_fs = 0;
    int32_t gbuf_rp = -1;
    std::unordered_set<uint64_t> skip_fs;
    std::unordered_set<uint64_t> skip_vs;
    std::unordered_set<uint64_t> skip_vb0;
    std::unordered_set<uint32_t> skip_draws;

    // Same-frame dual-execute state (mode == 3): Pass 1 warms up, Pass 2 (vis) & Pass 3 (hidden) replay exact same CBs
    std::unordered_set<uint64_t> dual_skip_vb0;
    std::unordered_set<uint64_t> dual_skip_ib;
    std::unordered_set<uint64_t> dual_skip_ind;
    std::unordered_set<uint64_t> dual_skip_fs;
    std::unordered_set<uint32_t> dual_skip_draws;
    bool     dual_auto_roi_en = false;
    uint32_t dual_roi_x0 = 460, dual_roi_y0 = 220, dual_roi_x1 = 820, dual_roi_y1 = 719;
    float    dual_roi_min_z = 0.04f; // Reverse-Z near-camera foreground threshold
    int  dual_warmup = 0;
    bool pass2_active = false;
    bool pass2_apply_skip = false;
    bool pass2_preui_done = false;
    uint32_t pass2_skipped = 0;
    void (*dual_replay_fn)(SmQueue* q, const std::vector<const std::vector<SmSecCmd>*>& cbs) = nullptr;
    std::unordered_map<SmCommandBuffer*, std::vector<SmSecCmd>> dual_cbs;
    std::vector<SmCommandBuffer*> dual_submit_order;
    std::condition_variable dual_cv;
    bool dual_hold_active = false;
    std::unordered_set<VkFence> dual_held_fences;
    std::unordered_map<VkSemaphore, uint64_t> dual_held_sem_min;

    // Per-device staging buffer (lazily allocated)
    SmDevice* dev = nullptr;
    VkBuffer staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    uint8_t* staging_ptr = nullptr;
    VkDeviceSize staging_used = 0;

    // Per-pixel draw_id GPU stamper (lazily allocated)
    VkShaderModule id_mod = VK_NULL_HANDLE;
    VkDescriptorSetLayout id_dsl = VK_NULL_HANDLE;
    VkPipelineLayout id_pl = VK_NULL_HANDLE;
    VkPipeline id_pipe = VK_NULL_HANDLE;
    VkDescriptorPool id_dp = VK_NULL_HANDLE;
    static constexpr uint32_t kIdDsRing = 256u;
    VkDescriptorSet id_ds[kIdDsRing]{};
    uint32_t id_ds_cursor = 0;
    VkBuffer id_buf = VK_NULL_HANDLE;
    VkDeviceMemory id_mem = VK_NULL_HANDLE;
    VkDeviceSize id_buf_cap = 0;
    VkBuffer map_buf = VK_NULL_HANDLE;
    VkDeviceMemory map_mem = VK_NULL_HANDLE;
    bool id_init_failed = false;

    // Active frame state
    uint64_t frame_id = 0;
    uint32_t next_rp_idx = 0;
    uint32_t next_draw_id = 0;
    bool preui_captured_this_frame = false;
    bool id_buf_cleared_this_frame = false;
    std::vector<TapRpLog> rps;
    std::vector<TapDrawMeta> draws;
    std::vector<TapCopySlot> copies;
};

TapState g_tap;

static void parse_hex_set(const char* s, std::unordered_set<uint64_t>& out) {
    if (!s || !*s) return;
    std::string str(s);
    size_t pos = 0;
    while (pos < str.size()) {
        size_t comma = str.find(',', pos);
        std::string tok = (comma == std::string::npos) ? str.substr(pos) : str.substr(pos, comma - pos);
        if (!tok.empty()) {
            uint64_t v = strtoull(tok.c_str(), nullptr, 16);
            if (v) out.insert(v);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
}

static bool ensure_staging_locked(SmDevice* dev) {
    if (g_tap.staging_buf && g_tap.dev == dev) return true;
    if (!dev || !dev->real_dev || !dev->pd) return false;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = kStagingCapacity;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &g_tap.staging_buf) != VK_SUCCESS)
        return false;
    VkMemoryRequirements mr{};
    dev->fn.GetBufferMemoryRequirements(dev->real_dev, g_tap.staging_buf, &mr);
    uint32_t mt = sm_find_mem_type(dev->pd, mr.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
    if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &g_tap.staging_mem) != VK_SUCCESS) {
        dev->fn.DestroyBuffer(dev->real_dev, g_tap.staging_buf, nullptr);
        g_tap.staging_buf = VK_NULL_HANDLE;
        return false;
    }
    dev->fn.BindBufferMemory(dev->real_dev, g_tap.staging_buf, g_tap.staging_mem, 0);
    void* ptr = nullptr;
    if (dev->fn.MapMemory(dev->real_dev, g_tap.staging_mem, 0, kStagingCapacity, 0, &ptr) != VK_SUCCESS) {
        dev->fn.DestroyBuffer(dev->real_dev, g_tap.staging_buf, nullptr);
        dev->fn.FreeMemory(dev->real_dev, g_tap.staging_mem, nullptr);
        g_tap.staging_buf = VK_NULL_HANDLE;
        g_tap.staging_mem = VK_NULL_HANDLE;
        return false;
    }
    g_tap.staging_ptr = (uint8_t*)ptr;
    g_tap.dev = dev;
    g_tap.staging_used = 0;
    fprintf(stderr, "[SmTap] Allocated %llu MB host-visible staging buffer\n",
            (unsigned long long)(kStagingCapacity >> 20));
    return true;
}

static bool ensure_id_pipeline_locked(SmDevice* dev) {
    if (g_tap.id_pipe && g_tap.dev == dev) return true;
    if (g_tap.id_init_failed || !dev || !dev->real_dev || !dev->pd) return false;
    if (!ensure_staging_locked(dev)) return false;

    std::string spv_path;
    const std::string& sd = sm_config().shader_dir;
    if (!sd.empty())
        spv_path = sd + "/smrast_tap_id.comp.spv";
    else
        spv_path = "./build/smrast_tap_id.comp.spv";
    FILE* f = fopen(spv_path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "[SmTap] WARN: cannot open %s (draw_id export disabled)\n", spv_path.c_str());
        g_tap.id_init_failed = true;
        return false;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> code((size_t)sz / 4u);
    if (sz <= 0 || fread(code.data(), 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        g_tap.id_init_failed = true;
        return false;
    }
    fclose(f);

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, (size_t)sz, code.data()};
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &g_tap.id_mod) != VK_SUCCESS) {
        g_tap.id_init_failed = true; return false;
    }
    VkDescriptorSetLayoutBinding b[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, b};
    dev->fn.CreateDescriptorSetLayout(dev->real_dev, &dslci, nullptr, &g_tap.id_dsl);
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &g_tap.id_dsl, 1, &pcr};
    dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &g_tap.id_pl);
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, g_tap.id_mod, "main", nullptr};
    cpci.layout = g_tap.id_pl;
    if (dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &g_tap.id_pipe) != VK_SUCCESS) {
        g_tap.id_init_failed = true; return false;
    }

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4u * TapState::kIdDsRing};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, TapState::kIdDsRing, 1, &ps};
    dev->fn.CreateDescriptorPool(dev->real_dev, &dpci, nullptr, &g_tap.id_dp);
    std::vector<VkDescriptorSetLayout> dsls(TapState::kIdDsRing, g_tap.id_dsl);
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, g_tap.id_dp, TapState::kIdDsRing, dsls.data()};
    dev->fn.AllocateDescriptorSets(dev->real_dev, &dsai, g_tap.id_ds);

    auto alloc_dev_buf = [&](VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer& buf, VkDeviceMemory& mem) -> bool {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, buf, &mr);
        uint32_t mt = sm_find_mem_type(dev->pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        dev->fn.BindBufferMemory(dev->real_dev, buf, mem, 0);
        return true;
    };
    g_tap.id_buf_cap = 3840ull * 2160ull * 4ull;
    if (!alloc_dev_buf(g_tap.id_buf_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, g_tap.id_buf, g_tap.id_mem) ||
        !alloc_dev_buf(4096ull * 4ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, g_tap.map_buf, g_tap.map_mem)) {
        g_tap.id_init_failed = true; return false;
    }
    fprintf(stderr, "[SmTap] Per-pixel draw_id GPU stamper ready (%s)\n", spv_path.c_str());
    return true;
}

static bool record_drawid_copy_locked(SmCommandBuffer* scb, uint32_t rp_idx, uint32_t w, uint32_t h) {
    if (!scb || !scb->dev || !scb->real_cb || !g_tap.id_buf) return false;
    if (!ensure_staging_locked(scb->dev)) return false;
    VkDeviceSize bytes = (VkDeviceSize)w * (VkDeviceSize)h * 4ull;
    if (bytes == 0 || bytes > g_tap.id_buf_cap) return false;
    VkDeviceSize aligned_off = (g_tap.staging_used + 255ull) & ~255ull;
    if (aligned_off + bytes > kStagingCapacity) return false;

    auto* dev = scb->dev;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VkBufferCopy bc{0, aligned_off, bytes};
    dev->fn.CmdCopyBuffer(scb->real_cb, g_tap.id_buf, g_tap.staging_buf, 1, &bc);

    TapCopySlot slot{};
    slot.scb = scb;
    slot.submitted = false;
    slot.rp_idx = rp_idx;
    slot.att_idx = 0xFFFDu;
    slot.width = w;
    slot.height = h;
    slot.format = VK_FORMAT_R32_UINT;
    slot.bpp = 4;
    slot.offset = aligned_off;
    slot.size = bytes;
    snprintf(slot.tag, sizeof(slot.tag), "rp%03u_gbuf_drawid", rp_idx);
    g_tap.copies.push_back(slot);
    g_tap.staging_used = aligned_off + bytes;
    return true;
}

static bool record_image_copy_locked(SmCommandBuffer* scb, SmImage* im, uint32_t rp_idx, uint32_t att_idx,
                                     bool is_depth, const char* tag) {
    if (!scb || !im || !scb->dev || !scb->real_cb) return false;
    if (!ensure_staging_locked(scb->dev)) return false;

    uint32_t w = im->extent.width;
    uint32_t h = im->extent.height;
    uint32_t bpp = is_depth ? 4u : sm_format_bpp(im->format);
    if (bpp == 0 || w == 0 || h == 0) return false;
    VkDeviceSize bytes = (VkDeviceSize)w * (VkDeviceSize)h * (VkDeviceSize)bpp;
    VkDeviceSize aligned_off = (g_tap.staging_used + 255ull) & ~255ull;
    if (aligned_off + bytes > kStagingCapacity) return false;

    auto* dev = scb->dev;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

    if (im->attach_buf && (im->attach_dirty || !im->real_img || !im->real_layout_inited || is_depth)) {
        // Note: if msaa_scale > 1, attach_buf is 2W x 2H spatially packed; prefer real_img if resolved.
        if (im->msaa_scale == 1u) {
            VkBufferCopy cp{0, aligned_off, bytes};
            dev->fn.CmdCopyBuffer(scb->real_cb, im->attach_buf, g_tap.staging_buf, 1, &cp);
        } else {
            return false;
        }
    } else if (im->real_img) {
        VkImageAspectFlags aspect = is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->real_img,
            {aspect, 0, 1, 0, 1}};
        dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
        VkBufferImageCopy bic{};
        bic.bufferOffset = aligned_off;
        bic.imageSubresource = {aspect, 0, 0, 1};
        bic.imageExtent = {w, h, 1};
        dev->fn.CmdCopyImageToBuffer(scb->real_cb, im->real_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     g_tap.staging_buf, 1, &bic);
        ib.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &ib);
    } else {
        return false;
    }

    TapCopySlot slot{};
    slot.scb = scb;
    slot.submitted = false;
    slot.rp_idx = rp_idx;
    slot.att_idx = att_idx;
    slot.width = w;
    slot.height = h;
    slot.format = im->format;
    slot.bpp = bpp;
    slot.offset = aligned_off;
    slot.size = bytes;
    snprintf(slot.tag, sizeof(slot.tag), "%s", tag ? tag : "att");
    g_tap.copies.push_back(slot);
    g_tap.staging_used = aligned_off + bytes;
    return true;
}

static void parse_dec_set(const char* s, std::unordered_set<uint32_t>& out) {
    if (!s || !*s) return;
    while (*s) {
        while (*s == ' ' || *s == ',' || *s == ';') ++s;
        if (!*s) break;
        char* end = nullptr;
        unsigned long v = strtoul(s, &end, 10);
        if (end != s) out.insert((uint32_t)v);
        if (end == s) break;
        s = end;
    }
}

static void poll_req_file_locked() {
    std::string req_path = g_tap.dir + "/tap.req";
    if (access(req_path.c_str(), F_OK) != 0) return;
    FILE* f = fopen(req_path.c_str(), "r");
    std::string cmd;
    if (f) {
        char buf[16384]{};
        if (fgets(buf, sizeof(buf), f)) cmd = buf;
        fclose(f);
    }
    unlink(req_path.c_str());
    while (!cmd.empty() && (cmd.back() == '\n' || cmd.back() == '\r' || cmd.back() == ' ')) cmd.pop_back();
    if (cmd.empty() || cmd == "probe") {
        g_sm_tap_mode.store(1, std::memory_order_release);
        fprintf(stderr, "[SmTap] Triggered PROBE for next frame\n");
    } else if (cmd.rfind("capture", 0) == 0) {
        g_sm_tap_mode.store(2, std::memory_order_release);
        fprintf(stderr, "[SmTap] Triggered CAPTURE for next frame\n");
    } else if (cmd.rfind("dual_skip_vb0 ", 0) == 0) {
        g_tap.dual_skip_vb0.clear();
        parse_hex_set(cmd.c_str() + 14, g_tap.dual_skip_vb0);
        fprintf(stderr, "[SmTap] Updated dual_skip_vb0 count=%zu\n", g_tap.dual_skip_vb0.size());
    } else if (cmd.rfind("dual_skip_ib ", 0) == 0) {
        g_tap.dual_skip_ib.clear();
        parse_hex_set(cmd.c_str() + 13, g_tap.dual_skip_ib);
        fprintf(stderr, "[SmTap] Updated dual_skip_ib count=%zu\n", g_tap.dual_skip_ib.size());
    } else if (cmd.rfind("dual_skip_ind ", 0) == 0) {
        g_tap.dual_skip_ind.clear();
        parse_hex_set(cmd.c_str() + 14, g_tap.dual_skip_ind);
        fprintf(stderr, "[SmTap] Updated dual_skip_ind count=%zu\n", g_tap.dual_skip_ind.size());
    } else if (cmd.rfind("dual_skip_fs ", 0) == 0) {
        g_tap.dual_skip_fs.clear();
        parse_hex_set(cmd.c_str() + 13, g_tap.dual_skip_fs);
        fprintf(stderr, "[SmTap] Updated dual_skip_fs count=%zu\n", g_tap.dual_skip_fs.size());
    } else if (cmd.rfind("dual_skip_draws ", 0) == 0) {
        g_tap.dual_skip_draws.clear();
        parse_dec_set(cmd.c_str() + 16, g_tap.dual_skip_draws);
        fprintf(stderr, "[SmTap] Updated dual_skip_draws count=%zu\n", g_tap.dual_skip_draws.size());
    } else if (cmd.rfind("dual_auto_roi ", 0) == 0) {
        uint32_t x0 = 460, y0 = 220, x1 = 820, y1 = 719;
        float mz = 0.04f;
        if (sscanf(cmd.c_str() + 14, "%u,%u,%u,%u,%f", &x0, &y0, &x1, &y1, &mz) >= 4) {
            g_tap.dual_auto_roi_en = true;
            g_tap.dual_roi_x0 = x0; g_tap.dual_roi_y0 = y0;
            g_tap.dual_roi_x1 = x1; g_tap.dual_roi_y1 = y1;
            g_tap.dual_roi_min_z = mz;
            fprintf(stderr, "[SmTap] Enabled dual_auto_roi=[%u,%u,%u,%u] min_z=%.4f\n", x0, y0, x1, y1, mz);
        }
    } else if (cmd.rfind("dual", 0) == 0) {
        g_tap.dual_warmup = 1;
        g_tap.dual_cbs.clear();
        g_tap.dual_submit_order.clear();
        g_sm_tap_mode.store(3, std::memory_order_release);
        fprintf(stderr, "[SmTap] Triggered DUAL same-frame capture+replay (1-frame warmup)\n");
    } else if (cmd.rfind("skip_fs ", 0) == 0) {
        g_tap.skip_fs.clear();
        parse_hex_set(cmd.c_str() + 8, g_tap.skip_fs);
        fprintf(stderr, "[SmTap] Updated skip_fs count=%zu\n", g_tap.skip_fs.size());
    } else if (cmd.rfind("skip_vs ", 0) == 0) {
        g_tap.skip_vs.clear();
        parse_hex_set(cmd.c_str() + 8, g_tap.skip_vs);
        fprintf(stderr, "[SmTap] Updated skip_vs count=%zu\n", g_tap.skip_vs.size());
    } else if (cmd.rfind("preui_fs ", 0) == 0) {
        g_tap.preui_first_fs = strtoull(cmd.c_str() + 9, nullptr, 16);
        fprintf(stderr, "[SmTap] Updated preui_first_fs=0x%llx\n", (unsigned long long)g_tap.preui_first_fs);
    } else if (cmd.rfind("preui_rp ", 0) == 0) {
        g_tap.preui_rp = atoi(cmd.c_str() + 9);
        fprintf(stderr, "[SmTap] Updated preui_rp=%d\n", g_tap.preui_rp);
    } else if (cmd.rfind("gbuf_rp ", 0) == 0) {
        g_tap.gbuf_rp = atoi(cmd.c_str() + 8);
        fprintf(stderr, "[SmTap] Updated gbuf_rp=%d\n", g_tap.gbuf_rp);
    }
}

} // namespace

uint64_t sm_tap_hash_spv(const uint32_t* words, size_t count) {
    if (!words || count == 0) return 0;
    uint64_t h = 14695981039346656037ull;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(words);
    size_t n = count * 4;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

namespace {

struct SmTapConfig {
    std::string dir;
    bool continuous = false;
    uint64_t auto_probe_frame = 0;
    int32_t preui_rp = -1;
    int32_t gbuf_rp = -1;
    uint64_t preui_first_fs = 0;
    std::string skip_fs_csv;
    std::string skip_vs_csv;
    std::string skip_vb0_csv;
};

static SmTapConfig sm_tap_load_config() {
    SmTapConfig cfg{};
    auto env_str = [](const char* k) -> const char* {
        const char* v = getenv(k);
        return (v && *v) ? v : nullptr;
    };
    if (const char* d = env_str("SMRAST_TAP_DIR")) cfg.dir = d;
    if (const char* s = env_str("SMRAST_TAP_CONTINUOUS")) cfg.continuous = (atoi(s) != 0);
    if (const char* s = env_str("SMRAST_TAP_AUTO_PROBE_FRAME")) cfg.auto_probe_frame = strtoull(s, nullptr, 10);
    if (const char* s = env_str("SMRAST_TAP_PREUI_RP")) cfg.preui_rp = atoi(s);
    if (const char* s = env_str("SMRAST_TAP_GBUF_RP")) cfg.gbuf_rp = atoi(s);
    if (const char* s = env_str("SMRAST_TAP_PREUI_FS")) cfg.preui_first_fs = strtoull(s, nullptr, 16);
    if (const char* s = env_str("SMRAST_TAP_SKIP_FS")) cfg.skip_fs_csv = s;
    if (const char* s = env_str("SMRAST_TAP_SKIP_VS")) cfg.skip_vs_csv = s;
    if (const char* s = env_str("SMRAST_TAP_SKIP_VB0")) cfg.skip_vb0_csv = s;
    return cfg;
}

} // namespace

void sm_tap_init_env() {
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    if (g_tap.inited) return;
    g_tap.inited = true;
    const SmTapConfig cfg = sm_tap_load_config();
    if (cfg.dir.empty()) return;
    g_tap.dir = cfg.dir;
    mkdir(g_tap.dir.c_str(), 0755);
    g_sm_tap_enabled = true;
    g_tap.continuous = cfg.continuous;
    g_tap.auto_probe_frame = cfg.auto_probe_frame;
    g_tap.preui_rp = cfg.preui_rp;
    g_tap.gbuf_rp = cfg.gbuf_rp;
    g_tap.preui_first_fs = cfg.preui_first_fs;
    parse_hex_set(cfg.skip_fs_csv.c_str(), g_tap.skip_fs);
    parse_hex_set(cfg.skip_vs_csv.c_str(), g_tap.skip_vs);
    parse_hex_set(cfg.skip_vb0_csv.c_str(), g_tap.skip_vb0);
    if (g_tap.continuous) g_sm_tap_mode.store(2, std::memory_order_release);
    fprintf(stderr, "[SmTap] Enabled dir=%s continuous=%d auto_probe_frame=%llu preui_rp=%d preui_fs=0x%llx gbuf_rp=%d skip_fs=%zu skip_vs=%zu skip_vb0=%zu\n",
            g_tap.dir.c_str(), (int)g_tap.continuous, (unsigned long long)g_tap.auto_probe_frame,
            g_tap.preui_rp, (unsigned long long)g_tap.preui_first_fs, g_tap.gbuf_rp,
            g_tap.skip_fs.size(), g_tap.skip_vs.size(), g_tap.skip_vb0.size());
}

void sm_tap_destroy_device(SmDevice* dev) {
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    if (!dev || g_tap.dev != dev) return;
    if (g_tap.id_pipe) { dev->fn.DestroyPipeline(dev->real_dev, g_tap.id_pipe, nullptr); g_tap.id_pipe = VK_NULL_HANDLE; }
    if (g_tap.id_pl)   { dev->fn.DestroyPipelineLayout(dev->real_dev, g_tap.id_pl, nullptr); g_tap.id_pl = VK_NULL_HANDLE; }
    if (g_tap.id_dsl)  { dev->fn.DestroyDescriptorSetLayout(dev->real_dev, g_tap.id_dsl, nullptr); g_tap.id_dsl = VK_NULL_HANDLE; }
    if (g_tap.id_mod)  { dev->fn.DestroyShaderModule(dev->real_dev, g_tap.id_mod, nullptr); g_tap.id_mod = VK_NULL_HANDLE; }
    if (g_tap.id_dp)   { dev->fn.DestroyDescriptorPool(dev->real_dev, g_tap.id_dp, nullptr); g_tap.id_dp = VK_NULL_HANDLE; }
    if (g_tap.id_buf)  { dev->fn.DestroyBuffer(dev->real_dev, g_tap.id_buf, nullptr); g_tap.id_buf = VK_NULL_HANDLE; }
    if (g_tap.id_mem)  { dev->fn.FreeMemory(dev->real_dev, g_tap.id_mem, nullptr); g_tap.id_mem = VK_NULL_HANDLE; }
    if (g_tap.map_buf) { dev->fn.DestroyBuffer(dev->real_dev, g_tap.map_buf, nullptr); g_tap.map_buf = VK_NULL_HANDLE; }
    if (g_tap.map_mem) { dev->fn.FreeMemory(dev->real_dev, g_tap.map_mem, nullptr); g_tap.map_mem = VK_NULL_HANDLE; }
    if (g_tap.staging_mem) {
        dev->fn.UnmapMemory(dev->real_dev, g_tap.staging_mem);
        dev->fn.FreeMemory(dev->real_dev, g_tap.staging_mem, nullptr);
        g_tap.staging_mem = VK_NULL_HANDLE;
    }
    if (g_tap.staging_buf) {
        dev->fn.DestroyBuffer(dev->real_dev, g_tap.staging_buf, nullptr);
        g_tap.staging_buf = VK_NULL_HANDLE;
    }
    g_tap.staging_ptr = nullptr;
    g_tap.dev = nullptr;
}

void sm_tap_on_begin_rp(SmCommandBuffer* scb) {
    int mode = g_sm_tap_mode.load(std::memory_order_acquire);
    if ((mode == 0 && !t_pass2_active) || !scb) return;
    if (!scb->in_dyn_rendering && (!scb->cur_rp || !scb->cur_fb)) return;
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    TapRpLog log{};
    log.rp_idx = g_tap.next_rp_idx++;
    if (scb->in_dyn_rendering) {
        log.width = scb->dyn_w;
        log.height = scb->dyn_h;
        uint32_t cc = std::min(scb->dyn_col_count, (uint32_t)SM_MAX_MRT);
        log.color_count = cc;
        for (uint32_t i = 0; i < cc; ++i) {
            SmImage* im = scb->dyn_col_imgs[i];
            if (im) {
                log.color_fmts[i] = im->format;
                log.color_swapchain[i] = im->is_swapchain;
            }
        }
        if (scb->dyn_dep_img) log.depth_fmt = scb->dyn_dep_img->format;
    } else {
        log.width = scb->cur_rp_area.extent.width;
        log.height = scb->cur_rp_area.extent.height;
        const auto* rp = scb->cur_rp;
        const auto* fb = scb->cur_fb;
        uint32_t cc = std::min(rp->color_attach_count, (uint32_t)SM_MAX_MRT);
        log.color_count = cc;
        for (uint32_t i = 0; i < cc; ++i) {
            int aidx = rp->color_attach_idxs[i];
            if (aidx >= 0 && (size_t)aidx < fb->attachments.size() && fb->attachments[aidx] && fb->attachments[aidx]->image) {
                SmImage* im = fb->attachments[aidx]->image;
                log.color_fmts[i] = im->format;
                log.color_swapchain[i] = im->is_swapchain;
            }
        }
        if (rp->depth_attach_idx >= 0 && (size_t)rp->depth_attach_idx < fb->attachments.size() &&
            fb->attachments[rp->depth_attach_idx] && fb->attachments[rp->depth_attach_idx]->image) {
            log.depth_fmt = fb->attachments[rp->depth_attach_idx]->image->format;
        }
    }
    scb->tap_rp_idx = log.rp_idx;
    bool p2_auto = (t_pass2_active && !g_tap.pass2_apply_skip && g_tap.dual_auto_roi_en);
    bool is_gbuf_rp = (log.width >= 1280u && log.height >= 720u && (log.color_count == 5u || (p2_auto && log.color_count == 0u)) && log.depth_fmt != VK_FORMAT_UNDEFINED);
    scb->tap_in_gbuf_rp = is_gbuf_rp;
    if (is_gbuf_rp && !g_tap.id_buf_cleared_this_frame && ensure_id_pipeline_locked(scb->dev)) {
        VkDeviceSize clear_bytes = (VkDeviceSize)log.width * (VkDeviceSize)log.height * 4ull;
        if (clear_bytes <= g_tap.id_buf_cap) {
            scb->dev->fn.CmdFillBuffer(scb->real_cb, g_tap.id_buf, 0, clear_bytes, 0xFFFFFFFFu);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT};
            scb->dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            g_tap.id_buf_cleared_this_frame = true;
        }
    }
    g_tap.rps.push_back(std::move(log));
}

bool sm_tap_on_draw(SmCommandBuffer* scb, uint32_t vert_or_idx_cnt, uint32_t inst_cnt, bool indexed, void (*flush_fn)(SmCommandBuffer*, bool), uint64_t ind_key) {
    if (!scb || !scb->cur_gfx_pipe) return false;
    SmPipeline* sp = scb->cur_gfx_pipe;

    uint64_t vb0_key = 0;
    if (scb->vtx_bufs[0]) {
        vb0_key = (uint64_t)(uintptr_t)scb->vtx_bufs[0]->real_buf ^ (scb->vtx_offsets[0] * 0x9E3779B97F4A7C15ull);
    }
    uint64_t ib_key = 0;
    if (scb->idx_buf) {
        ib_key = (uint64_t)(uintptr_t)scb->idx_buf->real_buf ^ (scb->idx_offset * 0x9E3779B97F4A7C15ull);
    }

    // Fast skip-hash / skip-vb0 check (works even when mode == 0 for replay draw filtering!)
    if (!g_tap.skip_fs.empty() || !g_tap.skip_vs.empty() || !g_tap.skip_vb0.empty() || (t_pass2_active && g_tap.pass2_apply_skip)) {
        std::lock_guard<std::mutex> lk(g_tap.mtx);
        if (sp->fs_spv_hash && g_tap.skip_fs.count(sp->fs_spv_hash)) return true;
        if (sp->vs_spv_hash && g_tap.skip_vs.count(sp->vs_spv_hash)) return true;
        if (vb0_key && g_tap.skip_vb0.count(vb0_key)) return true;
        if (t_pass2_active && g_tap.pass2_apply_skip && vb0_key && g_tap.dual_skip_vb0.count(vb0_key)) { g_tap.pass2_skipped++; return true; }
        if (t_pass2_active && g_tap.pass2_apply_skip && ib_key && g_tap.dual_skip_ib.count(ib_key)) { g_tap.pass2_skipped++; return true; }
        if (t_pass2_active && g_tap.pass2_apply_skip && ind_key && g_tap.dual_skip_ind.count(ind_key)) { g_tap.pass2_skipped++; return true; }
        if (t_pass2_active && g_tap.pass2_apply_skip && sp->fs_spv_hash && g_tap.dual_skip_fs.count(sp->fs_spv_hash)) { g_tap.pass2_skipped++; return true; }
    }

    int mode = g_sm_tap_mode.load(std::memory_order_acquire);
    if (mode == 0 && !t_pass2_active) return false;

    bool do_preui = false;
    {
        std::lock_guard<std::mutex> lk(g_tap.mtx);
        bool match_preui_fs = (g_tap.preui_first_fs != 0 &&
            (sp->fs_spv_hash == g_tap.preui_first_fs ||
             (g_tap.preui_first_fs <= 0xFFFFFFFFull && (sp->fs_spv_hash & 0xFFFFFFFFull) == g_tap.preui_first_fs)));
        if (match_preui_fs &&
            !g_tap.preui_captured_this_frame && (scb->in_dyn_rendering || (scb->cur_rp && scb->cur_fb))) {
            g_tap.preui_captured_this_frame = true;
            do_preui = true;
        }
    }
    if (do_preui) {
        if (flush_fn) flush_fn(scb, false);
        std::lock_guard<std::mutex> lk(g_tap.mtx);
        SmImage* im = nullptr;
        if (scb->in_dyn_rendering) {
            im = (scb->dyn_col_count > 0) ? scb->dyn_col_imgs[0] : nullptr;
        } else if (scb->cur_rp && scb->cur_fb) {
            int aidx = (scb->cur_rp->color_attach_count > 0) ? scb->cur_rp->color_attach_idxs[0] : -1;
            if (aidx >= 0 && (size_t)aidx < scb->cur_fb->attachments.size() && scb->cur_fb->attachments[aidx])
                im = scb->cur_fb->attachments[aidx]->image;
        }
        if (im) record_image_copy_locked(scb, im, scb->tap_rp_idx, 0xFFFEu, false, "preui");
    }

    std::lock_guard<std::mutex> lk(g_tap.mtx);
    uint32_t gid = g_tap.next_draw_id++;
    scb->tap_cur_draw_id = gid;
    if (!g_tap.skip_draws.empty() && g_tap.skip_draws.count(gid)) return true;
    if (t_pass2_active && g_tap.pass2_apply_skip && !g_tap.dual_skip_draws.empty() && g_tap.dual_skip_draws.count(gid)) { g_tap.pass2_skipped++; return true; }

    if (scb->tap_in_gbuf_rp || g_tap.draws.size() < 65536u) {
        TapDrawMeta dm{};
        dm.draw_id = gid;
        dm.rp_idx = scb->tap_rp_idx;
        dm.vs_hash = sp->vs_spv_hash;
        dm.fs_hash = sp->fs_spv_hash;
        dm.cnt = vert_or_idx_cnt;
        dm.inst = inst_cnt;
        dm.indexed = indexed ? 1u : 0u;
        dm.vb0_key = vb0_key;
        dm.ib_key = ib_key;
        dm.ind_key = ind_key;
        g_tap.draws.push_back(dm);
    }

    if (scb->tap_rp_idx < g_tap.rps.size()) {
        auto& log = g_tap.rps[scb->tap_rp_idx];
        log.draw_count++;
        log.vert_count += (uint64_t)vert_or_idx_cnt * (uint64_t)std::max(1u, inst_cnt);
        if (sp->blend_enable[0]) log.any_blend = true;
        if (sp->depth_write && sp->depth_test) log.any_depth_write = true;
        if (log.draw_count == 1) {
            log.first_vs = sp->vs_spv_hash;
            log.first_fs = sp->fs_spv_hash;
        }
        log.last_vs = sp->vs_spv_hash;
        log.last_fs = sp->fs_spv_hash;
        if (sp->fs_spv_hash && log.uniq_fs.size() < 32 &&
            std::find(log.uniq_fs.begin(), log.uniq_fs.end(), sp->fs_spv_hash) == log.uniq_fs.end()) {
            log.uniq_fs.push_back(sp->fs_spv_hash);
        }
    }
    return false;
}

void sm_tap_stamp_vis_ids(SmCommandBuffer* scb, uint32_t slot_idx, uint32_t W, uint32_t H,
                          const uint32_t* local_to_global, uint32_t map_count, uint32_t fallback_id) {
    if (!g_sm_tap_enabled || !scb || !scb->tap_in_gbuf_rp || !scb->dev || !scb->real_cb) return;
    bool p2_stamp = (t_pass2_active && !g_tap.pass2_apply_skip && g_tap.dual_auto_roi_en);
    if (g_sm_tap_mode.load(std::memory_order_acquire) == 0 && !p2_stamp) return;
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    if (!ensure_id_pipeline_locked(scb->dev)) return;
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(slot_idx);
    if (!S.vis_buf || !S.tri_setup_buf) return;

    uint32_t cnt = std::min(map_count, 4096u);
    if (cnt > 0 && local_to_global) {
        dev->fn.CmdUpdateBuffer(scb->real_cb, g_tap.map_buf, 0, (VkDeviceSize)cnt * 4ull, local_to_global);
        VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &tb, 0, nullptr, 0, nullptr);
    }

    VkDescriptorSet ds = g_tap.id_ds[g_tap.id_ds_cursor++ % TapState::kIdDsRing];
    VkDescriptorBufferInfo bi[4] = {
        {S.vis_buf, 0, VK_WHOLE_SIZE},
        {S.tri_setup_buf, 0, VK_WHOLE_SIZE},
        {g_tap.map_buf, 0, VK_WHOLE_SIZE},
        {g_tap.id_buf, 0, VK_WHOLE_SIZE}
    };
    VkWriteDescriptorSet w[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
    }
    dev->fn.UpdateDescriptorSets(dev->real_dev, 4, w, 0, nullptr);

    struct { uint32_t width, height, map_count, base_id; } pc = {W, H, cnt, fallback_id};
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_tap.id_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_tap.id_pl, 0, 1, &ds, 0, nullptr);
    dev->fn.CmdPushConstants(scb->real_cb, g_tap.id_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, (W + 15u) / 16u, (H + 15u) / 16u, 1u);

    VkMemoryBarrier cb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cb, 0, nullptr, 0, nullptr);
    scb->comp_state_dirty = true;
}

void sm_tap_on_end_rp(SmCommandBuffer* scb) {
    int mode = g_sm_tap_mode.load(std::memory_order_acquire);
    if ((mode == 0 && !t_pass2_active) || !scb) return;
    if (!scb->in_dyn_rendering && (!scb->cur_rp || !scb->cur_fb)) return;

    std::lock_guard<std::mutex> lk(g_tap.mtx);
    uint32_t rp_idx = scb->tap_rp_idx;
    if (rp_idx >= g_tap.rps.size()) return;
    auto& log = g_tap.rps[rp_idx];

    SmImage* col_imgs[SM_MAX_MRT]{};
    SmImage* dim = nullptr;
    uint32_t cc = 0;
    if (scb->in_dyn_rendering) {
        cc = std::min(scb->dyn_col_count, (uint32_t)SM_MAX_MRT);
        for (uint32_t i = 0; i < cc; ++i) col_imgs[i] = scb->dyn_col_imgs[i];
        dim = scb->dyn_dep_img;
    } else {
        const auto* rp = scb->cur_rp;
        const auto* fb = scb->cur_fb;
        cc = std::min(rp->color_attach_count, (uint32_t)SM_MAX_MRT);
        for (uint32_t i = 0; i < cc; ++i) {
            int aidx = rp->color_attach_idxs[i];
            if (aidx >= 0 && (size_t)aidx < fb->attachments.size() && fb->attachments[aidx])
                col_imgs[i] = fb->attachments[aidx]->image;
        }
        if (rp->depth_attach_idx >= 0 && (size_t)rp->depth_attach_idx < fb->attachments.size() && fb->attachments[rp->depth_attach_idx])
            dim = fb->attachments[rp->depth_attach_idx]->image;
    }

    for (uint32_t i = 0; i < cc; ++i) log.color_wrote[i] = scb->pass_wrote_col[i];
    log.depth_wrote = scb->pass_wrote_dep;

    bool full_res = (log.width >= 1280u && log.height >= 720u);
    bool dump_all = (mode == 1 && full_res && log.draw_count > 0);
    bool cap_mode = (mode == 2 || mode == 3 || t_pass2_active);
    bool dump_preui = (cap_mode && full_res && log.draw_count > 0 &&
        ((g_tap.preui_rp >= 0 && (int32_t)rp_idx == g_tap.preui_rp) ||
         (g_tap.preui_rp < 0 && g_tap.preui_first_fs == 0 && cc == 2 && log.color_fmts[0] == VK_FORMAT_R8G8B8A8_UNORM && log.color_fmts[1] == VK_FORMAT_R8G8B8A8_UNORM)));
    bool p2_gbuf_id = (t_pass2_active && !g_tap.pass2_apply_skip && g_tap.dual_auto_roi_en &&
        full_res && log.draw_count > 0 && (cc == 5 || cc == 0) && dim != nullptr);
    bool dump_gbuf = (cap_mode && !t_pass2_active && full_res && log.draw_count > 0 &&
        ((g_tap.gbuf_rp >= 0 && (int32_t)rp_idx == g_tap.gbuf_rp) ||
         (g_tap.gbuf_rp < 0 && cc == 5 && dim != nullptr)));
    bool dump_swap = (cap_mode && !t_pass2_active && full_res && log.draw_count > 0 && cc >= 1 && log.color_swapchain[0]);

    if (!dump_all && !dump_preui && !dump_gbuf && !dump_swap && !p2_gbuf_id) return;

    if (!p2_gbuf_id) {
        for (uint32_t i = 0; i < cc; ++i) {
            if (!scb->pass_wrote_col[i] && !dump_preui && !dump_gbuf && !dump_swap) continue;
            if (dump_swap && i > 0) continue;
            SmImage* im = col_imgs[i];
            if (!im || im->extent.width < 640u) continue;
            char tag[32];
            if (dump_swap && i == 0) snprintf(tag, sizeof(tag), "rp%03u_swap", rp_idx);
            else if (dump_preui && i == 0) {
                snprintf(tag, sizeof(tag), "rp%03u_preui", rp_idx);
                if (t_pass2_active) g_tap.pass2_preui_done = true;
            }
            else if (dump_gbuf) snprintf(tag, sizeof(tag), "rp%03u_gbuf_c%u", rp_idx, i);
            else snprintf(tag, sizeof(tag), "rp%03u_c%u", rp_idx, i);
            record_image_copy_locked(scb, im, rp_idx, i, false, tag);
        }
    }

    if ((dump_all || dump_gbuf || p2_gbuf_id) && dim && dim->extent.width >= 640u && (scb->pass_wrote_dep || dump_gbuf || p2_gbuf_id)) {
        char tag[32];
        snprintf(tag, sizeof(tag), (dump_gbuf || p2_gbuf_id) ? "rp%03u_gbuf_depth" : "rp%03u_depth", rp_idx);
        record_image_copy_locked(scb, dim, rp_idx, 0xFFFFu, true, tag);
    }
    if ((dump_gbuf || p2_gbuf_id) && g_tap.id_buf_cleared_this_frame) {
        record_drawid_copy_locked(scb, rp_idx, log.width, log.height);
    }
    scb->tap_in_gbuf_rp = false;
}

void sm_tap_register_dual_cb(SmCommandBuffer* scb, std::vector<SmSecCmd>&& cmds) {
    if (!g_sm_tap_enabled || !scb) return;
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    g_tap.dual_cbs[scb] = std::move(cmds);
}

void sm_tap_set_dual_replay_fn(void (*fn)(SmQueue* q, const std::vector<const std::vector<SmSecCmd>*>& cbs)) {
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    g_tap.dual_replay_fn = fn;
}

bool sm_tap_is_pass2_active() {
    return t_pass2_active;
}

bool sm_tap_pass2_preui_done() {
    return g_tap.pass2_preui_done;
}

void sm_tap_on_submit_sync(VkFence fence, const VkSemaphoreSubmitInfo* sig_sems, uint32_t sig_cnt) {
    if (!g_sm_tap_enabled) return;
    if (g_sm_tap_mode.load(std::memory_order_acquire) != 3) return;
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    if (!g_tap.dual_hold_active) return;
    if (fence) g_tap.dual_held_fences.insert(fence);
    if (sig_sems && sig_cnt > 0) {
        for (uint32_t i = 0; i < sig_cnt; ++i) {
            if (sig_sems[i].semaphore && sig_sems[i].value > 0) {
                auto it = g_tap.dual_held_sem_min.find(sig_sems[i].semaphore);
                if (it == g_tap.dual_held_sem_min.end() || sig_sems[i].value < it->second) {
                    g_tap.dual_held_sem_min[sig_sems[i].semaphore] = sig_sems[i].value;
                }
            }
        }
    }
}

bool sm_tap_is_fence_held(VkFence f) {
    if (!g_sm_tap_enabled || !f) return false;
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    return g_tap.dual_hold_active && g_tap.dual_held_fences.count(f) != 0;
}

bool sm_tap_wait_if_fences_held(uint32_t n, const VkFence* f, VkBool32 wait_all, uint64_t timeout_ns) {
    if (!g_sm_tap_enabled || !f || n == 0) return true;
    std::unique_lock<std::mutex> lk(g_tap.mtx);
    if (!g_tap.dual_hold_active) return true;
    uint32_t held_cnt = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (g_tap.dual_held_fences.count(f[i])) held_cnt++;
    }
    // WAIT_ANY with at least one non-held fence must NOT block on Tap's held fences
    const bool must_wait = wait_all ? (held_cnt > 0u) : (held_cnt == n);
    if (!must_wait) return true;
    if (timeout_ns == 0ull) return false; // non-blocking poll -> caller returns VK_TIMEOUT immediately
    const uint64_t clamp_ns = std::min<uint64_t>(timeout_ns, 3000000000ull);
    g_tap.dual_cv.wait_for(lk, std::chrono::nanoseconds(clamp_ns), [] { return !g_tap.dual_hold_active; });
    return !g_tap.dual_hold_active;
}

uint64_t sm_tap_clamp_sem_value(VkSemaphore s, uint64_t val) {
    if (!g_sm_tap_enabled || !s) return val;
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    if (!g_tap.dual_hold_active) return val;
    auto it = g_tap.dual_held_sem_min.find(s);
    if (it != g_tap.dual_held_sem_min.end() && val >= it->second) {
        return (it->second > 0) ? (it->second - 1ull) : 0ull;
    }
    return val;
}

bool sm_tap_wait_if_sems_held(const VkSemaphoreWaitInfo* wi, uint64_t timeout_ns) {
    if (!g_sm_tap_enabled || !wi || !wi->pSemaphores || !wi->pValues || wi->semaphoreCount == 0) return true;
    std::unique_lock<std::mutex> lk(g_tap.mtx);
    if (!g_tap.dual_hold_active) return true;
    uint32_t held_cnt = 0;
    for (uint32_t i = 0; i < wi->semaphoreCount; ++i) {
        auto it = g_tap.dual_held_sem_min.find(wi->pSemaphores[i]);
        if (it != g_tap.dual_held_sem_min.end() && wi->pValues[i] >= it->second) held_cnt++;
    }
    const bool wait_any = (wi->flags & VK_SEMAPHORE_WAIT_ANY_BIT) != 0u;
    const bool must_wait = wait_any ? (held_cnt == wi->semaphoreCount) : (held_cnt > 0u);
    if (!must_wait) return true;
    if (timeout_ns == 0ull) return false;
    const uint64_t clamp_ns = std::min<uint64_t>(timeout_ns, 3000000000ull);
    g_tap.dual_cv.wait_for(lk, std::chrono::nanoseconds(clamp_ns), [] { return !g_tap.dual_hold_active; });
    return !g_tap.dual_hold_active;
}

void sm_tap_on_submit(SmCommandBuffer* const* cbs, uint32_t count) {
    if (!g_sm_tap_enabled || !cbs || count == 0) return;
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    for (uint32_t i = 0; i < count; ++i) {
        SmCommandBuffer* cb = cbs[i];
        if (!cb) continue;
        for (auto& s : g_tap.copies) {
            if (s.scb == cb) s.submitted = true;
        }
        if (!g_tap.pass2_active && g_tap.dual_cbs.count(cb)) {
            g_tap.dual_submit_order.push_back(cb);
        }
    }
}

void sm_tap_on_present(SmQueue* q, SmSwapchain* sc, SmImage* /*present_img*/) {
    if (!g_sm_tap_enabled) return;
    std::lock_guard<std::mutex> lk(g_tap.mtx);
    uint64_t fid = sc ? sc->present_frames : g_tap.frame_id;
    int mode = g_sm_tap_mode.load(std::memory_order_acquire);

    bool any_submitted = false;
    for (const auto& s : g_tap.copies) if (s.submitted) { any_submitted = true; break; }

    if ((mode != 0 || any_submitted) && (!g_tap.rps.empty() || any_submitted)) {
        if (q && q->dev) {
            std::lock_guard<std::mutex> qlk(q->mtx);
            VkResult qwr = q->dev->fn.QueueWaitIdle(q->real_q);
            if (qwr != VK_SUCCESS) {
                fprintf(stderr, "[SmTap] ERROR: QueueWaitIdle failed (r=%d) at frame %llu; aborting tap readback\n",
                        (int)qwr, (unsigned long long)fid);
                return;
            }
        }

        // 1. Write pass_map JSON on probe frames
        if (mode == 1 && !g_tap.rps.empty()) {
            char jpath[512];
            snprintf(jpath, sizeof(jpath), "%s/pass_map_f%06llu.json", g_tap.dir.c_str(), (unsigned long long)fid);
            FILE* jf = fopen(jpath, "w");
            if (jf) {
                fprintf(jf, "{\"frame_id\":%llu,\"rp_count\":%zu,\"copies\":%zu,\"rps\":[\n",
                        (unsigned long long)fid, g_tap.rps.size(), g_tap.copies.size());
                for (size_t i = 0; i < g_tap.rps.size(); ++i) {
                    const auto& r = g_tap.rps[i];
                    fprintf(jf, "  {\"rp\":%u,\"w\":%u,\"h\":%u,\"cc\":%u,\"draws\":%u,\"verts\":%llu,"
                                "\"blend\":%d,\"dwrite\":%d,\"dfmt\":%u,\"dwrote\":%d,"
                                "\"first_vs\":\"%016llx\",\"first_fs\":\"%016llx\","
                                "\"last_vs\":\"%016llx\",\"last_fs\":\"%016llx\",\"cfmts\":[",
                            r.rp_idx, r.width, r.height, r.color_count, r.draw_count,
                            (unsigned long long)r.vert_count, (int)r.any_blend, (int)r.any_depth_write,
                            (unsigned)r.depth_fmt, (int)r.depth_wrote,
                            (unsigned long long)r.first_vs, (unsigned long long)r.first_fs,
                            (unsigned long long)r.last_vs, (unsigned long long)r.last_fs);
                    for (uint32_t c = 0; c < r.color_count; ++c)
                        fprintf(jf, "%s%u", c ? "," : "", (unsigned)r.color_fmts[c]);
                    fprintf(jf, "],\"cswap\":[");
                    for (uint32_t c = 0; c < r.color_count; ++c)
                        fprintf(jf, "%s%d", c ? "," : "", (int)r.color_swapchain[c]);
                    fprintf(jf, "],\"uniq_fs\":[");
                    for (size_t u = 0; u < r.uniq_fs.size(); ++u)
                        fprintf(jf, "%s\"%016llx\"", u ? "," : "", (unsigned long long)r.uniq_fs[u]);
                    fprintf(jf, "]}%s\n", (i + 1 < g_tap.rps.size()) ? "," : "");
                }
                fprintf(jf, "]}\n");
                fclose(jf);
                fprintf(stderr, "[SmTap] Wrote %s (%zu RPs, %zu total copies, %.1f MB)\n",
                        jpath, g_tap.rps.size(), g_tap.copies.size(), (double)g_tap.staging_used / (1024.0 * 1024.0));
            }
        }

        // 2. Write ONLY submitted copies via atomic FrameTransaction (all planes before manifest, N14 / 5.4)!
        std::vector<TapCopySlot> remaining;
        size_t written = 0;
        smrast::tap::TapFrameManifest sw_man{};
        sw_man.backend = "sw_smrast";
        sw_man.icd_path = "libvulkan_smrast.so";
        sw_man.device_name = "SmRast Compute Software Rasterizer";
        sw_man.frame_id = fid;
        std::vector<smrast::tap::AsyncTapWriter::Job> sw_tx_jobs;
        if (g_tap.staging_ptr) {
            for (const auto& s : g_tap.copies) {
                if (!s.submitted) {
                    remaining.push_back(s);
                    continue;
                }
                char bpath[512];
                char relname[256];
                snprintf(relname, sizeof(relname), "f%06llu_%s_fmt%u.bin",
                         (unsigned long long)fid, s.tag, (unsigned)s.format);
                snprintf(bpath, sizeof(bpath), "%s/%s", g_tap.dir.c_str(), relname);
                std::vector<uint8_t> raw_bytes = smrast::tap::build_tap_raw_plane_bytes(
                    fid, s.rp_idx, s.att_idx, s.width, s.height, static_cast<uint32_t>(s.format), s.bpp,
                    g_tap.staging_ptr + s.offset, static_cast<size_t>(s.size));
                sw_tx_jobs.push_back(smrast::tap::AsyncTapWriter::make_atomic_binary_job(bpath, {}, std::move(raw_bytes)));
                written++;
                if (sw_man.width == 0u && s.width > 0u) {
                    sw_man.width = s.width;
                    sw_man.height = s.height;
                    sw_man.metrics.total_pixels = static_cast<uint64_t>(s.width) * static_cast<uint64_t>(s.height);
                }
                char fmt_s[32];
                snprintf(fmt_s, sizeof(fmt_s), "VK_FORMAT_%u", (unsigned)s.format);
                sw_man.planes.push_back({s.tag, relname, fmt_s, s.width, s.height,
                                         smrast::common::EvidenceClass::VerifiedNativeReference});
            }
        }
        if (written > 0 && !g_tap.draws.empty()) {
            char dpath[512];
            snprintf(dpath, sizeof(dpath), "%s/f%06llu_draws.jsonl", g_tap.dir.c_str(), (unsigned long long)fid);
            std::string dbody;
            dbody.reserve(g_tap.draws.size() * 160u);
            char lbuf[320];
            for (const auto& d : g_tap.draws) {
                int n = snprintf(lbuf, sizeof(lbuf),
                                 "{\"id\":%u,\"rp\":%u,\"vs\":\"%016llx\",\"fs\":\"%016llx\",\"idx\":%u,\"cnt\":%u,\"inst\":%u,\"vb0\":\"%016llx\",\"ib\":\"%016llx\",\"ind\":\"%016llx\"}\n",
                                 d.draw_id, d.rp_idx, (unsigned long long)d.vs_hash, (unsigned long long)d.fs_hash,
                                 (unsigned)d.indexed, d.cnt, d.inst, (unsigned long long)d.vb0_key, (unsigned long long)d.ib_key, (unsigned long long)d.ind_key);
                if (n > 0) dbody.append(lbuf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(lbuf)) - 1)));
            }
            sw_tx_jobs.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(dpath, std::move(dbody)));
        }
        bool frame_write_ok = true;
        if (written > 0) {
            const uint64_t errs_before = g_tap.async_writer.error_count();
            char mpath[512];
            snprintf(mpath, sizeof(mpath), "%s/f%06llu_manifest.json", g_tap.dir.c_str(), (unsigned long long)fid);
            auto commit_job = smrast::tap::AsyncTapWriter::make_atomic_text_job(
                mpath, smrast::tap::format_tap_frame_manifest_json(sw_man));
            g_tap.async_writer.enqueue_frame_transaction(std::move(sw_tx_jobs), std::move(commit_job));
            g_tap.async_writer.flush_and_check();
            if (g_tap.async_writer.error_count() > errs_before) {
                frame_write_ok = false;
                fprintf(stderr, "[SmTap] ERROR: Frame %llu write FAILED (%zu planes rolled back, manifest withheld): %s\n",
                        (unsigned long long)fid, written, g_tap.async_writer.last_error().c_str());
                written = 0;
            }
        }
        if (frame_write_ok && (written > 0 || !remaining.empty())) {
            fprintf(stderr, "[SmTap] Frame %llu: wrote %zu submitted planes (%zu draws), carried %zu pending next-frame planes\n",
                    (unsigned long long)fid, written, g_tap.draws.size(), remaining.size());
        }

        g_tap.rps.clear();
        g_tap.draws.clear();
        g_tap.copies = std::move(remaining);
        if (g_tap.copies.empty()) g_tap.staging_used = 0;
        g_tap.next_rp_idx = 0;
        g_tap.next_draw_id = 0;
        g_tap.preui_captured_this_frame = false;
        g_tap.id_buf_cleared_this_frame = false;

        // 3. Same-Frame Dual-Execute: 1-frame warmup so ALL CBs of Frame N+1 are mirrored, then Pass 2 (vis) + Pass 3 (hidden)!
        if (mode == 3 && g_tap.dual_warmup > 0) {
            g_tap.dual_warmup--;
            for (SmCommandBuffer* cb : g_tap.dual_submit_order) g_tap.dual_cbs.erase(cb);
            g_tap.dual_submit_order.clear();
            if (g_tap.dual_warmup == 0) {
                g_tap.dual_hold_active = true;
                g_tap.dual_held_fences.clear();
                g_tap.dual_held_sem_min.clear();
            }
            fprintf(stderr, "[SmTap] Frame %llu DUAL warmup done (remaining unsubmitted CBs=%zu, hold_sync=%d); next frame will run Pass 2 (vis) + Pass 3 (hidden)\n",
                    (unsigned long long)fid, g_tap.dual_cbs.size(), (int)g_tap.dual_hold_active);
        } else if (mode == 3 && g_tap.dual_replay_fn && !g_tap.dual_submit_order.empty()) {
            // Stop mirroring new CBs immediately so background threads cannot mutate dual_cbs during Pass 2/3!
            if (!g_tap.continuous) g_sm_tap_mode.store(0, std::memory_order_release);
            // Take local owned copies of the submitted CBs (zero dangling pointers if dual_cbs is cleared/rehashed!)
            std::vector<std::vector<SmSecCmd>> owned_cbs;
            std::unordered_set<SmCommandBuffer*> seen_cb;
            for (SmCommandBuffer* cb : g_tap.dual_submit_order) {
                if (!seen_cb.insert(cb).second) continue;
                auto it = g_tap.dual_cbs.find(cb);
                if (it != g_tap.dual_cbs.end() && !it->second.empty()) owned_cbs.push_back(std::move(it->second));
            }
            g_tap.dual_cbs.clear();
            g_tap.dual_submit_order.clear();

            if (!owned_cbs.empty()) {
                std::vector<const std::vector<SmSecCmd>*> ordered;
                ordered.reserve(owned_cbs.size());
                for (const auto& v : owned_cbs) ordered.push_back(&v);
                auto replay_fn = g_tap.dual_replay_fn;
                auto run_pass = [&](bool apply_skip, const char* suffix) {
                    t_pass2_active = true;
                    g_tap.pass2_active = true;
                    g_tap.pass2_apply_skip = apply_skip;
                    g_tap.pass2_preui_done = false;
                    g_tap.pass2_skipped = 0;
                    g_tap.rps.clear(); g_tap.draws.clear(); g_tap.copies.clear();
                    g_tap.staging_used = 0; g_tap.next_rp_idx = 0; g_tap.next_draw_id = 0;
                    g_tap.preui_captured_this_frame = false; g_tap.id_buf_cleared_this_frame = false;
                    g_tap.mtx.unlock();
                    replay_fn(q, ordered);
                    g_tap.mtx.lock();
                    t_pass2_active = false;
                    size_t pw = 0;
                    if (g_tap.staging_ptr) {
                        for (const auto& s : g_tap.copies) {
                            if (g_tap.dual_auto_roi_en && !strstr(s.tag, "preui")) continue;
                            char bpath[512];
                            snprintf(bpath, sizeof(bpath), "%s/f%06llu_%s_%s_fmt%u.bin",
                                     g_tap.dir.c_str(), (unsigned long long)fid, s.tag, suffix, (unsigned)s.format);
                            FILE* bf = fopen(bpath, "wb");
                            if (bf) {
                                SmTapFileHeader hdr{kTapMagic, fid, s.rp_idx, s.att_idx, s.width, s.height, (uint32_t)s.format, s.bpp};
                                fwrite(&hdr, sizeof(hdr), 1, bf);
                                fwrite(g_tap.staging_ptr + s.offset, 1, (size_t)s.size, bf);
                                fclose(bf);
                                pw++;
                            }
                        }
                    }
                    fprintf(stderr, "[SmTap] Frame %llu DUAL %s: replayed %zu CBs, wrote %zu planes (apply_skip=%d, skipped=%u, skip_vb0=%zu, skip_ib=%zu, skip_draws=%zu)\n",
                            (unsigned long long)fid, suffix, ordered.size(), pw, (int)apply_skip, g_tap.pass2_skipped,
                            g_tap.dual_skip_vb0.size(), g_tap.dual_skip_ib.size(), g_tap.dual_skip_draws.size());
                };
                // Hold q->mtx across BOTH p2vis and p3hid so dxvk-submit cannot interleave Frame N+1 CBs or wait-semaphores onto q->real_q!
                g_tap.mtx.unlock();
                {
                    std::lock_guard<std::mutex> qlk(q->mtx);
                    g_tap.mtx.lock();
                    run_pass(false, "p2vis");
                    if (g_tap.dual_auto_roi_en && g_tap.staging_ptr) {
                        // Scan ALL (gbuf_drawid, gbuf_depth) RP pairs (including Z-Prepass rp17 + G-Buffer rp18..62!)
                        g_tap.dual_skip_draws.clear();
                        size_t total_sel_px = 0;
                        size_t rps_scanned = 0;
                        for (const auto& id_s : g_tap.copies) {
                            if (!strstr(id_s.tag, "gbuf_drawid")) continue;
                            const TapCopySlot* dep_s = nullptr;
                            for (const auto& ds : g_tap.copies) {
                                if (ds.rp_idx == id_s.rp_idx && strstr(ds.tag, "gbuf_depth")) { dep_s = &ds; break; }
                            }
                            if (!dep_s || id_s.width != dep_s->width || id_s.height != dep_s->height) continue;
                            rps_scanned++;
                            const uint32_t W = id_s.width, H = id_s.height;
                            const uint32_t* ids = reinterpret_cast<const uint32_t*>(g_tap.staging_ptr + id_s.offset);
                            const float* dep = reinterpret_cast<const float*>(g_tap.staging_ptr + dep_s->offset);
                            std::unordered_map<uint32_t, uint32_t> tot_px, roi_px;
                            for (uint32_t y = 0; y < H; ++y) {
                                bool in_y = (y >= g_tap.dual_roi_y0 && y <= g_tap.dual_roi_y1);
                                const uint32_t row = y * W;
                                for (uint32_t x = 0; x < W; ++x) {
                                    uint32_t did = ids[row + x];
                                    if (did == 0xFFFFFFFFu) continue;
                                    tot_px[did]++;
                                    if (in_y && x >= g_tap.dual_roi_x0 && x <= g_tap.dual_roi_x1 && dep[row + x] >= g_tap.dual_roi_min_z) {
                                        roi_px[did]++;
                                    }
                                }
                            }
                            for (const auto& kv : roi_px) {
                                uint32_t did = kv.first, rpx = kv.second, tpx = tot_px[did];
                                if (rpx >= 16u && (uint64_t)rpx * 100ull >= (uint64_t)tpx * 60ull) {
                                    if (g_tap.dual_skip_draws.insert(did).second) total_sel_px += tpx;
                                }
                            }
                        }
                        fprintf(stderr, "[SmTap] Frame %llu Auto-ROI[%u,%u,%u,%u z>=%.4f] scanned %zu RPs -> selected %zu foreground draw_ids (%zu px) for p3hid!\n",
                                (unsigned long long)fid, g_tap.dual_roi_x0, g_tap.dual_roi_y0, g_tap.dual_roi_x1, g_tap.dual_roi_y1,
                                g_tap.dual_roi_min_z, rps_scanned, g_tap.dual_skip_draws.size(), total_sel_px);
                    }
                    run_pass(true,  "p3hid");
                    g_tap.mtx.unlock();
                }
                g_tap.mtx.lock();
                g_tap.pass2_active = false;
                g_tap.pass2_apply_skip = false;
                g_tap.dual_hold_active = false;
                g_tap.dual_held_fences.clear();
                g_tap.dual_held_sem_min.clear();
                g_tap.dual_cv.notify_all();
                g_tap.rps.clear(); g_tap.draws.clear(); g_tap.copies.clear();
                g_tap.staging_used = 0; g_tap.next_rp_idx = 0; g_tap.next_draw_id = 0;
                g_tap.preui_captured_this_frame = false; g_tap.id_buf_cleared_this_frame = false;
            }
        } else if (!g_tap.continuous && mode != 0) {
            g_sm_tap_mode.store(0, std::memory_order_release);
        }
    } else {
        g_tap.rps.clear();
        g_tap.draws.clear();
        if (g_tap.copies.empty()) g_tap.staging_used = 0;
        g_tap.next_rp_idx = 0;
        g_tap.next_draw_id = 0;
        g_tap.preui_captured_this_frame = false;
        g_tap.id_buf_cleared_this_frame = false;
    }

    g_tap.frame_id = fid + 1;
    if (g_tap.auto_probe_frame != 0 && g_tap.frame_id == g_tap.auto_probe_frame) {
        g_sm_tap_mode.store(1, std::memory_order_release);
        fprintf(stderr, "[SmTap] Auto-probe armed for frame %llu\n", (unsigned long long)g_tap.frame_id);
    }
    poll_req_file_locked();
}
