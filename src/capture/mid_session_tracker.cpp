// Live Mid-Session GPU & Vulkan State Snapshot Tracker & Exporter ("SMSN01")
// Linked exclusively into libVkLayer_SMRAST_calllog.so alongside replay/snapshot.o and replay/zstd_pool.o.

#include "smrast/capture/mid_session_snapshot.h"
#include "smrast/capture/live_dump_writer.h"
#include <cmath>
#include "smrast/capture/calllog_internal.h"
#include "smrast/common/host_quota.h"
#include "smrast_snap_msaa_spv.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>

namespace smrast::capture {

using namespace smrast::replay;

namespace {

constexpr uint64_t kMidSnapStagingBytes  = 32ull * 1024ull * 1024ull;
constexpr uint64_t kMidSnapStagingMin    =  4ull * 1024ull * 1024ull;
constexpr uint64_t kMidSnapMemChunkBytes = 32ull * 1024ull * 1024ull;

inline void put_u8(std::vector<uint8_t>& b, uint8_t v) { b.push_back(v); }
inline void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4u);
}
inline void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8u);
}
template <typename T>
inline void put_pod(std::vector<uint8_t>& b, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t type_bits,
                       VkMemoryPropertyFlags req) noexcept {
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    return UINT32_MAX;
}

// Ordered HOST_VISIBLE candidates for snapshot staging: prefer system-RAM (non-DEVICE_LOCAL)
// HOST_CACHED types first so 7+ GB VRAM games (cyberpunk_2077, silent_hill_2) never OOM in BAR1/VRAM.
void collect_mem_types_readback(const VkPhysicalDeviceMemoryProperties& mp, uint32_t type_bits,
                                std::vector<uint32_t>& out) {
    out.clear();
    auto push_unique = [&](uint32_t i) {
        if (std::find(out.begin(), out.end(), i) == out.end()) out.push_back(i);
    };
    const VkMemoryPropertyFlags tiers[] = {
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
    };
    // Pass 0: avoid DEVICE_LOCAL (use host system RAM); Pass 1: allow DEVICE_LOCAL as last resort
    for (int pass = 0; pass < 2; ++pass) {
        for (VkMemoryPropertyFlags req : tiers) {
            for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
                if ((type_bits & (1u << i)) == 0u) continue;
                const VkMemoryPropertyFlags pf = mp.memoryTypes[i].propertyFlags;
                if ((pf & req) != req) continue;
                const bool is_dl = (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u;
                if ((pass == 0 && !is_dl) || (pass == 1 && is_dl)) push_unique(i);
            }
        }
    }
}

VkAccessFlags snap_access_for_layout(VkImageLayout lay, bool is_src) noexcept {
    switch (lay) {
        case VK_IMAGE_LAYOUT_UNDEFINED:
            return 0u;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
            return VK_ACCESS_TRANSFER_READ_BIT;
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            return VK_ACCESS_TRANSFER_WRITE_BIT;
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
            return VK_ACCESS_MEMORY_READ_BIT;
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
            return VK_ACCESS_MEMORY_READ_BIT;
        default:
            return is_src ? (VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT)
                          : (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    }
}

struct MidStagingBuf {
    const MidSnapDeviceCtx* d = nullptr;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t* ptr = nullptr;
    VkDeviceSize cap = 0ull;
    VkDeviceAddress bda = 0ull;
    uint32_t mti = UINT32_MAX;
    bool coherent = true;

    ~MidStagingBuf() { destroy(); }

    void destroy() {
        if (!d) return;
        if (ptr && mem && d->UnmapMemory) d->UnmapMemory(d->device, mem);
        if (buf && d->DestroyBuffer) d->DestroyBuffer(d->device, buf, nullptr);
        if (mem && d->FreeMemory) d->FreeMemory(d->device, mem, nullptr);
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        ptr = nullptr;
        cap = 0ull;
        bda = 0ull;
        mti = UINT32_MAX;
        d = nullptr;
    }

    bool init(const MidSnapDeviceCtx* ctx, VkDeviceSize bytes, bool want_bda, std::string* err_out) {
        destroy();
        d = ctx;
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (want_bda && d->has_bda) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, usage,
                               VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        VkResult rc = d->CreateBuffer(d->device, &bci, nullptr, &buf);
        if (rc != VK_SUCCESS || !buf) {
            if (err_out) {
                *err_out = "failed creating mid-session snapshot staging buffer (bytes=" +
                           std::to_string((unsigned long long)bytes) + ", want_bda=" +
                           std::to_string((int)(want_bda && d->has_bda)) + ", rc=" + std::to_string((int)rc) + ")";
            }
            destroy();
            return false;
        }
        VkMemoryRequirements mr{};
        d->GetBufferMemoryRequirements(d->device, buf, &mr);
        std::vector<uint32_t> mtis;
        collect_mem_types_readback(d->mem_props, mr.memoryTypeBits, mtis);
        if (mtis.empty()) {
            if (err_out) {
                *err_out = "no HOST_VISIBLE memory type for mid-session snapshot staging buffer (typeBits=0x" +
                           std::to_string(mr.memoryTypeBits) + ")";
            }
            destroy();
            return false;
        }
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0u};
        VkResult last_alloc_rc = VK_ERROR_OUT_OF_HOST_MEMORY;
        uint32_t chosen_mti = UINT32_MAX;
        for (uint32_t cand : mtis) {
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                     (want_bda && d->has_bda) ? &afi : nullptr, mr.size, cand};
            VkDeviceMemory try_mem = VK_NULL_HANDLE;
            const VkResult arc = d->AllocateMemory(d->device, &mai, nullptr, &try_mem);
            if (arc == VK_SUCCESS && try_mem) {
                const VkResult brc = d->BindBufferMemory(d->device, buf, try_mem, 0);
                if (brc == VK_SUCCESS) {
                    void* p = nullptr;
                    const VkResult mrc = d->MapMemory(d->device, try_mem, 0, mr.size, 0, &p);
                    if (mrc == VK_SUCCESS && p) {
                        mem = try_mem;
                        ptr = static_cast<uint8_t*>(p);
                        chosen_mti = cand;
                        break;
                    }
                    last_alloc_rc = mrc;
                } else {
                    last_alloc_rc = brc;
                }
                d->FreeMemory(d->device, try_mem, nullptr);
            } else {
                last_alloc_rc = arc;
            }
        }
        if (chosen_mti == UINT32_MAX || !mem || !ptr) {
            if (err_out) {
                *err_out = "failed allocating/mapping mid-session snapshot staging memory (bytes=" +
                           std::to_string((unsigned long long)bytes) + ", mr.size=" +
                           std::to_string((unsigned long long)mr.size) + ", tried=" +
                           std::to_string(mtis.size()) + " memTypes, last_rc=" + std::to_string((int)last_alloc_rc) + ")";
            }
            destroy();
            return false;
        }
        mti = chosen_mti;
        coherent = ((d->mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u);
        cap = bytes;
        if (want_bda && d->has_bda && d->GetBufferDeviceAddress) {
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buf};
            bda = d->GetBufferDeviceAddress(d->device, &ai);
        }
        return true;
    }

    bool init_with_fallback(const MidSnapDeviceCtx* ctx, VkDeviceSize pref_bytes, VkDeviceSize min_bytes,
                            bool want_bda, std::string* err_out) {
        const VkDeviceSize ladder[] = {
            pref_bytes,
            32ull * 1024ull * 1024ull,
            16ull * 1024ull * 1024ull,
             8ull * 1024ull * 1024ull,
             4ull * 1024ull * 1024ull,
        };
        std::string last_err;
        VkDeviceSize prev_try = 0ull;
        for (VkDeviceSize sz : ladder) {
            if (sz > pref_bytes || sz < min_bytes || sz == prev_try) continue;
            prev_try = sz;
            if (init(ctx, sz, want_bda, &last_err)) {
                if (sz != pref_bytes) {
                    fprintf(stderr,
                            "[SmCallLog] Mid-session staging fallback succeeded: %llu MiB (pref=%llu MiB, mti=%u, flags=0x%x)\n",
                            (unsigned long long)(sz / (1024ull * 1024ull)),
                            (unsigned long long)(pref_bytes / (1024ull * 1024ull)),
                            mti,
                            mti < ctx->mem_props.memoryTypeCount ? ctx->mem_props.memoryTypes[mti].propertyFlags : 0u);
                }
                return true;
            }
            fprintf(stderr, "[SmCallLog] Mid-session staging attempt %llu MiB failed: %s\n",
                    (unsigned long long)(sz / (1024ull * 1024ull)), last_err.c_str());
        }
        if (err_out) *err_out = last_err;
        return false;
    }

    void invalidate() const {
        if (coherent || !d || !d->InvalidateMappedMemoryRanges || !mem) return;
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mem, 0ull, VK_WHOLE_SIZE};
        d->InvalidateMappedMemoryRanges(d->device, 1u, &r);
    }
};

struct MidTemp1xImg {
    const MidSnapDeviceCtx* d = nullptr;
    VkImage im = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;

    ~MidTemp1xImg() { destroy(); }
    void destroy() {
        if (!d) return;
        if (im && d->DestroyImage) d->DestroyImage(d->device, im, nullptr);
        if (mem && d->FreeMemory) d->FreeMemory(d->device, mem, nullptr);
        im = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        d = nullptr;
    }

    bool init(const MidSnapDeviceCtx* ctx, uint32_t w, uint32_t h, uint32_t slices,
              VkFormat fmt, VkImageUsageFlags usage, std::string* err_out) {
        destroy();
        d = ctx;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = slices;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (d->CreateImage(d->device, &ici, nullptr, &im) != VK_SUCCESS || !im) {
            if (err_out) *err_out = "failed creating temp 1x image for MSAA snapshot extraction";
            destroy();
            return false;
        }
        VkMemoryRequirements mr{};
        d->GetImageMemoryRequirements(d->device, im, &mr);
        uint32_t mti = find_mem_type(d->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mti >= d->mem_props.memoryTypeCount) mti = find_mem_type(d->mem_props, mr.memoryTypeBits, 0u);
        if (mti >= d->mem_props.memoryTypeCount) {
            if (err_out) *err_out = "no suitable memory type for MSAA 1x temp image";
            destroy();
            return false;
        }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
        if (d->AllocateMemory(d->device, &mai, nullptr, &mem) != VK_SUCCESS || !mem) {
            if (err_out) *err_out = "failed allocating memory for MSAA 1x temp image";
            destroy();
            return false;
        }
        if (d->BindImageMemory(d->device, im, mem, 0) != VK_SUCCESS) {
            if (err_out) *err_out = "failed binding memory for MSAA 1x temp image";
            destroy();
            return false;
        }
        return true;
    }
};

struct MidMsaaExtractCtx {
    const MidSnapDeviceCtx* d = nullptr;
    bool initialized = false;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkShaderModule m_vert = VK_NULL_HANDLE;
    VkShaderModule m_e_cf = VK_NULL_HANDLE;
    VkShaderModule m_e_cu = VK_NULL_HANDLE;
    VkShaderModule m_e_ci = VK_NULL_HANDLE;
    VkShaderModule m_e_dep = VK_NULL_HANDLE;

    ~MidMsaaExtractCtx() { destroy(); }

    void destroy() {
        if (!d) return;
        auto dm = [&](VkShaderModule& m) { if (m && d->DestroyShaderModule) d->DestroyShaderModule(d->device, m, nullptr); m = VK_NULL_HANDLE; };
        dm(m_vert); dm(m_e_cf); dm(m_e_cu); dm(m_e_ci); dm(m_e_dep);
        if (dpool && d->DestroyDescriptorPool) d->DestroyDescriptorPool(d->device, dpool, nullptr);
        if (pl && d->DestroyPipelineLayout) d->DestroyPipelineLayout(d->device, pl, nullptr);
        if (dsl && d->DestroyDescriptorSetLayout) d->DestroyDescriptorSetLayout(d->device, dsl, nullptr);
        if (sampler && d->DestroySampler) d->DestroySampler(d->device, sampler, nullptr);
        dpool = VK_NULL_HANDLE; ds = VK_NULL_HANDLE; pl = VK_NULL_HANDLE; dsl = VK_NULL_HANDLE; sampler = VK_NULL_HANDLE;
        initialized = false;
        d = nullptr;
    }

    bool ensure_init(const MidSnapDeviceCtx* ctx, std::string* err_out) {
        if (initialized) return true;
        d = ctx;
        if (!d->CreateSampler || !d->CreateDescriptorSetLayout || !d->CreatePipelineLayout ||
            !d->CreateDescriptorPool || !d->AllocateDescriptorSets || !d->UpdateDescriptorSets ||
            !d->CreateShaderModule || !d->CreateRenderPass || !d->CreateFramebuffer ||
            !d->CreateGraphicsPipelines || !d->CreateImageView || !d->CmdBeginRenderPass ||
            !d->CmdEndRenderPass || !d->CmdSetViewport || !d->CmdSetScissor || !d->CmdBindPipeline ||
            !d->CmdBindDescriptorSets || !d->CmdPushConstants || !d->CmdDraw) {
            if (err_out) *err_out = "missing Vulkan PFNs for MSAA snapshot extraction";
            destroy();
            return false;
        }
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (d->CreateSampler(d->device, &sci, nullptr, &sampler) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA extract sampler";
            destroy(); return false;
        }
        VkDescriptorSetLayoutBinding bnd{};
        bnd.binding = 0u;
        bnd.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bnd.descriptorCount = 1u;
        bnd.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &bnd};
        if (d->CreateDescriptorSetLayout(d->device, &dslci, nullptr, &dsl) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA extract DSL";
            destroy(); return false;
        }
        VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0u, 8u};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &dsl, 1u, &pcr};
        if (d->CreatePipelineLayout(d->device, &plci, nullptr, &pl) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA extract pipeline layout";
            destroy(); return false;
        }
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1u, 1u, &dps};
        if (d->CreateDescriptorPool(d->device, &dpci, nullptr, &dpool) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA extract descriptor pool";
            destroy(); return false;
        }
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1u, &dsl};
        if (d->AllocateDescriptorSets(d->device, &dsai, &ds) != VK_SUCCESS) {
            if (err_out) *err_out = "failed allocating MSAA extract descriptor set";
            destroy(); return false;
        }
        auto mk_mod = [&](const uint32_t* words, size_t nbytes, VkShaderModule& out) -> bool {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, nbytes, words};
            return d->CreateShaderModule(d->device, &smci, nullptr, &out) == VK_SUCCESS && out != VK_NULL_HANDLE;
        };
        if (!mk_mod(kSnapFsTriVert, sizeof(kSnapFsTriVert), m_vert) ||
            !mk_mod(kSnapMsaaTo1xColorF, sizeof(kSnapMsaaTo1xColorF), m_e_cf) ||
            !mk_mod(kSnapMsaaTo1xColorU, sizeof(kSnapMsaaTo1xColorU), m_e_cu) ||
            !mk_mod(kSnapMsaaTo1xColorI, sizeof(kSnapMsaaTo1xColorI), m_e_ci) ||
            !mk_mod(kSnapMsaaTo1xDepth, sizeof(kSnapMsaaTo1xDepth), m_e_dep)) {
            if (err_out) *err_out = "failed creating MSAA extract shader modules";
            destroy(); return false;
        }
        initialized = true;
        return true;
    }

    VkPipeline make_fs_pipeline(VkRenderPass rp, VkShaderModule frag, bool is_depth) const {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, m_vert, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag, "main", nullptr};
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1u, nullptr, 1u, nullptr};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds_ci{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        if (is_depth) {
            ds_ci.depthTestEnable = VK_TRUE;
            ds_ci.depthWriteEnable = VK_TRUE;
            ds_ci.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        }
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = is_depth ? 0u : 1u;
        cb.pAttachments = is_depth ? nullptr : &cba;
        const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2u, dyn};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2u;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = is_depth ? &ds_ci : nullptr;
        gpci.pColorBlendState = is_depth ? nullptr : &cb;
        gpci.pDynamicState = &dy;
        gpci.layout = pl;
        gpci.renderPass = rp;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (d->CreateGraphicsPipelines(d->device, VK_NULL_HANDLE, 1u, &gpci, nullptr, &pipe) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }
        return pipe;
    }

    template <typename RunCbFn>
    bool extract_msaa_aspect(VkImage msaa_im, uint32_t w, uint32_t h, uint32_t layers, uint32_t samples,
                             VkFormat orig_fmt, VkImageAspectFlags aspect,
                             const std::vector<VkImageLayout>& layer_layouts,
                             const std::vector<VkImageAspectFlags>& layer_bar_asps,
                             MidTemp1xImg& out_tmp, RunCbFn&& run_aux_cb, std::string* err_out) {
        const SnapMsaaClass mc = snap_vk_format_msaa_class(orig_fmt);
        if (mc == SnapMsaaClass::Unsupported) {
            if (err_out) *err_out = "unsupported MSAA format for extract";
            return false;
        }
        const bool is_depth = (aspect == VK_IMAGE_ASPECT_DEPTH_BIT);
        const bool is_stencil = (aspect == VK_IMAGE_ASPECT_STENCIL_BIT);
        const bool is_ds_fmt = (mc == SnapMsaaClass::DepthOnly || mc == SnapMsaaClass::StencilOnly || mc == SnapMsaaClass::DepthStencil);
        const VkFormat view_fmt = is_ds_fmt ? orig_fmt : snap_vk_format_srgb_to_unorm(orig_fmt);
        const VkFormat tmp_fmt = is_stencil ? VK_FORMAT_R8_UINT : view_fmt;
        const VkImageUsageFlags tmp_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            (is_depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);

        const uint32_t total_slices = layers * samples;
        if (!out_tmp.init(d, w, h, total_slices, tmp_fmt, tmp_usage, err_out)) return false;

        VkImageView src_view = VK_NULL_HANDLE;
        std::vector<VkImageView> dst_views(total_slices, VK_NULL_HANDLE);
        std::vector<VkFramebuffer> fbs(total_slices, VK_NULL_HANDLE);
        VkRenderPass rp = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        struct Guard {
            const MidSnapDeviceCtx* d;
            VkImageView& sv;
            std::vector<VkImageView>& dvs;
            std::vector<VkFramebuffer>& fbs;
            VkRenderPass& rp;
            VkPipeline& pipe;
            ~Guard() {
                if (pipe && d->DestroyPipeline) d->DestroyPipeline(d->device, pipe, nullptr);
                for (auto fb : fbs) if (fb && d->DestroyFramebuffer) d->DestroyFramebuffer(d->device, fb, nullptr);
                for (auto v : dvs) if (v && d->DestroyImageView) d->DestroyImageView(d->device, v, nullptr);
                if (rp && d->DestroyRenderPass) d->DestroyRenderPass(d->device, rp, nullptr);
                if (sv && d->DestroyImageView) d->DestroyImageView(d->device, sv, nullptr);
            }
        } guard{d, src_view, dst_views, fbs, rp, pipe};

        VkImageViewCreateInfo svci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        svci.image = msaa_im;
        svci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        svci.format = view_fmt;
        svci.subresourceRange = {aspect, 0u, 1u, 0u, layers};
        if (d->CreateImageView(d->device, &svci, nullptr, &src_view) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA source view for extract";
            return false;
        }
        const VkImageLayout read_lay = is_ds_fmt ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                 : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkDescriptorImageInfo dii{sampler, src_view, read_lay};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0u, 0u, 1u,
                                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
        d->UpdateDescriptorSets(d->device, 1u, &wds, 0u, nullptr);

        VkAttachmentDescription att{};
        att.format = tmp_fmt;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        VkAttachmentReference aref{0u, is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                                : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subd{};
        subd.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        if (is_depth) subd.pDepthStencilAttachment = &aref;
        else { subd.colorAttachmentCount = 1u; subd.pColorAttachments = &aref; }
        VkSubpassDependency dep{};
        dep.srcSubpass = 0u; dep.dstSubpass = VK_SUBPASS_EXTERNAL;
        dep.srcStageMask = is_depth ? VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.srcAccessMask = is_depth ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dep.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1u, &att, 1u, &subd, 1u, &dep};
        if (d->CreateRenderPass(d->device, &rpci, nullptr, &rp) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA extract render pass";
            return false;
        }
        VkShaderModule frag = m_e_cf;
        if (is_depth) frag = m_e_dep;
        else if (is_stencil || mc == SnapMsaaClass::ColorUint) frag = m_e_cu;
        else if (mc == SnapMsaaClass::ColorSint) frag = m_e_ci;
        pipe = make_fs_pipeline(rp, frag, is_depth);
        if (!pipe) {
            if (err_out) *err_out = "failed creating MSAA extract pipeline";
            return false;
        }
        const VkImageAspectFlags dst_view_asp = is_depth
            ? (mc == SnapMsaaClass::DepthStencil ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_DEPTH_BIT)
            : VK_IMAGE_ASPECT_COLOR_BIT;
        for (uint32_t sl = 0u; sl < total_slices; ++sl) {
            VkImageViewCreateInfo dvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            dvci.image = out_tmp.im;
            dvci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            dvci.format = tmp_fmt;
            dvci.subresourceRange = {dst_view_asp, 0u, 1u, sl, 1u};
            if (d->CreateImageView(d->device, &dvci, nullptr, &dst_views[sl]) != VK_SUCCESS) {
                if (err_out) *err_out = "failed creating MSAA extract dst slice view";
                return false;
            }
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1u, &dst_views[sl], w, h, 1u};
            if (d->CreateFramebuffer(d->device, &fbci, nullptr, &fbs[sl]) != VK_SUCCESS) {
                if (err_out) *err_out = "failed creating MSAA extract framebuffer";
                return false;
            }
        }
        std::vector<VkImageMemoryBarrier> pre_bars, post_bars;
        for (uint32_t l = 0u; l < layers; ++l) {
            if (layer_layouts[l] == VK_IMAGE_LAYOUT_UNDEFINED) continue;
            if (layer_layouts[l] != read_lay) {
                pre_bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                    snap_access_for_layout(layer_layouts[l], true), VK_ACCESS_SHADER_READ_BIT,
                                    layer_layouts[l], read_lay,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, msaa_im,
                                    {layer_bar_asps[l], 0u, 1u, l, 1u}});
                post_bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_SHADER_READ_BIT, snap_access_for_layout(layer_layouts[l], false),
                                     read_lay, layer_layouts[l],
                                     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, msaa_im,
                                     {layer_bar_asps[l], 0u, 1u, l, 1u}});
            }
        }
        if (!run_aux_cb([&](VkCommandBuffer cb) {
            if (!pre_bars.empty()) {
                d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                      0, 0, nullptr, 0, nullptr,
                                      static_cast<uint32_t>(pre_bars.size()), pre_bars.data());
            }
            VkViewport vp{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {w, h}};
            for (uint32_t l = 0u; l < layers; ++l) {
                if (layer_layouts[l] == VK_IMAGE_LAYOUT_UNDEFINED) continue;
                for (uint32_t si = 0u; si < samples; ++si) {
                    const uint32_t sl = l * samples + si;
                    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fbs[sl], {{0, 0}, {w, h}}, 0u, nullptr};
                    d->CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
                    d->CmdSetViewport(cb, 0u, 1u, &vp);
                    d->CmdSetScissor(cb, 0u, 1u, &sc);
                    d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0u, 1u, &ds, 0u, nullptr);
                    int32_t pc[2] = {static_cast<int32_t>(l), static_cast<int32_t>(si)};
                    d->CmdPushConstants(cb, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0u, 8u, pc);
                    d->CmdDraw(cb, 3u, 1u, 0u, 0u);
                    d->CmdEndRenderPass(cb);
                }
            }
            if (!post_bars.empty()) {
                d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                      0, 0, nullptr, 0, nullptr,
                                      static_cast<uint32_t>(post_bars.size()), post_bars.data());
            }
        })) {
            if (err_out) *err_out = "MSAA extract aux CB failed";
            return false;
        }
        return true;
    }
};

struct SubresReadJob {
    uint64_t img_id = 0ull;
    VkImage im = VK_NULL_HANDLE;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageAspectFlags barrier_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout orig_lay = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t mip = 0u;
    uint32_t layer = 0u;
    uint32_t w = 0u, h = 0u, d = 1u;
    uint32_t y_off = 0u, y_cnt = 0u;
    uint32_t z_off = 0u, z_cnt = 1u;
    uint64_t stg_off = 0ull;
    uint64_t raw_bytes = 0ull;
};

} // namespace

// =============================================================================
// MidSessionTracker Implementation
// =============================================================================

void MidSessionTracker::clear_locked() {
    std::lock_guard<std::mutex> dlk(ds_mtx_);
    snap_tracker_.clear();
    layout_tracker_.clear();
    mems_.clear();
    bufs_.clear();
    imgs_.clear();
    views_.clear();
    bviews_.clear();
    samps_.clear();
    mods_.clear();
    dsls_.clear();
    pls_.clear();
    rps_.clear();
    fbs_.clear();
    pipes_.clear();
    dss_.clear();
    ds_by_pool_.clear();
    qpools_.clear();
    sems_.clear();
    asses_.clear();
    as_build_seq_ = 0ull;
    img_use_seq_ = 0ull;
    micromaps_.clear();
    mem_imgs_.clear();
    buf_bdas_.clear();
    as_bdas_.clear();
    pending_spv_.clear();
}

void MidSessionTracker::set_active_device(const MidSnapDeviceCtx& ctx) {
    std::lock_guard<std::mutex> lk(mtx_);
    dev_ctx_ = ctx;
    has_dev_ = (ctx.device != VK_NULL_HANDLE);
}

void MidSessionTracker::update_gfx_queue(VkDevice dev, VkQueue q, uint32_t qfam) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (has_dev_ && dev_ctx_.device == dev && q != VK_NULL_HANDLE) {
        if (dev_ctx_.gfx_q == VK_NULL_HANDLE) {
            dev_ctx_.gfx_q = q;
            dev_ctx_.gfx_qfam = qfam;
        }
    }
}

void MidSessionTracker::on_device_destroyed(VkDevice dev, bool no_devices_left) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (has_dev_ && dev_ctx_.device == dev) {
        dev_ctx_ = MidSnapDeviceCtx{};
        has_dev_ = false;
    }
    if (no_devices_left) {
        clear_locked();
    }
}

void MidSessionTracker::on_obj_create(SnapObjKind kind, uint64_t obj_id, uint8_t op,
                                      const uint8_t* payload, size_t len,
                                      const uint8_t* dep_kinds, const uint64_t* dep_ids, size_t dep_cnt) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<SnapObjRef> deps;
    if (dep_kinds && dep_ids && dep_cnt > 0u) {
        deps.reserve(dep_cnt);
        for (size_t i = 0u; i < dep_cnt; ++i) {
            if (dep_ids[i] != 0ull) {
                deps.push_back({static_cast<SnapObjKind>(dep_kinds[i]), dep_ids[i]});
            }
        }
    }
    std::unique_lock<std::mutex> dlk;
    if (kind == SnapObjKind::DescriptorSet) dlk = std::unique_lock<std::mutex>(ds_mtx_);
    snap_tracker_.record_create(kind, obj_id, op, payload, len, deps);
    switch (kind) {
        case SnapObjKind::BufferView:    bviews_.insert(obj_id); break;
        case SnapObjKind::Sampler:       samps_.insert(obj_id); break;
        case SnapObjKind::ShaderModule:  mods_.insert(obj_id); break;
        case SnapObjKind::Dsl:           dsls_.insert(obj_id); break;
        case SnapObjKind::PipeLayout:    pls_.insert(obj_id); break;
        case SnapObjKind::Pipeline:      pipes_.insert(obj_id); break;
        case SnapObjKind::DescriptorSet: dss_.insert(obj_id); snap_tracker_.clear_ds(obj_id); break;
        case SnapObjKind::Micromap:      micromaps_.insert(obj_id); break;
        default: break;
    }
}

void MidSessionTracker::on_obj_attach(SnapObjKind kind, uint64_t obj_id, uint8_t op,
                                      const uint8_t* payload, size_t len,
                                      const uint8_t* dep_kinds, const uint64_t* dep_ids, size_t dep_cnt) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<SnapObjRef> deps;
    if (dep_kinds && dep_ids && dep_cnt > 0u) {
        deps.reserve(dep_cnt);
        for (size_t i = 0u; i < dep_cnt; ++i) {
            if (dep_ids[i] != 0ull) {
                deps.push_back({static_cast<SnapObjKind>(dep_kinds[i]), dep_ids[i]});
            }
        }
    }
    snap_tracker_.record_attach(kind, obj_id, op, payload, len, deps);
}

void MidSessionTracker::on_destroy_meta_locked(SnapObjKind kind, uint64_t obj_id) {
    switch (kind) {
        case SnapObjKind::Memory:
            mems_.erase(obj_id);
            mem_imgs_.erase(obj_id);
            break;
        case SnapObjKind::Buffer:
            bufs_.erase(obj_id);
            buf_bdas_.erase(obj_id);
            break;
        case SnapObjKind::Image: {
            auto it = imgs_.find(obj_id);
            if (it != imgs_.end()) {
                layout_tracker_.erase(it->second.handle);
                if (it->second.bound_mem_id != 0ull) {
                    auto mit = mem_imgs_.find(it->second.bound_mem_id);
                    if (mit != mem_imgs_.end()) {
                        mit->second.erase(obj_id);
                        if (mit->second.empty()) mem_imgs_.erase(mit);
                    }
                }
                imgs_.erase(it);
            }
            break;
        }
        case SnapObjKind::ImageView:     views_.erase(obj_id); break;
        case SnapObjKind::BufferView:    bviews_.erase(obj_id); break;
        case SnapObjKind::Sampler:       samps_.erase(obj_id); break;
        case SnapObjKind::ShaderModule:  mods_.erase(obj_id); break;
        case SnapObjKind::Dsl:           dsls_.erase(obj_id); break;
        case SnapObjKind::PipeLayout:    pls_.erase(obj_id); break;
        case SnapObjKind::RenderPass:    rps_.erase(obj_id); break;
        case SnapObjKind::Framebuffer:   fbs_.erase(obj_id); break;
        case SnapObjKind::Pipeline:      pipes_.erase(obj_id); break;
        case SnapObjKind::DescriptorSet: dss_.erase(obj_id); snap_tracker_.clear_ds(obj_id); break;
        case SnapObjKind::QueryPool:     qpools_.erase(obj_id); break;
        case SnapObjKind::Semaphore:     sems_.erase(obj_id); break;
        case SnapObjKind::AccelStruct:
            asses_.erase(obj_id);
            as_bdas_.erase(obj_id);
            break;
        case SnapObjKind::Micromap:      micromaps_.erase(obj_id); break;
        default: break;
    }
}

void MidSessionTracker::on_obj_destroy(SnapObjKind kind, uint64_t obj_id, uint8_t destroy_op,
                                       const uint8_t* destroy_payload, size_t destroy_len) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::unique_lock<std::mutex> dlk;
    if (kind == SnapObjKind::DescriptorSet) dlk = std::unique_lock<std::mutex>(ds_mtx_);
    snap_tracker_.record_destroy(kind, obj_id, destroy_op, destroy_payload, destroy_len);
    on_destroy_meta_locked(kind, obj_id);
}

void MidSessionTracker::on_ds_clear(uint64_t ds_id) {
    std::lock_guard<std::mutex> dlk(ds_mtx_);
    snap_tracker_.clear_ds(ds_id);
}

void MidSessionTracker::on_ds_write(uint64_t ds_id, uint32_t binding, uint32_t elem,
                                    const SnapDsSlot& slot) {
    std::lock_guard<std::mutex> dlk(ds_mtx_);
    snap_tracker_.record_ds_write(ds_id, binding, elem, slot);
}

void MidSessionTracker::on_ds_copy(uint64_t src_ds, uint32_t sb, uint32_t sae,
                                   uint64_t dst_ds, uint32_t db, uint32_t dae, uint32_t count) {
    std::lock_guard<std::mutex> dlk(ds_mtx_);
    snap_tracker_.record_ds_copy(src_ds, sb, sae, dst_ds, db, dae, count);
}

void MidSessionTracker::on_ds_update_batch(uint32_t write_cnt, const VkWriteDescriptorSet* writes,
                                           uint32_t copy_cnt, const VkCopyDescriptorSet* copies) {
    if ((!writes || write_cnt == 0u) && (!copies || copy_cnt == 0u)) return;
    std::lock_guard<std::mutex> dlk(ds_mtx_);
    snap_tracker_.record_ds_update_vk_batch(write_cnt, writes, copy_cnt, copies);
}

void MidSessionTracker::on_sparse_bind(uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
    if (!infos || bind_info_cnt == 0u) return;
    std::lock_guard<std::mutex> lk(mtx_);
    for (uint32_t i = 0u; i < bind_info_cnt; ++i) {
        const auto& bi = infos[i];
        if (bi.pBufferBinds) {
            for (uint32_t j = 0u; j < bi.bufferBindCount; ++j) {
                const auto& bb = bi.pBufferBinds[j];
                const uint64_t bid = (uint64_t)(uintptr_t)bb.buffer;
                if (!bb.pBinds) continue;
                for (uint32_t k = 0u; k < bb.bindCount; ++k) {
                    const auto& b = bb.pBinds[k];
                    snap_tracker_.record_sparse_buf_bind(
                        bid, {b.resourceOffset, b.size, (uint64_t)(uintptr_t)b.memory, b.memoryOffset, (uint32_t)b.flags, 0ull});
                }
            }
        }
        if (bi.pImageOpaqueBinds) {
            for (uint32_t j = 0u; j < bi.imageOpaqueBindCount; ++j) {
                const auto& ob = bi.pImageOpaqueBinds[j];
                const uint64_t iid = (uint64_t)(uintptr_t)ob.image;
                if (!ob.pBinds) continue;
                for (uint32_t k = 0u; k < ob.bindCount; ++k) {
                    const auto& b = ob.pBinds[k];
                    snap_tracker_.record_sparse_img_opaque_bind(
                        iid, {b.resourceOffset, b.size, (uint64_t)(uintptr_t)b.memory, b.memoryOffset, (uint32_t)b.flags, 0ull});
                }
            }
        }
        if (bi.pImageBinds) {
            for (uint32_t j = 0u; j < bi.imageBindCount; ++j) {
                const auto& ib = bi.pImageBinds[j];
                const uint64_t iid = (uint64_t)(uintptr_t)ib.image;
                if (!ib.pBinds) continue;
                for (uint32_t k = 0u; k < ib.bindCount; ++k) {
                    const auto& b = ib.pBinds[k];
                    snap_tracker_.record_sparse_img_tile_bind(
                        iid, {b.subresource, b.offset, b.extent, (uint64_t)(uintptr_t)b.memory, b.memoryOffset, (uint32_t)b.flags, 0ull});
                }
            }
        }
    }
}

void MidSessionTracker::cache_spv_blob(uint64_t h0, uint64_t h1, const void* code, size_t code_bytes) {
    if (!code || code_bytes == 0u) return;
    std::lock_guard<std::mutex> lk(mtx_);
    SpvKey k{h0, h1};
    if (pending_spv_.count(k) == 0u) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(code);
        pending_spv_.emplace(k, std::vector<uint8_t>(p, p + code_bytes));
    }
}

void MidSessionTracker::on_alloc_mem_meta(VkDeviceMemory mem, VkDeviceSize size, uint32_t mti,
                                          bool is_hv, VkImage ded_img, VkBuffer ded_buf) {
    if (!mem) return;
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t mid = (uint64_t)(uintptr_t)mem;
    MemMeta mm{};
    mm.handle = mem;
    mm.size = size;
    mm.mti = mti;
    mm.is_hv = is_hv;
    mm.is_ded_img = (ded_img != VK_NULL_HANDLE);
    mm.ded_buf_id = (uint64_t)(uintptr_t)ded_buf;
    mems_[mid] = mm;
}

void MidSessionTracker::on_create_buf_meta(VkBuffer buf, VkDeviceSize size, bool can_xfer_src,
                                           VkDeviceAddress opaque_addr) {
    if (!buf) return;
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t bid = (uint64_t)(uintptr_t)buf;
    BufMeta bm{};
    bm.handle = buf;
    bm.size = size;
    bm.can_xfer_src = can_xfer_src;
    bufs_[bid] = bm;
    if (opaque_addr != 0ull) {
        buf_bdas_[bid] = {0u, bid, opaque_addr, opaque_addr, size};
    }
}

void MidSessionTracker::on_bind_buf_meta(VkBuffer buf, VkDeviceMemory mem, VkDeviceSize offset) {
    if (!buf || !mem) return;
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t bid = (uint64_t)(uintptr_t)buf;
    auto it = bufs_.find(bid);
    if (it != bufs_.end()) {
        it->second.bound_mem_id = (uint64_t)(uintptr_t)mem;
        it->second.bound_off = offset;
    }
}

void MidSessionTracker::on_get_buf_bda_meta(VkBuffer buf, VkDeviceAddress bda) {
    if (!buf || !bda) return;
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t bid = (uint64_t)(uintptr_t)buf;
    uint64_t sz = 0ull;
    auto it = bufs_.find(bid);
    if (it != bufs_.end()) sz = it->second.size;
    buf_bdas_[bid] = {0u, bid, bda, bda, sz};
}

void MidSessionTracker::on_create_img_meta(VkImage img, const VkImageCreateInfo& ci) {
    if (!img) return;
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t iid = (uint64_t)(uintptr_t)img;
    ImgMeta im{};
    im.handle = img;
    im.image_type = ci.imageType;
    im.fmt = ci.format;
    im.w = std::max(1u, ci.extent.width);
    im.h = std::max(1u, ci.extent.height);
    im.d = std::max(1u, ci.extent.depth);
    im.mips = std::max(1u, ci.mipLevels);
    im.layers = std::max(1u, ci.arrayLayers);
    im.samples = std::max(1u, (uint32_t)ci.samples);
    im.orig_flags = ci.flags;
    im.can_xfer_src = ((ci.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u);
    im.can_sample = ((ci.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0u);
    im.is_swapchain = false;
    if (ci.initialLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
        im.last_use_seq = ++img_use_seq_;
    }
    imgs_[iid] = im;
    layout_tracker_.erase(img);
    if (ci.initialLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
        layout_tracker_.set_whole(img, ci.initialLayout);
    }
}

void MidSessionTracker::on_swapchain_img_meta(VkImage img, VkFormat fmt, uint32_t w, uint32_t h,
                                              bool can_xfer_src) {
    if (!img) return;
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t iid = (uint64_t)(uintptr_t)img;
    ImgMeta im{};
    im.handle = img;
    im.image_type = VK_IMAGE_TYPE_2D;
    im.fmt = fmt;
    im.w = std::max(1u, w);
    im.h = std::max(1u, h);
    im.d = 1u;
    im.mips = 1u;
    im.layers = 1u;
    im.samples = 1u;
    im.can_xfer_src = can_xfer_src;
    im.can_sample = false;
    im.is_swapchain = true;
    imgs_[iid] = im;
}

void MidSessionTracker::on_bind_img_meta(VkImage img, VkDeviceMemory mem, VkDeviceSize offset, VkDeviceSize mem_req_size) {
    if (!img || !mem) return;
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t iid = (uint64_t)(uintptr_t)img;
    const uint64_t mid = (uint64_t)(uintptr_t)mem;
    auto it = imgs_.find(iid);
    if (it != imgs_.end()) {
        if (it->second.bound_mem_id != 0ull && it->second.bound_mem_id != mid) {
            auto old_mit = mem_imgs_.find(it->second.bound_mem_id);
            if (old_mit != mem_imgs_.end()) {
                old_mit->second.erase(iid);
                if (old_mit->second.empty()) mem_imgs_.erase(old_mit);
            }
        }
        it->second.bound_mem_id = mid;
        it->second.bind_offset = offset;
        if (mem_req_size > 0ull) it->second.mem_req_size = mem_req_size;
        mem_imgs_[mid].insert(iid);
    }
}

void MidSessionTracker::on_create_iview_meta(VkImageView view, VkImage img, const VkImageSubresourceRange& range) {
    if (!view) return;
    std::lock_guard<std::mutex> lk(mtx_);
    views_[(uint64_t)(uintptr_t)view] = {img, range};
}

void MidSessionTracker::on_create_rp_meta(VkRenderPass rp, std::vector<RpAttFinalLayout> finals) {
    if (!rp) return;
    std::lock_guard<std::mutex> lk(mtx_);
    rps_[(uint64_t)(uintptr_t)rp] = std::move(finals);
}

void MidSessionTracker::on_create_fb_meta(VkFramebuffer fb, std::vector<VkImageView> atts) {
    if (!fb) return;
    std::lock_guard<std::mutex> lk(mtx_);
    fbs_[(uint64_t)(uintptr_t)fb] = std::move(atts);
}

void MidSessionTracker::on_create_qpool_meta(VkQueryPool qp, VkQueryType type, uint32_t count,
                                             VkQueryPipelineStatisticFlags pstats) {
    if (!qp) return;
    std::lock_guard<std::mutex> lk(mtx_);
    QPoolMeta qm{};
    qm.handle = qp;
    qm.type = type;
    qm.count = count;
    qm.pstats = pstats;
    qm.dirty_bits.assign((static_cast<size_t>(count) + 7u) / 8u, 0u);
    qm.has_any_dirty = false;
    qpools_[(uint64_t)(uintptr_t)qp] = std::move(qm);
}

void MidSessionTracker::on_host_reset_qpool(VkQueryPool qp, uint32_t first_q, uint32_t q_cnt) {
    if (!qp || q_cnt == 0u) return;
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = qpools_.find((uint64_t)(uintptr_t)qp);
    if (it == qpools_.end()) return;
    auto& qm = it->second;
    const uint32_t end_q = std::min<uint32_t>(qm.count, first_q + q_cnt);
    for (uint32_t q = first_q; q < end_q; ++q) {
        qm.dirty_bits[q >> 3u] &= static_cast<uint8_t>(~(1u << (q & 7u)));
    }
}

void MidSessionTracker::on_create_sem_meta(VkSemaphore sem, bool is_timeline) {
    if (!sem) return;
    std::lock_guard<std::mutex> lk(mtx_);
    sems_[(uint64_t)(uintptr_t)sem] = {sem, is_timeline, false};
}

void MidSessionTracker::on_create_as_meta(VkAccelerationStructureKHR as, VkDeviceSize size, VkDeviceAddress bda,
                                          VkBuffer buf, VkDeviceSize buf_offset, uint32_t as_type) {
    if (!as) return;
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t asid = (uint64_t)(uintptr_t)as;
    asses_[asid] = {as, (uint64_t)(uintptr_t)buf, buf_offset, size, as_type, false, 0ull};
    if (bda != 0ull) {
        as_bdas_[asid] = {1u, asid, bda, bda, size};
    }
}

void MidSessionTracker::on_get_as_bda_meta(VkAccelerationStructureKHR as, VkDeviceAddress bda) {
    if (!as || !bda) return;
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t asid = (uint64_t)(uintptr_t)as;
    uint64_t sz = 0ull;
    auto it = asses_.find(asid);
    if (it != asses_.end()) sz = it->second.size;
    as_bdas_[asid] = {1u, asid, bda, bda, sz};
}

void MidSessionTracker::on_alloc_ds_pool(VkDescriptorPool pool, VkDescriptorSet ds) {
    if (!pool || !ds) return;
    std::lock_guard<std::mutex> lk(mtx_);
    ds_by_pool_[pool].insert((uint64_t)(uintptr_t)ds);
}

void MidSessionTracker::on_free_ds_pool(VkDescriptorPool pool, uint32_t count, const VkDescriptorSet* sets) {
    if (!sets || count == 0u) return;
    std::lock_guard<std::mutex> lk(mtx_);
    std::lock_guard<std::mutex> dlk(ds_mtx_);
    auto pit = ds_by_pool_.find(pool);
    for (uint32_t i = 0u; i < count; ++i) {
        if (!sets[i]) continue;
        const uint64_t dsid = (uint64_t)(uintptr_t)sets[i];
        if (pit != ds_by_pool_.end()) pit->second.erase(dsid);
        snap_tracker_.record_destroy(SnapObjKind::DescriptorSet, dsid, 0u, nullptr, 0u);
        on_destroy_meta_locked(SnapObjKind::DescriptorSet, dsid);
    }
}

void MidSessionTracker::on_reset_or_destroy_ds_pool(VkDescriptorPool pool) {
    if (!pool) return;
    std::lock_guard<std::mutex> lk(mtx_);
    std::lock_guard<std::mutex> dlk(ds_mtx_);
    auto pit = ds_by_pool_.find(pool);
    if (pit == ds_by_pool_.end()) return;
    for (uint64_t dsid : pit->second) {
        snap_tracker_.record_destroy(SnapObjKind::DescriptorSet, dsid, 0u, nullptr, 0u);
        on_destroy_meta_locked(SnapObjKind::DescriptorSet, dsid);
    }
    ds_by_pool_.erase(pit);
}

void MidSessionTracker::resolve_render_pass_end_ops(VkRenderPass rp, VkFramebuffer fb,
                                                    const VkImageView* imageless_views, uint32_t imageless_cnt,
                                                    std::vector<CbSnapOp>& out_ops) {
    if (!rp) return;
    std::lock_guard<std::mutex> lk(mtx_);
    auto rpit = rps_.find((uint64_t)(uintptr_t)rp);
    if (rpit == rps_.end() || rpit->second.empty()) return;
    const auto& finals = rpit->second;

    const VkImageView* views_ptr = nullptr;
    uint32_t views_cnt = 0u;
    if (imageless_views && imageless_cnt > 0u) {
        views_ptr = imageless_views;
        views_cnt = imageless_cnt;
    } else if (fb) {
        auto fbit = fbs_.find((uint64_t)(uintptr_t)fb);
        if (fbit != fbs_.end() && !fbit->second.empty()) {
            views_ptr = fbit->second.data();
            views_cnt = static_cast<uint32_t>(fbit->second.size());
        }
    }
    if (!views_ptr || views_cnt == 0u) return;

    const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(finals.size()), views_cnt);
    for (uint32_t i = 0u; i < n; ++i) {
        VkImageView iv = views_ptr[i];
        if (!iv) continue;
        auto vit = views_.find((uint64_t)(uintptr_t)iv);
        if (vit == views_.end() || !vit->second.img) continue;
        const auto& vm = vit->second;
        const auto& fl = finals[i];
        if (fl.has_separate_stencil) {
            if (fl.final_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                CbSnapOp op{};
                op.kind = CbSnapOp::Kind::ImageBarrier;
                op.image = vm.img;
                op.range = vm.range;
                op.range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                op.new_layout = fl.final_layout;
                out_ops.push_back(op);
            }
            if (fl.stencil_final_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                CbSnapOp op{};
                op.kind = CbSnapOp::Kind::ImageBarrier;
                op.image = vm.img;
                op.range = vm.range;
                op.range.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
                op.new_layout = fl.stencil_final_layout;
                out_ops.push_back(op);
            }
        } else if (fl.final_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            CbSnapOp op{};
            op.kind = CbSnapOp::Kind::ImageBarrier;
            op.image = vm.img;
            op.range = vm.range;
            if (fl.aspect_mask != 0u) op.range.aspectMask = fl.aspect_mask;
            op.new_layout = fl.final_layout;
            out_ops.push_back(op);
        }
    }
}

void MidSessionTracker::resolve_rendering_use_ops(const VkRenderingInfo* ri, std::vector<CbSnapOp>& out_ops) const {
    if (!ri) return;
    std::lock_guard<std::mutex> lk(mtx_);
    auto emit_iv = [&](VkImageView iv) {
        if (!iv) return;
        auto vit = views_.find((uint64_t)(uintptr_t)iv);
        if (vit == views_.end() || !vit->second.img) return;
        CbSnapOp op{};
        op.kind = CbSnapOp::Kind::ImageUse;
        op.image = vit->second.img;
        out_ops.push_back(op);
    };
    if (ri->pColorAttachments) {
        for (uint32_t i = 0u; i < ri->colorAttachmentCount; ++i) {
            emit_iv(ri->pColorAttachments[i].imageView);
            emit_iv(ri->pColorAttachments[i].resolveImageView);
        }
    }
    if (ri->pDepthAttachment) {
        emit_iv(ri->pDepthAttachment->imageView);
        emit_iv(ri->pDepthAttachment->resolveImageView);
    }
    if (ri->pStencilAttachment) {
        emit_iv(ri->pStencilAttachment->imageView);
        emit_iv(ri->pStencilAttachment->resolveImageView);
    }
}

bool MidSessionTracker::resolve_rp_depth_att_ex(VkRenderPass rp, VkFramebuffer fb,
                                                const VkImageView* imageless_views, uint32_t imageless_cnt,
                                                uint32_t clear_cnt, const VkClearValue* clears,
                                                ActiveDepthAttInfo& out) const {
    out = ActiveDepthAttInfo{};
    if (!rp) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    auto rpit = rps_.find((uint64_t)(uintptr_t)rp);
    if (rpit == rps_.end() || rpit->second.empty()) return false;
    const auto& finals = rpit->second;

    const VkImageView* views_ptr = nullptr;
    uint32_t views_cnt = 0u;
    if (imageless_views && imageless_cnt > 0u) {
        views_ptr = imageless_views;
        views_cnt = imageless_cnt;
    } else if (fb) {
        auto fbit = fbs_.find((uint64_t)(uintptr_t)fb);
        if (fbit != fbs_.end() && !fbit->second.empty()) {
            views_ptr = fbit->second.data();
            views_cnt = static_cast<uint32_t>(fbit->second.size());
        }
    }
    if (!views_ptr || views_cnt == 0u) return false;

    const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(finals.size()), views_cnt);
    for (uint32_t i = 0u; i < n; ++i) {
        if ((finals[i].aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) == 0u) continue;
        VkImageView iv = views_ptr[i];
        if (!iv) continue;
        auto vit = views_.find((uint64_t)(uintptr_t)iv);
        if (vit == views_.end() || !vit->second.img) continue;
        out.img = vit->second.img;
        out.end_layout = finals[i].final_layout;
        out.store_dont_care = finals[i].store_dont_care;
        if (finals[i].load_clear && clears && i < clear_cnt) {
            out.has_clear = true;
            out.clear_z = clears[i].depthStencil.depth;
        }
        auto iit = imgs_.find((uint64_t)(uintptr_t)out.img);
        if (iit != imgs_.end()) {
            const ImgMeta& im = iit->second;
            out.w = im.w;
            out.h = im.h;
            out.fmt = im.fmt;
            const VkImageAspectFlags img_asp = format_aspect_mask(im.fmt);
            const bool has_stencil = ((img_asp & VK_IMAGE_ASPECT_STENCIL_BIT) != 0u);
            const bool is_depth_only_layout =
                (out.end_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL ||
                 out.end_layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
            const bool sep_stencil_diff =
                (finals[i].has_separate_stencil && finals[i].stencil_final_layout != out.end_layout);
            out.barrier_aspect = (has_stencil && !is_depth_only_layout && !sep_stencil_diff)
                ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                : VK_IMAGE_ASPECT_DEPTH_BIT;
            out.can_mid_capture =
                im.can_xfer_src && im.samples == 1u && im.bound_mem_id != 0ull &&
                im.w >= 320u && im.h >= 180u &&
                depth_format_bytes_per_pixel(im.fmt) > 0u &&
                vit->second.range.baseMipLevel == 0u && vit->second.range.baseArrayLayer == 0u &&
                !out.store_dont_care &&
                out.end_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                out.end_layout != VK_IMAGE_LAYOUT_PREINITIALIZED;
        }
        return true;
    }
    return false;
}

bool MidSessionTracker::resolve_rp_depth_att(VkRenderPass rp, VkFramebuffer fb,
                                             const VkImageView* imageless_views, uint32_t imageless_cnt,
                                             uint32_t clear_cnt, const VkClearValue* clears,
                                             VkImage& out_img, float& out_clear_z, bool& out_has_clear) const {
    ActiveDepthAttInfo info{};
    const bool ok = resolve_rp_depth_att_ex(rp, fb, imageless_views, imageless_cnt, clear_cnt, clears, info);
    out_img = info.img;
    out_clear_z = info.clear_z;
    out_has_clear = info.has_clear;
    return ok;
}

bool MidSessionTracker::resolve_iview_depth_info(VkImageView iv, VkImageLayout depth_layout,
                                                 bool has_stencil_att, VkImageLayout stencil_layout,
                                                 bool store_dont_care, ActiveDepthAttInfo& out) const {
    out = ActiveDepthAttInfo{};
    if (!iv) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    auto vit = views_.find((uint64_t)(uintptr_t)iv);
    if (vit == views_.end() || !vit->second.img) return false;
    VkImage img = vit->second.img;
    auto iit = imgs_.find((uint64_t)(uintptr_t)img);
    if (iit == imgs_.end()) return false;
    const ImgMeta& im = iit->second;
    const VkImageAspectFlags img_asp = format_aspect_mask(im.fmt);
    if ((img_asp & VK_IMAGE_ASPECT_DEPTH_BIT) == 0u) return false;

    out.img = img;
    out.w = im.w;
    out.h = im.h;
    out.fmt = im.fmt;
    out.end_layout = depth_layout;
    out.store_dont_care = store_dont_care;

    const bool has_stencil = ((img_asp & VK_IMAGE_ASPECT_STENCIL_BIT) != 0u);
    const bool is_depth_only_layout =
        (depth_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL ||
         depth_layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
    bool sep_stencil_diff = false;
    if (has_stencil) {
        if (has_stencil_att) {
            sep_stencil_diff = (stencil_layout != depth_layout);
        } else if (!is_depth_only_layout) {
            const VkImageLayout tracked_s = layout_tracker_.get_subres_aspect(img, 1u, 0u, 0u, depth_layout);
            if (tracked_s != VK_IMAGE_LAYOUT_UNDEFINED && tracked_s != depth_layout) {
                sep_stencil_diff = true;
            }
        }
    }
    out.barrier_aspect = (has_stencil && !is_depth_only_layout && !sep_stencil_diff)
        ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
        : VK_IMAGE_ASPECT_DEPTH_BIT;
    out.can_mid_capture =
        im.can_xfer_src && im.samples == 1u && im.bound_mem_id != 0ull &&
        im.w >= 320u && im.h >= 180u &&
        depth_format_bytes_per_pixel(im.fmt) > 0u &&
        vit->second.range.baseMipLevel == 0u && vit->second.range.baseArrayLayer == 0u &&
        !store_dont_care &&
        depth_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
        depth_layout != VK_IMAGE_LAYOUT_PREINITIALIZED;
    return true;
}

VkImage MidSessionTracker::resolve_iview_depth_img(VkImageView iv) const {
    if (!iv) return VK_NULL_HANDLE;
    std::lock_guard<std::mutex> lk(mtx_);
    auto vit = views_.find((uint64_t)(uintptr_t)iv);
    if (vit == views_.end() || !vit->second.img) return VK_NULL_HANDLE;
    VkImage img = vit->second.img;
    auto iit = imgs_.find((uint64_t)(uintptr_t)img);
    if (iit == imgs_.end()) return VK_NULL_HANDLE;
    if ((format_aspect_mask(iit->second.fmt) & VK_IMAGE_ASPECT_DEPTH_BIT) == 0u) return VK_NULL_HANDLE;
    return img;
}

bool MidSessionTracker::pick_main_scene_depth(const std::unordered_map<VkImage, DepthPassHit>& cands,
                                              uint32_t sw_w, uint32_t sw_h,
                                              MainDepthSnapInfo& out) const {
    out = MainDepthSnapInfo{};
    if (cands.empty()) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    bool found = false;
    double best_score = -1.0;
    const float sw_ar = (sw_w && sw_h) ? (static_cast<float>(sw_w) / static_cast<float>(sw_h)) : (16.0f / 9.0f);
    const uint64_t sw_area_cap = (sw_w > 0u && sw_h > 0u)
        ? (static_cast<uint64_t>(sw_w) * static_cast<uint64_t>(sw_h))
        : (1920ull * 1080ull);

    for (const auto& kv : cands) {
        const DepthPassHit& hit = kv.second;
        VkImage img = hit.img ? hit.img : kv.first;
        if (!img || hit.draws < 1u) continue;
        auto iit = imgs_.find((uint64_t)(uintptr_t)img);
        if (iit == imgs_.end()) continue;
        const ImgMeta& im = iit->second;
        if (!im.can_xfer_src || im.samples != 1u || im.bound_mem_id == 0ull) continue;
        if (im.w < 320u || im.h < 180u) continue;
        const VkImageAspectFlags asp = format_aspect_mask(im.fmt);
        if ((asp & VK_IMAGE_ASPECT_DEPTH_BIT) == 0u) continue;
        if (depth_format_bytes_per_pixel(im.fmt) == 0u) continue;

        // Reject depth passes whose max renderArea is a tiny subrect (< 40% of image width/height, e.g. 1/8-scale GoW subrect)
        if (hit.max_area_w > 0u && hit.max_area_h > 0u) {
            if (static_cast<uint64_t>(hit.max_area_w) * 100ull < static_cast<uint64_t>(im.w) * 40ull ||
                static_cast<uint64_t>(hit.max_area_h) * 100ull < static_cast<uint64_t>(im.h) * 40ull) {
                continue;
            }
        }

        const VkImageLayout depth_layout =
            layout_tracker_.get_subres_aspect(img, 0u, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED);
        if (depth_layout == VK_IMAGE_LAYOUT_UNDEFINED || depth_layout == VK_IMAGE_LAYOUT_PREINITIALIZED) continue;

        const bool has_stencil = ((asp & VK_IMAGE_ASPECT_STENCIL_BIT) != 0u);
        const VkImageLayout stencil_layout = has_stencil
            ? layout_tracker_.get_subres_aspect(img, 1u, 0u, 0u, depth_layout)
            : VK_IMAGE_LAYOUT_UNDEFINED;
        const bool depth_only_layout =
            (depth_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL ||
             depth_layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
        const VkImageAspectFlags barrier_aspect =
            (has_stencil && !depth_only_layout && stencil_layout == depth_layout)
                ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                : VK_IMAGE_ASPECT_DEPTH_BIT;

        const float im_ar = static_cast<float>(im.w) / static_cast<float>(im.h);
        const float ar_rel = std::fabs(im_ar - sw_ar) / std::max(sw_ar, 0.1f);
        const bool ar_ok = (ar_rel <= 0.18f);
        const bool res_ok = (sw_w == 0u || sw_h == 0u) ||
            (im.w >= (sw_w * 40u) / 100u && im.w <= (sw_w * 150u) / 100u &&
             im.h >= (sw_h * 40u) / 100u && im.h <= (sw_h * 150u) / 100u);
        const double draw_tier = (hit.draws >= 10u) ? 1e11 : ((hit.draws >= 3u) ? 1e10 : 0.0);
        const double area_tie = static_cast<double>(
            std::min<uint64_t>(static_cast<uint64_t>(im.w) * static_cast<uint64_t>(im.h), sw_area_cap));
        const double score =
            (ar_ok ? 1e12 : 0.0) +
            draw_tier +
            (res_ok ? 1e9 : 0.0) +
            static_cast<double>(std::min<uint32_t>(hit.draws, 10000u)) * 1e5 +
            area_tie +
            (hit.has_clear ? 1e4 : 0.0);

        if (!found || score > best_score) {
            best_score = score;
            found = true;
            out.img = img;
            out.w = im.w;
            out.h = im.h;
            out.fmt = im.fmt;
            out.depth_layout = depth_layout;
            out.stencil_layout = stencil_layout;
            out.barrier_aspect = barrier_aspect;
            out.clear_z = hit.clear_z;
            out.has_clear = hit.has_clear;
            out.draws = hit.draws;
        }
    }
    return found;
}

void MidSessionTracker::on_submit_apply(const uint64_t* wait_bin_sems, uint32_t wait_cnt,
                                        const std::vector<CbSnapOp>* const* cb_ops, uint32_t cb_cnt,
                                        const uint64_t* sig_bin_sems, uint32_t sig_cnt) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (wait_bin_sems) {
        for (uint32_t i = 0u; i < wait_cnt; ++i) {
            auto it = sems_.find(wait_bin_sems[i]);
            if (it != sems_.end() && !it->second.is_timeline) it->second.binary_signaled = false;
        }
    }
    if (cb_ops) {
        for (uint32_t i = 0u; i < cb_cnt; ++i) {
            if (!cb_ops[i]) continue;
            for (const auto& op : *cb_ops[i]) {
                switch (op.kind) {
                    case CbSnapOp::Kind::ImageBarrier: {
                        if (!op.image || op.new_layout == VK_IMAGE_LAYOUT_UNDEFINED) break;
                        uint32_t mips = 16u, layers = 8u;
                        auto it = imgs_.find((uint64_t)(uintptr_t)op.image);
                        if (it != imgs_.end()) {
                            mips = it->second.mips;
                            layers = (it->second.image_type == VK_IMAGE_TYPE_3D) ? 1u : it->second.layers;
                            it->second.last_use_seq = ++img_use_seq_;
                        }
                        layout_tracker_.set_range(op.image, op.range, op.new_layout, mips, layers);
                        break;
                    }
                    case CbSnapOp::Kind::ImageUse: {
                        if (!op.image) break;
                        auto it = imgs_.find((uint64_t)(uintptr_t)op.image);
                        if (it != imgs_.end()) {
                            it->second.last_use_seq = ++img_use_seq_;
                        }
                        break;
                    }
                    case CbSnapOp::Kind::AsBuild: {
                        auto it = asses_.find(op.obj_id);
                        if (it != asses_.end()) {
                            it->second.built = true;
                            it->second.build_seq = ++as_build_seq_;
                        }
                        break;
                    }
                    case CbSnapOp::Kind::QueryReset: {
                        auto it = qpools_.find(op.obj_id);
                        if (it != qpools_.end()) {
                            auto& qm = it->second;
                            const uint32_t end_q = std::min<uint32_t>(qm.count, op.u0 + op.u1);
                            for (uint32_t q = op.u0; q < end_q; ++q) {
                                qm.dirty_bits[q >> 3u] &= static_cast<uint8_t>(~(1u << (q & 7u)));
                            }
                        }
                        break;
                    }
                    case CbSnapOp::Kind::QueryWrite: {
                        auto it = qpools_.find(op.obj_id);
                        if (it != qpools_.end()) {
                            auto& qm = it->second;
                            if (op.u0 < qm.count) {
                                qm.dirty_bits[op.u0 >> 3u] |= static_cast<uint8_t>(1u << (op.u0 & 7u));
                                qm.has_any_dirty = true;
                            }
                        }
                        break;
                    }
                    case CbSnapOp::Kind::ExecSecondary:
                        break;
                }
            }
        }
    }
    if (sig_bin_sems) {
        for (uint32_t i = 0u; i < sig_cnt; ++i) {
            auto it = sems_.find(sig_bin_sems[i]);
            if (it != sems_.end() && !it->second.is_timeline) it->second.binary_signaled = true;
        }
    }
}

void MidSessionTracker::on_binary_sem_signal(VkSemaphore sem) {
    if (!sem) return;
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = sems_.find((uint64_t)(uintptr_t)sem);
    if (it != sems_.end() && !it->second.is_timeline) it->second.binary_signaled = true;
}

void MidSessionTracker::on_present_apply(VkImage pimg, const VkSemaphore* wait_sems, uint32_t wait_cnt) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (wait_sems) {
        for (uint32_t i = 0u; i < wait_cnt; ++i) {
            if (!wait_sems[i]) continue;
            auto it = sems_.find((uint64_t)(uintptr_t)wait_sems[i]);
            if (it != sems_.end() && !it->second.is_timeline) it->second.binary_signaled = false;
        }
    }
    if (pimg) {
        auto it = imgs_.find((uint64_t)(uintptr_t)pimg);
        if (it != imgs_.end()) it->second.last_use_seq = ++img_use_seq_;
        layout_tracker_.set_whole(pimg, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    }
}

// =============================================================================
// Bit-Exact SMSN01 Live GPU Snapshot Export
// =============================================================================
bool MidSessionTracker::export_snapshot(const std::string& snap_path,
                                        const ShadowSyncFn& shadow_sync,
                                        const MappedLookupFn& mapped_lookup,
                                        const SpvFlushFn& spv_flush,
                                        std::string* err_out) {
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mtx_);

    if (!has_dev_ || !dev_ctx_.device || !dev_ctx_.gfx_q) {
        if (err_out) *err_out = "mid-session snapshot has no active VkDevice or graphics VkQueue";
        return false;
    }
    const MidSnapDeviceCtx& d = dev_ctx_;
    if (!d.DeviceWaitIdle || !d.QueueSubmit || !d.CreateCommandPool || !d.AllocateCommandBuffers ||
        !d.ResetCommandBuffer || !d.BeginCommandBuffer || !d.EndCommandBuffer ||
        !d.CreateFence || !d.ResetFences || !d.WaitForFences ||
        !d.CreateBuffer || !d.GetBufferMemoryRequirements || !d.BindBufferMemory ||
        !d.AllocateMemory || !d.MapMemory || !d.CmdCopyBuffer || !d.CmdCopyImageToBuffer ||
        !d.CmdPipelineBarrier) {
        if (err_out) *err_out = "missing core Vulkan PFNs on active device for mid-session snapshot";
        return false;
    }

    // 0. Quiesce GPU completely before reading any device memory / image / query / AS!
    if (d.DeviceWaitIdle(d.device) != VK_SUCCESS) {
        if (err_out) *err_out = "vkDeviceWaitIdle failed before mid-session snapshot export";
        return false;
    }

    // Flush any idle-cached SPIR-V blobs into pool_dir before writing snapshot!
    if (spv_flush && !pending_spv_.empty()) {
        for (const auto& kv : pending_spv_) {
            spv_flush(kv.first.h0, kv.first.h1, kv.second.data(), kv.second.size());
        }
        pending_spv_.clear();
    }

    // Create temporary command pool and 2x command buffers + fences on graphics_qfam for
    // double-buffered async GPU DMA overlapped with CPU Zstd + SHA256-NI!
    VkCommandPool aux_pool = VK_NULL_HANDLE;
    VkCommandBuffer aux_cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence aux_fences[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    struct AuxGuard {
        const MidSnapDeviceCtx* d;
        VkCommandPool& pool;
        VkCommandBuffer (&cbs)[2];
        VkFence (&fences)[2];
        ~AuxGuard() {
            for (int i = 0; i < 2; ++i) {
                if (fences[i] && d->DestroyFence) d->DestroyFence(d->device, fences[i], nullptr);
            }
            if (pool && d->FreeCommandBuffers) {
                for (int i = 0; i < 2; ++i) {
                    if (cbs[i]) d->FreeCommandBuffers(d->device, pool, 1u, &cbs[i]);
                }
            }
            if (pool && d->DestroyCommandPool) d->DestroyCommandPool(d->device, pool, nullptr);
        }
    } aux_guard{&d, aux_pool, aux_cbs, aux_fences};

    {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
                                     d.gfx_qfam};
        if (d.CreateCommandPool(d.device, &cpci, nullptr, &aux_pool) != VK_SUCCESS || !aux_pool) {
            if (err_out) *err_out = "failed creating aux command pool for mid-session snapshot";
            return false;
        }
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                         aux_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2u};
        if (d.AllocateCommandBuffers(d.device, &cbai, aux_cbs) != VK_SUCCESS || !aux_cbs[0] || !aux_cbs[1]) {
            if (err_out) *err_out = "failed allocating aux command buffers for mid-session snapshot";
            return false;
        }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0u};
        for (int i = 0; i < 2; ++i) {
            if (d.CreateFence(d.device, &fci, nullptr, &aux_fences[i]) != VK_SUCCESS || !aux_fences[i]) {
                if (err_out) *err_out = "failed creating aux fence for mid-session snapshot";
                return false;
            }
        }
    }

    auto submit_aux_cb = [&](int slot, auto&& record_fn) -> bool {
        VkCommandBuffer cb = aux_cbs[slot];
        VkFence fn = aux_fences[slot];
        if (d.ResetCommandBuffer(cb, 0u) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        if (d.BeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
        record_fn(cb);
        if (d.EndCommandBuffer(cb) != VK_SUCCESS) return false;
        if (d.ResetFences(d.device, 1u, &fn) != VK_SUCCESS) return false;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cb;
        VkResult sr = VK_SUCCESS;
        {
            std::unique_lock<std::mutex> hlk;
            if (d.headless_q_mtx) hlk = std::unique_lock<std::mutex>(*d.headless_q_mtx);
            sr = d.QueueSubmit(d.gfx_q, 1u, &si, fn);
        }
        return sr == VK_SUCCESS;
    };
    auto wait_aux_cb = [&](int slot) -> bool {
        return d.WaitForFences(d.device, 1u, &aux_fences[slot], VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    };
    auto run_aux_cb = [&](auto&& record_fn) -> bool {
        if (!submit_aux_cb(0, record_fn)) return false;
        return wait_aux_cb(0);
    };

    // 1. Validate all live images BEFORE writing anything (fail-closed!)
    struct LiveImgPlan {
        uint64_t img_id = 0ull;
        ImgMeta meta{};
        SnapFormatAspectInfo finfo{};
        uint32_t eff_layers = 1u;
        bool has_any_data = false;
        bool skip_pixel_readback = false; // Unbound sparse image: preserve layout only
    };
    const auto& sio_map = snap_tracker_.sparse_img_opaque_binds();
    const auto& sit_map = snap_tracker_.sparse_img_tile_binds();
    std::unordered_set<uint64_t> sparse_img_mems;
    for (const auto& kv : sio_map) {
        if (!imgs_.count(kv.first)) continue;
        for (const auto& ekv : kv.second) if (ekv.second.mem_id != 0ull) sparse_img_mems.insert(ekv.second.mem_id);
    }
    for (const auto& kv : sit_map) {
        if (!imgs_.count(kv.first)) continue;
        for (const auto& e : kv.second) if (e.mem_id != 0ull) sparse_img_mems.insert(e.mem_id);
    }

    // Placed-heap VkImage interval-overlap deduplication (D3D12/vkd3d-proton transient heaps):
    // keep ONLY the most-recently-used image per overlapping [bind_offset, bind_offset + mem_req_size)
    // range so superseded dead aliases are skipped from BOTH IMLY and IMSB!
    std::vector<SnapImgIntervalCandidate> img_cands;
    img_cands.reserve(imgs_.size());
    for (auto& kv : imgs_) {
        ImgMeta& meta = kv.second;
        if (meta.handle == VK_NULL_HANDLE) continue;
        if (!layout_tracker_.has_non_undefined(meta.handle)) continue;
        const bool is_sparse = ((meta.orig_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0u);
        if (meta.mem_req_size == 0ull && !meta.is_swapchain && !is_sparse &&
            meta.bound_mem_id != 0ull && d.GetImageMemoryRequirements) {
            VkMemoryRequirements mr{};
            d.GetImageMemoryRequirements(d.device, meta.handle, &mr);
            meta.mem_req_size = mr.size;
        }
        img_cands.push_back({kv.first, meta.bound_mem_id, meta.bind_offset, meta.mem_req_size,
                             meta.last_use_seq, meta.is_swapchain, is_sparse});
    }
    const size_t non_undef_img_cnt = img_cands.size();
    uint64_t dedup_dropped_imgs = 0ull;
    std::vector<uint64_t> sorted_img_ids = snap_dedup_placed_images(std::move(img_cands), &dedup_dropped_imgs);
    if (dedup_dropped_imgs > 0ull) {
        fprintf(stderr, "[MidSnap] Placed-image interval dedup: kept=%zu dedup_dropped=%llu (total_non_undef=%zu)\n",
                sorted_img_ids.size(), (unsigned long long)dedup_dropped_imgs, non_undef_img_cnt);
    }

    std::vector<LiveImgPlan> img_plans;
    std::vector<SnapImgLayoutEntry> layout_entries;
    img_plans.reserve(sorted_img_ids.size());

    for (uint64_t iid : sorted_img_ids) {
        const ImgMeta& meta = imgs_[iid];
        VkImage im = meta.handle;
        const bool is_sparse = ((meta.orig_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0u);
        bool has_sparse_backing = false;
        if (is_sparse) {
            if (meta.samples > 1u) {
                if (err_out) {
                    *err_out = "fail-closed: live non-UNDEFINED sparse MSAA image img_id=" + std::to_string(iid) +
                               " (samples=" + std::to_string(meta.samples) + ", fmt=" + std::to_string((int)meta.fmt) + ")";
                }
                return false;
            }
            auto oit = sio_map.find(iid);
            if (oit != sio_map.end()) {
                for (const auto& ekv : oit->second) {
                    const auto& e = ekv.second;
                    if (e.mem_id != 0ull && e.size > 0ull) { has_sparse_backing = true; break; }
                }
            }
            if (!has_sparse_backing) {
                auto tit = sit_map.find(iid);
                if (tit != sit_map.end()) {
                    for (const auto& e : tit->second) {
                        if (e.mem_id != 0ull && e.extent.width > 0u && e.extent.height > 0u && e.extent.depth > 0u) {
                            has_sparse_backing = true;
                            break;
                        }
                    }
                }
            }
            if (has_sparse_backing && !meta.can_xfer_src) {
                if (err_out) {
                    *err_out = "fail-closed: live bound sparse image img_id=" + std::to_string(iid) +
                               " lacks TRANSFER_SRC usage";
                }
                return false;
            }
        } else if (meta.samples > 1u) {
            if (meta.image_type != VK_IMAGE_TYPE_2D || meta.mips > 1u ||
                !meta.can_sample || snap_vk_format_msaa_class(meta.fmt) == SnapMsaaClass::Unsupported) {
                if (err_out) {
                    *err_out = "fail-closed: live non-UNDEFINED MSAA image img_id=" + std::to_string(iid) +
                               " (samples=" + std::to_string(meta.samples) + ", fmt=" + std::to_string((int)meta.fmt) +
                               ", can_sample=" + std::to_string((int)meta.can_sample) + ")";
                }
                return false;
            }
        } else if (!meta.can_xfer_src) {
            if (err_out) {
                *err_out = "fail-closed: live non-UNDEFINED image img_id=" + std::to_string(iid) +
                           " lacks TRANSFER_SRC usage";
            }
            return false;
        }
        SnapFormatAspectInfo finfo{};
        if (!snap_vk_format_aspect_info(meta.fmt, finfo)) {
            if (err_out) {
                *err_out = "fail-closed: unsupported VkFormat=" + std::to_string((int)meta.fmt) +
                           " on live image img_id=" + std::to_string(iid);
            }
            return false;
        }
        LiveImgPlan plan{};
        plan.img_id = iid;
        plan.meta = meta;
        plan.finfo = finfo;
        plan.eff_layers = (meta.image_type == VK_IMAGE_TYPE_3D) ? 1u : std::max(1u, meta.layers);
        plan.skip_pixel_readback = (is_sparse && !has_sparse_backing);
        const uint32_t eff_mips = std::max(1u, meta.mips);

        for (uint32_t a = 0u; a < finfo.aspect_count; ++a) {
            const uint8_t aidx = (finfo.aspects[a] == VK_IMAGE_ASPECT_STENCIL_BIT) ? 1u : 0u;
            bool all_same = true;
            VkImageLayout first_lay = layout_tracker_.get_subres_aspect(im, aidx, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED);
            for (uint32_t m = 0u; m < eff_mips && all_same; ++m) {
                for (uint32_t l = 0u; l < plan.eff_layers; ++l) {
                    if (layout_tracker_.get_subres_aspect(im, aidx, m, l, VK_IMAGE_LAYOUT_UNDEFINED) != first_lay) {
                        all_same = false;
                        break;
                    }
                }
            }
            if (all_same) {
                if (first_lay != VK_IMAGE_LAYOUT_UNDEFINED) {
                    plan.has_any_data = true;
                    layout_entries.push_back({iid, static_cast<uint32_t>(finfo.aspects[a]),
                                              UINT32_MAX, UINT32_MAX, static_cast<uint32_t>(first_lay)});
                }
            } else {
                for (uint32_t m = 0u; m < eff_mips; ++m) {
                    for (uint32_t l = 0u; l < plan.eff_layers; ++l) {
                        VkImageLayout ly = layout_tracker_.get_subres_aspect(im, aidx, m, l, VK_IMAGE_LAYOUT_UNDEFINED);
                        if (ly != VK_IMAGE_LAYOUT_UNDEFINED) {
                            plan.has_any_data = true;
                            layout_entries.push_back({iid, static_cast<uint32_t>(finfo.aspects[a]),
                                                      m, l, static_cast<uint32_t>(ly)});
                        }
                    }
                }
            }
        }
        if (plan.has_any_data) img_plans.push_back(plan);
    }

    // Check built AS serialization PFNs + O(N log N) per-mem_id interval-overlap deduplication
    // (drops stale D3D12/vkd3d-proton placed-heap handles superseded by newer overlapping builds)
    // and BLAS -> GENERIC -> TLAS ordering.
    std::vector<uint64_t> live_built_as;
    uint64_t dedup_dropped_as = 0ull;
    uint64_t saved_as_cnt = 0ull;
    uint64_t skipped_as_cnt = 0ull;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    {
        std::vector<SnapAsIntervalCandidate> as_cands;
        as_cands.reserve(asses_.size());
        for (const auto& kv : asses_) {
            const auto& m = kv.second;
            if (!m.built || m.handle == VK_NULL_HANDLE || m.size == 0ull) continue;
            uint64_t mid = 0ull;
            uint64_t moff = m.buf_offset;
            if (m.buf_id != 0ull) {
                auto bit = bufs_.find(m.buf_id);
                if (bit == bufs_.end() || bit->second.handle == VK_NULL_HANDLE) {
                    ++dedup_dropped_as;
                    continue;
                }
                mid = bit->second.bound_mem_id;
                moff = bit->second.bound_off + m.buf_offset;
            }
            as_cands.push_back({kv.first, mid, moff, m.size, m.as_type, m.build_seq});
        }
        live_built_as = smrast::replay::snap_dedup_and_order_as_intervals(std::move(as_cands), &dedup_dropped_as);
    }
    if (!live_built_as.empty()) {
        if (!d.CmdWriteAccelerationStructuresPropertiesKHR || !d.CmdCopyAccelerationStructureToMemoryKHR ||
            !d.CreateQueryPool || !d.GetQueryPoolResults || !d.has_bda) {
            if (err_out) *err_out = "fail-closed: live built AS present but AS serialization PFNs unavailable";
            return false;
        }
    }
#endif

    // Check micromaps fail-closed
    if (!micromaps_.empty()) {
        if (err_out) *err_out = "fail-closed: live VkMicromapEXT snapshot serialization is not yet supported";
        return false;
    }

    // 2. Prepare SnapshotHeader & open atomic SnapshotWriter
    SnapshotHeader hdr{};
    hdr.version = kSnapshotVersion;
    hdr.flags = 0u;
    hdr.frame_id = 0ull;
    hdr.init_chunk_count = 0u;
    hdr.seen_mq = 1u;
    hdr.seen_compiled_hint = 0u;
    hdr.cur_frame_safe_depth = 1u;
    hdr.trace_digest_sha256 = "MID_SESSION_LIVE";
    hdr.device_uuid_hex = d.device_uuid_hex;
    hdr.driver_version_str = d.driver_version_str;
    hdr.driver_version = d.driver_version;
    hdr.icd_kind = d.is_sw_icd ? "sw" : "hw";
    hdr.gpu_name = d.gpu_name;
    hdr.counts.mems = static_cast<uint32_t>(mems_.size());
    hdr.counts.bufs = static_cast<uint32_t>(bufs_.size());
    hdr.counts.imgs = static_cast<uint32_t>(imgs_.size());
    hdr.counts.views = static_cast<uint32_t>(views_.size());
    hdr.counts.bviews = static_cast<uint32_t>(bviews_.size());
    hdr.counts.samps = static_cast<uint32_t>(samps_.size());
    hdr.counts.mods = static_cast<uint32_t>(mods_.size());
    hdr.counts.dsls = static_cast<uint32_t>(dsls_.size());
    hdr.counts.pls = static_cast<uint32_t>(pls_.size());
    hdr.counts.rps = static_cast<uint32_t>(rps_.size());
    hdr.counts.fbs = static_cast<uint32_t>(fbs_.size());
    hdr.counts.pipes = static_cast<uint32_t>(pipes_.size());
    hdr.counts.dss = static_cast<uint32_t>(dss_.size());
    hdr.counts.qpools = static_cast<uint32_t>(qpools_.size());
    hdr.counts.sems = static_cast<uint32_t>(sems_.size());
    hdr.counts.asses = static_cast<uint32_t>(asses_.size());
    hdr.counts.micromaps = static_cast<uint32_t>(micromaps_.size());

    const auto hq = smrast::common::probe_host_quota(/*probe_uffd=*/false);
    const int zstd_workers = std::clamp<int>(static_cast<int>(hq.effective_cpus / 2u), 1, 8);
    SnapshotWriter writer;
    if (!writer.open(snap_path, hdr, /*zstd_level=*/1, zstd_workers, err_out)) return false;

    // 3. Write SEC_OBJ_STREAM ("OBJS")
    uint64_t retained_nodes = 0ull;
    {
        std::vector<uint8_t> obj_stream;
        snap_tracker_.build_compacted_object_stream(obj_stream, &retained_nodes);
        if (!writer.write_section(kSnapSecObjStream, nullptr, 0u, obj_stream.data(), obj_stream.size(), false, err_out)) {
            return false;
        }
    }

    // 4. Write SEC_SYNC_STATE ("SYNC")
    {
        std::vector<uint64_t> sem_ids;
        sem_ids.reserve(sems_.size());
        for (const auto& kv : sems_) if (kv.second.handle != VK_NULL_HANDLE) sem_ids.push_back(kv.first);
        std::sort(sem_ids.begin(), sem_ids.end());

        std::vector<uint8_t> sbuf;
        put_u32(sbuf, static_cast<uint32_t>(sem_ids.size()));
        for (uint64_t sid : sem_ids) {
            const auto& sm = sems_[sid];
            uint64_t tval = 0ull;
            uint8_t bsig = 0u;
            if (sm.is_timeline) {
                if (!d.GetSemaphoreCounterValue || d.GetSemaphoreCounterValue(d.device, sm.handle, &tval) != VK_SUCCESS) {
                    if (err_out) *err_out = "failed querying timeline semaphore counter for sid=" + std::to_string(sid);
                    return false;
                }
            } else {
                bsig = sm.binary_signaled ? 1u : 0u;
                tval = sm.binary_signaled ? 1ull : 0ull;
            }
            put_u64(sbuf, sid);
            put_u8(sbuf, sm.is_timeline ? 1u : 0u);
            put_u8(sbuf, bsig);
            put_u64(sbuf, tval);
        }
        if (!writer.write_section(kSnapSecSyncState, nullptr, 0u, sbuf.data(), sbuf.size(), false, err_out)) {
            return false;
        }
    }

    // 5. Write SEC_SPARSE_BINDS ("SPRS")
    {
        std::vector<uint8_t> spbuf;
        const auto& sbb = snap_tracker_.sparse_buf_binds();
        const auto& sio = snap_tracker_.sparse_img_opaque_binds();
        const auto& sit = snap_tracker_.sparse_img_tile_binds();
        std::vector<uint64_t> bkeys, okeys, tkeys;
        for (const auto& kv : sbb) if (bufs_.count(kv.first) && !kv.second.empty()) bkeys.push_back(kv.first);
        for (const auto& kv : sio) if (imgs_.count(kv.first) && !kv.second.empty()) okeys.push_back(kv.first);
        for (const auto& kv : sit) if (imgs_.count(kv.first) && !kv.second.empty()) tkeys.push_back(kv.first);
        std::sort(bkeys.begin(), bkeys.end());
        std::sort(okeys.begin(), okeys.end());
        std::sort(tkeys.begin(), tkeys.end());

        put_u32(spbuf, static_cast<uint32_t>(bkeys.size()));
        for (uint64_t bid : bkeys) {
            const auto& v = sbb.at(bid);
            put_u64(spbuf, bid);
            put_u32(spbuf, static_cast<uint32_t>(v.size()));
            for (const auto& ekv : v) {
                const auto& e = ekv.second;
                put_u64(spbuf, e.res_offset); put_u64(spbuf, e.size);
                put_u64(spbuf, e.mem_id); put_u64(spbuf, e.mem_offset); put_u32(spbuf, e.flags);
            }
        }
        put_u32(spbuf, static_cast<uint32_t>(okeys.size()));
        for (uint64_t iid : okeys) {
            const auto& v = sio.at(iid);
            put_u64(spbuf, iid);
            put_u32(spbuf, static_cast<uint32_t>(v.size()));
            for (const auto& ekv : v) {
                const auto& e = ekv.second;
                put_u64(spbuf, e.res_offset); put_u64(spbuf, e.size);
                put_u64(spbuf, e.mem_id); put_u64(spbuf, e.mem_offset); put_u32(spbuf, e.flags);
            }
        }
        put_u32(spbuf, static_cast<uint32_t>(tkeys.size()));
        for (uint64_t iid : tkeys) {
            const auto& v = sit.at(iid);
            put_u64(spbuf, iid);
            put_u32(spbuf, static_cast<uint32_t>(v.size()));
            for (const auto& e : v) {
                put_pod(spbuf, e.subresource); put_pod(spbuf, e.offset); put_pod(spbuf, e.extent);
                put_u64(spbuf, e.mem_id); put_u64(spbuf, e.mem_offset); put_u32(spbuf, e.flags);
            }
        }
        if (!writer.write_section(kSnapSecSparseBinds, nullptr, 0u, spbuf.data(), spbuf.size(), false, err_out)) {
            return false;
        }
    }

    // 6. Write SEC_BDA_VERIFY ("BDAV")
    {
        std::vector<SnapBdaVerifyEntry> bdas;
        for (const auto& kv : buf_bdas_) {
            if (bufs_.count(kv.first) && kv.second.live_bda != 0ull) bdas.push_back(kv.second);
        }
        for (const auto& kv : as_bdas_) {
            if (asses_.count(kv.first) && kv.second.live_bda != 0ull) bdas.push_back(kv.second);
        }
        std::sort(bdas.begin(), bdas.end(), [](const auto& a, const auto& b) {
            if (a.is_as != b.is_as) return a.is_as < b.is_as;
            return a.obj_id < b.obj_id;
        });
        std::vector<uint8_t> bbuf;
        put_u32(bbuf, static_cast<uint32_t>(bdas.size()));
        for (const auto& e : bdas) {
            put_u8(bbuf, e.is_as);
            put_u64(bbuf, e.obj_id);
            put_u64(bbuf, e.rec_bda);
            put_u64(bbuf, e.live_bda);
            put_u64(bbuf, e.size);
        }
        if (!writer.write_section(kSnapSecBdaVerify, nullptr, 0u, bbuf.data(), bbuf.size(), false, err_out)) {
            return false;
        }
    }

    // 7. Write SEC_DS_STREAM ("DSCS")
    uint64_t live_ds_slots = 0ull, pruned_ds_slots = 0ull;
    {
        std::unordered_set<uint64_t> lb, lv, las;
        lb.reserve(bufs_.size()); for (const auto& kv : bufs_) if (kv.second.handle) lb.insert(kv.first);
        lv.reserve(views_.size()); for (const auto& kv : views_) lv.insert(kv.first);
        las.reserve(asses_.size()); for (const auto& kv : asses_) if (kv.second.handle) las.insert(kv.first);

        std::vector<uint8_t> ds_stream;
        {
            std::lock_guard<std::mutex> dlk(ds_mtx_);
            snap_tracker_.build_compacted_ds_stream(ds_stream, lb, lv, samps_, bviews_, las, &live_ds_slots, &pruned_ds_slots);
        }
        if (!writer.write_section(kSnapSecDsStream, nullptr, 0u, ds_stream.data(), ds_stream.size(), false, err_out)) {
            return false;
        }
    }

    // 8. Allocate double-buffered cached staging buffers (2 x 32 MiB preferred, progressive fallback
    //    32 -> 16 -> 8 -> 4 MiB, system-RAM HOST_CACHED preferred over VRAM/BAR1; no BDA required here
    //    because AS serialization allocates big_as_buf on demand).
    MidStagingBuf stgs[2];
    if (!stgs[0].init_with_fallback(&d, kMidSnapStagingBytes, kMidSnapStagingMin, /*want_bda=*/false, err_out)) {
        return false;
    }
    int num_stgs = 1;
    {
        std::string stg2_err;
        if (stgs[1].init_with_fallback(&d, stgs[0].cap, kMidSnapStagingMin, /*want_bda=*/false, &stg2_err)) {
            num_stgs = 2;
        } else {
            fprintf(stderr, "[SmCallLog] Mid-session double-buffered staging unavailable (%s); continuing single-buffered\n",
                    stg2_err.c_str());
        }
    }
    MidStagingBuf& stg = stgs[0];
    const uint64_t mem_chunk_cap = std::min<uint64_t>(
        kMidSnapMemChunkBytes,
        num_stgs == 2 ? std::min<uint64_t>(stgs[0].cap, stgs[1].cap) : stgs[0].cap);

    // 9. Write SEC_MEM_CHUNK ("MEMC") — exact live GPU memory & buffers + shadow baseline sync!
    uint64_t mem_chunks_written = 0ull, mem_zero_bytes = 0ull, mem_total_bytes = 0ull;
    {
        std::vector<uint64_t> sorted_mids;
        sorted_mids.reserve(mems_.size());
        for (const auto& kv : mems_) if (kv.second.handle != VK_NULL_HANDLE) sorted_mids.push_back(kv.first);
        std::sort(sorted_mids.begin(), sorted_mids.end());

        std::unordered_map<uint64_t, std::vector<uint64_t>> mem_to_bufs;
        for (const auto& kv : bufs_) {
            if (kv.second.handle != VK_NULL_HANDLE && kv.second.bound_mem_id != 0ull) {
                mem_to_bufs[kv.second.bound_mem_id].push_back(kv.first);
            }
        }
        for (auto& kv : mem_to_bufs) std::sort(kv.second.begin(), kv.second.end());

        auto emit_mem_chunk = [&](uint8_t target_kind, uint64_t obj_id, uint64_t off, uint64_t len,
                                  uint32_t flags, uint64_t shadow_len, const uint8_t* data) -> bool {
            uint8_t pref[37];
            pref[0] = target_kind;
            std::memcpy(pref +  1, &obj_id, 8u);
            std::memcpy(pref +  9, &off, 8u);
            std::memcpy(pref + 17, &len, 8u);
            std::memcpy(pref + 25, &flags, 4u);
            std::memcpy(pref + 29, &shadow_len, 8u);
            const bool allow_z = (len >= 4u);
            bool was_zero = false;
            const bool ok = writer.write_section(kSnapSecMemChunk, pref, sizeof(pref),
                                                 data, static_cast<size_t>(len), allow_z, err_out, &was_zero);
            if (!ok) return false;
            if (was_zero) mem_zero_bytes += len;
            mem_total_bytes += len;
            mem_chunks_written++;
            return true;
        };

        auto readback_buf_chunks = [&](VkBuffer src_buf, uint64_t total_sz, uint8_t target_kind,
                                       uint64_t obj_id, uint32_t base_flags,
                                       VkDeviceMemory sync_mem_handle, uint64_t sync_total_sz) -> bool {
            if (total_sz == 0ull) return true;
            auto submit_chunk = [&](int slot, uint64_t off, uint64_t len) -> bool {
                return submit_aux_cb(slot, [&](VkCommandBuffer cb) {
                    VkBufferCopy reg{off, 0ull, len};
                    d.CmdCopyBuffer(cb, src_buf, stgs[slot].buf, 1u, &reg);
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
                    d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                         0, 1u, &mb, 0, nullptr, 0, nullptr);
                });
            };
            int cur_slot = 0;
            uint64_t cur_off = 0ull;
            uint64_t cur_len = std::min<uint64_t>(mem_chunk_cap, total_sz);
            if (!submit_chunk(cur_slot, cur_off, cur_len)) {
                if (err_out) *err_out = "GPU buffer readback submit failed during mid-session snapshot export";
                return false;
            }
            while (cur_off < total_sz) {
                if (!wait_aux_cb(cur_slot)) {
                    if (err_out) *err_out = "GPU buffer readback wait failed during mid-session snapshot export";
                    return false;
                }
                stgs[cur_slot].invalidate();

                // Kick off GPU DMA for next chunk into the other staging buffer while CPU runs
                // shadow_sync + AVX2 zero-scan + Zstd MT + async SHA256-NI/fwrite on cur_slot!
                const uint64_t next_off = cur_off + cur_len;
                const uint64_t next_len = (next_off < total_sz) ? std::min<uint64_t>(mem_chunk_cap, total_sz - next_off) : 0ull;
                int next_slot = (num_stgs == 2) ? (1 - cur_slot) : 0;
                bool pipelined_next = false;
                if (next_off < total_sz && num_stgs == 2) {
                    if (!submit_chunk(next_slot, next_off, next_len)) {
                        if (err_out) *err_out = "GPU buffer readback pipelined submit failed during mid-session snapshot export";
                        return false;
                    }
                    pipelined_next = true;
                }

                uint32_t cflags = base_flags;
                uint64_t sh_len = 0ull;
                if (sync_mem_handle != VK_NULL_HANDLE && shadow_sync) {
                    shadow_sync(sync_mem_handle, sync_total_sz, cur_off, stgs[cur_slot].ptr, cur_len);
                    cflags |= kSnapMemFlagShadowMatches;
                    sh_len = sync_total_sz;
                }
                if (!emit_mem_chunk(target_kind, obj_id, cur_off, cur_len, cflags, sh_len, stgs[cur_slot].ptr)) {
                    if (pipelined_next) (void)wait_aux_cb(next_slot);
                    return false;
                }

                cur_off = next_off;
                cur_len = next_len;
                cur_slot = next_slot;
                if (cur_off < total_sz && !pipelined_next) {
                    if (!submit_chunk(cur_slot, cur_off, cur_len)) {
                        if (err_out) *err_out = "GPU buffer readback submit failed during mid-session snapshot export";
                        return false;
                    }
                }
            }
            return true;
        };

        auto readback_bound_bufs = [&](uint64_t mid) -> bool {
            auto mbit = mem_to_bufs.find(mid);
            if (mbit == mem_to_bufs.end()) return true;
            for (uint64_t bid : mbit->second) {
                const auto& bm = bufs_[bid];
                if (bm.size == 0ull) continue;
                if (!bm.can_xfer_src) {
                    if (err_out) *err_out = "fail-closed: live buffer lacks TRANSFER_SRC on mixed/unaliasable memory bid=" + std::to_string(bid);
                    return false;
                }
                if (!readback_buf_chunks(bm.handle, bm.size, kSnapMemTargetBufSlice, bid, 0u, VK_NULL_HANDLE, 0ull)) {
                    return false;
                }
            }
            return true;
        };

        for (uint64_t mid : sorted_mids) {
            const auto& mm = mems_[mid];
            if (mm.is_ded_img || mm.size == 0ull) continue;
            const uint64_t msz = static_cast<uint64_t>(mm.size);
            const bool has_imgs = (mem_imgs_.count(mid) != 0u && !mem_imgs_[mid].empty()) ||
                                  (sparse_img_mems.count(mid) != 0u);

            if (mm.is_hv || !has_imgs) {
                VkBuffer read_buf = VK_NULL_HANDLE;
                VkBuffer temp_alias = VK_NULL_HANDLE;
                if (mm.ded_buf_id != 0ull) {
                    auto dbit = bufs_.find(mm.ded_buf_id);
                    if (dbit != bufs_.end() && dbit->second.handle && dbit->second.can_xfer_src && dbit->second.size >= msz) {
                        read_buf = dbit->second.handle;
                    }
                } else {
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, msz,
                                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                    VkBuffer ab = VK_NULL_HANDLE;
                    if (d.CreateBuffer(d.device, &bci, nullptr, &ab) == VK_SUCCESS && ab) {
                        VkMemoryRequirements mr{};
                        d.GetBufferMemoryRequirements(d.device, ab, &mr);
                        if ((mr.memoryTypeBits & (1u << mm.mti)) && mr.size <= msz &&
                            d.BindBufferMemory(d.device, ab, mm.handle, 0) == VK_SUCCESS) {
                            temp_alias = ab;
                            read_buf = ab;
                        } else {
                            d.DestroyBuffer(d.device, ab, nullptr);
                        }
                    }
                }

                const uint32_t bflags = mm.is_hv ? kSnapMemFlagHostVisible : 0u;
                bool ok = true;
                if (read_buf != VK_NULL_HANDLE) {
                    ok = readback_buf_chunks(read_buf, msz, kSnapMemTargetWholeMem, mid, bflags,
                                             mm.is_hv ? mm.handle : VK_NULL_HANDLE, mm.is_hv ? msz : 0ull);
                    if (temp_alias != VK_NULL_HANDLE) d.DestroyBuffer(d.device, temp_alias, nullptr);
                } else if (mm.is_hv) {
                    // Direct host mapped fallback (full existing map or temporary map)
                    MidSnapMappedView mv = mapped_lookup ? mapped_lookup(mm.handle) : MidSnapMappedView{};
                    const uint8_t* hp = nullptr;
                    void* tmp_map = nullptr;
                    if (mv.is_mapped && mv.ptr && mv.offset == 0ull && mv.size >= msz) {
                        hp = mv.ptr;
                    } else if (!mv.is_mapped && d.MapMemory && d.UnmapMemory) {
                        if (d.MapMemory(d.device, mm.handle, 0ull, msz, 0u, &tmp_map) == VK_SUCCESS && tmp_map) {
                            hp = reinterpret_cast<const uint8_t*>(tmp_map);
                        }
                    }
                    if (hp) {
                        if (mm.mti < d.mem_props.memoryTypeCount &&
                            (d.mem_props.memoryTypes[mm.mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0u &&
                            d.InvalidateMappedMemoryRanges) {
                            VkMappedMemoryRange mrng{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mm.handle, 0ull, VK_WHOLE_SIZE};
                            d.InvalidateMappedMemoryRanges(d.device, 1u, &mrng);
                        }
                        for (uint64_t off = 0ull; off < msz && ok; off += kMidSnapMemChunkBytes) {
                            const uint64_t len = std::min<uint64_t>(kMidSnapMemChunkBytes, msz - off);
                            uint32_t cflags = bflags;
                            uint64_t sh_len = 0ull;
                            if (shadow_sync) {
                                shadow_sync(mm.handle, msz, off, hp + off, len);
                                cflags |= kSnapMemFlagShadowMatches;
                                sh_len = msz;
                            }
                            ok = emit_mem_chunk(kSnapMemTargetWholeMem, mid, off, len, cflags, sh_len, hp + off);
                        }
                        if (tmp_map) d.UnmapMemory(d.device, mm.handle);
                    } else {
                        ok = readback_bound_bufs(mid);
                    }
                } else {
                    ok = readback_bound_bufs(mid);
                }
                if (!ok) return false;
            } else {
                // Mixed DEVICE_LOCAL heap with optimal images: snapshot each live buffer individually!
                if (!readback_bound_bufs(mid)) return false;
            }
        }
    }

    // 10. Write SEC_IMG_LAYOUTS ("IMLY") BEFORE SEC_IMG_BATCH
    {
        std::vector<uint8_t> lbuf;
        put_u32(lbuf, static_cast<uint32_t>(layout_entries.size()));
        for (const auto& le : layout_entries) {
            put_u64(lbuf, le.img_id);
            put_u32(lbuf, le.aspect_mask);
            put_u32(lbuf, le.mip);
            put_u32(lbuf, le.layer);
            put_u32(lbuf, le.vk_layout);
        }
        if (!writer.write_section(kSnapSecImgLayouts, nullptr, 0u, lbuf.data(), lbuf.size(), false, err_out)) {
            return false;
        }
    }

    // 11. Write SEC_IMG_BATCH ("IMSB") — double-buffered GPU image readback overlapped with Zstd + SHA256-NI!
    uint64_t img_subres_written = 0ull, img_zero_bytes = 0ull, img_total_bytes = 0ull;
    {
        std::vector<SubresReadJob> batch;
        std::vector<SubresReadJob> pending_batch;
        uint64_t batch_off = 0ull;
        int cur_img_slot = 0;
        int pending_img_slot = -1;

        auto pack_and_write_img_batch = [&](int slot, const std::vector<SubresReadJob>& jobs) -> bool {
            if (!wait_aux_cb(slot)) {
                if (err_out) *err_out = "GPU image readback wait failed during mid-session snapshot export";
                return false;
            }
            stgs[slot].invalidate();
            constexpr size_t kMaxPackedBatchBytes = 32u * 1024u * 1024u;
            std::vector<uint8_t> bpref, bdata;
            uint32_t bcnt = 0u;
            auto emit_packed = [&]() -> bool {
                if (bcnt == 0u) return true;
                std::memcpy(bpref.data(), &bcnt, 4u);
                const bool ok = writer.write_section(kSnapSecImgBatch, bpref.data(), bpref.size(),
                                                     bdata.empty() ? nullptr : bdata.data(), bdata.size(),
                                                     false, err_out);
                bpref.clear(); bdata.clear(); bcnt = 0u;
                return ok;
            };
            for (const auto& j : jobs) {
                const uint8_t* ptr = stgs[slot].ptr + j.stg_off;
                const bool is_z = snap_is_all_zero(ptr, static_cast<size_t>(j.raw_bytes));
                if (is_z) img_zero_bytes += j.raw_bytes;
                img_total_bytes += j.raw_bytes;
                img_subres_written++;
                if (bcnt > 0u && !is_z && bdata.size() + static_cast<size_t>(j.raw_bytes) > kMaxPackedBatchBytes) {
                    if (!emit_packed()) return false;
                }
                if (bcnt == 0u) { bpref.clear(); put_u32(bpref, 0u); }
                put_u64(bpref, j.img_id);
                put_u32(bpref, static_cast<uint32_t>(j.aspect));
                put_u32(bpref, j.mip);
                put_u32(bpref, j.layer);
                put_u32(bpref, j.w);
                put_u32(bpref, j.y_off);
                put_u32(bpref, j.y_cnt);
                put_u32(bpref, j.z_off);
                put_u32(bpref, j.z_cnt);
                put_u32(bpref, static_cast<uint32_t>(j.fmt));
                put_u64(bpref, j.raw_bytes);
                put_u8(bpref, is_z ? 1u : 0u);
                if (!is_z && j.raw_bytes > 0ull) {
                    const size_t old_sz = bdata.size();
                    bdata.resize(old_sz + static_cast<size_t>(j.raw_bytes));
                    std::memcpy(bdata.data() + old_sz, ptr, static_cast<size_t>(j.raw_bytes));
                }
                bcnt++;
            }
            return emit_packed();
        };

        auto drain_pending_img_batch = [&]() -> bool {
            if (pending_img_slot < 0) return true;
            const int pslot = pending_img_slot;
            pending_img_slot = -1;
            const bool ok = pack_and_write_img_batch(pslot, pending_batch);
            pending_batch.clear();
            return ok;
        };

        auto flush_img_batch = [&](bool force_drain = false) -> bool {
            if (!batch.empty()) {
                std::vector<VkImageMemoryBarrier> pre_bars, post_bars;
                pre_bars.reserve(batch.size());
                post_bars.reserve(batch.size());

                struct BarKey {
                    VkImage im;
                    uint32_t asp, mip, lay;
                    bool operator<(const BarKey& o) const noexcept {
                        if (im != o.im) return im < o.im;
                        if (asp != o.asp) return asp < o.asp;
                        if (mip != o.mip) return mip < o.mip;
                        return lay < o.lay;
                    }
                };
                std::map<BarKey, VkImageLayout> seen_bars;
                for (const auto& j : batch) {
                    BarKey bk{j.im, static_cast<uint32_t>(j.barrier_aspect), j.mip, j.layer};
                    if (seen_bars.emplace(bk, j.orig_lay).second && j.orig_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                        VkImageSubresourceRange srr{j.barrier_aspect, j.mip, 1u, j.layer, 1u};
                        pre_bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                            snap_access_for_layout(j.orig_lay, true), VK_ACCESS_TRANSFER_READ_BIT,
                                            j.orig_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, j.im, srr});
                        post_bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                             VK_ACCESS_TRANSFER_READ_BIT, snap_access_for_layout(j.orig_lay, false),
                                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, j.orig_lay,
                                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, j.im, srr});
                    }
                }

                // Single-buffered or slot collision -> drain previous first
                if (num_stgs < 2 || pending_img_slot == cur_img_slot) {
                    if (!drain_pending_img_batch()) return false;
                }
                const int submit_slot = cur_img_slot;
                if (!submit_aux_cb(submit_slot, [&](VkCommandBuffer cb) {
                    if (!pre_bars.empty()) {
                        d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             0, 0, nullptr, 0, nullptr,
                                             static_cast<uint32_t>(pre_bars.size()), pre_bars.data());
                    }
                    for (const auto& j : batch) {
                        VkBufferImageCopy reg{};
                        reg.bufferOffset = j.stg_off;
                        reg.imageSubresource = {j.aspect, j.mip, j.layer, 1u};
                        reg.imageOffset = {0, static_cast<int32_t>(j.y_off), static_cast<int32_t>(j.z_off)};
                        reg.imageExtent = {j.w, j.y_cnt, j.z_cnt};
                        d.CmdCopyImageToBuffer(cb, j.im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stgs[submit_slot].buf, 1u, &reg);
                    }
                    VkMemoryBarrier hmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
                    d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         0, 1u, &hmb, 0, nullptr,
                                         static_cast<uint32_t>(post_bars.size()), post_bars.empty() ? nullptr : post_bars.data());
                })) {
                    if (pending_img_slot >= 0) (void)wait_aux_cb(pending_img_slot);
                    if (err_out) *err_out = "GPU image readback submit failed during mid-session snapshot export";
                    return false;
                }

                // While GPU DMAs submit_slot, drain previous pending_img_slot on CPU (zero-check + Zstd + SHA256)!
                if (pending_img_slot >= 0) {
                    const int prev_slot = pending_img_slot;
                    pending_img_slot = -1;
                    if (!pack_and_write_img_batch(prev_slot, pending_batch)) {
                        (void)wait_aux_cb(submit_slot);
                        return false;
                    }
                    pending_batch.clear();
                }

                pending_batch.swap(batch);
                batch.clear();
                batch_off = 0ull;
                pending_img_slot = submit_slot;
                cur_img_slot = (num_stgs == 2) ? (1 - submit_slot) : 0;
            }
            if (force_drain) {
                return drain_pending_img_batch();
            }
            return true;
        };

        MidMsaaExtractCtx msaa_ctx;
        for (const auto& plan : img_plans) {
            if (plan.skip_pixel_readback) continue; // Unbound sparse image: layout preserved via SEC_IMG_LAYOUTS
            if (plan.meta.samples > 1u) {
                if (!flush_img_batch(/*force_drain=*/true)) return false;
                if (!msaa_ctx.ensure_init(&d, err_out)) return false;
                const uint32_t S = plan.meta.samples;
                const uint32_t L = plan.eff_layers;
                const uint32_t mw = std::max(1u, plan.meta.w);
                const uint32_t mh = std::max(1u, plan.meta.h);
                for (uint32_t a = 0u; a < plan.finfo.aspect_count; ++a) {
                    std::vector<VkImageLayout> lay_vec(L, VK_IMAGE_LAYOUT_UNDEFINED);
                    std::vector<VkImageAspectFlags> basp_vec(L, plan.finfo.aspects[a]);
                    bool any_active = false;
                    for (uint32_t l = 0u; l < L; ++l) {
                        const VkImageLayout lay0 = layout_tracker_.get_subres_aspect(plan.meta.handle, 0u, 0u, l, VK_IMAGE_LAYOUT_UNDEFINED);
                        const VkImageLayout lay1 = (plan.finfo.aspect_count == 2u)
                            ? layout_tracker_.get_subres_aspect(plan.meta.handle, 1u, 0u, l, VK_IMAGE_LAYOUT_UNDEFINED)
                            : VK_IMAGE_LAYOUT_UNDEFINED;
                        const VkImageLayout ly = (a == 0u) ? lay0 : lay1;
                        lay_vec[l] = ly;
                        if (ly != VK_IMAGE_LAYOUT_UNDEFINED) any_active = true;
                        if (plan.finfo.aspect_count == 2u && lay0 == lay1 && lay0 != VK_IMAGE_LAYOUT_UNDEFINED) {
                            basp_vec[l] = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
                        }
                    }
                    if (!any_active) continue;
                    MidTemp1xImg tmp1x;
                    if (!msaa_ctx.extract_msaa_aspect(plan.meta.handle, mw, mh, L, S, plan.meta.fmt,
                                                      plan.finfo.aspects[a], lay_vec, basp_vec,
                                                      tmp1x, run_aux_cb, err_out)) {
                        return false;
                    }
                    uint64_t slice_bytes = 0ull;
                    if (!snap_calc_subres_bytes(mw, mh, 1u, plan.finfo.block_w[a], plan.finfo.block_h[a],
                                                plan.finfo.block_bytes[a], slice_bytes)) {
                        if (err_out) *err_out = "overflow computing MSAA slice byte size";
                        return false;
                    }
                    MidStagingBuf msaa_big_stg;
                    MidStagingBuf* use_msaa_stg = &stg;
                    if (slice_bytes > stg.cap) {
                        if (!msaa_big_stg.init(&d, slice_bytes, /*want_bda=*/false, err_out)) return false;
                        use_msaa_stg = &msaa_big_stg;
                    }
                    const VkImageAspectFlags copy_asp = (plan.finfo.aspects[a] == VK_IMAGE_ASPECT_STENCIL_BIT)
                        ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT) : plan.finfo.aspects[a];
                    struct MsaaSliceJob { uint32_t sl; uint64_t stg_off; };
                    std::vector<MsaaSliceJob> sjobs;
                    uint64_t scursor = 0ull;
                    auto flush_msaa_slices = [&]() -> bool {
                        if (sjobs.empty()) return true;
                        if (!run_aux_cb([&](VkCommandBuffer cb) {
                            for (const auto& sj : sjobs) {
                                VkBufferImageCopy reg{};
                                reg.bufferOffset = sj.stg_off;
                                reg.imageSubresource = {copy_asp, 0u, sj.sl, 1u};
                                reg.imageExtent = {mw, mh, 1u};
                                d.CmdCopyImageToBuffer(cb, tmp1x.im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, use_msaa_stg->buf, 1u, &reg);
                            }
                            VkMemoryBarrier hmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
                            d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                                 0, 1u, &hmb, 0, nullptr, 0, nullptr);
                        })) {
                            if (err_out) *err_out = "GPU readback failed for MSAA 1x staging slices";
                            return false;
                        }
                        use_msaa_stg->invalidate();
                        constexpr size_t kMaxPacked = 32u * 1024u * 1024u;
                        std::vector<uint8_t> bpref, bdata;
                        uint32_t bcnt = 0u;
                        auto emit_p = [&]() -> bool {
                            if (bcnt == 0u) return true;
                            std::memcpy(bpref.data(), &bcnt, 4u);
                            const bool ok = writer.write_section(kSnapSecImgBatch, bpref.data(), bpref.size(),
                                                                 bdata.empty() ? nullptr : bdata.data(), bdata.size(),
                                                                 false, err_out);
                            bpref.clear(); bdata.clear(); bcnt = 0u;
                            return ok;
                        };
                        for (const auto& sj : sjobs) {
                            const uint8_t* ptr = use_msaa_stg->ptr + sj.stg_off;
                            const bool is_z = snap_is_all_zero(ptr, static_cast<size_t>(slice_bytes));
                            if (is_z) img_zero_bytes += slice_bytes;
                            img_total_bytes += slice_bytes;
                            img_subres_written++;
                            if (bcnt > 0u && !is_z && bdata.size() + static_cast<size_t>(slice_bytes) > kMaxPacked) {
                                if (!emit_p()) return false;
                            }
                            if (bcnt == 0u) { bpref.clear(); put_u32(bpref, 0u); }
                            put_u64(bpref, plan.img_id);
                            put_u32(bpref, static_cast<uint32_t>(plan.finfo.aspects[a]));
                            put_u32(bpref, 0u);
                            put_u32(bpref, sj.sl);
                            put_u32(bpref, mw);
                            put_u32(bpref, 0u); put_u32(bpref, mh);
                            put_u32(bpref, 0u); put_u32(bpref, 1u);
                            put_u32(bpref, static_cast<uint32_t>(plan.meta.fmt));
                            put_u64(bpref, slice_bytes);
                            put_u8(bpref, is_z ? 1u : 0u);
                            if (!is_z) {
                                const size_t old_sz = bdata.size();
                                bdata.resize(old_sz + static_cast<size_t>(slice_bytes));
                                std::memcpy(bdata.data() + old_sz, ptr, static_cast<size_t>(slice_bytes));
                            }
                            bcnt++;
                        }
                        if (!emit_p()) return false;
                        sjobs.clear();
                        scursor = 0ull;
                        return true;
                    };
                    for (uint32_t l = 0u; l < L; ++l) {
                        if (lay_vec[l] == VK_IMAGE_LAYOUT_UNDEFINED) continue;
                        for (uint32_t si = 0u; si < S; ++si) {
                            uint64_t off = (scursor + 15ull) & ~15ull;
                            if (off + slice_bytes > use_msaa_stg->cap) {
                                if (!flush_msaa_slices()) return false;
                                off = 0ull;
                            }
                            sjobs.push_back({l * S + si, off});
                            scursor = off + slice_bytes;
                        }
                    }
                    if (!flush_msaa_slices()) return false;
                }
                continue;
            }
            const uint32_t eff_mips = std::max(1u, plan.meta.mips);
            for (uint32_t m = 0u; m < eff_mips; ++m) {
                const uint32_t mw = std::max(1u, plan.meta.w >> m);
                const uint32_t mh = std::max(1u, plan.meta.h >> m);
                const uint32_t md = (plan.meta.image_type == VK_IMAGE_TYPE_3D) ? std::max(1u, plan.meta.d >> m) : 1u;

                for (uint32_t l = 0u; l < plan.eff_layers; ++l) {
                    const VkImageLayout lay0 = layout_tracker_.get_subres_aspect(plan.meta.handle, 0u, m, l, VK_IMAGE_LAYOUT_UNDEFINED);
                    const VkImageLayout lay1 = (plan.finfo.aspect_count == 2u)
                        ? layout_tracker_.get_subres_aspect(plan.meta.handle, 1u, m, l, VK_IMAGE_LAYOUT_UNDEFINED)
                        : VK_IMAGE_LAYOUT_UNDEFINED;
                    const bool combine_ds_bar = (plan.finfo.aspect_count == 2u && lay0 == lay1 && lay0 != VK_IMAGE_LAYOUT_UNDEFINED);

                    for (uint32_t a = 0u; a < plan.finfo.aspect_count; ++a) {
                        const VkImageLayout lay = (a == 0u) ? lay0 : lay1;
                        if (lay == VK_IMAGE_LAYOUT_UNDEFINED) continue;
                        const uint32_t bw = plan.finfo.block_w[a];
                        const uint32_t bh = plan.finfo.block_h[a];
                        const uint32_t bb = plan.finfo.block_bytes[a];
                        const VkImageAspectFlags bar_asp = combine_ds_bar
                            ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                            : plan.finfo.aspects[a];

                        uint64_t full_bytes = 0ull;
                        if (!snap_calc_subres_bytes(mw, mh, md, bw, bh, bb, full_bytes)) {
                            if (err_out) *err_out = "overflow computing subresource byte size";
                            return false;
                        }
                        const uint64_t cur_cap = stgs[cur_img_slot].cap;
                        if (full_bytes <= cur_cap) {
                            const uint64_t aligned_off = (batch_off + 15ull) & ~15ull;
                            if (aligned_off + full_bytes > cur_cap) {
                                if (!flush_img_batch()) return false;
                            }
                            const uint64_t off = (batch_off + 15ull) & ~15ull;
                            if (off + full_bytes > stgs[cur_img_slot].cap) {
                                // Alternate slot may be smaller after fallback; drain & use slot 0
                                if (!flush_img_batch(/*force_drain=*/true)) return false;
                                cur_img_slot = 0;
                            }
                            const uint64_t off2 = (batch_off + 15ull) & ~15ull;
                            batch.push_back({plan.img_id, plan.meta.handle, plan.meta.fmt, plan.finfo.aspects[a], bar_asp,
                                             lay, m, l, mw, mh, md, 0u, mh, 0u, md, off2, full_bytes});
                            batch_off = off2 + full_bytes;
                        } else {
                            if (!flush_img_batch()) return false;
                            uint64_t row_blk_bytes = 0ull;
                            if (!snap_calc_subres_bytes(mw, bh, 1u, bw, bh, bb, row_blk_bytes) || row_blk_bytes == 0ull) {
                                if (err_out) *err_out = "invalid row block size for oversized image";
                                return false;
                            }
                            for (uint32_t z = 0u; z < md; ++z) {
                                const uint64_t slice_cap = stgs[cur_img_slot].cap;
                                uint32_t rows_per_chunk = static_cast<uint32_t>(std::max<uint64_t>(1ull, slice_cap / row_blk_bytes)) * bh;
                                rows_per_chunk = std::max<uint32_t>(bh, rows_per_chunk);
                                for (uint32_t y = 0u; y < mh; y += rows_per_chunk) {
                                    const uint32_t yc = std::min<uint32_t>(rows_per_chunk, mh - y);
                                    uint64_t sl_bytes = 0ull;
                                    if (!snap_calc_subres_bytes(mw, yc, 1u, bw, bh, bb, sl_bytes) || sl_bytes > stgs[cur_img_slot].cap) {
                                        if (err_out) *err_out = "single image row exceeds staging buffer capacity";
                                        return false;
                                    }
                                    batch.push_back({plan.img_id, plan.meta.handle, plan.meta.fmt, plan.finfo.aspects[a], bar_asp,
                                                     lay, m, l, mw, mh, md, y, yc, z, 1u, 0ull, sl_bytes});
                                    batch_off = sl_bytes;
                                    if (!flush_img_batch()) return false;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!flush_img_batch(/*force_drain=*/true)) return false;
    }

    // 12. Write SEC_AS_BLOB ("ASBL") for live built Ray-Tracing Acceleration Structures
    //     Uses batched query pools (<=4096/CB), reusable 2x32 MiB BDA staging buffers (0 per-AS allocs),
    //     256-byte-aligned double-buffered batched serialization (<=512 AS/CB), and strict 56B Vulkan
    //     §36.7 header + vkGetDeviceAccelerationStructureCompatibilityKHR validation.
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    if (!live_built_as.empty()) {
        // Free non-BDA memory/image staging buffers before allocating BDA AS staging to keep peak RAM flat.
        stgs[0].destroy();
        stgs[1].destroy();

        const uint32_t qp_cap = static_cast<uint32_t>(std::min<size_t>(live_built_as.size(), kSnapAsMaxQueryBatch));
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
                                  VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR, qp_cap, 0u};
        VkQueryPool as_qp = VK_NULL_HANDLE;
        if (d.CreateQueryPool(d.device, &qci, nullptr, &as_qp) != VK_SUCCESS || !as_qp) {
            if (err_out) *err_out = "failed creating query pool for AS serialization size";
            return false;
        }
        struct QpGuard { const MidSnapDeviceCtx* d; VkQueryPool qp; ~QpGuard() { if (qp && d->DestroyQueryPool) d->DestroyQueryPool(d->device, qp, nullptr); } } qp_guard{&d, as_qp};

        struct AsSerWork {
            uint64_t asid = 0ull;
            VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
            VkDeviceSize as_size = 0ull;
            uint32_t as_type = kSnapAsTypeGeneric;
            uint64_t ser_sz = 0ull;
            uint64_t stg_off = 0ull;
        };

        // 12a. Batched SERIALIZATION_SIZE_KHR query (<=4096 AS per CB)
        std::vector<AsSerWork> valid_as_work;
        valid_as_work.reserve(live_built_as.size());
        std::vector<VkAccelerationStructureKHR> q_handles;
        std::vector<uint64_t> q_asids;
        std::vector<uint64_t> q_sizes;
        q_handles.reserve(qp_cap);
        q_asids.reserve(qp_cap);
        q_sizes.reserve(qp_cap);

        uint64_t logged_skips = 0ull;
        for (size_t base = 0u; base < live_built_as.size(); base += qp_cap) {
            q_handles.clear();
            q_asids.clear();
            const size_t end = std::min(live_built_as.size(), base + qp_cap);
            for (size_t idx = base; idx < end; ++idx) {
                const uint64_t asid = live_built_as[idx];
                const auto& as_meta = asses_[asid];
                if (!as_meta.built || as_meta.handle == VK_NULL_HANDLE) {
                    ++skipped_as_cnt;
                    continue;
                }
                q_handles.push_back(as_meta.handle);
                q_asids.push_back(asid);
            }
            const uint32_t qn = static_cast<uint32_t>(q_handles.size());
            if (qn == 0u) continue;

            if (!run_aux_cb([&](VkCommandBuffer cb) {
                d.CmdResetQueryPool(cb, as_qp, 0u, qn);
                d.CmdWriteAccelerationStructuresPropertiesKHR(
                    cb, qn, q_handles.data(),
                    VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR, as_qp, 0u);
            })) {
                if (err_out) *err_out = "failed batched query of AS serialization sizes (count=" + std::to_string(qn) + ")";
                return false;
            }
            q_sizes.assign(qn, 0ull);
            if (d.GetQueryPoolResults(d.device, as_qp, 0u, qn, qn * sizeof(uint64_t), q_sizes.data(), sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
                if (err_out) *err_out = "failed reading batched AS serialization sizes (count=" + std::to_string(qn) + ")";
                return false;
            }
            for (uint32_t qi = 0u; qi < qn; ++qi) {
                const uint64_t asid = q_asids[qi];
                const auto& as_meta = asses_[asid];
                const uint64_t ser_sz = q_sizes[qi];
                if (!mid_snap_as_serialization_size_valid(as_meta.built, as_meta.size, ser_sz)) {
                    if (logged_skips < 16ull) {
                        fprintf(stderr, "[MidSnap] skipping aliased/corrupt AS id=0x%llx ser_size=%llu as_size=%llu\n",
                                (unsigned long long)asid, (unsigned long long)ser_sz, (unsigned long long)as_meta.size);
                    }
                    ++logged_skips;
                    ++skipped_as_cnt;
                    continue;
                }
                valid_as_work.push_back({asid, as_meta.handle, as_meta.size, as_meta.as_type, ser_sz, 0ull});
            }
        }

        // 12b. Reusable 2x32 MiB BDA staging buffers + double-buffered batched serialization
        if (!valid_as_work.empty()) {
            MidStagingBuf as_stgs[2];
            if (!as_stgs[0].init_with_fallback(&d, kMidSnapStagingBytes, kMidSnapStagingMin, /*want_bda=*/true, err_out)) {
                return false;
            }
            if (as_stgs[0].bda == 0ull) {
                if (err_out) *err_out = "failed obtaining BDA for AS serialization staging buffer";
                return false;
            }
            int num_as_stgs = 1;
            {
                std::string stg2_err;
                if (as_stgs[1].init_with_fallback(&d, as_stgs[0].cap, kMidSnapStagingMin, /*want_bda=*/true, &stg2_err) &&
                    as_stgs[1].bda != 0ull) {
                    num_as_stgs = 2;
                } else {
                    as_stgs[1].destroy();
                }
            }
            const uint64_t as_stg_cap = (num_as_stgs == 2)
                ? std::min<uint64_t>(as_stgs[0].cap, as_stgs[1].cap)
                : as_stgs[0].cap;

            auto validate_and_write_as = [&](const AsSerWork& w, const uint8_t* ptr) -> bool {
                SnapAsSerializedHeader sh{};
                const SnapAsBlobRejectReason rr = smrast::replay::snap_validate_as_serialized_blob(
                    ptr, w.ser_sz, w.as_size, w.as_type,
                    d.has_driver_uuid ? d.driver_uuid : nullptr, &sh);
                if (rr != SnapAsBlobRejectReason::Ok) {
                    if (logged_skips < 16ull) {
                        fprintf(stderr, "[MidSnap] skipping invalid serialized AS id=0x%llx reason=%s ser_size=%llu as_size=%llu\n",
                                (unsigned long long)w.asid, smrast::replay::snap_as_blob_reject_str(rr),
                                (unsigned long long)w.ser_sz, (unsigned long long)w.as_size);
                    }
                    ++logged_skips;
                    ++skipped_as_cnt;
                    return true;
                }
                if (d.GetDeviceAccelerationStructureCompatibilityKHR) {
                    VkAccelerationStructureVersionInfoKHR vi{
                        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_VERSION_INFO_KHR, nullptr, ptr};
                    VkAccelerationStructureCompatibilityKHR compat = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
                    d.GetDeviceAccelerationStructureCompatibilityKHR(d.device, &vi, &compat);
                    if (compat != VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR) {
                        if (logged_skips < 16ull) {
                            fprintf(stderr, "[MidSnap] skipping incompatible serialized AS id=0x%llx compat=%d ser_size=%llu\n",
                                    (unsigned long long)w.asid, (int)compat, (unsigned long long)w.ser_sz);
                        }
                        ++logged_skips;
                        ++skipped_as_cnt;
                        return true;
                    }
                }
                std::vector<uint8_t> pref;
                put_u64(pref, w.asid);
                put_u64(pref, w.ser_sz);
                if (!writer.write_section(kSnapSecAsBlob, pref.data(), pref.size(),
                                          ptr, static_cast<size_t>(w.ser_sz), false, err_out)) {
                    return false;
                }
                ++saved_as_cnt;
                return true;
            };

            std::vector<AsSerWork> slot_batches[2];
            bool slot_inflight[2] = {false, false};
            int cur_slot = 0;

            auto drain_as_slot = [&](int slot) -> bool {
                if (!slot_inflight[slot]) return true;
                if (!wait_aux_cb(slot)) {
                    if (err_out) *err_out = "CmdCopyAccelerationStructureToMemoryKHR batch wait failed";
                    return false;
                }
                slot_inflight[slot] = false;
                as_stgs[slot].invalidate();
                for (const auto& item : slot_batches[slot]) {
                    if (!validate_and_write_as(item, as_stgs[slot].ptr + item.stg_off)) return false;
                }
                slot_batches[slot].clear();
                return true;
            };

            auto submit_as_batch = [&](int slot) -> bool {
                if (slot_batches[slot].empty()) return true;
                const uint64_t base_bda = as_stgs[slot].bda;
                if (!submit_aux_cb(slot, [&](VkCommandBuffer cb) {
                    for (const auto& item : slot_batches[slot]) {
                        VkCopyAccelerationStructureToMemoryInfoKHR ci{
                            VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR, nullptr,
                            item.handle, VkDeviceOrHostAddressKHR{base_bda + item.stg_off},
                            VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR};
                        d.CmdCopyAccelerationStructureToMemoryKHR(cb, &ci);
                    }
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                       VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                                       VK_ACCESS_HOST_READ_BIT};
                    d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1u, &mb, 0, nullptr, 0, nullptr);
                })) {
                    if (err_out) *err_out = "CmdCopyAccelerationStructureToMemoryKHR batch submit failed";
                    return false;
                }
                slot_inflight[slot] = true;
                return true;
            };

            size_t wi = 0u;
            while (wi < valid_as_work.size()) {
                if (valid_as_work[wi].ser_sz > as_stg_cap) {
                    // Preserve strict BLAS->TLAS file ordering: drain any in-flight slot before big AS.
                    const int other = (num_as_stgs == 2) ? (1 - cur_slot) : 0;
                    if (!drain_as_slot(other)) return false;
                    if (!drain_as_slot(cur_slot)) return false;

                    const AsSerWork& w = valid_as_work[wi++];
                    MidStagingBuf big_as_buf;
                    if (!big_as_buf.init(&d, w.ser_sz, /*want_bda=*/true, err_out)) return false;
                    if (big_as_buf.bda == 0ull) {
                        if (err_out) *err_out = "failed obtaining BDA for oversized AS serialization buffer";
                        return false;
                    }
                    if (!run_aux_cb([&](VkCommandBuffer cb) {
                        VkCopyAccelerationStructureToMemoryInfoKHR ci{
                            VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR, nullptr,
                            w.handle, VkDeviceOrHostAddressKHR{big_as_buf.bda},
                            VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR};
                        d.CmdCopyAccelerationStructureToMemoryKHR(cb, &ci);
                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                                           VK_ACCESS_HOST_READ_BIT};
                        d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1u, &mb, 0, nullptr, 0, nullptr);
                    })) {
                        if (err_out) *err_out = "CmdCopyAccelerationStructureToMemoryKHR failed for as_id=" + std::to_string(w.asid);
                        return false;
                    }
                    big_as_buf.invalidate();
                    if (!validate_and_write_as(w, big_as_buf.ptr)) return false;
                    continue;
                }

                // Pack up to kSnapAsMaxCopyBatch ASes at 256-byte aligned offsets into cur_slot
                if (!drain_as_slot(cur_slot)) return false;
                slot_batches[cur_slot].clear();
                uint64_t cursor = 0ull;
                while (wi < valid_as_work.size() && slot_batches[cur_slot].size() < kSnapAsMaxCopyBatch) {
                    const uint64_t aligned = (cursor + 255ull) & ~255ull;
                    if (aligned + valid_as_work[wi].ser_sz > as_stg_cap) break;
                    AsSerWork item = valid_as_work[wi++];
                    item.stg_off = aligned;
                    cursor = aligned + item.ser_sz;
                    slot_batches[cur_slot].push_back(item);
                }
                if (!submit_as_batch(cur_slot)) return false;
                if (num_as_stgs == 2) {
                    const int prev_slot = 1 - cur_slot;
                    if (!drain_as_slot(prev_slot)) return false;
                    cur_slot = prev_slot;
                } else {
                    if (!drain_as_slot(cur_slot)) return false;
                }
            }

            // Drain final in-flight slot in order
            if (num_as_stgs == 2) {
                if (!drain_as_slot(1 - cur_slot)) return false;
            }
            if (!drain_as_slot(cur_slot)) return false;
        }

        if (dedup_dropped_as > 0ull || skipped_as_cnt > 0ull) {
            fprintf(stderr, "[MidSnap] Section 12 AS export: saved=%llu dedup_dropped=%llu invalid_skipped=%llu (total_asses=%zu)\n",
                    (unsigned long long)saved_as_cnt, (unsigned long long)dedup_dropped_as,
                    (unsigned long long)skipped_as_cnt, asses_.size());
        }
    }
#endif

    // 13. Write SEC_QUERY_STATE ("QURY")
    uint64_t saved_qpool_slots = 0ull;
    {
        struct SavedPool {
            uint64_t qid = 0ull;
            uint32_t qtype = 0u, pstats = 0u, vals_per_slot = 0u;
            std::vector<uint32_t> slot_indices;
            std::vector<uint64_t> values;
        };
        std::vector<uint64_t> sorted_qids;
        for (const auto& kv : qpools_) {
            if (kv.second.handle != VK_NULL_HANDLE && kv.second.has_any_dirty) sorted_qids.push_back(kv.first);
        }
        std::sort(sorted_qids.begin(), sorted_qids.end());

        std::vector<SavedPool> saved_pools;
        for (uint64_t qid : sorted_qids) {
            const auto& meta = qpools_[qid];
            if (meta.count == 0u) continue;
            auto is_dirty = [&](uint32_t q) -> bool {
                return (meta.dirty_bits[q >> 3u] & (1u << (q & 7u))) != 0u;
            };
            std::vector<std::pair<uint32_t, uint32_t>> runs;
            uint32_t q = 0u;
            while (q < meta.count) {
                if (is_dirty(q)) {
                    const uint32_t r0 = q++;
                    while (q < meta.count && is_dirty(q)) q++;
                    runs.push_back({r0, q - r0});
                } else {
                    q++;
                }
            }
            if (runs.empty()) continue;

            uint32_t vps = 0u;
            if (!snap_vk_query_values_per_slot(meta.type, meta.pstats, vps)) {
                if (err_out) *err_out = "fail-closed: unsupported VkQueryType=" + std::to_string((uint32_t)meta.type) +
                                        " on live dirty query pool qid=" + std::to_string(qid);
                return false;
            }
            if (!d.GetQueryPoolResults) {
                if (err_out) *err_out = "fail-closed: vkGetQueryPoolResults unavailable for live dirty query pool";
                return false;
            }
            SavedPool sp;
            sp.qid = qid;
            sp.qtype = static_cast<uint32_t>(meta.type);
            sp.pstats = static_cast<uint32_t>(meta.pstats);
            sp.vals_per_slot = vps;
            const uint32_t stride_u64 = vps + 1u;
            const VkDeviceSize stride_bytes = static_cast<VkDeviceSize>(stride_u64) * 8ull;
            std::vector<uint64_t> tmp;

            for (const auto& r : runs) {
                tmp.assign(static_cast<size_t>(r.second) * stride_u64, 0ull);
                const VkResult qr = d.GetQueryPoolResults(
                    d.device, meta.handle, r.first, r.second,
                    tmp.size() * sizeof(uint64_t), tmp.data(), stride_bytes,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
                if (qr != VK_SUCCESS && qr != VK_NOT_READY) {
                    if (err_out) *err_out = "vkGetQueryPoolResults failed (rc=" + std::to_string((int)qr) +
                                            ") during mid-session snapshot export for qid=" + std::to_string(qid);
                    return false;
                }
                for (uint32_t k = 0u; k < r.second; ++k) {
                    const uint64_t* row = tmp.data() + static_cast<size_t>(k) * stride_u64;
                    if (row[vps] != 0ull) {
                        sp.slot_indices.push_back(r.first + k);
                        for (uint32_t v = 0u; v < vps; ++v) sp.values.push_back(row[v]);
                        saved_qpool_slots++;
                    }
                }
            }
            if (!sp.slot_indices.empty()) saved_pools.push_back(std::move(sp));
        }

        if (!saved_pools.empty()) {
            std::vector<uint8_t> qbuf;
            put_u32(qbuf, static_cast<uint32_t>(saved_pools.size()));
            for (const auto& sp : saved_pools) {
                put_u64(qbuf, sp.qid);
                put_u32(qbuf, sp.qtype);
                put_u32(qbuf, sp.pstats);
                put_u32(qbuf, sp.vals_per_slot);
                put_u32(qbuf, static_cast<uint32_t>(sp.slot_indices.size()));
                for (size_t si = 0u; si < sp.slot_indices.size(); ++si) {
                    put_u32(qbuf, sp.slot_indices[si]);
                    for (uint32_t v = 0u; v < sp.vals_per_slot; ++v) {
                        put_u64(qbuf, sp.values[si * sp.vals_per_slot + v]);
                    }
                }
            }
            if (!writer.write_section(kSnapSecQueryState, nullptr, 0u, qbuf.data(), qbuf.size(), false, err_out)) {
                return false;
            }
        }
    }

    stgs[0].destroy();
    stgs[1].destroy();
    std::string sha_hex;
    if (!writer.finish(sha_hex, err_out)) return false;

    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[SmCallLog-MidSnap] SAVED %s (wall=%.1fms, raw=%.1fMB -> disk=%.1fMB [%.2fx], "
            "nodes=%llu, mem=%.1fMB[zero=%.1fMB,%llu chunks], img=%.1fMB[zero=%.1fMB,%llu subres], "
            "ds_slots=%llu[pruned=%llu], as=%zu, qslots=%llu, sha256=%.16s)\n",
            snap_path.c_str(), wall_ms,
            (double)writer.total_raw_bytes() / (1024.0 * 1024.0),
            (double)writer.total_disk_bytes() / (1024.0 * 1024.0),
            writer.total_disk_bytes() ? ((double)writer.total_raw_bytes() / (double)writer.total_disk_bytes()) : 1.0,
            (unsigned long long)retained_nodes,
            (double)mem_total_bytes / (1024.0 * 1024.0), (double)mem_zero_bytes / (1024.0 * 1024.0), (unsigned long long)mem_chunks_written,
            (double)img_total_bytes / (1024.0 * 1024.0), (double)img_zero_bytes / (1024.0 * 1024.0), (unsigned long long)img_subres_written,
            (unsigned long long)live_ds_slots, (unsigned long long)pruned_ds_slots,
            (size_t)saved_as_cnt, (unsigned long long)saved_qpool_slots, sha_hex.c_str());
    return true;
}

// =============================================================================
// Singleton & Hook Bridge into CallLogState (g_cl.mid_snap_hook)
// =============================================================================

MidSessionTracker& mid_session_tracker() {
    static MidSessionTracker s_tracker;
    return s_tracker;
}

namespace {

void hook_obj_create(uint8_t snap_kind, uint64_t obj_id, uint8_t op,
                     const uint8_t* payload, size_t len,
                     const uint8_t* dep_kinds, const uint64_t* dep_ids, size_t dep_cnt) {
    mid_session_tracker().on_obj_create(static_cast<SnapObjKind>(snap_kind), obj_id, op,
                                        payload, len, dep_kinds, dep_ids, dep_cnt);
}

void hook_obj_attach(uint8_t snap_kind, uint64_t obj_id, uint8_t op,
                     const uint8_t* payload, size_t len,
                     const uint8_t* dep_kinds, const uint64_t* dep_ids, size_t dep_cnt) {
    mid_session_tracker().on_obj_attach(static_cast<SnapObjKind>(snap_kind), obj_id, op,
                                        payload, len, dep_kinds, dep_ids, dep_cnt);
}

void hook_obj_destroy(uint8_t snap_kind, uint64_t obj_id, uint8_t destroy_op,
                      const uint8_t* destroy_payload, size_t destroy_len) {
    mid_session_tracker().on_obj_destroy(static_cast<SnapObjKind>(snap_kind), obj_id,
                                         destroy_op, destroy_payload, destroy_len);
}

void hook_ds_clear(uint64_t ds_id) {
    mid_session_tracker().on_ds_clear(ds_id);
}

void hook_ds_write(uint64_t ds_id, uint32_t binding, uint32_t elem,
                   uint8_t slot_kind, uint32_t desc_type,
                   uint64_t id0, uint64_t id1, uint64_t id2) {
    mid_session_tracker().on_ds_write(ds_id, binding, elem, SnapDsSlot{slot_kind, desc_type, id0, id1, id2});
}

void hook_ds_copy(uint64_t src_ds, uint32_t sb, uint32_t sae,
                  uint64_t dst_ds, uint32_t db, uint32_t dae, uint32_t count) {
    mid_session_tracker().on_ds_copy(src_ds, sb, sae, dst_ds, db, dae, count);
}

void hook_sparse_bind(uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
    mid_session_tracker().on_sparse_bind(bind_info_cnt, infos);
}

void hook_spv_cache(uint64_t h0, uint64_t h1, const void* code, size_t code_bytes) {
    mid_session_tracker().cache_spv_blob(h0, h1, code, code_bytes);
}

bool hook_take_snapshot(const std::string& snap_path, std::string* err_out) {
    // Called from sm_calllog_on_present while g_cl.mtx is held and async workers are drained!
    auto shadow_sync = [](VkDeviceMemory mem, uint64_t total_sz, uint64_t off, const uint8_t* data, uint64_t len) {
        if (!mem || !data || len == 0ull) return;
        auto& sh = g_cl.shadows[mem];
        if (!sh.initialized || sh.data.size() < static_cast<size_t>(total_sz)) {
            sh.data.resize(static_cast<size_t>(total_sz), 0u);
            sh.initialized = true;
        }
        if (off + len <= sh.data.size()) {
            std::memcpy(sh.data.data() + off, data, static_cast<size_t>(len));
        }
    };
    auto mapped_lookup = [](VkDeviceMemory mem) -> MidSnapMappedView {
        MidSnapMappedView mv{};
        auto it = g_cl.mapped.find(mem);
        if (it != g_cl.mapped.end()) {
            const auto& r = it->second;
            mv.is_mapped = true;
            const bool use_cached_host = (r.track_mode == SlabTrackMode::UFFD_WP &&
                                          !r.uffd_may_gpu_write && r.host_ptr != nullptr);
            mv.ptr = use_cached_host ? r.host_ptr : (r.real_ptr ? r.real_ptr : r.host_ptr);
            mv.offset = r.offset;
            mv.size = r.size;
        }
        return mv;
    };
    auto spv_flush = [](uint64_t h0, uint64_t h1, const uint8_t* data, size_t len) {
        (void)store_pool_blob_prehashed(data, len, "spv", Hash128{h0, h1});
    };
    return mid_session_tracker().export_snapshot(snap_path, shadow_sync, mapped_lookup, spv_flush, err_out);
}

static void hook_ds_update_batch(uint32_t write_cnt, const VkWriteDescriptorSet* writes,
                                 uint32_t copy_cnt, const VkCopyDescriptorSet* copies) {
    mid_session_tracker().on_ds_update_batch(write_cnt, writes, copy_cnt, copies);
}

} // namespace

void install_mid_session_hooks() {
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.mid_snap_hook.on_obj_create      = hook_obj_create;
    g_cl.mid_snap_hook.on_obj_attach      = hook_obj_attach;
    g_cl.mid_snap_hook.on_obj_destroy     = hook_obj_destroy;
    g_cl.mid_snap_hook.on_ds_clear        = hook_ds_clear;
    g_cl.mid_snap_hook.on_ds_write        = hook_ds_write;
    g_cl.mid_snap_hook.on_ds_copy         = hook_ds_copy;
    g_cl.mid_snap_hook.on_ds_update_batch = hook_ds_update_batch;
    g_cl.mid_snap_hook.on_sparse_bind     = hook_sparse_bind;
    g_cl.mid_snap_hook.on_spv_cache       = hook_spv_cache;
    g_cl.mid_snap_hook.on_take_snapshot   = hook_take_snapshot;
}

} // namespace smrast::capture
