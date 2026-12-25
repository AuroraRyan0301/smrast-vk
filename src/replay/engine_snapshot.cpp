// Bit-Exact GPU & Vulkan-Object Init-Prefix Snapshot Export & Restore ("SMSN01")
#include "smrast/replay/replay_engine.h"
#include "smrast_snap_msaa_spv.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>

namespace smrast::replay {

namespace {

constexpr uint64_t kSnapStagingBytes = 64ull * 1024ull * 1024ull;
constexpr uint64_t kSnapMemChunkBytes = 32ull * 1024ull * 1024ull;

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

struct PodRd {
    const uint8_t* p = nullptr;
    size_t n = 0u;
    size_t off = 0u;
    bool u8(uint8_t& v) { if (off + 1u > n) return false; v = p[off++]; return true; }
    bool u32(uint32_t& v) { if (off + 4u > n) return false; std::memcpy(&v, p + off, 4u); off += 4u; return true; }
    bool u64(uint64_t& v) { if (off + 8u > n) return false; std::memcpy(&v, p + off, 8u); off += 8u; return true; }
    template <typename T>
    bool pod(T& v) {
        if (off + sizeof(T) > n) return false;
        std::memcpy(&v, p + off, sizeof(T));
        off += sizeof(T);
        return true;
    }
};

struct TempStagingBuf {
    VkReplayEngine* eng = nullptr;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t* ptr = nullptr;
    VkDeviceSize cap = 0ull;
    VkDeviceAddress bda = 0ull;
    bool coherent = true;

    ~TempStagingBuf() { destroy(); }

    void destroy() {
        if (!eng) return;
        if (ptr && mem && eng->UnmapMemory) eng->UnmapMemory(eng->dev, mem);
        if (buf && eng->DestroyBuffer) eng->DestroyBuffer(eng->dev, buf, nullptr);
        if (mem && eng->FreeMemory) eng->FreeMemory(eng->dev, mem, nullptr);
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        ptr = nullptr;
        cap = 0ull;
        bda = 0ull;
        eng = nullptr;
    }

    bool init(VkReplayEngine* e, VkDeviceSize bytes, bool prefer_cached, bool want_bda, std::string* err_out) {
        destroy();
        eng = e;
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (want_bda && e->has_bda) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, usage,
                               VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (e->CreateBuffer(e->dev, &bci, nullptr, &buf) != VK_SUCCESS || !buf) {
            if (err_out) *err_out = "failed creating snapshot staging buffer";
            destroy();
            return false;
        }
        VkMemoryRequirements mr{};
        e->GetBufferMemoryRequirements(e->dev, buf, &mr);
        uint32_t mti = prefer_cached
            ? e->find_mem_type_readback(mr.memoryTypeBits)
            : e->find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mti >= e->mem_props.memoryTypeCount) {
            mti = e->find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        }
        if (mti >= e->mem_props.memoryTypeCount) {
            if (err_out) *err_out = "no suitable HOST_VISIBLE memory type for snapshot staging buffer";
            destroy();
            return false;
        }
        coherent = ((e->mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0u};
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 (want_bda && e->has_bda) ? &afi : nullptr, mr.size, mti};
        if (e->AllocateMemory(e->dev, &mai, nullptr, &mem) != VK_SUCCESS || !mem) {
            if (err_out) *err_out = "failed allocating snapshot staging memory";
            destroy();
            return false;
        }
        if (e->BindBufferMemory(e->dev, buf, mem, 0) != VK_SUCCESS) {
            if (err_out) *err_out = "failed binding snapshot staging memory";
            destroy();
            return false;
        }
        void* p = nullptr;
        if (e->MapMemory(e->dev, mem, 0, mr.size, 0, &p) != VK_SUCCESS || !p) {
            if (err_out) *err_out = "failed mapping snapshot staging memory";
            destroy();
            return false;
        }
        ptr = static_cast<uint8_t*>(p);
        cap = bytes;
        if (want_bda && e->has_bda && e->GetBufferDeviceAddress) {
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buf};
            bda = e->GetBufferDeviceAddress(e->dev, &ai);
        }
        return true;
    }

    void invalidate(VkDeviceSize off, VkDeviceSize sz) {
        if (coherent || !eng || !eng->InvalidateMappedMemoryRanges || !mem) return;
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mem, 0ull, VK_WHOLE_SIZE};
        (void)off; (void)sz;
        eng->InvalidateMappedMemoryRanges(eng->dev, 1u, &r);
    }

    void flush(VkDeviceSize off, VkDeviceSize sz) {
        if (coherent || !eng || !eng->FlushMappedMemoryRanges || !mem) return;
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mem, 0ull, VK_WHOLE_SIZE};
        (void)off; (void)sz;
        eng->FlushMappedMemoryRanges(eng->dev, 1u, &r);
    }
};

VkAccessFlags snap_access_for_layout(VkImageLayout lay, bool is_src) noexcept {
    switch (lay) {
        case VK_IMAGE_LAYOUT_UNDEFINED:
            return 0u;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
            return VK_ACCESS_TRANSFER_READ_BIT;
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            return VK_ACCESS_TRANSFER_WRITE_BIT;
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
            return is_src ? VK_ACCESS_MEMORY_READ_BIT : VK_ACCESS_MEMORY_READ_BIT;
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
    bool emit_barrier = true;
};


struct Temp1xImg {
    VkReplayEngine* eng = nullptr;
    VkImage im = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 0u, h = 0u, slices = 0u;

    void destroy() {
        if (!eng) return;
        if (im && eng->DestroyImage) eng->DestroyImage(eng->dev, im, nullptr);
        if (mem && eng->FreeMemory) eng->FreeMemory(eng->dev, mem, nullptr);
        im = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        eng = nullptr;
    }
    ~Temp1xImg() { destroy(); }
    Temp1xImg() = default;
    Temp1xImg(const Temp1xImg&) = delete;
    Temp1xImg& operator=(const Temp1xImg&) = delete;
    Temp1xImg(Temp1xImg&& o) noexcept
        : eng(o.eng), im(o.im), mem(o.mem), fmt(o.fmt), w(o.w), h(o.h), slices(o.slices) {
        o.eng = nullptr; o.im = VK_NULL_HANDLE; o.mem = VK_NULL_HANDLE;
    }
    Temp1xImg& operator=(Temp1xImg&& o) noexcept {
        if (this != &o) {
            destroy();
            eng = o.eng; im = o.im; mem = o.mem; fmt = o.fmt; w = o.w; h = o.h; slices = o.slices;
            o.eng = nullptr; o.im = VK_NULL_HANDLE; o.mem = VK_NULL_HANDLE;
        }
        return *this;
    }

    bool init(VkReplayEngine* e, uint32_t width, uint32_t height, uint32_t total_slices,
              VkFormat format, VkImageUsageFlags usage, std::string* err_out) {
        destroy();
        eng = e; fmt = format; w = width; h = height; slices = total_slices;
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = {width, height, 1u};
        ci.mipLevels = 1u;
        ci.arrayLayers = total_slices;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (!e->CreateImage || e->CreateImage(e->dev, &ci, nullptr, &im) != VK_SUCCESS || !im) {
            if (err_out) *err_out = "failed creating temporary 1x MSAA staging image";
            destroy();
            return false;
        }
        VkMemoryRequirements mr{};
        e->GetImageMemoryRequirements(e->dev, im, &mr);
        uint32_t mti = UINT32_MAX;
        for (uint32_t i = 0u; i < e->mem_props.memoryTypeCount; ++i) {
            if ((mr.memoryTypeBits & (1u << i)) &&
                (e->mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                mti = i; break;
            }
        }
        if (mti == UINT32_MAX) {
            for (uint32_t i = 0u; i < e->mem_props.memoryTypeCount; ++i) {
                if (mr.memoryTypeBits & (1u << i)) { mti = i; break; }
            }
        }
        if (mti == UINT32_MAX) {
            if (err_out) *err_out = "no suitable memory type for temporary 1x MSAA staging image";
            destroy();
            return false;
        }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
        if (e->AllocateMemory(e->dev, &mai, nullptr, &mem) != VK_SUCCESS || !mem ||
            e->BindImageMemory(e->dev, im, mem, 0ull) != VK_SUCCESS) {
            if (err_out) *err_out = "failed allocating/binding temporary 1x MSAA staging image";
            destroy();
            return false;
        }
        return true;
    }
};

struct MsaaTransferCtx {
    VkReplayEngine* eng = nullptr;
    bool initialized = false;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkShaderModule m_vert = VK_NULL_HANDLE;
    VkShaderModule m_e_cf = VK_NULL_HANDLE, m_e_cu = VK_NULL_HANDLE, m_e_ci = VK_NULL_HANDLE, m_e_dep = VK_NULL_HANDLE;
    VkShaderModule m_r_cf = VK_NULL_HANDLE, m_r_cu = VK_NULL_HANDLE, m_r_ci = VK_NULL_HANDLE, m_r_dep = VK_NULL_HANDLE, m_r_stn = VK_NULL_HANDLE;

    void destroy() {
        if (!eng) return;
        VkDevice d = eng->dev;
        auto dmod = [&](VkShaderModule& m) { if (m && eng->DestroyShaderModule) eng->DestroyShaderModule(d, m, nullptr); m = VK_NULL_HANDLE; };
        dmod(m_vert); dmod(m_e_cf); dmod(m_e_cu); dmod(m_e_ci); dmod(m_e_dep);
        dmod(m_r_cf); dmod(m_r_cu); dmod(m_r_ci); dmod(m_r_dep); dmod(m_r_stn);
        if (dpool && eng->DestroyDescriptorPool) eng->DestroyDescriptorPool(d, dpool, nullptr);
        if (pl && eng->DestroyPipelineLayout) eng->DestroyPipelineLayout(d, pl, nullptr);
        if (dsl && eng->DestroyDescriptorSetLayout) eng->DestroyDescriptorSetLayout(d, dsl, nullptr);
        if (sampler && eng->DestroySampler) eng->DestroySampler(d, sampler, nullptr);
        dpool = VK_NULL_HANDLE; ds = VK_NULL_HANDLE; pl = VK_NULL_HANDLE; dsl = VK_NULL_HANDLE; sampler = VK_NULL_HANDLE;
        initialized = false;
        eng = nullptr;
    }
    ~MsaaTransferCtx() { destroy(); }

    bool ensure_init(VkReplayEngine* e, std::string* err_out) {
        if (initialized) return true;
        eng = e;
        if (!e->CreateSampler || !e->CreateDescriptorSetLayout || !e->CreatePipelineLayout ||
            !e->CreateDescriptorPool || !e->AllocateDescriptorSets || !e->UpdateDescriptorSets ||
            !e->CreateShaderModule || !e->CreateRenderPass || !e->CreateFramebuffer ||
            !e->CreateGraphicsPipelines || !e->CreateImageView || !e->CmdBeginRenderPass ||
            !e->CmdEndRenderPass || !e->CmdBindPipeline || !e->CmdBindDescriptorSets ||
            !e->CmdPushConstants || !e->CmdSetViewport || !e->CmdSetScissor || !e->CmdDraw) {
            if (err_out) *err_out = "missing Vulkan graphics PFNs required for MSAA snapshot transfer";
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
        if (e->CreateSampler(e->dev, &sci, nullptr, &sampler) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA transfer sampler";
            destroy(); return false;
        }
        VkDescriptorSetLayoutBinding bnd{};
        bnd.binding = 0u;
        bnd.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bnd.descriptorCount = 1u;
        bnd.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &bnd};
        if (e->CreateDescriptorSetLayout(e->dev, &dslci, nullptr, &dsl) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA transfer DSL";
            destroy(); return false;
        }
        VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0u, 8u};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &dsl, 1u, &pcr};
        if (e->CreatePipelineLayout(e->dev, &plci, nullptr, &pl) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA transfer pipeline layout";
            destroy(); return false;
        }
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1u, 1u, &dps};
        if (e->CreateDescriptorPool(e->dev, &dpci, nullptr, &dpool) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA transfer descriptor pool";
            destroy(); return false;
        }
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1u, &dsl};
        if (e->AllocateDescriptorSets(e->dev, &dsai, &ds) != VK_SUCCESS) {
            if (err_out) *err_out = "failed allocating MSAA transfer descriptor set";
            destroy(); return false;
        }
        auto mk_mod = [&](const uint32_t* words, size_t nbytes, VkShaderModule& out) -> bool {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, nbytes, words};
            return e->CreateShaderModule(e->dev, &smci, nullptr, &out) == VK_SUCCESS && out != VK_NULL_HANDLE;
        };
        if (!mk_mod(kSnapFsTriVert, sizeof(kSnapFsTriVert), m_vert) ||
            !mk_mod(kSnapMsaaTo1xColorF, sizeof(kSnapMsaaTo1xColorF), m_e_cf) ||
            !mk_mod(kSnapMsaaTo1xColorU, sizeof(kSnapMsaaTo1xColorU), m_e_cu) ||
            !mk_mod(kSnapMsaaTo1xColorI, sizeof(kSnapMsaaTo1xColorI), m_e_ci) ||
            !mk_mod(kSnapMsaaTo1xDepth, sizeof(kSnapMsaaTo1xDepth), m_e_dep) ||
            !mk_mod(kSnap1xToMsaaColorF, sizeof(kSnap1xToMsaaColorF), m_r_cf) ||
            !mk_mod(kSnap1xToMsaaColorU, sizeof(kSnap1xToMsaaColorU), m_r_cu) ||
            !mk_mod(kSnap1xToMsaaColorI, sizeof(kSnap1xToMsaaColorI), m_r_ci) ||
            !mk_mod(kSnap1xToMsaaDepth, sizeof(kSnap1xToMsaaDepth), m_r_dep) ||
            !mk_mod(kSnap1xToMsaaStencil, sizeof(kSnap1xToMsaaStencil), m_r_stn)) {
            if (err_out) *err_out = "failed creating MSAA transfer shader modules";
            destroy(); return false;
        }
        initialized = true;
        return true;
    }

    VkPipeline make_fs_pipeline(VkRenderPass rp, VkShaderModule frag, VkSampleCountFlagBits samples,
                                bool is_depth, bool is_stencil) {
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
        ms.rasterizationSamples = samples;
        if (samples != VK_SAMPLE_COUNT_1_BIT) {
            ms.sampleShadingEnable = VK_TRUE;
            ms.minSampleShading = 1.0f;
        }
        VkPipelineDepthStencilStateCreateInfo ds_ci{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        if (is_depth) {
            ds_ci.depthTestEnable = VK_TRUE;
            ds_ci.depthWriteEnable = VK_TRUE;
            ds_ci.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        }
        if (is_stencil) {
            ds_ci.stencilTestEnable = VK_TRUE;
            VkStencilOpState sop{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xFFu, 0xFFu, 0xFFu};
            ds_ci.front = sop;
            ds_ci.back = sop;
        }
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        if (!is_depth && !is_stencil) {
            cb.attachmentCount = 1u;
            cb.pAttachments = &cba;
        }
        VkDynamicState dyn_list[4] = {
            VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE
        };
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0,
                                             is_stencil ? 4u : 2u, dyn_list};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2u;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds_ci;
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &dyn;
        gpci.layout = pl;
        gpci.renderPass = rp;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (eng->CreateGraphicsPipelines(eng->dev, VK_NULL_HANDLE, 1u, &gpci, nullptr, &pipe) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }
        return pipe;
    }

    template <typename RunCbFn>
    bool extract_msaa_aspect(VkImage msaa_im, uint32_t w, uint32_t h, uint32_t layers, uint32_t samples,
                             VkFormat orig_fmt, VkImageAspectFlags aspect,
                             const std::vector<VkImageLayout>& layer_layouts,
                             const std::vector<VkImageAspectFlags>& layer_bar_asps,
                             Temp1xImg& out_tmp, RunCbFn&& run_aux_cb, std::string* err_out) {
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
        if (!out_tmp.init(eng, w, h, total_slices, tmp_fmt, tmp_usage, err_out)) return false;

        VkImageView src_view = VK_NULL_HANDLE;
        std::vector<VkImageView> dst_views(total_slices, VK_NULL_HANDLE);
        std::vector<VkFramebuffer> fbs(total_slices, VK_NULL_HANDLE);
        VkRenderPass rp = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        struct Guard {
            VkReplayEngine* e;
            VkImageView& sv;
            std::vector<VkImageView>& dvs;
            std::vector<VkFramebuffer>& fbs;
            VkRenderPass& rp;
            VkPipeline& pipe;
            ~Guard() {
                if (pipe && e->DestroyPipeline) e->DestroyPipeline(e->dev, pipe, nullptr);
                for (auto fb : fbs) if (fb && e->DestroyFramebuffer) e->DestroyFramebuffer(e->dev, fb, nullptr);
                for (auto v : dvs) if (v && e->DestroyImageView) e->DestroyImageView(e->dev, v, nullptr);
                if (rp && e->DestroyRenderPass) e->DestroyRenderPass(e->dev, rp, nullptr);
                if (sv && e->DestroyImageView) e->DestroyImageView(e->dev, sv, nullptr);
            }
        } guard{eng, src_view, dst_views, fbs, rp, pipe};

        VkImageViewCreateInfo svci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        svci.image = msaa_im;
        svci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        svci.format = view_fmt;
        svci.subresourceRange = {aspect, 0u, 1u, 0u, layers};
        if (eng->CreateImageView(eng->dev, &svci, nullptr, &src_view) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA source view for extract";
            return false;
        }

        const VkImageLayout read_lay = is_ds_fmt ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                 : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkDescriptorImageInfo dii{sampler, src_view, read_lay};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0u, 0u, 1u,
                                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
        eng->UpdateDescriptorSets(eng->dev, 1u, &wds, 0u, nullptr);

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
        if (eng->CreateRenderPass(eng->dev, &rpci, nullptr, &rp) != VK_SUCCESS) {
            if (err_out) *err_out = "failed creating MSAA extract render pass";
            return false;
        }

        VkShaderModule frag = m_e_cf;
        if (is_depth) frag = m_e_dep;
        else if (is_stencil || mc == SnapMsaaClass::ColorUint) frag = m_e_cu;
        else if (mc == SnapMsaaClass::ColorSint) frag = m_e_ci;
        pipe = make_fs_pipeline(rp, frag, VK_SAMPLE_COUNT_1_BIT, is_depth, false);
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
            if (eng->CreateImageView(eng->dev, &dvci, nullptr, &dst_views[sl]) != VK_SUCCESS) {
                if (err_out) *err_out = "failed creating MSAA extract dst slice view";
                return false;
            }
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1u, &dst_views[sl], w, h, 1u};
            if (eng->CreateFramebuffer(eng->dev, &fbci, nullptr, &fbs[sl]) != VK_SUCCESS) {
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
                eng->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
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
                    eng->CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
                    eng->CmdSetViewport(cb, 0u, 1u, &vp);
                    eng->CmdSetScissor(cb, 0u, 1u, &sc);
                    eng->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    eng->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0u, 1u, &ds, 0u, nullptr);
                    int32_t pc[2] = {static_cast<int32_t>(l), static_cast<int32_t>(si)};
                    eng->CmdPushConstants(cb, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0u, 8u, pc);
                    eng->CmdDraw(cb, 3u, 1u, 0u, 0u);
                    eng->CmdEndRenderPass(cb);
                }
            }
            if (!post_bars.empty()) {
                eng->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                        0, 0, nullptr, 0, nullptr,
                                        static_cast<uint32_t>(post_bars.size()), post_bars.data());
            }
        })) {
            if (err_out) *err_out = "MSAA extract aux CB failed";
            return false;
        }
        return true;
    }

    template <typename RunCbFn>
    bool restore_msaa_image(VkImage msaa_im, uint32_t w, uint32_t h, uint32_t layers, uint32_t samples,
                            VkFormat orig_fmt,
                            const Temp1xImg* tmp_a0, const std::vector<bool>& act_a0,
                            const Temp1xImg* tmp_a1, const std::vector<bool>& act_a1,
                            RunCbFn&& run_aux_cb, std::string* err_out) {
        const SnapMsaaClass mc = snap_vk_format_msaa_class(orig_fmt);
        if (mc == SnapMsaaClass::Unsupported) {
            if (err_out) *err_out = "unsupported MSAA format for restore";
            return false;
        }
        const bool is_ds_fmt = (mc == SnapMsaaClass::DepthOnly || mc == SnapMsaaClass::StencilOnly || mc == SnapMsaaClass::DepthStencil);
        const VkFormat view_fmt = is_ds_fmt ? orig_fmt : snap_vk_format_srgb_to_unorm(orig_fmt);
        const VkImageLayout att_lay = is_ds_fmt ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                                : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        const VkImageAspectFlags full_asp = is_ds_fmt
            ? ((mc == SnapMsaaClass::DepthStencil) ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
               : (mc == SnapMsaaClass::DepthOnly ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT))
            : VK_IMAGE_ASPECT_COLOR_BIT;

        // Transition msaa_im active layers UNDEFINED -> att_lay, and tmp_a0/tmp_a1 TRANSFER_DST -> READ_ONLY
        {
            std::vector<VkImageMemoryBarrier> bars;
            if (tmp_a0 && tmp_a0->im) {
                const VkImageAspectFlags ta0_asp = is_ds_fmt
                    ? ((mc == SnapMsaaClass::DepthStencil) ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_DEPTH_BIT)
                    : VK_IMAGE_ASPECT_COLOR_BIT;
                // tmp_a0 only has TRANSFER_DST|SAMPLED usage (never DEPTH_STENCIL_ATTACHMENT), so SHADER_READ_ONLY_OPTIMAL is valid for both color & depth!
                const VkImageLayout ta0_lay = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ta0_lay,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tmp_a0->im,
                                {ta0_asp, 0u, 1u, 0u, tmp_a0->slices}});
            }
            if (tmp_a1 && tmp_a1->im) {
                bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tmp_a1->im,
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, tmp_a1->slices}});
            }
            for (uint32_t l = 0u; l < layers; ++l) {
                const bool a0 = (l < act_a0.size() && act_a0[l]);
                const bool a1 = (l < act_a1.size() && act_a1[l]);
                if (!a0 && !a1) continue;
                VkImageAspectFlags basp = full_asp;
                if (mc == SnapMsaaClass::DepthStencil) {
                    basp = (a0 && a1) ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                                      : (a0 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT);
                }
                bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                0u, is_ds_fmt ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                VK_IMAGE_LAYOUT_UNDEFINED, att_lay,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, msaa_im,
                                {basp, 0u, 1u, l, 1u}});
            }
            if (!bars.empty()) {
                if (!run_aux_cb([&](VkCommandBuffer cb) {
                    eng->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                            0, 0, nullptr, 0, nullptr,
                                            static_cast<uint32_t>(bars.size()), bars.data());
                })) {
                    if (err_out) *err_out = "failed MSAA restore pre-barrier";
                    return false;
                }
            }
        }

        // Create per-layer MSAA attachment views
        std::vector<VkImageView> dst_views(layers, VK_NULL_HANDLE);
        struct ViewGuard {
            VkReplayEngine* e; std::vector<VkImageView>& vs;
            ~ViewGuard() { for (auto v : vs) if (v && e->DestroyImageView) e->DestroyImageView(e->dev, v, nullptr); }
        } vguard{eng, dst_views};
        for (uint32_t l = 0u; l < layers; ++l) {
            const bool a0 = (l < act_a0.size() && act_a0[l]);
            const bool a1 = (l < act_a1.size() && act_a1[l]);
            if (!a0 && !a1) continue;
            VkImageViewCreateInfo dvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            dvci.image = msaa_im;
            dvci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            dvci.format = view_fmt;
            dvci.subresourceRange = {full_asp, 0u, 1u, l, 1u};
            if (eng->CreateImageView(eng->dev, &dvci, nullptr, &dst_views[l]) != VK_SUCCESS) {
                if (err_out) *err_out = "failed creating MSAA target attachment view";
                return false;
            }
        }

        // Pass A: Color or Depth restore (1 fullscreen sample-rate draw per layer)
        if (tmp_a0 && tmp_a0->im) {
            const bool is_depth = is_ds_fmt;
            VkImageView sv = VK_NULL_HANDLE;
            VkRenderPass rp = VK_NULL_HANDLE;
            VkPipeline pipe = VK_NULL_HANDLE;
            std::vector<VkFramebuffer> fbs(layers, VK_NULL_HANDLE);
            struct PGuard {
                VkReplayEngine* e; VkImageView& sv; VkRenderPass& rp; VkPipeline& pipe; std::vector<VkFramebuffer>& fbs;
                ~PGuard() {
                    if (pipe && e->DestroyPipeline) e->DestroyPipeline(e->dev, pipe, nullptr);
                    for (auto fb : fbs) if (fb && e->DestroyFramebuffer) e->DestroyFramebuffer(e->dev, fb, nullptr);
                    if (rp && e->DestroyRenderPass) e->DestroyRenderPass(e->dev, rp, nullptr);
                    if (sv && e->DestroyImageView) e->DestroyImageView(e->dev, sv, nullptr);
                }
            } pg{eng, sv, rp, pipe, fbs};

            VkImageViewCreateInfo svci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            svci.image = tmp_a0->im;
            svci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            svci.format = tmp_a0->fmt;
            svci.subresourceRange = {is_depth ? (VkImageAspectFlags)VK_IMAGE_ASPECT_DEPTH_BIT : (VkImageAspectFlags)VK_IMAGE_ASPECT_COLOR_BIT,
                                     0u, 1u, 0u, tmp_a0->slices};
            if (eng->CreateImageView(eng->dev, &svci, nullptr, &sv) != VK_SUCCESS) {
                if (err_out) *err_out = "failed creating MSAA restore 1x source view";
                return false;
            }
            const VkImageLayout src_lay = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkDescriptorImageInfo dii{sampler, sv, src_lay};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0u, 0u, 1u,
                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
            eng->UpdateDescriptorSets(eng->dev, 1u, &wds, 0u, nullptr);

            VkAttachmentDescription att{};
            att.format = view_fmt;
            att.samples = static_cast<VkSampleCountFlagBits>(samples);
            att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att.initialLayout = att_lay;
            att.finalLayout = att_lay;
            VkAttachmentReference aref{0u, att_lay};
            VkSubpassDescription subd{};
            subd.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            if (is_depth) subd.pDepthStencilAttachment = &aref;
            else { subd.colorAttachmentCount = 1u; subd.pColorAttachments = &aref; }
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1u, &att, 1u, &subd, 0u, nullptr};
            if (eng->CreateRenderPass(eng->dev, &rpci, nullptr, &rp) != VK_SUCCESS) {
                if (err_out) *err_out = "failed creating MSAA restore Pass A render pass";
                return false;
            }
            VkShaderModule frag = m_r_cf;
            if (is_depth) frag = m_r_dep;
            else if (mc == SnapMsaaClass::ColorUint) frag = m_r_cu;
            else if (mc == SnapMsaaClass::ColorSint) frag = m_r_ci;
            pipe = make_fs_pipeline(rp, frag, static_cast<VkSampleCountFlagBits>(samples), is_depth, false);
            if (!pipe) {
                if (err_out) *err_out = "failed creating MSAA restore Pass A pipeline";
                return false;
            }
            for (uint32_t l = 0u; l < layers; ++l) {
                if (l >= act_a0.size() || !act_a0[l]) continue;
                VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1u, &dst_views[l], w, h, 1u};
                if (eng->CreateFramebuffer(eng->dev, &fbci, nullptr, &fbs[l]) != VK_SUCCESS) {
                    if (err_out) *err_out = "failed creating MSAA restore Pass A framebuffer";
                    return false;
                }
            }
            if (!run_aux_cb([&](VkCommandBuffer cb) {
                VkViewport vp{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {w, h}};
                for (uint32_t l = 0u; l < layers; ++l) {
                    if (!fbs[l]) continue;
                    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fbs[l], {{0, 0}, {w, h}}, 0u, nullptr};
                    eng->CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
                    eng->CmdSetViewport(cb, 0u, 1u, &vp);
                    eng->CmdSetScissor(cb, 0u, 1u, &sc);
                    eng->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    eng->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0u, 1u, &ds, 0u, nullptr);
                    int32_t pc[2] = {static_cast<int32_t>(l * samples), 0};
                    eng->CmdPushConstants(cb, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0u, 8u, pc);
                    eng->CmdDraw(cb, 3u, 1u, 0u, 0u);
                    eng->CmdEndRenderPass(cb);
                }
            })) {
                if (err_out) *err_out = "MSAA restore Pass A aux CB failed";
                return false;
            }
        }

        // Pass B: Stencil restore (clear stencil to 0 while preserving depth, then 8 bit-plane draws per layer)
        if (tmp_a1 && tmp_a1->im) {
            if (!eng->CmdSetStencilWriteMask || !eng->CmdSetStencilReference) {
                if (err_out) *err_out = "missing dynamic stencil PFNs for MSAA stencil restore";
                return false;
            }
            VkImageView sv = VK_NULL_HANDLE;
            VkRenderPass rp = VK_NULL_HANDLE;
            VkPipeline pipe = VK_NULL_HANDLE;
            std::vector<VkFramebuffer> fbs(layers, VK_NULL_HANDLE);
            struct PGuard {
                VkReplayEngine* e; VkImageView& sv; VkRenderPass& rp; VkPipeline& pipe; std::vector<VkFramebuffer>& fbs;
                ~PGuard() {
                    if (pipe && e->DestroyPipeline) e->DestroyPipeline(e->dev, pipe, nullptr);
                    for (auto fb : fbs) if (fb && e->DestroyFramebuffer) e->DestroyFramebuffer(e->dev, fb, nullptr);
                    if (rp && e->DestroyRenderPass) e->DestroyRenderPass(e->dev, rp, nullptr);
                    if (sv && e->DestroyImageView) e->DestroyImageView(e->dev, sv, nullptr);
                }
            } pg{eng, sv, rp, pipe, fbs};

            VkImageViewCreateInfo svci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            svci.image = tmp_a1->im;
            svci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            svci.format = VK_FORMAT_R8_UINT;
            svci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, tmp_a1->slices};
            if (eng->CreateImageView(eng->dev, &svci, nullptr, &sv) != VK_SUCCESS) {
                if (err_out) *err_out = "failed creating MSAA restore stencil source view";
                return false;
            }
            VkDescriptorImageInfo dii{sampler, sv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0u, 0u, 1u,
                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
            eng->UpdateDescriptorSets(eng->dev, 1u, &wds, 0u, nullptr);

            const bool preserve_depth = (tmp_a0 != nullptr && tmp_a0->im != VK_NULL_HANDLE);
            VkAttachmentDescription att{};
            att.format = view_fmt;
            att.samples = static_cast<VkSampleCountFlagBits>(samples);
            att.loadOp = preserve_depth ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.storeOp = preserve_depth ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            att.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            VkAttachmentReference aref{0u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription subd{};
            subd.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subd.pDepthStencilAttachment = &aref;
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1u, &att, 1u, &subd, 0u, nullptr};
            if (eng->CreateRenderPass(eng->dev, &rpci, nullptr, &rp) != VK_SUCCESS) {
                if (err_out) *err_out = "failed creating MSAA restore Pass B stencil render pass";
                return false;
            }
            pipe = make_fs_pipeline(rp, m_r_stn, static_cast<VkSampleCountFlagBits>(samples), false, true);
            if (!pipe) {
                if (err_out) *err_out = "failed creating MSAA restore Pass B stencil pipeline";
                return false;
            }
            for (uint32_t l = 0u; l < layers; ++l) {
                if (l >= act_a1.size() || !act_a1[l]) continue;
                VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1u, &dst_views[l], w, h, 1u};
                if (eng->CreateFramebuffer(eng->dev, &fbci, nullptr, &fbs[l]) != VK_SUCCESS) {
                    if (err_out) *err_out = "failed creating MSAA restore Pass B framebuffer";
                    return false;
                }
            }
            if (!run_aux_cb([&](VkCommandBuffer cb) {
                VkViewport vp{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {w, h}};
                VkClearValue cv{};
                cv.depthStencil = {0.0f, 0u};
                for (uint32_t l = 0u; l < layers; ++l) {
                    if (!fbs[l]) continue;
                    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fbs[l], {{0, 0}, {w, h}}, 1u, &cv};
                    eng->CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
                    eng->CmdSetViewport(cb, 0u, 1u, &vp);
                    eng->CmdSetScissor(cb, 0u, 1u, &sc);
                    eng->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    eng->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0u, 1u, &ds, 0u, nullptr);
                    for (uint32_t bit = 0u; bit < 8u; ++bit) {
                        const uint32_t mask = 1u << bit;
                        eng->CmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, mask);
                        eng->CmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, mask);
                        int32_t pc[2] = {static_cast<int32_t>(l * samples), static_cast<int32_t>(bit)};
                        eng->CmdPushConstants(cb, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0u, 8u, pc);
                        eng->CmdDraw(cb, 3u, 1u, 0u, 0u);
                    }
                    eng->CmdEndRenderPass(cb);
                }
            })) {
                if (err_out) *err_out = "MSAA restore Pass B stencil aux CB failed";
                return false;
            }
        }
        return true;
    }
};

} // namespace

bool VkReplayEngine::export_init_snapshot(const std::string& path, uint64_t fid, uint32_t init_chunk_count,
                                          std::string* err_out) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!snapshot_recording) {
        if (err_out) *err_out = "export_init_snapshot called while snapshot_recording was disabled";
        return false;
    }
    if (!snap_unsupported_reason.empty()) {
        if (err_out) *err_out = "snapshot capture encountered unsupported feature: " + snap_unsupported_reason;
        return false;
    }
    if (device_lost || sync_faulted) {
        if (err_out) *err_out = "refusing snapshot export after device_lost or sync_faulted";
        return false;
    }
    if (!drain_all_gpu(DrainReason::Checkpoint)) {
        if (err_out) *err_out = "drain_all_gpu failed before snapshot export";
        return false;
    }
    if (mq_reorderer.pending_count() > 0u || !pending_v2_commits.empty() || dag_tracker.unresolved_count() > 0u) {
        if (err_out) *err_out = "unresolved cross-frame MQ sync state at snapshot boundary; refusing incomplete snapshot";
        return false;
    }

    auto run_aux_cb = [&](auto&& record_fn) -> bool {
        if (ResetCommandBuffer(aux_cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        if (BeginCommandBuffer(aux_cb, &bi) != VK_SUCCESS) return false;
        record_fn(aux_cb);
        if (EndCommandBuffer(aux_cb) != VK_SUCCESS) return false;
        return submit_aux_cb_wait(q) == VK_SUCCESS;
    };

    // 1. Validate all live images BEFORE writing anything (fail-closed!)
    struct LiveImgPlan {
        uint64_t img_id = 0ull;
        VkImage im = VK_NULL_HANDLE;
        ImgMeta meta{};
        SnapFormatAspectInfo finfo{};
        uint32_t eff_layers = 1u;
        bool has_any_data = false;
        bool skip_pixel_readback = false;
    };
    const auto& sio_map = snap_tracker.sparse_img_opaque_binds();
    const auto& sit_map = snap_tracker.sparse_img_tile_binds();
    std::unordered_set<uint64_t> sparse_img_mems;
    for (const auto& kv : sio_map) {
        if (!imgs.count(kv.first)) continue;
        for (const auto& ekv : kv.second) if (ekv.second.mem_id != 0ull) sparse_img_mems.insert(ekv.second.mem_id);
    }
    for (const auto& kv : sit_map) {
        if (!imgs.count(kv.first)) continue;
        for (const auto& e : kv.second) if (e.mem_id != 0ull) sparse_img_mems.insert(e.mem_id);
    }
    std::vector<uint64_t> sorted_img_ids;
    sorted_img_ids.reserve(imgs.size());
    for (const auto& kv : imgs) {
        if (kv.second != VK_NULL_HANDLE) sorted_img_ids.push_back(kv.first);
    }
    std::sort(sorted_img_ids.begin(), sorted_img_ids.end());

    std::vector<LiveImgPlan> img_plans;
    std::vector<SnapImgLayoutEntry> layout_entries;
    img_plans.reserve(sorted_img_ids.size());

    for (uint64_t iid : sorted_img_ids) {
        VkImage im = imgs[iid];
        auto mit = img_metas.find(iid);
        if (mit == img_metas.end()) {
            if (err_out) *err_out = "missing ImgMeta for live img_id=" + std::to_string(iid);
            return false;
        }
        const ImgMeta& meta = mit->second;
        if (!layout_tracker.has_non_undefined(im)) {
            continue; // All subresources are UNDEFINED -> nothing to capture or transition
        }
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
            if (has_sparse_backing && (!meta.can_xfer_src || !meta.can_xfer_dst)) {
                if (err_out) {
                    *err_out = "fail-closed: live bound sparse image img_id=" + std::to_string(iid) +
                               " lacks TRANSFER_SRC/TRANSFER_DST usage";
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
        } else if (!meta.can_xfer_src || !meta.can_xfer_dst) {
            if (err_out) {
                *err_out = "fail-closed: live non-UNDEFINED image img_id=" + std::to_string(iid) +
                           " lacks TRANSFER_SRC/TRANSFER_DST usage";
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
        plan.im = im;
        plan.meta = meta;
        plan.finfo = finfo;
        plan.eff_layers = (meta.image_type == VK_IMAGE_TYPE_3D) ? 1u : std::max(1u, meta.layers);
        plan.skip_pixel_readback = (is_sparse && !has_sparse_backing);
        const uint32_t eff_mips = std::max(1u, meta.mips);

        // Collect per-subresource non-UNDEFINED layouts
        for (uint32_t a = 0u; a < finfo.aspect_count; ++a) {
            const uint8_t aidx = (finfo.aspects[a] == VK_IMAGE_ASPECT_STENCIL_BIT) ? 1u : 0u;
            bool all_same = true;
            VkImageLayout first_lay = layout_tracker.get_subres_aspect(im, aidx, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED);
            for (uint32_t m = 0u; m < eff_mips && all_same; ++m) {
                for (uint32_t l = 0u; l < plan.eff_layers; ++l) {
                    if (layout_tracker.get_subres_aspect(im, aidx, m, l, VK_IMAGE_LAYOUT_UNDEFINED) != first_lay) {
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
                        VkImageLayout ly = layout_tracker.get_subres_aspect(im, aidx, m, l, VK_IMAGE_LAYOUT_UNDEFINED);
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

    // Check AS serialization capability + O(N log N) per-mem_id interval dedup & BLAS->GENERIC->TLAS ordering
    std::vector<uint64_t> live_built_as;
    uint64_t dedup_dropped_as = 0ull;
    uint64_t saved_as_cnt = 0ull;
    uint64_t skipped_as_cnt = 0ull;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    {
        std::vector<SnapAsIntervalCandidate> as_cands;
        as_cands.reserve(snap_as_built_ids.size());
        for (uint64_t asid : snap_as_built_ids) {
            auto ait = asses.find(asid);
            if (ait == asses.end() || ait->second == VK_NULL_HANDLE) continue;
            const uint64_t sz = as_sizes.count(asid) ? as_sizes[asid] : 0ull;
            if (sz == 0ull) continue;
            const uint32_t ty = as_types.count(asid) ? as_types[asid] : kSnapAsTypeGeneric;
            const uint64_t bseq = snap_as_build_seq.count(asid) ? snap_as_build_seq[asid] : 0ull;
            uint64_t mid = 0ull;
            uint64_t moff = as_buf_offs.count(asid) ? as_buf_offs[asid] : 0ull;
            auto bid_it = as_buf_ids.find(asid);
            if (bid_it != as_buf_ids.end() && bid_it->second != 0ull) {
                auto bm_it = buf_bind_mem.find(bid_it->second);
                if (bm_it != buf_bind_mem.end()) {
                    mid = bm_it->second.mem_id;
                    moff += bm_it->second.off;
                }
            }
            as_cands.push_back({asid, mid, moff, sz, ty, bseq});
        }
        live_built_as = snap_dedup_and_order_as_intervals(std::move(as_cands), &dedup_dropped_as);
    }
    if (!live_built_as.empty()) {
        if (!CmdWriteAccelerationStructuresPropertiesKHR || !CmdCopyAccelerationStructureToMemoryKHR ||
            !CreateQueryPool || !GetQueryPoolResults || !has_bda) {
            if (err_out) *err_out = "fail-closed: live built AS present but AS serialization PFNs unavailable";
            return false;
        }
    }
#endif

    // Check micromaps fail-closed if live built micromaps exist
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    if (!micromaps.empty()) {
        if (err_out) *err_out = "fail-closed: live VkMicromapEXT snapshot serialization is not yet supported";
        return false;
    }
#endif

    // 2. Prepare SnapshotHeader & open streaming SnapshotWriter
    SnapshotHeader hdr{};
    hdr.version = kSnapshotVersion;
    hdr.flags = 0u;
    hdr.frame_id = fid;
    hdr.init_chunk_count = init_chunk_count;
    hdr.seen_mq = seen_mq ? 1u : 0u;
    hdr.seen_compiled_hint = seen_compiled_hint ? 1u : 0u;
    hdr.cur_frame_safe_depth = cur_frame_safe_depth;
    hdr.trace_digest_sha256 = !trace_content_sha256.empty() ? trace_content_sha256 : active_trace_dir;
    hdr.device_uuid_hex = device_uuid_hex;
    hdr.driver_version_str = driver_version_str;
    hdr.driver_version = driver_version;
    hdr.icd_kind = caps.is_sw_icd ? "sw" : "hw";
    hdr.gpu_name = gpu_name;
    hdr.counts.mems = static_cast<uint32_t>(mems.size());
    hdr.counts.bufs = static_cast<uint32_t>(bufs.size());
    hdr.counts.imgs = static_cast<uint32_t>(imgs.size());
    hdr.counts.views = static_cast<uint32_t>(views.size());
    hdr.counts.bviews = static_cast<uint32_t>(bviews.size());
    hdr.counts.samps = static_cast<uint32_t>(samps.size());
    hdr.counts.mods = static_cast<uint32_t>(mods.size());
    hdr.counts.dsls = static_cast<uint32_t>(dsls.size());
    hdr.counts.pls = static_cast<uint32_t>(pls.size());
    hdr.counts.rps = static_cast<uint32_t>(rps.size());
    hdr.counts.fbs = static_cast<uint32_t>(fbs.size());
    hdr.counts.pipes = static_cast<uint32_t>(pipes.size() + lazy_pipes.size());
    hdr.counts.dss = static_cast<uint32_t>(dss.size());
    hdr.counts.qpools = static_cast<uint32_t>(qpools.size());
    hdr.counts.sems = static_cast<uint32_t>(sems.size());
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    hdr.counts.asses = static_cast<uint32_t>(asses.size());
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    hdr.counts.micromaps = static_cast<uint32_t>(micromaps.size());
#endif

    const int zstd_workers = std::clamp<int>(static_cast<int>(host_quota.effective_cpus / 2u), 1, 8);
    SnapshotWriter writer;
    if (!writer.open(path, hdr, /*zstd_level=*/1, zstd_workers, err_out)) return false;

    // 3. Write SEC_OBJ_STREAM (compacted live object graph)
    std::vector<uint8_t> obj_stream;
    uint64_t retained_nodes = 0ull;
    snap_tracker.build_compacted_object_stream(obj_stream, &retained_nodes);
    if (!writer.write_section(kSnapSecObjStream, nullptr, 0u, obj_stream.data(), obj_stream.size(), false, err_out)) {
        return false;
    }
    obj_stream.clear();
    obj_stream.shrink_to_fit();

    // 4. Write SEC_SYNC_STATE (live semaphores with exact timeline values / binary signaled flags)
    {
        std::vector<uint64_t> sem_ids;
        sem_ids.reserve(sems.size());
        for (const auto& kv : sems) if (kv.second != VK_NULL_HANDLE) sem_ids.push_back(kv.first);
        std::sort(sem_ids.begin(), sem_ids.end());

        std::vector<uint8_t> sbuf;
        put_u32(sbuf, static_cast<uint32_t>(sem_ids.size()));
        for (uint64_t sid : sem_ids) {
            const bool is_tl = (sem_is_timeline.count(sid) != 0u && sem_is_timeline[sid]);
            uint64_t tval = 0ull;
            uint8_t bsig = 0u;
            if (is_tl) {
                if (!GetSemaphoreCounterValue || GetSemaphoreCounterValue(dev, sems[sid], &tval) != VK_SUCCESS) {
                    if (err_out) *err_out = "failed querying timeline semaphore counter for sid=" + std::to_string(sid);
                    return false;
                }
            } else {
                bsig = (bin_sem_gpu_signaled.count(sid) != 0u) ? 1u : 0u;
                tval = static_cast<uint64_t>(mq_reorderer.binary_token_count(sid));
            }
            put_u64(sbuf, sid);
            put_u8(sbuf, is_tl ? 1u : 0u);
            put_u8(sbuf, bsig);
            put_u64(sbuf, tval);
        }
        if (!writer.write_section(kSnapSecSyncState, nullptr, 0u, sbuf.data(), sbuf.size(), false, err_out)) {
            return false;
        }
    }

    // 5. Write SEC_SPARSE_BINDS
    {
        std::vector<uint8_t> spbuf;
        const auto& sbb = snap_tracker.sparse_buf_binds();
        const auto& sio = snap_tracker.sparse_img_opaque_binds();
        const auto& sit = snap_tracker.sparse_img_tile_binds();
        std::vector<uint64_t> bkeys, okeys, tkeys;
        for (const auto& kv : sbb) if (bufs.count(kv.first) && !kv.second.empty()) bkeys.push_back(kv.first);
        for (const auto& kv : sio) if (imgs.count(kv.first) && !kv.second.empty()) okeys.push_back(kv.first);
        for (const auto& kv : sit) if (imgs.count(kv.first) && !kv.second.empty()) tkeys.push_back(kv.first);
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

    // 6. Write SEC_BDA_VERIFY (exact BDA invariance verification table)
    {
        std::vector<SnapBdaVerifyEntry> bdas;
        for (const auto& kv : snap_buf_bda_recs) {
            if (bufs.count(kv.first) && kv.second.live_bda != 0ull) bdas.push_back(kv.second);
        }
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        for (const auto& kv : snap_as_bda_recs) {
            if (asses.count(kv.first) && kv.second.live_bda != 0ull) bdas.push_back(kv.second);
        }
#endif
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

    // 7. Write SEC_DS_STREAM (compacted live descriptor bindings)
    uint64_t live_ds_slots = 0ull, pruned_ds_slots = 0ull;
    {
        std::unordered_set<uint64_t> lb, lv, ls, lbv, las;
        lb.reserve(bufs.size()); for (const auto& kv : bufs) if (kv.second) lb.insert(kv.first);
        lv.reserve(views.size()); for (const auto& kv : views) if (kv.second) lv.insert(kv.first);
        ls.reserve(samps.size()); for (const auto& kv : samps) if (kv.second) ls.insert(kv.first);
        lbv.reserve(bviews.size()); for (const auto& kv : bviews) if (kv.second) lbv.insert(kv.first);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        las.reserve(asses.size()); for (const auto& kv : asses) if (kv.second) las.insert(kv.first);
#endif
        std::vector<uint8_t> ds_stream;
        snap_tracker.build_compacted_ds_stream(ds_stream, lb, lv, ls, lbv, las, &live_ds_slots, &pruned_ds_slots);
        if (!writer.write_section(kSnapSecDsStream, nullptr, 0u, ds_stream.data(), ds_stream.size(), false, err_out)) {
            return false;
        }
    }

    // 8. Allocate cached 64 MiB readback staging buffer
    TempStagingBuf stg;
    if (!stg.init(this, kSnapStagingBytes, /*prefer_cached=*/true, /*want_bda=*/!live_built_as.empty(), err_out)) {
        return false;
    }

    // 9. Write SEC_MEM_CHUNK sections (live GPU memory + buffers + CPU XOR shadows)
    uint64_t mem_chunks_written = 0ull, mem_zero_bytes = 0ull, mem_total_bytes = 0ull;
    {
        std::vector<uint64_t> sorted_mids;
        sorted_mids.reserve(mems.size());
        for (const auto& kv : mems) if (kv.second != VK_NULL_HANDLE) sorted_mids.push_back(kv.first);
        std::sort(sorted_mids.begin(), sorted_mids.end());

        // Map mem_id -> sorted live buf_ids bound to it (for mixed-heap buffer readback)
        std::unordered_map<uint64_t, std::vector<uint64_t>> mem_to_bufs;
        for (const auto& kv : buf_bind_mem) {
            if (bufs.count(kv.first) && bufs[kv.first] != VK_NULL_HANDLE) {
                mem_to_bufs[kv.second.mem_id].push_back(kv.first);
            }
        }
        for (auto& kv : mem_to_bufs) std::sort(kv.second.begin(), kv.second.end());

        auto emit_mem_chunk = [&](uint8_t target_kind, uint64_t obj_id, uint64_t off, uint64_t len,
                                  uint32_t flags, uint64_t shadow_len, const uint8_t* data) -> bool {
            std::vector<uint8_t> pref;
            pref.reserve(37u);
            put_u8(pref, target_kind);
            put_u64(pref, obj_id);
            put_u64(pref, off);
            put_u64(pref, len);
            put_u32(pref, flags);
            put_u64(pref, shadow_len);
            const bool allow_z = (len >= 4u);
            bool was_zero = false;
            const bool ok = writer.write_section(kSnapSecMemChunk, pref.data(), pref.size(),
                                                 data, static_cast<size_t>(len), allow_z, err_out, &was_zero);
            if (!ok) return false;
            if (was_zero) mem_zero_bytes += len;
            mem_total_bytes += len;
            mem_chunks_written++;
            return true;
        };

        auto readback_buf_chunks = [&](VkBuffer src_buf, uint64_t total_sz, uint8_t target_kind,
                                       uint64_t obj_id, uint32_t base_flags,
                                       const std::vector<uint8_t>* shadow_vec, bool& out_shadow_matched) -> bool {
            out_shadow_matched = true;
            const uint64_t sh_len = shadow_vec ? static_cast<uint64_t>(shadow_vec->size()) : 0ull;
            for (uint64_t off = 0ull; off < total_sz; off += kSnapMemChunkBytes) {
                const uint64_t len = std::min<uint64_t>(kSnapMemChunkBytes, total_sz - off);
                if (!run_aux_cb([&](VkCommandBuffer cb) {
                    VkBufferCopy reg{off, 0ull, len};
                    CmdCopyBuffer(cb, src_buf, stg.buf, 1u, &reg);
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                       0, 1u, &mb, 0, nullptr, 0, nullptr);
                })) {
                    if (err_out) *err_out = "GPU buffer readback failed during snapshot export";
                    return false;
                }
                stg.invalidate(0ull, len);
                uint32_t cflags = base_flags;
                if (shadow_vec && off < sh_len) {
                    const uint64_t cmp_len = std::min<uint64_t>(len, sh_len - off);
                    if (std::memcmp(stg.ptr, shadow_vec->data() + off, static_cast<size_t>(cmp_len)) == 0) {
                        cflags |= kSnapMemFlagShadowMatches;
                    } else {
                        out_shadow_matched = false;
                    }
                }
                if (!emit_mem_chunk(target_kind, obj_id, off, len, cflags, sh_len, stg.ptr)) return false;
            }
            return true;
        };

        for (uint64_t mid : sorted_mids) {
            if (mem_is_ded_img.count(mid) != 0u) continue; // Dedicated image memory -> handled by image readback
            const auto msit = mem_sizes.find(mid);
            if (msit == mem_sizes.end() || msit->second == 0ull) continue;
            const uint64_t msz = static_cast<uint64_t>(msit->second);
            const bool is_hv = (mapped_ptrs.count(mid) != 0u);
            const bool has_imgs = (mem_img_ranges.count(mid) != 0u && !mem_img_ranges[mid].empty()) ||
                                  (sparse_img_mems.count(mid) != 0u);
            const std::vector<uint8_t>* sh_ptr = nullptr;
            auto shit = mem_shadows.find(mid);
            if (shit != mem_shadows.end() && !shit->second.empty()) sh_ptr = &shit->second;

            if (is_hv || !has_imgs) {
                VkBuffer read_buf = VK_NULL_HANDLE;
                VkBuffer temp_alias = VK_NULL_HANDLE;
                auto dbit = mem_ded_buf_id.find(mid);
                if (dbit != mem_ded_buf_id.end()) {
                    VkBuffer db = lookup(bufs, dbit->second);
                    if (db && buf_can_xfer_src[dbit->second] && buf_sizes[dbit->second] >= msz) {
                        read_buf = db;
                    }
                } else {
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, msz,
                                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                    VkBuffer ab = VK_NULL_HANDLE;
                    if (CreateBuffer(dev, &bci, nullptr, &ab) == VK_SUCCESS && ab) {
                        VkMemoryRequirements mr{};
                        GetBufferMemoryRequirements(dev, ab, &mr);
                        const uint32_t mti = mem_mtis.count(mid) ? mem_mtis[mid] : 0u;
                        if ((mr.memoryTypeBits & (1u << mti)) && mr.size <= msz &&
                            BindBufferMemory(dev, ab, mems[mid], 0) == VK_SUCCESS) {
                            temp_alias = ab;
                            read_buf = ab;
                        } else {
                            DestroyBuffer(dev, ab, nullptr);
                        }
                    }
                }

                const uint32_t bflags = is_hv ? kSnapMemFlagHostVisible : 0u;
                bool sh_matched = true;
                bool ok = true;
                if (read_buf != VK_NULL_HANDLE) {
                    ok = readback_buf_chunks(read_buf, msz, kSnapMemTargetWholeMem, mid, bflags, sh_ptr, sh_matched);
                    if (temp_alias != VK_NULL_HANDLE) DestroyBuffer(dev, temp_alias, nullptr);
                } else if (is_hv) {
                    // Direct host mapped fallback (invalidate if non-coherent)
                    const uint32_t mti = mem_mtis.count(mid) ? mem_mtis[mid] : 0u;
                    if (mti < mem_props.memoryTypeCount &&
                        (mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0u &&
                        InvalidateMappedMemoryRanges) {
                        VkMappedMemoryRange mrng{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mems[mid], 0ull, VK_WHOLE_SIZE};
                        InvalidateMappedMemoryRanges(dev, 1u, &mrng);
                    }
                    const uint8_t* hp = mapped_ptrs[mid];
                    const uint64_t sh_len = sh_ptr ? static_cast<uint64_t>(sh_ptr->size()) : 0ull;
                    for (uint64_t off = 0ull; off < msz && ok; off += kSnapMemChunkBytes) {
                        const uint64_t len = std::min<uint64_t>(kSnapMemChunkBytes, msz - off);
                        uint32_t cflags = bflags;
                        if (sh_ptr && off < sh_len) {
                            const uint64_t cmp_len = std::min<uint64_t>(len, sh_len - off);
                            if (std::memcmp(hp + off, sh_ptr->data() + off, static_cast<size_t>(cmp_len)) == 0) {
                                cflags |= kSnapMemFlagShadowMatches;
                            } else {
                                sh_matched = false;
                            }
                        }
                        ok = emit_mem_chunk(kSnapMemTargetWholeMem, mid, off, len, cflags, sh_len, hp + off);
                    }
                } else {
                    // Non-HV dedicated/unaliasable memory: read back every live buffer bound to it
                    auto mbit = mem_to_bufs.find(mid);
                    if (mbit != mem_to_bufs.end()) {
                        for (uint64_t bid : mbit->second) {
                            const uint64_t bsz = buf_sizes.count(bid) ? static_cast<uint64_t>(buf_sizes[bid]) : 0ull;
                            if (bsz == 0ull) continue;
                            if (!buf_can_xfer_src[bid]) {
                                if (err_out) *err_out = "fail-closed: live buffer lacks TRANSFER_SRC on unaliasable memory bid=" + std::to_string(bid);
                                return false;
                            }
                            bool dummy_m = true;
                            if (!readback_buf_chunks(bufs[bid], bsz, kSnapMemTargetBufSlice, bid, 0u, nullptr, dummy_m)) {
                                return false;
                            }
                        }
                    }
                }
                if (!ok) return false;

                // If host-visible mem_shadows differed from live GPU bytes, save exact shadow override for future BUF_DELTA_XOR!
                if (is_hv && sh_ptr && !sh_matched) {
                    const uint64_t sh_len = static_cast<uint64_t>(sh_ptr->size());
                    for (uint64_t off = 0ull; off < sh_len; off += kSnapMemChunkBytes) {
                        const uint64_t len = std::min<uint64_t>(kSnapMemChunkBytes, sh_len - off);
                        if (!emit_mem_chunk(kSnapMemTargetShadowOnly, mid, off, len, kSnapMemFlagHostVisible, sh_len,
                                            sh_ptr->data() + off)) {
                            return false;
                        }
                    }
                }
            } else {
                // Mixed DEVICE_LOCAL heap with optimal images: snapshot each live buffer individually!
                auto mbit = mem_to_bufs.find(mid);
                if (mbit != mem_to_bufs.end()) {
                    for (uint64_t bid : mbit->second) {
                        const uint64_t bsz = buf_sizes.count(bid) ? static_cast<uint64_t>(buf_sizes[bid]) : 0ull;
                        if (bsz == 0ull) continue;
                        if (!buf_can_xfer_src[bid]) {
                            if (err_out) *err_out = "fail-closed: live buffer on mixed heap lacks TRANSFER_SRC bid=" + std::to_string(bid);
                            return false;
                        }
                        bool dummy_m = true;
                        if (!readback_buf_chunks(bufs[bid], bsz, kSnapMemTargetBufSlice, bid, 0u, nullptr, dummy_m)) {
                            return false;
                        }
                    }
                }
            }
        }
    }

    // 10. Write SEC_IMG_LAYOUTS BEFORE SEC_IMG_SUBRES so restore can batch-transition UNDEFINED -> TRANSFER_DST once!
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

    // 11. Write SEC_IMG_SUBRES (batched 64 MiB GPU image readback!)
    uint64_t img_subres_written = 0ull, img_zero_bytes = 0ull, img_total_bytes = 0ull;
    {
        std::vector<SubresReadJob> batch;
        uint64_t batch_off = 0ull;

        auto flush_img_batch = [&]() -> bool {
            if (batch.empty()) return true;
            std::vector<VkImageMemoryBarrier> pre_bars, post_bars;
            pre_bars.reserve(batch.size());
            post_bars.reserve(batch.size());

            // Deduplicate barriers on the same (im, barrier_aspect, mip, layer) within a batch
            struct BarKey {
                VkImage im;
                uint32_t asp;
                uint32_t mip;
                uint32_t lay;
                bool operator<(const BarKey& o) const noexcept {
                    if (im != o.im) return im < o.im;
                    if (asp != o.asp) return asp < o.asp;
                    if (mip != o.mip) return mip < o.mip;
                    return lay < o.lay;
                }
            };
            std::map<BarKey, VkImageLayout> seen_bars;
            for (const auto& j : batch) {
                if (!j.emit_barrier) continue;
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

            if (!run_aux_cb([&](VkCommandBuffer cb) {
                if (!pre_bars.empty()) {
                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, 0, nullptr, 0, nullptr,
                                       static_cast<uint32_t>(pre_bars.size()), pre_bars.data());
                }
                for (const auto& j : batch) {
                    VkBufferImageCopy reg{};
                    reg.bufferOffset = j.stg_off;
                    reg.bufferRowLength = 0u;
                    reg.bufferImageHeight = 0u;
                    reg.imageSubresource = {j.aspect, j.mip, j.layer, 1u};
                    reg.imageOffset = {0, static_cast<int32_t>(j.y_off), static_cast<int32_t>(j.z_off)};
                    reg.imageExtent = {j.w, j.y_cnt, j.z_cnt};
                    CmdCopyImageToBuffer(cb, j.im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.buf, 1u, &reg);
                }
                VkMemoryBarrier hmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   0, 1u, &hmb, 0, nullptr,
                                   static_cast<uint32_t>(post_bars.size()), post_bars.empty() ? nullptr : post_bars.data());
            })) {
                if (err_out) *err_out = "GPU image readback failed during snapshot export";
                return false;
            }
            stg.invalidate(0ull, batch_off);

            constexpr size_t kMaxPackedBatchBytes = 32u * 1024u * 1024u;
            std::vector<uint8_t> bpref;
            std::vector<uint8_t> bdata;
            uint32_t bcnt = 0u;
            auto emit_packed = [&]() -> bool {
                if (bcnt == 0u) return true;
                std::memcpy(bpref.data(), &bcnt, 4u);
                const bool ok = writer.write_section(kSnapSecImgBatch, bpref.data(), bpref.size(),
                                                     bdata.empty() ? nullptr : bdata.data(), bdata.size(),
                                                     false, err_out);
                bpref.clear();
                bdata.clear();
                bcnt = 0u;
                return ok;
            };
            for (const auto& j : batch) {
                const uint8_t* ptr = stg.ptr + j.stg_off;
                const bool is_z = snap_is_all_zero(ptr, static_cast<size_t>(j.raw_bytes));
                if (is_z) img_zero_bytes += j.raw_bytes;
                img_total_bytes += j.raw_bytes;
                img_subres_written++;
                if (bcnt > 0u && !is_z && bdata.size() + static_cast<size_t>(j.raw_bytes) > kMaxPackedBatchBytes) {
                    if (!emit_packed()) return false;
                }
                if (bcnt == 0u) {
                    bpref.clear();
                    put_u32(bpref, 0u);
                }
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
            if (!emit_packed()) return false;
            batch.clear();
            batch_off = 0ull;
            return true;
        };

        MsaaTransferCtx msaa_exp_ctx;
        for (const auto& plan : img_plans) {
            if (plan.skip_pixel_readback) continue;
            if (plan.meta.samples > 1u) {
                if (!flush_img_batch()) return false;
                if (!msaa_exp_ctx.ensure_init(this, err_out)) return false;
                const uint32_t S = plan.meta.samples;
                const uint32_t L = plan.eff_layers;
                const uint32_t mw = std::max(1u, plan.meta.w);
                const uint32_t mh = std::max(1u, plan.meta.h);
                for (uint32_t a = 0u; a < plan.finfo.aspect_count; ++a) {
                    std::vector<VkImageLayout> lay_vec(L, VK_IMAGE_LAYOUT_UNDEFINED);
                    std::vector<VkImageAspectFlags> basp_vec(L, plan.finfo.aspects[a]);
                    bool any_active = false;
                    for (uint32_t l = 0u; l < L; ++l) {
                        const VkImageLayout lay0 = layout_tracker.get_subres_aspect(plan.im, 0u, 0u, l, VK_IMAGE_LAYOUT_UNDEFINED);
                        const VkImageLayout lay1 = (plan.finfo.aspect_count == 2u)
                            ? layout_tracker.get_subres_aspect(plan.im, 1u, 0u, l, VK_IMAGE_LAYOUT_UNDEFINED)
                            : VK_IMAGE_LAYOUT_UNDEFINED;
                        const VkImageLayout ly = (a == 0u) ? lay0 : lay1;
                        lay_vec[l] = ly;
                        if (ly != VK_IMAGE_LAYOUT_UNDEFINED) any_active = true;
                        if (plan.finfo.aspect_count == 2u && lay0 == lay1 && lay0 != VK_IMAGE_LAYOUT_UNDEFINED) {
                            basp_vec[l] = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
                        }
                    }
                    if (!any_active) continue;
                    Temp1xImg tmp1x;
                    if (!msaa_exp_ctx.extract_msaa_aspect(plan.im, mw, mh, L, S, plan.meta.fmt,
                                                          plan.finfo.aspects[a], lay_vec, basp_vec,
                                                          tmp1x, run_aux_cb, err_out)) {
                        return false;
                    }
                    const uint32_t bw = plan.finfo.block_w[a];
                    const uint32_t bh = plan.finfo.block_h[a];
                    const uint32_t bb = plan.finfo.block_bytes[a];
                    uint64_t slice_bytes = 0ull;
                    if (!snap_calc_subres_bytes(mw, mh, 1u, bw, bh, bb, slice_bytes) || slice_bytes > stg.cap) {
                        if (err_out) *err_out = "MSAA slice byte size exceeds staging buffer";
                        return false;
                    }
                    const VkImageAspectFlags copy_asp = (plan.finfo.aspects[a] == VK_IMAGE_ASPECT_STENCIL_BIT)
                        ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT) : plan.finfo.aspects[a];
                    // Read back all active (l, s) slices from tmp1x into IMSB with layer = l * S + s!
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
                                CmdCopyImageToBuffer(cb, tmp1x.im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.buf, 1u, &reg);
                            }
                            VkMemoryBarrier hmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                               0, 1u, &hmb, 0, nullptr, 0, nullptr);
                        })) {
                            if (err_out) *err_out = "GPU readback failed for MSAA 1x staging slices";
                            return false;
                        }
                        stg.invalidate(0ull, scursor);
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
                            const uint8_t* ptr = stg.ptr + sj.stg_off;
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
                            put_u32(bpref, 0u); // mip
                            put_u32(bpref, sj.sl); // layer = l * S + s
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
                            if (off + slice_bytes > stg.cap) {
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
                const uint32_t md = (plan.meta.image_type == VK_IMAGE_TYPE_3D)
                    ? std::max(1u, plan.meta.d >> m) : 1u;

                for (uint32_t l = 0u; l < plan.eff_layers; ++l) {
                    const VkImageLayout lay0 = layout_tracker.get_subres_aspect(plan.im, 0u, m, l, VK_IMAGE_LAYOUT_UNDEFINED);
                    const VkImageLayout lay1 = (plan.finfo.aspect_count == 2u)
                        ? layout_tracker.get_subres_aspect(plan.im, 1u, m, l, VK_IMAGE_LAYOUT_UNDEFINED)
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
                        if (full_bytes <= stg.cap) {
                            const uint64_t aligned_off = (batch_off + 15ull) & ~15ull;
                            if (aligned_off + full_bytes > stg.cap) {
                                if (!flush_img_batch()) return false;
                            }
                            const uint64_t off = (batch_off + 15ull) & ~15ull;
                            batch.push_back({plan.img_id, plan.im, plan.meta.fmt, plan.finfo.aspects[a], bar_asp,
                                             lay, m, l, mw, mh, md, 0u, mh, 0u, md, off, full_bytes, true});
                            batch_off = off + full_bytes;
                        } else {
                            // Oversized single subresource (>64 MiB): slice along Z (3D) or block-aligned Y rows!
                            if (!flush_img_batch()) return false;
                            uint64_t row_blk_bytes = 0ull;
                            if (!snap_calc_subres_bytes(mw, bh, 1u, bw, bh, bb, row_blk_bytes) || row_blk_bytes == 0ull) {
                                if (err_out) *err_out = "invalid row block size for oversized image";
                                return false;
                            }
                            for (uint32_t z = 0u; z < md; ++z) {
                                uint32_t rows_per_chunk = static_cast<uint32_t>(std::max<uint64_t>(1ull, stg.cap / row_blk_bytes)) * bh;
                                rows_per_chunk = std::max<uint32_t>(bh, rows_per_chunk);
                                for (uint32_t y = 0u; y < mh; y += rows_per_chunk) {
                                    const uint32_t yc = std::min<uint32_t>(rows_per_chunk, mh - y);
                                    uint64_t sl_bytes = 0ull;
                                    if (!snap_calc_subres_bytes(mw, yc, 1u, bw, bh, bb, sl_bytes) || sl_bytes > stg.cap) {
                                        if (err_out) *err_out = "single image row exceeds 64 MiB staging buffer";
                                        return false;
                                    }
                                    batch.push_back({plan.img_id, plan.im, plan.meta.fmt, plan.finfo.aspects[a], bar_asp,
                                                     lay, m, l, mw, mh, md, y, yc, z, 1u, 0ull, sl_bytes, true});
                                    batch_off = sl_bytes;
                                    if (!flush_img_batch()) return false;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!flush_img_batch()) return false;
    }

    // 12. Write SEC_AS_BLOB for any live built Ray-Tracing Acceleration Structures
    //     Batched query (<=4096/CB), 256B-aligned batched serialization (<=512/CB), 56B header + compat gate.
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    if (!live_built_as.empty()) {
        const uint32_t qp_cap = static_cast<uint32_t>(std::min<size_t>(live_built_as.size(), kSnapAsMaxQueryBatch));
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
                                  VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR, qp_cap, 0u};
        VkQueryPool as_qp = VK_NULL_HANDLE;
        if (CreateQueryPool(dev, &qci, nullptr, &as_qp) != VK_SUCCESS || !as_qp) {
            if (err_out) *err_out = "failed creating query pool for AS serialization size";
            return false;
        }
        struct QpGuard { VkReplayEngine* e; VkQueryPool qp; ~QpGuard() { if (qp && e->DestroyQueryPool) e->DestroyQueryPool(e->dev, qp, nullptr); } } qp_guard{this, as_qp};

        struct ReplayAsSerWork {
            uint64_t asid = 0ull;
            VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
            uint64_t as_size = 0ull;
            uint32_t as_type = kSnapAsTypeGeneric;
            uint64_t ser_sz = 0ull;
            uint64_t stg_off = 0ull;
        };

        std::vector<ReplayAsSerWork> valid_work;
        valid_work.reserve(live_built_as.size());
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
                VkAccelerationStructureKHR las = lookup(asses, asid);
                if (!las) { ++skipped_as_cnt; continue; }
                q_handles.push_back(las);
                q_asids.push_back(asid);
            }
            const uint32_t qn = static_cast<uint32_t>(q_handles.size());
            if (qn == 0u) continue;
            if (!run_aux_cb([&](VkCommandBuffer cb) {
                CmdResetQueryPool(cb, as_qp, 0u, qn);
                CmdWriteAccelerationStructuresPropertiesKHR(
                    cb, qn, q_handles.data(),
                    VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR, as_qp, 0u);
            })) {
                if (err_out) *err_out = "failed batched query of AS serialization sizes";
                return false;
            }
            q_sizes.assign(qn, 0ull);
            if (GetQueryPoolResults(dev, as_qp, 0u, qn, qn * sizeof(uint64_t), q_sizes.data(), sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
                if (err_out) *err_out = "failed reading batched AS serialization sizes";
                return false;
            }
            for (uint32_t qi = 0u; qi < qn; ++qi) {
                const uint64_t asid = q_asids[qi];
                const uint64_t as_sz = as_sizes.count(asid) ? as_sizes[asid] : 0ull;
                const uint32_t as_ty = as_types.count(asid) ? as_types[asid] : kSnapAsTypeGeneric;
                const uint64_t ser_sz = q_sizes[qi];
                if (!snap_as_serialization_size_valid(true, as_sz, ser_sz)) {
                    if (logged_skips < 16ull) {
                        fprintf(stderr, "[smrast_replay --snapshot] skipping aliased/corrupt AS id=0x%llx ser_size=%llu as_size=%llu\n",
                                (unsigned long long)asid, (unsigned long long)ser_sz, (unsigned long long)as_sz);
                    }
                    ++logged_skips;
                    ++skipped_as_cnt;
                    continue;
                }
                valid_work.push_back({asid, q_handles[qi], as_sz, as_ty, ser_sz, 0ull});
            }
        }

        auto validate_and_write = [&](const ReplayAsSerWork& w, const uint8_t* ptr) -> bool {
            SnapAsSerializedHeader sh{};
            const SnapAsBlobRejectReason rr = snap_validate_as_serialized_blob(
                ptr, w.ser_sz, w.as_size, w.as_type, has_driver_uuid ? driver_uuid : nullptr, &sh);
            if (rr != SnapAsBlobRejectReason::Ok) {
                if (logged_skips < 16ull) {
                    fprintf(stderr, "[smrast_replay --snapshot] skipping invalid serialized AS id=0x%llx reason=%s ser_size=%llu as_size=%llu\n",
                            (unsigned long long)w.asid, snap_as_blob_reject_str(rr),
                            (unsigned long long)w.ser_sz, (unsigned long long)w.as_size);
                }
                ++logged_skips;
                ++skipped_as_cnt;
                return true;
            }
            if (GetDeviceAccelerationStructureCompatibilityKHR) {
                VkAccelerationStructureVersionInfoKHR vi{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_VERSION_INFO_KHR, nullptr, ptr};
                VkAccelerationStructureCompatibilityKHR compat = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
                GetDeviceAccelerationStructureCompatibilityKHR(dev, &vi, &compat);
                if (compat != VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR) {
                    if (logged_skips < 16ull) {
                        fprintf(stderr, "[smrast_replay --snapshot] skipping incompatible serialized AS id=0x%llx compat=%d\n",
                                (unsigned long long)w.asid, (int)compat);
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

        std::vector<ReplayAsSerWork> batch;
        batch.reserve(kSnapAsMaxCopyBatch);
        size_t wi = 0u;
        while (wi < valid_work.size()) {
            if (valid_work[wi].ser_sz > stg.cap || stg.bda == 0ull) {
                const ReplayAsSerWork& w = valid_work[wi++];
                TempStagingBuf big_as_buf;
                if (!big_as_buf.init(this, w.ser_sz, /*prefer_cached=*/true, /*want_bda=*/true, err_out)) return false;
                if (big_as_buf.bda == 0ull) {
                    if (err_out) *err_out = "failed obtaining BDA for AS serialization buffer";
                    return false;
                }
                if (!run_aux_cb([&](VkCommandBuffer cb) {
                    VkCopyAccelerationStructureToMemoryInfoKHR ci{
                        VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR, nullptr,
                        w.handle, VkDeviceOrHostAddressKHR{big_as_buf.bda}, VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR};
                    CmdCopyAccelerationStructureToMemoryKHR(cb, &ci);
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                       VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                                       VK_ACCESS_HOST_READ_BIT};
                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_HOST_BIT, 0, 1u, &mb, 0, nullptr, 0, nullptr);
                })) {
                    if (err_out) *err_out = "CmdCopyAccelerationStructureToMemoryKHR failed for as_id=" + std::to_string(w.asid);
                    return false;
                }
                big_as_buf.invalidate(0ull, w.ser_sz);
                if (!validate_and_write(w, big_as_buf.ptr)) return false;
                continue;
            }

            batch.clear();
            uint64_t cursor = 0ull;
            while (wi < valid_work.size() && batch.size() < kSnapAsMaxCopyBatch) {
                const uint64_t aligned = (cursor + 255ull) & ~255ull;
                if (aligned + valid_work[wi].ser_sz > stg.cap) break;
                ReplayAsSerWork item = valid_work[wi++];
                item.stg_off = aligned;
                cursor = aligned + item.ser_sz;
                batch.push_back(item);
            }
            if (!run_aux_cb([&](VkCommandBuffer cb) {
                for (const auto& item : batch) {
                    VkCopyAccelerationStructureToMemoryInfoKHR ci{
                        VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR, nullptr,
                        item.handle, VkDeviceOrHostAddressKHR{stg.bda + item.stg_off},
                        VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR};
                    CmdCopyAccelerationStructureToMemoryKHR(cb, &ci);
                }
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                                   VK_ACCESS_HOST_READ_BIT};
                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_HOST_BIT, 0, 1u, &mb, 0, nullptr, 0, nullptr);
            })) {
                if (err_out) *err_out = "CmdCopyAccelerationStructureToMemoryKHR batch failed (first as_id=" + std::to_string(batch.front().asid) + ")";
                return false;
            }
            stg.invalidate(0ull, cursor);
            for (const auto& item : batch) {
                if (!validate_and_write(item, stg.ptr + item.stg_off)) return false;
            }
        }
        if (dedup_dropped_as > 0ull || skipped_as_cnt > 0ull) {
            fprintf(stderr, "[smrast_replay --snapshot] Section 12 AS export: saved=%llu dedup_dropped=%llu invalid_skipped=%llu\n",
                    (unsigned long long)saved_as_cnt, (unsigned long long)dedup_dropped_as,
                    (unsigned long long)skipped_as_cnt);
        }
    }
#endif

    // 13. Write SEC_QUERY_STATE (exact bit-for-bit results for all available written queries across live VkQueryPools)
    uint64_t saved_qpool_slots = 0ull;
    {
        struct SavedPool {
            uint64_t qid = 0ull;
            uint32_t qtype = 0u;
            uint32_t pstats = 0u;
            uint32_t vals_per_slot = 0u;
            std::vector<uint32_t> slot_indices;
            std::vector<uint64_t> values;
        };
        std::vector<uint64_t> sorted_qids;
        sorted_qids.reserve(qpools.size());
        for (const auto& kv : qpools) {
            if (kv.second != VK_NULL_HANDLE && qpool_dirty.has_pool_dirty(kv.first)) sorted_qids.push_back(kv.first);
        }
        std::sort(sorted_qids.begin(), sorted_qids.end());

        std::vector<SavedPool> saved_pools;
        for (uint64_t qid : sorted_qids) {
            auto mit = qpool_metas.find(qid);
            if (mit == qpool_metas.end() || mit->second.count == 0u) continue;
            const auto& meta = mit->second;
            const auto dit = snap_qpool_deferred_reset.find(qid);
            const std::unordered_set<uint32_t>* def_set = (dit != snap_qpool_deferred_reset.end()) ? &dit->second : nullptr;

            // Collect contiguous runs of non-deferred dirty queries
            std::vector<std::pair<uint32_t, uint32_t>> runs;
            uint32_t q = 0u;
            while (q < meta.count) {
                if (qpool_dirty.is_dirty(qid, q) && (!def_set || def_set->count(q) == 0u)) {
                    const uint32_t r0 = q++;
                    while (q < meta.count && qpool_dirty.is_dirty(qid, q) && (!def_set || def_set->count(q) == 0u)) q++;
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
            if (!GetQueryPoolResults) {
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
            VkQueryPool qp = qpools[qid];

            for (const auto& r : runs) {
                tmp.assign(static_cast<size_t>(r.second) * stride_u64, 0ull);
                const VkResult qr = GetQueryPoolResults(
                    dev, qp, r.first, r.second,
                    tmp.size() * sizeof(uint64_t), tmp.data(), stride_bytes,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
                if (qr != VK_SUCCESS && qr != VK_NOT_READY) {
                    if (err_out) *err_out = "vkGetQueryPoolResults failed (rc=" + std::to_string((int)qr) +
                                            ") during snapshot export for qid=" + std::to_string(qid);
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

    stg.destroy();
    std::string sha_hex;
    if (!writer.finish(sha_hex, err_out)) return false;
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("[smrast_replay --snapshot] SAVED %s (fid=%llu, init_chunks=%u, wall=%.1fms, raw=%.1fMB -> disk=%.1fMB [%.2fx], "
           "nodes=%llu, mem=%.1fMB[zero=%.1fMB,%llu chunks], img=%.1fMB[zero=%.1fMB,%llu subres], ds_slots=%llu[pruned=%llu], as=%zu, qslots=%llu, sha256=%.16s)\n",
           path.c_str(), (unsigned long long)fid, init_chunk_count, wall_ms,
           (double)writer.total_raw_bytes() / (1024.0 * 1024.0),
           (double)writer.total_disk_bytes() / (1024.0 * 1024.0),
           writer.total_disk_bytes() ? ((double)writer.total_raw_bytes() / (double)writer.total_disk_bytes()) : 1.0,
           (unsigned long long)retained_nodes,
           (double)mem_total_bytes / (1024.0 * 1024.0), (double)mem_zero_bytes / (1024.0 * 1024.0), (unsigned long long)mem_chunks_written,
           (double)img_total_bytes / (1024.0 * 1024.0), (double)img_zero_bytes / (1024.0 * 1024.0), (unsigned long long)img_subres_written,
           (unsigned long long)live_ds_slots, (unsigned long long)pruned_ds_slots,
           (size_t)saved_as_cnt, (unsigned long long)saved_qpool_slots, sha_hex.c_str());
    fflush(stdout);
    return true;
}

bool VkReplayEngine::restore_init_snapshot(const std::string& path, const std::string& pool_dir,
                                           const ZstdDec& zstd, uint64_t& out_fid, std::string* err_out,
                                           bool* out_is_mid_session) {
    const auto t0 = std::chrono::steady_clock::now();
    // 1. Fast header check BEFORE reading gigabytes or mutating device state
    SnapshotHeader hdr{};
    if (!inspect_replay_snapshot_header(path, hdr, err_out)) return false;
    const bool is_mid_session = is_mid_session_snapshot_header(hdr);
    if (out_is_mid_session) *out_is_mid_session = is_mid_session;
    if (!is_mid_session && !trace_content_sha256.empty() && !hdr.trace_digest_sha256.empty() &&
        hdr.trace_digest_sha256 != trace_content_sha256) {
        if (err_out) {
            *err_out = "snapshot trace_digest mismatch (snap=" + hdr.trace_digest_sha256 +
                       " current=" + trace_content_sha256 + ")";
        }
        return false;
    }
    const std::string cur_icd_kind = caps.is_sw_icd ? "sw" : "hw";
    if (hdr.icd_kind != cur_icd_kind) {
        if (err_out) *err_out = "snapshot icd_kind mismatch (snap=" + hdr.icd_kind + " current=" + cur_icd_kind + ")";
        return false;
    }
    if (!device_uuid_hex.empty() && !hdr.device_uuid_hex.empty() && hdr.device_uuid_hex != device_uuid_hex) {
        const bool same_model_mid_snap = is_mid_session && !gpu_name.empty() && !hdr.gpu_name.empty() && hdr.gpu_name == gpu_name;
        if (same_model_mid_snap) {
            printf("[smrast_replay --snapshot] INFO: cross-board same-GPU mid-session replay (gpu='%s', snap_uuid=%.16s.. current_uuid=%.16s..)\n",
                   gpu_name.c_str(), hdr.device_uuid_hex.c_str(), device_uuid_hex.c_str());
        } else {
            if (err_out) {
                *err_out = "snapshot device_uuid mismatch (snap=" + hdr.device_uuid_hex +
                           " current=" + device_uuid_hex + ")";
            }
            return false;
        }
    }
    if ((!driver_version_str.empty() && !hdr.driver_version_str.empty() &&
         hdr.driver_version_str != driver_version_str) ||
        (driver_version != 0u && hdr.driver_version != 0u && hdr.driver_version != driver_version)) {
        if (err_out) {
            *err_out = "snapshot driver_version mismatch (snap=" +
                       (!hdr.driver_version_str.empty() ? hdr.driver_version_str : std::to_string(hdr.driver_version)) +
                       " current=" +
                       (!driver_version_str.empty() ? driver_version_str : std::to_string(driver_version)) + ")";
        }
        return false;
    }

    // Resolve effective pool directory (supporting <clip_dir>/pool and shared <clip_dir>/../pool fallback)
    const std::string eff_pool_dir = resolve_snapshot_pool_dir(pool_dir, path);
    std::string obj_pool_dir = eff_pool_dir;
    {
        auto dir_has_spv = [](const std::string& dpath) -> bool {
            DIR* d = opendir(dpath.c_str());
            if (!d) return false;
            bool found = false;
            while (auto* e = readdir(d)) {
                const char* nm = e->d_name;
                if (strstr(nm, ".spv") != nullptr) { found = true; break; }
            }
            closedir(d);
            return found;
        };
        const size_t sl = path.find_last_of('/');
        const std::string snap_dir = (sl == std::string::npos) ? std::string(".") : ((sl == 0u) ? std::string("/") : path.substr(0u, sl));
        const std::string parent_pool = snap_dir + "/../pool";
        struct stat pst{};
        if (stat(parent_pool.c_str(), &pst) == 0 && S_ISDIR(pst.st_mode) &&
            !dir_has_spv(eff_pool_dir) && dir_has_spv(parent_pool)) {
            char rb[PATH_MAX]{};
            obj_pool_dir = (realpath(parent_pool.c_str(), rb) != nullptr) ? std::string(rb) : parent_pool;
        }
    }

    // 2. Full streaming SHA-256 pre-verification (100% atomic fail-closed before touching GPU!)
    const auto tv0 = std::chrono::steady_clock::now();
    if (!verify_replay_snapshot_file(path, hdr, err_out)) return false;
    const double verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
    double objs_ms = 0.0, dscs_ms = 0.0, mem_ms = 0.0, img_ms = 0.0;

    // 3. Open streaming reader
    SnapshotReader reader;
    SnapshotHeader hdr2{};
    if (!reader.open(path, zstd, hdr2, err_out)) return false;

    struct RestoreGuard {
        bool& flag;
        std::unordered_map<uint64_t, VkBuffer> temp_aliases;
        VkReplayEngine* eng = nullptr;
        ~RestoreGuard() {
            flag = false;
            if (eng && eng->DestroyBuffer) {
                for (auto& kv : temp_aliases) {
                    if (kv.second) eng->DestroyBuffer(eng->dev, kv.second, nullptr);
                }
            }
        }
    } rguard{restoring_snapshot, {}, this};
    restoring_snapshot = true;

    VkResult last_aux_rc = VK_SUCCESS;
    auto run_aux_cb = [&](auto&& record_fn) -> bool {
        last_aux_rc = ResetCommandBuffer(aux_cb, 0);
        if (last_aux_rc != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        last_aux_rc = BeginCommandBuffer(aux_cb, &bi);
        if (last_aux_rc != VK_SUCCESS) return false;
        record_fn(aux_cb);
        last_aux_rc = EndCommandBuffer(aux_cb);
        if (last_aux_rc != VK_SUCCESS) return false;
        last_aux_rc = submit_aux_cb_wait(q);
        return last_aux_rc == VK_SUCCESS;
    };

    TempStagingBuf stg;
    bool stg_ready = false;
    auto ensure_stg = [&](bool want_bda) -> bool {
        if (stg_ready && (!want_bda || stg.bda != 0ull)) return true;
        stg.destroy();
        if (!stg.init(this, kSnapStagingBytes, /*prefer_cached=*/false, want_bda, err_out)) return false;
        stg_ready = true;
        return true;
    };

    auto get_dst_mem_alias = [&](uint64_t mid) -> VkBuffer {
        auto dbit = mem_ded_buf_id.find(mid);
        if (dbit != mem_ded_buf_id.end()) {
            return lookup(bufs, dbit->second);
        }
        auto it = rguard.temp_aliases.find(mid);
        if (it != rguard.temp_aliases.end()) return it->second;
        auto mit = mems.find(mid);
        auto sit = mem_sizes.find(mid);
        auto tit = mem_mtis.find(mid);
        if (mit == mems.end() || sit == mem_sizes.end() || tit == mem_mtis.end() || sit->second == 0ull) {
            return VK_NULL_HANDLE;
        }
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sit->second,
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        VkBuffer ab = VK_NULL_HANDLE;
        if (CreateBuffer(dev, &bci, nullptr, &ab) == VK_SUCCESS && ab) {
            VkMemoryRequirements mr{};
            GetBufferMemoryRequirements(dev, ab, &mr);
            if ((mr.memoryTypeBits & (1u << tit->second)) && mr.size <= sit->second &&
                BindBufferMemory(dev, ab, mit->second, 0) == VK_SUCCESS) {
                rguard.temp_aliases[mid] = ab;
                return ab;
            }
            DestroyBuffer(dev, ab, nullptr);
        }
        return VK_NULL_HANDLE;
    };

    std::vector<SnapImgLayoutEntry> target_layouts;
    bool layouts_transitioned_to_dst = false;
    bool layouts_finalized = false;

    struct MsaaRestoreTarget {
        uint64_t iid = 0ull;
        VkImage msaa_im = VK_NULL_HANDLE;
        ImgMeta meta{};
        Temp1xImg tmp_a0; // color or depth
        Temp1xImg tmp_a1; // stencil (R8_UINT)
        std::vector<bool> act_a0;
        std::vector<bool> act_a1;
    };
    std::unordered_map<uint64_t, MsaaRestoreTarget> msaa_restore_targets;
    MsaaTransferCtx msaa_res_ctx;

    // Batched image upload state
    struct ImgUpJob {
        VkImage im = VK_NULL_HANDLE;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t mip = 0u, layer = 0u;
        uint32_t w = 0u, y_off = 0u, y_cnt = 0u, z_off = 0u, z_cnt = 1u;
        uint64_t stg_off = 0ull;
    };
    std::vector<ImgUpJob> img_up_batch;
    uint64_t img_up_cursor = 0ull;

    auto flush_img_up_batch = [&]() -> bool {
        if (img_up_batch.empty()) return true;
        stg.flush(0ull, img_up_cursor);
        if (!run_aux_cb([&](VkCommandBuffer cb) {
            for (const auto& j : img_up_batch) {
                VkBufferImageCopy reg{};
                reg.bufferOffset = j.stg_off;
                reg.imageSubresource = {j.aspect, j.mip, j.layer, 1u};
                reg.imageOffset = {0, static_cast<int32_t>(j.y_off), static_cast<int32_t>(j.z_off)};
                reg.imageExtent = {j.w, j.y_cnt, j.z_cnt};
                CmdCopyBufferToImage(cb, stg.buf, j.im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &reg);
            }
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, 1u, &mb, 0, nullptr, 0, nullptr);
        })) {
            if (err_out) *err_out = "GPU image upload failed during snapshot restore";
            return false;
        }
        img_up_batch.clear();
        img_up_cursor = 0ull;
        return true;
    };

    auto finalize_image_layouts = [&]() -> bool {
        if (layouts_finalized || !layouts_transitioned_to_dst) return true;
        if (!flush_img_up_batch()) return false;

        // Restore any MSAA images from their staged 1x per-sample slices via sample-rate shading!
        if (!msaa_restore_targets.empty()) {
            if (!has_sample_rate_shading) {
                if (err_out) *err_out = "fail-closed: device lacks sampleRateShading required for bit-exact MSAA snapshot restore";
                return false;
            }
            if (!msaa_res_ctx.ensure_init(this, err_out)) return false;
            std::vector<uint64_t> mkeys;
            mkeys.reserve(msaa_restore_targets.size());
            for (const auto& kv : msaa_restore_targets) mkeys.push_back(kv.first);
            std::sort(mkeys.begin(), mkeys.end());
            for (uint64_t iid : mkeys) {
                auto& mt = msaa_restore_targets[iid];
                const uint32_t L = std::max(1u, mt.meta.layers);
                if (!msaa_res_ctx.restore_msaa_image(
                        mt.msaa_im, std::max(1u, mt.meta.w), std::max(1u, mt.meta.h), L, mt.meta.samples,
                        mt.meta.fmt,
                        mt.tmp_a0.im ? &mt.tmp_a0 : nullptr, mt.act_a0,
                        mt.tmp_a1.im ? &mt.tmp_a1 : nullptr, mt.act_a1,
                        run_aux_cb, err_out)) {
                    return false;
                }
                mt.tmp_a0.destroy();
                mt.tmp_a1.destroy();
            }
        }

        // Group layout entries by (img_id, mip, layer) so combined DEPTH|STENCIL with same final layout emit ONE barrier!
        struct LKey {
            uint64_t iid;
            uint32_t mip;
            uint32_t lay;
            bool operator<(const LKey& o) const noexcept {
                if (iid != o.iid) return iid < o.iid;
                if (mip != o.mip) return mip < o.mip;
                return lay < o.lay;
            }
        };
        struct LVal {
            bool has_a0 = false, has_a1 = false;
            VkImageAspectFlags asp0 = 0u;
            VkImageLayout lay0 = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImageLayout lay1 = VK_IMAGE_LAYOUT_UNDEFINED;
        };
        std::map<LKey, LVal> grouped;
        for (const auto& le : target_layouts) {
            auto& gv = grouped[{le.img_id, le.mip, le.layer}];
            if (le.aspect_mask == VK_IMAGE_ASPECT_STENCIL_BIT) {
                gv.has_a1 = true;
                gv.lay1 = static_cast<VkImageLayout>(le.vk_layout);
            } else {
                gv.has_a0 = true;
                gv.asp0 = static_cast<VkImageAspectFlags>(le.aspect_mask);
                gv.lay0 = static_cast<VkImageLayout>(le.vk_layout);
            }
        }

        std::vector<VkImageMemoryBarrier> bars;
        bars.reserve(grouped.size());
        for (const auto& kv : grouped) {
            VkImage im = lookup(imgs, kv.first.iid);
            auto mit = img_metas.find(kv.first.iid);
            if (!im || mit == img_metas.end()) continue;
            const uint32_t bm = (kv.first.mip == UINT32_MAX) ? 0u : kv.first.mip;
            const uint32_t lc = (kv.first.mip == UINT32_MAX) ? std::max(1u, mit->second.mips) : 1u;
            const uint32_t bl = (kv.first.lay == UINT32_MAX) ? 0u : kv.first.lay;
            const uint32_t ac = (kv.first.lay == UINT32_MAX)
                ? ((mit->second.image_type == VK_IMAGE_TYPE_3D) ? 1u : std::max(1u, mit->second.layers))
                : 1u;
            const auto& gv = kv.second;
            const bool is_msaa = (mit->second.samples > 1u);
            const SnapMsaaClass mc_fin = is_msaa ? snap_vk_format_msaa_class(mit->second.fmt) : SnapMsaaClass::Unsupported;
            const bool is_msaa_ds = (mc_fin == SnapMsaaClass::DepthOnly || mc_fin == SnapMsaaClass::StencilOnly || mc_fin == SnapMsaaClass::DepthStencil);
            const VkImageLayout src_lay = is_msaa
                ? (is_msaa_ds ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
                : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            const VkAccessFlags src_acc = is_msaa
                ? (is_msaa_ds ? static_cast<VkAccessFlags>(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                              : static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT))
                : static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_WRITE_BIT);
            auto emit_bar = [&](VkImageAspectFlags asp, VkImageLayout target) {
                VkImageSubresourceRange srr{asp, bm, lc, bl, ac};
                set_img_layout_range(im, srr, target);
                if (target != src_lay) {
                    bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                    src_acc, snap_access_for_layout(target, false),
                                    src_lay, target,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr});
                }
            };
            if (gv.has_a0 && gv.has_a1 && gv.lay0 == gv.lay1) {
                emit_bar(gv.asp0 | VK_IMAGE_ASPECT_STENCIL_BIT, gv.lay0);
            } else {
                if (gv.has_a0) emit_bar(gv.asp0, gv.lay0);
                if (gv.has_a1) emit_bar(VK_IMAGE_ASPECT_STENCIL_BIT, gv.lay1);
            }
        }
        if (!bars.empty()) {
            const VkPipelineStageFlags src_stg = msaa_restore_targets.empty()
                ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TRANSFER_BIT)
                : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TRANSFER_BIT |
                                                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);
            if (!run_aux_cb([&](VkCommandBuffer cb) {
                CmdPipelineBarrier(cb, src_stg, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   0, 0, nullptr, 0, nullptr,
                                   static_cast<uint32_t>(bars.size()), bars.data());
            })) {
                if (err_out) *err_out = "failed final image layout transition barrier during snapshot restore";
                return false;
            }
        }
        msaa_restore_targets.clear();
        layouts_finalized = true;
        return true;
    };

    SnapshotSectionView sec;
    bool eof = false;
    uint64_t restored_mem_chunks = 0ull, restored_img_subres = 0ull, restored_as_cnt = 0ull;
    uint64_t skipped_as_restore_cnt = 0ull, relocated_tlas_ptrs = 0ull;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    struct AsUpJob {
        uint64_t asid = 0ull;
        VkAccelerationStructureKHR las = VK_NULL_HANDLE;
        uint64_t stg_off = 0ull;
    };
    std::vector<AsUpJob> as_up_batch;
    uint64_t as_up_cursor = 0ull;
    bool as_up_has_blas = false;

    auto flush_as_up_batch = [&]() -> bool {
        if (as_up_batch.empty()) return true;
        stg.flush(0ull, as_up_cursor);
        const uint64_t base_bda = stg.bda;
        if (!run_aux_cb([&](VkCommandBuffer cb) {
            for (const auto& j : as_up_batch) {
                VkCopyMemoryToAccelerationStructureInfoKHR ci{
                    VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR, nullptr,
                    VkDeviceOrHostAddressConstKHR{base_bda + j.stg_off}, j.las,
                    VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR};
                CmdCopyMemoryToAccelerationStructureKHR(cb, &ci);
            }
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                               VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT |
                               VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR};
            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1u, &mb, 0, nullptr, 0, nullptr);
        })) {
            if (err_out) {
                *err_out = "CmdCopyMemoryToAccelerationStructureKHR failed for as_id=" +
                           std::to_string(as_up_batch.front().asid) +
                           " (batch=" + std::to_string(as_up_batch.size()) +
                           ", vk_rc=" + std::to_string((int)last_aux_rc) + ")";
            }
            return false;
        }
        restored_as_cnt += static_cast<uint64_t>(as_up_batch.size());
        as_up_batch.clear();
        as_up_cursor = 0ull;
        as_up_has_blas = false;
        return true;
    };
#else
    auto flush_as_up_batch = [&]() -> bool { return true; };
#endif

    while (!eof) {
        if (!reader.next_section(sec, eof, err_out)) return false;
        if (sec.tag == kSnapSecEnd) {
            if (!finalize_image_layouts()) return false;
            break;
        }
        switch (sec.tag) {
            case kSnapSecObjStream: {
                const auto ts0 = std::chrono::steady_clock::now();
                struct TmG { double& dst; std::chrono::steady_clock::time_point t; ~TmG() { dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); } } tmg{objs_ms, ts0};
                Cursor oc{sec.data.data(), sec.data.size(), 0u, true};
                size_t dummy_r = 0u;
                if (!exec_stream(oc, obj_pool_dir, zstd, "", 0ull, dummy_r)) {
                    if (err_out) *err_out = "failed executing snapshot object creation stream";
                    return false;
                }
                if (stat_mem_fail > 0u || stat_buf_fail > 0u || stat_img_fail > 0u || stat_dsl_fail > 0u) {
                    if (err_out) {
                        *err_out = "snapshot object recreation failed (mem_fail=" + std::to_string(stat_mem_fail) +
                                   " buf_fail=" + std::to_string(stat_buf_fail) +
                                   " img_fail=" + std::to_string(stat_img_fail) +
                                   " dsl_fail=" + std::to_string(stat_dsl_fail) + ")";
                    }
                    return false;
                }
                break;
            }
            case kSnapSecSyncState: {
                PodRd r{sec.data.data(), sec.data.size(), 0u};
                uint32_t sc = 0u;
                if (!r.u32(sc)) { if (err_out) *err_out = "truncated SYNC section"; return false; }
                for (uint32_t i = 0u; i < sc; ++i) {
                    uint64_t sid = 0ull, tval = 0ull;
                    uint8_t is_tl = 0u, bsig = 0u;
                    if (!r.u64(sid) || !r.u8(is_tl) || !r.u8(bsig) || !r.u64(tval)) {
                        if (err_out) *err_out = "truncated semaphore entry in SYNC section";
                        return false;
                    }
                    VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr,
                        is_tl ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY, is_tl ? tval : 0ull};
                    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                        is_tl ? (const void*)&stci : nullptr, 0};
                    VkSemaphore s = VK_NULL_HANDLE;
                    if (!CreateSemaphore || CreateSemaphore(dev, &sci, nullptr, &s) != VK_SUCCESS || !s) {
                        if (err_out) *err_out = "failed recreating semaphore sid=" + std::to_string(sid);
                        return false;
                    }
                    sems[sid] = s;
                    sem_is_timeline[sid] = (is_tl != 0u);
                    bin_sem_gpu_signaled.erase(sid);
                    dag_tracker.on_create_semaphore(sid, is_tl != 0u, is_tl ? tval : 0ull);
                    mq_reorderer.on_create_semaphore(sid, is_tl != 0u, is_tl ? tval : 0ull);
                    if (!is_tl) {
                        if (tval > 0ull) mq_reorderer.set_binary_tokens(sid, static_cast<uint32_t>(tval));
                        if (bsig != 0u) {
                            dag_tracker.on_binary_signal(sid);
                            if (tval == 0ull) mq_reorderer.set_binary_tokens(sid, 1u);
                            if (!schedule_single_queue) signal_binary_sem_gpu(sid, 0u);
                        }
                    }
                }
                seen_mq = (hdr.seen_mq != 0u);
                seen_compiled_hint = (hdr.seen_compiled_hint != 0u);
                cur_frame_safe_depth = hdr.cur_frame_safe_depth;
                break;
            }
            case kSnapSecSparseBinds: {
                PodRd r{sec.data.data(), sec.data.size(), 0u};
                uint32_t bbc = 0u, ioc = 0u, ibc = 0u;
                if (!r.u32(bbc)) { if (err_out) *err_out = "truncated SPRS section"; return false; }
                std::vector<VkSparseBufferMemoryBindInfo> sbb_infos;
                std::vector<std::vector<VkSparseMemoryBind>> sbb_vecs(bbc);
                for (uint32_t i = 0u; i < bbc; ++i) {
                    uint64_t bid = 0ull; uint32_t cnt = 0u;
                    if (!r.u64(bid) || !r.u32(cnt)) { if (err_out) *err_out = "truncated SPRS buf"; return false; }
                    VkBuffer lb = lookup(bufs, bid);
                    sbb_vecs[i].resize(cnt);
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        uint64_t mid = 0ull; uint32_t fl = 0u;
                        if (!r.u64(sbb_vecs[i][k].resourceOffset) || !r.u64(sbb_vecs[i][k].size) ||
                            !r.u64(mid) || !r.u64(sbb_vecs[i][k].memoryOffset) || !r.u32(fl)) {
                            if (err_out) *err_out = "truncated SPRS buf bind";
                            return false;
                        }
                        sbb_vecs[i][k].memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                        sbb_vecs[i][k].flags = static_cast<VkSparseMemoryBindFlags>(fl);
                    }
                    if (lb && cnt > 0u) sbb_infos.push_back({lb, cnt, sbb_vecs[i].data()});
                }
                if (!r.u32(ioc)) { if (err_out) *err_out = "truncated SPRS ioc"; return false; }
                std::vector<VkSparseImageOpaqueMemoryBindInfo> sio_infos;
                std::vector<std::vector<VkSparseMemoryBind>> sio_vecs(ioc);
                for (uint32_t i = 0u; i < ioc; ++i) {
                    uint64_t iid = 0ull; uint32_t cnt = 0u;
                    if (!r.u64(iid) || !r.u32(cnt)) { if (err_out) *err_out = "truncated SPRS io"; return false; }
                    VkImage li = lookup(imgs, iid);
                    sio_vecs[i].resize(cnt);
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        uint64_t mid = 0ull; uint32_t fl = 0u;
                        if (!r.u64(sio_vecs[i][k].resourceOffset) || !r.u64(sio_vecs[i][k].size) ||
                            !r.u64(mid) || !r.u64(sio_vecs[i][k].memoryOffset) || !r.u32(fl)) {
                            if (err_out) *err_out = "truncated SPRS io bind";
                            return false;
                        }
                        sio_vecs[i][k].memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                        sio_vecs[i][k].flags = static_cast<VkSparseMemoryBindFlags>(fl);
                    }
                    if (li && cnt > 0u) sio_infos.push_back({li, cnt, sio_vecs[i].data()});
                }
                if (!r.u32(ibc)) { if (err_out) *err_out = "truncated SPRS ibc"; return false; }
                std::vector<VkSparseImageMemoryBindInfo> sib_infos;
                std::vector<std::vector<VkSparseImageMemoryBind>> sib_vecs(ibc);
                for (uint32_t i = 0u; i < ibc; ++i) {
                    uint64_t iid = 0ull; uint32_t cnt = 0u;
                    if (!r.u64(iid) || !r.u32(cnt)) { if (err_out) *err_out = "truncated SPRS ib"; return false; }
                    VkImage li = lookup(imgs, iid);
                    sib_vecs[i].resize(cnt);
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        uint64_t mid = 0ull; uint32_t fl = 0u;
                        if (!r.pod(sib_vecs[i][k].subresource) || !r.pod(sib_vecs[i][k].offset) ||
                            !r.pod(sib_vecs[i][k].extent) || !r.u64(mid) ||
                            !r.u64(sib_vecs[i][k].memoryOffset) || !r.u32(fl)) {
                            if (err_out) *err_out = "truncated SPRS ib bind";
                            return false;
                        }
                        sib_vecs[i][k].memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                        sib_vecs[i][k].flags = static_cast<VkSparseMemoryBindFlags>(fl);
                    }
                    if (li && cnt > 0u) sib_infos.push_back({li, cnt, sib_vecs[i].data()});
                }
                if (!sbb_infos.empty() || !sio_infos.empty() || !sib_infos.empty()) {
                    if (!QueueBindSparse) {
                        if (err_out) *err_out = "snapshot requires vkQueueBindSparse but device lacks it";
                        return false;
                    }
                    VkBindSparseInfo bsi{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
                    bsi.bufferBindCount = static_cast<uint32_t>(sbb_infos.size());
                    bsi.pBufferBinds = sbb_infos.empty() ? nullptr : sbb_infos.data();
                    bsi.imageOpaqueBindCount = static_cast<uint32_t>(sio_infos.size());
                    bsi.pImageOpaqueBinds = sio_infos.empty() ? nullptr : sio_infos.data();
                    bsi.imageBindCount = static_cast<uint32_t>(sib_infos.size());
                    bsi.pImageBinds = sib_infos.empty() ? nullptr : sib_infos.data();
                    if (QueueBindSparse(q, 1u, &bsi, VK_NULL_HANDLE) != VK_SUCCESS || QueueWaitIdle(q) != VK_SUCCESS) {
                        if (err_out) *err_out = "vkQueueBindSparse failed during snapshot restore";
                        return false;
                    }
                    stat_sparse_binds++;
                }
                break;
            }
            case kSnapSecBdaVerify: {
                PodRd r{sec.data.data(), sec.data.size(), 0u};
                uint32_t cnt = 0u;
                if (!r.u32(cnt)) { if (err_out) *err_out = "truncated BDAV section"; return false; }
                for (uint32_t i = 0u; i < cnt; ++i) {
                    uint8_t is_as = 0u;
                    uint64_t oid = 0ull, rec_bda = 0ull, save_bda = 0ull, sz = 0ull;
                    if (!r.u8(is_as) || !r.u64(oid) || !r.u64(rec_bda) || !r.u64(save_bda) || !r.u64(sz)) {
                        if (err_out) *err_out = "truncated BDAV entry";
                        return false;
                    }
                    uint64_t cur_bda = 0ull;
                    if (is_as == 0u) {
                        VkBuffer b = lookup(bufs, oid);
                        if (b && GetBufferDeviceAddress) {
                            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b};
                            cur_bda = GetBufferDeviceAddress(dev, &ai);
                        }
                    } else {
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                        VkAccelerationStructureKHR a = lookup(asses, oid);
                        if (a && GetAccelerationStructureDeviceAddressKHR) {
                            VkAccelerationStructureDeviceAddressInfoKHR ai{
                                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, a};
                            cur_bda = GetAccelerationStructureDeviceAddressKHR(dev, &ai);
                        }
#endif
                    }
                    if (save_bda != 0ull && cur_bda == 0ull) {
                        if (err_out) {
                            char msg[256];
                            snprintf(msg, sizeof(msg),
                                     "snapshot BDA object missing or zero address (%s id=0x%llx save_bda=0x%llx)",
                                     is_as ? "AS" : "buf", (unsigned long long)oid,
                                     (unsigned long long)save_bda);
                            *err_out = msg;
                        }
                        return false;
                    }
                    if (cur_bda != save_bda) {
                        if (is_mid_session && sz > 0ull) {
                            register_bda(save_bda, sz, cur_bda);
                            if (rec_bda != 0ull && rec_bda != save_bda) {
                                register_bda(rec_bda, sz, cur_bda);
                            }
                            stat_bda_reloc++;
                            if (stat_bda_reloc <= 8u) {
                                printf("[smrast_replay --snapshot] Mid-session BDA relocated (%s id=0x%llx 0x%llx -> 0x%llx, sz=%llu)\n",
                                       is_as ? "AS" : "buf", (unsigned long long)oid,
                                       (unsigned long long)save_bda, (unsigned long long)cur_bda,
                                       (unsigned long long)sz);
                            }
                        } else {
                            if (err_out) {
                                char msg[256];
                                snprintf(msg, sizeof(msg),
                                         "snapshot BDA address mismatch (%s id=0x%llx save_bda=0x%llx live_bda=0x%llx); "
                                         "VA layout changed — regenerate snapshot",
                                         is_as ? "AS" : "buf", (unsigned long long)oid,
                                         (unsigned long long)save_bda, (unsigned long long)cur_bda);
                                *err_out = msg;
                            }
                            return false;
                        }
                    }
                }
                break;
            }
            case kSnapSecDsStream: {
                const auto ts0 = std::chrono::steady_clock::now();
                struct TmG { double& dst; std::chrono::steady_clock::time_point t; ~TmG() { dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); } } tmg{dscs_ms, ts0};
                if (!sec.data.empty()) {
                    Cursor dc{sec.data.data(), sec.data.size(), 0u, true};
                    size_t dummy_r = 0u;
                    if (!exec_stream(dc, eff_pool_dir, zstd, "", 0ull, dummy_r)) {
                        if (err_out) *err_out = "failed restoring descriptor set bindings from snapshot";
                        return false;
                    }
                }
                break;
            }
            case kSnapSecMemChunk: {
                const auto ts0 = std::chrono::steady_clock::now();
                struct TmG { double& dst; std::chrono::steady_clock::time_point t; ~TmG() { dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); } } tmg{mem_ms, ts0};
                PodRd pr{sec.prefix.data(), sec.prefix.size(), 0u};
                uint8_t tk = 0u;
                uint64_t oid = 0ull, off = 0ull, len = 0ull, sh_len = 0ull;
                uint32_t mflags = 0u;
                if (!pr.u8(tk) || !pr.u64(oid) || !pr.u64(off) || !pr.u64(len) ||
                    !pr.u32(mflags) || !pr.u64(sh_len) || len != sec.data_raw_len) {
                    if (err_out) *err_out = "malformed MEMC prefix";
                    return false;
                }
                restored_mem_chunks++;
                if (tk == kSnapMemTargetShadowOnly) {
                    auto& sh = mem_shadows[oid];
                    if (sh.size() < static_cast<size_t>(sh_len)) sh.resize(static_cast<size_t>(sh_len), 0u);
                    if (off + len <= sh.size()) {
                        if (sec.is_all_zero()) std::memset(sh.data() + off, 0, static_cast<size_t>(len));
                        else std::memcpy(sh.data() + off, sec.data.data(), static_cast<size_t>(len));
                    }
                    break;
                }
                if (tk == kSnapMemTargetWholeMem) {
                    if (!mems.count(oid)) {
                        if (err_out) *err_out = "snapshot MEMC references missing mem_id=" + std::to_string(oid);
                        return false;
                    }
                    if ((mflags & kSnapMemFlagShadowMatches) != 0u && sh_len > 0ull) {
                        auto& sh = mem_shadows[oid];
                        if (sh.size() < static_cast<size_t>(sh_len)) sh.resize(static_cast<size_t>(sh_len), 0u);
                        if (off < sh_len) {
                            const size_t cpy = static_cast<size_t>(std::min<uint64_t>(len, sh_len - off));
                            if (sec.is_all_zero()) std::memset(sh.data() + off, 0, cpy);
                            else std::memcpy(sh.data() + off, sec.data.data(), cpy);
                        }
                    }
                    if (sec.is_all_zero()) {
                        // Only skip zero-fill if ALLOC_MEM actually zero-filled this memory; otherwise explicitly zero it!
                        if (mem_zero_filled.count(oid) == 0u) {
                            auto pit = mapped_ptrs.find(oid);
                            if (pit != mapped_ptrs.end() && pit->second != nullptr) {
                                std::memset(pit->second + off, 0, static_cast<size_t>(len));
                                const uint32_t mti = mem_mtis.count(oid) ? mem_mtis[oid] : 0u;
                                if (mti < mem_props.memoryTypeCount &&
                                    (mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0u &&
                                    FlushMappedMemoryRanges) {
                                    VkMappedMemoryRange mrng{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mems[oid], 0ull, VK_WHOLE_SIZE};
                                    FlushMappedMemoryRanges(dev, 1u, &mrng);
                                }
                            } else {
                                VkBuffer db = get_dst_mem_alias(oid);
                                if (db && (len & ~3ull) > 0ull) {
                                    if (!run_aux_cb([&](VkCommandBuffer cb) {
                                        CmdFillBuffer(cb, db, off, len & ~3ull, 0u);
                                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                           VK_ACCESS_TRANSFER_WRITE_BIT,
                                                           VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                                        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                           0, 1u, &mb, 0, nullptr, 0, nullptr);
                                    })) {
                                        if (err_out) *err_out = "CmdFillBuffer zero-fill failed on ALL_ZERO memory chunk";
                                        return false;
                                    }
                                }
                            }
                        }
                        break;
                    }
                    auto pit = mapped_ptrs.find(oid);
                    if (pit != mapped_ptrs.end() && pit->second != nullptr) {
                        if (is_mid_session && bda_reloc.has_any()) {
                            (void)bda_reloc.copy_and_relocate_bda_bytes(pit->second + off, sec.data.data(), static_cast<size_t>(len));
                        } else {
                            std::memcpy(pit->second + off, sec.data.data(), static_cast<size_t>(len));
                        }
                        const uint32_t mti = mem_mtis.count(oid) ? mem_mtis[oid] : 0u;
                        if (mti < mem_props.memoryTypeCount &&
                            (mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0u &&
                            FlushMappedMemoryRanges) {
                            VkMappedMemoryRange mrng{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mems[oid], 0ull, VK_WHOLE_SIZE};
                            FlushMappedMemoryRanges(dev, 1u, &mrng);
                        }
                    } else {
                        VkBuffer dst_b = get_dst_mem_alias(oid);
                        if (!dst_b) {
                            if (err_out) *err_out = "failed binding TRANSFER_DST alias for mem_id=" + std::to_string(oid);
                            return false;
                        }
                        if (!ensure_stg(false)) return false;
                        if (len > stg.cap) {
                            if (err_out) *err_out = "MEMC chunk exceeds staging buffer capacity";
                            return false;
                        }
                        if (is_mid_session && bda_reloc.has_any()) {
                            (void)bda_reloc.copy_and_relocate_bda_bytes(stg.ptr, sec.data.data(), static_cast<size_t>(len));
                        } else {
                            std::memcpy(stg.ptr, sec.data.data(), static_cast<size_t>(len));
                        }
                        stg.flush(0ull, len);
                        if (!run_aux_cb([&](VkCommandBuffer cb) {
                            VkBufferCopy reg{0ull, off, len};
                            CmdCopyBuffer(cb, stg.buf, dst_b, 1u, &reg);
                            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                               VK_ACCESS_TRANSFER_WRITE_BIT,
                                               VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                               0, 1u, &mb, 0, nullptr, 0, nullptr);
                        })) {
                            if (err_out) *err_out = "GPU memory chunk upload failed";
                            return false;
                        }
                    }
                } else if (tk == kSnapMemTargetBufSlice) {
                    VkBuffer dst_b = lookup(bufs, oid);
                    if (!dst_b) {
                        if (err_out) *err_out = "snapshot MEMC references missing buf_id=" + std::to_string(oid);
                        return false;
                    }
                    if (sec.is_all_zero()) {
                        if ((len & ~3ull) > 0ull) {
                            if (!run_aux_cb([&](VkCommandBuffer cb) {
                                CmdFillBuffer(cb, dst_b, off, len & ~3ull, 0u);
                                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                                                   VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                   0, 1u, &mb, 0, nullptr, 0, nullptr);
                            })) {
                                if (err_out) *err_out = "GPU zero-fill failed on buffer slice";
                                return false;
                            }
                        }
                    } else {
                        if (!ensure_stg(false)) return false;
                        if (len > stg.cap) {
                            if (err_out) *err_out = "MEMC buf slice exceeds staging buffer capacity";
                            return false;
                        }
                        if (is_mid_session && bda_reloc.has_any()) {
                            (void)bda_reloc.copy_and_relocate_bda_bytes(stg.ptr, sec.data.data(), static_cast<size_t>(len));
                        } else {
                            std::memcpy(stg.ptr, sec.data.data(), static_cast<size_t>(len));
                        }
                        stg.flush(0ull, len);
                        if (!run_aux_cb([&](VkCommandBuffer cb) {
                            VkBufferCopy reg{0ull, off, len};
                            CmdCopyBuffer(cb, stg.buf, dst_b, 1u, &reg);
                            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                               VK_ACCESS_TRANSFER_WRITE_BIT,
                                               VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                               0, 1u, &mb, 0, nullptr, 0, nullptr);
                        })) {
                            if (err_out) *err_out = "GPU buffer slice upload failed";
                            return false;
                        }
                    }
                }
                break;
            }
            case kSnapSecImgLayouts: {
                PodRd r{sec.data.data(), sec.data.size(), 0u};
                uint32_t cnt = 0u;
                if (!r.u32(cnt)) { if (err_out) *err_out = "truncated IMLY section"; return false; }
                target_layouts.resize(cnt);
                // Group by (img_id, mip, layer) to combine DEPTH|STENCIL for initial UNDEFINED -> TRANSFER_DST_OPTIMAL!
                struct DKey {
                    uint64_t iid; uint32_t mip; uint32_t lay;
                    bool operator<(const DKey& o) const noexcept {
                        if (iid != o.iid) return iid < o.iid;
                        if (mip != o.mip) return mip < o.mip;
                        return lay < o.lay;
                    }
                };
                std::map<DKey, VkImageAspectFlags> dst_asps;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    auto& le = target_layouts[i];
                    if (!r.u64(le.img_id) || !r.u32(le.aspect_mask) || !r.u32(le.mip) ||
                        !r.u32(le.layer) || !r.u32(le.vk_layout)) {
                        if (err_out) *err_out = "truncated IMLY entry";
                        return false;
                    }
                    dst_asps[{le.img_id, le.mip, le.layer}] |= static_cast<VkImageAspectFlags>(le.aspect_mask);
                }
                std::vector<VkImageMemoryBarrier> pre_bars;
                pre_bars.reserve(dst_asps.size());
                for (const auto& kv : dst_asps) {
                    VkImage im = lookup(imgs, kv.first.iid);
                    auto mit = img_metas.find(kv.first.iid);
                    if (!im || mit == img_metas.end()) {
                        if (err_out) *err_out = "snapshot IMLY references missing img_id=" + std::to_string(kv.first.iid);
                        return false;
                    }
                    const uint32_t bm = (kv.first.mip == UINT32_MAX) ? 0u : kv.first.mip;
                    const uint32_t lc = (kv.first.mip == UINT32_MAX) ? std::max(1u, mit->second.mips) : 1u;
                    const uint32_t bl = (kv.first.lay == UINT32_MAX) ? 0u : kv.first.lay;
                    const uint32_t ac = (kv.first.lay == UINT32_MAX)
                        ? ((mit->second.image_type == VK_IMAGE_TYPE_3D) ? 1u : std::max(1u, mit->second.layers))
                        : 1u;
                    if (mit->second.samples > 1u) {
                        const SnapMsaaClass mc = snap_vk_format_msaa_class(mit->second.fmt);
                        if (mc == SnapMsaaClass::Unsupported) {
                            if (err_out) *err_out = "unsupported MSAA format in snapshot IMLY img_id=" + std::to_string(kv.first.iid);
                            return false;
                        }
                        auto& mt = msaa_restore_targets[kv.first.iid];
                        const uint32_t L = std::max(1u, mit->second.layers);
                        const uint32_t S = mit->second.samples;
                        if (mt.msaa_im == VK_NULL_HANDLE) {
                            mt.iid = kv.first.iid;
                            mt.msaa_im = im;
                            mt.meta = mit->second;
                            mt.act_a0.assign(L, false);
                            mt.act_a1.assign(L, false);
                        }
                        const bool is_ds_fmt = (mc == SnapMsaaClass::DepthOnly || mc == SnapMsaaClass::StencilOnly || mc == SnapMsaaClass::DepthStencil);
                        if ((kv.second & (VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT)) != 0u) {
                            for (uint32_t l = bl; l < bl + ac && l < L; ++l) mt.act_a0[l] = true;
                            if (!mt.tmp_a0.im) {
                                const VkFormat tf = is_ds_fmt ? mit->second.fmt : snap_vk_format_srgb_to_unorm(mit->second.fmt);
                                if (!mt.tmp_a0.init(this, std::max(1u, mit->second.w), std::max(1u, mit->second.h),
                                                    L * S, tf, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, err_out)) {
                                    return false;
                                }
                                const VkImageAspectFlags tasp = is_ds_fmt
                                    ? ((mc == SnapMsaaClass::DepthStencil) ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_DEPTH_BIT)
                                    : VK_IMAGE_ASPECT_COLOR_BIT;
                                pre_bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                    0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, mt.tmp_a0.im,
                                                    {tasp, 0u, 1u, 0u, L * S}});
                            }
                        }
                        if ((kv.second & VK_IMAGE_ASPECT_STENCIL_BIT) != 0u) {
                            for (uint32_t l = bl; l < bl + ac && l < L; ++l) mt.act_a1[l] = true;
                            if (!mt.tmp_a1.im) {
                                if (!mt.tmp_a1.init(this, std::max(1u, mit->second.w), std::max(1u, mit->second.h),
                                                    L * S, VK_FORMAT_R8_UINT, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, err_out)) {
                                    return false;
                                }
                                pre_bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                    0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, mt.tmp_a1.im,
                                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, L * S}});
                            }
                        }
                        continue;
                    }
                    pre_bars.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                        0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                                        {kv.second, bm, lc, bl, ac}});
                }
                if (!pre_bars.empty()) {
                    if (!run_aux_cb([&](VkCommandBuffer cb) {
                        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           0, 0, nullptr, 0, nullptr,
                                           static_cast<uint32_t>(pre_bars.size()), pre_bars.data());
                    })) {
                        if (err_out) *err_out = "failed initial image TRANSFER_DST barrier during snapshot restore";
                        return false;
                    }
                }
                layouts_transitioned_to_dst = true;
                break;
            }
            case kSnapSecImgBatch: {
                const auto ts0 = std::chrono::steady_clock::now();
                PodRd pr{sec.prefix.data(), sec.prefix.size(), 0u};
                uint32_t bcnt = 0u;
                if (!pr.u32(bcnt)) {
                    if (err_out) *err_out = "malformed IMSB prefix header";
                    return false;
                }
                if (!ensure_stg(false)) return false;
                const bool batch_all_zero = sec.is_all_zero();
                const size_t batch_payload_len = batch_all_zero ? static_cast<size_t>(sec.data_raw_len) : sec.data.size();
                size_t data_off = 0u;
                for (uint32_t bi = 0u; bi < bcnt; ++bi) {
                    uint64_t iid = 0ull, rbytes = 0ull;
                    uint32_t asp = 0u, mip = 0u, lay = 0u, w = 0u, y_off = 0u, y_cnt = 0u, z_off = 0u, z_cnt = 0u, fmt = 0u;
                    uint8_t is_z = 0u;
                    if (!pr.u64(iid) || !pr.u32(asp) || !pr.u32(mip) || !pr.u32(lay) ||
                        !pr.u32(w) || !pr.u32(y_off) || !pr.u32(y_cnt) || !pr.u32(z_off) ||
                        !pr.u32(z_cnt) || !pr.u32(fmt) || !pr.u64(rbytes) || !pr.u8(is_z)) {
                        if (err_out) *err_out = "truncated IMSB entry descriptor";
                        return false;
                    }
                    VkImage im = lookup(imgs, iid);
                    if (!im) {
                        if (err_out) *err_out = "snapshot IMSB references missing img_id=" + std::to_string(iid);
                        return false;
                    }
                    if (rbytes > stg.cap) {
                        if (err_out) *err_out = "snapshot IMSB entry exceeds 64 MiB staging buffer";
                        return false;
                    }
                    if (!is_z) {
                        if (rbytes > batch_payload_len - data_off) {
                            if (err_out) *err_out = "snapshot IMSB payload truncated";
                            return false;
                        }
                    }
                    uint64_t aligned = (img_up_cursor + 15ull) & ~15ull;
                    if (aligned + rbytes > stg.cap) {
                        if (!flush_img_up_batch()) return false;
                        aligned = 0ull;
                    }
                    if (is_z || batch_all_zero) {
                        std::memset(stg.ptr + aligned, 0, static_cast<size_t>(rbytes));
                        if (!is_z) data_off += static_cast<size_t>(rbytes);
                    } else if (rbytes > 0ull) {
                        std::memcpy(stg.ptr + aligned, sec.data.data() + data_off, static_cast<size_t>(rbytes));
                        data_off += static_cast<size_t>(rbytes);
                    }
                    VkImage dst_im = im;
                    VkImageAspectFlags dst_asp = static_cast<VkImageAspectFlags>(asp);
                    auto mrit = msaa_restore_targets.find(iid);
                    if (mrit != msaa_restore_targets.end()) {
                        if (dst_asp == VK_IMAGE_ASPECT_STENCIL_BIT) {
                            dst_im = mrit->second.tmp_a1.im;
                            dst_asp = VK_IMAGE_ASPECT_COLOR_BIT;
                        } else {
                            dst_im = mrit->second.tmp_a0.im;
                        }
                        if (!dst_im) {
                            if (err_out) *err_out = "missing MSAA 1x staging target for IMSB img_id=" + std::to_string(iid);
                            return false;
                        }
                    }
                    img_up_batch.push_back({dst_im, dst_asp, mip, lay,
                                            w, y_off, y_cnt, z_off, z_cnt, aligned});
                    img_up_cursor = aligned + rbytes;
                    restored_img_subres++;
                }
                if (data_off != batch_payload_len) {
                    if (err_out) *err_out = "snapshot IMSB payload length mismatch";
                    return false;
                }
                img_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                break;
            }
            case kSnapSecImgSubres: {
                PodRd pr{sec.prefix.data(), sec.prefix.size(), 0u};
                uint64_t iid = 0ull;
                uint32_t asp = 0u, mip = 0u, lay = 0u, w = 0u, y_off = 0u, y_cnt = 0u, z_off = 0u, z_cnt = 0u, fmt = 0u;
                if (!pr.u64(iid) || !pr.u32(asp) || !pr.u32(mip) || !pr.u32(lay) ||
                    !pr.u32(w) || !pr.u32(y_off) || !pr.u32(y_cnt) || !pr.u32(z_off) ||
                    !pr.u32(z_cnt) || !pr.u32(fmt)) {
                    if (err_out) *err_out = "malformed IMSR prefix";
                    return false;
                }
                VkImage im = lookup(imgs, iid);
                if (!im) {
                    if (err_out) *err_out = "snapshot IMSR references missing img_id=" + std::to_string(iid);
                    return false;
                }
                if (!ensure_stg(false)) return false;
                const uint64_t rbytes = sec.data_raw_len;
                if (rbytes > stg.cap) {
                    if (err_out) *err_out = "snapshot IMSR chunk exceeds 64 MiB staging buffer";
                    return false;
                }
                uint64_t aligned = (img_up_cursor + 15ull) & ~15ull;
                if (aligned + rbytes > stg.cap) {
                    if (!flush_img_up_batch()) return false;
                    aligned = 0ull;
                }
                if (sec.is_all_zero()) {
                    std::memset(stg.ptr + aligned, 0, static_cast<size_t>(rbytes));
                } else {
                    std::memcpy(stg.ptr + aligned, sec.data.data(), static_cast<size_t>(rbytes));
                }
                VkImage dst_im = im;
                VkImageAspectFlags dst_asp = static_cast<VkImageAspectFlags>(asp);
                auto mrit = msaa_restore_targets.find(iid);
                if (mrit != msaa_restore_targets.end()) {
                    if (dst_asp == VK_IMAGE_ASPECT_STENCIL_BIT) {
                        dst_im = mrit->second.tmp_a1.im;
                        dst_asp = VK_IMAGE_ASPECT_COLOR_BIT;
                    } else {
                        dst_im = mrit->second.tmp_a0.im;
                    }
                    if (!dst_im) {
                        if (err_out) *err_out = "missing MSAA 1x staging target for IMSR img_id=" + std::to_string(iid);
                        return false;
                    }
                }
                img_up_batch.push_back({dst_im, dst_asp, mip, lay,
                                        w, y_off, y_cnt, z_off, z_cnt, aligned});
                img_up_cursor = aligned + rbytes;
                restored_img_subres++;
                break;
            }
            case kSnapSecAsBlob: {
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                if (!finalize_image_layouts()) return false;
                PodRd pr{sec.prefix.data(), sec.prefix.size(), 0u};
                uint64_t asid = 0ull, ser_sz = 0ull;
                if (!pr.u64(asid) || !pr.u64(ser_sz) || ser_sz != sec.data_raw_len ||
                    (!sec.is_all_zero() && ser_sz != sec.data.size())) {
                    if (err_out) *err_out = "malformed ASBL prefix";
                    return false;
                }
                VkAccelerationStructureKHR las = lookup(asses, asid);
                if (!las || !CmdCopyMemoryToAccelerationStructureKHR) {
                    if (err_out) *err_out = "cannot deserialize AS (missing handle or CmdCopyMemoryToAccelerationStructureKHR)";
                    return false;
                }

                // Strict 56B Vulkan §36.7 header + driver compatibility gate BEFORE submitting to GPU
                // (prevents corrupt/aliased placed-heap AS blobs from triggering NVIDIA Xid 109!).
                const uint64_t dst_as_sz = as_sizes.count(asid) ? as_sizes[asid] : 0ull;
                const uint32_t dst_as_ty = as_types.count(asid) ? as_types[asid] : kSnapAsTypeGeneric;
                SnapAsSerializedHeader sh{};
                SnapAsBlobRejectReason rr = sec.is_all_zero()
                    ? SnapAsBlobRejectReason::AllZero
                    : snap_validate_as_serialized_blob(sec.data.data(), ser_sz, dst_as_sz, dst_as_ty, nullptr, &sh);
                bool compat_ok = true;
                if (rr == SnapAsBlobRejectReason::Ok && GetDeviceAccelerationStructureCompatibilityKHR) {
                    VkAccelerationStructureVersionInfoKHR vi{
                        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_VERSION_INFO_KHR, nullptr, sec.data.data()};
                    VkAccelerationStructureCompatibilityKHR compat = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
                    GetDeviceAccelerationStructureCompatibilityKHR(dev, &vi, &compat);
                    compat_ok = (compat == VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR);
                }
                if (rr != SnapAsBlobRejectReason::Ok || !compat_ok) {
                    if (is_mid_session) {
                        if (skipped_as_restore_cnt < 16ull) {
                            fprintf(stderr, "[smrast_replay --snapshot] WARN: skipping invalid/incompatible ASBL as_id=0x%llx reason=%s ser_size=%llu dst_as_size=%llu\n",
                                    (unsigned long long)asid,
                                    (rr != SnapAsBlobRejectReason::Ok) ? snap_as_blob_reject_str(rr) : "driver_incompatible",
                                    (unsigned long long)ser_sz, (unsigned long long)dst_as_sz);
                        }
                        ++skipped_as_restore_cnt;
                        break;
                    }
                    if (err_out) {
                        *err_out = "invalid or incompatible ASBL blob for as_id=" + std::to_string(asid) +
                                   " (" + std::string(rr != SnapAsBlobRejectReason::Ok ? snap_as_blob_reject_str(rr) : "driver_incompatible") + ")";
                    }
                    return false;
                }

                const bool is_tlas = (sh.blas_count > 0ull || dst_as_ty == kSnapAsTypeTopLevel);
                if (is_tlas && as_up_has_blas) {
                    // Barrier between preceding BLAS batch and TLAS deserialization.
                    if (!flush_as_up_batch()) return false;
                }

                if (ser_sz > kSnapStagingBytes) {
                    if (!flush_as_up_batch()) return false;
                    TempStagingBuf big_as;
                    if (!big_as.init(this, ser_sz, false, true, err_out)) return false;
                    if (big_as.bda == 0ull) {
                        if (err_out) *err_out = "failed obtaining BDA for AS deserialize staging buffer";
                        return false;
                    }
                    std::memcpy(big_as.ptr, sec.data.data(), static_cast<size_t>(ser_sz));
                    if (sh.blas_count > 0ull && bda_reloc.has_any()) {
                        relocated_tlas_ptrs += snap_relocate_tlas_serialized_bdas(
                            big_as.ptr, ser_sz, [&](uint64_t a) { return bda_reloc.translate_addr(a); });
                    }
                    big_as.flush(0ull, ser_sz);
                    if (!run_aux_cb([&](VkCommandBuffer cb) {
                        VkCopyMemoryToAccelerationStructureInfoKHR ci{
                            VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR, nullptr,
                            VkDeviceOrHostAddressConstKHR{big_as.bda}, las,
                            VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR};
                        CmdCopyMemoryToAccelerationStructureKHR(cb, &ci);
                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                                           VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT |
                                           VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR};
                        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1u, &mb, 0, nullptr, 0, nullptr);
                    })) {
                        if (err_out) {
                            *err_out = "CmdCopyMemoryToAccelerationStructureKHR failed for as_id=" + std::to_string(asid) +
                                       " (vk_rc=" + std::to_string((int)last_aux_rc) + ")";
                        }
                        return false;
                    }
                    restored_as_cnt++;
                } else {
                    if (!ensure_stg(true)) return false;
                    if (stg.bda == 0ull) {
                        if (err_out) *err_out = "failed obtaining BDA for AS deserialize staging buffer";
                        return false;
                    }
                    uint64_t aligned = (as_up_cursor + 255ull) & ~255ull;
                    if (aligned + ser_sz > stg.cap || as_up_batch.size() >= kSnapAsMaxCopyBatch) {
                        if (!flush_as_up_batch()) return false;
                        aligned = 0ull;
                    }
                    uint8_t* dst_ptr = stg.ptr + aligned;
                    std::memcpy(dst_ptr, sec.data.data(), static_cast<size_t>(ser_sz));
                    if (sh.blas_count > 0ull && bda_reloc.has_any()) {
                        relocated_tlas_ptrs += snap_relocate_tlas_serialized_bdas(
                            dst_ptr, ser_sz, [&](uint64_t a) { return bda_reloc.translate_addr(a); });
                    }
                    as_up_batch.push_back({asid, las, aligned});
                    as_up_cursor = aligned + ser_sz;
                    if (!is_tlas) as_up_has_blas = true;
                }
#else
                if (err_out) *err_out = "snapshot contains AS blob but binary was built without VK_KHR_acceleration_structure";
                return false;
#endif
                break;
            }
            case kSnapSecQueryState: {
                if (!flush_as_up_batch()) return false;
                snap_qpool_avail.clear();
                PodRd r{sec.data.data(), sec.data.size(), 0u};
                uint32_t pcnt = 0u;
                if (!r.u32(pcnt)) { if (err_out) *err_out = "truncated QURY section"; return false; }
                for (uint32_t pi = 0u; pi < pcnt; ++pi) {
                    uint64_t qid = 0ull;
                    uint32_t qtype = 0u, pstats = 0u, vps = 0u, scnt = 0u;
                    if (!r.u64(qid) || !r.u32(qtype) || !r.u32(pstats) || !r.u32(vps) || !r.u32(scnt)) {
                        if (err_out) *err_out = "truncated QURY pool header";
                        return false;
                    }
                    if (!qpools.count(qid)) {
                        if (err_out) *err_out = "QURY references missing qpool id=" + std::to_string(qid);
                        return false;
                    }
                    SnapQueryPoolSaved saved;
                    saved.vals_per_slot = vps;
                    saved.slot_to_idx.reserve(scnt);
                    saved.values.reserve(static_cast<size_t>(scnt) * vps);
                    for (uint32_t si = 0u; si < scnt; ++si) {
                        uint32_t qidx = 0u;
                        if (!r.u32(qidx)) { if (err_out) *err_out = "truncated QURY slot index"; return false; }
                        saved.slot_to_idx[qidx] = si;
                        for (uint32_t v = 0u; v < vps; ++v) {
                            uint64_t val = 0ull;
                            if (!r.u64(val)) { if (err_out) *err_out = "truncated QURY slot value"; return false; }
                            saved.values.push_back(val);
                        }
                    }
                    if (!saved.slot_to_idx.empty()) snap_qpool_avail[qid] = std::move(saved);
                }
                break;
            }
            default:
                if (err_out) *err_out = "unknown snapshot section tag=" + std::to_string(sec.tag);
                return false;
        }
    }

    if (!finalize_image_layouts()) return false;
    if (!flush_as_up_batch()) return false;
    if (skipped_as_restore_cnt > 0ull || relocated_tlas_ptrs > 0ull) {
        fprintf(stderr, "[smrast_replay --snapshot] ASBL summary: restored=%llu skipped_invalid=%llu tlas_bda_patched=%llu\n",
                (unsigned long long)restored_as_cnt, (unsigned long long)skipped_as_restore_cnt,
                (unsigned long long)relocated_tlas_ptrs);
    }
    stg.destroy();
    reader.close();
    if (!drain_all_gpu(DrainReason::InitBoundary)) {
        if (err_out) *err_out = "drain_all_gpu failed after snapshot restore";
        return false;
    }

    out_fid = hdr.frame_id;
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("[smrast_replay --snapshot] RESTORED %s in %.1fms (mid_session=%d, verify=%.0fms objs=%.0fms dscs=%.0fms mem=%.0fms img=%.0fms, "
           "fid=%llu, skipped init_chunks=%u, mems=%zu bufs=%zu imgs=%zu views=%zu mods=%zu pipes=%zu+%zu dss=%zu sems=%zu, "
           "mem_chunks=%llu img_subres=%llu as=%llu, sha256=%.16s)\n",
           path.c_str(), wall_ms, (int)is_mid_session, verify_ms, objs_ms, dscs_ms, mem_ms, img_ms,
           (unsigned long long)out_fid, hdr.init_chunk_count,
           mems.size(), bufs.size(), imgs.size(), views.size(), mods.size(),
           pipes.size(), lazy_pipes.size(), dss.size(), sems.size(),
           (unsigned long long)restored_mem_chunks, (unsigned long long)restored_img_subres,
           (unsigned long long)restored_as_cnt, hdr.snapshot_sha256_hex.c_str());
    fflush(stdout);
    return true;
}

} // namespace smrast::replay
