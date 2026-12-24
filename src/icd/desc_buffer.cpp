// desc_buffer.cpp — VK_EXT_descriptor_buffer ICD entrypoints & lowered-graphics compute lowering
#include "icd_local.h"

#include <algorithm>
#include <cstring>

#ifdef VK_EXT_descriptor_buffer

static inline VkDeviceSize sm_align_up_dev(VkDeviceSize v, VkDeviceSize align) {
    return (VkDeviceSize)sm_align_up_u64((uint64_t)v, (uint64_t)align);
}

bool sm_init_desc_buf_engine(SmDevice* dev) {
    if (!dev || !dev->has_descriptor_buffer || !dev->has_bda ||
        !dev->fn.GetDescriptorSetLayoutSizeEXT ||
        !dev->fn.GetDescriptorSetLayoutBindingOffsetEXT ||
        !dev->fn.GetDescriptorEXT ||
        !dev->fn.CmdBindDescriptorBuffersEXT ||
        !dev->fn.CmdSetDescriptorBufferOffsetsEXT) {
        return true; // Optional when app does not enable VK_EXT_descriptor_buffer
    }
    auto& R = dev->rast;
    const VkDescriptorSetLayoutCreateFlags db_fl = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;

    // 1. VS internal descriptor-buffer DSL (26 SSBOs; binding 10 uses direct BDA+dyn_off; 18..25=VB8..VB15)
    {
        VkDescriptorSetLayoutBinding b[26];
        for (uint32_t i = 0; i < 26u; ++i)
            b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, db_fl, 26u, b};
        if (dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &R.vs_int_db_dsl) != VK_SUCCESS)
            return false;
        dev->fn.GetDescriptorSetLayoutSizeEXT(dev->real_dev, R.vs_int_db_dsl, &R.vs_int_db_size);
        for (uint32_t i = 0; i < 26u; ++i)
            dev->fn.GetDescriptorSetLayoutBindingOffsetEXT(dev->real_dev, R.vs_int_db_dsl, i, &R.vs_int_db_offs[i]);
    }
    // 2. GS / Tess / Mesh internal descriptor-buffer DSL (5 SSBOs; binding 3 uses BDA+dyn_off)
    {
        VkDescriptorSetLayoutBinding b[5];
        for (uint32_t i = 0; i < 5u; ++i)
            b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, db_fl, 5u, b};
        if (dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &R.gs_int_db_dsl) != VK_SUCCESS)
            return false;
        dev->fn.GetDescriptorSetLayoutSizeEXT(dev->real_dev, R.gs_int_db_dsl, &R.gs_int_db_size);
        for (uint32_t i = 0; i < 5u; ++i)
            dev->fn.GetDescriptorSetLayoutBindingOffsetEXT(dev->real_dev, R.gs_int_db_dsl, i, &R.gs_int_db_offs[i]);
    }
    // 3. FS internal descriptor-buffer DSL (20 SSBOs + binding 20 STORAGE_IMAGE; binding 13 uses BDA+dyn_off)
    {
        VkDescriptorSetLayoutBinding b[21];
        for (uint32_t i = 0; i < 20u; ++i)
            b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[20] = {20u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, db_fl, 21u, b};
        if (dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &R.fs_int_db_dsl) != VK_SUCCESS)
            return false;
        dev->fn.GetDescriptorSetLayoutSizeEXT(dev->real_dev, R.fs_int_db_dsl, &R.fs_int_db_size);
        for (uint32_t i = 0; i < 21u; ++i)
            dev->fn.GetDescriptorSetLayoutBindingOffsetEXT(dev->real_dev, R.fs_int_db_dsl, i, &R.fs_int_db_offs[i]);
    }

    // 4. Allocate persistently mapped 4 MiB host-visible internal resource descriptor buffer ring
    const VkDeviceSize ring_sz = 4u * 1024u * 1024u;
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, ring_sz, usage, VK_SHARING_MODE_EXCLUSIVE};
    if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &R.db_ring_buf) != VK_SUCCESS)
        return false;
    VkMemoryRequirements mr{};
    dev->fn.GetBufferMemoryRequirements(dev->real_dev, R.db_ring_buf, &mr);
    uint32_t mt = sm_find_mem_type(dev->pd, mr.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                  VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, mt};
    if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &R.db_ring_mem) != VK_SUCCESS)
        return false;
    if (dev->fn.BindBufferMemory(dev->real_dev, R.db_ring_buf, R.db_ring_mem, 0) != VK_SUCCESS)
        return false;
    void* ptr = nullptr;
    if (dev->fn.MapMemory(dev->real_dev, R.db_ring_mem, 0, ring_sz, 0, &ptr) != VK_SUCCESS || !ptr)
        return false;
    R.db_ring_map = reinterpret_cast<uint8_t*>(ptr);
    R.db_ring_size = ring_sz;
    R.db_ring_cursor.store(0u, std::memory_order_relaxed);
    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, R.db_ring_buf};
    R.db_ring_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
    return (R.db_ring_bda != 0ULL);
}

void sm_destroy_desc_buf_engine(SmDevice* dev) {
    if (!dev || !dev->real_dev) return;
    auto& R = dev->rast;
    if (R.db_ring_mem) {
        if (R.db_ring_map) { dev->fn.UnmapMemory(dev->real_dev, R.db_ring_mem); R.db_ring_map = nullptr; }
    }
    if (R.db_ring_buf)    { dev->fn.DestroyBuffer(dev->real_dev, R.db_ring_buf, nullptr); R.db_ring_buf = VK_NULL_HANDLE; }
    if (R.db_ring_mem)    { dev->fn.FreeMemory(dev->real_dev, R.db_ring_mem, nullptr); R.db_ring_mem = VK_NULL_HANDLE; }
    R.db_ring_bda = 0; R.db_ring_size = 0;
    if (R.vs_int_db_dsl)  { dev->fn.DestroyDescriptorSetLayout(dev->real_dev, R.vs_int_db_dsl, nullptr); R.vs_int_db_dsl = VK_NULL_HANDLE; }
    if (R.gs_int_db_dsl)  { dev->fn.DestroyDescriptorSetLayout(dev->real_dev, R.gs_int_db_dsl, nullptr); R.gs_int_db_dsl = VK_NULL_HANDLE; }
    if (R.fs_int_db_dsl)  { dev->fn.DestroyDescriptorSetLayout(dev->real_dev, R.fs_int_db_dsl, nullptr); R.fs_int_db_dsl = VK_NULL_HANDLE; }
}

bool sm_lookup_real_buf_bda_size(SmDevice* dev, VkBuffer rb, uint64_t& out_bda, VkDeviceSize& out_sz) {
    out_bda = 0ULL; out_sz = 0u;
    if (!dev || !rb) return false;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = dev->real_buf_addr_size.find(rb);
        if (it != dev->real_buf_addr_size.end() && it->second.first != 0ULL && it->second.second > 0u) {
            out_bda = it->second.first;
            out_sz  = it->second.second;
            return true;
        }
    }
    if (dev->fn.GetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, rb};
        out_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &ai);
        VkMemoryRequirements mr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, rb, &mr);
        out_sz = mr.size > 0u ? mr.size : 64u;
        return out_bda != 0ULL;
    }
    return false;
}

bool sm_bind_gfx_db_stage(
        SmDevice* dev, SmCommandBuffer* scb, VkPipelineLayout layout, uint32_t sm_set_index,
        int stage_kind, // 0=VS(18), 1=GS/Tess/Mesh(5), 2=FS(20+sview)
        const VkBuffer* bufs, uint32_t buf_count,
        int dyn_binding, uint32_t dyn_off, uint32_t dyn_range,
        VkImageView fs_sview, uint32_t eff_app_set_mask) {
    auto& R = dev->rast;
    if (!dev->has_descriptor_buffer || !R.db_ring_map || R.db_ring_bda == 0ULL) return false;
    const VkDeviceSize align = std::max<VkDeviceSize>(dev->db_props.descriptorBufferOffsetAlignment, 64u);
    const VkDeviceSize set_sz = (stage_kind == 0) ? R.vs_int_db_size : ((stage_kind == 1) ? R.gs_int_db_size : R.fs_int_db_size);
    const VkDeviceSize* offs  = (stage_kind == 0) ? R.vs_int_db_offs : ((stage_kind == 1) ? R.gs_int_db_offs : R.fs_int_db_offs);
    const VkDeviceSize step   = sm_align_up_dev(std::max<VkDeviceSize>(set_sz, 64u), align);
    if (step > R.db_ring_size) return false;

    uint64_t cur = R.db_ring_cursor.fetch_add(step, std::memory_order_relaxed);
    VkDeviceSize base_off = (VkDeviceSize)(cur % R.db_ring_size);
    if (base_off + step > R.db_ring_size) {
        cur = R.db_ring_cursor.fetch_add(R.db_ring_size - base_off + step, std::memory_order_relaxed);
        base_off = (VkDeviceSize)(cur % R.db_ring_size);
        if (base_off + step > R.db_ring_size) base_off = 0u;
    }
    uint8_t* dst = R.db_ring_map + base_off;
    memset(dst, 0, (size_t)set_sz);

    const size_t ssbo_desc_sz = dev->db_props.storageBufferDescriptorSize;
    for (uint32_t i = 0; i < buf_count; ++i) {
        VkBuffer rb = bufs[i] ? bufs[i] : R.dummy_buf;
        uint64_t bda = 0ULL; VkDeviceSize sz = 0u;
        if (!sm_lookup_real_buf_bda_size(dev, rb, bda, sz)) {
            sm_lookup_real_buf_bda_size(dev, R.dummy_buf, bda, sz);
        }
        VkDescriptorAddressInfoEXT dai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, bda, sz, VK_FORMAT_UNDEFINED};
        if ((int)i == dyn_binding) {
            dai.address = bda + (uint64_t)dyn_off;
            dai.range   = (dyn_range > 0u) ? (VkDeviceSize)dyn_range : (sz > dyn_off ? sz - dyn_off : 64u);
        }
        VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, nullptr, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, {}};
        gi.data.pStorageBuffer = &dai;
        dev->fn.GetDescriptorEXT(dev->real_dev, &gi, ssbo_desc_sz, dst + offs[i]);
    }
    if (stage_kind == 2) {
        VkImageView iv = fs_sview ? fs_sview : R.dummy_storage_view;
        if (iv != VK_NULL_HANDLE && dev->db_props.storageImageDescriptorSize > 0u) {
            VkDescriptorImageInfo ii{VK_NULL_HANDLE, iv, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, nullptr, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, {}};
            gi.data.pStorageImage = &ii;
            dev->fn.GetDescriptorEXT(dev->real_dev, &gi, dev->db_props.storageImageDescriptorSize, dst + offs[20]);
        }
    }

    // Bind buffer 0 = SmRast internal descriptor buffer, buffers 1..N = app bound descriptor buffers
    VkDescriptorBufferBindingInfoEXT binds[SmCommandBuffer::SM_MAX_DESC_BUFS + 1u];
    binds[0] = {VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, R.db_ring_bda,
                VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
    const uint32_t app_cnt = std::min<uint32_t>(scb->db_bound_count, SmCommandBuffer::SM_MAX_DESC_BUFS);
    for (uint32_t i = 0; i < app_cnt; ++i) binds[1u + i] = scb->db_bound[i];
    dev->fn.CmdBindDescriptorBuffersEXT(scb->real_cb, 1u + app_cnt, binds);

    // Bind app descriptor buffer sets 0..sm_set_index-1 (buffer indices shifted by +1!)
    for (uint32_t s = 0; s < sm_set_index && s < 16u; ++s) {
        if (s < 32u && !(eff_app_set_mask & (1u << s))) continue;
        if (scb->gfx_db_embedded_mask & (1u << s)) {
            if (dev->fn.CmdBindDescriptorBufferEmbeddedSamplersEXT) {
                dev->fn.CmdBindDescriptorBufferEmbeddedSamplersEXT(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, s);
            }
        } else if (scb->gfx_db_set_mask & (1u << s)) {
            uint32_t bidx = scb->gfx_db_buf_idx[s] + 1u;
            VkDeviceSize off = scb->gfx_db_offsets[s];
            dev->fn.CmdSetDescriptorBufferOffsetsEXT(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, s, 1u, &bidx, &off);
        }
    }
    // Bind SmRast internal set at sm_set_index -> buffer 0 at base_off
    uint32_t int_idx = 0u;
    dev->fn.CmdSetDescriptorBufferOffsetsEXT(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, sm_set_index, 1u, &int_idx, &base_off);
    return true;
}

void sm_restore_comp_db_state(SmDevice* dev, SmCommandBuffer* scb) {
    if (!dev || !scb || !dev->has_descriptor_buffer || !dev->fn.CmdBindDescriptorBuffersEXT) return;
    if (scb->db_bound_count > 0u) {
        dev->fn.CmdBindDescriptorBuffersEXT(scb->real_cb, scb->db_bound_count, scb->db_bound);
    }
    VkPipelineLayout pl = scb->comp_db_layout;
    if (!pl && scb->cur_comp_pipe && scb->cur_comp_pipe->layout) pl = scb->cur_comp_pipe->layout->real_layout;
    if (!pl) return;
    for (uint32_t s = 0; s < 16u; ++s) {
        if (scb->comp_db_embedded_mask & (1u << s)) {
            if (dev->fn.CmdBindDescriptorBufferEmbeddedSamplersEXT)
                dev->fn.CmdBindDescriptorBufferEmbeddedSamplersEXT(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, s);
        } else if (scb->comp_db_set_mask & (1u << s)) {
            uint32_t bidx = scb->comp_db_buf_idx[s];
            VkDeviceSize off = scb->comp_db_offsets[s];
            dev->fn.CmdSetDescriptorBufferOffsetsEXT(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, s, 1u, &bidx, &off);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL sm_GetDescriptorSetLayoutSizeEXT(
        VkDevice d, VkDescriptorSetLayout layout, VkDeviceSize* pLayoutSizeInBytes) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (dev && dev->fn.GetDescriptorSetLayoutSizeEXT)
        dev->fn.GetDescriptorSetLayoutSizeEXT(dev->real_dev, layout, pLayoutSizeInBytes);
    else if (pLayoutSizeInBytes) *pLayoutSizeInBytes = 0u;
}

VKAPI_ATTR void VKAPI_CALL sm_GetDescriptorSetLayoutBindingOffsetEXT(
        VkDevice d, VkDescriptorSetLayout layout, uint32_t binding, VkDeviceSize* pOffset) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (dev && dev->fn.GetDescriptorSetLayoutBindingOffsetEXT)
        dev->fn.GetDescriptorSetLayoutBindingOffsetEXT(dev->real_dev, layout, binding, pOffset);
    else if (pOffset) *pOffset = 0u;
}

VKAPI_ATTR void VKAPI_CALL sm_GetDescriptorEXT(
        VkDevice d, const VkDescriptorGetInfoEXT* pDescriptorInfo, size_t dataSize, void* pDescriptor) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev || !dev->fn.GetDescriptorEXT || !pDescriptorInfo || !pDescriptor) return;
    VkDescriptorGetInfoEXT m = *pDescriptorInfo;
    VkDescriptorImageInfo img_copy{};
    switch (m.type) {
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            if (m.data.pCombinedImageSampler) {
                img_copy = *m.data.pCombinedImageSampler;
                if (img_copy.imageView) {
                    auto* iv = from_h<SmImageView>(img_copy.imageView);
                    img_copy.imageView = iv ? iv->real_view : VK_NULL_HANDLE;
                }
                m.data.pCombinedImageSampler = &img_copy;
            }
            break;
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            if (m.data.pSampledImage) {
                img_copy = *m.data.pSampledImage;
                if (img_copy.imageView) {
                    auto* iv = from_h<SmImageView>(img_copy.imageView);
                    img_copy.imageView = iv ? iv->real_view : VK_NULL_HANDLE;
                }
                m.data.pSampledImage = &img_copy;
            }
            break;
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            if (m.data.pStorageImage) {
                img_copy = *m.data.pStorageImage;
                if (img_copy.imageView) {
                    auto* iv = from_h<SmImageView>(img_copy.imageView);
                    img_copy.imageView = iv ? iv->real_view : VK_NULL_HANDLE;
                }
                m.data.pStorageImage = &img_copy;
            }
            break;
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            if (m.data.pInputAttachmentImage) {
                img_copy = *m.data.pInputAttachmentImage;
                if (img_copy.imageView) {
                    auto* iv = from_h<SmImageView>(img_copy.imageView);
                    img_copy.imageView = iv ? iv->real_view : VK_NULL_HANDLE;
                }
                m.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                m.data.pSampledImage = &img_copy;
            }
            break;
        default:
            break;
    }
    dev->fn.GetDescriptorEXT(dev->real_dev, &m, dataSize, pDescriptor);
}

VKAPI_ATTR void VKAPI_CALL sm_CmdBindDescriptorBuffersEXT(
        VkCommandBuffer cb, uint32_t bufferCount, const VkDescriptorBufferBindingInfoEXT* pBindingInfos) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    const uint32_t n = std::min<uint32_t>(bufferCount, SmCommandBuffer::SM_MAX_DESC_BUFS);
    scb->db_bound_count = n;
    for (uint32_t i = 0; i < n; ++i) scb->db_bound[i] = pBindingInfos[i];
    if (!scb->is_secondary && scb->dev->fn.CmdBindDescriptorBuffersEXT && n > 0u) {
        scb->dev->fn.CmdBindDescriptorBuffersEXT(scb->real_cb, n, scb->db_bound);
    }
}

VKAPI_ATTR void VKAPI_CALL sm_CmdSetDescriptorBufferOffsetsEXT(
        VkCommandBuffer cb, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout,
        uint32_t firstSet, uint32_t setCount, const uint32_t* pBufferIndices, const VkDeviceSize* pOffsets) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !pBufferIndices || !pOffsets) return;
    auto* pl = from_h<SmPipelineLayout>(layout);
    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        for (uint32_t i = 0; i < setCount; ++i) {
            uint32_t s = firstSet + i;
            if (s < 16u) {
                scb->gfx_db_set_mask |= (1u << s);
                scb->gfx_db_embedded_mask &= ~(1u << s);
                scb->gfx_db_buf_idx[s] = pBufferIndices[i];
                scb->gfx_db_offsets[s] = pOffsets[i];
            }
        }
    } else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
        scb->comp_db_layout = pl ? pl->real_layout : VK_NULL_HANDLE;
        for (uint32_t i = 0; i < setCount; ++i) {
            uint32_t s = firstSet + i;
            if (s < 16u) {
                scb->comp_db_set_mask |= (1u << s);
                scb->comp_db_embedded_mask &= ~(1u << s);
                scb->comp_db_buf_idx[s] = pBufferIndices[i];
                scb->comp_db_offsets[s] = pOffsets[i];
            }
        }
        if (!scb->is_secondary && pl && pl->real_layout && scb->dev->fn.CmdSetDescriptorBufferOffsetsEXT) {
            scb->dev->fn.CmdSetDescriptorBufferOffsetsEXT(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                          pl->real_layout, firstSet, setCount, pBufferIndices, pOffsets);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL sm_CmdBindDescriptorBufferEmbeddedSamplersEXT(
        VkCommandBuffer cb, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout, uint32_t set) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    auto* pl = from_h<SmPipelineLayout>(layout);
    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        if (set < 16u) {
            scb->gfx_db_embedded_mask |= (1u << set);
            scb->gfx_db_set_mask &= ~(1u << set);
        }
    } else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
        scb->comp_db_layout = pl ? pl->real_layout : VK_NULL_HANDLE;
        if (set < 16u) {
            scb->comp_db_embedded_mask |= (1u << set);
            scb->comp_db_set_mask &= ~(1u << set);
        }
        if (!scb->is_secondary && pl && pl->real_layout && scb->dev->fn.CmdBindDescriptorBufferEmbeddedSamplersEXT) {
            scb->dev->fn.CmdBindDescriptorBufferEmbeddedSamplersEXT(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl->real_layout, set);
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetBufferOpaqueCaptureDescriptorDataEXT(
        VkDevice d, const VkBufferCaptureDescriptorDataInfoEXT* pInfo, void* pData) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev || !dev->fn.GetBufferOpaqueCaptureDescriptorDataEXT || !pInfo) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkBufferCaptureDescriptorDataInfoEXT m = *pInfo;
    auto* sb = from_h<SmBuffer>(m.buffer);
    m.buffer = sb ? sb->real_buf : VK_NULL_HANDLE;
    return dev->fn.GetBufferOpaqueCaptureDescriptorDataEXT(dev->real_dev, &m, pData);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetImageOpaqueCaptureDescriptorDataEXT(
        VkDevice d, const VkImageCaptureDescriptorDataInfoEXT* pInfo, void* pData) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev || !dev->fn.GetImageOpaqueCaptureDescriptorDataEXT || !pInfo) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkImageCaptureDescriptorDataInfoEXT m = *pInfo;
    auto* si = from_h<SmImage>(m.image);
    m.image = si ? si->real_img : VK_NULL_HANDLE;
    return dev->fn.GetImageOpaqueCaptureDescriptorDataEXT(dev->real_dev, &m, pData);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetImageViewOpaqueCaptureDescriptorDataEXT(
        VkDevice d, const VkImageViewCaptureDescriptorDataInfoEXT* pInfo, void* pData) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev || !dev->fn.GetImageViewOpaqueCaptureDescriptorDataEXT || !pInfo) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkImageViewCaptureDescriptorDataInfoEXT m = *pInfo;
    auto* iv = from_h<SmImageView>(m.imageView);
    m.imageView = iv ? iv->real_view : VK_NULL_HANDLE;
    return dev->fn.GetImageViewOpaqueCaptureDescriptorDataEXT(dev->real_dev, &m, pData);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetSamplerOpaqueCaptureDescriptorDataEXT(
        VkDevice d, const VkSamplerCaptureDescriptorDataInfoEXT* pInfo, void* pData) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev || !dev->fn.GetSamplerOpaqueCaptureDescriptorDataEXT || !pInfo) return VK_ERROR_FEATURE_NOT_PRESENT;
    return dev->fn.GetSamplerOpaqueCaptureDescriptorDataEXT(dev->real_dev, pInfo, pData);
}

#endif // VK_EXT_descriptor_buffer
