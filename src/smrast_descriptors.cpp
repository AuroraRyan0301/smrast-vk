// smrast_descriptors.cpp — Bindless resource registration, ShaderModule & DescriptorSet management
#include "smrast_icd_internal.h"
#include "smrast_spirv_defs.h"

static inline uint32_t sm_bl_alloc_slot(uint32_t& next, uint32_t max_slots, std::deque<uint32_t>& free_q) {
    if (next < max_slots) return next++;
    if (!free_q.empty()) {
        uint32_t s = free_q.front();
        free_q.pop_front();
        return s;
    }
    return 0u;
}

uint32_t sm_bindless_reg_tex_locked(SmDevice* dev, VkImageView view, VkSampler samp, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view || !samp) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)(uintptr_t)samp * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    auto it = dev->rast.bl_tex_map.find(k);
    if (it != dev->rast.bl_tex_map.end()) return it->second;
    uint32_t slot = sm_bl_alloc_slot(dev->rast.bl_tex_next, SM_BINDLESS_MAX_TEX, dev->rast.bl_tex_free);
    if (slot == 0u) return 0u;
    VkDescriptorImageInfo di{samp, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           0, slot, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_tex_map[k] = slot;
    dev->rast.bl_tex_view_keys[view].push_back(k);
    dev->rast.bl_tex_samp_keys[samp].push_back(k);
    return slot;
}
uint32_t sm_bindless_reg_tex(SmDevice* dev, VkImageView view, VkSampler samp, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view || !samp) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    return sm_bindless_reg_tex_locked(dev, view, samp, lay);
}
static uint32_t sm_bindless_reg_img_locked(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    auto it = dev->rast.bl_img_map.find(k);
    if (it != dev->rast.bl_img_map.end()) return it->second;
    uint32_t slot = sm_bl_alloc_slot(dev->rast.bl_img_next, SM_BINDLESS_MAX_IMG, dev->rast.bl_img_free);
    if (slot == 0u) return 0u;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           1, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_img_map[k] = slot;
    dev->rast.bl_img_view_keys[view].push_back(k);
    return slot;
}
uint32_t sm_bindless_reg_img(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    return sm_bindless_reg_img_locked(dev, view, lay);
}
static uint32_t sm_bindless_reg_img3d_locked(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    auto it = dev->rast.bl_img3d_map.find(k);
    if (it != dev->rast.bl_img3d_map.end()) return it->second;
    uint32_t slot = sm_bl_alloc_slot(dev->rast.bl_img3d_next, SM_BINDLESS_MAX_IMG3D, dev->rast.bl_img3d_free);
    if (slot == 0u) return 0u;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           4, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_img3d_map[k] = slot;
    dev->rast.bl_img3d_view_keys[view].push_back(k);
    return slot;
}
uint32_t sm_bindless_reg_img3d(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    return sm_bindless_reg_img3d_locked(dev, view, lay);
}
static uint32_t sm_bindless_reg_cube_locked(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    auto it = dev->rast.bl_cube_map.find(k);
    if (it != dev->rast.bl_cube_map.end()) return it->second;
    uint32_t slot = sm_bl_alloc_slot(dev->rast.bl_cube_next, SM_BINDLESS_MAX_CUBE, dev->rast.bl_cube_free);
    if (slot == 0u) return 0u;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           5, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_cube_map[k] = slot;
    dev->rast.bl_cube_view_keys[view].push_back(k);
    return slot;
}
uint32_t sm_bindless_reg_cube(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    return sm_bindless_reg_cube_locked(dev, view, lay);
}
static uint32_t sm_bindless_reg_cubearr_locked(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    auto it = dev->rast.bl_cubearr_map.find(k);
    if (it != dev->rast.bl_cubearr_map.end()) return it->second;
    uint32_t slot = sm_bl_alloc_slot(dev->rast.bl_cubearr_next, SM_BINDLESS_MAX_CUBEARR, dev->rast.bl_cubearr_free);
    if (slot == 0u) return 0u;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           6, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_cubearr_map[k] = slot;
    dev->rast.bl_cubearr_view_keys[view].push_back(k);
    return slot;
}
uint32_t sm_bindless_reg_cubearr(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    return sm_bindless_reg_cubearr_locked(dev, view, lay);
}
static uint32_t sm_bindless_reg_uimg3d_locked(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    auto it = dev->rast.bl_uimg3d_map.find(k);
    if (it != dev->rast.bl_uimg3d_map.end()) return it->second;
    uint32_t slot = sm_bl_alloc_slot(dev->rast.bl_uimg3d_next, SM_BINDLESS_MAX_UIMG3D, dev->rast.bl_uimg3d_free);
    if (slot == 0u) return 0u;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           10, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_uimg3d_map[k] = slot;
    dev->rast.bl_uimg3d_view_keys[view].push_back(k);
    return slot;
}
uint32_t sm_bindless_reg_uimg3d(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    return sm_bindless_reg_uimg3d_locked(dev, view, lay);
}
static uint32_t sm_bindless_reg_uimg2d_locked(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    auto it = dev->rast.bl_uimg2d_map.find(k);
    if (it != dev->rast.bl_uimg2d_map.end()) return it->second;
    uint32_t slot = sm_bl_alloc_slot(dev->rast.bl_uimg2d_next, SM_BINDLESS_MAX_UIMG2D, dev->rast.bl_uimg2d_free);
    if (slot == 0u) return 0u;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           11, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_uimg2d_map[k] = slot;
    dev->rast.bl_uimg2d_view_keys[view].push_back(k);
    return slot;
}
uint32_t sm_bindless_reg_uimg2d(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    return sm_bindless_reg_uimg2d_locked(dev, view, lay);
}
static uint32_t sm_bindless_reg_img2darr_locked(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    uint64_t k = ((uint64_t)(uintptr_t)view * 11400714819323198485ULL) ^ ((uint64_t)lay * 0xBF58476D1CE4E5B9ULL);
    auto it = dev->rast.bl_img2darr_map.find(k);
    if (it != dev->rast.bl_img2darr_map.end()) return it->second;
    uint32_t slot = sm_bl_alloc_slot(dev->rast.bl_img2darr_next, SM_BINDLESS_MAX_IMG2DARR, dev->rast.bl_img2darr_free);
    if (slot == 0u) return 0u;
    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, lay};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           12, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_img2darr_map[k] = slot;
    dev->rast.bl_img2darr_view_keys[view].push_back(k);
    return slot;
}
uint32_t sm_bindless_reg_img2darr(SmDevice* dev, VkImageView view, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !view) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    return sm_bindless_reg_img2darr_locked(dev, view, lay);
}
static inline uint32_t sm_bindless_try_iv_cache(SmImageView* iv, VkImageLayout lay) {
    if (!iv || iv->bl_img_lay.load(std::memory_order_acquire) != (uint32_t)lay) return 0u;
    return iv->bl_img_slot.load(std::memory_order_relaxed);
}
static inline void sm_bindless_store_iv_cache(SmImageView* iv, VkImageLayout lay, uint32_t slot) {
    if (iv && slot != 0u && iv->bl_img_lay.load(std::memory_order_relaxed) == 0xFFFFFFFFu) {
        iv->bl_img_slot.store(slot, std::memory_order_relaxed);
        iv->bl_img_lay.store((uint32_t)lay, std::memory_order_release);
    }
}
static inline uint32_t sm_bindless_try_iv_tex_cache(SmDevice* dev, SmImageView* iv, VkSampler samp, VkImageLayout lay) {
    if (!iv || !samp) return 0u;
    uint32_t g = dev->samp_destroy_gen.load(std::memory_order_acquire);
    if (iv->bl_tex_sgen.load(std::memory_order_acquire) != g) return 0u;
    if (iv->bl_tex_samp.load(std::memory_order_relaxed) != (uint64_t)(uintptr_t)samp) return 0u;
    if (iv->bl_tex_lay.load(std::memory_order_relaxed) != (uint32_t)lay) return 0u;
    return iv->bl_tex_slot.load(std::memory_order_relaxed);
}
static inline void sm_bindless_store_iv_tex_cache_locked(SmDevice* dev, SmImageView* iv, VkSampler samp, VkImageLayout lay, uint32_t slot) {
    if (!iv || !samp || slot == 0u) return;
    uint32_t g = dev->samp_destroy_gen.load(std::memory_order_relaxed);
    if (iv->bl_tex_sgen.load(std::memory_order_relaxed) != g) {
        iv->bl_tex_slot.store(slot, std::memory_order_relaxed);
        iv->bl_tex_lay.store((uint32_t)lay, std::memory_order_relaxed);
        iv->bl_tex_samp.store((uint64_t)(uintptr_t)samp, std::memory_order_relaxed);
        iv->bl_tex_sgen.store(g, std::memory_order_release);
    }
}
static uint32_t sm_bindless_reg_img_view(SmDevice* dev, SmImageView* iv, VkImageLayout lay) {
    if (!dev->rast.has_bindless || !iv || !iv->real_view) return 0u;
    uint32_t cached = sm_bindless_try_iv_cache(iv, lay);
    if (cached != 0u) return cached;
    uint32_t slot = sm_bindless_reg_img(dev, iv->real_view, lay);
    sm_bindless_store_iv_cache(iv, lay, slot);
    return slot;
}
uint32_t sm_bindless_reg_samp_locked(SmDevice* dev, VkSampler samp) {
    if (!dev->rast.has_bindless || !samp) return 0u;
    auto it = dev->rast.bl_samp_map.find(samp);
    if (it != dev->rast.bl_samp_map.end()) return it->second;
    uint32_t slot = sm_bl_alloc_slot(dev->rast.bl_samp_next, SM_BINDLESS_MAX_SAMP, dev->rast.bl_samp_free);
    if (slot == 0u) return 0u;
    VkDescriptorImageInfo di{samp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           2, slot, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &di, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_samp_map[samp] = slot;
    return slot;
}
uint32_t sm_bindless_reg_samp(SmDevice* dev, VkSampler samp) {
    if (!dev->rast.has_bindless || !samp) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    return sm_bindless_reg_samp_locked(dev, samp);
}
uint8_t sm_format_tbuf_kind(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_B8G8R8A8_UINT: case VK_FORMAT_A8B8G8R8_UINT_PACK32:
        case VK_FORMAT_A2R10G10B10_UINT_PACK32: case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_R16_UINT: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R64_UINT: case VK_FORMAT_R64G64_UINT: case VK_FORMAT_R64G64B64_UINT: case VK_FORMAT_R64G64B64A64_UINT:
            return 1u;
        case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_B8G8R8A8_SINT: case VK_FORMAT_A8B8G8R8_SINT_PACK32:
        case VK_FORMAT_A2R10G10B10_SINT_PACK32: case VK_FORMAT_A2B10G10R10_SINT_PACK32:
        case VK_FORMAT_R16_SINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32A32_SINT:
        case VK_FORMAT_R64_SINT: case VK_FORMAT_R64G64_SINT: case VK_FORMAT_R64G64B64_SINT: case VK_FORMAT_R64G64B64A64_SINT:
            return 2u;
        default:
            return 0u;
    }
}
uint32_t sm_bindless_reg_tbuf_kind_locked(SmDevice* dev, VkBufferView bv, uint8_t target_kind, uint64_t* out_res_id) {
    if (out_res_id) *out_res_id = 0ULL;
    if (!dev->rast.has_bindless_tbuf || !bv) return 0u;
    uint8_t kind = (target_kind <= 2u) ? target_kind : 0u;
    auto mit = dev->buf_view_meta.find(bv);
    if (mit != dev->buf_view_meta.end()) {
        if (out_res_id) *out_res_id = mit->second.res_id;
        if (mit->second.bl_slot[kind] != 0u) return mit->second.bl_slot[kind];
    }
    auto it = dev->rast.bl_tbuf_map[kind].find(bv);
    if (it != dev->rast.bl_tbuf_map[kind].end()) {
        if (mit != dev->buf_view_meta.end()) mit->second.bl_slot[kind] = it->second;
        return it->second;
    }
    uint32_t slot = sm_bl_alloc_slot(dev->rast.bl_tbuf_next[kind], dev->rast.bl_max_tbuf, dev->rast.bl_tbuf_free[kind]);
    if (slot == 0u) return 0u;
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.bindless_ds,
                           7u + (uint32_t)kind, slot, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, nullptr, nullptr, &bv};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &w, 0, nullptr);
    dev->rast.bl_tbuf_map[kind][bv] = slot;
    if (mit != dev->buf_view_meta.end()) mit->second.bl_slot[kind] = slot;
    return slot;
}
static uint32_t sm_bindless_reg_tbuf_locked(SmDevice* dev, VkBufferView bv, uint8_t& out_kind, uint64_t* out_res_id = nullptr) {
    out_kind = 0u;
    if (out_res_id) *out_res_id = 0ULL;
    if (!dev->rast.has_bindless_tbuf || !bv) return 0u;
    auto mit = dev->buf_view_meta.find(bv);
    uint8_t kind = (mit != dev->buf_view_meta.end() && mit->second.kind <= 2u) ? mit->second.kind : 0u;
    out_kind = kind;
    return sm_bindless_reg_tbuf_kind_locked(dev, bv, kind, out_res_id);
}
uint32_t sm_bindless_reg_tbuf(SmDevice* dev, VkBufferView bv, uint8_t& out_kind, uint64_t* out_res_id) {
    out_kind = 0u;
    if (out_res_id) *out_res_id = 0ULL;
    if (!dev->rast.has_bindless_tbuf || !bv) return 0u;
    std::lock_guard<std::mutex> lk(dev->mtx);
    return sm_bindless_reg_tbuf_locked(dev, bv, out_kind, out_res_id);
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks*) {
    if (!v) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_IVIEW, (uint64_t)(uintptr_t)v);
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sv = from_h<SmImageView>(v);
    if (dev->rast.has_bindless && sv->real_view) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto iit = dev->rast.bl_img_view_keys.find(sv->real_view);
        if (iit != dev->rast.bl_img_view_keys.end()) {
            for (uint64_t k : iit->second) sm_bl_erase_and_free(dev->rast.bl_img_map, k, dev->rast.bl_img_free);
            dev->rast.bl_img_view_keys.erase(iit);
        }
        auto i3it = dev->rast.bl_img3d_view_keys.find(sv->real_view);
        if (i3it != dev->rast.bl_img3d_view_keys.end()) {
            for (uint64_t k : i3it->second) sm_bl_erase_and_free(dev->rast.bl_img3d_map, k, dev->rast.bl_img3d_free);
            dev->rast.bl_img3d_view_keys.erase(i3it);
        }
        auto icit = dev->rast.bl_cube_view_keys.find(sv->real_view);
        if (icit != dev->rast.bl_cube_view_keys.end()) {
            for (uint64_t k : icit->second) sm_bl_erase_and_free(dev->rast.bl_cube_map, k, dev->rast.bl_cube_free);
            dev->rast.bl_cube_view_keys.erase(icit);
        }
        auto icait = dev->rast.bl_cubearr_view_keys.find(sv->real_view);
        if (icait != dev->rast.bl_cubearr_view_keys.end()) {
            for (uint64_t k : icait->second) sm_bl_erase_and_free(dev->rast.bl_cubearr_map, k, dev->rast.bl_cubearr_free);
            dev->rast.bl_cubearr_view_keys.erase(icait);
        }
        auto iu3it = dev->rast.bl_uimg3d_view_keys.find(sv->real_view);
        if (iu3it != dev->rast.bl_uimg3d_view_keys.end()) {
            for (uint64_t k : iu3it->second) sm_bl_erase_and_free(dev->rast.bl_uimg3d_map, k, dev->rast.bl_uimg3d_free);
            dev->rast.bl_uimg3d_view_keys.erase(iu3it);
        }
        auto iu2it = dev->rast.bl_uimg2d_view_keys.find(sv->real_view);
        if (iu2it != dev->rast.bl_uimg2d_view_keys.end()) {
            for (uint64_t k : iu2it->second) sm_bl_erase_and_free(dev->rast.bl_uimg2d_map, k, dev->rast.bl_uimg2d_free);
            dev->rast.bl_uimg2d_view_keys.erase(iu2it);
        }
        auto i2ait = dev->rast.bl_img2darr_view_keys.find(sv->real_view);
        if (i2ait != dev->rast.bl_img2darr_view_keys.end()) {
            for (uint64_t k : i2ait->second) sm_bl_erase_and_free(dev->rast.bl_img2darr_map, k, dev->rast.bl_img2darr_free);
            dev->rast.bl_img2darr_view_keys.erase(i2ait);
        }
        auto vit = dev->rast.bl_tex_view_keys.find(sv->real_view);
        if (vit != dev->rast.bl_tex_view_keys.end()) {
            for (uint64_t k : vit->second) sm_bl_erase_and_free(dev->rast.bl_tex_map, k, dev->rast.bl_tex_free);
            dev->rast.bl_tex_view_keys.erase(vit);
        }
        // v2.0 O(1) invalidation (zero O(N) scan of ds_res_bindings!)
        dev->live_iview_id.erase(sv->real_view);
        dev->ds_res_gen.fetch_add(1, std::memory_order_release);
        dev->ds_destroy_gen.fetch_add(1, std::memory_order_release);
    }
    dev->fn.DestroyImageView(dev->real_dev, sv->real_view, nullptr);
    delete sv;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSampler(VkDevice d, const VkSamplerCreateInfo* ci, const VkAllocationCallbacks* a, VkSampler* s) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkResult r = dev->fn.CreateSampler(dev->real_dev, ci, a, s);
    if (r == VK_SUCCESS && s && *s != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->live_samp_id[*s] = dev->next_res_id.fetch_add(1, std::memory_order_relaxed);
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_sampler(*s, ci);
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroySampler(VkDevice d, VkSampler s, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (s) {
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_SAMP, (uint64_t)(uintptr_t)s);
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->samp_destroy_gen.fetch_add(1u, std::memory_order_release);
        dev->live_samp_id.erase(s);
        for (auto& sc : dev->samp_bl_cache) if (sc.samp == s) { sc.samp = VK_NULL_HANDLE; sc.slot = 0; sc.res_id = 0; }
        if (dev->rast.has_bindless) {
            sm_bl_erase_and_free(dev->rast.bl_samp_map, s, dev->rast.bl_samp_free);
            auto sit = dev->rast.bl_tex_samp_keys.find(s);
            if (sit != dev->rast.bl_tex_samp_keys.end()) {
                for (uint64_t k : sit->second) sm_bl_erase_and_free(dev->rast.bl_tex_map, k, dev->rast.bl_tex_free);
                dev->rast.bl_tex_samp_keys.erase(sit);
            }
            dev->ds_res_gen.fetch_add(1, std::memory_order_release);
            dev->ds_destroy_gen.fetch_add(1, std::memory_order_release);
        }
    }
    dev->fn.DestroySampler(dev->real_dev, s, a);
}

// =============================================================================
// Shaders, DescriptorSets, RenderPass, Framebuffer, PipelineLayouts, Pipelines
// =============================================================================
// Exact SPIR-V static type analysis: returns true ONLY if the module both declares
// OpCapability PhysicalStorageBufferAddresses (5347) AND executes a memory write
// (OpStore / OpCopyMemory* / mutating OpAtomic*) through a PhysicalStorageBuffer (5349) pointer!
uint8_t sm_spirv_bda_write_mode(const uint32_t* w, size_t byte_sz) {
    if (!w || byte_sz < 20u || w[0] != 0x07230203u) return 0u;
    size_t nw = byte_sz / 4u;
    uint32_t bound = w[3];
    bool has_cap = false;
    for (size_t pos = 5u; pos < nw; ) {
        uint32_t hdr = w[pos];
        uint32_t wc = hdr >> 16u;
        uint32_t op = hdr & 0xFFFFu;
        if (wc == 0u || pos + wc > nw) break;
        if (op == 17u /* OpCapability */) {
            if (wc >= 2u && w[pos + 1u] == 5347u /* PhysicalStorageBufferAddresses */) {
                has_cap = true;
                break;
            }
        } else if (op != 10u && op != 11u && op != 14u && op != 15u && op != 16u) {
            break;
        }
        pos += wc;
    }
    if (!has_cap) return 0u;
    if (bound == 0u || bound > 4194304u) return 2u; // conservative fallback on huge/malformed bound
    constexpr uint8_t F_PSB_TYPE  = 1u << 0;
    constexpr uint8_t F_PSB_VAL   = 1u << 1;
    constexpr uint8_t F_PUSH_PTR  = 1u << 2;
    constexpr uint8_t F_LOCAL_VAR = 1u << 3;
    constexpr uint8_t F_HAS_PUSH  = 1u << 4;
    constexpr uint8_t F_EXT_MEM   = 1u << 5;
    std::vector<uint8_t> fl(bound, 0u);
    std::vector<uint32_t> local_root(bound, 0u);
    bool any_psb_type = false;
    for (size_t pos = 5u; pos < nw; ) {
        uint32_t hdr = w[pos], wc = hdr >> 16u, op = hdr & 0xFFFFu;
        if (wc == 0u || pos + wc > nw) break;
        if ((op == 32u /* OpTypePointer */ || op == 39u /* OpTypeForwardPointer */) && wc >= 3u) {
            uint32_t tid = w[pos + 1u];
            if (w[pos + 2u] == 5349u && tid < bound) { fl[tid] |= F_PSB_TYPE; any_psb_type = true; }
        } else if (op == 59u /* OpVariable */ && wc >= 4u) {
            uint32_t rt = w[pos + 1u], rid = w[pos + 2u], sc = w[pos + 3u];
            if (rid < bound) {
                if (rt < bound && (fl[rt] & F_PSB_TYPE)) fl[rid] |= F_PSB_VAL;
                if (sc == 9u /* PushConstant */) fl[rid] |= (F_PUSH_PTR | F_HAS_PUSH);
                else if (sc == 6u /* Private */ || sc == 7u /* Function */) { fl[rid] |= F_LOCAL_VAR; local_root[rid] = rid; }
                else if (sc == 0u || sc == 2u || sc == 4u || sc == 5u || sc == 11u || sc == 12u || sc == 5349u) fl[rid] |= F_EXT_MEM;
            }
        }
        pos += wc;
    }
    if (!any_psb_type) return 0u;
    for (int iter = 0; iter < 6; ++iter) {
        bool changed = false;
        auto upd = [&](uint32_t id, uint8_t bits) {
            if (id < bound && (fl[id] & bits) != bits) { fl[id] |= bits; changed = true; }
        };
        for (size_t pos = 5u; pos < nw; ) {
            uint32_t hdr = w[pos], wc = hdr >> 16u, op = hdr & 0xFFFFu;
            if (wc == 0u || pos + wc > nw) break;
            switch (op) {
                case 61u: /* OpLoad */
                    if (wc >= 4u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u], ptr = w[pos + 3u];
                        if (rid < bound && ptr < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            uint8_t pf = fl[ptr];
                            if (pf & F_PUSH_PTR) nf |= F_HAS_PUSH;
                            if (pf & F_LOCAL_VAR) {
                                nf |= (pf & (F_HAS_PUSH | F_EXT_MEM));
                                uint32_t lr = local_root[ptr];
                                if (lr < bound) nf |= (fl[lr] & (F_HAS_PUSH | F_EXT_MEM));
                            }
                            if (pf & (F_EXT_MEM | F_PSB_VAL)) nf |= F_EXT_MEM;
                            upd(rid, nf);
                        }
                    }
                    break;
                case 62u: /* OpStore */
                    if (wc >= 3u) {
                        uint32_t dst = w[pos + 1u], src = w[pos + 2u];
                        if (dst < bound && src < bound && (fl[dst] & F_LOCAL_VAR)) {
                            uint8_t sf = fl[src] & (F_HAS_PUSH | F_EXT_MEM);
                            upd(dst, sf);
                            if (local_root[dst] < bound) upd(local_root[dst], sf);
                        }
                    }
                    break;
                case 65u: case 66u: case 67u: case 70u: /* Op*AccessChain */
                    if (wc >= 4u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u], base = w[pos + 3u];
                        if (rid < bound && base < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            nf |= (fl[base] & (F_PUSH_PTR | F_LOCAL_VAR | F_HAS_PUSH | F_EXT_MEM));
                            if (local_root[base] && local_root[rid] != local_root[base]) { local_root[rid] = local_root[base]; changed = true; }
                            for (size_t k = 4u; k < wc; ++k) if (w[pos + k] < bound && (fl[w[pos + k]] & F_EXT_MEM)) nf |= F_EXT_MEM;
                            upd(rid, nf);
                        }
                    }
                    break;
                case 81u: case 83u: case 113u: case 114u: case 117u: case 120u: case 124u:
                    if (wc >= 4u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u], src = w[pos + 3u];
                        if (rid < bound && src < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            nf |= (fl[src] & (F_HAS_PUSH | F_EXT_MEM));
                            upd(rid, nf);
                        }
                    }
                    break;
                case 79u: /* OpVectorShuffle */
                    if (wc >= 5u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u], s0 = w[pos + 3u], s1 = w[pos + 4u];
                        if (rid < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            if (s0 < bound) nf |= (fl[s0] & (F_HAS_PUSH | F_EXT_MEM));
                            if (s1 < bound) nf |= (fl[s1] & (F_HAS_PUSH | F_EXT_MEM));
                            upd(rid, nf);
                        }
                    }
                    break;
                case 80u: case 82u: case 128u: case 130u: case 132u: case 169u:
                case 194u: case 195u: case 196u: case 197u: case 198u: case 199u:
                    if (wc >= 4u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u];
                        if (rid < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            for (size_t k = 3u; k < wc; ++k) if (w[pos + k] < bound) nf |= (fl[w[pos + k]] & (F_HAS_PUSH | F_EXT_MEM));
                            upd(rid, nf);
                        }
                    }
                    break;
                case 245u: /* OpPhi */
                    if (wc >= 5u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u];
                        if (rid < bound) {
                            uint8_t nf = (rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u;
                            for (size_t k = 3u; k + 1u < wc; k += 2u) if (w[pos + k] < bound) nf |= (fl[w[pos + k]] & (F_HAS_PUSH | F_EXT_MEM));
                            upd(rid, nf);
                        }
                    }
                    break;
                case 1u: case 46u: case 55u: case 57u:
                    if (wc >= 3u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u];
                        if (rid < bound) {
                            uint8_t nf = F_EXT_MEM | ((rt < bound && (fl[rt] & F_PSB_TYPE)) ? F_PSB_VAL : 0u);
                            upd(rid, nf);
                        }
                    }
                    break;
                default:
                    if (wc >= 3u && op != 32u && op != 39u && op != 59u && op != 71u && op != 72u) {
                        uint32_t rt = w[pos + 1u], rid = w[pos + 2u];
                        if (rt < bound && rid < bound && (fl[rt] & F_PSB_TYPE)) upd(rid, F_PSB_VAL | F_EXT_MEM);
                    }
                    break;
            }
            pos += wc;
        }
        if (!changed) break;
    }
    bool any_write = false, any_non_push = false;
    for (size_t pos = 5u; pos < nw; ) {
        uint32_t hdr = w[pos], wc = hdr >> 16u, op = hdr & 0xFFFFu;
        if (wc == 0u || pos + wc > nw) break;
        uint32_t tgt = bound;
        switch (op) {
            case 62u: case 63u: case 64u: case 228u: case 319u:
                if (wc >= 2u) tgt = w[pos + 1u];
                break;
            case 229u: case 230u: case 231u: case 232u: case 233u: case 234u: case 235u:
            case 236u: case 237u: case 238u: case 239u: case 240u: case 241u: case 242u:
            case 318u: case 5614u: case 5615u: case 6035u:
                if (wc >= 4u) tgt = w[pos + 3u];
                break;
            default: break;
        }
        if (tgt < bound && (fl[tgt] & F_PSB_VAL)) {
            any_write = true;
            if ((fl[tgt] & F_EXT_MEM) != 0u || (fl[tgt] & F_HAS_PUSH) == 0u) any_non_push = true;
        }
        pos += wc;
    }
    return !any_write ? 0u : (any_non_push ? 2u : 1u);
}
// Opt 26.2: Exact SPIR-V static storage-image write analysis.
// Returns true ONLY if the module executes OpImageWrite (99) or OpImageTexelPointer (60).
bool sm_spirv_writes_storage_image(const uint32_t* w, size_t byte_sz) {
    if (!w || byte_sz < 20u || w[0] != sm_spv::kMagicNumber) return true; // conservative fallback on malformed SPIR-V
    const size_t nw = byte_sz / 4u;
    for (size_t pos = 5u; pos < nw; ) {
        uint32_t hdr = w[pos];
        uint32_t wc = hdr >> 16u;
        uint32_t op = hdr & 0xFFFFu;
        if (wc == 0u || pos + wc > nw) return true;
        if (op == sm_spv::OpImageWrite || op == sm_spv::OpImageTexelPointer) return true;
        pos += wc;
    }
    return false;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo* ci, const VkAllocationCallbacks*, VkShaderModule* out) {
    if (!d || !ci || !out || !ci->pCode || ci->codeSize < 20u || (ci->codeSize & 3u) != 0u)
        return VK_ERROR_INITIALIZATION_FAILED;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkShaderModule rm = VK_NULL_HANDLE;
    // Backend creation is best-effort for graphics-only SPIR-V modules that SMRast lowers to compute,
    // so only fail here if host allocation fails or input SPIR-V header is malformed.
    VkResult r_be = dev->fn.CreateShaderModule(dev->real_dev, ci, nullptr, &rm);
    if (r_be != VK_SUCCESS) rm = VK_NULL_HANDLE;
    auto* sm = new (std::nothrow) SmShaderModule();
    if (!sm) {
        if (rm) dev->fn.DestroyShaderModule(dev->real_dev, rm, nullptr);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    sm->real_mod = rm;
    sm->spirv.assign(ci->pCode, ci->pCode + ci->codeSize / 4);
    sm->bda_write_mode = sm_spirv_bda_write_mode(ci->pCode, ci->codeSize);
    sm->writes_storage_img = sm_spirv_writes_storage_image(ci->pCode, ci->codeSize);
    *out = to_h<VkShaderModule>(sm);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_shader_module((uint64_t)(uintptr_t)(*out), ci->pCode, ci->codeSize);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyShaderModule(VkDevice d, VkShaderModule m, const VkAllocationCallbacks*) {
    if (!m) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_MOD, (uint64_t)(uintptr_t)m);
    auto* sm = from_h<SmShaderModule>(m);
    if (sm->real_mod) reinterpret_cast<SmDevice*>(d)->fn.DestroyShaderModule(reinterpret_cast<SmDevice*>(d)->real_dev, sm->real_mod, nullptr);
    delete sm;
}

struct SmSanitizedMutPNext {
    VkMutableDescriptorTypeCreateInfoEXT mut_copy{};
    std::vector<VkMutableDescriptorTypeListEXT> lists;
    std::vector<std::vector<VkDescriptorType>> types;
    VkDescriptorSetLayoutBindingFlagsCreateInfo bf_copy{};
    const void* sanitize(const void* orig_pNext) {
        const VkMutableDescriptorTypeCreateInfoEXT* mut = nullptr;
        const VkDescriptorSetLayoutBindingFlagsCreateInfo* bf = nullptr;
        bool need = false;
        for (const auto* pn = reinterpret_cast<const VkBaseInStructure*>(orig_pNext); pn; pn = pn->pNext) {
            if (pn->sType == VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT) {
                mut = reinterpret_cast<const VkMutableDescriptorTypeCreateInfoEXT*>(pn);
                for (uint32_t i = 0; i < mut->mutableDescriptorTypeListCount; ++i) {
                    const auto& l = mut->pMutableDescriptorTypeLists[i];
                    for (uint32_t j = 0; j < l.descriptorTypeCount; ++j) {
                        if (l.pDescriptorTypes[j] == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR ||
                            l.pDescriptorTypes[j] == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
                            need = true;
                        }
                    }
                }
            } else if (pn->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) {
                bf = reinterpret_cast<const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(pn);
            }
        }
        if (!need || !mut) return orig_pNext;
        lists.resize(mut->mutableDescriptorTypeListCount);
        types.resize(mut->mutableDescriptorTypeListCount);
        for (uint32_t i = 0; i < mut->mutableDescriptorTypeListCount; ++i) {
            const auto& l = mut->pMutableDescriptorTypeLists[i];
            for (uint32_t j = 0; j < l.descriptorTypeCount; ++j) {
                VkDescriptorType dt = l.pDescriptorTypes[j];
                if (dt == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) dt = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                else if (dt == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)      dt = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                if (std::find(types[i].begin(), types[i].end(), dt) == types[i].end()) types[i].push_back(dt);
            }
            lists[i].descriptorTypeCount = (uint32_t)types[i].size();
            lists[i].pDescriptorTypes = types[i].data();
        }
        mut_copy = *mut;
        mut_copy.mutableDescriptorTypeListCount = (uint32_t)lists.size();
        mut_copy.pMutableDescriptorTypeLists = lists.data();
        mut_copy.pNext = nullptr;
        if (bf) {
            bf_copy = *bf;
            bf_copy.pNext = &mut_copy;
            return &bf_copy;
        }
        return &mut_copy;
    }
};

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, const VkAllocationCallbacks*, VkDescriptorSetLayout* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    // Allow every descriptor binding (UBO, SSBO, Sampler) to be accessed from COMPUTE stage too!
    std::vector<VkDescriptorSetLayoutBinding> b(ci->bindingCount);
    uint32_t dyn_cnt = 0;
    std::vector<std::pair<uint32_t, VkDescriptorSetLayoutBinding>> dyn_sorted;
    // Track bindings whose UBO array descriptors are promoted to STORAGE_BUFFER to bypass Hopper GPCCLIENT_GCC faults
    const VkMutableDescriptorTypeCreateInfoEXT* mut_ci = nullptr;
    const VkDescriptorSetLayoutBindingFlagsCreateInfo* bf_ci = nullptr;
    for (const auto* pn = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); pn; pn = pn->pNext) {
        if (pn->sType == VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT)
            mut_ci = reinterpret_cast<const VkMutableDescriptorTypeCreateInfoEXT*>(pn);
        else if (pn->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO)
            bf_ci = reinterpret_cast<const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(pn);
    }
    std::vector<uint32_t> promo_bindings;
    std::vector<SmImmutSampSlot> immut_samps;
    bool is_bindless_heap = false;
    for (uint32_t i = 0; i < ci->bindingCount; ++i) {
        b[i] = ci->pBindings[i];
        b[i].stageFlags = (VkShaderStageFlags)VK_SHADER_STAGE_COMPUTE_BIT;
        if (b[i].pImmutableSamplers && b[i].descriptorCount >= 1u && b[i].pImmutableSamplers[0] != VK_NULL_HANDLE &&
            (b[i].descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER || b[i].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
            immut_samps.push_back({b[i].binding, b[i].pImmutableSamplers[0]});
        }
        if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        }
        if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        VkDescriptorBindingFlags bfl = (bf_ci && i < bf_ci->bindingCount) ? bf_ci->pBindingFlags[i] : 0u;
        bool is_var_cnt = ((bfl & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0u);
        // Opt 14.2: Only mark genuine giant DX12 descriptor heaps (>=4096 descriptors) as overflow on alloc;
        // NEVER mark small 1..64-entry UPDATE_AFTER_BIND/MUTABLE sets that rely on exact per-resource hazard tracking!
        if (b[i].descriptorCount >= 4096u) {
            is_bindless_heap = true;
        }
        if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
            bool has_ubo = false, has_ssbo = false;
            if (mut_ci && i < mut_ci->mutableDescriptorTypeListCount) {
                const auto& ml = mut_ci->pMutableDescriptorTypeLists[i];
                for (uint32_t t = 0; t < ml.descriptorTypeCount; ++t) {
                    if (ml.pDescriptorTypes[t] == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) has_ubo = true;
                    else if (ml.pDescriptorTypes[t] == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) has_ssbo = true;
                }
            }
            if (has_ubo && has_ssbo) promo_bindings.push_back(b[i].binding);
        } else if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && (b[i].descriptorCount > 1u || is_var_cnt)) {
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            promo_bindings.push_back(b[i].binding);
        }
        if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
            b[i].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
            dyn_cnt += b[i].descriptorCount;
            dyn_sorted.push_back({b[i].binding, b[i]});
        }
    }
    std::sort(dyn_sorted.begin(), dyn_sorted.end(), [](const auto& a, const auto& c) { return a.first < c.first; });
    std::vector<SmDynUboDesc> dyn_ubos;
    std::vector<SmDynBindSlot> dyn_slots;
    uint32_t dslot = 0;
    for (const auto& kv : dyn_sorted) {
        dyn_slots.push_back({kv.second.binding, dslot, kv.second.descriptorCount});
        if (kv.second.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && kv.second.descriptorCount == 1) {
            dyn_ubos.push_back({0u, kv.second.binding, dslot});
        }
        dslot += kv.second.descriptorCount;
    }
    VkDescriptorSetLayoutCreateInfo mci = *ci;
    SmSanitizedMutPNext mut_san;
    mci.pNext = mut_san.sanitize(ci->pNext);
    mci.pBindings = b.data();
    VkResult r = dev->fn.CreateDescriptorSetLayout(dev->real_dev, &mci, nullptr, out);
    if (r == VK_SUCCESS && *out) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->dsl_id_map[*out] = dev->dsl_id_seq++;
        dev->dsl_dyn_counts[*out] = dyn_cnt;
        if (!dyn_ubos.empty()) dev->dsl_dyn_ubos[*out] = std::move(dyn_ubos);
        if (!dyn_slots.empty()) dev->dsl_dyn_slots[*out] = std::move(dyn_slots);
        if (!promo_bindings.empty()) dev->ubo_arr_dsl_bindings[*out] = std::move(promo_bindings);
        if (is_bindless_heap) dev->bindless_heap_dsls.insert(*out);
        if (!immut_samps.empty()) dev->dsl_immut_samps[*out] = std::move(immut_samps);
    }
    if (r == VK_SUCCESS && *out && __builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_dsl(*out, ci);
    return r;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout l, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (l && __builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_DSL, (uint64_t)(uintptr_t)l);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->dsl_id_map.erase(l);
        dev->dsl_dyn_counts.erase(l);
        dev->dsl_dyn_ubos.erase(l);
        dev->dsl_dyn_slots.erase(l);
        dev->ubo_arr_dsl_bindings.erase(l);
        dev->bindless_heap_dsls.erase(l);
        dev->dsl_immut_samps.erase(l);
    }
    dev->fn.DestroyDescriptorSetLayout(dev->real_dev, l, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDescriptorPool(VkDevice d, const VkDescriptorPoolCreateInfo* ci, const VkAllocationCallbacks* a, VkDescriptorPool* p) {
    // Ensure pools sized for non-mutable UBO arrays also have STORAGE_BUFFER capacity,
    // and map INPUT_ATTACHMENT capacity to SAMPLED_IMAGE for compute subpassLoad() lowering!
    std::vector<VkDescriptorPoolSize> ps;
    VkDescriptorPoolCreateInfo mci = *ci;
    uint32_t extra_sb = 0, extra_si = 0;
    bool has_inp = false;
    for (uint32_t i = 0; i < ci->poolSizeCount; ++i) {
        if (ci->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && ci->pPoolSizes[i].descriptorCount > 1u)
            extra_sb += ci->pPoolSizes[i].descriptorCount;
        if (ci->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
            extra_sb += ci->pPoolSizes[i].descriptorCount;
            has_inp = true;
        }
        if (ci->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
            extra_si += ci->pPoolSizes[i].descriptorCount;
            has_inp = true;
        }
    }
    if (extra_sb > 0 || has_inp) {
        for (uint32_t i = 0; i < ci->poolSizeCount; ++i) {
            if (ci->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
                ci->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) continue;
            ps.push_back(ci->pPoolSizes[i]);
        }
        if (extra_sb > 0) {
            bool merged = false;
            for (auto& s : ps) {
                if (s.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) { s.descriptorCount += extra_sb; merged = true; break; }
            }
            if (!merged) ps.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, extra_sb});
        }
        if (extra_si > 0) {
            bool merged = false;
            for (auto& s : ps) {
                if (s.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) { s.descriptorCount += extra_si; merged = true; break; }
            }
            if (!merged) ps.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, extra_si});
        }
        mci.poolSizeCount = (uint32_t)ps.size();
        mci.pPoolSizes = ps.data();
    }
    SmSanitizedMutPNext mut_san;
    mci.pNext = mut_san.sanitize(ci->pNext);
    return reinterpret_cast<SmDevice*>(d)->fn.CreateDescriptorPool(reinterpret_cast<SmDevice*>(d)->real_dev, &mci, a, p);
}
static inline uint32_t sm_ds_cache_idx(VkDescriptorSet ds) {
    return (uint32_t)((((uintptr_t)ds >> 4) * 2654435761u) & 63u);
}
SmDevice::SmDsMeta* sm_get_or_alloc_ds_meta_locked(SmDevice* dev, VkDescriptorSet ds) {
    uint32_t ci = sm_ds_cache_idx(ds);
    auto& ce = dev->ds_meta_cache[ci];
    if (ce.ds == ds && ce.meta) return ce.meta;
    auto it = dev->ds_meta_map.find(ds);
    if (it != dev->ds_meta_map.end()) {
        ce.ds = ds; ce.meta = it->second;
        return it->second;
    }
    SmDevice::SmDsMeta* m = nullptr;
    if (!dev->ds_meta_free.empty()) {
        m = dev->ds_meta_free.back();
        dev->ds_meta_free.pop_back();
        m->clear();
    } else {
        m = new SmDevice::SmDsMeta();
        m->res.reserve(16);
        m->dyn.reserve(8);
        m->imgs.reserve(8);
        m->bufs.reserve(16);
    }
    dev->ds_meta_map.emplace(ds, m);
    ce.ds = ds; ce.meta = m;
    return m;
}
SmDevice::SmDsMeta* sm_find_ds_meta_locked(const SmDevice* dev, VkDescriptorSet ds) {
    uint32_t ci = sm_ds_cache_idx(ds);
    const auto& ce = dev->ds_meta_cache[ci];
    if (ce.ds == ds && ce.meta) return ce.meta;
    auto it = dev->ds_meta_map.find(ds);
    return (it != dev->ds_meta_map.end()) ? it->second : nullptr;
}
static inline uint32_t sm_ds_fast_hash(uint64_t ds_u) {
    return (uint32_t)((((ds_u >> 4) ^ (ds_u >> 17)) * 2654435761ULL) & (SmDevice::DS_FAST_CAP - 1u));
}
static inline void sm_ds_fast_upsert_locked(SmDevice* dev, VkDescriptorSet ds, uint32_t or_flags,
                                            bool set_ubo, uint64_t promo_bmask, bool promo_hi) {
    const uint64_t ds_u = (uint64_t)(uintptr_t)ds;
    if (ds_u == 0ULL) return;
    constexpr uint32_t MASK = SmDevice::DS_FAST_CAP - 1u;
    const uint32_t ubo_f = set_ubo ? (0x8u | (promo_hi ? 0x10u : 0u)) : 0u;
    uint32_t p = sm_ds_fast_hash(ds_u);
    uint32_t slot = SmDevice::DS_FAST_CAP;
    bool found = false;
    for (uint32_t step = 0; step < SmDevice::DS_FAST_CAP; ++step) {
        uint64_t cur = dev->ds_fast[p].ds.load(std::memory_order_relaxed);
        if (cur == ds_u) { slot = p; found = true; break; }
        if (cur == 0ULL) { slot = p; break; }
        p = (p + 1u) & MASK;
    }
    if (found) {
        uint32_t cur_f = dev->ds_fast[slot].flags.load(std::memory_order_relaxed);
        uint32_t new_f = cur_f | or_flags | ubo_f;
        uint64_t cur_pm = dev->ds_fast[slot].promo_bmask.load(std::memory_order_relaxed);
        if (new_f == cur_f && (!set_ubo || cur_pm == promo_bmask)) return;
        uint64_t seq = dev->ds_fast_seq.load(std::memory_order_relaxed);
        dev->ds_fast_seq.store(seq + 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        if (set_ubo) dev->ds_fast[slot].promo_bmask.store(promo_bmask, std::memory_order_relaxed);
        dev->ds_fast[slot].flags.store(new_f, std::memory_order_relaxed);
        dev->ds_fast_seq.store(seq + 2ULL, std::memory_order_release);
        return;
    }
    uint32_t cnt = dev->ds_fast_cnt.load(std::memory_order_relaxed);
    if (slot >= SmDevice::DS_FAST_CAP || cnt >= SmDevice::DS_FAST_CAP - 64u) {
        bool drop_ubo = set_ubo;
        bool drop_meta = ((or_flags & (0x04u | 0x20u | 0x40u)) != 0u);
        if (drop_ubo || drop_meta) {
            uint64_t seq = dev->ds_fast_seq.load(std::memory_order_relaxed);
            dev->ds_fast_seq.store(seq + 1ULL, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            if (drop_ubo)  dev->ds_fast_ubo_exact.store(false, std::memory_order_relaxed);
            if (drop_meta) dev->ds_fast_meta_exact.store(false, std::memory_order_relaxed);
            dev->ds_fast_seq.store(seq + 2ULL, std::memory_order_release);
        }
        return;
    }
    uint64_t seq = dev->ds_fast_seq.load(std::memory_order_relaxed);
    dev->ds_fast_seq.store(seq + 1ULL, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    dev->ds_fast[slot].ds.store(ds_u, std::memory_order_relaxed);
    dev->ds_fast[slot].promo_bmask.store(set_ubo ? promo_bmask : 0ULL, std::memory_order_relaxed);
    dev->ds_fast[slot].flags.store(or_flags | ubo_f, std::memory_order_relaxed);
    dev->ds_fast_cnt.store(cnt + 1u, std::memory_order_relaxed);
    dev->ds_fast_seq.store(seq + 2ULL, std::memory_order_release);
}
static inline void sm_ds_fast_erase_locked(SmDevice* dev, VkDescriptorSet ds) {
    const uint64_t ds_u = (uint64_t)(uintptr_t)ds;
    if (ds_u == 0ULL) return;
    constexpr uint32_t MASK = SmDevice::DS_FAST_CAP - 1u;
    uint32_t p = sm_ds_fast_hash(ds_u);
    uint32_t idx = SmDevice::DS_FAST_CAP;
    for (uint32_t step = 0; step < SmDevice::DS_FAST_CAP; ++step) {
        uint64_t cur = dev->ds_fast[p].ds.load(std::memory_order_relaxed);
        if (cur == ds_u) { idx = p; break; }
        if (cur == 0ULL) return;
        p = (p + 1u) & MASK;
    }
    if (idx >= SmDevice::DS_FAST_CAP) return;
    uint32_t cnt = dev->ds_fast_cnt.load(std::memory_order_relaxed);
    uint64_t seq = dev->ds_fast_seq.load(std::memory_order_relaxed);
    dev->ds_fast_seq.store(seq + 1ULL, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    uint32_t cur = idx;
    uint32_t next = (cur + 1u) & MASK;
    while (true) {
        uint64_t nds = dev->ds_fast[next].ds.load(std::memory_order_relaxed);
        if (nds == 0ULL) break;
        uint32_t home = sm_ds_fast_hash(nds);
        bool should_move = (cur < next) ? (home <= cur || home > next) : (home <= cur && home > next);
        if (should_move) {
            dev->ds_fast[cur].ds.store(nds, std::memory_order_relaxed);
            dev->ds_fast[cur].promo_bmask.store(dev->ds_fast[next].promo_bmask.load(std::memory_order_relaxed), std::memory_order_relaxed);
            dev->ds_fast[cur].flags.store(dev->ds_fast[next].flags.load(std::memory_order_relaxed), std::memory_order_relaxed);
            cur = next;
        }
        next = (next + 1u) & MASK;
    }
    dev->ds_fast[cur].ds.store(0ULL, std::memory_order_relaxed);
    dev->ds_fast[cur].promo_bmask.store(0ULL, std::memory_order_relaxed);
    dev->ds_fast[cur].flags.store(0u, std::memory_order_relaxed);
    if (cnt > 0u) dev->ds_fast_cnt.store(cnt - 1u, std::memory_order_relaxed);
    dev->ds_fast_seq.store(seq + 2ULL, std::memory_order_release);
}
static inline void sm_sync_ds_fast_flags_locked(SmDevice* dev, VkDescriptorSet ds, SmDevice::SmDsMeta* dm) {
    uint8_t nf = (uint8_t)((dm->imgs_overflow ? 0x01u : 0u) |
                           (dm->bufs_overflow ? 0x02u : 0u) |
                           (dm->has_storage_img ? 0x04u : 0u) |
                           ((!dm->imgs.empty() || dm->imgs_overflow) ? 0x20u : 0u) |
                           ((!dm->bufs.empty() || dm->bufs_overflow) ? 0x40u : 0u));
    if (nf != dm->fast_flags) {
        dm->fast_flags = nf;
        sm_ds_fast_upsert_locked(dev, ds, (uint32_t)nf, false, 0ULL, false);
    }
}
// Lock-free O(1) seqlock lookup: returns 1 if found, 0 if consistently not found, -1 if writer busy (fallback to mtx).
int sm_ds_fast_lookup(const SmDevice* dev, VkDescriptorSet ds,
                                    uint32_t& out_flags, uint64_t& out_pmask,
                                    bool& out_ubo_exact, bool& out_meta_exact) {
    const uint64_t ds_u = (uint64_t)(uintptr_t)ds;
    if (ds_u == 0ULL) return -1;
    constexpr uint32_t MASK = SmDevice::DS_FAST_CAP - 1u;
    const uint32_t h = sm_ds_fast_hash(ds_u);
    for (int attempt = 0; attempt < 2; ++attempt) {
        uint64_t s1 = dev->ds_fast_seq.load(std::memory_order_acquire);
        if (s1 & 1ULL) continue;
        bool ubo_ex = dev->ds_fast_ubo_exact.load(std::memory_order_relaxed);
        bool meta_ex = dev->ds_fast_meta_exact.load(std::memory_order_relaxed);
        int found = 0;
        uint32_t f = 0u;
        uint64_t pm = 0ULL;
        uint32_t p = h;
        for (uint32_t step = 0; step < SmDevice::DS_FAST_CAP; ++step) {
            uint64_t cur = dev->ds_fast[p].ds.load(std::memory_order_relaxed);
            if (cur == ds_u) {
                f = dev->ds_fast[p].flags.load(std::memory_order_relaxed);
                pm = dev->ds_fast[p].promo_bmask.load(std::memory_order_relaxed);
                found = 1;
                break;
            }
            if (cur == 0ULL) break;
            p = (p + 1u) & MASK;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        uint64_t s2 = dev->ds_fast_seq.load(std::memory_order_relaxed);
        if (s1 == s2) {
            out_flags = f;
            out_pmask = pm;
            out_ubo_exact = ubo_ex;
            out_meta_exact = meta_ex;
            return found;
        }
    }
    return -1;
}
static inline void sm_cleanup_ds_locked(SmDevice* dev, VkDescriptorSet ds) {
    uint32_t ci = sm_ds_cache_idx(ds);
    if (dev->ds_meta_cache[ci].ds == ds) { dev->ds_meta_cache[ci].ds = VK_NULL_HANDLE; dev->ds_meta_cache[ci].meta = nullptr; }
    sm_ds_fast_erase_locked(dev, ds);
    dev->ubo_arr_set_bindings.erase(ds);
    auto it = dev->ds_meta_map.find(ds);
    if (it != dev->ds_meta_map.end()) {
        SmDevice::SmDsMeta* m = it->second;
        dev->ds_meta_map.erase(it);
        // Opt 25.2: Keep SmDsMeta alive in free-list until vkDestroyDevice so lock-free per-DS mat_cache pointers never dangle!
        m->clear();
        dev->ds_meta_free.push_back(m);
    }
}
static inline bool sm_record_ds_res_in_meta(SmDevice::SmDsMeta* m, uint32_t binding, const SmDsResourceRec& rec) {
    bool was_cached = m->mat_cached;
    if (binding < 64u) {
        uint64_t bit = 1ULL << binding;
        if ((m->res_bmask & bit) == 0ULL) {
            m->res_bmask |= bit;
            m->res.push_back({binding, rec});
            m->res_gen.fetch_add(1ULL, std::memory_order_release);
            return was_cached;
        }
    }
    for (auto& e : m->res) {
        if (e.binding == binding) {
            if (memcmp(&e.rec, &rec, sizeof(rec)) == 0) return false;
            e.rec = rec;
            m->res_gen.fetch_add(1ULL, std::memory_order_release);
            return was_cached;
        }
    }
    m->res.push_back({binding, rec});
    m->res_gen.fetch_add(1ULL, std::memory_order_release);
    return was_cached;
}
static inline bool sm_record_ds_dyn_in_meta(SmDevice::SmDsMeta* m, uint32_t binding, const SmDsBufBinding& rec) {
    bool was_cached = m->dyn_cached;
    for (auto& e : m->dyn) {
        if (e.binding == binding) {
            if (e.rec.real_buf == rec.real_buf && e.rec.base_offset == rec.base_offset && e.rec.res_id == rec.res_id) return false;
            e.rec = rec;
            return was_cached;
        }
    }
    m->dyn.push_back({binding, rec});
    return was_cached;
}
static inline bool sm_record_ds_res_locked(SmDevice* dev, VkDescriptorSet ds, uint32_t binding, const SmDsResourceRec& rec) {
    return sm_record_ds_res_in_meta(sm_get_or_alloc_ds_meta_locked(dev, ds), binding, rec);
}
static inline bool sm_record_ds_dyn_locked(SmDevice* dev, VkDescriptorSet ds, uint32_t binding, const SmDsBufBinding& rec) {
    return sm_record_ds_dyn_in_meta(sm_get_or_alloc_ds_meta_locked(dev, ds), binding, rec);
}
static inline const SmDsResourceRec* sm_find_ds_res_locked(const SmDevice* dev, VkDescriptorSet ds, uint32_t binding) {
    const auto* m = sm_find_ds_meta_locked(dev, ds);
    if (!m) return nullptr;
    for (const auto& e : m->res) if (e.binding == binding) return &e.rec;
    return nullptr;
}
static inline const SmDsBufBinding* sm_find_ds_dyn_locked(const SmDevice* dev, VkDescriptorSet ds, uint32_t binding) {
    const auto* m = sm_find_ds_meta_locked(dev, ds);
    if (!m) return nullptr;
    for (const auto& e : m->dyn) if (e.binding == binding) return &e.rec;
    return nullptr;
}
bool sm_res_rec_alive_locked(const SmDevice* dev, const SmDsResourceRec& r) {
    if (r.real_bview != VK_NULL_HANDLE) {
        auto it = dev->buf_view_meta.find(r.real_bview);
        return it != dev->buf_view_meta.end() && it->second.res_id == r.res_id;
    }
    if (r.real_view != VK_NULL_HANDLE) {
        auto it = dev->live_iview_id.find(r.real_view);
        return it != dev->live_iview_id.end() && it->second == r.res_id;
    }
    if (r.real_buf != VK_NULL_HANDLE) {
        auto it = dev->live_buf_id.find(r.real_buf);
        return it != dev->live_buf_id.end() && it->second == r.res_id;
    }
    if (r.real_samp != VK_NULL_HANDLE) {
        auto it = dev->live_samp_id.find(r.real_samp);
        return it != dev->live_samp_id.end() && it->second == r.res_id;
    }
    return true;
}

VKAPI_ATTR void VKAPI_CALL sm_DestroyDescriptorPool(VkDevice d, VkDescriptorPool p, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto pit = dev->pool_alloc_sets.find(p);
        if (pit != dev->pool_alloc_sets.end()) {
            for (VkDescriptorSet ds : pit->second) sm_cleanup_ds_locked(dev, ds);
            dev->pool_alloc_sets.erase(pit);
            dev->ds_res_gen.fetch_add(1, std::memory_order_release);
            dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
        }
        auto it = dev->pool_ubo_arr_sets.find(p);
        if (it != dev->pool_ubo_arr_sets.end()) {
            for (VkDescriptorSet ds : it->second) {
                dev->ubo_arr_set_bindings.erase(ds);
                sm_ds_fast_erase_locked(dev, ds);
            }
            dev->pool_ubo_arr_sets.erase(it);
        }
        dev->has_ubo_arr_sets.store(!dev->ubo_arr_set_bindings.empty(), std::memory_order_release);
        if (dev->ubo_arr_set_bindings.empty()) dev->ds_fast_ubo_exact.store(true, std::memory_order_release);
    }
    dev->fn.DestroyDescriptorPool(dev->real_dev, p, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetDescriptorPool(VkDevice d, VkDescriptorPool p, VkDescriptorPoolResetFlags f) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto pit = dev->pool_alloc_sets.find(p);
        if (pit != dev->pool_alloc_sets.end()) {
            for (VkDescriptorSet ds : pit->second) sm_cleanup_ds_locked(dev, ds);
            pit->second.clear();
            dev->ds_res_gen.fetch_add(1, std::memory_order_release);
            dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
        }
        auto it = dev->pool_ubo_arr_sets.find(p);
        if (it != dev->pool_ubo_arr_sets.end()) {
            for (VkDescriptorSet ds : it->second) {
                dev->ubo_arr_set_bindings.erase(ds);
                sm_ds_fast_erase_locked(dev, ds);
            }
            it->second.clear();
        }
        dev->has_ubo_arr_sets.store(!dev->ubo_arr_set_bindings.empty(), std::memory_order_release);
        if (dev->ubo_arr_set_bindings.empty()) dev->ds_fast_ubo_exact.store(true, std::memory_order_release);
    }
    return dev->fn.ResetDescriptorPool(dev->real_dev, p, f);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_AllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo* ai, VkDescriptorSet* s) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkResult r = dev->fn.AllocateDescriptorSets(dev->real_dev, ai, s);
    if (r == VK_SUCCESS && ai && s) {
        const VkDescriptorSetVariableDescriptorCountAllocateInfo* vdc = nullptr;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ai->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO) {
                vdc = reinterpret_cast<const VkDescriptorSetVariableDescriptorCountAllocateInfo*>(n);
                break;
            }
        }
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto& pset = dev->pool_alloc_sets[ai->descriptorPool];
        for (uint32_t i = 0; i < ai->descriptorSetCount; ++i) {
            pset.insert(s[i]);
            uint32_t var_cnt = (vdc && vdc->pDescriptorCounts && i < vdc->descriptorSetCount) ? vdc->pDescriptorCounts[i] : 0u;
            if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_alloc_ds(s[i], ai->pSetLayouts[i], var_cnt);
            auto it = dev->ubo_arr_dsl_bindings.find(ai->pSetLayouts[i]);
            const bool is_bl_heap = (dev->bindless_heap_dsls.count(ai->pSetLayouts[i]) > 0u);
            uint32_t fast_fl = 0u;
            if (is_bl_heap) {
                SmDevice::SmDsMeta* dm = sm_get_or_alloc_ds_meta_locked(dev, s[i]);
                dm->imgs_overflow = true;
                dm->bufs_overflow = true;
                dm->has_storage_img = true;
                fast_fl = 0x07u;
            }
            if (it != dev->ubo_arr_dsl_bindings.end()) {
                dev->ubo_arr_set_bindings[s[i]] = it->second;
                dev->pool_ubo_arr_sets[ai->descriptorPool].push_back(s[i]);
                dev->has_ubo_arr_sets.store(true, std::memory_order_release);
                uint64_t bm = 0ULL;
                bool hi = false;
                for (uint32_t pb : it->second) {
                    if (pb < 64u) bm |= (1ULL << pb);
                    else hi = true;
                }
                sm_ds_fast_upsert_locked(dev, s[i], fast_fl, true, bm, hi);
            } else if (is_bl_heap) {
                sm_ds_fast_upsert_locked(dev, s[i], fast_fl, false, 0ULL, false);
            }
        }
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_FreeDescriptorSets(VkDevice d, VkDescriptorPool p, uint32_t n, const VkDescriptorSet* s) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (s && n > 0) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto pit = dev->pool_alloc_sets.find(p);
        for (uint32_t i = 0; i < n; ++i) {
            sm_cleanup_ds_locked(dev, s[i]);
            if (pit != dev->pool_alloc_sets.end()) pit->second.erase(s[i]);
        }
        dev->has_ubo_arr_sets.store(!dev->ubo_arr_set_bindings.empty(), std::memory_order_release);
        dev->ds_res_gen.fetch_add(1, std::memory_order_release);
        dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
    }
    return dev->fn.FreeDescriptorSets(dev->real_dev, p, n, s);
}
// DX12 Opt Pack v7.2: Ultra-fast zero-stack-frame early exit for pure vkCopyDescriptorSets (wc==0, cc>0),
// which is 99.5% of vkd3d-proton descriptor heap traffic (16k+ calls/frame)!
static bool sm_update_ds_try_copy_only_fast(SmDevice* dev, uint32_t cc, const VkCopyDescriptorSet* cs) {
        const bool has_bl = dev->rast.has_bindless;
        bool all_noop = true;
        VkDescriptorSet c_last_src = VK_NULL_HANDLE, c_last_dst = VK_NULL_HANDLE;
        int c_last_csr = -1, c_last_cdr = -1;
        uint32_t c_last_csf = 0u, c_last_cdf = 0u;
        bool c_last_cme = false;
        for (uint32_t c = 0; c < cc; ++c) {
            if (cs[c].srcSet != c_last_src) {
                uint64_t cpm = 0ULL; bool cue = false;
                c_last_src = cs[c].srcSet;
                c_last_csr = sm_ds_fast_lookup(dev, c_last_src, c_last_csf, cpm, cue, c_last_cme);
            }
            if (c_last_csr < 0) { all_noop = false; break; }
            if (has_bl && cs[c].srcArrayElement == 0u && cs[c].dstArrayElement == 0u && cs[c].descriptorCount == 1u) {
                // Only skip bindless-slot-0 copy if BOTH src and dst are overflowed giant bindless heaps!
                if (c_last_csr != 1 || (c_last_csf & 0x03u) != 0x03u) { all_noop = false; break; }
                if (cs[c].dstSet != c_last_dst) {
                    uint64_t cpm = 0ULL; bool cue = false, cme2 = false;
                    c_last_dst = cs[c].dstSet;
                    c_last_cdr = sm_ds_fast_lookup(dev, c_last_dst, c_last_cdf, cpm, cue, cme2);
                }
                if (c_last_cdr != 1 || (c_last_cdf & 0x03u) != 0x03u) { all_noop = false; break; }
            }
            if (c_last_csr == 0) {
                if (!c_last_cme) { all_noop = false; break; }
                continue;
            }
            const bool s_img  = (c_last_csf & 0x20u) != 0u;
            const bool s_buf  = (c_last_csf & 0x40u) != 0u;
            const bool s_stor = (c_last_csf & 0x04u) != 0u;
            if (!s_img && !s_buf && !s_stor) continue;
            if (cs[c].dstSet != c_last_dst) {
                uint64_t cpm = 0ULL; bool cue = false, cme2 = false;
                c_last_dst = cs[c].dstSet;
                c_last_cdr = sm_ds_fast_lookup(dev, c_last_dst, c_last_cdf, cpm, cue, cme2);
            }
            if (c_last_cdr != 1 || (s_img && (c_last_cdf & 0x01u) == 0u) || (s_buf && (c_last_cdf & 0x02u) == 0u) || (s_stor && (c_last_cdf & 0x04u) == 0u)) {
                all_noop = false; break;
            }
        }
        if (__builtin_expect(all_noop, 1)) {
            if (__builtin_expect(g_sm_cpu_prof_env, 0)) {
                uint64_t t0 = sm_prof_now_ns();
                dev->fn.UpdateDescriptorSets(dev->real_dev, 0u, nullptr, cc, cs);
                uint64_t dt = sm_prof_now_ns() - t0;
                g_sm_cpu_prof.upd_ds_ns.fetch_add(dt, std::memory_order_relaxed);
                g_sm_cpu_prof.upd_ds_real_ns.fetch_add(dt, std::memory_order_relaxed);
                g_sm_cpu_prof.upd_ds_n.fetch_add(1, std::memory_order_relaxed);
                g_sm_cpu_prof.upd_ds_cp_fast_n.fetch_add(1, std::memory_order_relaxed);
            } else {
                dev->fn.UpdateDescriptorSets(dev->real_dev, 0u, nullptr, cc, cs);
            }
            return true;
        }
    return false;
}

// Opt 12.1 + Opt 15.0b: Zero-25KB-stack-frame & zero-mutex fast path for DX12 bindless heap writes
// (wc in 1..16, cc==0, descriptorCount==1, dstArrayElement>0 targeting overflowed bindless heaps!)
static bool sm_update_ds_try_bindless16_fast(SmDevice* dev, uint32_t wc, const VkWriteDescriptorSet* ws) {
        bool all_b_ok = true;
        VkWriteDescriptorSet mws16[16];
        VkDescriptorImageInfo iis16[16];
        VkDescriptorBufferInfo bis16[16];
        VkDescriptorSet cached_ds = VK_NULL_HANDLE;
        uint32_t df = 0u;
        uint64_t pm = 0ULL;
        bool ue = false, me = false;
        int lres = -1;
        for (uint32_t i = 0u; i < wc; ++i) {
            const VkWriteDescriptorSet& w = ws[i];
            if (w.descriptorCount != 1u || w.dstArrayElement == 0u) { all_b_ok = false; break; }
            if (w.dstSet != cached_ds) {
                cached_ds = w.dstSet;
                lres = sm_ds_fast_lookup(dev, cached_ds, df, pm, ue, me);
            }
            if (lres != 1) { all_b_ok = false; break; }
            VkDescriptorType dt = w.descriptorType;
            if ((dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                 dt == VK_DESCRIPTOR_TYPE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) &&
                w.pImageInfo != nullptr && (df & 1u) != 0u &&
                (dt != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || (df & 4u) != 0u)) {
                mws16[i] = w;
                iis16[i] = w.pImageInfo[0];
                if (dt != VK_DESCRIPTOR_TYPE_SAMPLER) {
                    bool is_lin = false;
                    if (iis16[i].imageView) {
                        auto* iv = from_h<SmImageView>(iis16[i].imageView);
                        if (iv->image) {
                            if (!iv->image->ever_bound_in_ds) iv->image->ever_bound_in_ds = true;
                            is_lin = iv->is_stencil_view ? iv->image->stencil_linear_aliased : sm_img_always_general(iv->image);
                        }
                        iis16[i].imageView = iv->real_view;
                    }
                    iis16[i].imageLayout = is_lin ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(iis16[i].imageLayout);
                }
                mws16[i].pImageInfo = &iis16[i];
            } else if ((dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                        dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) &&
                       w.pBufferInfo != nullptr && (df & 2u) != 0u) {
                bool prom = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) && ((df & 8u) != 0u) &&
                            ((w.dstBinding < 64u && ((pm >> w.dstBinding) & 1ULL) != 0ULL) || (df & 0x10u) != 0u);
                if (prom && !(w.dstBinding < 64u && ((pm >> w.dstBinding) & 1ULL) != 0ULL)) { all_b_ok = false; break; }
                mws16[i] = w;
                if (prom) mws16[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bis16[i] = w.pBufferInfo[0];
                if (bis16[i].buffer) {
                    auto* sb = from_h<SmBuffer>(bis16[i].buffer);
                    if (!prom && (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC))
                        sm_disable_idx_cache(dev, sb, "ssbo", bis16[i].offset, bis16[i].range);
                    bis16[i].buffer = sb->real_buf;
                } else {
                    bis16[i].buffer = VK_NULL_HANDLE; bis16[i].offset = 0; bis16[i].range = VK_WHOLE_SIZE;
                }
                mws16[i].pBufferInfo = &bis16[i];
            } else if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER &&
                       w.pTexelBufferView != nullptr && (df & 2u) != 0u) {
                mws16[i] = w;
            } else {
                all_b_ok = false; break;
            }
        }
        if (all_b_ok) {
            if (__builtin_expect(g_sm_cpu_prof_env, 0)) {
                uint64_t t0 = sm_prof_now_ns();
                dev->fn.UpdateDescriptorSets(dev->real_dev, wc, mws16, 0u, nullptr);
                uint64_t dt = sm_prof_now_ns() - t0;
                g_sm_cpu_prof.upd_ds_ns.fetch_add(dt, std::memory_order_relaxed);
                g_sm_cpu_prof.upd_ds_real_ns.fetch_add(dt, std::memory_order_relaxed);
                g_sm_cpu_prof.upd_ds_n.fetch_add(1, std::memory_order_relaxed);
                g_sm_cpu_prof.upd_ds_w16_fast_n.fetch_add(1, std::memory_order_relaxed);
            } else {
                dev->fn.UpdateDescriptorSets(dev->real_dev, wc, mws16, 0u, nullptr);
            }
            return true;
        }
    return false;
}

struct SmDsLookupCtx {
    SmDevice* dev = nullptr;
    bool kOptV7 = true;
    bool any_ubo_arr = false;
    VkDescriptorSet lf_ds = VK_NULL_HANDLE;
    int lf_res = -1;
    uint32_t lf_flags = 0u;
    uint64_t lf_pmask = 0ULL;
    bool lf_ubo_ex = false, lf_stor_ex = false;

    uint32_t fast_get(VkDescriptorSet ds) {
        if (!kOptV7) return 0u;
        if (ds != lf_ds) {
            lf_ds = ds;
            lf_res = sm_ds_fast_lookup(dev, ds, lf_flags, lf_pmask, lf_ubo_ex, lf_stor_ex);
        }
        return (lf_res == 1) ? lf_flags : 0u;
    }

    bool is_promoted_ubo_binding(VkDescriptorSet ds, uint32_t b) {
        if (!any_ubo_arr) return false;
        if (kOptV7) {
            if (ds != lf_ds) {
                lf_ds = ds;
                lf_res = sm_ds_fast_lookup(dev, ds, lf_flags, lf_pmask, lf_ubo_ex, lf_stor_ex);
            }
            if (lf_res == 1) {
                if ((lf_flags & 0x8u) == 0u) return false;
                if (b < 64u && ((lf_pmask >> b) & 1ULL) != 0ULL) return true;
                if ((lf_flags & 0x10u) == 0u) return false;
            } else if (lf_res == 0 && lf_ubo_ex) {
                return false;
            }
        }
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = dev->ubo_arr_set_bindings.find(ds);
        if (it == dev->ubo_arr_set_bindings.end()) return false;
        for (uint32_t pb : it->second) if (pb == b) return true;
        return false;
    }
};

// Fast zero-heap-allocation path for common DXVK descriptor updates (<=128 writes, descriptorCount<=1)
static void sm_update_ds_stack_fast(SmDevice* dev, SmDsLookupCtx& ctx,
                                    uint32_t wc, const VkWriteDescriptorSet* ws,
                                    uint32_t cc, const VkCopyDescriptorSet* cs) {
    auto fast_get = [&](VkDescriptorSet ds) -> uint32_t { return ctx.fast_get(ds); };
    auto is_promoted_ubo_binding = [&](VkDescriptorSet ds, uint32_t b) -> bool { return ctx.is_promoted_ubo_binding(ds, b); };
    const bool kOptV7 = ctx.kOptV7;
        VkWriteDescriptorSet mws[128];
        VkDescriptorBufferInfo bis[128];
        VkDescriptorImageInfo  iis[128];
        SmImage* touched[128];
        VkDescriptorSet touched_ds[128];
        uint32_t ntouched = 0;
        struct PendingDyn { VkDescriptorSet ds; uint32_t binding; SmDsBufBinding rec; };
        // bl_reg: 0=none, 1=tex2d, 2=img2d, 3=img3d, 4=cube, 5=cubearr, 6=samp, 7=tbuf
        struct PendingRes { VkDescriptorSet ds; uint32_t binding; SmDsResourceRec rec; SmImageView* sm_iv; uint8_t bl_reg; };
        struct PendingDag { VkDescriptorSet ds; SmDevice::SmDsBufRange br; bool storage_img; };
        struct PendingBv  { VkDescriptorSet ds; VkBufferView bv; uint32_t binding; uint8_t wr; uint8_t is_arr; };
        PendingDyn pend_dyn[128];
        PendingRes pend_res[128];
        PendingDag pend_dag[128];
        PendingBv  pend_bv[128];
        uint32_t npend_dyn = 0, npend_res = 0, npend_dag = 0, npend_bv = 0;
        auto add_dag_buf = [dev](SmDevice::SmDsMeta& dm, const SmDevice::SmDsBufRange& br) {
            if (dm.bufs_overflow) return;
            if (br.binding < 64u && !br.is_array) {
                uint64_t bit = 1ULL << br.binding;
                if ((dm.buf_bmask & bit) == 0ULL) {
                    if (dm.bufs.size() >= 64u) { dm.bufs.clear(); dm.bufs_overflow = true; dev->any_ds_bufs_overflow.store(true, std::memory_order_relaxed); return; }
                    dm.buf_bmask |= bit;
                    dm.bufs.push_back(br);
                    return;
                }
            }
            for (auto& e : dm.bufs) {
                if (e.binding == br.binding && !e.is_array && !br.is_array) {
                    e = br;
                    return;
                }
                if (e.binding == br.binding && e.buf == br.buf) {
                    e.off = std::min(e.off, br.off);
                    e.end = std::max(e.end, br.end);
                    e.writable |= br.writable;
                    e.is_dyn |= br.is_dyn;
                    e.is_ubo |= br.is_ubo;
                    e.is_array |= br.is_array;
                    return;
                }
            }
            if (dm.bufs.size() >= 64u) { dm.bufs.clear(); dm.bufs_overflow = true; dev->any_ds_bufs_overflow.store(true, std::memory_order_relaxed); return; }
            if (br.binding < 64u) dm.buf_bmask |= (1ULL << br.binding);
            dm.bufs.push_back(br);
        };
        for (uint32_t i = 0; i < wc; ++i) {
            mws[i] = ws[i];
            const uint32_t df = fast_get(mws[i].dstSet);
            bool was_promoted_ubo = false;
            if (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
                is_promoted_ubo_binding(mws[i].dstSet, mws[i].dstBinding)) {
                mws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                was_promoted_ubo = true;
            }
            bool was_input_att = (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
            if (was_input_att) mws[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            if (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
                VkAccelerationStructureKHR as_h = VK_NULL_HANDLE;
                for (const auto* pn = reinterpret_cast<const VkBaseInStructure*>(mws[i].pNext); pn; pn = pn->pNext) {
                    if (pn->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) {
                        const auto* was = reinterpret_cast<const VkWriteDescriptorSetAccelerationStructureKHR*>(pn);
                        if (was->accelerationStructureCount > 0 && was->pAccelerationStructures)
                            as_h = was->pAccelerationStructures[0];
                        break;
                    }
                }
                bis[i] = sm_rt_get_as_desc_buf(dev, as_h);
                mws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                mws[i].pNext = nullptr;
                mws[i].pBufferInfo = &bis[i];
                continue;
            }
            VkDescriptorType dt = mws[i].descriptorType;
            bool is_buf = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                           dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
            bool is_img = (dt == VK_DESCRIPTOR_TYPE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                           dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                           dt == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
            if (is_buf && mws[i].pBufferInfo && mws[i].descriptorCount == 1u) {
                bis[i] = mws[i].pBufferInfo[0];
                uint64_t bda = 0, rid = 0;
                VkDeviceSize bsz = 0;
                if (bis[i].buffer) {
                    auto* sb = from_h<SmBuffer>(bis[i].buffer);
                    if (!was_promoted_ubo &&
                        (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                        sm_disable_idx_cache(dev, sb, "ssbo", bis[i].offset, bis[i].range);
                    }
                    bis[i].buffer = sb->real_buf;
                    bda = sb->bda_addr;
                    bsz = sb->size;
                    rid = sb->res_id;
                } else {
                    bis[i].buffer = VK_NULL_HANDLE; bis[i].offset = 0; bis[i].range = VK_WHOLE_SIZE;
                }
                if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && mws[i].dstArrayElement == 0u && bis[i].buffer != VK_NULL_HANDLE) {
                    pend_dyn[npend_dyn++] = {mws[i].dstSet, mws[i].dstBinding, {bis[i].buffer, bis[i].offset, rid}};
                }
                if (bis[i].buffer != VK_NULL_HANDLE && (df & 2u) == 0u) {
                    bool wr = (!was_promoted_ubo &&
                               (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC));
                    bool is_dyn = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
                    bool is_ubo = (was_promoted_ubo || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
                    uint8_t is_arr = (mws[i].dstArrayElement > 0u || mws[i].descriptorCount > 1u) ? 1u : 0u;
                    VkDeviceSize bo = bis[i].offset;
                    VkDeviceSize be = (bis[i].range == VK_WHOLE_SIZE) ? UINT64_MAX : (bis[i].offset + bis[i].range);
                    pend_dag[npend_dag++] = {mws[i].dstSet, {bis[i].buffer, bo, be, mws[i].dstBinding, (uint8_t)(wr ? 1u : 0u), (uint8_t)(is_dyn ? 1u : 0u), (uint8_t)(is_ubo ? 1u : 0u), is_arr}, false};
                }
                if (dev->rast.has_bindless && mws[i].dstArrayElement == 0u &&
                    (was_promoted_ubo || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                     dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_buf = bis[i].buffer; rec.bda_addr = bda;
                    rec.base_off = bis[i].offset; rec.range = bis[i].range; rec.buf_size = bsz;
                    rec.res_id = rid;
                    pend_res[npend_res++] = {mws[i].dstSet, mws[i].dstBinding, rec, nullptr, 0u};
                }
                mws[i].pBufferInfo = &bis[i];
            } else if (is_img && mws[i].pImageInfo && mws[i].descriptorCount == 1u) {
                iis[i] = mws[i].pImageInfo[0];
                bool is_lin = false;
                bool is_2d_view = true;
                bool is_3d_view = false;
                bool is_cube_view = false;
                bool is_cubearr_view = false;
                bool is_2darr_view = false;
                bool is_uint_view = false;
                uint64_t iv_rid = 0;
                SmImageView* sm_iv = nullptr;
                if (dt != VK_DESCRIPTOR_TYPE_SAMPLER) {
                    if (iis[i].imageView) {
                        auto* iv = from_h<SmImageView>(iis[i].imageView);
                        sm_iv = iv;
                        is_2d_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D);
                        is_3d_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_3D);
                        is_cube_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE);
                        is_cubearr_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
                        is_2darr_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
                        is_uint_view = (iv->is_stencil_view || sm_format_tbuf_kind(iv->format) == 1u);
                        iv_rid = iv->res_id;
                        if (iv->image) {
                            iv->image->ever_bound_in_ds = true;
                            is_lin = iv->is_stencil_view ? iv->image->stencil_linear_aliased : sm_img_always_general(iv->image);
                            if ((df & 1u) == 0u) {
                                touched[ntouched] = iv->image;
                                touched_ds[ntouched] = mws[i].dstSet;
                                ntouched++;
                            }
                        }
                        iis[i].imageView = iv->real_view;
                    }
                    iis[i].imageLayout = (is_lin || was_input_att) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(iis[i].imageLayout);
                }
                if (dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && (df & 4u) == 0u) {
                    pend_dag[npend_dag++] = {mws[i].dstSet, {VK_NULL_HANDLE, 0ULL, UINT64_MAX, mws[i].dstBinding, 0u}, true};
                }
                if (dev->rast.has_bindless && mws[i].dstArrayElement == 0u &&
                    (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                     dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                     dt == VK_DESCRIPTOR_TYPE_SAMPLER)) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_view = iis[i].imageView; rec.real_samp = iis[i].sampler; rec.layout = iis[i].imageLayout;
                    rec.res_id = iv_rid;
                    uint8_t bl_reg = 0u;
                    if (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && is_2d_view && !is_uint_view && iis[i].imageView && iis[i].sampler) {
                        uint32_t fast_tex = sm_bindless_try_iv_tex_cache(dev, sm_iv, iis[i].sampler, iis[i].imageLayout);
                        if (fast_tex != 0u) rec.bl_tex_idx = fast_tex;
                        else bl_reg = 1u;
                    } else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && iis[i].imageView) {
                        uint32_t fast_slot = sm_bindless_try_iv_cache(sm_iv, iis[i].imageLayout);
                        if (is_2d_view) {
                            if (is_uint_view) {
                                if (fast_slot != 0u) rec.bl_uimg2d_idx = fast_slot;
                                else bl_reg = 8u;
                            } else {
                                if (fast_slot != 0u) rec.bl_img_idx = fast_slot;
                                else bl_reg = 2u;
                            }
                        } else if (is_3d_view) {
                            if (is_uint_view) {
                                if (fast_slot != 0u) rec.bl_uimg3d_idx = fast_slot;
                                else bl_reg = 9u;
                            } else {
                                if (fast_slot != 0u) rec.bl_img3d_idx = fast_slot;
                                else bl_reg = 3u;
                            }
                        } else if (is_cube_view && !is_uint_view) {
                            if (fast_slot != 0u) rec.bl_cube_idx = fast_slot;
                            else bl_reg = 4u;
                        } else if (is_cubearr_view && !is_uint_view) {
                            if (fast_slot != 0u) rec.bl_cubearr_idx = fast_slot;
                            else bl_reg = 5u;
                        } else if (is_2darr_view && !is_uint_view) {
                            if (fast_slot != 0u) rec.bl_img2darr_idx = fast_slot;
                            else bl_reg = 10u;
                        }
                    } else if (dt == VK_DESCRIPTOR_TYPE_SAMPLER && iis[i].sampler != VK_NULL_HANDLE) {
                        bl_reg = 6u;
                    }
                    pend_res[npend_res++] = {mws[i].dstSet, mws[i].dstBinding, rec, sm_iv, bl_reg};
                }
                mws[i].pImageInfo = &iis[i];
            } else if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount == 1u) {
                VkBufferView bv = mws[i].pTexelBufferView[0];
                if (bv != VK_NULL_HANDLE && (df & 2u) == 0u) {
                    uint8_t is_arr = (mws[i].dstArrayElement > 0u) ? 1u : 0u;
                    pend_bv[npend_bv++] = {mws[i].dstSet, bv, mws[i].dstBinding, 0u, is_arr};
                }
                if (dev->rast.has_bindless_tbuf && mws[i].dstArrayElement == 0u) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_bview = bv;
                    pend_res[npend_res++] = {mws[i].dstSet, mws[i].dstBinding, rec, nullptr, (uint8_t)((bv != VK_NULL_HANDLE) ? 7u : 0u)};
                }
            } else if (dt == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount == 1u) {
                VkBufferView bv = mws[i].pTexelBufferView[0];
                if (bv != VK_NULL_HANDLE) {
                    uint8_t is_arr = (mws[i].dstArrayElement > 0u) ? 1u : 0u;
                    pend_bv[npend_bv++] = {mws[i].dstSet, bv, mws[i].dstBinding, 1u, is_arr};
                }
            }
        }
        bool need_copy_lock = (cc > 0 && cs != nullptr);
        if (need_copy_lock && kOptV7) {
            bool all_noop = true;
            for (uint32_t c = 0; c < cc && all_noop; ++c) {
                if (dev->rast.has_bindless && cs[c].srcArrayElement == 0u && cs[c].dstArrayElement == 0u && cs[c].descriptorCount == 1u) {
                    all_noop = false;
                    break;
                }
                uint32_t csf = 0u, cdf = 0u;
                uint64_t cpm = 0ULL;
                bool cue = false, cme = false;
                int csr = sm_ds_fast_lookup(dev, cs[c].srcSet, csf, cpm, cue, cme);
                if (csr < 0) { all_noop = false; break; }
                if (csr == 0) {
                    if (!cme) { all_noop = false; break; }
                    continue; // srcSet has no imgs/bufs/stor_img -> copy is 100% no-op!
                }
                const bool s_img  = (csf & 0x20u) != 0u;
                const bool s_buf  = (csf & 0x40u) != 0u;
                const bool s_stor = (csf & 0x04u) != 0u;
                if (!s_img && !s_buf && !s_stor) continue;
                int cdr = sm_ds_fast_lookup(dev, cs[c].dstSet, cdf, cpm, cue, cme);
                if (cdr != 1) { all_noop = false; break; }
                const bool img_ok  = !s_img  || ((cdf & 0x01u) != 0u);
                const bool buf_ok  = !s_buf  || ((cdf & 0x02u) != 0u);
                const bool stor_ok = !s_stor || ((cdf & 0x04u) != 0u);
                if (!(img_ok && buf_ok && stor_ok)) { all_noop = false; break; }
            }
            if (all_noop) need_copy_lock = false;
            else if (g_sm_diag_en) {
                static std::atomic<int> cc_lk_log{0};
                int n = cc_lk_log.fetch_add(1, std::memory_order_relaxed);
                if (n == 500 || n == 5000 || n == 50000) {
                    uint32_t csf = 0u, cdf = 0u; uint64_t cpm = 0ULL; bool cue = false, cme = false;
                    int csr = sm_ds_fast_lookup(dev, cs[0].srcSet, csf, cpm, cue, cme);
                    int cdr = sm_ds_fast_lookup(dev, cs[0].dstSet, cdf, cpm, cue, cme);
                    fprintf(stderr, "[SmUpdDS-CC-LK] n=%d cc=%u sArr=%u dArr=%u cnt=%u csr=%d csf=0x%x cdr=%d cdf=0x%x me=%d ds_cnt=%u\n",
                            n, cc, cs[0].srcArrayElement, cs[0].dstArrayElement, cs[0].descriptorCount,
                            csr, csf, cdr, cdf, (int)cme, dev->ds_fast_cnt.load(std::memory_order_relaxed));
                }
            }
        }
        bool res_mutated = false, dyn_mutated = false;
        const bool need_mtx = (npend_dyn > 0 || npend_res > 0 || ntouched > 0 || npend_dag > 0 || npend_bv > 0 || need_copy_lock);
        if (__builtin_expect(g_sm_cpu_prof_env, 0)) {
            if (need_mtx) g_sm_cpu_prof.upd_ds_flk_n.fetch_add(1, std::memory_order_relaxed);
            else          g_sm_cpu_prof.upd_ds_fnlk_n.fetch_add(1, std::memory_order_relaxed);
        }
        if (g_sm_diag_en) {
            static std::atomic<uint64_t> d_nolock{0}, d_locked{0}, d_dyn{0}, d_res{0}, d_img{0}, d_dag{0}, d_bv{0}, d_cc{0};
            if (!need_mtx) d_nolock.fetch_add(1, std::memory_order_relaxed);
            else {
                d_locked.fetch_add(1, std::memory_order_relaxed);
                if (npend_dyn) d_dyn.fetch_add(1, std::memory_order_relaxed);
                if (npend_res) d_res.fetch_add(1, std::memory_order_relaxed);
                if (ntouched)  d_img.fetch_add(1, std::memory_order_relaxed);
                if (npend_dag) d_dag.fetch_add(1, std::memory_order_relaxed);
                if (npend_bv)  d_bv.fetch_add(1, std::memory_order_relaxed);
                if (need_copy_lock) d_cc.fetch_add(1, std::memory_order_relaxed);
            }
            uint64_t tot = d_nolock.load(std::memory_order_relaxed) + d_locked.load(std::memory_order_relaxed);
            if (tot == 100000ULL || tot == 500000ULL || tot == 2000000ULL) {
                fprintf(stderr, "[SmUpdDS-DIAG] tot=%llu nolock=%llu locked=%llu (dyn=%llu res=%llu img=%llu dag=%llu bv=%llu cc=%llu)\n",
                        (unsigned long long)tot,
                        (unsigned long long)d_nolock.load(std::memory_order_relaxed),
                        (unsigned long long)d_locked.load(std::memory_order_relaxed),
                        (unsigned long long)d_dyn.load(std::memory_order_relaxed),
                        (unsigned long long)d_res.load(std::memory_order_relaxed),
                        (unsigned long long)d_img.load(std::memory_order_relaxed),
                        (unsigned long long)d_dag.load(std::memory_order_relaxed),
                        (unsigned long long)d_bv.load(std::memory_order_relaxed),
                        (unsigned long long)d_cc.load(std::memory_order_relaxed));
            }
        }
        if (need_mtx) {
            std::lock_guard<std::mutex> lk(dev->mtx);
            VkDescriptorSet cached_ds = VK_NULL_HANDLE;
            SmDevice::SmDsMeta* cached_m = nullptr;
            auto get_m = [&](VkDescriptorSet ds) -> SmDevice::SmDsMeta* {
                if (ds != cached_ds || !cached_m) {
                    cached_ds = ds;
                    cached_m = sm_get_or_alloc_ds_meta_locked(dev, ds);
                }
                return cached_m;
            };
            for (uint32_t k = 0; k < npend_bv; ++k) {
                const auto& pb = pend_bv[k];
                auto it = dev->buf_view_meta.find(pb.bv);
                if (it != dev->buf_view_meta.end() && it->second.buf) {
                    SmBuffer* sb = it->second.buf;
                    if (pb.wr) sm_disable_idx_cache(dev, sb, "stex");
                    if (sb->real_buf != VK_NULL_HANDLE) {
                        auto* dm = get_m(pb.ds);
                        add_dag_buf(*dm, {sb->real_buf, it->second.off, it->second.end, pb.binding, pb.wr, 0u, 0u, pb.is_arr});
                        sm_sync_ds_fast_flags_locked(dev, pb.ds, dm);
                    }
                }
            }
            for (uint32_t k = 0; k < npend_dyn; ++k) {
                if (sm_record_ds_dyn_in_meta(get_m(pend_dyn[k].ds), pend_dyn[k].binding, pend_dyn[k].rec)) dyn_mutated = true;
            }
            for (uint32_t k = 0; k < npend_res; ++k) {
                auto& pr = pend_res[k];
                switch (pr.bl_reg) {
                    case 1u:
                        pr.rec.bl_tex_idx = sm_bindless_reg_tex_locked(dev, pr.rec.real_view, pr.rec.real_samp, pr.rec.layout);
                        sm_bindless_store_iv_tex_cache_locked(dev, pr.sm_iv, pr.rec.real_samp, pr.rec.layout, pr.rec.bl_tex_idx);
                        break;
                    case 2u:
                        pr.rec.bl_img_idx = sm_bindless_reg_img_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_img_idx);
                        break;
                    case 3u:
                        pr.rec.bl_img3d_idx = sm_bindless_reg_img3d_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_img3d_idx);
                        break;
                    case 4u:
                        pr.rec.bl_cube_idx = sm_bindless_reg_cube_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_cube_idx);
                        break;
                    case 5u:
                        pr.rec.bl_cubearr_idx = sm_bindless_reg_cubearr_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_cubearr_idx);
                        break;
                    case 6u: {
                        uint32_t sh = (uint32_t)((((uintptr_t)pr.rec.real_samp >> 4) * 2654435761u) & 63u);
                        auto& sc = dev->samp_bl_cache[sh];
                        if (sc.samp == pr.rec.real_samp && sc.slot != 0u) {
                            pr.rec.bl_samp_idx = sc.slot;
                            pr.rec.res_id = sc.res_id;
                        } else {
                            pr.rec.bl_samp_idx = sm_bindless_reg_samp_locked(dev, pr.rec.real_samp);
                            auto it = dev->live_samp_id.find(pr.rec.real_samp);
                            pr.rec.res_id = (it != dev->live_samp_id.end()) ? it->second : 0ULL;
                            if (pr.rec.bl_samp_idx != 0u) {
                                sc.samp = pr.rec.real_samp; sc.slot = pr.rec.bl_samp_idx; sc.res_id = pr.rec.res_id;
                            }
                        }
                        break;
                    }
                    case 7u: {
                        uint32_t bh = (uint32_t)((((uintptr_t)pr.rec.real_bview >> 4) * 2654435761u) & 63u);
                        auto& tc = dev->tbuf_bl_cache[bh];
                        if (tc.bv == pr.rec.real_bview && tc.slot != 0u) {
                            pr.rec.bl_tbuf_idx = tc.slot;
                            pr.rec.bl_tbuf_kind = tc.kind;
                            pr.rec.res_id = tc.res_id;
                        } else {
                            pr.rec.bl_tbuf_idx = sm_bindless_reg_tbuf_locked(dev, pr.rec.real_bview, pr.rec.bl_tbuf_kind, &pr.rec.res_id);
                            if (pr.rec.bl_tbuf_idx != 0u) {
                                tc.bv = pr.rec.real_bview; tc.slot = pr.rec.bl_tbuf_idx; tc.kind = pr.rec.bl_tbuf_kind; tc.res_id = pr.rec.res_id;
                            }
                        }
                        break;
                    }
                    case 8u:
                        pr.rec.bl_uimg2d_idx = sm_bindless_reg_uimg2d_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_uimg2d_idx);
                        break;
                    case 9u:
                        pr.rec.bl_uimg3d_idx = sm_bindless_reg_uimg3d_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_uimg3d_idx);
                        break;
                    case 10u:
                        pr.rec.bl_img2darr_idx = sm_bindless_reg_img2darr_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_img2darr_idx);
                        break;
                    default:
                        break;
                }
                if (sm_record_ds_res_in_meta(get_m(pr.ds), pr.binding, pr.rec)) res_mutated = true;
            }
            for (uint32_t k = 0; k < ntouched; ++k) {
                auto* dm = get_m(touched_ds[k]);
                if (dm->imgs_overflow) continue;
                auto& dst = dm->imgs;
                if ((!dst.empty() && dst.back() == touched[k]) ||
                    std::find(dst.begin(), dst.end(), touched[k]) != dst.end()) continue;
                if (dst.size() >= 64u) { dst.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed); }
                else dst.push_back(touched[k]);
                sm_sync_ds_fast_flags_locked(dev, touched_ds[k], dm);
            }
            for (uint32_t k = 0; k < npend_dag; ++k) {
                auto* dm = get_m(pend_dag[k].ds);
                if (pend_dag[k].storage_img) dm->has_storage_img = true;
                if (pend_dag[k].br.buf != VK_NULL_HANDLE) add_dag_buf(*dm, pend_dag[k].br);
                sm_sync_ds_fast_flags_locked(dev, pend_dag[k].ds, dm);
            }
            if (need_copy_lock && cc > 0 && cs) {
                VkDescriptorSet prev_ss = VK_NULL_HANDLE, prev_ds = VK_NULL_HANDLE;
                uint32_t prev_sb = UINT32_MAX, prev_db = UINT32_MAX;
                for (uint32_t c = 0; c < cc; ++c) {
                    const auto* sm = sm_find_ds_meta_locked(dev, cs[c].srcSet);
                    if (!sm) continue;
                    auto* dm = get_m(cs[c].dstSet);
                    bool same_pair = (cs[c].srcSet == prev_ss && cs[c].dstSet == prev_ds);
                    bool same_bind = (same_pair && cs[c].srcBinding == prev_sb && cs[c].dstBinding == prev_db);
                    prev_ss = cs[c].srcSet; prev_ds = cs[c].dstSet;
                    prev_sb = cs[c].srcBinding; prev_db = cs[c].dstBinding;
                    if (!same_pair) {
                        if (sm->has_storage_img) dm->has_storage_img = true;
                        if (sm->imgs_overflow) {
                            dm->imgs.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed);
                        } else if (!dm->imgs_overflow) {
                            for (SmImage* im : sm->imgs) {
                                if (std::find(dm->imgs.begin(), dm->imgs.end(), im) == dm->imgs.end()) {
                                    if (dm->imgs.size() >= 64u) { dm->imgs.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed); break; }
                                    dm->imgs.push_back(im);
                                }
                            }
                        }
                    }
                    if (!same_bind) {
                        if (sm->bufs_overflow) {
                            dm->bufs.clear(); dm->bufs_overflow = true; dev->any_ds_bufs_overflow.store(true, std::memory_order_relaxed);
                        } else if (!dm->bufs_overflow) {
                            for (auto br : sm->bufs) {
                                if (br.binding == cs[c].srcBinding) {
                                    br.binding = cs[c].dstBinding;
                                    if (cs[c].dstArrayElement > 0u || cs[c].descriptorCount > 1u) br.is_array = 1u;
                                    add_dag_buf(*dm, br);
                                    if (dm->bufs_overflow) break;
                                }
                            }
                        }
                    }
                    sm_sync_ds_fast_flags_locked(dev, cs[c].dstSet, dm);
                    if (dev->rast.has_bindless && cs[c].srcArrayElement == 0u && cs[c].dstArrayElement == 0u && cs[c].descriptorCount >= 1u) {
                        for (const auto& e : sm->res) {
                            if (e.binding == cs[c].srcBinding) {
                                if (sm_record_ds_res_in_meta(dm, cs[c].dstBinding, e.rec)) res_mutated = true;
                                break;
                            }
                        }
                        for (const auto& e : sm->dyn) {
                            if (e.binding == cs[c].srcBinding) {
                                if (sm_record_ds_dyn_in_meta(dm, cs[c].dstBinding, e.rec)) dyn_mutated = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (res_mutated) dev->ds_res_gen.fetch_add(1, std::memory_order_release);
        if (dyn_mutated) dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
        {
            SmCpuScope _cs_udr(g_sm_cpu_prof.upd_ds_real_ns);
            dev->fn.UpdateDescriptorSets(dev->real_dev, wc, mws, cc, cs);
        }
        return;
}

// General multi-descriptor / >128-write update path
static void sm_update_ds_heap_slow(SmDevice* dev, SmDsLookupCtx& ctx,
                                   uint32_t wc, const VkWriteDescriptorSet* ws,
                                   uint32_t cc, const VkCopyDescriptorSet* cs) {
    auto is_promoted_ubo_binding = [&](VkDescriptorSet ds, uint32_t b) -> bool { return ctx.is_promoted_ubo_binding(ds, b); };
    if (g_sm_cpu_prof_env) g_sm_cpu_prof.upd_ds_slow_n.fetch_add(1, std::memory_order_relaxed);
    std::vector<VkWriteDescriptorSet> mws(ws, ws + wc);
    std::vector<std::vector<VkDescriptorBufferInfo>> bis(wc);
    std::vector<std::vector<VkDescriptorImageInfo>> iis(wc);
    auto add_dag_buf_slow = [dev](SmDevice::SmDsMeta& dm, const SmDevice::SmDsBufRange& br) {
        if (dm.bufs_overflow) return;
        for (auto& e : dm.bufs) {
            if (e.binding == br.binding && !e.is_array && !br.is_array) {
                e = br;
                return;
            }
            if (e.binding == br.binding && e.buf == br.buf) {
                e.off = std::min(e.off, br.off);
                e.end = std::max(e.end, br.end);
                e.writable |= br.writable;
                e.is_dyn |= br.is_dyn;
                e.is_ubo |= br.is_ubo;
                e.is_array |= br.is_array;
                return;
            }
        }
        if (dm.bufs.size() >= 64u) { dm.bufs.clear(); dm.bufs_overflow = true; dev->any_ds_bufs_overflow.store(true, std::memory_order_relaxed); return; }
        dm.bufs.push_back(br);
    };
    bool any_dyn_wr = false, any_res_wr = false;
    for (uint32_t i = 0; i < wc; ++i) {
        bool was_promoted_ubo = false;
        if (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
            is_promoted_ubo_binding(mws[i].dstSet, mws[i].dstBinding)) {
            mws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            was_promoted_ubo = true;
        }
        bool was_input_att = (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        if (was_input_att) mws[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        if (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
            const VkWriteDescriptorSetAccelerationStructureKHR* was = nullptr;
            for (const auto* pn = reinterpret_cast<const VkBaseInStructure*>(mws[i].pNext); pn; pn = pn->pNext) {
                if (pn->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) {
                    was = reinterpret_cast<const VkWriteDescriptorSetAccelerationStructureKHR*>(pn);
                    break;
                }
            }
            bis[i].resize(mws[i].descriptorCount);
            for (uint32_t j = 0; j < mws[i].descriptorCount; ++j) {
                VkAccelerationStructureKHR as_h = (was && j < was->accelerationStructureCount && was->pAccelerationStructures)
                    ? was->pAccelerationStructures[j] : VK_NULL_HANDLE;
                bis[i][j] = sm_rt_get_as_desc_buf(dev, as_h);
            }
            mws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            mws[i].pNext = nullptr;
            mws[i].pBufferInfo = bis[i].data();
            continue;
        }
        VkDescriptorType dt = mws[i].descriptorType;
        bool is_buf = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                       dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
        bool is_img = (dt == VK_DESCRIPTOR_TYPE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                       dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                       dt == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        if (is_buf && mws[i].pBufferInfo && mws[i].descriptorCount > 0) {
            bis[i].assign(mws[i].pBufferInfo, mws[i].pBufferInfo + mws[i].descriptorCount);
            uint64_t bda0 = 0, rid0 = 0;
            VkDeviceSize bsz0 = 0;
            for (size_t k = 0; k < bis[i].size(); ++k) {
                auto& bi = bis[i][k];
                if (bi.buffer) {
                    auto* sb = from_h<SmBuffer>(bi.buffer);
                    if (!was_promoted_ubo &&
                        (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                        sm_disable_idx_cache(dev, sb, "ssbo", bi.offset, bi.range);
                    }
                    if (k == 0) { bda0 = sb->bda_addr; bsz0 = sb->size; rid0 = sb->res_id; }
                    bi.buffer = sb->real_buf;
                } else { bi.buffer = VK_NULL_HANDLE; bi.offset = 0; bi.range = VK_WHOLE_SIZE; }
            }
            {
                bool wr = (!was_promoted_ubo &&
                           (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC));
                bool is_dyn = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
                bool is_ubo = (was_promoted_ubo || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
                uint8_t is_arr = (mws[i].dstArrayElement > 0u || mws[i].descriptorCount > 1u) ? 1u : 0u;
                std::lock_guard<std::mutex> lk(dev->mtx);
                auto* dm = sm_get_or_alloc_ds_meta_locked(dev, mws[i].dstSet);
                if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && mws[i].dstArrayElement == 0u && bis[i][0].buffer != VK_NULL_HANDLE) {
                    if (sm_record_ds_dyn_in_meta(dm, mws[i].dstBinding, {bis[i][0].buffer, bis[i][0].offset, rid0})) any_dyn_wr = true;
                }
                for (const auto& bi : bis[i]) {
                    if (bi.buffer == VK_NULL_HANDLE) continue;
                    VkDeviceSize bo = bi.offset;
                    VkDeviceSize be = (bi.range == VK_WHOLE_SIZE) ? UINT64_MAX : (bi.offset + bi.range);
                    add_dag_buf_slow(*dm, {bi.buffer, bo, be, mws[i].dstBinding, (uint8_t)(wr ? 1u : 0u), (uint8_t)(is_dyn ? 1u : 0u), (uint8_t)(is_ubo ? 1u : 0u), is_arr});
                }
                sm_sync_ds_fast_flags_locked(dev, mws[i].dstSet, dm);
                if (dev->rast.has_bindless && mws[i].dstArrayElement == 0u && mws[i].descriptorCount >= 1u &&
                    (was_promoted_ubo || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                     dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_buf = bis[i][0].buffer; rec.bda_addr = bda0;
                    rec.base_off = bis[i][0].offset; rec.range = bis[i][0].range; rec.buf_size = bsz0;
                    rec.res_id = rid0;
                    if (sm_record_ds_res_in_meta(dm, mws[i].dstBinding, rec)) any_res_wr = true;
                }
            }
            mws[i].pBufferInfo = bis[i].data();
        }
        if (is_img && mws[i].pImageInfo && mws[i].descriptorCount > 0) {
            iis[i].assign(mws[i].pImageInfo, mws[i].pImageInfo + mws[i].descriptorCount);
            std::vector<SmImage*> touched;
            bool is_2d_view0 = true;
            bool is_3d_view0 = false;
            bool is_cube_view0 = false;
            bool is_cubearr_view0 = false;
            bool is_2darr_view0 = false;
            bool is_uint_view0 = false;
            uint64_t iv_rid0 = 0;
            SmImageView* sm_iv0 = nullptr;
            for (size_t idx_ii = 0; idx_ii < iis[i].size(); ++idx_ii) {
                auto& ii = iis[i][idx_ii];
                if (dt != VK_DESCRIPTOR_TYPE_SAMPLER) {
                    bool is_lin = false;
                    if (ii.imageView) {
                        auto* iv = from_h<SmImageView>(ii.imageView);
                        if (idx_ii == 0) {
                            sm_iv0 = iv;
                            is_2d_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D);
                            is_3d_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_3D);
                            is_cube_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE);
                            is_cubearr_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
                            is_2darr_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
                            is_uint_view0 = (iv->is_stencil_view || sm_format_tbuf_kind(iv->format) == 1u);
                            iv_rid0 = iv->res_id;
                        }
                        if (iv->image) {
                            iv->image->ever_bound_in_ds = true;
                            is_lin = iv->is_stencil_view ? iv->image->stencil_linear_aliased : sm_img_always_general(iv->image);
                            touched.push_back(iv->image);
                        }
                        ii.imageView = iv->real_view;
                    }
                    ii.imageLayout = (is_lin || was_input_att) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(ii.imageLayout);
                }
            }
            const bool do_res_img = (dev->rast.has_bindless && mws[i].dstArrayElement == 0u && mws[i].descriptorCount >= 1u &&
                                     (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_SAMPLER));
            SmDsResourceRec img_rec{};
            if (do_res_img) {
                img_rec.type = dt; img_rec.real_view = iis[i][0].imageView; img_rec.real_samp = iis[i][0].sampler; img_rec.layout = iis[i][0].imageLayout;
                img_rec.res_id = iv_rid0;
                if (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && is_2d_view0 && !is_uint_view0)
                    img_rec.bl_tex_idx = sm_bindless_reg_tex(dev, iis[i][0].imageView, iis[i][0].sampler, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2d_view0 && !is_uint_view0)
                    img_rec.bl_img_idx = sm_iv0 ? sm_bindless_reg_img_view(dev, sm_iv0, iis[i][0].imageLayout)
                                                : sm_bindless_reg_img(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2d_view0 && is_uint_view0)
                    img_rec.bl_uimg2d_idx = sm_bindless_reg_uimg2d(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_3d_view0 && !is_uint_view0)
                    img_rec.bl_img3d_idx = sm_bindless_reg_img3d(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_3d_view0 && is_uint_view0)
                    img_rec.bl_uimg3d_idx = sm_bindless_reg_uimg3d(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2darr_view0 && !is_uint_view0)
                    img_rec.bl_img2darr_idx = sm_bindless_reg_img2darr(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cube_view0 && !is_uint_view0)
                    img_rec.bl_cube_idx = sm_bindless_reg_cube(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cubearr_view0 && !is_uint_view0)
                    img_rec.bl_cubearr_idx = sm_bindless_reg_cubearr(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLER)
                    img_rec.bl_samp_idx = sm_bindless_reg_samp(dev, iis[i][0].sampler);
            }
            if (do_res_img || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || !touched.empty()) {
                std::lock_guard<std::mutex> lk(dev->mtx);
                auto* dm = sm_get_or_alloc_ds_meta_locked(dev, mws[i].dstSet);
                if (do_res_img) {
                    if (dt == VK_DESCRIPTOR_TYPE_SAMPLER && iis[i][0].sampler != VK_NULL_HANDLE) {
                        auto sit = dev->live_samp_id.find(iis[i][0].sampler);
                        img_rec.res_id = (sit != dev->live_samp_id.end()) ? sit->second : 0ULL;
                    }
                    if (sm_record_ds_res_in_meta(dm, mws[i].dstBinding, img_rec)) any_res_wr = true;
                }
                if (dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) dm->has_storage_img = true;
                if (!dm->imgs_overflow) {
                    for (SmImage* img : touched) {
                        if (std::find(dm->imgs.begin(), dm->imgs.end(), img) == dm->imgs.end()) {
                            if (dm->imgs.size() >= 64u) { dm->imgs.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed); break; }
                            dm->imgs.push_back(img);
                        }
                    }
                }
                sm_sync_ds_fast_flags_locked(dev, mws[i].dstSet, dm);
            }
            mws[i].pImageInfo = iis[i].data();
        }
        if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount > 0) {
            const bool do_tbuf_res = (mws[i].descriptorCount >= 1u && dev->rast.has_bindless_tbuf && mws[i].dstArrayElement == 0u);
            std::lock_guard<std::mutex> lk(dev->mtx);
            auto* dm = sm_get_or_alloc_ds_meta_locked(dev, mws[i].dstSet);
            uint8_t is_arr = (mws[i].dstArrayElement > 0u || mws[i].descriptorCount > 1u) ? 1u : 0u;
            for (uint32_t k = 0; k < mws[i].descriptorCount; ++k) {
                VkBufferView bv = mws[i].pTexelBufferView[k];
                if (bv == VK_NULL_HANDLE) continue;
                auto it = dev->buf_view_meta.find(bv);
                if (it != dev->buf_view_meta.end() && it->second.buf && it->second.buf->real_buf != VK_NULL_HANDLE) {
                    add_dag_buf_slow(*dm, {it->second.buf->real_buf, it->second.off, it->second.end, mws[i].dstBinding, 0u, 0u, 0u, is_arr});
                }
            }
            sm_sync_ds_fast_flags_locked(dev, mws[i].dstSet, dm);
            if (do_tbuf_res) {
                SmDsResourceRec tbrec{};
                VkBufferView bv0 = mws[i].pTexelBufferView[0];
                tbrec.type = dt; tbrec.real_bview = bv0;
                if (bv0 != VK_NULL_HANDLE) {
                    tbrec.bl_tbuf_idx = sm_bindless_reg_tbuf_locked(dev, bv0, tbrec.bl_tbuf_kind, &tbrec.res_id);
                }
                if (sm_record_ds_res_in_meta(dm, mws[i].dstBinding, tbrec)) any_res_wr = true;
            }
        }
        if (dt == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount > 0) {
            uint8_t is_arr = (mws[i].dstArrayElement > 0u || mws[i].descriptorCount > 1u) ? 1u : 0u;
            for (uint32_t k = 0; k < mws[i].descriptorCount; ++k) {
                VkBufferView bv = mws[i].pTexelBufferView[k];
                if (bv != VK_NULL_HANDLE) {
                    SmBuffer* sb = nullptr;
                    {
                        std::lock_guard<std::mutex> lk(dev->mtx);
                        auto it = dev->buf_view_meta.find(bv);
                        if (it != dev->buf_view_meta.end()) {
                            sb = it->second.buf;
                            if (sb && sb->real_buf != VK_NULL_HANDLE) {
                                auto* dm = sm_get_or_alloc_ds_meta_locked(dev, mws[i].dstSet);
                                add_dag_buf_slow(*dm, {sb->real_buf, it->second.off, it->second.end, mws[i].dstBinding, 1u, 0u, 0u, is_arr});
                                sm_sync_ds_fast_flags_locked(dev, mws[i].dstSet, dm);
                            }
                        }
                    }
                    if (sb) sm_disable_idx_cache(dev, sb, "stex");
                }
            }
        }
    }
    if (cc > 0 && cs) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        VkDescriptorSet prev_ss = VK_NULL_HANDLE, prev_ds = VK_NULL_HANDLE;
        uint32_t prev_sb = UINT32_MAX, prev_db = UINT32_MAX;
        for (uint32_t c = 0; c < cc; ++c) {
            const auto* sm = sm_find_ds_meta_locked(dev, cs[c].srcSet);
            if (!sm) continue;
            auto* dm = sm_get_or_alloc_ds_meta_locked(dev, cs[c].dstSet);
            bool same_pair = (cs[c].srcSet == prev_ss && cs[c].dstSet == prev_ds);
            bool same_bind = (same_pair && cs[c].srcBinding == prev_sb && cs[c].dstBinding == prev_db);
            prev_ss = cs[c].srcSet; prev_ds = cs[c].dstSet;
            prev_sb = cs[c].srcBinding; prev_db = cs[c].dstBinding;
            if (!same_pair) {
                if (sm->has_storage_img) dm->has_storage_img = true;
                if (sm->imgs_overflow) {
                    dm->imgs.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed);
                } else if (!dm->imgs_overflow) {
                    for (SmImage* im : sm->imgs) {
                        if (std::find(dm->imgs.begin(), dm->imgs.end(), im) == dm->imgs.end()) {
                            if (dm->imgs.size() >= 64u) { dm->imgs.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed); break; }
                            dm->imgs.push_back(im);
                        }
                    }
                }
            }
            if (!same_bind) {
                if (sm->bufs_overflow) {
                    dm->bufs.clear(); dm->bufs_overflow = true; dev->any_ds_bufs_overflow.store(true, std::memory_order_relaxed);
                } else if (!dm->bufs_overflow) {
                    for (auto br : sm->bufs) {
                        if (br.binding == cs[c].srcBinding) {
                            br.binding = cs[c].dstBinding;
                            if (cs[c].dstArrayElement > 0u || cs[c].descriptorCount > 1u) br.is_array = 1u;
                            add_dag_buf_slow(*dm, br);
                            if (dm->bufs_overflow) break;
                        }
                    }
                }
            }
            sm_sync_ds_fast_flags_locked(dev, cs[c].dstSet, dm);
            if (dev->rast.has_bindless && cs[c].srcArrayElement == 0u && cs[c].dstArrayElement == 0u && cs[c].descriptorCount >= 1u) {
                for (const auto& e : sm->res) {
                    if (e.binding == cs[c].srcBinding) {
                        if (sm_record_ds_res_in_meta(dm, cs[c].dstBinding, e.rec)) any_res_wr = true;
                        break;
                    }
                }
                for (const auto& e : sm->dyn) {
                    if (e.binding == cs[c].srcBinding) {
                        if (sm_record_ds_dyn_in_meta(dm, cs[c].dstBinding, e.rec)) any_dyn_wr = true;
                        break;
                    }
                }
            }
        }
    }
    if (any_res_wr && dev->rast.has_bindless) dev->ds_res_gen.fetch_add(1, std::memory_order_release);
    if (any_dyn_wr) dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
    {
        SmCpuScope _cs_udr(g_sm_cpu_prof.upd_ds_real_ns);
        dev->fn.UpdateDescriptorSets(dev->real_dev, wc, mws.data(), cc, cs);
    }
}

VKAPI_ATTR void VKAPI_CALL sm_UpdateDescriptorSets(VkDevice d, uint32_t wc, const VkWriteDescriptorSet* ws, uint32_t cc, const VkCopyDescriptorSet* cs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    const bool kOptV7 = (!sm_config().no_opt_v7);

    if (__builtin_expect(wc == 0u && cc > 0u && cs != nullptr && kOptV7 && !g_sm_calllog_enabled, 1)) {
        if (sm_update_ds_try_copy_only_fast(dev, cc, cs)) return;
    }
    if (__builtin_expect(wc >= 1u && wc <= 16u && cc == 0u && ws != nullptr && kOptV7 && !g_sm_calllog_enabled, 1)) {
        if (sm_update_ds_try_bindless16_fast(dev, wc, ws)) return;
    }

    SmCpuScope _cs_uds(g_sm_cpu_prof.upd_ds_ns, &g_sm_cpu_prof.upd_ds_n);
    if (__builtin_expect(g_sm_calllog_enabled, 0) && ((wc > 0u && ws) || (cc > 0u && cs))) {
        sm_calllog_on_update_ds(wc, ws, cc, cs);
    }

    SmDsLookupCtx ctx{};
    ctx.dev = dev;
    ctx.kOptV7 = kOptV7;
    ctx.any_ubo_arr = dev->has_ubo_arr_sets.load(std::memory_order_acquire);

    bool fast_ok = (wc <= 128u);
    for (uint32_t i = 0u; fast_ok && i < wc; ++i) {
        if (ws[i].descriptorCount > 1u) fast_ok = false;
    }
    if (fast_ok) {
        sm_update_ds_stack_fast(dev, ctx, wc, ws, cc, cs);
        return;
    }
    sm_update_ds_heap_slow(dev, ctx, wc, ws, cc, cs);
}
