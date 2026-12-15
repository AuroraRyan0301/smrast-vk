// desc_local.h — Internal declarations shared across split smrast_descriptors.cpp units
#pragma once

#include "smrast_icd_internal.h"
#include "smrast_spirv_defs.h"


#pragma GCC visibility push(hidden)

struct SmDsLookupCtx {
    SmDevice* dev = nullptr;
    bool any_ubo_arr = false;
    VkDescriptorSet lf_ds = VK_NULL_HANDLE;
    int lf_res = -1;
    uint32_t lf_flags = 0u;
    uint64_t lf_pmask = 0ULL;
    bool lf_ubo_ex = false, lf_stor_ex = false;

    uint32_t fast_get(VkDescriptorSet ds) {
        if (ds != lf_ds) {
            lf_ds = ds;
            lf_res = sm_ds_fast_lookup(dev, ds, lf_flags, lf_pmask, lf_ubo_ex, lf_stor_ex);
        }
        return (lf_res == 1) ? lf_flags : 0u;
    }

    bool is_promoted_ubo_binding(VkDescriptorSet ds, uint32_t b) {
        if (!any_ubo_arr) return false;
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
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = dev->ubo_arr_set_bindings.find(ds);
        if (it == dev->ubo_arr_set_bindings.end()) return false;
        for (uint32_t pb : it->second) if (pb == b) return true;
        return false;
    }
};

uint32_t sm_bindless_reg_img_locked(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_img3d_locked(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_cube_locked(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_cubearr_locked(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_uimg3d_locked(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_uimg2d_locked(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_reg_img2darr_locked(SmDevice* dev, VkImageView view, VkImageLayout lay);
uint32_t sm_bindless_try_iv_cache(SmImageView* iv, VkImageLayout lay);
void sm_bindless_store_iv_cache(SmImageView* iv, VkImageLayout lay, uint32_t slot);
uint32_t sm_bindless_try_iv_tex_cache(SmDevice* dev, SmImageView* iv, VkSampler samp, VkImageLayout lay);
void sm_bindless_store_iv_tex_cache_locked(SmDevice* dev, SmImageView* iv, VkSampler samp, VkImageLayout lay, uint32_t slot);
uint32_t sm_bindless_reg_img_view(SmDevice* dev, SmImageView* iv, VkImageLayout lay);
uint32_t sm_bindless_reg_tbuf_locked(SmDevice* dev, VkBufferView bv, uint8_t& out_kind, uint64_t* out_res_id = nullptr);
void sm_sync_ds_fast_flags_locked(SmDevice* dev, VkDescriptorSet ds, SmDevice::SmDsMeta* dm);
static inline void sm_ds_meta_clear_imgs_locked(SmDevice::SmDsMeta* dm) {
    for (SmImage* im : dm->imgs) {
        if (im) im->ref_ds_metas.erase(dm);
    }
    dm->imgs.clear();
}
static inline void sm_ds_meta_add_img_locked(SmDevice* dev, SmDevice::SmDsMeta* dm, SmImage* im) {
    if (!im || dm->imgs_overflow) return;
    auto& dst = dm->imgs;
    if ((!dst.empty() && dst.back() == im) || std::find(dst.begin(), dst.end(), im) != dst.end()) return;
    if (dst.size() >= 64u) {
        sm_ds_meta_clear_imgs_locked(dm);
        dm->imgs_overflow = true;
        dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed);
    } else {
        dst.push_back(im);
        im->ref_ds_metas.insert(dm);
    }
}
static inline void sm_ds_meta_copy_imgs_locked(SmDevice* dev, SmDevice::SmDsMeta* dm, const SmDevice::SmDsMeta* sm) {
    if (sm == dm) return;
    if (sm->imgs_overflow) {
        if (!dm->imgs_overflow) {
            sm_ds_meta_clear_imgs_locked(dm);
            dm->imgs_overflow = true;
            dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed);
        }
    } else if (!dm->imgs_overflow) {
        for (SmImage* im : sm->imgs) {
            sm_ds_meta_add_img_locked(dev, dm, im);
            if (dm->imgs_overflow) break;
        }
    }
}
bool sm_record_ds_res_in_meta(SmDevice::SmDsMeta* m, uint32_t binding, const SmDsResourceRec& rec);
bool sm_record_ds_dyn_in_meta(SmDevice::SmDsMeta* m, uint32_t binding, const SmDsBufBinding& rec);
bool sm_update_ds_try_copy_only_fast(SmDevice* dev, uint32_t cc, const VkCopyDescriptorSet* cs);
bool sm_update_ds_try_bindless16_fast(SmDevice* dev, uint32_t wc, const VkWriteDescriptorSet* ws);


#pragma GCC visibility pop
