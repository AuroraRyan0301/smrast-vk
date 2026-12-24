// smrast_raster_engine.cpp — SmRast-VK v0.3 HBM3 Rasterizer Buffers & Compute Pipelines
// Supports: MRT (4x Color + HDR bpp), GPU-Driven DrawIndirect Prep, On-Demand Geometry Buffer Growth (<15ms init!)
#include "smrast_internal.h"
#include "smrast_icd_internal.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <algorithm>

static bool load_spv_file(const char* path, std::vector<uint32_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.good()) {
        fprintf(stderr, "[SmRast] ERROR: cannot open shader %s\n", path);
        return false;
    }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    out.resize(sz / 4);
    f.read((char*)out.data(), sz);
    return true;
}

uint32_t sm_find_mem_type(SmPhysicalDevice* pd, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < pd->mem_props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((pd->mem_props.memoryTypes[i].propertyFlags & req) == req))
            return i;
    }
    for (uint32_t i = 0; i < pd->mem_props.memoryTypeCount; ++i) {
        if (bits & (1u << i)) return i;
    }
    return 0;
}

uint32_t sm_find_mem_type_prefer(SmPhysicalDevice* pd, uint32_t bits, VkMemoryPropertyFlags prefer, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < pd->mem_props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((pd->mem_props.memoryTypes[i].propertyFlags & prefer) == prefer))
            return i;
    }
    return sm_find_mem_type(pd, bits, req);
}

static bool create_buf(SmDevice* dev, VkDeviceSize sz, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags mem_props, VkBuffer& buf, VkDeviceMemory& mem, void** mapped = nullptr,
                       VkMemoryPropertyFlags prefer_props = 0, uint64_t* out_bda = nullptr,
                       bool export_fd = false, uint64_t* out_cu_ptr = nullptr, void** out_cu_ext = nullptr,
                       VkDeviceSize* out_mem_sz = nullptr) {
    bool use_bda = (out_bda != nullptr || dev->has_descriptor_buffer) && dev->has_bda && (dev->fn.GetBufferDeviceAddress != nullptr);
    if (use_bda) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bool want_bda_mem = use_bda || ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0);
    bool want_exp = export_fd && dev->hopper.has_ext_mem_fd &&
                    (sm_config().hopper_cluster || sm_config().hopper_cluster_init);
    VkExternalMemoryBufferCreateInfo embci{
        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr,
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
    };
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, want_exp ? &embci : nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE};
    if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr{};
    dev->fn.GetBufferMemoryRequirements(dev->real_dev, buf, &mr);
    uint32_t mt = (prefer_props != 0)
                  ? sm_find_mem_type_prefer(dev->pd, mr.memoryTypeBits, prefer_props, mem_props)
                  : sm_find_mem_type(dev->pd, mr.memoryTypeBits, mem_props);
    VkExportMemoryAllocateInfo emai{
        VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, nullptr,
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
    };
    VkMemoryAllocateFlagsInfo afi{
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        want_exp ? (void*)&emai : nullptr,
        VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0
    };
    void* mai_next = want_bda_mem ? (void*)&afi : (want_exp ? (void*)&emai : nullptr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, mai_next, mr.size, mt};
    VkResult ar = dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &mem);
    if (ar != VK_SUCCESS && prefer_props != 0 && prefer_props != mem_props) {
        mai.memoryTypeIndex = sm_find_mem_type(dev->pd, mr.memoryTypeBits, mem_props);
        ar = dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &mem);
    }
    if (ar != VK_SUCCESS && (mem_props & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        // R3-11: Fallback to HOST_VISIBLE | HOST_COHERENT when DEVICE_LOCAL heap/sub-pool returns OOM
        const VkMemoryPropertyFlags hv_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const uint32_t hv_mt = sm_find_mem_type(dev->pd, mr.memoryTypeBits, hv_req);
        if (hv_mt != mai.memoryTypeIndex) {
            mai.memoryTypeIndex = hv_mt;
            if (want_exp) {
                want_exp = false;
                afi.pNext = nullptr;
                mai.pNext = want_bda_mem ? (void*)&afi : nullptr;
            }
            ar = dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &mem);
        }
    }
    if (ar != VK_SUCCESS) {
        dev->fn.DestroyBuffer(dev->real_dev, buf, nullptr);
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        return false;
    }
    if (dev->fn.BindBufferMemory(dev->real_dev, buf, mem, 0) != VK_SUCCESS) {
        dev->fn.DestroyBuffer(dev->real_dev, buf, nullptr);
        dev->fn.FreeMemory(dev->real_dev, mem, nullptr);
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        return false;
    }
    if (out_mem_sz) *out_mem_sz = mr.size;
    uint64_t bda_val = 0;
    if (use_bda) {
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buf};
        bda_val = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
        if (dev->has_descriptor_buffer && bda_val != 0ULL) {
            std::lock_guard<std::mutex> lk(dev->mtx);
            dev->real_buf_addr_size[buf] = {bda_val, sz};
        }
        if (__builtin_expect(g_sm_dev_fault_en, 0) && out_bda) sm_fault_bda_track(dev, buf, bda_val, mr.size, "IntBuf");
    }
    if (out_bda) *out_bda = bda_val;
    if (want_exp && out_cu_ptr && out_cu_ext && dev->hopper.cluster_ext_ready) {
        sm_hopper_cluster_export_and_import_mem(dev, mem, mr.size, out_cu_ptr, out_cu_ext);
    }
    if (mapped) {
        if (dev->fn.MapMemory(dev->real_dev, mem, 0, sz, 0, mapped) != VK_SUCCESS) return false;
    }
    return true;
}

bool sm_ensure_image_attach_buf(SmDevice* dev, SmImage* img) {
    if (!img) return false;
    std::lock_guard<std::recursive_mutex> rlk(dev->res_mtx);
    if (img->attach_buf == VK_NULL_HANDLE) {
        uint32_t bpp = img->is_depth ? 4u : sm_format_bpp(img->format);
        VkDeviceSize sz = (VkDeviceSize)img->extent.width * img->extent.height * bpp;
        sz = (sz + 15ull) & ~15ull; // 16-byte aligned for 1B/2B u32 atomic words & Hopper TMA bulk
        if (sz < 256) sz = 256;
        if (!create_buf(dev, sz,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                        img->attach_buf, img->attach_mem, nullptr, 0, &img->attach_bda,
                        img->is_depth, img->is_depth ? &img->attach_cu_ptr : nullptr,
                        img->is_depth ? &img->attach_cu_ext : nullptr)) return false;
    }
    if (img->is_depth && img->hiz_buf == VK_NULL_HANDLE && img->extent.width > 0 && img->extent.height > 0) {
        uint32_t tx = (img->extent.width + 15u) / 16u;
        uint32_t ty = (img->extent.height + 15u) / 16u;
        VkDeviceSize hsz = std::max<VkDeviceSize>(256, (VkDeviceSize)tx * ty * 8u);
        create_buf(dev, hsz,
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                   img->hiz_buf, img->hiz_mem, nullptr, 0, &img->hiz_bda,
                   true, &img->hiz_cu_ptr, &img->hiz_cu_ext);
    }
    return true;
}

VkBuffer sm_ensure_blit_scratch(SmDevice* dev, VkDeviceSize min_sz) {
    if (!dev) return VK_NULL_HANDLE;
    std::lock_guard<std::recursive_mutex> rlk(dev->res_mtx);
    auto& R = dev->rast;
    if (R.blit_scratch_buf != VK_NULL_HANDLE && R.blit_scratch_sz >= min_sz) {
        return R.blit_scratch_buf;
    }
    VkDeviceSize alloc_sz = std::max<VkDeviceSize>((min_sz + 15ull) & ~15ull, 4ull * 1024ull * 1024ull);
    VkBuffer nb = VK_NULL_HANDLE;
    VkDeviceMemory nm = VK_NULL_HANDLE;
    if (!create_buf(dev, alloc_sz,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, nb, nm)) {
        return VK_NULL_HANDLE;
    }
    if (R.blit_scratch_buf != VK_NULL_HANDLE) {
        R.retired_bufs.push_back({R.blit_scratch_buf, R.blit_scratch_mem});
    }
    R.blit_scratch_buf = nb;
    R.blit_scratch_mem = nm;
    R.blit_scratch_sz = alloc_sz;
    return nb;
}

bool sm_ensure_image_stencil_buf(SmDevice* dev, SmImage* img) {
    if (!img) return false;
    std::lock_guard<std::recursive_mutex> rlk(dev->res_mtx);
    const bool kEnableStnLinAlias = (!sm_config().disable_linear_alias && true);
    // v2.0 Zero-Copy Dedicated Linear-Aliased Stencil: bind R32_UINT LINEAR real_stencil_img + stencil_buf
    // onto a single private dedicated VkDeviceMemory (ZERO SyncA2I copies, ZERO COMPUTE<->TRANSFER drains!)
    if (kEnableStnLinAlias && img->stencil_buf == VK_NULL_HANDLE && img->real_stencil_img == VK_NULL_HANDLE &&
        dev->pd && dev->pd->profile.enable_linear_aliasing &&
        img->extent.width > 0 && img->extent.height > 0 && img->mip_levels <= 1u && img->array_layers <= 1u) {
        VkFormatProperties fp{};
        if (dev->pd->inst && dev->pd->inst->fn.GetPhysicalDeviceFormatProperties)
            dev->pd->inst->fn.GetPhysicalDeviceFormatProperties(dev->pd->real_pd, VK_FORMAT_R32_UINT, &fp);
        VkFormatFeatureFlags req_lf = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                      VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if ((fp.linearTilingFeatures & req_lf) == req_lf) {
            VkImageCreateInfo lci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, VK_IMAGE_CREATE_ALIAS_BIT,
                                  VK_IMAGE_TYPE_2D, VK_FORMAT_R32_UINT, {img->extent.width, img->extent.height, 1},
                                  1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_LINEAR,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                  VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            VkImage limg = VK_NULL_HANDLE;
            if (dev->fn.CreateImage(dev->real_dev, &lci, nullptr, &limg) == VK_SUCCESS) {
                VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
                VkSubresourceLayout sl{};
                dev->fn.GetImageSubresourceLayout(dev->real_dev, limg, &sub, &sl);
                VkMemoryRequirements imr{};
                dev->fn.GetImageMemoryRequirements(dev->real_dev, limg, &imr);
                if (sl.offset == 0 && sl.rowPitch == (VkDeviceSize)img->extent.width * 4u &&
                    sl.rowPitch * img->extent.height <= imr.size) {
                    VkDeviceSize bsz = std::max<VkDeviceSize>(256, std::max(imr.size, sl.rowPitch * img->extent.height));
                    VkBufferUsageFlags lbuf_u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    if (dev->has_bda) lbuf_u |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz, lbuf_u, VK_SHARING_MODE_EXCLUSIVE};
                    VkBuffer lbuf = VK_NULL_HANDLE;
                    if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &lbuf) == VK_SUCCESS) {
                        VkMemoryRequirements bmr{};
                        dev->fn.GetBufferMemoryRequirements(dev->real_dev, lbuf, &bmr);
                        uint32_t common_bits = imr.memoryTypeBits & bmr.memoryTypeBits;
                        VkDeviceSize alloc_sz = std::max(imr.size, bmr.size);
                        VkDeviceMemory pmem = VK_NULL_HANDLE;
                        if (common_bits != 0) {
                            VkMemoryAllocateFlagsInfo pafi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                                           VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
                            VkMemoryAllocateInfo pmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                                      dev->has_bda ? (void*)&pafi : nullptr, alloc_sz,
                                                      sm_find_mem_type(dev->pd, common_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                            if (dev->fn.AllocateMemory(dev->real_dev, &pmai, nullptr, &pmem) == VK_SUCCESS) {
                                if (dev->fn.BindImageMemory(dev->real_dev, limg, pmem, 0) == VK_SUCCESS &&
                                    dev->fn.BindBufferMemory(dev->real_dev, lbuf, pmem, 0) == VK_SUCCESS) {
                                    img->stencil_buf = lbuf;
                                    img->stencil_mem = pmem;
                                    img->real_stencil_img = limg;
                                    img->real_stencil_mem = VK_NULL_HANDLE;
                                    img->stencil_linear_aliased = true;
                                    img->stencil_layout_inited = false;
                                    img->stencil_dirty = true;
                                    img->stencil_mip = 0;
                                    img->stencil_layer = 0;
                                    if (dev->has_bda && dev->fn.GetBufferDeviceAddress) {
                                        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, lbuf};
                                        img->stencil_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
                                    }
                                    return true;
                                }
                                dev->fn.FreeMemory(dev->real_dev, pmem, nullptr);
                            }
                        }
                        dev->fn.DestroyBuffer(dev->real_dev, lbuf, nullptr);
                    }
                }
                dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
            }
        }
    }
    if (img->stencil_buf == VK_NULL_HANDLE) {
        VkDeviceSize sz = (VkDeviceSize)img->extent.width * img->extent.height * 4u;
        if (sz < 256) sz = 256;
        if (!create_buf(dev, sz,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                        img->stencil_buf, img->stencil_mem, nullptr, 0, &img->stencil_bda)) return false;
    }
    // Allocate companion R32_UINT shadow VkImage for hardware-sampled VK_IMAGE_ASPECT_STENCIL_BIT SRVs!
    if (img->real_stencil_img == VK_NULL_HANDLE && img->extent.width > 0 && img->extent.height > 0) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R32_UINT,
                              {img->extent.width, img->extent.height, 1},
                              std::max(1u, img->mip_levels), std::max(1u, img->array_layers),
                              VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                              VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        if (dev->fn.CreateImage(dev->real_dev, &ici, nullptr, &img->real_stencil_img) == VK_SUCCESS) {
            VkMemoryRequirements mr{};
            dev->fn.GetImageMemoryRequirements(dev->real_dev, img->real_stencil_img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                     sm_find_mem_type(dev->pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &img->real_stencil_mem) == VK_SUCCESS) {
                dev->fn.BindImageMemory(dev->real_dev, img->real_stencil_img, img->real_stencil_mem, 0);
            } else {
                dev->fn.DestroyImage(dev->real_dev, img->real_stencil_img, nullptr);
                img->real_stencil_img = VK_NULL_HANDLE;
            }
        }
    }
    return true;
}

bool sm_ensure_geom_capacity(SmDevice* dev, uint32_t need_verts, uint32_t need_tris, uint32_t slot_idx) {
    std::lock_guard<std::recursive_mutex> rlk(dev->res_mtx);
    auto& R = dev->rast;
    auto& S = R.slot(slot_idx);
    if (need_verts <= S.cap_verts && need_tris <= S.cap_tris && S.clip_vert_buf != VK_NULL_HANDLE)
        return true;

    // BUG #3 FIX: Bin/Hopper PTX clip reserves write up to 900k extra verts & 390k extra tris above extra_v/t_base;
    // guarantee minimum 1,048,576 verts & 524,288 tris so clip tails can NEVER OOB!
    uint32_t nv = std::min(SM_MAX_VERTS_PER_DRAW, std::max(need_verts, std::max(S.cap_verts * 2u, 1048576u)));
    uint32_t nt = std::min(SM_MAX_TRIS_PER_DRAW,  std::max(need_tris,  std::max(S.cap_tris  * 2u, 524288u)));
    // On >=48 GiB GPUs (e.g. 96 GB H20) at real-game resolutions (>=1024px), size wave slots 1..N-1 to
    // 2M/1M up front (1.1M/610k above the 900k/390k clip tail) so MegaBatches do not split at 148k verts
    // while cutting per-aux-slot geometry VRAM ~52% vs 4M/2.5M (still grows on demand if req exceeds 2M/1M).
    if (slot_idx > 0u && S.clip_vert_buf == VK_NULL_HANDLE && (S.cur_w >= 1024u || S.cur_h >= 1024u) && dev->pd) {
        uint64_t dev_vram = 0;
        for (uint32_t hi = 0; hi < dev->pd->mem_props.memoryHeapCount; ++hi) {
            if (dev->pd->mem_props.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                dev_vram = std::max<uint64_t>(dev_vram, dev->pd->mem_props.memoryHeaps[hi].size);
        }
        if (dev_vram >= (48ULL << 30)) {
            nv = std::max(nv, 2000000u);
            nt = std::max(nt, 1000000u);
        }
    }
    // Always reserve extra tail space for near-plane clipped vertices/triangles!
    if (nv > SM_MAX_DRAW_VERTS) nv = SM_MAX_VERTS_PER_DRAW;
    if (nt > SM_MAX_DRAW_TRIS)  nt = SM_MAX_TRIS_PER_DRAW;

    VkBufferUsageFlags ssbo_u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkBuffer new_cv = VK_NULL_HANDLE, new_ts = VK_NULL_HANDLE;
    VkDeviceMemory new_cv_m = VK_NULL_HANDLE, new_ts_m = VK_NULL_HANDLE;
    uint64_t new_cv_bda = 0, new_ts_bda = 0, new_ts_cu = 0;
    void* new_ts_ext = nullptr; VkDeviceSize new_ts_msz = 0;
    bool exp_fd = (slot_idx == 0u);
    if (!create_buf(dev, (VkDeviceSize)nv * SM_VERT_STRIDE_VEC4 * 16, ssbo_u,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, new_cv, new_cv_m, nullptr, 0, &new_cv_bda)) return false;
    if (!create_buf(dev, (VkDeviceSize)nt * 80, ssbo_u,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, new_ts, new_ts_m, nullptr, 0, &new_ts_bda,
                    exp_fd, exp_fd ? &new_ts_cu : nullptr, exp_fd ? &new_ts_ext : nullptr, exp_fd ? &new_ts_msz : nullptr)) {
        dev->fn.DestroyBuffer(dev->real_dev, new_cv, nullptr);
        dev->fn.FreeMemory(dev->real_dev, new_cv_m, nullptr);
        return false;
    }
    {
        std::lock_guard<std::mutex> dlk(dev->mtx);
        if (S.clip_vert_buf) {
            // Retire old buffers safely without destroying them while recorded command buffers may still reference them!
            R.retired_bufs.push_back({S.clip_vert_buf, S.clip_vert_mem});
            R.retired_bufs.push_back({S.tri_setup_buf, S.tri_setup_mem});
        }
        S.clip_vert_buf = new_cv; S.clip_vert_mem = new_cv_m; S.clip_vert_bda = new_cv_bda;
        S.tri_setup_buf = new_ts; S.tri_setup_mem = new_ts_m; S.tri_setup_bda = new_ts_bda;
        if (exp_fd) { S.tri_setup_cu_ptr = new_ts_cu; S.tri_setup_cu_ext = new_ts_ext; S.tri_setup_mem_sz = new_ts_msz; }
        S.cap_verts = nv;
        S.cap_tris  = nt;
        {
            std::unique_lock<std::shared_mutex> dlk(R.ds_pool_mtx);
            R.vs_ds_cache.clear(); R.bin_ds_cache.clear(); R.fine_ds_cache.clear();
            R.fs_ds_cache.clear(); R.gs_ds_cache.clear();  R.dep_ds_cache.clear();
            R.ds_cache_gen.fetch_add(1, std::memory_order_release);
        }
    }
    return true;
}

bool sm_ensure_gs_capacity(SmDevice* dev, uint32_t need_verts) {
    std::lock_guard<std::recursive_mutex> rlk(dev->res_mtx);
    auto& R = dev->rast;
    if (need_verts <= R.cap_gs_verts && R.gs_vert_buf != VK_NULL_HANDLE) return true;
    const uint32_t nv = std::min(SM_MAX_VERTS_PER_DRAW, std::max(need_verts, R.cap_gs_verts * 2u));
    const VkBufferUsageFlags ssbo_u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkBuffer new_buf = VK_NULL_HANDLE;
    VkDeviceMemory new_mem = VK_NULL_HANDLE;
    uint64_t new_bda = 0;
    // create_buf automatically falls back to HOST_VISIBLE|HOST_COHERENT when DEVICE_LOCAL is exhausted (e.g. 4 GB GPUs).
    if (!create_buf(dev, (VkDeviceSize)nv * SM_VERT_STRIDE_VEC4 * 16, ssbo_u,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, new_buf, new_mem, nullptr, 0, &new_bda)) return false;
    {
        std::lock_guard<std::mutex> dlk(dev->mtx);
        if (R.gs_vert_buf) {
            R.retired_bufs.push_back({R.gs_vert_buf, R.gs_vert_mem});
        }
        R.gs_vert_buf = new_buf;
        R.gs_vert_mem = new_mem;
        R.gs_vert_bda = new_bda;
        R.cap_gs_verts = nv;
        {
            std::unique_lock<std::shared_mutex> clk(R.ds_pool_mtx);
            R.bin_ds_cache.clear(); R.fs_ds_cache.clear(); R.gs_ds_cache.clear(); R.dep_ds_cache.clear();
            R.ds_cache_gen.fetch_add(1, std::memory_order_release);
        }
    }
    return true;
}

bool sm_ensure_tess_patch_capacity(SmDevice* dev, uint32_t need_vec4) {
    std::lock_guard<std::recursive_mutex> rlk(dev->res_mtx);
    auto& R = dev->rast;
    if (need_vec4 <= R.cap_tess_patch_vec4 && R.tess_patch_buf != VK_NULL_HANDLE) return true;
    const uint32_t max_v4 = (([&](){ uint64_t v = 0; if (dev && dev->pd) for (uint32_t hi = 0; hi < dev->pd->mem_props.memoryHeapCount; ++hi) if (dev->pd->mem_props.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) v = std::max<uint64_t>(v, dev->pd->mem_props.memoryHeaps[hi].size); return v; }()) >= (16ULL << 30))
                                ? (16u * 1024u * 1024u) : (4u * 1024u * 1024u);
    const uint32_t nv = std::min(max_v4, std::max(need_vec4, std::max(2097152u, R.cap_tess_patch_vec4 * 2u)));
    if (nv <= R.cap_tess_patch_vec4 && R.tess_patch_buf != VK_NULL_HANDLE) return need_vec4 <= R.cap_tess_patch_vec4;
    const VkBufferUsageFlags ssbo_u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkBuffer new_buf = VK_NULL_HANDLE;
    VkDeviceMemory new_mem = VK_NULL_HANDLE;
    if (!create_buf(dev, (VkDeviceSize)nv * 16ull, ssbo_u,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, new_buf, new_mem)) return false;
    {
        std::lock_guard<std::mutex> dlk(dev->mtx);
        if (R.tess_patch_buf) {
            R.retired_bufs.push_back({R.tess_patch_buf, R.tess_patch_mem});
        }
        R.tess_patch_buf = new_buf;
        R.tess_patch_mem = new_mem;
        R.cap_tess_patch_vec4 = nv;
        {
            std::unique_lock<std::shared_mutex> clk(R.ds_pool_mtx);
            R.gs_ds_cache.clear();
            R.ds_cache_gen.fetch_add(1, std::memory_order_release);
        }
    }
    return need_vec4 <= R.cap_tess_patch_vec4;
}

bool sm_ensure_mesh_task_capacity(SmDevice* dev, uint32_t need_tasks) {
    std::lock_guard<std::recursive_mutex> rlk(dev->res_mtx);
    auto& R = dev->rast;
    if (need_tasks <= R.cap_mesh_tasks && R.mesh_task_buf != VK_NULL_HANDLE) return true;
    const uint32_t max_t = (([&](){ uint64_t v = 0; if (dev && dev->pd) for (uint32_t hi = 0; hi < dev->pd->mem_props.memoryHeapCount; ++hi) if (dev->pd->mem_props.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) v = std::max<uint64_t>(v, dev->pd->mem_props.memoryHeaps[hi].size); return v; }()) >= (16ULL << 30)) ? 16384u : 2048u;
    const uint32_t nt = std::min(max_t, std::max(need_tasks, std::max(1020u, R.cap_mesh_tasks * 2u)));
    if (nt <= R.cap_mesh_tasks && R.mesh_task_buf != VK_NULL_HANDLE) return need_tasks <= R.cap_mesh_tasks;
    const VkDeviceSize hdr_bytes = std::max<VkDeviceSize>(65536ull, (64ull + (VkDeviceSize)nt * 32ull + 255ull) & ~255ull);
    const VkDeviceSize total_bytes = hdr_bytes + (VkDeviceSize)nt * 16384ull;
    const VkBufferUsageFlags ssbo_u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    VkBuffer new_buf = VK_NULL_HANDLE;
    VkDeviceMemory new_mem = VK_NULL_HANDLE;
    uint64_t new_bda = 0;
    if (!create_buf(dev, total_bytes, ssbo_u,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, new_buf, new_mem, nullptr, 0, &new_bda)) return false;
    {
        std::lock_guard<std::mutex> dlk(dev->mtx);
        if (R.mesh_task_buf) {
            R.retired_bufs.push_back({R.mesh_task_buf, R.mesh_task_mem});
        }
        R.mesh_task_buf = new_buf;
        R.mesh_task_mem = new_mem;
        R.mesh_task_bda = new_bda;
        R.cap_mesh_tasks = nt;
        {
            std::unique_lock<std::shared_mutex> clk(R.ds_pool_mtx);
            R.gs_ds_cache.clear();
            R.ds_cache_gen.fetch_add(1, std::memory_order_release);
        }
    }
    return need_tasks <= R.cap_mesh_tasks;
}


static VkPipeline make_internal_pipe(SmDevice* dev, const char* spv_path, VkPipelineLayout pl,
                                     const VkSpecializationInfo* spec = nullptr, const char* stats_name = nullptr) {
    std::vector<uint32_t> spv;
    if (!load_spv_file(spv_path, spv)) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkShaderModule sm = VK_NULL_HANDLE;
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &sm) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkPipelineCreateFlags pflags = sm_config().pipe_stats ? (VkPipelineCreateFlags)VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u;
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", spec};
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, pflags, stage, pl, VK_NULL_HANDLE, -1};
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, &pipe);
    dev->fn.DestroyShaderModule(dev->real_dev, sm, nullptr);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[SmRast] ERROR: CreateComputePipelines(%s) failed: %d\n", stats_name ? stats_name : spv_path, r);
        return VK_NULL_HANDLE;
    }
    sm_note_pcache_dirty(dev);
    if (sm_config().pipe_stats) {
        const char* base = stats_name ? stats_name : strrchr(spv_path, '/');
        sm_dump_pipe_stats(dev, pipe, "CORE", 0u, 0u, (stats_name ? stats_name : (base ? base + 1 : spv_path)));
    }
    return pipe;
}

static bool make_bin_mode_pipes(SmDevice* dev, const char* spv_path, const char* base_name, VkPipelineLayout pl, VkPipeline* out, uint32_t count = 4u) {
    static const char* kModeTag[4] = {"leg", "mega_uni", "mega_het", "fquad"};
    std::vector<uint32_t> spv;
    if (!load_spv_file(spv_path, spv)) return false;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkShaderModule sm = VK_NULL_HANDLE;
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &sm) != VK_SUCCESS) return false;
    const bool ps = sm_config().pipe_stats;
    VkPipelineCreateFlags pflags = ps ? (VkPipelineCreateFlags)VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u;
    bool ok = true;
    for (uint32_t m = 0; m < count; ++m) {
        VkSpecializationMapEntry me{0u, 0u, sizeof(uint32_t)};
        VkSpecializationInfo si{1u, &me, sizeof(uint32_t), &m};
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", &si};
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, pflags, stage, pl, VK_NULL_HANDLE, -1};
        VkResult r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, &out[m]);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "[SmRast] ERROR: CreateComputePipelines(%s:%s) failed: %d\n", base_name, kModeTag[m], r);
            ok = false; break;
        }
        sm_note_pcache_dirty(dev);
        if (ps) {
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "%s:%s", base_name, kModeTag[m]);
            sm_dump_pipe_stats(dev, out[m], "CORE", 0u, m, lbl);
        }
    }
    dev->fn.DestroyShaderModule(dev->real_dev, sm, nullptr);
    return ok;
}

static uint64_t sm_query_device_vram(SmDevice* dev) {
    uint64_t dev_vram = 0;
    if (dev && dev->pd) {
        for (uint32_t hi = 0; hi < dev->pd->mem_props.memoryHeapCount; ++hi) {
            if (dev->pd->mem_props.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                dev_vram = std::max<uint64_t>(dev_vram, dev->pd->mem_props.memoryHeaps[hi].size);
        }
        // Respect live VK_EXT_memory_budget headroom on shared hosts (e.g., co-tenant using 55/72 GiB)
        // so internal raster slot pre-allocations do not overcommit available VRAM.
        if (dev->pd->caps.has_memory_budget && dev->pd->inst && dev->pd->inst->fn.GetPhysicalDeviceMemoryProperties2 && dev->pd->real_pd) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
            dev->pd->inst->fn.GetPhysicalDeviceMemoryProperties2(dev->pd->real_pd, &mp2);
            uint64_t max_avail = 0;
            for (uint32_t hi = 0; hi < mp2.memoryProperties.memoryHeapCount; ++hi) {
                if (mp2.memoryProperties.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    const uint64_t b = mb.heapBudget[hi];
                    const uint64_t u = mb.heapUsage[hi];
                    const uint64_t avail = (b > u) ? (b - u) : 0ULL;
                    max_avail = std::max<uint64_t>(max_avail, avail);
                }
            }
            if (max_avail >= (2ULL << 30) && max_avail < dev_vram) {
                dev_vram = max_avail;
            }
        }
    }
    return dev_vram;
}

static void sm_init_raster_dsls(SmDevice* dev) {
    auto& R = dev->rast;
    auto make_ssbo_dsl_pl = [&](uint32_t n_ssbo, uint32_t push_bytes, VkDescriptorSetLayout& dsl, VkPipelineLayout& pl) {
        VkDescriptorSetLayoutBinding b[16];
        for (uint32_t i = 0; i < n_ssbo; ++i)
            b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, n_ssbo, b};
        dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &dsl);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl,
                                        push_bytes > 0u ? 1u : 0u, push_bytes > 0u ? &pcr : nullptr};
        dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &pl);
    };
    // 1. DescriptorSetLayouts for Clear (8-MRT+Depth+Vis+Stencil+UBO+HiZ+TileCount), Bin, Fine, IndirectPrep, DepthOnly, Blit, HiZUpdate, VS-int, FS-int
    {
        VkDescriptorSetLayoutBinding b[14];
        for (uint32_t i = 0; i < 11; ++i) b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[11] = {11, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[12] = {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[13] = {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 14, b};
        dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &R.clear_dsl);
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &R.clear_dsl, 0, nullptr};
        dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &R.clear_pl);
    }
    make_ssbo_dsl_pl(10u, 128u, R.bin_dsl,        R.bin_pl);
    make_ssbo_dsl_pl(10u,  64u, R.fine_dsl,       R.fine_pl);
    make_ssbo_dsl_pl( 7u,  64u, R.ind_prep_dsl,   R.ind_prep_pl);
    make_ssbo_dsl_pl( 5u,  48u, R.idx_scan_dsl,   R.idx_scan_pl);
    make_ssbo_dsl_pl( 5u,  24u, R.depth_only_dsl, R.depth_only_pl);
    make_ssbo_dsl_pl( 2u,  80u, R.blit_dsl,       R.blit_pl);
    {
        VkDescriptorSetLayoutBinding b{0u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &b};
        dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &R.img_sync_dsl);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, 32u};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &R.img_sync_dsl, 1u, &pcr};
        dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &R.img_sync_pl);
    }
    make_ssbo_dsl_pl( 5u,  24u, R.hiz_update_dsl, R.hiz_update_pl);
    {
        // XFB capture set: 0=InVert, 1..4=XfbOut0..3, 5=XfbMeta(DYN), 6=XfbState, 7=TileCounts, 8=XfbQuery
        VkDescriptorSetLayoutBinding b[9];
        for (uint32_t i = 0; i < 9; ++i) b[i] = {i, (i == 5u) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 9, b};
        dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &R.xfb_dsl);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &R.xfb_dsl, 1, &pcr};
        dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &R.xfb_pl);
    }
    {
        // VS internal set: 0=ClipVert, 1=IdxBuf, 2..9=VB0..VB7, 10=VsParams(DYN),
        //                  11=VsParamsAll(Mega-VS), 12=MegaMeta, 13=DispCmd, 14=BatchPush, 15=BatchDynUboRaw, 16=TriSetup, 17=BindlessMatBuf,
        //                  18..25=VB8..VB15 (Vulkan 1.0 maxVertexInputBindings >= 16)
        VkDescriptorSetLayoutBinding b[26];
        for (uint32_t i = 0; i < 26; ++i) b[i] = {i, (i == 10u) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 26, b};
        dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &R.vs_int_dsl);
    }
    {
        // GS internal set: 0=VsClipVert, 1=GsOutVert, 2=DispCmdBuf, 3=GsParams (DYNAMIC SSBO!), 4=TileCountBuf
        VkDescriptorSetLayoutBinding b[5];
        for (uint32_t i = 0; i < 5; ++i) b[i] = {i, (i == 3u) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5, b};
        dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &R.gs_int_dsl);
    }
    {
        // FS internal set: 0=ClipVert/GsVert, 1=TriSetup, 2=VisBuf, 3..10=Color0..7, 11=DepthBuf, 12=StencilBuf,
        //                  13=FsParams (DYNAMIC!), 14=ActiveTiles, 15=BatchPushBuf, 16=BatchDynUboRaw, 17=BatchDynOffBuf,
        //                  18=DispCmdBuf (GPU Depth-Peeling!), 19=OccQueryBuf (Occlusion Queries!),
        //                  20=DirectRt0StorageImg (v2.0 Zero-Copy Direct imageStore Quad Output!)
        VkDescriptorSetLayoutBinding b[21];
        for (uint32_t i = 0; i < 20; ++i) b[i] = {i, (i == 13u) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[20] = {20, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 21, b};
        dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &R.fs_int_dsl);
    }
    // Global Bindless Descriptor Indexing Heap (UPDATE_AFTER_BIND + PARTIALLY_BOUND)
    if (dev->pd && dev->pd->profile.enable_bindless) {
        const bool use_tbuf = (dev->has_tbuf_bindless && dev->fn.CreateBufferView != nullptr);
        const uint32_t non_tbuf_sampled = SM_BINDLESS_MAX_TEX + SM_BINDLESS_MAX_IMG +
                                          SM_BINDLESS_MAX_IMG3D + SM_BINDLESS_MAX_CUBE + SM_BINDLESS_MAX_CUBEARR +
                                          SM_BINDLESS_MAX_UIMG3D + SM_BINDLESS_MAX_UIMG2D + SM_BINDLESS_MAX_IMG2DARR;
        const uint32_t avail_tbuf = (dev->max_uab_sampled_images > non_tbuf_sampled + 3072u)
                                    ? ((dev->max_uab_sampled_images - non_tbuf_sampled) / 3u) : 1024u;
        R.bl_max_tbuf = std::min<uint32_t>(SM_BINDLESS_MAX_TBUF, avail_tbuf);
        const VkDescriptorBindingFlags kBlUab = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                                VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                                (dev->has_bl_update_unused_while_pending
                                                     ? (VkDescriptorBindingFlags)VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT
                                                     : 0u);
        std::vector<VkDescriptorSetLayoutBinding> b = {
            {0,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SM_BINDLESS_MAX_TEX,      VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          SM_BINDLESS_MAX_IMG,      VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_SAMPLER,                SM_BINDLESS_MAX_SAMP,     VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                        VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          SM_BINDLESS_MAX_IMG3D,    VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          SM_BINDLESS_MAX_CUBE,     VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          SM_BINDLESS_MAX_CUBEARR,  VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          SM_BINDLESS_MAX_UIMG3D,   VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          SM_BINDLESS_MAX_UIMG2D,   VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          SM_BINDLESS_MAX_IMG2DARR, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        std::vector<VkDescriptorBindingFlags> bf = {
            kBlUab, kBlUab, kBlUab, 0, kBlUab, kBlUab, kBlUab, kBlUab, kBlUab, kBlUab
        };
        if (use_tbuf) {
            b.push_back({7, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, R.bl_max_tbuf, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            b.push_back({8, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, R.bl_max_tbuf, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            b.push_back({9, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, R.bl_max_tbuf, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            bf.push_back(kBlUab); bf.push_back(kBlUab); bf.push_back(kBlUab);
        }
        const uint32_t nb = (uint32_t)b.size();
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, nullptr, nb, bf.data()};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &bfci,
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, nb, b.data()};
        if (dev->fn.CreateDescriptorSetLayout(dev->real_dev, &ci, nullptr, &R.bindless_dsl) == VK_SUCCESS) {
            R.has_bindless = true;
            R.has_bindless_tbuf = use_tbuf;
        }
    }
}

static bool sm_init_raster_pipelines(SmDevice* dev, const char* shader_dir) {
    auto& R = dev->rast;
    auto load_pipe = [&](const char* spv_name, VkPipelineLayout pl) -> VkPipeline {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", shader_dir, spv_name);
        return make_internal_pipe(dev, path, pl);
    };
    auto load_push_only_pipe = [&](const char* spv_name, uint32_t push_bytes, VkPipelineLayout& pl, VkPipeline& pipe) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        if (dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &pl) == VK_SUCCESS)
            pipe = load_pipe(spv_name, pl);
    };
    R.clear_pipe      = load_pipe("smrast_clear.comp.spv",         R.clear_pl);
    {
        char bp[512];
        snprintf(bp, sizeof(bp), "%s/smrast_bin.comp.spv", shader_dir);
        if (make_bin_mode_pipes(dev, bp, "smrast_bin.comp.spv", R.bin_pl, R.bin_pipes, 4u))
            R.bin_pipe = R.bin_pipes[0];
        if (!dev->pd || dev->pd->caps.max_compute_shared_mem >= 49152u) {
            snprintf(bp, sizeof(bp), "%s/smrast_bin_striped.comp.spv", shader_dir);
            (void)make_bin_mode_pipes(dev, bp, "smrast_bin_striped.comp.spv", R.bin_pl, R.bin_st_pipes, 3u);
        }
    }
    R.prim_bin_pipe   = load_pipe("smrast_prim_bin.comp.spv",      R.bin_pl);
    R.fine_pipe       = load_pipe("smrast_fine.comp.spv",          R.fine_pl);
    R.occ_fine_pipe   = load_pipe("smrast_occ_fine.comp.spv",      R.fine_pl);
    R.ind_prep_pipe   = load_pipe("smrast_indirect_prep.comp.spv", R.ind_prep_pl);
    R.depth_only_pipe = load_pipe("smrast_depth_only.comp.spv",    R.depth_only_pl);
    R.blit_pipe       = load_pipe("smrast_blit.comp.spv",          R.blit_pl);
    R.hiz_update_pipe = load_pipe("smrast_hiz_update.comp.spv",    R.hiz_update_pl);
    R.xfb_pipe        = load_pipe("smrast_xfb.comp.spv",           R.xfb_pl);
    if (!R.clear_pipe || !R.bin_pipe || !R.prim_bin_pipe || !R.fine_pipe || !R.ind_prep_pipe ||
        !R.depth_only_pipe || !R.blit_pipe || !R.hiz_update_pipe || !R.xfb_pipe) return false;
    if (dev->has_bda) {
        {
            char bp[512];
            snprintf(bp, sizeof(bp), "%s/smrast_bin_bda.comp.spv", shader_dir);
            if (make_bin_mode_pipes(dev, bp, "smrast_bin_bda.comp.spv", R.bin_pl, R.bin_bda_pipes, 4u))
                R.bin_bda_pipe = R.bin_bda_pipes[0];
            if (!dev->pd || dev->pd->caps.max_compute_shared_mem >= 49152u) {
                snprintf(bp, sizeof(bp), "%s/smrast_bin_bda_striped.comp.spv", shader_dir);
                (void)make_bin_mode_pipes(dev, bp, "smrast_bin_bda_striped.comp.spv", R.bin_pl, R.bin_bda_st_pipes, 3u);
            }
        }
        R.idx_scan_pipe = load_pipe("smrast_idx_scan.comp.spv", R.idx_scan_pl);
        load_push_only_pipe("smrast_mdi_compact.comp.spv", 128u, R.mdi_compact_pl, R.mdi_compact_pipe);
        load_push_only_pipe("smrast_qadd.comp.spv",         80u, R.qadd_pl,        R.qadd_pipe);
        load_push_only_pipe("smrast_mesh_prep.comp.spv",    80u, R.mesh_prep_pl,   R.mesh_prep_pipe);
        load_push_only_pipe("smrast_clear_bda.comp.spv",    32u, R.clear_bda_pl,   R.clear_bda_pipe);
        load_push_only_pipe("smrast_bda_copy.comp.spv",     32u, R.bda_copy_pl,    R.bda_copy_pipe);
        if (dev->has_storage_write_no_fmt && dev->has_storage_read_no_fmt && R.img_sync_pl) {
            R.img_sync_2d_pipe = load_pipe("smrast_img_sync_2d.comp.spv", R.img_sync_pl);
            R.img_sync_3d_pipe = load_pipe("smrast_img_sync_3d.comp.spv", R.img_sync_pl);
        }
    }
    {
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &R.fs_int_dsl, 0, nullptr};
        dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &R.null_fs_occ_pl);
        std::vector<uint32_t> occ_spv;
        std::string occ_err;
        if (sm_build_null_fs_stencil_spv(0u, occ_spv, occ_err)) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, occ_spv.size() * 4, occ_spv.data()};
            VkShaderModule sm = VK_NULL_HANDLE;
            if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &sm) == VK_SUCCESS) {
                VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr},
                    R.null_fs_occ_pl, VK_NULL_HANDLE, -1};
                dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &R.null_fs_occ_pipe);
                dev->fn.DestroyShaderModule(dev->real_dev, sm, nullptr);
            }
        }
    }
    return true;
}

static bool sm_init_raster_buffers(SmDevice* dev) {
    auto& R = dev->rast;
    const uint64_t dev_vram = sm_query_device_vram(dev);
    R.num_slots = (dev_vram >= (48ULL << 30)) ? std::min<uint32_t>(8u, SM_MAX_RASTER_SLOTS)
                : ((dev_vram >= (12ULL << 30)) ? std::min<uint32_t>(4u, SM_MAX_RASTER_SLOTS)
                : ((dev_vram >= (8ULL << 30)) ? std::min<uint32_t>(2u, SM_MAX_RASTER_SLOTS) : 1u));
    if (sm_config().num_slots > 0u) {
        R.num_slots = std::clamp(sm_config().num_slots, 1u, (uint32_t)SM_MAX_RASTER_SLOTS);
    }
    // Pre-allocate Slot 0: 4.0M verts + 1.8M tris + 1.5M GS-out verts on >=8 GiB GPUs;
    // on <8 GiB GPUs (e.g. 4 GB RTX A400), start at the safe 1M/512k clip-tail floor & auto-grow on demand.
    const bool low_vram_gpu = (dev_vram > 0 && dev_vram < (8ULL << 30));
    if (!sm_ensure_geom_capacity(dev, low_vram_gpu ? 1048576u : 4000000u, low_vram_gpu ? 524288u : SM_MAX_TRIS_PER_DRAW, 0u)) return false;

    VkBufferUsageFlags ssbo_u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    // Allocate a minimal 1 MiB placeholder and grow lazily to 1.5M on first TES/GS/Mesh draw
    // (draw_ubos.cpp) so non-emit workloads avoid ~768 MiB upfront and emit workloads still have full headroom.
    R.cap_gs_verts = 4096u;
    if (!create_buf(dev, (VkDeviceSize)R.cap_gs_verts * SM_VERT_STRIDE_VEC4 * 16, ssbo_u,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, R.gs_vert_buf, R.gs_vert_mem, nullptr, 0, &R.gs_vert_bda)) return false;
    R.cap_tess_patch_vec4 = 2097152u; // 32 MB intermediate TCS -> TES patch storage on H20 HBM3
    if (!create_buf(dev, (VkDeviceSize)R.cap_tess_patch_vec4 * 16, ssbo_u,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, R.tess_patch_buf, R.tess_patch_mem)) return false;
    R.cap_mesh_tasks = 1020u; // 64KB header+entries + 1020 * 16KB Task->Mesh payload slab (~16MB)
    if (!create_buf(dev, (VkDeviceSize)65536ull + (VkDeviceSize)R.cap_mesh_tasks * 16384ull,
                    ssbo_u | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, R.mesh_task_buf, R.mesh_task_mem, nullptr, 0, &R.mesh_task_bda)) return false;
    if (!create_buf(dev, 65536, ssbo_u | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | (dev->has_bda ? (VkBufferUsageFlags)VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : (VkBufferUsageFlags)0u),
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, R.dummy_buf, R.dummy_mem)) return false;
    VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // Require >= 1 GiB DEVICE_LOCAL|HOST_VISIBLE heap (via SmBackendProfile::has_rebar, which also excludes
    // UMA, Hopper <550 disable_bar1_hvv, and SMRAST_NO_REBAR) before placing internal UBO/meta rings there.
    const bool has_rebar = (dev && dev->pd) && dev->pd->profile.has_rebar;
    VkMemoryPropertyFlags hv_rebar = (!low_vram_gpu && has_rebar)
                                     ? (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | hv) : hv;
    if (dev->has_bda && dev->fn.GetBufferDeviceAddress) {
        // Reallocate dummy_buf (64KB zeroed) with DEVICE_ADDRESS_BIT memory flag so null BDA UBO pointers safely read zeroes!
        {
            std::lock_guard<std::mutex> lk(dev->mtx);
            dev->real_buf_addr_size.erase(R.dummy_buf);
        }
        dev->fn.DestroyBuffer(dev->real_dev, R.dummy_buf, nullptr);
        dev->fn.FreeMemory(dev->real_dev, R.dummy_mem, nullptr);
        R.dummy_buf = VK_NULL_HANDLE; R.dummy_mem = VK_NULL_HANDLE;
        VkBufferCreateInfo dbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 65536,
            ssbo_u | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE};
        if (dev->fn.CreateBuffer(dev->real_dev, &dbci, nullptr, &R.dummy_buf) != VK_SUCCESS) return false;
        VkMemoryRequirements dmr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, R.dummy_buf, &dmr);
        VkMemoryAllocateFlagsInfo dafi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryAllocateInfo dmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &dafi, dmr.size,
            sm_find_mem_type_prefer(dev->pd, dmr.memoryTypeBits, hv_rebar, hv)};
        if (dev->fn.AllocateMemory(dev->real_dev, &dmai, nullptr, &R.dummy_mem) != VK_SUCCESS) return false;
        if (dev->fn.BindBufferMemory(dev->real_dev, R.dummy_buf, R.dummy_mem, 0) != VK_SUCCESS) return false;
        void* dp = nullptr;
        if (dev->fn.MapMemory(dev->real_dev, R.dummy_mem, 0, 65536, 0, &dp) == VK_SUCCESS && dp) {
            memset(dp, 0, 65536);
            dev->fn.UnmapMemory(dev->real_dev, R.dummy_mem);
        }
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, R.dummy_buf};
        R.dummy_buf_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
        if (dev->has_descriptor_buffer && R.dummy_buf_bda != 0ULL) {
            std::lock_guard<std::mutex> lk(dev->mtx);
            dev->real_buf_addr_size[R.dummy_buf] = {R.dummy_buf_bda, 65536u};
        }
    }
    for (int f = 0; f < 6; ++f) {
        create_buf(dev, 65536, ssbo_u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                   R.cubemap_face_buf[f], R.cubemap_face_mem[f], nullptr, 0, &R.cubemap_face_bda[f]);
    }
    for (uint32_t si = 0; si < R.num_slots; ++si) {
        auto& S = R.slots[si];
        if (!create_buf(dev, 262144, ssbo_u | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                        S.ind_disp_buf, S.ind_disp_mem, nullptr, 0, &S.ind_disp_bda)) return false;
        S.sync_bda = (S.ind_disp_bda != 0ULL) ? (S.ind_disp_bda + 64512ULL * 4ULL) : 0ULL;
    }
    if (dev->has_bda) {
        create_buf(dev, 65536ULL * 32ULL, ssbo_u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, R.idx_cache_buf, R.idx_cache_mem, nullptr, 0, &R.idx_cache_bda);
        void* snap_p = nullptr;
        if (create_buf(dev, (VkDeviceSize)SmRasterEngine::IDX_SNAP_SLOTS * 64ULL * sizeof(uint32_t),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.idx_snap_buf, R.idx_snap_mem, &snap_p, hv_rebar, &R.idx_snap_bda)) {
            R.idx_snap_ptr = static_cast<uint32_t*>(snap_p);
            if (R.idx_snap_ptr) memset(R.idx_snap_ptr, 0, 64u * sizeof(uint32_t));
        }
    }
    if (dev->has_bda) {
        void* cd_p = nullptr;
        if (create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_COPY_DESCS * sizeof(VkBufferCopy),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.copy_desc_buf, R.copy_desc_mem, &cd_p, hv_rebar, &R.copy_desc_bda)) {
            R.copy_desc_ptr = static_cast<VkBufferCopy*>(cd_p);
        }
    }
    // VS, GS, Tess & FS param buffers use STORAGE_BUFFER_BIT (zero UBO bank contention at set>=5 for vkd3d-proton!)
    if (!create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_DRAWS_IN_FLIGHT * sizeof(SmVsParamsUBO),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.vs_ubo_buf, R.vs_ubo_mem, &R.vs_ubo_ptr, hv_rebar, &R.vs_ubo_bda)) return false;
    if (!create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_DRAWS_IN_FLIGHT * sizeof(SmGsParamsUBO),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.gs_ubo_buf, R.gs_ubo_mem, &R.gs_ubo_ptr, hv_rebar)) return false;
    if (!create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_DRAWS_IN_FLIGHT * sizeof(SmTessParamsUBO),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.tess_ubo_buf, R.tess_ubo_mem, &R.tess_ubo_ptr, hv_rebar)) return false;
    if (!create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_DRAWS_IN_FLIGHT * sizeof(SmFsParamsUBO),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.fs_ubo_buf, R.fs_ubo_mem, &R.fs_ubo_ptr, hv_rebar)) return false;
    if (!create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_AUX_SLOTS * sizeof(SmClearUBO),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, hv, R.clr_ubo_buf, R.clr_ubo_mem, &R.clr_ubo_ptr, hv_rebar)) return false;
    if (!create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_DRAWS_IN_FLIGHT * 128u,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.batch_push_buf, R.batch_push_mem, &R.batch_push_ptr, hv_rebar, &R.batch_push_bda)) return false;
    void* dyn_off_p = nullptr;
    if (!create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_DRAWS_IN_FLIGHT * sizeof(uint32_t),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.batch_dyn_off_buf, R.batch_dyn_off_mem, &dyn_off_p, hv_rebar, &R.batch_dyn_off_bda)) return false;
    R.batch_dyn_off_ptr = reinterpret_cast<uint32_t*>(dyn_off_p);
    void* mega_p = nullptr;
    if (!create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_DRAWS_IN_FLIGHT * sizeof(SmMegaDrawMeta),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.mega_meta_buf, R.mega_meta_mem, &mega_p, hv_rebar, &R.mega_meta_bda)) return false;
    R.mega_meta_ptr = reinterpret_cast<SmMegaDrawMeta*>(mega_p);
    if (dev->has_bda && dev->fn.GetBufferDeviceAddress) {
        void* ind_bda_p = nullptr;
        if (create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_DRAWS_IN_FLIGHT * 16ULL,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.mega_ind_bda_buf, R.mega_ind_bda_mem, &ind_bda_p, hv_rebar, &R.mega_ind_bda_bda)) {
            R.mega_ind_bda_ptr = reinterpret_cast<uint64_t*>(ind_bda_p);
        }
        VkDeviceSize misz = (VkDeviceSize)SmRasterEngine::MAX_DRAWS_IN_FLIGHT * sizeof(SmMegaIdxMeta);
        VkBufferCreateInfo mbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, misz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE};
        if (dev->fn.CreateBuffer(dev->real_dev, &mbci, nullptr, &R.mega_idx_buf) == VK_SUCCESS) {
            VkMemoryRequirements mmr{};
            dev->fn.GetBufferMemoryRequirements(dev->real_dev, R.mega_idx_buf, &mmr);
            VkMemoryAllocateFlagsInfo mafi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
            VkMemoryAllocateInfo mmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &mafi, mmr.size,
                sm_find_mem_type_prefer(dev->pd, mmr.memoryTypeBits, hv_rebar, hv)};
            void* mip = nullptr;
            if (dev->fn.AllocateMemory(dev->real_dev, &mmai, nullptr, &R.mega_idx_mem) == VK_SUCCESS &&
                dev->fn.BindBufferMemory(dev->real_dev, R.mega_idx_buf, R.mega_idx_mem, 0) == VK_SUCCESS &&
                dev->fn.MapMemory(dev->real_dev, R.mega_idx_mem, 0, misz, 0, &mip) == VK_SUCCESS && mip) {
                R.mega_idx_ptr = reinterpret_cast<SmMegaIdxMeta*>(mip);
                VkBufferDeviceAddressInfo mbdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, R.mega_idx_buf};
                R.mega_idx_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &mbdai);
            } else {
                if (R.mega_idx_buf) { dev->fn.DestroyBuffer(dev->real_dev, R.mega_idx_buf, nullptr); R.mega_idx_buf = VK_NULL_HANDLE; }
                if (R.mega_idx_mem) { dev->fn.FreeMemory(dev->real_dev, R.mega_idx_mem, nullptr); R.mega_idx_mem = VK_NULL_HANDLE; }
            }
        }
    }
    void* bl_mat_p = nullptr;
    if (!create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_DRAWS_IN_FLIGHT * sizeof(SmBindlessMatEntry),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.bindless_mat_buf, R.bindless_mat_mem, &bl_mat_p, hv_rebar, &R.bindless_mat_bda)) return false;
    R.bindless_mat_ptr = reinterpret_cast<SmBindlessMatEntry*>(bl_mat_p);
    if (!create_buf(dev, 256, ssbo_u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, R.xfb_state_buf, R.xfb_state_mem)) return false;
    if (!create_buf(dev, (VkDeviceSize)SmRasterEngine::MAX_AUX_SLOTS * sizeof(SmXfbDrawMeta),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hv, R.xfb_meta_buf, R.xfb_meta_mem, &R.xfb_meta_ptr, hv_rebar)) return false;
    return true;
}

static bool sm_create_dummy_img(SmDevice* dev, VkImageCreateFlags flags, VkImageType img_type, VkFormat fmt,
                                uint32_t layers, VkImageUsageFlags usage, VkImage& out_img, VkDeviceMemory& out_mem) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, flags, img_type, fmt,
        {1, 1, 1}, 1, layers, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (dev->fn.CreateImage(dev->real_dev, &ci, nullptr, &out_img) != VK_SUCCESS) return false;
    VkMemoryRequirements mr{};
    dev->fn.GetImageMemoryRequirements(dev->real_dev, out_img, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
        sm_find_mem_type(dev->pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &out_mem) != VK_SUCCESS) return false;
    dev->fn.BindImageMemory(dev->real_dev, out_img, out_mem, 0);
    return true;
}

static void sm_init_raster_bindless_dummies(SmDevice* dev) {
    auto& R = dev->rast;
    auto make_view = [&](VkImage img, VkImageViewType vt, VkFormat fmt, uint32_t layers, VkImageView& out_v) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img,
            vt, fmt, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers}};
        dev->fn.CreateImageView(dev->real_dev, &ivci, nullptr, &out_v);
    };
    const VkImageUsageFlags samp_u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (R.has_bindless && R.bindless_dsl) {
        const uint32_t np = R.has_bindless_tbuf ? 5u : 4u;
        VkDescriptorPoolSize bps[5] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SM_BINDLESS_MAX_TEX},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          SM_BINDLESS_MAX_IMG + SM_BINDLESS_MAX_IMG3D + SM_BINDLESS_MAX_CUBE + SM_BINDLESS_MAX_CUBEARR +
                                                        SM_BINDLESS_MAX_UIMG3D + SM_BINDLESS_MAX_UIMG2D + SM_BINDLESS_MAX_IMG2DARR},
            {VK_DESCRIPTOR_TYPE_SAMPLER,                SM_BINDLESS_MAX_SAMP},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1},
            {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,   R.bl_max_tbuf * 3u},
        };
        VkDescriptorPoolCreateInfo bpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr,
            VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT, 1, np, bps};
        if (dev->fn.CreateDescriptorPool(dev->real_dev, &bpci, nullptr, &R.bindless_pool) == VK_SUCCESS) {
            VkDescriptorSetAllocateInfo bai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, R.bindless_pool, 1, &R.bindless_dsl};
            if (dev->fn.AllocateDescriptorSets(dev->real_dev, &bai, &R.bindless_ds) == VK_SUCCESS) {
                if (sm_create_dummy_img(dev, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 1, samp_u, R.dummy_tex_img, R.dummy_tex_mem)) {
                    make_view(R.dummy_tex_img, VK_IMAGE_VIEW_TYPE_2D,       VK_FORMAT_R8G8B8A8_UNORM, 1, R.dummy_tex_view);
                    make_view(R.dummy_tex_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM, 1, R.dummy_img2darr_view);
                }
                if (sm_create_dummy_img(dev, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R32_UINT, 1, samp_u, R.dummy_uimg2d, R.dummy_uimg2d_mem))
                    make_view(R.dummy_uimg2d, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_UINT, 1, R.dummy_uimg2d_view);
                if (sm_create_dummy_img(dev, 0, VK_IMAGE_TYPE_3D, VK_FORMAT_R32_UINT, 1, samp_u, R.dummy_uimg3d, R.dummy_uimg3d_mem))
                    make_view(R.dummy_uimg3d, VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_R32_UINT, 1, R.dummy_uimg3d_view);
                if (sm_create_dummy_img(dev, 0, VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 1, samp_u, R.dummy_img3d, R.dummy_img3d_mem))
                    make_view(R.dummy_img3d, VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 1, R.dummy_img3d_view);
                if (sm_create_dummy_img(dev, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 6, samp_u, R.dummy_cube, R.dummy_cube_mem)) {
                    make_view(R.dummy_cube, VK_IMAGE_VIEW_TYPE_CUBE,       VK_FORMAT_R8G8B8A8_UNORM, 6, R.dummy_cube_view);
                    make_view(R.dummy_cube, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, VK_FORMAT_R8G8B8A8_UNORM, 6, R.dummy_cubearr_view);
                }
                VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0,
                    VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR,
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
                dev->fn.CreateSampler(dev->real_dev, &sci, nullptr, &R.dummy_sampler);

                if ((R.dummy_tex_img || R.dummy_img3d || R.dummy_cube) && dev->main_queue && dev->main_queue->real_q) {
                    VkCommandPool tcp = VK_NULL_HANDLE;
                    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                        VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, dev->pd->backend_compute_qf};
                    if (dev->fn.CreateCommandPool(dev->real_dev, &cpci, nullptr, &tcp) == VK_SUCCESS) {
                        VkCommandBuffer tcb = VK_NULL_HANDLE;
                        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, tcp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
                        if (dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, &tcb) == VK_SUCCESS) {
                            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
                            dev->fn.BeginCommandBuffer(tcb, &cbbi);
                            VkClearColorValue zc{};
                            VkImage dummies[5] = {R.dummy_tex_img, R.dummy_img3d, R.dummy_cube, R.dummy_uimg2d, R.dummy_uimg3d};
                            uint32_t dlays[5]  = {1u, 1u, 6u, 1u, 1u};
                            for (int di = 0; di < 5; ++di) {
                                if (!dummies[di]) continue;
                                VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dlays[di]};
                                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                    dummies[di], rng};
                                dev->fn.CmdPipelineBarrier(tcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
                                dev->fn.CmdClearColorImage(tcb, dummies[di], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zc, 1, &rng);
                                bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                                bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                dev->fn.CmdPipelineBarrier(tcb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
                            }
                            dev->fn.EndCommandBuffer(tcb);
                            VkFence tf = VK_NULL_HANDLE;
                            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                            if (dev->fn.CreateFence(dev->real_dev, &fci, nullptr, &tf) == VK_SUCCESS) {
                                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &tcb, 0, nullptr};
                                { std::lock_guard<std::mutex> qlk(dev->main_queue->mtx); dev->fn.QueueSubmit(dev->main_queue->real_q, 1, &si, tf); }
                                dev->fn.WaitForFences(dev->real_dev, 1, &tf, VK_TRUE, 5000000000ULL);
                                dev->fn.DestroyFence(dev->real_dev, tf, nullptr);
                            }
                        }
                        dev->fn.DestroyCommandPool(dev->real_dev, tcp, nullptr);
                    }
                }
                if (R.dummy_tex_view && R.dummy_img3d_view && R.dummy_cube_view && R.dummy_sampler) {
                    VkDescriptorImageInfo di_comb{R.dummy_sampler, R.dummy_tex_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo di_img{VK_NULL_HANDLE, R.dummy_tex_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo di_img3d{VK_NULL_HANDLE, R.dummy_img3d_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo di_cube{VK_NULL_HANDLE, R.dummy_cube_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo di_cubearr{VK_NULL_HANDLE, R.dummy_cubearr_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo di_uimg3d{VK_NULL_HANDLE, R.dummy_uimg3d_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo di_uimg2d{VK_NULL_HANDLE, R.dummy_uimg2d_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo di_img2darr{VK_NULL_HANDLE, R.dummy_img2darr_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo di_samp{R.dummy_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
                    VkDescriptorBufferInfo bi_mat{R.bindless_mat_buf, 0, VK_WHOLE_SIZE};
                    VkWriteDescriptorSet ws[13] = {
                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di_comb,  nullptr, nullptr},
                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          &di_img,   nullptr, nullptr},
                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER,                &di_samp,  nullptr, nullptr},
                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,   &bi_mat, nullptr},
                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          &di_img3d, nullptr, nullptr},
                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          &di_cube,  nullptr, nullptr},
                    };
                    uint32_t nw = 6u;
                    if (R.dummy_cubearr_view)  ws[nw++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds,  6, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di_cubearr,  nullptr, nullptr};
                    if (R.dummy_uimg3d_view)   ws[nw++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds, 10, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di_uimg3d,   nullptr, nullptr};
                    if (R.dummy_uimg2d_view)   ws[nw++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds, 11, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di_uimg2d,   nullptr, nullptr};
                    if (R.dummy_img2darr_view) ws[nw++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds, 12, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &di_img2darr, nullptr, nullptr};
                    if (R.has_bindless_tbuf && dev->fn.CreateBufferView && R.dummy_buf) {
                        const VkFormat dfmts[3] = {
                            VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT
                        };
                        bool tb_ok = true;
                        for (uint32_t k = 0; k < 3u; ++k) {
                            VkBufferViewCreateInfo bvci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0, R.dummy_buf, dfmts[k], 0, 65536};
                            if (dev->fn.CreateBufferView(dev->real_dev, &bvci, nullptr, &R.dummy_tbuf[k]) != VK_SUCCESS) tb_ok = false;
                        }
                        if (tb_ok) {
                            for (uint32_t k = 0; k < 3u; ++k)
                                ws[nw++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, R.bindless_ds, 7u + k, 0, 1,
                                            VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, nullptr, nullptr, &R.dummy_tbuf[k]};
                        } else {
                            R.has_bindless_tbuf = false;
                        }
                    }
                    dev->fn.UpdateDescriptorSets(dev->real_dev, nw, ws, 0, nullptr);
                } else {
                    R.has_bindless = false;
                    R.has_bindless_tbuf = false;
                }
            } else {
                R.has_bindless = false;
            }
        } else {
            R.has_bindless = false;
        }
    }

    // Unconditional 1x1 R32_SFLOAT dummy storage image (GENERAL) for FS internal set binding 20
    if (sm_create_dummy_img(dev, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R32_SFLOAT, 1,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            R.dummy_storage_img, R.dummy_storage_mem)) {
        make_view(R.dummy_storage_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_SFLOAT, 1, R.dummy_storage_view);
        if (dev->main_queue && dev->main_queue->real_q) {
            VkCommandPool tcp = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, dev->pd->backend_compute_qf};
            if (dev->fn.CreateCommandPool(dev->real_dev, &cpci, nullptr, &tcp) == VK_SUCCESS) {
                VkCommandBuffer tcb = VK_NULL_HANDLE;
                VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, tcp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
                if (dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, &tcb) == VK_SUCCESS) {
                    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
                    dev->fn.BeginCommandBuffer(tcb, &cbbi);
                    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                        R.dummy_storage_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    dev->fn.CmdPipelineBarrier(tcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                               0, 0, nullptr, 0, nullptr, 1, &bar);
                    dev->fn.EndCommandBuffer(tcb);
                    VkFence tf = VK_NULL_HANDLE;
                    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                    if (dev->fn.CreateFence(dev->real_dev, &fci, nullptr, &tf) == VK_SUCCESS) {
                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &tcb, 0, nullptr};
                        { std::lock_guard<std::mutex> qlk(dev->main_queue->mtx); dev->fn.QueueSubmit(dev->main_queue->real_q, 1, &si, tf); }
                        dev->fn.WaitForFences(dev->real_dev, 1, &tf, VK_TRUE, 5000000000ULL);
                        dev->fn.DestroyFence(dev->real_dev, tf, nullptr);
                    }
                }
                dev->fn.DestroyCommandPool(dev->real_dev, tcp, nullptr);
            }
        }
    }
}

static bool sm_init_raster_ds_rings(SmDevice* dev) {
    auto& R = dev->rast;
    uint32_t ND = SmRasterEngine::MAX_DS_RING;
    uint32_t NI = SmRasterEngine::MAX_IND_SLOTS;
    uint32_t NA = SmRasterEngine::MAX_AUX_SLOTS;
    const bool alloc_img_sync = (R.img_sync_dsl != VK_NULL_HANDLE && (R.img_sync_2d_pipe || R.img_sync_3d_pipe));
    uint32_t total_sets = ND * 7 + NI + NA * (alloc_img_sync ? 4u : 3u) + SM_MAX_RASTER_SLOTS * 32u;
    uint32_t total_ssbo = ND * (25 + 4 + 19 + 10 + 9 + 5 + 5) + (NI + SM_MAX_RASTER_SLOTS * 16u) * 7u + NA * (13 + 2 + 8) + SM_MAX_RASTER_SLOTS * 16u * 5u;
    uint32_t total_dyn_ssbo = ND * 3 + NA;
    VkDescriptorPoolSize ps[4] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total_ssbo},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, total_dyn_ssbo},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, NA},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, ND + (alloc_img_sync ? NA : 0u)},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, total_sets, 4, ps};
    if (dev->fn.CreateDescriptorPool(dev->real_dev, &dpci, nullptr, &R.desc_pool) != VK_SUCCESS) return false;

    auto alloc_batch = [&](VkDescriptorSetLayout dsl, uint32_t count, std::vector<VkDescriptorSet>& out) -> bool {
        out.resize(count, VK_NULL_HANDLE);
        std::vector<VkDescriptorSetLayout> layouts(count, dsl);
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, R.desc_pool, count, layouts.data()};
        return dev->fn.AllocateDescriptorSets(dev->real_dev, &ai, out.data()) == VK_SUCCESS;
    };
    if (!alloc_batch(R.clear_dsl,      NA, R.clear_ds)      ||
        !alloc_batch(R.blit_dsl,       NA, R.blit_ds)       ||
        (alloc_img_sync && !alloc_batch(R.img_sync_dsl, NA, R.img_sync_ds)) ||
        !alloc_batch(R.xfb_dsl,        NA, R.xfb_ds)        ||
        !alloc_batch(R.ind_prep_dsl,   NI, R.ind_prep_ds)   ||
        !alloc_batch(R.bin_dsl,        ND, R.bin_ds)        ||
        !alloc_batch(R.fine_dsl,       ND, R.fine_ds)       ||
        !alloc_batch(R.depth_only_dsl, ND, R.depth_only_ds) ||
        !alloc_batch(R.hiz_update_dsl, ND, R.hiz_update_ds) ||
        !alloc_batch(R.vs_int_dsl,     ND, R.vs_int_ds)     ||
        !alloc_batch(R.gs_int_dsl,     ND, R.gs_int_ds)     ||
        !alloc_batch(R.fs_int_dsl,     ND, R.fs_int_ds)) return false;
    for (uint32_t si = 0; si < R.num_slots; ++si) {
        VkDescriptorSetAllocateInfo rai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, R.desc_pool, 1, &R.ind_prep_dsl};
        if (dev->fn.AllocateDescriptorSets(dev->real_dev, &rai, &R.slots[si].direct_reset_ds) != VK_SUCCESS) return false;
        if (R.idx_scan_dsl) {
            VkDescriptorSetAllocateInfo iai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, R.desc_pool, 1, &R.idx_scan_dsl};
            if (dev->fn.AllocateDescriptorSets(dev->real_dev, &iai, &R.slots[si].idx_scan_ds) != VK_SUCCESS) return false;
        }
    }
    return true;
}

bool sm_init_raster_engine(SmDevice* dev) {
    const bool r_strict = sm_config().ring_strict;
    dev->rast.draw_ring.init("draw", SmRasterEngine::MAX_DRAWS_IN_FLIGHT, r_strict);
    dev->rast.batch_meta_ring.init("batch_meta", SmRasterEngine::MAX_DRAWS_IN_FLIGHT, r_strict);
    dev->rast.mega_meta_ring.init("mega_meta", SmRasterEngine::MAX_DRAWS_IN_FLIGHT, r_strict);
    dev->rast.xfb_meta_ring.init("xfb_meta", SmRasterEngine::MAX_AUX_SLOTS, r_strict);
    dev->rast.copy_desc_ring.init("copy_desc", SmRasterEngine::MAX_COPY_DESCS, r_strict);
    dev->rt.rt_dispatch_ring.init("rt_dispatch", SmRtEngine::MAX_RT_DISPATCH_SLOTS, r_strict);
    dev->rast.ring_retire.clear();
    std::string auto_shader_dir;
    const char* shader_dir = sm_config().shader_dir.empty() ? nullptr : sm_config().shader_dir.c_str();
    if (!shader_dir || !shader_dir[0]) {
        Dl_info dli{};
        if (dladdr((void*)&sm_init_raster_engine, &dli) && dli.dli_fname && dli.dli_fname[0]) {
            std::string so_path(dli.dli_fname);
            size_t slash = so_path.find_last_of('/');
            if (slash != std::string::npos) {
                auto_shader_dir = so_path.substr(0, slash);
                shader_dir = auto_shader_dir.c_str();
            }
        }
        if (!shader_dir || !shader_dir[0]) shader_dir = "./build";
    }
    sm_init_raster_dsls(dev);
    if (!sm_init_raster_pipelines(dev, shader_dir)) return false;
    if (!sm_init_raster_buffers(dev)) return false;
    sm_init_raster_bindless_dummies(dev);
    if (!sm_init_raster_ds_rings(dev)) return false;
    if (!sm_ensure_vis_size(dev, 4096, 4096, 0u)) return false;
#ifdef VK_EXT_descriptor_buffer
    if (!sm_init_desc_buf_engine(dev)) {
        fprintf(stderr, "[SmRast] ERROR: sm_init_desc_buf_engine failed!\n");
        return false;
    }
#endif
    sm_hopper_init(dev);
    return true;
}

bool sm_ensure_vis_size(SmDevice* dev, uint32_t w, uint32_t h, uint32_t slot_idx, bool need_vis) {
    std::lock_guard<std::recursive_mutex> rlk(dev->res_mtx);
    auto& R = dev->rast;
    auto& S = R.slot(slot_idx);
    const uint32_t max_dim = (slot_idx == 0u) ? 16384u : 8192u;
    w = std::clamp(w, 1u, max_dim);
    h = std::clamp(h, 1u, max_dim);
    if (w <= S.cur_w && h <= S.cur_h && S.vis_buf != VK_NULL_HANDLE &&
        (!need_vis || (uint64_t)w * (uint64_t)h <= S.vis_cap_px)) return true;
    uint32_t nw = std::max(w, S.cur_w);
    uint32_t nh = std::max(h, S.cur_h);
    // Avoid repeated small reallocations on slots 1..N-1:
    //  - <512px (unit tests / 64x64 cascades): floor at 512x512 (~42 MB) so 6-layer sp_bpeel & K_MAX=31 light batches work identically!
    //  - >=512px (real games like 1280x720 / 2048x2048): snap to 4096x4096 on >=48 GiB GPUs (else 2048x2048) for full parity with Slot 0!
    uint64_t dev_vram_vis = 0;
    if (dev->pd) {
        for (uint32_t hi = 0; hi < dev->pd->mem_props.memoryHeapCount; ++hi) {
            if (dev->pd->mem_props.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                dev_vram_vis = std::max<uint64_t>(dev_vram_vis, dev->pd->mem_props.memoryHeaps[hi].size);
        }
    }
    if (slot_idx > 0u) {
        if (nw >= 512u || nh >= 512u) {
            // Keep aux wave slots compact (2048x2048 unless app exceeds 2048) to avoid exhausting BDA/heap0 pool
            uint32_t snap = 2048u;
            if (nw < snap) nw = snap;
            if (nh < snap) nh = snap;
        } else {
            if (nw < 512u) nw = 512u;
            if (nh < 512u) nh = 512u;
        }
    }
    uint32_t tx = (nw + 15) / 16;
    uint32_t ty = (nh + 15) / 16;
    uint32_t num_tiles = tx * ty;

    VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer new_vis = VK_NULL_HANDLE, new_tc = VK_NULL_HANDLE, new_tb = VK_NULL_HANDLE, new_at = VK_NULL_HANDLE;
    VkDeviceMemory new_vis_m = VK_NULL_HANDLE, new_tc_m = VK_NULL_HANDLE, new_tb_m = VK_NULL_HANDLE, new_at_m = VK_NULL_HANDLE;
    uint64_t new_vis_bda = 0, new_tc_bda = 0, new_tb_bda = 0, new_at_bda = 0;
    uint64_t new_vis_cu_ptr = 0; void* new_vis_cu_ext = nullptr; VkDeviceSize new_vis_mem_sz = 0;
    bool exp_fd = (slot_idx == 0u);
    // Slot 0 gets 60M/32M pixels on >=24 GiB GPUs for Hopper DeferredLightBatch (K_MAX=63).
    // Auxiliary wave slots (slot_idx > 0) only ever store 1 layer of vis_px (legacy 10-layer peel removed).
    const uint64_t req_vis_px = need_vis
                                ? std::max<uint64_t>((uint64_t)nw * (uint64_t)nh, S.vis_cap_px)
                                : std::max<uint64_t>(std::min<uint64_t>((uint64_t)nw * (uint64_t)nh, 64ULL * 1024ULL * 1024ULL), S.vis_cap_px);
    const uint64_t new_vis_cap_px = (slot_idx == 0u && dev_vram_vis >= (48ULL << 30))
                                    ? std::max<uint64_t>(req_vis_px, 60ULL * 1024ULL * 1024ULL)
                                    : ((slot_idx == 0u && dev_vram_vis >= (24ULL << 30))
                                       ? std::max<uint64_t>(req_vis_px, 32ULL * 1024ULL * 1024ULL)
                                       : req_vis_px);
    auto cleanup_new = [&]() {
        if (new_vis) dev->fn.DestroyBuffer(dev->real_dev, new_vis, nullptr);
        if (new_vis_m) dev->fn.FreeMemory(dev->real_dev, new_vis_m, nullptr);
        if (new_tc) dev->fn.DestroyBuffer(dev->real_dev, new_tc, nullptr);
        if (new_tc_m) dev->fn.FreeMemory(dev->real_dev, new_tc_m, nullptr);
        if (new_tb) dev->fn.DestroyBuffer(dev->real_dev, new_tb, nullptr);
        if (new_tb_m) dev->fn.FreeMemory(dev->real_dev, new_tb_m, nullptr);
        if (new_at) dev->fn.DestroyBuffer(dev->real_dev, new_at, nullptr);
        if (new_at_m) dev->fn.FreeMemory(dev->real_dev, new_at_m, nullptr);
    };
    if (!create_buf(dev, (VkDeviceSize)new_vis_cap_px * 8ULL, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, new_vis, new_vis_m, nullptr, 0, &new_vis_bda,
                    exp_fd, exp_fd ? &new_vis_cu_ptr : nullptr, exp_fd ? &new_vis_cu_ext : nullptr, exp_fd ? &new_vis_mem_sz : nullptr)) { cleanup_new(); return false; }
    if (!create_buf(dev, (VkDeviceSize)(num_tiles * 2 + 16) * 4, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, new_tc, new_tc_m, nullptr, 0, &new_tc_bda)) { cleanup_new(); return false; }
    uint64_t new_cap_tb = (uint64_t)num_tiles * (uint64_t)SM_MAX_TRIS_PER_TILE;
    if (nw >= 512u || nh >= 512u) {
        uint64_t min_tb = (dev_vram_vis >= (24ULL << 30)) ? (32ULL * 1024ULL * 1024ULL) : (16ULL * 1024ULL * 1024ULL);
        if (new_cap_tb < min_tb) new_cap_tb = min_tb;
    }
    const uint64_t max_tb = (slot_idx > 0u) ? (64ULL * 1024ULL * 1024ULL)
                          : (dev_vram_vis >= (48ULL << 30)) ? (512ULL * 1024ULL * 1024ULL)
                          : ((dev_vram_vis >= (24ULL << 30)) ? (256ULL * 1024ULL * 1024ULL)
                             : (64ULL * 1024ULL * 1024ULL));
    if (new_cap_tb > max_tb) new_cap_tb = max_tb;
    if (!create_buf(dev, (VkDeviceSize)(new_cap_tb * 4ULL), u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, new_tb, new_tb_m, nullptr, 0, &new_tb_bda)) { cleanup_new(); return false; }
    VkDeviceSize at_bytes = std::max<VkDeviceSize>(32ull * 1024ull * 1024ull, (VkDeviceSize)num_tiles * 6ull * 4ull);
    if (!create_buf(dev, at_bytes, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, new_at, new_at_m, nullptr, 0, &new_at_bda)) { cleanup_new(); return false; }
    uint32_t new_cap_at = (uint32_t)(at_bytes / 4ull);

    // Synchronously zero-init new_tc and 0xFF-init new_vis on main_queue BEFORE publishing, so multi-threaded
    // DX12 command buffer recording can NEVER submit a CB that reads uninitialized tile_counts or vis_buf!
    bool init_done = false;
    bool did_idx_init = false;
    if (dev->main_queue && dev->main_queue->real_q != VK_NULL_HANDLE) {
        VkCommandPool tmp_cp = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
            VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, dev->pd->backend_compute_qf};
        if (dev->fn.CreateCommandPool(dev->real_dev, &cpci, nullptr, &tmp_cp) == VK_SUCCESS) {
            VkCommandBuffer tmp_cb = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                tmp_cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, &tmp_cb) == VK_SUCCESS) {
                VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                if (dev->fn.BeginCommandBuffer(tmp_cb, &cbbi) == VK_SUCCESS) {
                    dev->fn.CmdFillBuffer(tmp_cb, new_vis, 0, VK_WHOLE_SIZE, 0xFFFFFFFFu);
                    dev->fn.CmdFillBuffer(tmp_cb, new_tc, 0, VK_WHOLE_SIZE, 0u);
                    if (!S.idx_scan_inited && S.ind_disp_buf) {
                        dev->fn.CmdFillBuffer(tmp_cb, S.ind_disp_buf, 0, VK_WHOLE_SIZE, 0u);
                        if (slot_idx == 0u && R.idx_cache_buf) dev->fn.CmdFillBuffer(tmp_cb, R.idx_cache_buf, 0, VK_WHOLE_SIZE, 0u);
                        VkMemoryBarrier tmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
                        dev->fn.CmdPipelineBarrier(tmp_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &tmb, 0, nullptr, 0, nullptr);
                        uint32_t init_min = 0xFFFFFFFFu;
                        dev->fn.CmdUpdateBuffer(tmp_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_IDX_MIN * 4u, 4u, &init_min);
                        uint32_t bda2[2] = {
                            (uint32_t)(R.mega_idx_bda & 0xFFFFFFFFULL),
                            (uint32_t)(R.mega_idx_bda >> 32)
                        };
                        dev->fn.CmdUpdateBuffer(tmp_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_IDX_BDA_LO * 4u, 8u, bda2);
                        did_idx_init = true;
                    }
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                    dev->fn.CmdPipelineBarrier(tmp_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                    dev->fn.EndCommandBuffer(tmp_cb);
                    VkFence tmp_f = VK_NULL_HANDLE;
                    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                    if (dev->fn.CreateFence(dev->real_dev, &fci, nullptr, &tmp_f) == VK_SUCCESS) {
                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &tmp_cb, 0, nullptr};
                        VkResult sr;
                        {
                            std::lock_guard<std::mutex> qlk(dev->main_queue->mtx);
                            sr = dev->fn.QueueSubmit(dev->main_queue->real_q, 1, &si, tmp_f);
                        }
                        if (sr == VK_SUCCESS &&
                            dev->fn.WaitForFences(dev->real_dev, 1, &tmp_f, VK_TRUE, 5000000000ULL) == VK_SUCCESS) {
                            init_done = true;
                        }
                        dev->fn.DestroyFence(dev->real_dev, tmp_f, nullptr);
                    }
                }
            }
            dev->fn.DestroyCommandPool(dev->real_dev, tmp_cp, nullptr);
        }
    }

    {
        std::lock_guard<std::mutex> dlk(dev->mtx);
        const bool was_resize = (S.vis_buf != VK_NULL_HANDLE);
        if (was_resize) {
            R.retired_bufs.push_back({S.vis_buf, S.vis_mem});
            R.retired_bufs.push_back({S.tile_count_buf, S.tile_count_mem});
            R.retired_bufs.push_back({S.tile_bins_buf, S.tile_bins_mem});
            R.retired_bufs.push_back({S.active_tiles_buf, S.active_tiles_mem});
        }
        S.vis_buf = new_vis; S.vis_mem = new_vis_m; S.vis_bda = new_vis_bda;
        S.vis_cap_px = new_vis_cap_px;
        if (exp_fd) { S.vis_cu_ptr = new_vis_cu_ptr; S.vis_cu_ext = new_vis_cu_ext; S.vis_mem_sz = new_vis_mem_sz; }
        S.tile_count_buf = new_tc; S.tile_count_mem = new_tc_m; S.tile_count_bda = new_tc_bda;
        S.tile_bins_buf = new_tb; S.tile_bins_mem = new_tb_m; S.tile_bins_bda = new_tb_bda;
        S.active_tiles_buf = new_at; S.active_tiles_mem = new_at_m; S.active_tiles_bda = new_at_bda;
        S.cap_active_tiles = new_cap_at;
        S.cap_tile_bins = new_cap_tb;
        S.cur_w = nw; S.cur_h = nh;
        S.tiles_x = tx; S.tiles_y = ty;
        S.vis_inited = init_done;
        if (init_done && did_idx_init) S.idx_scan_inited = true;
        {
            std::unique_lock<std::shared_mutex> dlk(R.ds_pool_mtx);
            R.bin_ds_cache.clear();
            R.fine_ds_cache.clear();
            R.fs_ds_cache.clear();
            R.gs_ds_cache.clear();
            R.dep_ds_cache.clear();
            R.hiz_ds_cache.clear();
            R.ind_prep_ds_cache.clear();
            R.ds_cache_gen.fetch_add(1, std::memory_order_release);
        }
        if (S.direct_reset_ds) {
            if (was_resize) {
                VkDescriptorSet fresh_ds = VK_NULL_HANDLE;
                VkDescriptorSetAllocateInfo fai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, R.desc_pool, 1, &R.ind_prep_dsl};
                if (R.desc_pool && R.ind_prep_dsl && dev->fn.AllocateDescriptorSets(dev->real_dev, &fai, &fresh_ds) == VK_SUCCESS && fresh_ds) S.direct_reset_ds = fresh_ds;
            }
            VkBuffer rbufs[7] = {R.dummy_buf, R.vs_ubo_buf, S.tile_count_buf, S.ind_disp_buf, R.dummy_buf, R.dummy_buf, R.mega_meta_buf};
            VkDescriptorBufferInfo rbi[7];
            VkWriteDescriptorSet rws[7];
            for (uint32_t bi = 0; bi < 7; ++bi) {
                rbi[bi] = {rbufs[bi], 0, VK_WHOLE_SIZE};
                rws[bi] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, S.direct_reset_ds, bi, 0, 1,
                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rbi[bi], nullptr};
            }
            dev->fn.UpdateDescriptorSets(dev->real_dev, 7, rws, 0, nullptr);
        }
        if (S.idx_scan_ds) {
            if (was_resize) {
                VkDescriptorSet fresh_ds = VK_NULL_HANDLE;
                VkDescriptorSetAllocateInfo fai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, R.desc_pool, 1, &R.idx_scan_dsl};
                if (R.desc_pool && R.idx_scan_dsl && dev->fn.AllocateDescriptorSets(dev->real_dev, &fai, &fresh_ds) == VK_SUCCESS && fresh_ds) S.idx_scan_ds = fresh_ds;
            }
            VkBuffer ibufs[5] = {S.ind_disp_buf, R.vs_ubo_buf, R.mega_meta_buf, R.mega_idx_buf ? R.mega_idx_buf : R.dummy_buf, S.tile_count_buf};
            VkDescriptorBufferInfo ibi[5];
            VkWriteDescriptorSet iws[5];
            for (uint32_t bi = 0; bi < 5; ++bi) {
                ibi[bi] = {ibufs[bi], 0, VK_WHOLE_SIZE};
                iws[bi] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, S.idx_scan_ds, bi, 0, 1,
                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ibi[bi], nullptr};
            }
            dev->fn.UpdateDescriptorSets(dev->real_dev, 5, iws, 0, nullptr);
        }
    }
    return true;
}

void sm_destroy_raster_engine(SmDevice* dev) {
    auto& R = dev->rast;
    if (!dev->real_dev) return;
    dev->fn.DeviceWaitIdle(dev->real_dev);
#ifdef VK_EXT_descriptor_buffer
    sm_destroy_desc_buf_engine(dev);
#endif
    sm_hopper_destroy(dev);
    auto dpipe = [&](VkPipeline& p) { if (p) { dev->fn.DestroyPipeline(dev->real_dev, p, nullptr); p = VK_NULL_HANDLE; } };
    dpipe(R.clear_pipe); R.bin_pipe = VK_NULL_HANDLE; R.bin_bda_pipe = VK_NULL_HANDLE; for (int _i = 0; _i < 4; ++_i) { dpipe(R.bin_pipes[_i]); dpipe(R.bin_bda_pipes[_i]); } for (int _i = 0; _i < 3; ++_i) { dpipe(R.bin_st_pipes[_i]); dpipe(R.bin_bda_st_pipes[_i]); } dpipe(R.prim_bin_pipe); dpipe(R.fine_pipe); dpipe(R.occ_fine_pipe); dpipe(R.ind_prep_pipe); dpipe(R.mdi_compact_pipe); dpipe(R.qadd_pipe); dpipe(R.mesh_prep_pipe); dpipe(R.idx_scan_pipe);
    if (R.mdi_compact_pl) { dev->fn.DestroyPipelineLayout(dev->real_dev, R.mdi_compact_pl, nullptr); R.mdi_compact_pl = VK_NULL_HANDLE; }
    if (R.qadd_pl)        { dev->fn.DestroyPipelineLayout(dev->real_dev, R.qadd_pl, nullptr);        R.qadd_pl = VK_NULL_HANDLE; }
    dpipe(R.clear_bda_pipe); dpipe(R.bda_copy_pipe);
    if (R.mesh_prep_pl)   { dev->fn.DestroyPipelineLayout(dev->real_dev, R.mesh_prep_pl, nullptr);   R.mesh_prep_pl = VK_NULL_HANDLE; }
    if (R.clear_bda_pl)   { dev->fn.DestroyPipelineLayout(dev->real_dev, R.clear_bda_pl, nullptr);   R.clear_bda_pl = VK_NULL_HANDLE; }
    if (R.bda_copy_pl)    { dev->fn.DestroyPipelineLayout(dev->real_dev, R.bda_copy_pl, nullptr);    R.bda_copy_pl = VK_NULL_HANDLE; }
    dpipe(R.depth_only_pipe); dpipe(R.blit_pipe); dpipe(R.img_sync_2d_pipe); dpipe(R.img_sync_3d_pipe); dpipe(R.hiz_update_pipe); dpipe(R.xfb_pipe); dpipe(R.null_fs_occ_pipe);
    if (R.img_sync_pl)    { dev->fn.DestroyPipelineLayout(dev->real_dev, R.img_sync_pl, nullptr); R.img_sync_pl = VK_NULL_HANDLE; }
    if (R.img_sync_dsl)   { dev->fn.DestroyDescriptorSetLayout(dev->real_dev, R.img_sync_dsl, nullptr); R.img_sync_dsl = VK_NULL_HANDLE; }
    R.img_sync_ds.clear(); R.img_sync_ds_cache.clear();
    if (R.idx_scan_pl)    { dev->fn.DestroyPipelineLayout(dev->real_dev, R.idx_scan_pl, nullptr); R.idx_scan_pl = VK_NULL_HANDLE; }
    if (R.idx_scan_dsl)   { dev->fn.DestroyDescriptorSetLayout(dev->real_dev, R.idx_scan_dsl, nullptr); R.idx_scan_dsl = VK_NULL_HANDLE; }
    if (R.mega_idx_buf)   { dev->fn.DestroyBuffer(dev->real_dev, R.mega_idx_buf, nullptr); R.mega_idx_buf = VK_NULL_HANDLE; }
    if (R.mega_idx_mem)   { dev->fn.FreeMemory(dev->real_dev, R.mega_idx_mem, nullptr); R.mega_idx_mem = VK_NULL_HANDLE; }
    if (R.idx_cache_buf)  { dev->fn.DestroyBuffer(dev->real_dev, R.idx_cache_buf, nullptr); R.idx_cache_buf = VK_NULL_HANDLE; }
    if (R.idx_cache_mem)  { dev->fn.FreeMemory(dev->real_dev, R.idx_cache_mem, nullptr); R.idx_cache_mem = VK_NULL_HANDLE; }
    R.idx_cache_bda = 0;
    if (R.idx_snap_buf)   { dev->fn.DestroyBuffer(dev->real_dev, R.idx_snap_buf, nullptr); R.idx_snap_buf = VK_NULL_HANDLE; }
    if (R.idx_snap_mem)   { dev->fn.FreeMemory(dev->real_dev, R.idx_snap_mem, nullptr); R.idx_snap_mem = VK_NULL_HANDLE; }
    R.idx_snap_ptr = nullptr; R.idx_snap_bda = 0;
    if (R.copy_desc_buf)  { dev->fn.DestroyBuffer(dev->real_dev, R.copy_desc_buf, nullptr); R.copy_desc_buf = VK_NULL_HANDLE; }
    if (R.copy_desc_mem)  { dev->fn.FreeMemory(dev->real_dev, R.copy_desc_mem, nullptr); R.copy_desc_mem = VK_NULL_HANDLE; }
    R.copy_desc_ptr = nullptr; R.copy_desc_bda = 0;
    if (R.mega_ind_bda_buf) { dev->fn.DestroyBuffer(dev->real_dev, R.mega_ind_bda_buf, nullptr); R.mega_ind_bda_buf = VK_NULL_HANDLE; }
    if (R.mega_ind_bda_mem) { dev->fn.FreeMemory(dev->real_dev, R.mega_ind_bda_mem, nullptr); R.mega_ind_bda_mem = VK_NULL_HANDLE; }
    for (int f = 0; f < 6; ++f) {
        if (R.cubemap_face_buf[f]) { dev->fn.DestroyBuffer(dev->real_dev, R.cubemap_face_buf[f], nullptr); R.cubemap_face_buf[f] = VK_NULL_HANDLE; }
        if (R.cubemap_face_mem[f]) { dev->fn.FreeMemory(dev->real_dev, R.cubemap_face_mem[f], nullptr); R.cubemap_face_mem[f] = VK_NULL_HANDLE; }
        R.cubemap_face_bda[f] = 0;
    }
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
        if (R.layered_stack_buf[r]) { dev->fn.DestroyBuffer(dev->real_dev, R.layered_stack_buf[r], nullptr); R.layered_stack_buf[r] = VK_NULL_HANDLE; }
        if (R.layered_stack_mem[r]) { dev->fn.FreeMemory(dev->real_dev, R.layered_stack_mem[r], nullptr); R.layered_stack_mem[r] = VK_NULL_HANDLE; }
        R.layered_stack_bda[r] = 0;
        R.layered_stack_cap[r] = 0;
    }
    if (R.dummy_img2darr_view) { dev->fn.DestroyImageView(dev->real_dev, R.dummy_img2darr_view, nullptr); R.dummy_img2darr_view = VK_NULL_HANDLE; }
    if (R.dummy_tex_view) { dev->fn.DestroyImageView(dev->real_dev, R.dummy_tex_view, nullptr); R.dummy_tex_view = VK_NULL_HANDLE; }
    if (R.dummy_tex_img)  { dev->fn.DestroyImage(dev->real_dev, R.dummy_tex_img, nullptr); R.dummy_tex_img = VK_NULL_HANDLE; }
    if (R.dummy_tex_mem)  { dev->fn.FreeMemory(dev->real_dev, R.dummy_tex_mem, nullptr); R.dummy_tex_mem = VK_NULL_HANDLE; }
    if (R.dummy_uimg2d_view) { dev->fn.DestroyImageView(dev->real_dev, R.dummy_uimg2d_view, nullptr); R.dummy_uimg2d_view = VK_NULL_HANDLE; }
    if (R.dummy_uimg2d)      { dev->fn.DestroyImage(dev->real_dev, R.dummy_uimg2d, nullptr); R.dummy_uimg2d = VK_NULL_HANDLE; }
    if (R.dummy_uimg2d_mem)  { dev->fn.FreeMemory(dev->real_dev, R.dummy_uimg2d_mem, nullptr); R.dummy_uimg2d_mem = VK_NULL_HANDLE; }
    if (R.dummy_uimg3d_view) { dev->fn.DestroyImageView(dev->real_dev, R.dummy_uimg3d_view, nullptr); R.dummy_uimg3d_view = VK_NULL_HANDLE; }
    if (R.dummy_uimg3d)      { dev->fn.DestroyImage(dev->real_dev, R.dummy_uimg3d, nullptr); R.dummy_uimg3d = VK_NULL_HANDLE; }
    if (R.dummy_uimg3d_mem)  { dev->fn.FreeMemory(dev->real_dev, R.dummy_uimg3d_mem, nullptr); R.dummy_uimg3d_mem = VK_NULL_HANDLE; }
    if (R.dummy_storage_view) { dev->fn.DestroyImageView(dev->real_dev, R.dummy_storage_view, nullptr); R.dummy_storage_view = VK_NULL_HANDLE; }
    if (R.dummy_storage_img)  { dev->fn.DestroyImage(dev->real_dev, R.dummy_storage_img, nullptr); R.dummy_storage_img = VK_NULL_HANDLE; }
    if (R.dummy_storage_mem)  { dev->fn.FreeMemory(dev->real_dev, R.dummy_storage_mem, nullptr); R.dummy_storage_mem = VK_NULL_HANDLE; }
    if (R.dummy_img3d_view) { dev->fn.DestroyImageView(dev->real_dev, R.dummy_img3d_view, nullptr); R.dummy_img3d_view = VK_NULL_HANDLE; }
    if (R.dummy_img3d)      { dev->fn.DestroyImage(dev->real_dev, R.dummy_img3d, nullptr); R.dummy_img3d = VK_NULL_HANDLE; }
    if (R.dummy_img3d_mem)  { dev->fn.FreeMemory(dev->real_dev, R.dummy_img3d_mem, nullptr); R.dummy_img3d_mem = VK_NULL_HANDLE; }
    if (R.dummy_cubearr_view) { dev->fn.DestroyImageView(dev->real_dev, R.dummy_cubearr_view, nullptr); R.dummy_cubearr_view = VK_NULL_HANDLE; }
    if (R.dummy_cube_view)  { dev->fn.DestroyImageView(dev->real_dev, R.dummy_cube_view, nullptr); R.dummy_cube_view = VK_NULL_HANDLE; }
    if (R.dummy_cube)       { dev->fn.DestroyImage(dev->real_dev, R.dummy_cube, nullptr); R.dummy_cube = VK_NULL_HANDLE; }
    if (R.dummy_cube_mem)   { dev->fn.FreeMemory(dev->real_dev, R.dummy_cube_mem, nullptr); R.dummy_cube_mem = VK_NULL_HANDLE; }
    if (R.dummy_sampler)  { dev->fn.DestroySampler(dev->real_dev, R.dummy_sampler, nullptr); R.dummy_sampler = VK_NULL_HANDLE; }
    if (R.dummy_tbuf[0] || R.dummy_tbuf[1] || R.dummy_tbuf[2]) {
        auto dbv = (PFN_vkDestroyBufferView)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkDestroyBufferView");
        for (int k = 0; k < 3; ++k) {
            if (R.dummy_tbuf[k] && dbv) dbv(dev->real_dev, R.dummy_tbuf[k], nullptr);
            R.dummy_tbuf[k] = VK_NULL_HANDLE;
        }
    }
    if (R.bindless_pool)  { dev->fn.DestroyDescriptorPool(dev->real_dev, R.bindless_pool, nullptr); R.bindless_pool = VK_NULL_HANDLE; }
    if (R.bindless_dsl)   { dev->fn.DestroyDescriptorSetLayout(dev->real_dev, R.bindless_dsl, nullptr); R.bindless_dsl = VK_NULL_HANDLE; }
    if (R.mega_meta_buf)  { dev->fn.DestroyBuffer(dev->real_dev, R.mega_meta_buf, nullptr); R.mega_meta_buf = VK_NULL_HANDLE; }
    if (R.mega_meta_mem)  { dev->fn.FreeMemory(dev->real_dev, R.mega_meta_mem, nullptr); R.mega_meta_mem = VK_NULL_HANDLE; }
    if (R.bindless_mat_buf){ dev->fn.DestroyBuffer(dev->real_dev, R.bindless_mat_buf, nullptr); R.bindless_mat_buf = VK_NULL_HANDLE; }
    if (R.bindless_mat_mem){ dev->fn.FreeMemory(dev->real_dev, R.bindless_mat_mem, nullptr); R.bindless_mat_mem = VK_NULL_HANDLE; }
    auto dbuf = [&](VkBuffer& b, VkDeviceMemory& m) {
        if (b) { dev->fn.DestroyBuffer(dev->real_dev, b, nullptr); b = VK_NULL_HANDLE; }
        if (m) { dev->fn.FreeMemory(dev->real_dev, m, nullptr);    m = VK_NULL_HANDLE; }
    };
    for (uint32_t si = 0; si < SM_MAX_RASTER_SLOTS; ++si) {
        auto& S = R.slots[si];
        dbuf(S.clip_vert_buf, S.clip_vert_mem);
        dbuf(S.tri_setup_buf, S.tri_setup_mem);
        dbuf(S.tile_count_buf, S.tile_count_mem);
        dbuf(S.tile_bins_buf, S.tile_bins_mem);
        dbuf(S.active_tiles_buf, S.active_tiles_mem);
        dbuf(S.vis_buf, S.vis_mem);
        dbuf(S.ind_disp_buf, S.ind_disp_mem);
    }
    dbuf(R.gs_vert_buf, R.gs_vert_mem);
    R.gs_vert_bda = 0;
    dbuf(R.tess_patch_buf, R.tess_patch_mem);
    dbuf(R.mesh_task_buf, R.mesh_task_mem);
    R.mesh_task_bda = 0;
    dbuf(R.blit_scratch_buf, R.blit_scratch_mem);
    R.blit_scratch_sz = 0;
    dbuf(R.dummy_buf, R.dummy_mem); R.dummy_buf_bda = 0;
    dbuf(R.vs_ubo_buf, R.vs_ubo_mem); R.vs_ubo_ptr = nullptr; R.vs_ubo_bda = 0;
    dbuf(R.gs_ubo_buf, R.gs_ubo_mem); R.gs_ubo_ptr = nullptr;
    dbuf(R.tess_ubo_buf, R.tess_ubo_mem); R.tess_ubo_ptr = nullptr;
    dbuf(R.fs_ubo_buf, R.fs_ubo_mem); R.fs_ubo_ptr = nullptr;
    dbuf(R.clr_ubo_buf, R.clr_ubo_mem); R.clr_ubo_ptr = nullptr;
    dbuf(R.batch_push_buf, R.batch_push_mem); R.batch_push_ptr = nullptr; R.batch_push_bda = 0;
    dbuf(R.batch_dyn_off_buf, R.batch_dyn_off_mem); R.batch_dyn_off_ptr = nullptr; R.batch_dyn_off_bda = 0;
    dbuf(R.xfb_state_buf, R.xfb_state_mem);
    dbuf(R.xfb_meta_buf, R.xfb_meta_mem); R.xfb_meta_ptr = nullptr;
    if (R.desc_pool) { dev->fn.DestroyDescriptorPool(dev->real_dev, R.desc_pool, nullptr); R.desc_pool = VK_NULL_HANDLE; }
    auto dpl = [&](VkPipelineLayout& pl) { if (pl) { dev->fn.DestroyPipelineLayout(dev->real_dev, pl, nullptr); pl = VK_NULL_HANDLE; } };
    auto ddsl = [&](VkDescriptorSetLayout& dl) { if (dl) { dev->fn.DestroyDescriptorSetLayout(dev->real_dev, dl, nullptr); dl = VK_NULL_HANDLE; } };
    dpl(R.clear_pl); dpl(R.bin_pl); dpl(R.fine_pl); dpl(R.ind_prep_pl); dpl(R.depth_only_pl);
    dpl(R.blit_pl); dpl(R.hiz_update_pl); dpl(R.xfb_pl); dpl(R.null_fs_occ_pl);
    ddsl(R.clear_dsl); ddsl(R.bin_dsl); ddsl(R.fine_dsl); ddsl(R.ind_prep_dsl); ddsl(R.depth_only_dsl);
    ddsl(R.blit_dsl); ddsl(R.hiz_update_dsl); ddsl(R.xfb_dsl);
    ddsl(R.vs_int_dsl); ddsl(R.gs_int_dsl); ddsl(R.fs_int_dsl);
    for (auto& rb : R.retired_bufs) {
        if (rb.first)  dev->fn.DestroyBuffer(dev->real_dev, rb.first, nullptr);
        if (rb.second) dev->fn.FreeMemory(dev->real_dev, rb.second, nullptr);
    }
    R.retired_bufs.clear();
}

bool sm_ensure_layered_stack_buf(SmDevice* dev, uint32_t slot_r, VkDeviceSize need_sz) {
    constexpr VkDeviceSize kMaxStackBuf = 8ULL * 1024ULL * 1024ULL;
    if (!dev || slot_r >= SM_MAX_MRT || need_sz == 0 || need_sz > kMaxStackBuf) return false;
    auto& R = dev->rast;
    if (R.layered_stack_buf[slot_r] != VK_NULL_HANDLE) return need_sz <= R.layered_stack_cap[slot_r];
    std::lock_guard<std::mutex> lk(dev->mtx);
    if (R.layered_stack_buf[slot_r] != VK_NULL_HANDLE) return need_sz <= R.layered_stack_cap[slot_r];
    // Fixed immutable 8 MiB per-MRT scratch buffer so cached descriptor sets referencing it never dangle.
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!create_buf(dev, kMaxStackBuf, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    R.layered_stack_buf[slot_r], R.layered_stack_mem[slot_r], nullptr, 0, &R.layered_stack_bda[slot_r])) {
        R.layered_stack_buf[slot_r] = VK_NULL_HANDLE;
        R.layered_stack_mem[slot_r] = VK_NULL_HANDLE;
        R.layered_stack_bda[slot_r] = 0;
        R.layered_stack_cap[slot_r] = 0;
        return false;
    }
    R.layered_stack_cap[slot_r] = kMaxStackBuf;
    return true;
}
