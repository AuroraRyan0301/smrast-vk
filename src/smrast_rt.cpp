// SMRast-RT: Pure-Compute Software Ray Tracing for Any Datacenter GPU
// Implements VK_KHR_deferred_host_operations, VK_KHR_acceleration_structure,
// VK_KHR_ray_query, VK_KHR_ray_tracing_pipeline, VK_KHR_ray_tracing_maintenance1,
// VK_KHR_ray_tracing_position_fetch, VK_EXT_opacity_micromap, and
// VK_NV_ray_tracing_invocation_reorder / VK_EXT_ray_tracing_invocation_reorder
// purely on VK_QUEUE_COMPUTE_BIT.
// BVH build pipeline adapted from Mesa MIT (src/vulkan/runtime/bvh/) + Aila-Laine / tinybvh dual-child layout.

#include "smrast_internal.h"
#include "smrast_icd_internal.h"
#include "smrast_rt.h"
#include "smrast/rt/rt_internal.h"
#include <spirv_cross_c.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include "smrast/spirv/glsl_rewriter.h"
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

bool sm_rt_enabled() {
    return !sm_config().no_rt;
}

static std::string sm_rt_resolve_shader_dir() {
    if (!sm_config().shader_dir.empty()) return sm_config().shader_dir;
    Dl_info dl{};
    if (dladdr((void*)&sm_rt_enabled, &dl) && dl.dli_fname) {
        std::string p(dl.dli_fname);
        auto slash = p.find_last_of('/');
        if (slash != std::string::npos) return p.substr(0, slash);
    }
    return "./build";
}

static std::vector<uint32_t> sm_rt_read_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return {};
    f.seekg(0);
    std::vector<uint32_t> out((size_t)sz / 4);
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

static uint32_t sm_next_pow2(uint32_t v) {
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16;
    return v + 1u;
}

static bool sm_rt_alloc_buf(SmDevice* dev, VkDeviceSize sz, VkBufferUsageFlags usage, bool host_vis,
                            VkBuffer& out_buf, VkDeviceMemory& out_mem, void** out_ptr, uint64_t* out_bda) {
    if (dev->has_bda && dev->fn.GetBufferDeviceAddress) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE};
    if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &out_buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr{};
    dev->fn.GetBufferMemoryRequirements(dev->real_dev, out_buf, &mr);
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                  VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryPropertyFlags req = host_vis
        ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryPropertyFlags pref = host_vis
        ? (VkMemoryPropertyFlags)(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | req)
        : (VkMemoryPropertyFlags)VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    uint32_t mt = sm_find_mem_type_prefer(dev->pd, mr.memoryTypeBits, pref, req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                             (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ? (void*)&afi : nullptr, mr.size, mt};
    if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &out_mem) != VK_SUCCESS) {
        if (host_vis) {
            mai.memoryTypeIndex = sm_find_mem_type(dev->pd, mr.memoryTypeBits, req);
            if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &out_mem) != VK_SUCCESS) {
                dev->fn.DestroyBuffer(dev->real_dev, out_buf, nullptr);
                out_buf = VK_NULL_HANDLE;
                return false;
            }
        } else {
            dev->fn.DestroyBuffer(dev->real_dev, out_buf, nullptr);
            out_buf = VK_NULL_HANDLE;
            return false;
        }
    }
    dev->fn.BindBufferMemory(dev->real_dev, out_buf, out_mem, 0);
    if (out_ptr && host_vis) {
        void* p = nullptr;
        if (dev->fn.MapMemory(dev->real_dev, out_mem, 0, sz, 0, &p) == VK_SUCCESS) *out_ptr = p;
    }
    if (out_bda && (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) && dev->fn.GetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, out_buf};
        *out_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
    }
    return true;
}

void sm_rt_init_slab(SmDevice* dev) {
    if (!dev || dev->rt.as_handle_slab) return;
    std::lock_guard<std::mutex> lk(dev->rt.rt_mtx);
    if (dev->rt.as_handle_slab) return;
    VkDeviceSize sz = (VkDeviceSize)SmRtEngine::MAX_AS_HANDLES * 256ull;
    void* ptr = nullptr;
    if (sm_rt_alloc_buf(dev, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        true, dev->rt.as_handle_slab, dev->rt.as_handle_mem, &ptr, nullptr) && ptr) {
        dev->rt.as_handle_ptr = reinterpret_cast<uint64_t*>(ptr);
        dev->rt.as_handle_ptr[0] = 0ull;
        dev->rt.as_handle_ptr[1] = 0ull;
    }
}

static bool sm_rt_ensure_params_ring_locked(SmDevice* dev) {
    if (dev->rt.rt_params_dsl) return true;
    VkDescriptorSetLayoutBinding b{0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b};
    if (dev->fn.CreateDescriptorSetLayout(dev->real_dev, &dslci, nullptr, &dev->rt.rt_params_dsl) != VK_SUCCESS) return false;

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1u};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1u, 1u, &ps};
    if (dev->fn.CreateDescriptorPool(dev->real_dev, &dpci, nullptr, &dev->rt.rt_params_pool) != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dev->rt.rt_params_pool, 1u, &dev->rt.rt_params_dsl};
    if (dev->fn.AllocateDescriptorSets(dev->real_dev, &dsai, &dev->rt.rt_params_ds) != VK_SUCCESS) return false;

    void* pptr = nullptr;
    VkDeviceSize psz = (VkDeviceSize)SmRtEngine::MAX_RT_DISPATCH_SLOTS * sizeof(SmRtDispatchParams);
    if (!sm_rt_alloc_buf(dev, psz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         true, dev->rt.rt_params_buf, dev->rt.rt_params_mem, &pptr, &dev->rt.rt_params_bda)) return false;
    dev->rt.rt_params_ptr = reinterpret_cast<uint8_t*>(pptr);
    if (dev->rt.rt_params_ptr) memset(dev->rt.rt_params_ptr, 0, (size_t)psz);

    VkDeviceSize dsz = (VkDeviceSize)SmRtEngine::MAX_RT_DISPATCH_SLOTS * 16ull;
    if (!sm_rt_alloc_buf(dev, dsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         false, dev->rt.rt_ind_disp_buf, dev->rt.rt_ind_disp_mem, nullptr, &dev->rt.rt_ind_disp_bda)) return false;

    VkDescriptorBufferInfo dbi{dev->rt.rt_params_buf, 0, sizeof(SmRtDispatchParams)};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rt.rt_params_ds, 0, 0, 1,
                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, nullptr, &dbi, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &wds, 0, nullptr);
    return true;
}

bool sm_rt_ensure_pipelines(SmDevice* dev) {
    if (!dev) return false;
    std::lock_guard<std::mutex> lk(dev->rt.rt_mtx);
    if (dev->rt.initialized) return dev->rt.ready;
    dev->rt.initialized = true;
    std::string dir = sm_rt_resolve_shader_dir();

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    if (dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &dev->rt.pl) != VK_SUCCESS) return false;

    auto mk = [&](const char* fname, VkPipeline* out_pipe) -> bool {
        auto spv = sm_rt_read_spv(dir + "/" + fname);
        if (spv.empty()) {
            fprintf(stderr, "[SMRast-RT] Missing shader: %s/%s\n", dir.c_str(), fname);
            return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
        VkShaderModule mod = VK_NULL_HANDLE;
        if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &mod) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr},
            dev->rt.pl, VK_NULL_HANDLE, -1};
        VkResult r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, out_pipe);
        dev->fn.DestroyShaderModule(dev->real_dev, mod, nullptr);
        return r == VK_SUCCESS;
    };

    bool ok = mk("smrast_rt_leaf.comp.spv",   &dev->rt.leaf_pipe) &&
              mk("smrast_rt_morton.comp.spv", &dev->rt.morton_pipe) &&
              mk("smrast_rt_sort.comp.spv",   &dev->rt.sort_pipe) &&
              mk("smrast_rt_lbvh.comp.spv",   &dev->rt.lbvh_pipe);
    // Optional Wave A3 shaders (non-fatal if missing during partial builds, but present in full builds)
    mk("smrast_rt_omm.comp.spv", &dev->rt.omm_pipe);
    mk("smrast_rt_ind.comp.spv", &dev->rt.ind_pipe);
    sm_rt_ensure_params_ring_locked(dev);
    dev->rt.ready = ok;
    if (!ok) fprintf(stderr, "[SMRast-RT] Failed to initialize BVH build compute pipelines!\n");
    return ok;
}

void sm_rt_destroy(SmDevice* dev) {
    if (!dev) return;
    std::lock_guard<std::mutex> lk(dev->rt.rt_mtx);
    auto dp = [&](VkPipeline& p) { if (p) { dev->fn.DestroyPipeline(dev->real_dev, p, nullptr); p = VK_NULL_HANDLE; } };
    dp(dev->rt.leaf_pipe);
    dp(dev->rt.morton_pipe);
    dp(dev->rt.sort_pipe);
    dp(dev->rt.lbvh_pipe);
    dp(dev->rt.omm_pipe);
    dp(dev->rt.ind_pipe);
    if (dev->rt.pl) { dev->fn.DestroyPipelineLayout(dev->real_dev, dev->rt.pl, nullptr); dev->rt.pl = VK_NULL_HANDLE; }
    if (dev->rt.rt_params_pool) { dev->fn.DestroyDescriptorPool(dev->real_dev, dev->rt.rt_params_pool, nullptr); dev->rt.rt_params_pool = VK_NULL_HANDLE; }
    if (dev->rt.rt_params_dsl)  { dev->fn.DestroyDescriptorSetLayout(dev->real_dev, dev->rt.rt_params_dsl, nullptr); dev->rt.rt_params_dsl = VK_NULL_HANDLE; }
    if (dev->rt.rt_params_buf)  { dev->fn.DestroyBuffer(dev->real_dev, dev->rt.rt_params_buf, nullptr); dev->rt.rt_params_buf = VK_NULL_HANDLE; }
    if (dev->rt.rt_params_mem)  { dev->fn.FreeMemory(dev->real_dev, dev->rt.rt_params_mem, nullptr); dev->rt.rt_params_mem = VK_NULL_HANDLE; }
    if (dev->rt.rt_ind_disp_buf){ dev->fn.DestroyBuffer(dev->real_dev, dev->rt.rt_ind_disp_buf, nullptr); dev->rt.rt_ind_disp_buf = VK_NULL_HANDLE; }
    if (dev->rt.rt_ind_disp_mem){ dev->fn.FreeMemory(dev->real_dev, dev->rt.rt_ind_disp_mem, nullptr); dev->rt.rt_ind_disp_mem = VK_NULL_HANDLE; }
    if (dev->rt.as_handle_slab) { dev->fn.DestroyBuffer(dev->real_dev, dev->rt.as_handle_slab, nullptr); dev->rt.as_handle_slab = VK_NULL_HANDLE; }
    if (dev->rt.as_handle_mem)  { dev->fn.FreeMemory(dev->real_dev, dev->rt.as_handle_mem, nullptr); dev->rt.as_handle_mem = VK_NULL_HANDLE; }
    dev->rt.as_handle_ptr = nullptr;
    for (auto& kv : dev->rt.retired_overflow_bufs) {
        if (kv.first)  dev->fn.DestroyBuffer(dev->real_dev, kv.first, nullptr);
        if (kv.second) dev->fn.FreeMemory(dev->real_dev, kv.second, nullptr);
    }
    dev->rt.retired_overflow_bufs.clear();
    dev->rt.rt_params_ptr = nullptr;
    dev->rt.initialized = false;
    dev->rt.ready = false;
}

VkDescriptorBufferInfo sm_rt_get_as_desc_buf(SmDevice* dev, VkAccelerationStructureKHR as_h) {
    sm_rt_init_slab(dev);
    if (!dev || !dev->rt.as_handle_slab) return {dev ? dev->rast.dummy_buf : VK_NULL_HANDLE, 0, 16};
    auto* as = reinterpret_cast<SmAccelerationStructure*>(as_h);
    uint32_t slot = (as && as->handle_slot < SmRtEngine::MAX_AS_HANDLES) ? as->handle_slot : 0u;
    return {dev->rt.as_handle_slab, (VkDeviceSize)slot * 256ull, 16ull};
}

// ----------------------------------------------------------------------------
// VK_KHR_deferred_host_operations
// ----------------------------------------------------------------------------
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDeferredOperationKHR(VkDevice, const VkAllocationCallbacks*, VkDeferredOperationKHR* out) {
    if (!out) return VK_ERROR_OUT_OF_HOST_MEMORY;
    *out = reinterpret_cast<VkDeferredOperationKHR>(new SmDeferredOperation());
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyDeferredOperationKHR(VkDevice, VkDeferredOperationKHR op, const VkAllocationCallbacks*) {
    delete reinterpret_cast<SmDeferredOperation*>(op);
}
VKAPI_ATTR uint32_t VKAPI_CALL sm_GetDeferredOperationMaxConcurrencyKHR(VkDevice, VkDeferredOperationKHR) { return 1u; }
VKAPI_ATTR VkResult VKAPI_CALL sm_GetDeferredOperationResultKHR(VkDevice, VkDeferredOperationKHR op) {
    return op ? reinterpret_cast<SmDeferredOperation*>(op)->status : VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_DeferredOperationJoinKHR(VkDevice, VkDeferredOperationKHR) { return VK_SUCCESS; }

// ----------------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------------
void sm_rt_barrier(SmCommandBuffer* scb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

static uint32_t sm_rt_map_vtx_fmt(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R32G32B32_SFLOAT:    return 0u;
        case VK_FORMAT_R32G32_SFLOAT:       return 1u;
        case VK_FORMAT_R16G16B16A16_SFLOAT: return 2u;
        case VK_FORMAT_R16G16B16A16_SNORM:  return 3u;
        default:                            return 0u;
    }
}

static uint32_t sm_rt_map_idx_type(VkIndexType it) {
    if (it == VK_INDEX_TYPE_UINT16) return 1u;
    if (it == VK_INDEX_TYPE_UINT32) return 2u;
    return 0u;
}

// ----------------------------------------------------------------------------
// VK_KHR_acceleration_structure (+ OMM attachment & Maintenance1 queries)
// ----------------------------------------------------------------------------
static uint32_t sm_rt_sum_prims(const VkAccelerationStructureBuildGeometryInfoKHR* pBuildInfo, const uint32_t* pCounts) {
    if (!pBuildInfo || !pCounts) return 0u;
    uint32_t tot = 0u;
    for (uint32_t i = 0; i < pBuildInfo->geometryCount; ++i) tot += pCounts[i];
    return tot;
}

VKAPI_ATTR void VKAPI_CALL sm_GetAccelerationStructureBuildSizesKHR(
        VkDevice, VkAccelerationStructureBuildTypeKHR,
        const VkAccelerationStructureBuildGeometryInfoKHR* pBuildInfo,
        const uint32_t* pMaxPrimitiveCounts,
        VkAccelerationStructureBuildSizesInfoKHR* pSizeInfo) {
    if (!pSizeInfo) return;
    bool is_tlas = (pBuildInfo && pBuildInfo->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
    uint32_t n = std::max(1u, sm_rt_sum_prims(pBuildInfo, pMaxPrimitiveCounts));
    uint32_t n_pow2 = sm_next_pow2(n);
    VkDeviceSize nodes_sz  = (VkDeviceSize)n * 64ull;
    VkDeviceSize leaves_sz = (VkDeviceSize)n * (is_tlas ? 128ull : 64ull);
    VkDeviceSize as_sz     = (64ull + nodes_sz + leaves_sz + 255ull) & ~255ull;
    VkDeviceSize aabb_sz   = ((VkDeviceSize)n * 32ull + 255ull) & ~255ull;
    VkDeviceSize kids_sz   = ((VkDeviceSize)n_pow2 * 8ull + 255ull) & ~255ull;
    VkDeviceSize lbvh_sz   = ((VkDeviceSize)n * 40ull + 255ull) & ~255ull;
    VkDeviceSize scratch   = aabb_sz + kids_sz + lbvh_sz + 1024ull;
    pSizeInfo->accelerationStructureSize = as_sz;
    pSizeInfo->buildScratchSize          = scratch;
    pSizeInfo->updateScratchSize         = scratch;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateAccelerationStructureKHR(
        VkDevice d, const VkAccelerationStructureCreateInfoKHR* ci,
        const VkAllocationCallbacks*, VkAccelerationStructureKHR* out) {
    if (!ci || !out) return VK_ERROR_INITIALIZATION_FAILED;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = reinterpret_cast<SmBuffer*>(ci->buffer);
    if (!sb || !sb->real_buf) return VK_ERROR_INITIALIZATION_FAILED;
    sm_rt_init_slab(dev);

    VkDeviceAddress bda = sb->bda_addr;
    if (bda == 0 && dev->has_bda && dev->fn.GetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sb->real_buf};
        bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
        sb->bda_addr = bda;
    }
    auto* as = new SmAccelerationStructure();
    as->buf    = sb;
    as->offset = ci->offset;
    as->size   = ci->size;
    as->bda    = bda + ci->offset;
    as->type   = ci->type;

    {
        std::lock_guard<std::mutex> lk(dev->rt.rt_mtx);
        uint32_t slot = 0u;
        if (!dev->rt.as_handle_free.empty()) {
            slot = dev->rt.as_handle_free.back();
            dev->rt.as_handle_free.pop_back();
        } else if (dev->rt.as_handle_next < SmRtEngine::MAX_AS_HANDLES) {
            slot = dev->rt.as_handle_next++;
        } else {
            static std::atomic<uint32_t> s_as_err{0};
            if (s_as_err.fetch_add(1, std::memory_order_relaxed) < 8u) {
                fprintf(stderr, "[SMRast-RT] ERROR: acceleration structure handle table exhausted (MAX_AS_HANDLES=%u)\n",
                        SmRtEngine::MAX_AS_HANDLES);
            }
            delete as;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        as->handle_slot = slot;
        if (slot > 0u && dev->rt.as_handle_ptr) {
            dev->rt.as_handle_ptr[slot * 32u + 0u] = as->bda;
            dev->rt.as_handle_ptr[slot * 32u + 1u] = 0ull;
        }
    }
    *out = reinterpret_cast<VkAccelerationStructureKHR>(as);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL sm_DestroyAccelerationStructureKHR(
        VkDevice d, VkAccelerationStructureKHR as_h, const VkAllocationCallbacks*) {
    if (!as_h) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* as = reinterpret_cast<SmAccelerationStructure*>(as_h);
    if (dev && as->handle_slot > 0u && as->handle_slot < SmRtEngine::MAX_AS_HANDLES) {
        std::lock_guard<std::mutex> lk(dev->rt.rt_mtx);
        if (dev->rt.as_handle_ptr) dev->rt.as_handle_ptr[as->handle_slot * 32u] = 0ull;
        dev->rt.as_handle_free.push_back(as->handle_slot);
    }
    if (dev && (as->overflow_buf || as->overflow_mem)) {
        std::lock_guard<std::mutex> lk(dev->rt.rt_mtx);
        dev->rt.retired_overflow_bufs.push_back({as->overflow_buf, as->overflow_mem});
    }
    delete as;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL sm_GetAccelerationStructureDeviceAddressKHR(
        VkDevice, const VkAccelerationStructureDeviceAddressInfoKHR* pInfo) {
    if (!pInfo || !pInfo->accelerationStructure) return 0ull;
    return reinterpret_cast<SmAccelerationStructure*>(pInfo->accelerationStructure)->bda;
}

static bool sm_rt_ensure_as_overflow(SmDevice* dev, SmAccelerationStructure* as, VkDeviceSize need_sz) {
    if (!dev || !as || need_sz == 0) return false;
    need_sz = (need_sz + 4095ull) & ~4095ull;
    if (as->overflow_buf && as->overflow_bda && as->overflow_cap >= need_sz) return true;
    VkBuffer nb = VK_NULL_HANDLE;
    VkDeviceMemory nm = VK_NULL_HANDLE;
    uint64_t nbda = 0ull;
    VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (!sm_rt_alloc_buf(dev, need_sz, u, false, nb, nm, nullptr, &nbda) || !nb || !nbda) {
        // Fallback to host-visible system RAM if VRAM is tight
        if (!sm_rt_alloc_buf(dev, need_sz, u, true, nb, nm, nullptr, &nbda) || !nb || !nbda) return false;
    }
    if (as->overflow_buf || as->overflow_mem) {
        std::lock_guard<std::mutex> lk(dev->rt.rt_mtx);
        dev->rt.retired_overflow_bufs.push_back({as->overflow_buf, as->overflow_mem});
    }
    as->overflow_buf = nb;
    as->overflow_mem = nm;
    as->overflow_cap = need_sz;
    as->overflow_bda = nbda;
    return true;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdBuildAccelerationStructuresKHR(
        VkCommandBuffer cb, uint32_t infoCount,
        const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
        const VkAccelerationStructureBuildRangeInfoKHR* const* ppBuildRangeInfos) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    auto* dev = scb->dev;
    if (!pInfos || !ppBuildRangeInfos || infoCount == 0u) return;
    if (!sm_rt_ensure_pipelines(dev)) return;

    static std::atomic<uint64_t> s_build_calls{0};
    static std::atomic<uint64_t> s_blas_builds{0};
    static std::atomic<uint64_t> s_tlas_builds{0};
    static std::atomic<uint64_t> s_total_leaves_built{0};
    static const bool kRtDbg = (sm_config().rt_dbg);
    uint64_t call_id = s_build_calls.fetch_add(1, std::memory_order_relaxed);
    SmXrayGpuScope _xg_bas(scb, 3, "BuildAS(n=%u id=%llu)", infoCount, (unsigned long long)call_id);
    for (uint32_t bi = 0; bi < infoCount; ++bi) {
        const auto& info = pInfos[bi];
        const auto* ranges = ppBuildRangeInfos[bi];
        auto* dst_as = reinterpret_cast<SmAccelerationStructure*>(info.dstAccelerationStructure);
        if (!dst_as || !dst_as->buf || dst_as->bda == 0ull) continue;

        bool is_tlas = (info.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
        uint32_t total_leaves = 0u;
        for (uint32_t g = 0; g < info.geometryCount; ++g) total_leaves += ranges[g].primitiveCount;
        dst_as->last_leaf_count = total_leaves;
        if (is_tlas) s_tlas_builds.fetch_add(1, std::memory_order_relaxed);
        else         s_blas_builds.fetch_add(1, std::memory_order_relaxed);
        s_total_leaves_built.fetch_add(total_leaves, std::memory_order_relaxed);
        if (kRtDbg && (call_id < 20 || (call_id % 200) == 0) && bi == 0) {
            fprintf(stderr, "[SMRast-RT] CmdBuildAS #%llu (infos=%u) %s geoms=%u leaves=%u mode=%d dst_bda=%llx | tot(BLAS=%llu TLAS=%llu leaves=%llu)\n",
                    (unsigned long long)call_id, infoCount, is_tlas ? "TLAS" : "BLAS",
                    info.geometryCount, total_leaves, (int)info.mode, (unsigned long long)dst_as->bda,
                    (unsigned long long)s_blas_builds.load(), (unsigned long long)s_tlas_builds.load(),
                    (unsigned long long)s_total_leaves_built.load());
        }
        uint32_t n_alloc = std::max(1u, total_leaves);
        uint32_t n_pow2  = sm_next_pow2(n_alloc);

        uint32_t nodes_off  = 64u;
        uint32_t leaves_off = nodes_off + n_alloc * 64u;
        VkDeviceSize need_as_sz = (64ull + (VkDeviceSize)n_alloc * 64ull +
                                   (VkDeviceSize)n_alloc * (is_tlas ? 128ull : 64ull) + 255ull) & ~255ull;
        VkBuffer hdr_buf = dst_as->buf->real_buf;
        VkDeviceSize hdr_off = dst_as->offset;
        uint64_t hdr_bda = dst_as->bda;
        bool use_overflow = (need_as_sz > dst_as->size || dst_as->size < 64ull);
        if (use_overflow) {
            if (!sm_rt_ensure_as_overflow(dev, dst_as, need_as_sz)) {
                static std::atomic<uint32_t> s_ovf_err{0};
                if (s_ovf_err.fetch_add(1, std::memory_order_relaxed) < 8u)
                    fprintf(stderr, "[SMRast-RT] ERROR: failed allocating overflow AS backing (%llu B > dst size %llu B)\n",
                            (unsigned long long)need_as_sz, (unsigned long long)dst_as->size);
                continue;
            }
            hdr_buf = dst_as->overflow_buf;
            hdr_off = 0ull;
            hdr_bda = dst_as->overflow_bda;
            if (dst_as->size >= 16ull) {
                uint32_t redir[4] = {
                    0x534D5252u, // 'SMRR' redirect magic
                    is_tlas ? 1u : 0u,
                    (uint32_t)(dst_as->overflow_bda & 0xFFFFFFFFull),
                    (uint32_t)(dst_as->overflow_bda >> 32ull)
                };
                dev->fn.CmdUpdateBuffer(scb->real_cb, dst_as->buf->real_buf, dst_as->offset, sizeof(redir), redir);
            }
        }
        uint64_t nodes_bda  = hdr_bda + nodes_off;
        uint64_t leaves_bda = hdr_bda + leaves_off;

        uint64_t scratch_base = info.scratchData.deviceAddress;
        uint64_t aabb_bda     = (scratch_base + 255ull) & ~255ull;
        uint64_t kids_bda     = (aabb_bda + (uint64_t)n_alloc * 32ull + 255ull) & ~255ull;
        uint64_t lbvh_scr_bda = (kids_bda + (uint64_t)n_pow2 * 8ull + 255ull) & ~255ull;

        SmAsHeader init_hdr{};
        init_hdr.magic             = 0x534D5254u;
        init_hdr.as_type           = is_tlas ? 1u : 0u;
        init_hdr.leaf_count        = total_leaves;
        init_hdr.node_count        = (total_leaves > 1u) ? (total_leaves - 1u) : total_leaves;
        init_hdr.nodes_offset      = nodes_off;
        init_hdr.leaves_offset     = leaves_off;
        init_hdr.root_node_idx     = (total_leaves > 0u) ? 0u : 0xFFFFFFFFu;
        init_hdr.build_flags       = info.flags;
        init_hdr.scene_min_u[0]    = 0xFFFFFFFFu;
        init_hdr.scene_min_u[1]    = 0xFFFFFFFFu;
        init_hdr.scene_min_u[2]    = 0xFFFFFFFFu;
        init_hdr.active_leaf_count = 0u;
        init_hdr.scene_max_u[0]    = 0u;
        init_hdr.scene_max_u[1]    = 0u;
        init_hdr.scene_max_u[2]    = 0u;
        init_hdr.pad0              = 0u;
        dev->fn.CmdUpdateBuffer(scb->real_cb, hdr_buf, hdr_off, sizeof(SmAsHeader), &init_hdr);
        sm_rt_barrier(scb);

        if (total_leaves == 0u) continue;

        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.leaf_pipe);
        uint32_t leaf_cursor = 0u;
        for (uint32_t g = 0; g < info.geometryCount; ++g) {
            const VkAccelerationStructureGeometryKHR& geom =
                info.pGeometries ? info.pGeometries[g] : *info.ppGeometries[g];
            const auto& rng = ranges[g];
            if (rng.primitiveCount == 0u) continue;

            struct {
                uint64_t dst_header_bda, dst_leaves_bda, dst_aabb_bda;
                uint64_t data_bda, index_bda, transform_bda;
                uint32_t first_leaf, prim_count, geom_id_and_flags, geom_type;
                uint32_t vertex_format, index_type, vertex_stride, first_vertex;
                uint64_t omm_bda, omm_idx_bda;
                uint32_t omm_idx_type, omm_idx_stride, omm_base_tri, omm_pad;
            } lpc{};
            lpc.dst_header_bda    = hdr_bda;
            lpc.dst_leaves_bda    = leaves_bda;
            lpc.dst_aabb_bda      = aabb_bda;
            lpc.first_leaf        = leaf_cursor;
            lpc.prim_count        = rng.primitiveCount;
            lpc.geom_id_and_flags = (g & 0x0FFFFFFFu) |
                ((geom.flags & VK_GEOMETRY_OPAQUE_BIT_KHR) ? (1u << 28u) : 0u) |
                ((geom.flags & VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR) ? (1u << 29u) : 0u);

            if (geom.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
                const auto& td = geom.geometry.triangles;
                lpc.geom_type     = 0u;
                lpc.vertex_format = sm_rt_map_vtx_fmt(td.vertexFormat);
                lpc.index_type    = sm_rt_map_idx_type(td.indexType);
                lpc.vertex_stride = (uint32_t)td.vertexStride;
                lpc.first_vertex  = rng.firstVertex;
                if (lpc.index_type == 0u) {
                    lpc.data_bda  = td.vertexData.deviceAddress + rng.primitiveOffset;
                    lpc.index_bda = 0ull;
                } else {
                    lpc.data_bda  = td.vertexData.deviceAddress;
                    lpc.index_bda = td.indexData.deviceAddress + rng.primitiveOffset;
                }
                lpc.transform_bda = td.transformData.deviceAddress
                    ? (td.transformData.deviceAddress + rng.transformOffset) : 0ull;
                // Wave A3: Check pNext for VK_EXT_opacity_micromap attachment
                for (auto* p = reinterpret_cast<const VkBaseInStructure*>(td.pNext); p; p = p->pNext) {
                    if (p->sType == VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT) {
                        const auto* omm = reinterpret_cast<const VkAccelerationStructureTrianglesOpacityMicromapEXT*>(p);
                        auto* mm = reinterpret_cast<SmMicromap*>(omm->micromap);
                        if (mm && mm->bda != 0ull) {
                            lpc.omm_bda        = mm->bda;
                            lpc.omm_idx_type   = sm_rt_map_idx_type(omm->indexType);
                            lpc.omm_idx_bda    = omm->indexBuffer.deviceAddress;
                            lpc.omm_idx_stride = (uint32_t)omm->indexStride;
                            lpc.omm_base_tri   = omm->baseTriangle;
                        }
                        break;
                    }
                }
            } else if (geom.geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) {
                const auto& ad = geom.geometry.aabbs;
                lpc.geom_type     = 1u;
                lpc.data_bda      = ad.data.deviceAddress + rng.primitiveOffset;
                lpc.vertex_stride = (uint32_t)ad.stride;
            } else {
                const auto& id = geom.geometry.instances;
                lpc.geom_type     = id.arrayOfPointers ? 3u : 2u;
                lpc.data_bda      = id.data.deviceAddress + rng.primitiveOffset;
            }
            dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(lpc), &lpc);
            dev->fn.CmdDispatch(scb->real_cb, (rng.primitiveCount + 127u) / 128u, 1u, 1u);
            leaf_cursor += rng.primitiveCount;
        }
        sm_rt_barrier(scb);

        {
            struct { uint64_t header_bda, aabb_bda, key_id_bda; uint32_t total_leaves, padded_pow2; } mpc = {
                hdr_bda, aabb_bda, kids_bda, total_leaves, n_pow2
            };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.morton_pipe);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
            dev->fn.CmdDispatch(scb->real_cb, (n_pow2 + 127u) / 128u, 1u, 1u);
        }
        sm_rt_barrier(scb);

        if (n_pow2 > 1u) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.sort_pipe);
            struct { uint64_t key_id_bda; uint32_t count_pow2, mode, k_val, j_val; } spc{};
            spc.key_id_bda = kids_bda;
            spc.count_pow2 = n_pow2;
            spc.mode       = 0u;
            uint32_t tiles512 = std::max(1u, (n_pow2 + 511u) / 512u);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            dev->fn.CmdDispatch(scb->real_cb, tiles512, 1u, 1u);
            sm_rt_barrier(scb);

            uint32_t half_groups = std::max(1u, ((n_pow2 / 2u) + 255u) / 256u);
            for (uint32_t k = 1024u; k <= n_pow2; k <<= 1u) {
                for (uint32_t j = k >> 1u; j >= 512u; j >>= 1u) {
                    spc.mode = 1u; spc.k_val = k; spc.j_val = j;
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
                    dev->fn.CmdDispatch(scb->real_cb, half_groups, 1u, 1u);
                    sm_rt_barrier(scb);
                }
                spc.mode = 2u; spc.k_val = k; spc.j_val = 256u;
                dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
                dev->fn.CmdDispatch(scb->real_cb, tiles512, 1u, 1u);
                sm_rt_barrier(scb);
            }
        }

        {
            struct {
                uint64_t header_bda, nodes_bda, aabb_bda, key_id_bda, scratch_bda;
                uint32_t total_leaves, mode;
            } bpc = { hdr_bda, nodes_bda, aabb_bda, kids_bda, lbvh_scr_bda, total_leaves, 0u };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.lbvh_pipe);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
            dev->fn.CmdDispatch(scb->real_cb, (n_alloc + 127u) / 128u, 1u, 1u);
            sm_rt_barrier(scb);

            bpc.mode = 1u;
            dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
            dev->fn.CmdDispatch(scb->real_cb, (n_alloc + 127u) / 128u, 1u, 1u);
            sm_rt_barrier(scb);
        }
    }
    scb->comp_state_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdBuildAccelerationStructuresIndirectKHR(
        VkCommandBuffer cb, uint32_t infoCount,
        const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
        const VkDeviceAddress*, const uint32_t*,
        const uint32_t* const* ppMaxPrimitiveCounts) {
    if (!pInfos || !ppMaxPrimitiveCounts || infoCount == 0u) return;
    std::vector<std::vector<VkAccelerationStructureBuildRangeInfoKHR>> ranges(infoCount);
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ptrs(infoCount);
    for (uint32_t i = 0; i < infoCount; ++i) {
        ranges[i].resize(pInfos[i].geometryCount);
        for (uint32_t g = 0; g < pInfos[i].geometryCount; ++g) {
            ranges[i][g] = {ppMaxPrimitiveCounts[i][g], 0u, 0u, 0u};
        }
        ptrs[i] = ranges[i].data();
    }
    sm_CmdBuildAccelerationStructuresKHR(cb, infoCount, pInfos, ptrs.data());
}

VKAPI_ATTR void VKAPI_CALL sm_CmdCopyAccelerationStructureKHR(
        VkCommandBuffer cb, const VkCopyAccelerationStructureInfoKHR* pInfo) {
    if (!pInfo) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    auto* src = reinterpret_cast<SmAccelerationStructure*>(pInfo->src);
    auto* dst = reinterpret_cast<SmAccelerationStructure*>(pInfo->dst);
    if (!src || !dst || !src->buf || !dst->buf) return;
    dst->last_leaf_count = src->last_leaf_count;
    if (src->overflow_buf && src->overflow_cap > 0) {
        if (sm_rt_ensure_as_overflow(scb->dev, dst, src->overflow_cap)) {
            VkBufferCopy bc{0, 0, src->overflow_cap};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, src->overflow_buf, dst->overflow_buf, 1, &bc);
            if (dst->size >= 16ull) {
                uint32_t redir[4] = {
                    0x534D5252u,
                    (dst->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) ? 1u : 0u,
                    (uint32_t)(dst->overflow_bda & 0xFFFFFFFFull),
                    (uint32_t)(dst->overflow_bda >> 32ull)
                };
                scb->dev->fn.CmdUpdateBuffer(scb->real_cb, dst->buf->real_buf, dst->offset, sizeof(redir), redir);
            }
        }
    } else {
        VkDeviceSize sz = std::min(src->size, dst->size);
        if (sz == 0) return;
        VkBufferCopy bc{src->offset, dst->offset, sz};
        scb->dev->fn.CmdCopyBuffer(scb->real_cb, src->buf->real_buf, dst->buf->real_buf, 1, &bc);
    }
    sm_rt_barrier(scb);
}

VKAPI_ATTR void VKAPI_CALL sm_CmdWriteAccelerationStructuresPropertiesKHR(
        VkCommandBuffer cb, uint32_t count, const VkAccelerationStructureKHR* pAS,
        VkQueryType queryType, VkQueryPool queryPool, uint32_t firstQuery) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    auto* sqp = queryPool ? reinterpret_cast<SmQueryPool*>(queryPool) : nullptr;
    if (!scb || !sqp || !sqp->occ_buf || !pAS || count == 0u) return;
    for (uint32_t i = 0; i < count; ++i) {
        auto* as = reinterpret_cast<SmAccelerationStructure*>(pAS[i]);
        uint64_t val = 0ull;
        if (as) {
            if (queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR ||
                queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR) {
                val = (uint64_t)as->size;
            } else if (queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR) {
                val = (uint64_t)as->size + 64ull;
            } else if (queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR) {
                val = (as->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) ? (uint64_t)as->last_leaf_count : 0ull;
            }
        }
        uint32_t qidx = firstQuery + i;
        if (qidx < sqp->query_count) {
            scb->dev->fn.CmdUpdateBuffer(scb->real_cb, sqp->occ_buf, (VkDeviceSize)qidx * sqp->query_stride_u32 * 4ull, 8ull, &val);
        }
    }
    sm_rt_barrier(scb);
}

VKAPI_ATTR void VKAPI_CALL sm_GetDeviceAccelerationStructureCompatibilityKHR(
        VkDevice, const VkAccelerationStructureVersionInfoKHR*,
        VkAccelerationStructureCompatibilityKHR* pCompatibility) {
    if (pCompatibility) *pCompatibility = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR;
}

// ----------------------------------------------------------------------------
// VK_EXT_opacity_micromap (Build / Copy / Query — Device + Host)
// ----------------------------------------------------------------------------
static void sm_omm_calc_usage(const VkMicromapBuildInfoEXT* bi, uint32_t& out_tris, uint32_t& out_data_bytes) {
    out_tris = 0u;
    out_data_bytes = 0u;
    if (!bi) return;
    for (uint32_t i = 0; i < bi->usageCountsCount; ++i) {
        const VkMicromapUsageEXT& u = bi->pUsageCounts ? bi->pUsageCounts[i] : *bi->ppUsageCounts[i];
        out_tris += u.count;
        uint32_t subdiv = std::min(u.subdivisionLevel, 12u);
        uint32_t bpt = (u.format == VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT) ? 2u : 1u;
        uint64_t bits = (uint64_t)bpt << (2u * subdiv);
        uint64_t bytes_per_tri = std::max<uint64_t>(1ull, (bits + 7ull) >> 3u);
        out_data_bytes += (uint32_t)(bytes_per_tri * (uint64_t)u.count);
    }
    // Add modest slack for dataOffset padding between triangles
    out_data_bytes = (out_data_bytes + 255u) & ~255u;
    if (out_data_bytes < 256u) out_data_bytes = 256u;
}

VKAPI_ATTR void VKAPI_CALL sm_GetMicromapBuildSizesEXT(
        VkDevice, VkAccelerationStructureBuildTypeKHR,
        const VkMicromapBuildInfoEXT* pBuildInfo, VkMicromapBuildSizesInfoEXT* pSizeInfo) {
    if (!pSizeInfo) return;
    uint32_t ntris = 0u, dbytes = 0u;
    sm_omm_calc_usage(pBuildInfo, ntris, dbytes);
    uint64_t tris_sz = ((uint64_t)std::max(1u, ntris) * 8ull + 255ull) & ~255ull;
    uint64_t data_sz = ((uint64_t)dbytes * 2ull + 255ull) & ~255ull; // headroom for arbitrary dataOffset gaps
    pSizeInfo->micromapSize     = (64ull + tris_sz + data_sz + 255ull) & ~255ull;
    pSizeInfo->buildScratchSize = 256ull;
    pSizeInfo->discardable      = VK_FALSE;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateMicromapEXT(
        VkDevice d, const VkMicromapCreateInfoEXT* ci,
        const VkAllocationCallbacks*, VkMicromapEXT* out) {
    if (!ci || !out) return VK_ERROR_INITIALIZATION_FAILED;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = reinterpret_cast<SmBuffer*>(ci->buffer);
    if (!sb || !sb->real_buf) return VK_ERROR_INITIALIZATION_FAILED;
    VkDeviceAddress bda = sb->bda_addr;
    if (bda == 0 && dev->has_bda && dev->fn.GetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sb->real_buf};
        bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
        sb->bda_addr = bda;
    }
    auto* mm = new SmMicromap();
    mm->buf    = sb;
    mm->offset = ci->offset;
    mm->size   = ci->size;
    mm->bda    = bda + ci->offset;
    mm->type   = ci->type;
    mm->built_size = ci->size;
    *out = reinterpret_cast<VkMicromapEXT>(mm);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL sm_DestroyMicromapEXT(VkDevice, VkMicromapEXT mm, const VkAllocationCallbacks*) {
    delete reinterpret_cast<SmMicromap*>(mm);
}

VKAPI_ATTR void VKAPI_CALL sm_CmdBuildMicromapsEXT(
        VkCommandBuffer cb, uint32_t infoCount, const VkMicromapBuildInfoEXT* pInfos) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    auto* dev = scb->dev;
    if (!scb || !pInfos || infoCount == 0u) return;
    if (!sm_rt_ensure_pipelines(dev) || !dev->rt.omm_pipe) return;

    for (uint32_t i = 0; i < infoCount; ++i) {
        const auto& info = pInfos[i];
        auto* mm = reinterpret_cast<SmMicromap*>(info.dstMicromap);
        if (!mm || !mm->buf || mm->bda == 0ull) continue;
        uint32_t ntris = 0u, dbytes = 0u;
        sm_omm_calc_usage(&info, ntris, dbytes);
        uint64_t tris_off = 64ull;
        uint64_t tris_sz  = ((uint64_t)std::max(1u, ntris) * 8ull + 255ull) & ~255ull;
        uint64_t data_off = tris_off + tris_sz;
        uint64_t avail_data = (mm->size > data_off) ? (mm->size - data_off) : 0ull;
        uint32_t copy_bytes = (uint32_t)std::min<uint64_t>(avail_data, (uint64_t)dbytes * 2ull);
        copy_bytes &= ~3u;

        mm->total_tris = ntris;
        mm->total_data_bytes = copy_bytes;
        mm->built_size = data_off + copy_bytes;

        SmOmmHeader hdr{};
        hdr.magic            = 0x534D4F4Du;
        hdr.mm_type          = (uint32_t)mm->type;
        hdr.total_tris       = ntris;
        hdr.total_data_bytes = copy_bytes;
        hdr.tris_offset      = tris_off;
        hdr.data_offset      = data_off;
        hdr.total_size       = mm->built_size;
        dev->fn.CmdUpdateBuffer(scb->real_cb, mm->buf->real_buf, mm->offset, sizeof(SmOmmHeader), &hdr);
        sm_rt_barrier(scb);

        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.omm_pipe);
        struct {
            uint64_t dst_bda, src_data_bda, src_tris_bda;
            uint32_t mode, count, tri_stride, dst_tris_off, dst_data_off, total_data_bytes, pad0, pad1;
        } opc{};
        if (ntris > 0u && info.triangleArray.deviceAddress != 0ull) {
            opc.dst_bda      = mm->bda;
            opc.src_tris_bda = info.triangleArray.deviceAddress;
            opc.mode         = 0u;
            opc.count        = ntris;
            opc.tri_stride   = (uint32_t)(info.triangleArrayStride ? info.triangleArrayStride : sizeof(VkMicromapTriangleEXT));
            opc.dst_tris_off = (uint32_t)tris_off;
            dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(opc), &opc);
            dev->fn.CmdDispatch(scb->real_cb, (ntris + 127u) / 128u, 1u, 1u);
        }
        if (copy_bytes > 0u && info.data.deviceAddress != 0ull) {
            uint32_t nwords = copy_bytes >> 2u;
            opc.dst_bda      = mm->bda + data_off;
            opc.src_data_bda = info.data.deviceAddress;
            opc.mode         = 1u;
            opc.count        = nwords;
            dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(opc), &opc);
            dev->fn.CmdDispatch(scb->real_cb, (nwords + 127u) / 128u, 1u, 1u);
        }
        sm_rt_barrier(scb);
    }
    scb->comp_state_dirty = true;
}

static uint8_t* sm_omm_host_map(SmDevice* dev, SmBuffer* buf, VkDeviceSize off, VkDeviceSize sz, bool& did_map) {
    did_map = false;
    if (!dev || !buf || !buf->bound_mem) return nullptr;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = dev->mem_mapped_map.find(buf->bound_mem);
        if (it != dev->mem_mapped_map.end() && it->second.first) {
            VkDeviceSize abs_off = buf->bound_off + off;
            if (abs_off >= it->second.second) {
                return reinterpret_cast<uint8_t*>(it->second.first) + (abs_off - it->second.second);
            }
        }
        auto pit = dev->mem_props_map.find(buf->bound_mem);
        if (pit == dev->mem_props_map.end() || !(pit->second & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) return nullptr;
    }
    void* p = nullptr;
    if (dev->fn.MapMemory(dev->real_dev, buf->bound_mem, buf->bound_off + off, sz, 0, &p) == VK_SUCCESS && p) {
        did_map = true;
        return reinterpret_cast<uint8_t*>(p);
    }
    return nullptr;
}
static void sm_omm_host_unmap(SmDevice* dev, SmBuffer* buf, bool did_map) {
    if (did_map && dev && buf && buf->bound_mem) {
        dev->fn.UnmapMemory(dev->real_dev, buf->bound_mem);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL sm_BuildMicromapsEXT(
        VkDevice d, VkDeferredOperationKHR, uint32_t infoCount, const VkMicromapBuildInfoEXT* pInfos) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!pInfos) return VK_SUCCESS;
    for (uint32_t i = 0; i < infoCount; ++i) {
        const auto& info = pInfos[i];
        auto* mm = reinterpret_cast<SmMicromap*>(info.dstMicromap);
        if (!mm || !mm->buf) continue;
        uint32_t ntris = 0u, dbytes = 0u;
        sm_omm_calc_usage(&info, ntris, dbytes);
        uint64_t tris_off = 64ull;
        uint64_t tris_sz  = ((uint64_t)std::max(1u, ntris) * 8ull + 255ull) & ~255ull;
        uint64_t data_off = tris_off + tris_sz;
        uint64_t avail_data = (mm->size > data_off) ? (mm->size - data_off) : 0ull;
        uint32_t copy_bytes = (uint32_t)std::min<uint64_t>(avail_data, (uint64_t)dbytes);
        mm->total_tris = ntris;
        mm->total_data_bytes = copy_bytes;
        mm->built_size = data_off + copy_bytes;
        bool did_map = false;
        uint8_t* base = sm_omm_host_map(dev, mm->buf, mm->offset, mm->size, did_map);
        if (base) {
            SmOmmHeader hdr{};
            hdr.magic = 0x534D4F4Du; hdr.mm_type = (uint32_t)mm->type;
            hdr.total_tris = ntris; hdr.total_data_bytes = copy_bytes;
            hdr.tris_offset = tris_off; hdr.data_offset = data_off; hdr.total_size = mm->built_size;
            memcpy(base, &hdr, sizeof(hdr));
            if (info.triangleArray.hostAddress && ntris > 0u) {
                size_t st = info.triangleArrayStride ? (size_t)info.triangleArrayStride : sizeof(VkMicromapTriangleEXT);
                const uint8_t* src_t = reinterpret_cast<const uint8_t*>(info.triangleArray.hostAddress);
                for (uint32_t t = 0; t < ntris; ++t) {
                    memcpy(base + tris_off + (size_t)t * 8u, src_t + (size_t)t * st, 8u);
                }
            }
            if (info.data.hostAddress && copy_bytes > 0u) {
                memcpy(base + data_off, info.data.hostAddress, copy_bytes);
            }
            sm_omm_host_unmap(dev, mm->buf, did_map);
        }
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdCopyMicromapEXT(VkCommandBuffer cb, const VkCopyMicromapInfoEXT* pInfo) {
    if (!pInfo) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    auto* src = reinterpret_cast<SmMicromap*>(pInfo->src);
    auto* dst = reinterpret_cast<SmMicromap*>(pInfo->dst);
    if (!src || !dst || !src->buf || !dst->buf) return;
    VkDeviceSize sz = std::min(src->size, dst->size);
    if (sz == 0) return;
    dst->total_tris = src->total_tris;
    dst->total_data_bytes = src->total_data_bytes;
    dst->built_size = std::min(src->built_size, dst->size);
    VkBufferCopy bc{src->offset, dst->offset, sz};
    scb->dev->fn.CmdCopyBuffer(scb->real_cb, src->buf->real_buf, dst->buf->real_buf, 1, &bc);
    sm_rt_barrier(scb);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CopyMicromapEXT(VkDevice d, VkDeferredOperationKHR, const VkCopyMicromapInfoEXT* pInfo) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!pInfo) return VK_SUCCESS;
    auto* src = reinterpret_cast<SmMicromap*>(pInfo->src);
    auto* dst = reinterpret_cast<SmMicromap*>(pInfo->dst);
    if (src && dst && src->buf && dst->buf) {
        VkDeviceSize sz = std::min(src->size, dst->size);
        bool dm_s = false, dm_d = false;
        uint8_t* sp = sm_omm_host_map(dev, src->buf, src->offset, sz, dm_s);
        uint8_t* dp = (src->buf->bound_mem == dst->buf->bound_mem && dm_s)
                      ? nullptr : sm_omm_host_map(dev, dst->buf, dst->offset, sz, dm_d);
        if (sp && dp) {
            memcpy(dp, sp, (size_t)sz);
            dst->total_tris = src->total_tris; dst->total_data_bytes = src->total_data_bytes; dst->built_size = sz;
        } else if (sp && src->buf->bound_mem == dst->buf->bound_mem && dm_s) {
            // Same VkDeviceMemory: copy via temp buffer
            std::vector<uint8_t> tmp((size_t)sz);
            memcpy(tmp.data(), sp, (size_t)sz);
            sm_omm_host_unmap(dev, src->buf, dm_s); dm_s = false;
            dp = sm_omm_host_map(dev, dst->buf, dst->offset, sz, dm_d);
            if (dp) {
                memcpy(dp, tmp.data(), (size_t)sz);
                dst->total_tris = src->total_tris; dst->total_data_bytes = src->total_data_bytes; dst->built_size = sz;
            }
        }
        sm_omm_host_unmap(dev, dst->buf, dm_d);
        sm_omm_host_unmap(dev, src->buf, dm_s);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdCopyMicromapToMemoryEXT(VkCommandBuffer cb, const VkCopyMicromapToMemoryInfoEXT* pInfo) {
    if (!pInfo) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    auto* dev = scb->dev;
    auto* src = reinterpret_cast<SmMicromap*>(pInfo->src);
    if (!src || pInfo->dst.deviceAddress == 0ull) return;
    if (!sm_rt_ensure_pipelines(dev) || !dev->rt.omm_pipe) return;
    uint32_t nwords = (uint32_t)(src->size >> 2u);
    if (nwords == 0u) return;
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.omm_pipe);
    struct { uint64_t dst_bda, src_data_bda, src_tris_bda; uint32_t mode, count, pad[6]; } opc{};
    opc.dst_bda = pInfo->dst.deviceAddress; opc.src_data_bda = src->bda; opc.mode = 1u; opc.count = nwords;
    dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(opc), &opc);
    dev->fn.CmdDispatch(scb->real_cb, (nwords + 127u) / 128u, 1u, 1u);
    sm_rt_barrier(scb);
    scb->comp_state_dirty = true;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CopyMicromapToMemoryEXT(VkDevice d, VkDeferredOperationKHR, const VkCopyMicromapToMemoryInfoEXT* pInfo) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!pInfo) return VK_SUCCESS;
    auto* src = reinterpret_cast<SmMicromap*>(pInfo->src);
    if (src && src->buf && pInfo->dst.hostAddress) {
        bool did_map = false;
        uint8_t* sp = sm_omm_host_map(dev, src->buf, src->offset, src->size, did_map);
        if (sp) {
            memcpy(pInfo->dst.hostAddress, sp, (size_t)src->size);
            sm_omm_host_unmap(dev, src->buf, did_map);
        }
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdCopyMemoryToMicromapEXT(VkCommandBuffer cb, const VkCopyMemoryToMicromapInfoEXT* pInfo) {
    if (!pInfo) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    auto* dev = scb->dev;
    auto* dst = reinterpret_cast<SmMicromap*>(pInfo->dst);
    if (!dst || pInfo->src.deviceAddress == 0ull) return;
    if (!sm_rt_ensure_pipelines(dev) || !dev->rt.omm_pipe) return;
    uint32_t nwords = (uint32_t)(dst->size >> 2u);
    if (nwords == 0u) return;
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.omm_pipe);
    struct { uint64_t dst_bda, src_data_bda, src_tris_bda; uint32_t mode, count, pad[6]; } opc{};
    opc.dst_bda = dst->bda; opc.src_data_bda = pInfo->src.deviceAddress; opc.mode = 1u; opc.count = nwords;
    dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(opc), &opc);
    dev->fn.CmdDispatch(scb->real_cb, (nwords + 127u) / 128u, 1u, 1u);
    sm_rt_barrier(scb);
    scb->comp_state_dirty = true;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CopyMemoryToMicromapEXT(VkDevice d, VkDeferredOperationKHR, const VkCopyMemoryToMicromapInfoEXT* pInfo) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!pInfo) return VK_SUCCESS;
    auto* dst = reinterpret_cast<SmMicromap*>(pInfo->dst);
    if (dst && dst->buf && pInfo->src.hostAddress) {
        bool did_map = false;
        uint8_t* dp = sm_omm_host_map(dev, dst->buf, dst->offset, dst->size, did_map);
        if (dp) {
            memcpy(dp, pInfo->src.hostAddress, (size_t)dst->size);
            sm_omm_host_unmap(dev, dst->buf, did_map);
        }
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdWriteMicromapsPropertiesEXT(
        VkCommandBuffer cb, uint32_t micromapCount, const VkMicromapEXT* pMicromaps,
        VkQueryType queryType, VkQueryPool queryPool, uint32_t firstQuery) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    auto* sqp = queryPool ? reinterpret_cast<SmQueryPool*>(queryPool) : nullptr;
    if (!scb || !sqp || !sqp->occ_buf || !pMicromaps || micromapCount == 0u) return;
    for (uint32_t i = 0; i < micromapCount; ++i) {
        auto* mm = reinterpret_cast<SmMicromap*>(pMicromaps[i]);
        uint64_t val = mm ? (uint64_t)(mm->built_size ? mm->built_size : mm->size) : 0ull;
        if (queryType == VK_QUERY_TYPE_MICROMAP_SERIALIZATION_SIZE_EXT) val += 64ull;
        uint32_t qidx = firstQuery + i;
        if (qidx < sqp->query_count) {
            scb->dev->fn.CmdUpdateBuffer(scb->real_cb, sqp->occ_buf, (VkDeviceSize)qidx * sqp->query_stride_u32 * 4ull, 8ull, &val);
        }
    }
    sm_rt_barrier(scb);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_WriteMicromapsPropertiesEXT(
        VkDevice, uint32_t micromapCount, const VkMicromapEXT* pMicromaps,
        VkQueryType queryType, size_t dataSize, void* pData, size_t stride) {
    if (!pData || !pMicromaps) return VK_SUCCESS;
    size_t st = stride ? stride : 8u;
    uint8_t* dst = reinterpret_cast<uint8_t*>(pData);
    for (uint32_t i = 0; i < micromapCount; ++i) {
        auto* mm = reinterpret_cast<SmMicromap*>(pMicromaps[i]);
        uint64_t val = mm ? (uint64_t)(mm->built_size ? mm->built_size : mm->size) : 0ull;
        if (queryType == VK_QUERY_TYPE_MICROMAP_SERIALIZATION_SIZE_EXT) val += 64ull;
        if ((size_t)i * st + 8u <= dataSize) memcpy(dst + (size_t)i * st, &val, 8u);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL sm_GetDeviceMicromapCompatibilityEXT(
        VkDevice, const VkMicromapVersionInfoEXT*, VkAccelerationStructureCompatibilityKHR* pCompatibility) {
    if (pCompatibility) *pCompatibility = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR;
}

