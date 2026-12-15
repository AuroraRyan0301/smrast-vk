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
#include <spirv_cross_c.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <regex>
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
        VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, out_pipe);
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
static void sm_rt_barrier(SmCommandBuffer* scb) {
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
    delete as;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL sm_GetAccelerationStructureDeviceAddressKHR(
        VkDevice, const VkAccelerationStructureDeviceAddressInfoKHR* pInfo) {
    if (!pInfo || !pInfo->accelerationStructure) return 0ull;
    return reinterpret_cast<SmAccelerationStructure*>(pInfo->accelerationStructure)->bda;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdBuildAccelerationStructuresKHR(
        VkCommandBuffer cb, uint32_t infoCount,
        const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
        const VkAccelerationStructureBuildRangeInfoKHR* const* ppBuildRangeInfos) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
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
        uint64_t hdr_bda    = dst_as->bda;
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
        dev->fn.CmdUpdateBuffer(scb->real_cb, dst_as->buf->real_buf, dst_as->offset, sizeof(SmAsHeader), &init_hdr);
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
    auto* src = reinterpret_cast<SmAccelerationStructure*>(pInfo->src);
    auto* dst = reinterpret_cast<SmAccelerationStructure*>(pInfo->dst);
    if (!src || !dst || !src->buf || !dst->buf) return;
    VkDeviceSize sz = std::min(src->size, dst->size);
    if (sz == 0) return;
    dst->last_leaf_count = src->last_leaf_count;
    VkBufferCopy bc{src->offset, dst->offset, sz};
    scb->dev->fn.CmdCopyBuffer(scb->real_cb, src->buf->real_buf, dst->buf->real_buf, 1, &bc);
    sm_rt_barrier(scb);
}

VKAPI_ATTR void VKAPI_CALL sm_CmdWriteAccelerationStructuresPropertiesKHR(
        VkCommandBuffer cb, uint32_t count, const VkAccelerationStructureKHR* pAS,
        VkQueryType queryType, VkQueryPool queryPool, uint32_t firstQuery) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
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

// ----------------------------------------------------------------------------
// Portable SPIR-V Binary Preprocessors (PositionFetch + HitObject SER)
// Ensures 100% compatibility across ALL SPIRV-Cross versions (RTX 595 & H20 535)!
// ----------------------------------------------------------------------------
static std::string sm_spv_read_str(const uint32_t* words, size_t nwords) {
    std::string s;
    for (size_t i = 0; i < nwords; ++i) {
        uint32_t w = words[i];
        for (int b = 0; b < 4; ++b) {
            char c = (char)((w >> (b * 8)) & 0xFFu);
            if (c == '\0') return s;
            s.push_back(c);
        }
    }
    return s;
}

static void sm_spv_push_op(std::vector<uint32_t>& out, uint16_t op, const std::vector<uint32_t>& args) {
    out.push_back((((uint32_t)args.size() + 1u) << 16) | (uint32_t)op);
    out.insert(out.end(), args.begin(), args.end());
}

static void sm_spv_push_name(std::vector<uint32_t>& out, uint32_t id, const char* name) {
    size_t len = strlen(name) + 1u;
    size_t nwords = (len + 3u) / 4u;
    std::vector<uint32_t> args;
    args.push_back(id);
    for (size_t i = 0; i < nwords; ++i) {
        uint32_t w = 0u;
        for (size_t b = 0; b < 4u; ++b) {
            size_t idx = i * 4u + b;
            if (idx < len) w |= ((uint32_t)(uint8_t)name[idx]) << (b * 8u);
        }
        args.push_back(w);
    }
    sm_spv_push_op(out, 5u, args); // OpName
}

// Rewrites OpRayQueryGetIntersectionTriangleVertexPositionsKHR (5340) -> OpFunctionCall _sm_rq_pos_fetch(rq, isect)
static void sm_preprocess_rq_posfetch_spirv(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != 0x07230203u) return;
    bool has_pf = false;
    uint32_t pf_res_ty = 0u, pf_rq_arg = 0u, pf_isect_arg = 0u;
    std::unordered_map<uint32_t, uint32_t> id_to_type;
    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        if (op == 17u && wc >= 2u && (spv[i + 1] == 5391u || spv[i + 1] == 5336u)) has_pf = true;
        if (op == 5340u && wc >= 5u) {
            has_pf = true;
            pf_res_ty = spv[i + 1];
            pf_rq_arg = spv[i + 3];
            pf_isect_arg = spv[i + 4];
        }
        if ((op == 59u || op == 43u || op == 41u || op == 42u || op == 55u) && wc >= 3u) {
            id_to_type[spv[i + 2]] = spv[i + 1]; // OpVariable, OpConstant*, OpFunctionParameter -> result type
        }
        i += wc;
    }
    if (!has_pf) return;

    uint32_t next_id = spv[3];
    uint32_t fn_ty_id = 0u, fn_id = 0u, p0_id = 0u, p1_id = 0u, lbl_id = 0u, undef_id = 0u;
    uint32_t rq_ptr_ty = pf_rq_arg ? id_to_type[pf_rq_arg] : 0u;
    uint32_t isect_ty  = pf_isect_arg ? id_to_type[pf_isect_arg] : 0u;
    bool need_fn = (pf_res_ty != 0u && rq_ptr_ty != 0u && isect_ty != 0u);
    if (need_fn) {
        fn_ty_id = next_id++;
        fn_id    = next_id++;
        p0_id    = next_id++;
        p1_id    = next_id++;
        lbl_id   = next_id++;
        undef_id = next_id++;
    }

    std::vector<uint32_t> out(spv.begin(), spv.begin() + 5);
    out[3] = next_id;
    bool inserted_name = false, inserted_type = false;

    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        // Strip RayQueryPositionFetchKHR / RayTracingPositionFetchKHR capability & extension
        if (op == 17u && wc >= 2u && (spv[i + 1] == 5391u || spv[i + 1] == 5336u)) { i += wc; continue; }
        if (op == 10u && wc >= 2u) {
            std::string ext = sm_spv_read_str(&spv[i + 1], wc - 1u);
            if (ext == "SPV_KHR_ray_tracing_position_fetch") { i += wc; continue; }
        }
        // Insert OpName right before first OpDecorate / OpType* / OpFunction
        if (need_fn && !inserted_name && (op == 71u || op == 72u || (op >= 19u && op <= 39u) || op == 54u)) {
            sm_spv_push_name(out, fn_id, "_sm_rq_pos_fetch");
            inserted_name = true;
        }
        // Insert OpTypeFunction right before first OpFunction (54)
        if (need_fn && !inserted_type && op == 54u) {
            sm_spv_push_op(out, 33u, {fn_ty_id, pf_res_ty, rq_ptr_ty, isect_ty}); // OpTypeFunction
            inserted_type = true;
        }
        if (need_fn && op == 5340u && wc >= 5u) {
            // OpFunctionCall %arr3vec3 %res %fn_id %rq %isect
            sm_spv_push_op(out, 57u, {spv[i + 1], spv[i + 2], fn_id, spv[i + 3], spv[i + 4]});
            i += wc;
            continue;
        }
        out.insert(out.end(), spv.begin() + i, spv.begin() + i + wc);
        i += wc;
    }
    if (need_fn) {
        sm_spv_push_op(out, 54u, {pf_res_ty, fn_id, 0u, fn_ty_id}); // OpFunction
        sm_spv_push_op(out, 55u, {rq_ptr_ty, p0_id});               // OpFunctionParameter
        sm_spv_push_op(out, 55u, {isect_ty, p1_id});                // OpFunctionParameter
        sm_spv_push_op(out, 248u, {lbl_id});                        // OpLabel
        sm_spv_push_op(out, 1u, {pf_res_ty, undef_id});             // OpUndef
        sm_spv_push_op(out, 254u, {undef_id});                      // OpReturnValue
        sm_spv_push_op(out, 56u, {});                               // OpFunctionEnd
    }
    spv = std::move(out);
}

// Rewrites SPV_NV_shader_invocation_reorder (OpTypeHitObjectNV 5281 + OpHitObject*NV 5249..5280)
// into a standard SPIR-V struct `_SmHitObjStub` + clean OpFunctionCall stubs so ANY SPIRV-Cross version parses it!
static const char* sm_ser_op_name(uint16_t op) {
    switch (op) {
        case 5252u: return "_sm_ho_get_wto";
        case 5253u: return "_sm_ho_get_otw";
        case 5254u: return "_sm_ho_get_o_dir";
        case 5255u: return "_sm_ho_get_o_orig";
        case 5256u: return "_sm_ho_trace_ray_motion";
        case 5257u: return "_sm_ho_get_sbt_rec";
        case 5258u: return "_sm_ho_get_sbt_idx";
        case 5259u: return "_sm_ho_record_empty";
        case 5260u: return "_sm_ho_trace_ray";
        case 5261u: return "_sm_ho_record_hit";
        case 5262u: return "_sm_ho_record_hit_idx";
        case 5263u: return "_sm_ho_record_miss";
        case 5264u: return "_sm_ho_exec";
        case 5265u: return "_sm_ho_get_time";
        case 5266u: return "_sm_ho_get_attrs";
        case 5267u: return "_sm_ho_get_hit_kind";
        case 5268u: return "_sm_ho_get_prim_idx";
        case 5269u: return "_sm_ho_get_geom_idx";
        case 5270u: return "_sm_ho_get_inst_id";
        case 5271u: return "_sm_ho_get_inst_custom_idx";
        case 5272u: return "_sm_ho_get_w_dir";
        case 5273u: return "_sm_ho_get_w_orig";
        case 5274u: return "_sm_ho_get_t_max";
        case 5275u: return "_sm_ho_get_t_min";
        case 5276u: return "_sm_ho_is_empty";
        case 5277u: return "_sm_ho_is_hit";
        case 5278u: return "_sm_ho_is_miss";
        case 5279u: return "_sm_ho_reorder";
        case 5280u: return "_sm_ho_reorder_hint";
        default:    return nullptr;
    }
}

static bool sm_ser_op_has_result(uint16_t op) {
    return (op >= 5252u && op <= 5255u) || op == 5257u || op == 5258u ||
           op == 5265u || (op >= 5267u && op <= 5278u);
}

static void sm_preprocess_ser_spirv(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != 0x07230203u) return;
    bool has_ser = false;
    uint32_t void_ty = 0u, u32_ty = 0u, ho_ty = 0u;
    std::unordered_map<uint32_t, uint32_t> id_to_type;
    std::unordered_map<uint32_t, uint32_t> var_storage_class;
    std::unordered_map<uint32_t, uint32_t> ptr_to_pointee;

    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        if (op == 17u && wc >= 2u && spv[i + 1] == 5383u) has_ser = true;
        if (op == 5281u && wc >= 2u) { has_ser = true; ho_ty = spv[i + 1]; }
        if (op == 19u && wc >= 2u) void_ty = spv[i + 1];
        if (op == 21u && wc >= 4u && spv[i + 2] == 32u && spv[i + 3] == 0u && u32_ty == 0u) u32_ty = spv[i + 1];
        if (op == 32u && wc >= 4u) ptr_to_pointee[spv[i + 1]] = spv[i + 3]; // OpTypePointer
        if (op == 59u && wc >= 4u) { id_to_type[spv[i + 2]] = spv[i + 1]; var_storage_class[spv[i + 2]] = spv[i + 3]; }
        // Track result type for all common SSA instructions (OpConstant*, OpLoad, OpCompositeConstruct, OpFunctionParameter, etc.)
        if (wc >= 3u && (op == 41u || op == 42u || op == 43u || op == 44u || op == 46u || op == 55u ||
                         op == 61u || op == 65u || op == 80u || op == 81u || op == 1u ||
                         (op >= 126u && op <= 207u))) {
            id_to_type[spv[i + 2]] = spv[i + 1];
        }
        if (sm_ser_op_name(op) && sm_ser_op_has_result(op) && wc >= 3u) {
            has_ser = true;
            id_to_type[spv[i + 2]] = spv[i + 1];
        }
        i += wc;
    }
    if (!has_ser) return;

    uint32_t next_id = spv[3];
    bool need_void = (void_ty == 0u); if (need_void) void_ty = next_id++;
    bool need_u32  = (u32_ty == 0u);  if (need_u32)  u32_ty  = next_id++;

    struct StubFn {
        std::string name;
        uint32_t ret_ty;
        std::vector<uint32_t> param_tys;
        uint32_t fn_ty_id;
        uint32_t fn_id;
    };
    std::vector<StubFn> stubs;
    std::unordered_map<std::string, size_t> stub_map;

    auto get_stub = [&](const char* base_name, uint32_t ret_ty, const std::vector<uint32_t>& ptys) -> uint32_t {
        std::string key = base_name;
        key += ":" + std::to_string(ret_ty);
        for (uint32_t pt : ptys) key += "," + std::to_string(pt);
        auto it = stub_map.find(key);
        if (it != stub_map.end()) return stubs[it->second].fn_id;
        StubFn sf;
        sf.name = std::string(base_name) + "_" + std::to_string(stubs.size());
        sf.ret_ty = ret_ty;
        sf.param_tys = ptys;
        sf.fn_ty_id = next_id++;
        sf.fn_id = next_id++;
        stub_map[key] = stubs.size();
        stubs.push_back(sf);
        return sf.fn_id;
    };

    // First pass: map every SER instruction index -> synthetic function call info
    struct CallPatch {
        uint32_t ret_ty;
        uint32_t res_id;
        uint32_t fn_id;
        std::vector<uint32_t> args;
    };
    std::unordered_map<size_t, CallPatch> patches;
    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        const char* sname = sm_ser_op_name(op);
        if (sname) {
            bool has_res = sm_ser_op_has_result(op);
            uint32_t ret_ty = has_res ? spv[i + 1] : void_ty;
            uint32_t res_id = has_res ? spv[i + 2] : next_id++;
            size_t arg_start = has_res ? 3u : 1u;
            std::vector<uint32_t> args, ptys;
            for (size_t a = arg_start; a < wc; ++a) {
                uint32_t aid = spv[i + a];
                // Skip payload / hitAttribute storage-class pointers? No: pass them directly if typed, else drop!
                // Note: In OpHitObjectTraceRayNV / OpHitObjectExecuteShaderNV, the last arg is RayPayloadEXT variable (%ptr)!
                // Passing pointer to RayPayloadEXT storage class (5338) in OpFunctionParameter is valid in SPIR-V logical mode
                // ONLY for Function/Private/Workgroup/Uniform/StorageBuffer, NOT RayPayloadKHR (5338)!
                auto sc_it = var_storage_class.find(aid);
                if (sc_it != var_storage_class.end() && (sc_it->second == 5338u || sc_it->second == 5339u || sc_it->second == 5385u)) {
                    // Encode payload/attr variable ID into the function name suffix (`__v<id>`) so we can reconstruct exact location in GLSL!
                    continue;
                }
                auto ty_it = id_to_type.find(aid);
                if (ty_it == id_to_type.end()) continue;
                args.push_back(aid);
                ptys.push_back(ty_it->second);
            }
            std::string full_base = sname;
            for (size_t a = arg_start; a < wc; ++a) {
                uint32_t aid = spv[i + a];
                auto sc_it = var_storage_class.find(aid);
                if (sc_it != var_storage_class.end() && (sc_it->second == 5338u || sc_it->second == 5339u || sc_it->second == 5385u)) {
                    full_base += "__p" + std::to_string(aid);
                }
            }
            uint32_t fid = get_stub(full_base.c_str(), ret_ty, ptys);
            patches[i] = {ret_ty, res_id, fid, std::move(args)};
        }
        i += wc;
    }

    // Reserve IDs for stub function bodies
    struct StubBodyIds { uint32_t lbl; uint32_t undef; std::vector<uint32_t> pids; };
    std::vector<StubBodyIds> sbids(stubs.size());
    for (size_t s = 0; s < stubs.size(); ++s) {
        sbids[s].lbl = next_id++;
        sbids[s].undef = (stubs[s].ret_ty != void_ty) ? next_id++ : 0u;
        for (size_t p = 0; p < stubs[s].param_tys.size(); ++p) sbids[s].pids.push_back(next_id++);
    }

    std::vector<uint32_t> out(spv.begin(), spv.begin() + 5);
    out[3] = next_id;
    bool inserted_names = false, inserted_types = false;
    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        if (op == 17u && wc >= 2u && spv[i + 1] == 5383u) { i += wc; continue; }
        if (op == 10u && wc >= 2u) {
            std::string ext = sm_spv_read_str(&spv[i + 1], wc - 1u);
            if (ext == "SPV_NV_shader_invocation_reorder" || ext == "SPV_EXT_shader_invocation_reorder") { i += wc; continue; }
        }
        if (!inserted_names && (op == 71u || op == 72u || (op >= 19u && op <= 39u) || op == 54u)) {
            if (ho_ty) sm_spv_push_name(out, ho_ty, "_SmHitObjStub");
            for (const auto& sf : stubs) sm_spv_push_name(out, sf.fn_id, sf.name.c_str());
            inserted_names = true;
        }
        if (op == 5281u && wc >= 2u) {
            // Ensure u32_ty is emitted before OpTypeStruct %ho_ty %u32_ty
            if (need_u32) { sm_spv_push_op(out, 21u, {u32_ty, 32u, 0u}); need_u32 = false; }
            sm_spv_push_op(out, 30u, {ho_ty, u32_ty}); // OpTypeStruct %ho_ty %u32_ty
            i += wc;
            continue;
        }
        // Change HitObjectAttributeNV (5385) variable storage class to Function (7) or Private (6) so SPIRV-Cross handles it cleanly
        if (op == 59u && wc >= 4u && spv[i + 3] == 5385u) {
            std::vector<uint32_t> args(spv.begin() + i + 1, spv.begin() + i + wc);
            args[2] = 6u; // Private
            sm_spv_push_op(out, 59u, args);
            i += wc;
            continue;
        }
        if (op == 32u && wc >= 4u && spv[i + 2] == 5385u) {
            sm_spv_push_op(out, 32u, {spv[i + 1], 6u, spv[i + 3]});
            i += wc;
            continue;
        }
        if (!inserted_types && op == 54u) {
            if (need_void) { sm_spv_push_op(out, 19u, {void_ty}); need_void = false; }
            if (need_u32)  { sm_spv_push_op(out, 21u, {u32_ty, 32u, 0u}); need_u32 = false; }
            for (const auto& sf : stubs) {
                std::vector<uint32_t> ft = {sf.fn_ty_id, sf.ret_ty};
                ft.insert(ft.end(), sf.param_tys.begin(), sf.param_tys.end());
                sm_spv_push_op(out, 33u, ft);
            }
            inserted_types = true;
        }
        auto pit = patches.find(i);
        if (pit != patches.end()) {
            std::vector<uint32_t> cargs = {pit->second.ret_ty, pit->second.res_id, pit->second.fn_id};
            cargs.insert(cargs.end(), pit->second.args.begin(), pit->second.args.end());
            sm_spv_push_op(out, 57u, cargs); // OpFunctionCall
            i += wc;
            continue;
        }
        out.insert(out.end(), spv.begin() + i, spv.begin() + i + wc);
        i += wc;
    }
    for (size_t s = 0; s < stubs.size(); ++s) {
        const auto& sf = stubs[s];
        const auto& bi = sbids[s];
        sm_spv_push_op(out, 54u, {sf.ret_ty, sf.fn_id, 0u, sf.fn_ty_id});
        for (size_t p = 0; p < sf.param_tys.size(); ++p) sm_spv_push_op(out, 55u, {sf.param_tys[p], bi.pids[p]});
        sm_spv_push_op(out, 248u, {bi.lbl});
        if (sf.ret_ty != void_ty) {
            sm_spv_push_op(out, 1u, {sf.ret_ty, bi.undef});
            sm_spv_push_op(out, 254u, {bi.undef});
        } else {
            sm_spv_push_op(out, 253u, {}); // OpReturn
        }
        sm_spv_push_op(out, 56u, {}); // OpFunctionEnd
    }
    spv = std::move(out);
}

// ----------------------------------------------------------------------------
// Pure-Compute GLSL RayQuery + OMM + PositionFetch Runtime
// ----------------------------------------------------------------------------
static const char* kSmRayQueryRuntimeGlsl = R"SMRT(
// === SMRast-RT Pure-Compute Software RayQuery + OMM + PositionFetch Engine ===
#define gl_RayFlagsNoneEXT                      0u
#define gl_RayFlagsOpaqueEXT                    1u
#define gl_RayFlagsNoOpaqueEXT                  2u
#define gl_RayFlagsTerminateOnFirstHitEXT       4u
#define gl_RayFlagsSkipClosestHitShaderEXT      8u
#define gl_RayFlagsCullBackFacingTrianglesEXT   16u
#define gl_RayFlagsCullFrontFacingTrianglesEXT  32u
#define gl_RayFlagsCullOpaqueEXT                64u
#define gl_RayFlagsCullNoOpaqueEXT              128u
#define gl_RayFlagsSkipTrianglesEXT             256u
#define gl_RayFlagsSkipAABBEXT                  512u
#define gl_RayFlagsForceOpacityMicromap2StateEXT 1024u
#define gl_RayQueryCandidateIntersectionTriangleEXT 0u
#define gl_RayQueryCandidateIntersectionAABBEXT     1u
#define gl_RayQueryCommittedIntersectionNoneEXT      0u
#define gl_RayQueryCommittedIntersectionTriangleEXT  1u
#define gl_RayQueryCommittedIntersectionGeneratedEXT 2u

struct _SmRtAsHdr {
    uint magic; uint as_type; uint leaf_count; uint node_count;
    uint nodes_offset; uint leaves_offset; uint root_node_idx; uint build_flags;
    uint scene_min_u[3]; uint active_leaf_count; uint scene_max_u[3]; uint pad0;
};
struct _SmRtBvh2Node {
    vec3 lmin; uint left_child;
    vec3 lmax; uint right_child;
    vec3 rmin; uint parent_idx;
    vec3 rmax; uint flags;
};
struct _SmRtTriLeaf {
    vec3 v0;  uint primitive_id;
    vec3 e1;  uint geom_id_and_flags;
    vec3 e2;  uint prim_type;
    uint omm_lo; uint omm_hi; uint omm_tri_idx; uint is_active;
};
struct _SmRtInstLeaf {
    vec4 inv_row0; vec4 inv_row1; vec4 inv_row2;
    vec4 otw_row0; vec4 otw_row1; vec4 otw_row2;
    uint64_t blas_bda;
    uint custom_idx_and_mask;
    uint sbt_off_and_flags;
    uint instance_id;
    uint is_active;
    uint pad0; uint pad1;
};
struct _SmOmmHdr {
    uint magic; uint mm_type; uint total_tris; uint total_data_bytes;
    uint64_t tris_offset; uint64_t data_offset; uint64_t total_size;
    uint pad0, pad1, pad2, pad3, pad4, pad5;
};
struct _SmOmmTriDesc {
    uint dataOffset;
    uint subdiv_and_fmt;
};

layout(buffer_reference, scalar) readonly buffer _SmRtHdrRef     { _SmRtAsHdr h; };
layout(buffer_reference, scalar) readonly buffer _SmRtNodeRef    { _SmRtBvh2Node d[]; };
layout(buffer_reference, scalar) readonly buffer _SmRtTriRef     { _SmRtTriLeaf d[]; };
layout(buffer_reference, scalar) readonly buffer _SmRtInstRef    { _SmRtInstLeaf d[]; };
layout(buffer_reference, scalar) readonly buffer _SmOmmHdrRef    { _SmOmmHdr h; };
layout(buffer_reference, scalar) readonly buffer _SmOmmTriRef    { _SmOmmTriDesc d[]; };
layout(buffer_reference, scalar) readonly buffer _SmRtU32RoRef   { uint d[]; };

// Khronos Vulkan §39.5.3 Bird-Curve Barycentric-to-MicroTriangle-Index mapping
// Khronos Vulkan Spec §39.5.3 exact BarycentricsToSpaceFillingCurveIndex (Bird-Curve)
uint _sm_omm_bary_to_idx(vec2 uv, uint subdiv) {
    if (subdiv == 0u) return 0u;
    float u = clamp(uv.x, 0.0, 1.0);
    float v = clamp(uv.y, 0.0, 1.0);
    uint n = 1u << subdiv;
    float fu = u * float(n);
    float fv = v * float(n);
    uint iu = uint(fu);
    uint iv = uint(fv);
    float uf = fu - float(iu);
    float vf = fv - float(iv);
    if (iu >= n) iu = n - 1u;
    if (iv >= n) iv = n - 1u;
    uint iuv = iu + iv;
    if (iuv >= n) iu -= iuv - n + 1u;
    uint iw = ~(iu + iv);
    if (uf + vf >= 1.0 && iuv < n - 1u) --iw;
    uint mask = n - 1u;
    uint b0 = ~(iu ^ iw) & mask;
    uint t = (iu ^ iv) & b0;
    uint f = t;
    f ^= f >> 1u;
    f ^= f >> 2u;
    f ^= f >> 4u;
    f ^= f >> 8u;
    uint b1 = (((f ^ iu) & ~b0) | t) & mask;
    b0 = (b0 | (b0 << 8u)) & 0x00FF00FFu;
    b0 = (b0 | (b0 << 4u)) & 0x0F0F0F0Fu;
    b0 = (b0 | (b0 << 2u)) & 0x33333333u;
    b0 = (b0 | (b0 << 1u)) & 0x55555555u;
    b1 = (b1 | (b1 << 8u)) & 0x00FF00FFu;
    b1 = (b1 | (b1 << 4u)) & 0x0F0F0F0Fu;
    b1 = (b1 | (b1 << 2u)) & 0x33333333u;
    b1 = (b1 | (b1 << 1u)) & 0x55555555u;
    return b0 | (b1 << 1u);
}

// Returns: 0 = TRANSPARENT (miss), 1 = OPAQUE (commit), 2 = UNKNOWN (non-opaque candidate / any-hit)
uint _sm_omm_eval(uint64_t omm_bda, uint raw_tri_idx, vec2 uv, uint ray_flags, uint inst_flags, bool base_opaque) {
    if (omm_bda == 0ul || (inst_flags & 16u) != 0u) return base_opaque ? 1u : 2u; // INSTANCE_DISABLE_OPACITY_MICROMAPS_EXT
    bool force2 = ((ray_flags & gl_RayFlagsForceOpacityMicromap2StateEXT) != 0u) || ((inst_flags & 32u) != 0u);
    int sidx = int(raw_tri_idx);
    uint state = 1u;
    if (sidx < 0) {
        if (sidx == -1) state = 0u;      // FULLY_TRANSPARENT
        else if (sidx == -2) state = 1u; // FULLY_OPAQUE
        else if (sidx == -3) state = 2u; // FULLY_UNKNOWN_TRANSPARENT
        else                 state = 3u; // FULLY_UNKNOWN_OPAQUE
    } else {
        _SmOmmHdrRef oh = _SmOmmHdrRef(omm_bda);
        if (oh.h.magic != 0x534D4F4Du || uint(sidx) >= oh.h.total_tris) return base_opaque ? 1u : 2u;
        _SmOmmTriDesc td = _SmOmmTriRef(omm_bda + oh.h.tris_offset).d[uint(sidx)];
        uint subdiv = td.subdiv_and_fmt & 0xFFFFu;
        uint fmt    = td.subdiv_and_fmt >> 16u; // 1 = 2_STATE, 2 = 4_STATE
        uint midx   = _sm_omm_bary_to_idx(uv, min(subdiv, 12u));
        uint bpt    = (fmt == 2u) ? 2u : 1u;
        uint bit_off = midx * bpt;
        uint byte_off = td.dataOffset + (bit_off >> 3u);
        uint w = _SmRtU32RoRef(omm_bda + oh.h.data_offset + uint64_t(byte_off & ~3u)).d[0];
        uint shift = ((byte_off & 3u) << 3u) + (bit_off & 7u);
        state = (w >> shift) & ((bpt == 2u) ? 3u : 1u);
    }
    if (state == 0u) return 0u;
    if (state == 1u) return 1u;
    if (force2) return (state == 3u) ? 1u : 0u;
    return 2u;
}

struct SmRayQuery {
    uint64_t tlas_bda;
    uint64_t tlas_nodes_bda;
    uint64_t tlas_leaves_bda;
    uint64_t cur_blas_nodes_bda;
    uint64_t cur_blas_leaves_bda;
    uint64_t cand_blas_leaves_bda;
    uint64_t comm_blas_leaves_bda;
    vec3  w_orig;
    float t_min;
    vec3  w_dir;
    float t_max;
    vec3  w_inv_dir;
    uint  ray_flags;
    uint  cull_mask;
    uint  in_blas;
    uint  cur_inst_leaf;
    vec3  o_orig;
    vec3  o_dir;
    vec3  o_inv_dir;
    uint  tlas_stack[32];
    int   tlas_sp;
    uint  blas_stack[32];
    int   blas_sp;
    uint  done;
    uint  cand_type;
    float cand_t;
    vec2  cand_bary;
    bool  cand_front;
    uint  cand_prim;
    uint  cand_geom;
    uint  cand_inst_leaf;
    uint  cand_leaf_idx;
    uint  comm_type;
    float comm_t;
    vec2  comm_bary;
    bool  comm_front;
    uint  comm_prim;
    uint  comm_geom;
    uint  comm_inst_leaf;
    uint  comm_leaf_idx;
};

vec3 _sm_safe_rcp3(vec3 d) {
    return vec3(
        abs(d.x) > 1e-20 ? (1.0 / d.x) : (d.x >= 0.0 ? 1e20 : -1e20),
        abs(d.y) > 1e-20 ? (1.0 / d.y) : (d.y >= 0.0 ? 1e20 : -1e20),
        abs(d.z) > 1e-20 ? (1.0 / d.z) : (d.z >= 0.0 ? 1e20 : -1e20)
    );
}

bool _sm_aabb_hit(vec3 bmin, vec3 bmax, vec3 orig, vec3 inv_d, float tmin, float tmax, out float out_t) {
    vec3 t0 = (bmin - orig) * inv_d;
    vec3 t1 = (bmax - orig) * inv_d;
    vec3 tlo = min(t0, t1);
    vec3 thi = max(t0, t1);
    float tn = max(max(max(tlo.x, tlo.y), tlo.z), tmin);
    float tf = min(min(min(thi.x, thi.y), thi.z), tmax);
    out_t = tn;
    return tn <= tf;
}

void rayQueryInitializeEXT(inout SmRayQuery rq, uint64_t tlas_bda, uint rayFlags, uint cullMask,
                           vec3 origin, float tMin, vec3 direction, float tMax) {
    rq.tlas_bda = tlas_bda;
    rq.tlas_nodes_bda = 0ul;
    rq.tlas_leaves_bda = 0ul;
    rq.cur_blas_nodes_bda = 0ul;
    rq.cur_blas_leaves_bda = 0ul;
    rq.cand_blas_leaves_bda = 0ul;
    rq.comm_blas_leaves_bda = 0ul;
    rq.w_orig = origin;
    rq.t_min = tMin;
    rq.w_dir = direction;
    rq.t_max = tMax;
    rq.w_inv_dir = _sm_safe_rcp3(direction);
    rq.ray_flags = rayFlags;
    rq.cull_mask = cullMask;
    rq.in_blas = 0u;
    rq.cur_inst_leaf = 0u;
    rq.tlas_sp = 0;
    rq.blas_sp = 0;
    rq.done = 1u;
    rq.cand_type = 0u; rq.cand_t = tMax; rq.cand_bary = vec2(0.0); rq.cand_front = true;
    rq.cand_prim = 0u; rq.cand_geom = 0u; rq.cand_inst_leaf = 0u; rq.cand_leaf_idx = 0u;
    rq.comm_type = 0u; rq.comm_t = tMax; rq.comm_bary = vec2(0.0); rq.comm_front = true;
    rq.comm_prim = 0u; rq.comm_geom = 0u; rq.comm_inst_leaf = 0u; rq.comm_leaf_idx = 0u;
    if (tlas_bda == 0ul || tMax < tMin) return;
    _SmRtHdrRef hdr = _SmRtHdrRef(tlas_bda);
    if (hdr.h.magic != 0x534D5254u || hdr.h.active_leaf_count == 0u || hdr.h.root_node_idx == 0xFFFFFFFFu) return;
    rq.tlas_nodes_bda  = tlas_bda + uint64_t(hdr.h.nodes_offset);
    rq.tlas_leaves_bda = tlas_bda + uint64_t(hdr.h.leaves_offset);
    rq.tlas_stack[0] = hdr.h.root_node_idx;
    rq.tlas_sp = 1;
    rq.done = 0u;
}

void rayQueryTerminateEXT(inout SmRayQuery rq) { rq.done = 1u; rq.tlas_sp = 0; rq.blas_sp = 0; }

void rayQueryConfirmIntersectionEXT(inout SmRayQuery rq) {
    rq.comm_type            = gl_RayQueryCommittedIntersectionTriangleEXT;
    rq.comm_t               = rq.cand_t;
    rq.comm_bary            = rq.cand_bary;
    rq.comm_front           = rq.cand_front;
    rq.comm_prim            = rq.cand_prim;
    rq.comm_geom            = rq.cand_geom;
    rq.comm_inst_leaf       = rq.cand_inst_leaf;
    rq.comm_leaf_idx        = rq.cand_leaf_idx;
    rq.comm_blas_leaves_bda = rq.cand_blas_leaves_bda;
    rq.t_max                = rq.cand_t;
    if ((rq.ray_flags & gl_RayFlagsTerminateOnFirstHitEXT) != 0u) rq.done = 1u;
}

void rayQueryGenerateIntersectionEXT(inout SmRayQuery rq, float tHit) {
    if (tHit >= rq.t_min && tHit <= rq.t_max) {
        rq.comm_type            = gl_RayQueryCommittedIntersectionGeneratedEXT;
        rq.comm_t               = tHit;
        rq.comm_bary            = vec2(0.0);
        rq.comm_front           = true;
        rq.comm_prim            = rq.cand_prim;
        rq.comm_geom            = rq.cand_geom;
        rq.comm_inst_leaf       = rq.cand_inst_leaf;
        rq.comm_leaf_idx        = rq.cand_leaf_idx;
        rq.comm_blas_leaves_bda = rq.cand_blas_leaves_bda;
        rq.t_max                = tHit;
        if ((rq.ray_flags & gl_RayFlagsTerminateOnFirstHitEXT) != 0u) rq.done = 1u;
    }
}

bool rayQueryProceedEXT(inout SmRayQuery rq) {
    if (rq.done != 0u) return false;
    _SmRtNodeRef tnodes  = _SmRtNodeRef(rq.tlas_nodes_bda);
    _SmRtInstRef tleaves = _SmRtInstRef(rq.tlas_leaves_bda);

    while (rq.done == 0u) {
        if (rq.in_blas != 0u) {
            if (rq.blas_sp <= 0) { rq.in_blas = 0u; continue; }
            uint idx = rq.blas_stack[--rq.blas_sp];
            if ((idx & 0x80000000u) != 0u) {
                uint lid = idx & 0x7FFFFFFFu;
                _SmRtTriRef bleaves = _SmRtTriRef(rq.cur_blas_leaves_bda);
                _SmRtTriLeaf lf = bleaves.d[lid];
                if (lf.is_active == 0u) continue;
                _SmRtInstLeaf inst = tleaves.d[rq.cur_inst_leaf];
                uint iflags = inst.sbt_off_and_flags >> 24u;
                bool is_opaque = ((lf.geom_id_and_flags & (1u << 28u)) != 0u);
                if ((iflags & 4u) != 0u) is_opaque = true;
                else if ((iflags & 8u) != 0u) is_opaque = false;
                if ((rq.ray_flags & gl_RayFlagsOpaqueEXT) != 0u) is_opaque = true;
                else if ((rq.ray_flags & gl_RayFlagsNoOpaqueEXT) != 0u) is_opaque = false;
                uint64_t omm_bda = packUint2x32(uvec2(lf.omm_lo, lf.omm_hi));
                bool has_omm = (omm_bda != 0ul) && ((iflags & 16u) == 0u);
                if (!has_omm) {
                    if (is_opaque && (rq.ray_flags & gl_RayFlagsCullOpaqueEXT) != 0u) continue;
                    if (!is_opaque && (rq.ray_flags & gl_RayFlagsCullNoOpaqueEXT) != 0u) continue;
                }

                if (lf.prim_type == 0u) {
                    if ((rq.ray_flags & gl_RayFlagsSkipTrianglesEXT) != 0u) continue;
                    // Watertight Moller-Trumbore
                    vec3 h = cross(rq.o_dir, lf.e2);
                    float det = dot(lf.e1, h);
                    if (abs(det) < 1e-20) continue;
                    bool front = (det < 0.0);
                    if ((iflags & 2u) != 0u) front = !front;
                    if ((iflags & 1u) == 0u) {
                        if (!front && (rq.ray_flags & gl_RayFlagsCullBackFacingTrianglesEXT) != 0u) continue;
                        if ( front && (rq.ray_flags & gl_RayFlagsCullFrontFacingTrianglesEXT) != 0u) continue;
                    }
                    float inv_det = 1.0 / det;
                    vec3 s = rq.o_orig - lf.v0;
                    float u = dot(s, h) * inv_det;
                    if (u < 0.0 || u > 1.0) continue;
                    vec3 q = cross(s, lf.e1);
                    float v = dot(rq.o_dir, q) * inv_det;
                    if (v < 0.0 || u + v > 1.0) continue;
                    float t = dot(lf.e2, q) * inv_det;
                    if (t < rq.t_min || t > rq.t_max) continue;

                    bool hit_opaque = is_opaque;
                    if (has_omm) {
                        uint om = _sm_omm_eval(omm_bda, lf.omm_tri_idx, vec2(u, v), rq.ray_flags, iflags, is_opaque);
                        if (om == 0u) continue;
                        hit_opaque = (om == 1u);
                        if ((rq.ray_flags & gl_RayFlagsOpaqueEXT) != 0u) hit_opaque = true;
                        else if ((rq.ray_flags & gl_RayFlagsNoOpaqueEXT) != 0u) hit_opaque = false;
                        if (hit_opaque && (rq.ray_flags & gl_RayFlagsCullOpaqueEXT) != 0u) continue;
                        if (!hit_opaque && (rq.ray_flags & gl_RayFlagsCullNoOpaqueEXT) != 0u) continue;
                    }

                    if (hit_opaque) {
                        rq.comm_type            = gl_RayQueryCommittedIntersectionTriangleEXT;
                        rq.comm_t               = t;
                        rq.comm_bary            = vec2(u, v);
                        rq.comm_front           = front;
                        rq.comm_prim            = lf.primitive_id;
                        rq.comm_geom            = lf.geom_id_and_flags & 0x0FFFFFFFu;
                        rq.comm_inst_leaf       = rq.cur_inst_leaf;
                        rq.comm_leaf_idx        = lid;
                        rq.comm_blas_leaves_bda = rq.cur_blas_leaves_bda;
                        rq.t_max                = t;
                        if ((rq.ray_flags & gl_RayFlagsTerminateOnFirstHitEXT) != 0u) {
                            rq.done = 1u;
                            return false;
                        }
                    } else {
                        rq.cand_type            = gl_RayQueryCandidateIntersectionTriangleEXT;
                        rq.cand_t               = t;
                        rq.cand_bary            = vec2(u, v);
                        rq.cand_front           = front;
                        rq.cand_prim            = lf.primitive_id;
                        rq.cand_geom            = lf.geom_id_and_flags & 0x0FFFFFFFu;
                        rq.cand_inst_leaf       = rq.cur_inst_leaf;
                        rq.cand_leaf_idx        = lid;
                        rq.cand_blas_leaves_bda = rq.cur_blas_leaves_bda;
                        return true;
                    }
                } else {
                    if ((rq.ray_flags & gl_RayFlagsSkipAABBEXT) != 0u) continue;
                    float th;
                    if (_sm_aabb_hit(lf.v0, lf.e1, rq.o_orig, rq.o_inv_dir, rq.t_min, rq.t_max, th)) {
                        rq.cand_type            = gl_RayQueryCandidateIntersectionAABBEXT;
                        rq.cand_t               = th;
                        rq.cand_bary            = vec2(0.0);
                        rq.cand_front           = true;
                        rq.cand_prim            = lf.primitive_id;
                        rq.cand_geom            = lf.geom_id_and_flags & 0x0FFFFFFFu;
                        rq.cand_inst_leaf       = rq.cur_inst_leaf;
                        rq.cand_leaf_idx        = lid;
                        rq.cand_blas_leaves_bda = rq.cur_blas_leaves_bda;
                        return true;
                    }
                }
            } else {
                _SmRtNodeRef bnodes = _SmRtNodeRef(rq.cur_blas_nodes_bda);
                _SmRtBvh2Node nd = bnodes.d[idx];
                float tl = 0.0, tr = 0.0;
                bool hl = (nd.left_child  != 0xFFFFFFFFu) && _sm_aabb_hit(nd.lmin, nd.lmax, rq.o_orig, rq.o_inv_dir, rq.t_min, rq.t_max, tl);
                bool hr = (nd.right_child != 0xFFFFFFFFu) && _sm_aabb_hit(nd.rmin, nd.rmax, rq.o_orig, rq.o_inv_dir, rq.t_min, rq.t_max, tr);
                if (hl && hr) {
                    if (tl < tr) {
                        if (rq.blas_sp < 31) rq.blas_stack[rq.blas_sp++] = nd.right_child;
                        if (rq.blas_sp < 32) rq.blas_stack[rq.blas_sp++] = nd.left_child;
                    } else {
                        if (rq.blas_sp < 31) rq.blas_stack[rq.blas_sp++] = nd.left_child;
                        if (rq.blas_sp < 32) rq.blas_stack[rq.blas_sp++] = nd.right_child;
                    }
                } else if (hl) {
                    if (rq.blas_sp < 32) rq.blas_stack[rq.blas_sp++] = nd.left_child;
                } else if (hr) {
                    if (rq.blas_sp < 32) rq.blas_stack[rq.blas_sp++] = nd.right_child;
                }
            }
            continue;
        }

        if (rq.tlas_sp <= 0) { rq.done = 1u; return false; }
        uint tidx = rq.tlas_stack[--rq.tlas_sp];
        if ((tidx & 0x80000000u) != 0u) {
            uint ilid = tidx & 0x7FFFFFFFu;
            _SmRtInstLeaf inst = tleaves.d[ilid];
            if (inst.is_active == 0u || inst.blas_bda == 0ul) continue;
            uint imask = inst.custom_idx_and_mask >> 24u;
            if ((imask & rq.cull_mask) == 0u) continue;
            _SmRtHdrRef bhdr = _SmRtHdrRef(inst.blas_bda);
            if (bhdr.h.magic != 0x534D5254u || bhdr.h.active_leaf_count == 0u || bhdr.h.root_node_idx == 0xFFFFFFFFu) continue;
            rq.cur_inst_leaf = ilid;
            rq.cur_blas_nodes_bda  = inst.blas_bda + uint64_t(bhdr.h.nodes_offset);
            rq.cur_blas_leaves_bda = inst.blas_bda + uint64_t(bhdr.h.leaves_offset);
            rq.o_orig = vec3(dot(inst.inv_row0, vec4(rq.w_orig, 1.0)),
                             dot(inst.inv_row1, vec4(rq.w_orig, 1.0)),
                             dot(inst.inv_row2, vec4(rq.w_orig, 1.0)));
            rq.o_dir  = vec3(dot(inst.inv_row0.xyz, rq.w_dir),
                             dot(inst.inv_row1.xyz, rq.w_dir),
                             dot(inst.inv_row2.xyz, rq.w_dir));
            rq.o_inv_dir = _sm_safe_rcp3(rq.o_dir);
            rq.blas_stack[0] = bhdr.h.root_node_idx;
            rq.blas_sp = 1;
            rq.in_blas = 1u;
        } else {
            _SmRtBvh2Node nd = tnodes.d[tidx];
            float tl = 0.0, tr = 0.0;
            bool hl = (nd.left_child  != 0xFFFFFFFFu) && _sm_aabb_hit(nd.lmin, nd.lmax, rq.w_orig, rq.w_inv_dir, rq.t_min, rq.t_max, tl);
            bool hr = (nd.right_child != 0xFFFFFFFFu) && _sm_aabb_hit(nd.rmin, nd.rmax, rq.w_orig, rq.w_inv_dir, rq.t_min, rq.t_max, tr);
            if (hl && hr) {
                if (tl < tr) {
                    if (rq.tlas_sp < 31) rq.tlas_stack[rq.tlas_sp++] = nd.right_child;
                    if (rq.tlas_sp < 32) rq.tlas_stack[rq.tlas_sp++] = nd.left_child;
                } else {
                    if (rq.tlas_sp < 31) rq.tlas_stack[rq.tlas_sp++] = nd.left_child;
                    if (rq.tlas_sp < 32) rq.tlas_stack[rq.tlas_sp++] = nd.right_child;
                }
            } else if (hl) {
                if (rq.tlas_sp < 32) rq.tlas_stack[rq.tlas_sp++] = nd.left_child;
            } else if (hr) {
                if (rq.tlas_sp < 32) rq.tlas_stack[rq.tlas_sp++] = nd.right_child;
            }
        }
    }
    return false;
}

uint  rayQueryGetIntersectionTypeEXT(SmRayQuery rq, bool committed) { return committed ? rq.comm_type : rq.cand_type; }
float rayQueryGetIntersectionTEXT(SmRayQuery rq, bool committed) { return committed ? rq.comm_t : rq.cand_t; }
vec2  rayQueryGetIntersectionBarycentricsEXT(SmRayQuery rq, bool committed) { return committed ? rq.comm_bary : rq.cand_bary; }
bool  rayQueryGetIntersectionFrontFaceEXT(SmRayQuery rq, bool committed) { return committed ? rq.comm_front : rq.cand_front; }
int   rayQueryGetIntersectionPrimitiveIndexEXT(SmRayQuery rq, bool committed) { return int(committed ? rq.comm_prim : rq.cand_prim); }
int   rayQueryGetIntersectionGeometryIndexEXT(SmRayQuery rq, bool committed) { return int(committed ? rq.comm_geom : rq.cand_geom); }
int   rayQueryGetIntersectionInstanceIdEXT(SmRayQuery rq, bool committed) {
    if (rq.tlas_leaves_bda == 0ul) return 0;
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    return int(tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf].instance_id);
}
int   rayQueryGetIntersectionInstanceCustomIndexEXT(SmRayQuery rq, bool committed) {
    if (rq.tlas_leaves_bda == 0ul) return 0;
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    return int(tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf].custom_idx_and_mask & 0x00FFFFFFu);
}
uint  rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(SmRayQuery rq, bool committed) {
    if (rq.tlas_leaves_bda == 0ul) return 0u;
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    return tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf].sbt_off_and_flags & 0x00FFFFFFu;
}
mat4x3 rayQueryGetIntersectionObjectToWorldEXT(SmRayQuery rq, bool committed) {
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    _SmRtInstLeaf inst = tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf];
    return mat4x3(
        vec3(inst.otw_row0.x, inst.otw_row1.x, inst.otw_row2.x),
        vec3(inst.otw_row0.y, inst.otw_row1.y, inst.otw_row2.y),
        vec3(inst.otw_row0.z, inst.otw_row1.z, inst.otw_row2.z),
        vec3(inst.otw_row0.w, inst.otw_row1.w, inst.otw_row2.w)
    );
}
mat4x3 rayQueryGetIntersectionWorldToObjectEXT(SmRayQuery rq, bool committed) {
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    _SmRtInstLeaf inst = tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf];
    return mat4x3(
        vec3(inst.inv_row0.x, inst.inv_row1.x, inst.inv_row2.x),
        vec3(inst.inv_row0.y, inst.inv_row1.y, inst.inv_row2.y),
        vec3(inst.inv_row0.z, inst.inv_row1.z, inst.inv_row2.z),
        vec3(inst.inv_row0.w, inst.inv_row1.w, inst.inv_row2.w)
    );
}
vec3  rayQueryGetIntersectionObjectRayOriginEXT(SmRayQuery rq, bool committed) {
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    _SmRtInstLeaf inst = tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf];
    return vec3(dot(inst.inv_row0, vec4(rq.w_orig, 1.0)),
                dot(inst.inv_row1, vec4(rq.w_orig, 1.0)),
                dot(inst.inv_row2, vec4(rq.w_orig, 1.0)));
}
vec3  rayQueryGetIntersectionObjectRayDirectionEXT(SmRayQuery rq, bool committed) {
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    _SmRtInstLeaf inst = tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf];
    return vec3(dot(inst.inv_row0.xyz, rq.w_dir),
                dot(inst.inv_row1.xyz, rq.w_dir),
                dot(inst.inv_row2.xyz, rq.w_dir));
}
vec3[3] _sm_rq_pos_fetch_impl(SmRayQuery rq, bool committed) {
    uint64_t bda = committed ? rq.comm_blas_leaves_bda : rq.cand_blas_leaves_bda;
    if (bda == 0ul) return vec3[3](vec3(0.0), vec3(0.0), vec3(0.0));
    _SmRtTriLeaf lf = _SmRtTriRef(bda).d[committed ? rq.comm_leaf_idx : rq.cand_leaf_idx];
    return vec3[3](lf.v0, lf.v0 + lf.e1, lf.v0 + lf.e2);
}
void rayQueryGetIntersectionTriangleVertexPositionsEXT(SmRayQuery rq, bool committed, out vec3 positions[3]) {
    positions = _sm_rq_pos_fetch_impl(rq, committed);
}
vec3[3] _sm_rq_pos_fetch(SmRayQuery rq, uint isect) {
    return _sm_rq_pos_fetch_impl(rq, isect != 0u);
}
vec3[3] _sm_rq_pos_fetch(SmRayQuery rq, int isect) {
    return _sm_rq_pos_fetch_impl(rq, isect != 0);
}
float rayQueryGetRayTMinEXT(SmRayQuery rq) { return rq.t_min; }
uint  rayQueryGetRayFlagsEXT(SmRayQuery rq) { return rq.ray_flags; }
vec3  rayQueryGetWorldRayOriginEXT(SmRayQuery rq) { return rq.w_orig; }
vec3  rayQueryGetWorldRayDirectionEXT(SmRayQuery rq) { return rq.w_dir; }
uint64_t _sm_as_to_u64(uint64_t v) { return v; }
uint64_t _sm_as_to_u64(uvec2 v) { return packUint2x32(v); }
// === End SMRast-RT Pure-Compute Software RayQuery Engine ===
)SMRT";

bool sm_spirv_uses_ray_query(const uint32_t* words, size_t word_count) {
    if (!words || word_count < 5 || words[0] != 0x07230203u) return false;
    size_t i = 5;
    while (i < word_count) {
        uint32_t w = words[i];
        uint32_t op = w & 0xFFFFu;
        uint32_t wc = w >> 16u;
        if (wc == 0 || i + wc > word_count) break;
        // OpCapability (17): RayQueryProvisionalKHR=4471, RayQueryKHR=4472, RayTraversalPrimitiveCullingKHR=4478,
        // RayTracingKHR=4479, RayTracingPositionFetchKHR=5336, RayQueryPositionFetchKHR=5391
        if (op == 17u && wc >= 2u && (words[i + 1] == 4471u || words[i + 1] == 4472u ||
                                      words[i + 1] == 4478u || words[i + 1] == 4479u ||
                                      words[i + 1] == 5336u || words[i + 1] == 5391u))
            return true;
        if (op == 54u) break;
        i += wc;
    }
    return false;
}

static std::string sm_strip_dummy_fn_def(const std::string& glsl, const std::string& fn_prefix) {
    std::string s = glsl;
    size_t pos = 0;
    while ((pos = s.find(fn_prefix, pos)) != std::string::npos) {
        size_t ls = s.rfind('\n', pos);
        ls = (ls == std::string::npos) ? 0 : ls + 1;
        // Check if this is a function definition (line ends with ')' followed by '{')
        size_t open_p = s.find('(', pos);
        if (open_p == std::string::npos) { pos += fn_prefix.size(); continue; }
        size_t close_p = s.find(')', open_p);
        if (close_p == std::string::npos) { pos += fn_prefix.size(); continue; }
        size_t brace = s.find_first_not_of(" \t\r\n", close_p + 1);
        if (brace != std::string::npos && s[brace] == '{') {
            int depth = 1;
            size_t k = brace + 1;
            while (k < s.size() && depth > 0) {
                if (s[k] == '{') depth++;
                else if (s[k] == '}') depth--;
                k++;
            }
            s.erase(ls, k - ls);
            pos = ls;
            continue;
        }
        pos = close_p + 1;
    }
    return s;
}

static std::string sm_rewrite_ray_query_glsl(const std::string& glsl_in) {
    std::string s = glsl_in;
    // Strip ray_query / ray_tracing extension lines & primitive_culling qualifier
    s = std::regex_replace(s, std::regex(R"(#extension\s+GL_EXT_ray_query\s*:\s*\w+\s*\n?)"), "");
    s = std::regex_replace(s, std::regex(R"(#extension\s+GL_EXT_ray_tracing\s*:\s*\w+\s*\n?)"), "");
    s = std::regex_replace(s, std::regex(R"(#extension\s+GL_EXT_ray_flags_primitive_culling\s*:\s*\w+\s*\n?)"), "");
    s = std::regex_replace(s, std::regex(R"(layout\s*\(\s*primitive_culling\s*\)\s*;\s*\n?)"), "");
    s = std::regex_replace(s, std::regex(R"(#extension\s+GL_EXT_ray_tracing_position_fetch\s*:\s*\w+\s*\n?)"), "");
    s = std::regex_replace(s, std::regex(R"(#extension\s+GL_EXT_opacity_micromap\s*:\s*\w+\s*\n?)"), "");

    // Strip any synthetic _sm_rq_pos_fetch dummy definition emitted from SPIR-V preprocessor
    s = sm_strip_dummy_fn_def(s, "_sm_rq_pos_fetch(");

    std::vector<std::string> as_names;
    std::regex as_decl_re(R"(layout\s*\(([^)]*)\)\s*uniform\s+accelerationStructureEXT\s+([A-Za-z_][A-Za-z0-9_]*)(\s*\[[^\]]*\])?\s*;)");
    std::smatch m;
    std::string out;
    auto it = s.cbegin();
    int blk_idx = 0;
    while (std::regex_search(it, s.cend(), m, as_decl_re)) {
        out.append(it, m[0].first);
        std::string lay = m[1].str();
        std::string name = m[2].str();
        std::string arr = m[3].matched ? m[3].str() : "";
        as_names.push_back(name);
        out += "layout(" + lay + ", scalar) readonly buffer _sm_as_blk_" + std::to_string(blk_idx++) +
               " { uint64_t bda; } " + name + arr + ";";
        it = m[0].second;
    }
    out.append(it, s.cend());
    s = std::move(out);

    // Handle DX12 / vkd3d-proton OpConvertUToAccelerationStructureKHR: accelerationStructureEXT(uvec2 / uint64_t)
    s = std::regex_replace(s, std::regex(R"(\baccelerationStructureEXT\s*\()"), "_sm_as_to_u64(");
    // Replace any remaining accelerationStructureEXT variable/param type with uint64_t
    s = std::regex_replace(s, std::regex(R"(\baccelerationStructureEXT\b)"), "uint64_t");

    // Replace rayQueryEXT type with SmRayQuery
    s = std::regex_replace(s, std::regex(R"(\brayQueryEXT\b)"), "SmRayQuery");

    // Rewrite rayQueryInitializeEXT(rq, AS_EXPR, ...) -> rayQueryInitializeEXT(rq, (AS_EXPR).bda, ...)
    // Skip .bda if AS_EXPR is already a 64-bit BDA via _sm_as_to_u64(...) or a local uint64_t variable!
    size_t pos = 0;
    const std::string call_tok = "rayQueryInitializeEXT(";
    while ((pos = s.find(call_tok, pos)) != std::string::npos) {
        size_t start = pos + call_tok.size();
        int depth = 0;
        size_t c1 = std::string::npos, c2 = std::string::npos;
        for (size_t k = start; k < s.size(); ++k) {
            char ch = s[k];
            if (ch == '(' || ch == '[') depth++;
            else if (ch == ')' || ch == ']') {
                if (depth == 0) break;
                depth--;
            } else if (ch == ',' && depth == 0) {
                if (c1 == std::string::npos) c1 = k;
                else { c2 = k; break; }
            }
        }
        if (c1 != std::string::npos && c2 != std::string::npos) {
            std::string arg1 = s.substr(c1 + 1, c2 - c1 - 1);
            bool needs_bda = false;
            if (arg1.find(".bda") == std::string::npos && arg1.find("_sm_as_to_u64(") == std::string::npos) {
                for (const auto& an : as_names) {
                    if (arg1.find(an) != std::string::npos) { needs_bda = true; break; }
                }
            }
            if (needs_bda) {
                std::string repl = "(" + arg1 + ").bda";
                s.replace(c1 + 1, c2 - c1 - 1, repl);
                pos = c1 + 1 + repl.size();
                continue;
            }
        }
        pos = start;
    }

    std::string exts =
        "#extension GL_EXT_buffer_reference : require\n"
        "#extension GL_EXT_buffer_reference2 : require\n"
        "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n"
        "#extension GL_EXT_scalar_block_layout : require\n";
    size_t ins = 0, cur = 0;
    while (cur < s.size()) {
        size_t nl = s.find('\n', cur);
        size_t end = (nl == std::string::npos) ? s.size() : nl + 1;
        std::string line = s.substr(cur, end - cur);
        if (line.rfind("#version", 0) == 0 || line.rfind("#extension", 0) == 0 || line.find_first_not_of(" \t\r\n") == std::string::npos) {
            ins = end;
            cur = end;
        } else {
            break;
        }
    }
    std::string head = s.substr(0, ins);
    head = std::regex_replace(head, std::regex(R"(#version\s+[0-9]+)"), "#version 460");
    if (head.find("#version") == std::string::npos) head = "#version 460\n" + head;
    return head + exts + kSmRayQueryRuntimeGlsl + "\n" + s.substr(ins);
}

bool sm_lower_ray_query_spirv(std::vector<uint32_t>& spv, uint32_t spv_stage_hint) {
    if (!sm_spirv_uses_ray_query(spv.data(), spv.size())) return false;

    std::vector<uint32_t> prep = spv;
    sm_preprocess_rq_posfetch_spirv(prep);

    spvc_context ctx = nullptr;
    spvc_parsed_ir ir = nullptr;
    spvc_compiler comp = nullptr;
    spvc_compiler_options opts = nullptr;
    if (spvc_context_create(&ctx) != SPVC_SUCCESS) return false;
    if (spvc_context_parse_spirv(ctx, prep.data(), prep.size(), &ir) != SPVC_SUCCESS) {
        spvc_context_destroy(ctx);
        return false;
    }
    if (spvc_context_create_compiler(ctx, SPVC_BACKEND_GLSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &comp) != SPVC_SUCCESS) {
        spvc_context_destroy(ctx);
        return false;
    }
    spvc_compiler_create_compiler_options(comp, &opts);
    spvc_compiler_options_set_uint(opts, SPVC_COMPILER_OPTION_GLSL_VERSION, 460);
    spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_ES, SPVC_FALSE);
    spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_VULKAN_SEMANTICS, SPVC_TRUE);
    spvc_compiler_install_compiler_options(comp, opts);

    const char* glsl_cstr = nullptr;
    if (spvc_compiler_compile(comp, &glsl_cstr) != SPVC_SUCCESS || !glsl_cstr) {
        fprintf(stderr, "[SMRast-RT] SPIRV-Cross failed to decompile RayQuery shader: %s\n",
                spvc_context_get_last_error_string(ctx));
        spvc_context_destroy(ctx);
        return false;
    }
    std::string lowered = sm_rewrite_ray_query_glsl(glsl_cstr);
    spvc_context_destroy(ctx);

    std::vector<uint32_t> out_spv;
    std::string err;
    static std::atomic<uint32_t> s_rq_ok{0}, s_rq_fail{0};
    static const bool kRtDbgRq = (sm_config().rt_dbg);
    if (!sm_compile_glsl_stage_to_spv(lowered, spv_stage_hint, "rt_rq", out_spv, err)) {
        uint32_t fid = s_rq_fail.fetch_add(1, std::memory_order_relaxed);
        fprintf(stderr, "[SMRast-RT] Failed to recompile lowered RayQuery GLSL (#%u stage=%u): %s\n",
                fid, spv_stage_hint, err.c_str());
        if (kRtDbgRq && fid < 4u) {
            std::ofstream df("/tmp/smrast_rt_fail_" + std::to_string(fid) + ".glsl");
            if (df) df << lowered;
        }
        return false;
    }
    uint32_t oid = s_rq_ok.fetch_add(1, std::memory_order_relaxed);
    if (kRtDbgRq && (oid < 20u || (oid % 25u) == 0u)) {
        fprintf(stderr, "[SMRast-RT] Lowered RayQuery shader #%u OK (stage=%u, in=%zu words -> out=%zu words)\n",
                oid, spv_stage_hint, spv.size(), out_spv.size());
    }
    spv = std::move(out_spv);
    return true;
}

// ----------------------------------------------------------------------------
// VK_KHR_ray_tracing_pipeline + PositionFetch + OMM + SER (Uber-Compute Lowering!)
// ----------------------------------------------------------------------------
static std::string sm_rt_replace_ident(const std::string& s, const std::string& from, const std::string& to) {
    if (s.find(from) == std::string::npos) return s;
    std::string out;
    out.reserve(s.size() + 64);
    auto is_id = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
    size_t pos = 0;
    while (pos < s.size()) {
        size_t f = s.find(from, pos);
        if (f == std::string::npos) { out.append(s, pos, std::string::npos); break; }
        bool left_ok  = (f == 0 || !is_id(s[f - 1]));
        bool right_ok = (f + from.size() >= s.size() || !is_id(s[f + from.size()]));
        if (left_ok && right_ok) {
            out.append(s, pos, f - pos);
            out.append(to);
            pos = f + from.size();
        } else {
            out.append(s, pos, f - pos + 1);
            pos = f + 1;
        }
    }
    return out;
}

static bool sm_rt_decompile_stage(const std::vector<uint32_t>& raw_spv, std::string& out_glsl,
                                  std::unordered_map<uint32_t, int>& out_var_to_loc) {
    std::vector<uint32_t> spv = raw_spv;
    // Record SPIR-V Location decorations on payload/callable variables before preprocessing
    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        if (op == 71u && wc >= 4u && spv[i + 2] == 30u) { // OpDecorate %id Location loc
            out_var_to_loc[spv[i + 1]] = (int)spv[i + 3];
        }
        i += wc;
    }
    sm_preprocess_rq_posfetch_spirv(spv);
    sm_preprocess_ser_spirv(spv);

    spvc_context ctx = nullptr;
    spvc_parsed_ir ir = nullptr;
    spvc_compiler comp = nullptr;
    spvc_compiler_options opts = nullptr;
    if (spvc_context_create(&ctx) != SPVC_SUCCESS) return false;
    if (spvc_context_parse_spirv(ctx, spv.data(), spv.size(), &ir) != SPVC_SUCCESS) {
        spvc_context_destroy(ctx);
        return false;
    }
    if (spvc_context_create_compiler(ctx, SPVC_BACKEND_GLSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &comp) != SPVC_SUCCESS) {
        spvc_context_destroy(ctx);
        return false;
    }
    spvc_compiler_create_compiler_options(comp, &opts);
    spvc_compiler_options_set_uint(opts, SPVC_COMPILER_OPTION_GLSL_VERSION, 460);
    spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_ES, SPVC_FALSE);
    spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_VULKAN_SEMANTICS, SPVC_TRUE);
    spvc_compiler_install_compiler_options(comp, opts);
    const char* glsl_cstr = nullptr;
    bool ok = (spvc_compiler_compile(comp, &glsl_cstr) == SPVC_SUCCESS && glsl_cstr != nullptr);
    if (ok) out_glsl = glsl_cstr;
    else fprintf(stderr, "[SMRast-RT] SPIRV-Cross RT stage decompile failed: %s\n", spvc_context_get_last_error_string(ctx));
    spvc_context_destroy(ctx);
    return ok;
}

static std::vector<std::string> sm_split_call_args(const std::string& inner) {
    std::vector<std::string> out;
    int d = 0;
    size_t st = 0;
    for (size_t i = 0; i < inner.size(); ++i) {
        char c = inner[i];
        if (c == '(' || c == '[' || c == '{') d++;
        else if (c == ')' || c == ']' || c == '}') d--;
        else if (c == ',' && d == 0) {
            std::string a = inner.substr(st, i - st);
            size_t b = a.find_first_not_of(" \t\r\n");
            size_t e = a.find_last_not_of(" \t\r\n");
            out.push_back((b == std::string::npos) ? "" : a.substr(b, e - b + 1));
            st = i + 1;
        }
    }
    std::string a = inner.substr(st);
    size_t b = a.find_first_not_of(" \t\r\n");
    size_t e = a.find_last_not_of(" \t\r\n");
    if (b != std::string::npos) out.push_back(a.substr(b, e - b + 1));
    return out;
}

// Rewrites `traceRayEXT(tlas, flags, mask, sbtOff, sbtStride, missIdx, orig, tmin, dir, tmax, payLoc)`
// and `_sm_ho_trace_ray__p<id>_<k>(hObj, tlas, flags, mask, sbtOff, sbtStride, missIdx, orig, tmin, dir, tmax)`
// and `_sm_ho_*_<k>(...)` into clean runtime calls!
static std::string sm_rewrite_rt_calls(const std::string& body, const std::unordered_map<uint32_t, int>& var_to_loc) {
    std::string s = body;
    // Helper to wrap `as_arg` with `.bda` at arg index `as_idx`
    auto fix_as_arg = [&](const std::string& tok, size_t as_idx, const std::string& repl_name, int extra_pay_loc = -1) {
        size_t pos = 0;
        while ((pos = s.find(tok, pos)) != std::string::npos) {
            size_t lp = pos + tok.size();
            int d = 1;
            size_t k = lp;
            while (k < s.size() && d > 0) {
                if (s[k] == '(') d++;
                else if (s[k] == ')') d--;
                k++;
            }
            if (d != 0) break;
            auto args = sm_split_call_args(s.substr(lp, k - lp - 1));
            if (as_idx < args.size() && args[as_idx].find(".bda") == std::string::npos) {
                args[as_idx] = "(" + args[as_idx] + ").bda";
            }
            std::string call = repl_name + "(";
            for (size_t i = 0; i < args.size(); ++i) {
                if (i) call += ", ";
                call += args[i];
            }
            if (extra_pay_loc >= 0) {
                if (!args.empty()) call += ", ";
                call += std::to_string(extra_pay_loc);
            }
            call += ")";
            s.replace(pos, k - pos, call);
            pos += call.size();
        }
    };
    fix_as_arg("traceRayEXT(", 0u, "_sm_trace_ray");

    // Rewrite every synthetic `_sm_ho_<op>[_+p<id>]_<idx>(` call!
    // Note: SPIRV-Cross sanitizes double underscores `__` -> `_`, so match `_+p(\d+)`!
    std::regex re_ho_call(R"(\b(_sm_ho_[a-z_]+?)(?:_+p(\d+))?_(\d+)\s*\()");
    std::smatch m;
    std::string out;
    auto it = s.cbegin();
    while (std::regex_search(it, s.cend(), m, re_ho_call)) {
        out.append(it, m[0].first);
        std::string base = m[1].str();
        int pay_loc = -1;
        if (m[2].matched) {
            uint32_t vid = (uint32_t)std::stoul(m[2].str());
            auto vit = var_to_loc.find(vid);
            pay_loc = (vit != var_to_loc.end()) ? vit->second : 0;
        }
        // Parse arguments up to matching ')'
        size_t lp = (size_t)(m[0].second - s.cbegin());
        int d = 1;
        size_t k = lp;
        while (k < s.size() && d > 0) {
            if (s[k] == '(') d++;
            else if (s[k] == ')') d--;
            k++;
        }
        auto args = sm_split_call_args(s.substr(lp, k - lp - 1));
        if (base == "_sm_ho_trace_ray" && args.size() >= 11u) {
            if (args[1].find(".bda") == std::string::npos) args[1] = "(" + args[1] + ").bda";
            out += "_sm_ho_trace_ray(" + args[0] + ", " + args[1] + ", " + args[2] + ", " + args[3] + ", " +
                   args[4] + ", " + args[5] + ", " + args[6] + ", " + args[7] + ", " + args[8] + ", " +
                   args[9] + ", " + args[10] + ", " + std::to_string(std::max(0, pay_loc)) + ")";
        } else if (base == "_sm_ho_record_hit" && args.size() >= 10u) {
            if (args[1].find(".bda") == std::string::npos) args[1] = "(" + args[1] + ").bda";
            out += "_sm_ho_record_hit(" + args[0] + ", " + args[1] + ", " + args[2] + ", " + args[3] + ", " +
                   args[4] + ", " + args[5] + ", " + args[6] + ", " + args[7] + ", " + args[8] + ", " +
                   args[9] + ")";
        } else if (base == "_sm_ho_exec" && args.size() >= 1u) {
            out += "_sm_ho_exec(" + args[0] + ", " + std::to_string(std::max(0, pay_loc)) + ")";
        } else if (base == "_sm_ho_reorder") {
            out += "_sm_ho_reorder(" + (args.empty() ? "" : args[0]) + ")";
        } else if (base == "_sm_ho_reorder_hint") {
            out += "/* reorderThreadNV(hint) */";
        } else {
            out += base + "(";
            for (size_t i = 0; i < args.size(); ++i) { if (i) out += ", "; out += args[i]; }
            out += ")";
        }
        it = s.cbegin() + k;
    }
    out.append(it, s.cend());
    return out;
}

static bool sm_compile_rt_uber_pipeline(SmDevice* dev, const VkRayTracingPipelineCreateInfoKHR& ci, SmPipeline* sp) {
    if (!sm_rt_ensure_pipelines(dev)) return false;
    auto* pl = sp->layout;
    if (!pl) return false;

    // Create compute pipeline layout = [app_dsls..., rt_params_dsl]
    auto dsls = pl->app_dsls;
    sp->rt_set_index = (uint32_t)dsls.size();
    dsls.push_back(dev->rt.rt_params_dsl);
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)dsls.size(), dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    if (dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &sp->rt_comp_layout) != VK_SUCCESS) return false;

    struct StageInfo {
        VkShaderStageFlagBits stage;
        std::string fn_name;
        std::string body;
        std::string sbt_rec_decl;
        std::string sbt_rec_type;
        std::string sbt_rec_inst;
        bool has_sbt_rec = false;
    };
    std::vector<StageInfo> stages(ci.stageCount);
    std::unordered_map<std::string, std::string> shared_descs; // "set:binding" -> decl line (deduplicated!)
    std::vector<std::string> shared_desc_order;
    std::unordered_map<std::string, std::string> shared_structs; // struct name -> full def
    std::vector<std::string> shared_struct_order;
    std::unordered_map<int, std::pair<std::string, std::string>> payloads; // loc -> (type, global_name)
    std::unordered_map<int, std::pair<std::string, std::string>> callables;
    std::string hit_attr_type = "vec2";
    std::string push_const_decl;
    std::set<std::string> extra_exts;

    auto add_desc = [&](const std::string& key, const std::string& decl) {
        if (shared_descs.find(key) == shared_descs.end()) {
            shared_descs[key] = decl;
            shared_desc_order.push_back(key);
        }
    };

    for (uint32_t si = 0; si < ci.stageCount; ++si) {
        const auto& st = ci.pStages[si];
        auto* mod = reinterpret_cast<SmShaderModule*>(st.module);
        if (!mod || mod->spirv.empty()) return false;
        std::string raw_glsl;
        std::unordered_map<uint32_t, int> var_to_loc;
        if (!sm_rt_decompile_stage(mod->spirv, raw_glsl, var_to_loc)) return false;

        stages[si].stage = st.stage;
        stages[si].fn_name = "_sm_stage_" + std::to_string(si);

        // Strip synthetic stub definitions produced by our SPIR-V preprocessors
        raw_glsl = sm_strip_dummy_fn_def(raw_glsl, "_sm_rq_pos_fetch(");
        raw_glsl = sm_strip_dummy_fn_def(raw_glsl, "_sm_ho_");

        // Parse top-level declarations (blocks, structs, payload/attr/callable/shaderRecord, uniforms)
        std::istringstream iss(raw_glsl);
        std::ostringstream fn_body;
        std::string line;
        std::unordered_map<std::string, std::string> local_renames;
        bool in_block = false;
        std::string cur_block, cur_block_kind, cur_block_key;
        int blk_depth = 0;

        auto flush_block = [&]() {
            if (cur_block_kind == "struct") {
                if (cur_block_key != "_SmHitObjStub" && shared_structs.find(cur_block_key) == shared_structs.end()) {
                    shared_structs[cur_block_key] = cur_block;
                    shared_struct_order.push_back(cur_block_key);
                }
            } else if (cur_block_kind == "push") {
                if (push_const_decl.empty()) push_const_decl = cur_block;
            } else if (cur_block_kind == "desc") {
                add_desc(cur_block_key, cur_block);
            } else if (cur_block_kind == "sbt_rec") {
                // Convert `layout(shaderRecordEXT) buffer RecName { ... } [inst];` -> buffer_reference!
                size_t lb = cur_block.find('{');
                size_t rb = cur_block.rfind('}');
                if (lb != std::string::npos && rb != std::string::npos) {
                    std::string fields = cur_block.substr(lb, rb - lb + 1);
                    std::string tail = cur_block.substr(rb + 1);
                    size_t semi = tail.find(';');
                    if (semi != std::string::npos) tail = tail.substr(0, semi);
                    size_t tb = tail.find_first_not_of(" \t\r\n");
                    size_t te = tail.find_last_not_of(" \t\r\n");
                    std::string inst = (tb == std::string::npos) ? "" : tail.substr(tb, te - tb + 1);
                    std::string rtype = "_SmSbtRec_" + std::to_string(si);
                    stages[si].has_sbt_rec = true;
                    stages[si].sbt_rec_type = rtype;
                    stages[si].sbt_rec_inst = inst;
                    stages[si].sbt_rec_decl = "layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer " +
                                              rtype + " " + fields + ";\n";
                    if (!inst.empty()) {
                        local_renames[inst] = rtype + "(_sm_cur_sbt_rec_bda)";
                    } else {
                        // Anonymous shaderRecordEXT block: rewrite each field name -> _SmSbtRec_N(_sm_cur_sbt_rec_bda).field
                        std::istringstream fiss(cur_block.substr(lb + 1, rb - lb - 1));
                        std::string fl;
                        std::regex re_fld(R"(\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*;)");
                        while (std::getline(fiss, fl)) {
                            std::smatch fm;
                            if (std::regex_search(fl, fm, re_fld)) {
                                local_renames[fm[1].str()] = "(" + rtype + "(_sm_cur_sbt_rec_bda)." + fm[1].str() + ")";
                            }
                        }
                    }
                }
            }
            cur_block.clear(); cur_block_kind.clear(); cur_block_key.clear();
            in_block = false; blk_depth = 0;
        };

        std::regex re_ver(R"(^\s*#version\b.*)");
        std::regex re_ext(R"(^\s*#extension\s+([A-Za-z0-9_]+)\b.*)");
        std::regex re_struct(R"(^\s*struct\s+([A-Za-z_][A-Za-z0-9_]*)\b.*)");
        std::regex re_set_bind(R"(layout\s*\([^)]*set\s*=\s*(\d+)[^)]*binding\s*=\s*(\d+)[^)]*\))");
        std::regex re_as_decl(R"(^\s*layout\s*\(([^)]*)\)\s*uniform\s+accelerationStructureEXT\s+([A-Za-z_][A-Za-z0-9_]*)(\s*\[[^\]]*\])?\s*;)");
        std::regex re_pay(R"(^\s*layout\s*\([^)]*location\s*=\s*(\d+)[^)]*\)\s*rayPayload(?:In)?EXT\s+([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;)");
        std::regex re_call(R"(^\s*layout\s*\([^)]*location\s*=\s*(\d+)[^)]*\)\s*callableData(?:In)?EXT\s+([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;)");
        std::regex re_hattr(R"(^\s*hitAttributeEXT\s+([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;)");

        while (std::getline(iss, line)) {
            if (in_block) {
                cur_block += line + "\n";
                for (char c : line) { if (c == '{') blk_depth++; else if (c == '}') blk_depth--; }
                if (blk_depth <= 0 && line.find(';') != std::string::npos) flush_block();
                continue;
            }
            if (std::regex_match(line, re_ver)) continue;
            std::smatch m;
            if (std::regex_match(line, m, re_ext)) {
                std::string en = m[1].str();
                if (en != "GL_EXT_ray_tracing" && en != "GL_EXT_ray_query" &&
                    en != "GL_EXT_ray_flags_primitive_culling" && en != "GL_EXT_ray_tracing_position_fetch" &&
                    en != "GL_NV_shader_invocation_reorder" && en != "GL_EXT_shader_invocation_reorder" &&
                    en != "GL_EXT_opacity_micromap") {
                    extra_exts.insert(line);
                }
                continue;
            }
            if (std::regex_match(line, m, re_pay)) {
                int loc = std::stoi(m[1].str());
                std::string ty = m[2].str(), nm = m[3].str();
                std::string gname = "_sm_pay_" + std::to_string(loc);
                payloads[loc] = {ty, gname};
                local_renames[nm] = gname;
                continue;
            }
            if (std::regex_match(line, m, re_call)) {
                int loc = std::stoi(m[1].str());
                std::string ty = m[2].str(), nm = m[3].str();
                std::string gname = "_sm_call_" + std::to_string(loc);
                callables[loc] = {ty, gname};
                local_renames[nm] = gname;
                continue;
            }
            if (std::regex_match(line, m, re_hattr)) {
                hit_attr_type = m[1].str();
                local_renames[m[2].str()] = "_sm_hit_attr";
                continue;
            }
            if (std::regex_match(line, m, re_as_decl)) {
                std::string lay = m[1].str(), nm = m[2].str(), arr = m[3].matched ? m[3].str() : "";
                std::smatch sbm;
                std::string key = "as_" + nm;
                if (std::regex_search(line, sbm, re_set_bind)) key = sbm[1].str() + ":" + sbm[2].str();
                std::string decl = "layout(" + lay + ", scalar) readonly buffer _sm_rt_as_" +
                                   std::to_string(shared_desc_order.size()) + " { uint64_t bda; } " + nm + arr + ";\n";
                add_desc(key, decl);
                continue;
            }
            if (std::regex_match(line, m, re_struct)) {
                in_block = true; cur_block_kind = "struct"; cur_block_key = m[1].str();
                cur_block = line + "\n";
                for (char c : line) { if (c == '{') blk_depth++; else if (c == '}') blk_depth--; }
                if (blk_depth <= 0 && line.find('}') != std::string::npos && line.find(';') != std::string::npos) flush_block();
                continue;
            }
            if (line.find("shaderRecordEXT") != std::string::npos) {
                in_block = true; cur_block_kind = "sbt_rec"; cur_block_key = "rec";
                cur_block = line + "\n";
                for (char c : line) { if (c == '{') blk_depth++; else if (c == '}') blk_depth--; }
                if (blk_depth <= 0 && line.find('}') != std::string::npos && line.find(';') != std::string::npos) flush_block();
                continue;
            }
            if (line.find("push_constant") != std::string::npos) {
                in_block = true; cur_block_kind = "push"; cur_block_key = "push";
                cur_block = line + "\n";
                for (char c : line) { if (c == '{') blk_depth++; else if (c == '}') blk_depth--; }
                if (blk_depth <= 0 && line.find('}') != std::string::npos && line.find(';') != std::string::npos) flush_block();
                continue;
            }
            if (std::regex_search(line, m, re_set_bind)) {
                std::string key = m[1].str() + ":" + m[2].str();
                // Single-line uniform (image2D/sampler2D) or multi-line buffer/uniform block
                if (line.find(';') != std::string::npos && line.find('{') == std::string::npos) {
                    add_desc(key, line + "\n");
                } else {
                    in_block = true; cur_block_kind = "desc"; cur_block_key = key;
                    cur_block = line + "\n";
                    for (char c : line) { if (c == '{') blk_depth++; else if (c == '}') blk_depth--; }
                    if (blk_depth <= 0 && line.find('}') != std::string::npos && line.find(';') != std::string::npos) flush_block();
                }
                continue;
            }
            fn_body << line << "\n";
        }

        std::string b = fn_body.str();
        // Replace stage-local renames (payload, callable, hitAttribute, shaderRecord)
        for (const auto& kv : local_renames) b = sm_rt_replace_ident(b, kv.first, kv.second);
        b = sm_rt_replace_ident(b, "_SmHitObjStub", "SmHitObject");
        b = sm_rt_replace_ident(b, "rayQueryEXT", "SmRayQuery");
        b = sm_rt_replace_ident(b, "gl_LaunchIDEXT", "_sm_launch_id");
        b = sm_rt_replace_ident(b, "gl_LaunchSizeEXT", "_sm_launch_size");
        b = sm_rt_replace_ident(b, "gl_WorldRayOriginEXT", "_sm_rt_w_orig");
        b = sm_rt_replace_ident(b, "gl_WorldRayDirectionEXT", "_sm_rt_w_dir");
        b = sm_rt_replace_ident(b, "gl_ObjectRayOriginEXT", "_sm_rt_o_orig");
        b = sm_rt_replace_ident(b, "gl_ObjectRayDirectionEXT", "_sm_rt_o_dir");
        b = sm_rt_replace_ident(b, "gl_RayTminEXT", "_sm_rt_tmin");
        b = sm_rt_replace_ident(b, "gl_RayTmaxEXT", "_sm_rt_tmax");
        b = sm_rt_replace_ident(b, "gl_HitTEXT", "_sm_rt_tmax");
        b = sm_rt_replace_ident(b, "gl_IncomingRayFlagsEXT", "_sm_rt_flags");
        b = sm_rt_replace_ident(b, "gl_InstanceCustomIndexEXT", "_sm_rt_inst_custom");
        b = sm_rt_replace_ident(b, "gl_InstanceID", "_sm_rt_inst_id");
        b = sm_rt_replace_ident(b, "gl_GeometryIndexEXT", "_sm_rt_geom_idx");
        b = sm_rt_replace_ident(b, "gl_PrimitiveID", "_sm_rt_prim_idx");
        b = sm_rt_replace_ident(b, "gl_HitKindEXT", "_sm_rt_hit_kind");
        b = sm_rt_replace_ident(b, "gl_ObjectToWorldEXT", "_sm_rt_otw");
        b = sm_rt_replace_ident(b, "gl_WorldToObjectEXT", "_sm_rt_wto");
        b = sm_rt_replace_ident(b, "gl_HitTriangleVertexPositionsEXT", "_sm_rt_hit_pos");
        b = sm_rt_replace_ident(b, "gl_BuiltIn_5335", "_sm_rt_hit_pos");
        b = std::regex_replace(b, std::regex(R"(\bignoreIntersectionEXT\s*\(\s*\)\s*;)"), "{ _sm_ahit_state = 1u; return; }");
        b = std::regex_replace(b, std::regex(R"(\bterminateRayEXT\s*\(\s*\)\s*;)"), "{ _sm_ahit_state = 2u; return; }");
        b = sm_rt_replace_ident(b, "reportIntersectionEXT", "_sm_report_isect");
        b = sm_rt_replace_ident(b, "executeCallableEXT", "_sm_exec_callable");
        b = sm_rewrite_rt_calls(b, var_to_loc);
        b = std::regex_replace(b, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void " + stages[si].fn_name + "()");
        stages[si].body = std::move(b);
    }

    // Assemble unified RT compute shader!
    std::ostringstream ss;
    ss << "#version 460\n"
       << "#extension GL_EXT_buffer_reference : require\n"
       << "#extension GL_EXT_buffer_reference2 : require\n"
       << "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n"
       << "#extension GL_EXT_scalar_block_layout : require\n"
       << "#extension GL_KHR_shader_subgroup_basic : require\n";
    for (const auto& ex : extra_exts) ss << ex << "\n";
    ss << "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\n\n";
    ss << kSmRayQueryRuntimeGlsl << "\n";

    // Internal dispatch params set
    ss << "layout(std430, set = " << sp->rt_set_index << ", binding = 0) readonly buffer _SmRtParamsBuf {\n"
       << "    uint64_t rgen_addr; uint64_t rgen_size; uint64_t rgen_stride;\n"
       << "    uint64_t miss_addr; uint64_t miss_size; uint64_t miss_stride;\n"
       << "    uint64_t hit_addr;  uint64_t hit_size;  uint64_t hit_stride;\n"
       << "    uint64_t call_addr; uint64_t call_size; uint64_t call_stride;\n"
       << "    uint width; uint height; uint depth; uint pad0;\n"
       << "} _sm_rtp;\n\n";

    if (!push_const_decl.empty()) ss << push_const_decl << "\n";
    for (const auto& k : shared_struct_order) ss << shared_structs[k] << "\n";
    for (const auto& k : shared_desc_order)   ss << shared_descs[k] << "\n";
    for (const auto& st : stages) if (st.has_sbt_rec) ss << st.sbt_rec_decl;
    ss << "\n";

    // RT built-in globals + payload/callable/attribute globals
    ss << "uvec3 _sm_launch_id;\n"
       << "uvec3 _sm_launch_size;\n"
       << "vec3 _sm_rt_w_orig = vec3(0.0), _sm_rt_w_dir = vec3(0.0,0.0,1.0);\n"
       << "vec3 _sm_rt_o_orig = vec3(0.0), _sm_rt_o_dir = vec3(0.0,0.0,1.0);\n"
       << "float _sm_rt_tmin = 0.0, _sm_rt_tmax = 1e30;\n"
       << "uint _sm_rt_flags = 0u, _sm_rt_hit_kind = 0xFEu;\n"
       << "int _sm_rt_inst_custom = 0, _sm_rt_inst_id = 0, _sm_rt_geom_idx = 0, _sm_rt_prim_idx = 0;\n"
       << "mat4x3 _sm_rt_otw = mat4x3(1.0), _sm_rt_wto = mat4x3(1.0);\n"
       << "vec3 _sm_rt_hit_pos[3] = vec3[3](vec3(0.0), vec3(0.0), vec3(0.0));\n"
       << "uint64_t _sm_cur_sbt_rec_bda = 0ul;\n"
       << "uint _sm_ahit_state = 0u;\n"
       << "bool _sm_isect_hit = false;\n"
       << "float _sm_isect_t = 0.0;\n"
       << "uint _sm_isect_kind = 0u;\n"
       << hit_attr_type << " _sm_hit_attr;\n";
    for (const auto& kv : payloads)  ss << kv.second.first << " " << kv.second.second << ";\n";
    for (const auto& kv : callables) ss << kv.second.first << " " << kv.second.second << ";\n";

    // HitObject SER struct
    ss << "struct SmHitObject {\n"
       << "    uint state; // 0=empty, 1=hit, 2=miss\n"
       << "    uint sbt_idx; uint hit_kind; uint flags;\n"
       << "    int inst_custom; int inst_id; int geom_idx; int prim_idx;\n"
       << "    float t_min; float t_max;\n"
       << "    vec3 w_orig; vec3 w_dir; vec3 o_orig; vec3 o_dir;\n"
       << "    mat4x3 otw; mat4x3 wto;\n"
       << "    vec3 hit_pos[3];\n"
       << "    vec2 bary;\n"
       << "    uint64_t sbt_rec_bda;\n"
       << "    uint miss_idx;\n"
       << "};\n";

    // Forward declarations for stage entrypoints & dispatchers
    ss << "bool _sm_report_isect(float tHit, uint hitKind);\n"
       << "void _sm_exec_callable(uint idx, int loc);\n"
       << "void _sm_trace_ray(uint64_t tlas_bda, uint rayFlags, uint cullMask, uint sbtOff, uint sbtStride, uint missIdx, vec3 orig, float tMin, vec3 dir, float tMax, int payLoc);\n"
       << "void _sm_ho_trace_ray(inout SmHitObject ho, uint64_t tlas_bda, uint rayFlags, uint cullMask, uint sbtOff, uint sbtStride, uint missIdx, vec3 orig, float tMin, vec3 dir, float tMax, int payLoc);\n"
       << "void _sm_ho_record_empty(inout SmHitObject ho) { ho.state = 0u; ho.sbt_idx = 0u; ho.sbt_rec_bda = 0ul; }\n"
       << "void _sm_ho_record_miss(inout SmHitObject ho, uint missIdx, vec3 orig, float tMin, vec3 dir, float tMax) {\n"
       << "    ho.state = 2u; ho.miss_idx = missIdx; ho.sbt_idx = missIdx; ho.w_orig = orig; ho.t_min = tMin; ho.w_dir = dir; ho.t_max = tMax;\n"
       << "    ho.sbt_rec_bda = (_sm_rtp.miss_addr != 0ul) ? (_sm_rtp.miss_addr + uint64_t(missIdx) * _sm_rtp.miss_stride + 32ul) : 0ul;\n"
       << "}\n"
       << "void _sm_ho_reorder(SmHitObject ho) { /* subgroup execution ready */ }\n"
       << "bool _sm_ho_is_empty(SmHitObject ho) { return ho.state == 0u; }\n"
       << "bool _sm_ho_is_hit(SmHitObject ho)   { return ho.state == 1u; }\n"
       << "bool _sm_ho_is_miss(SmHitObject ho)  { return ho.state == 2u; }\n"
       << "float _sm_ho_get_t_min(SmHitObject ho) { return ho.t_min; }\n"
       << "float _sm_ho_get_t_max(SmHitObject ho) { return ho.t_max; }\n"
       << "vec3 _sm_ho_get_w_orig(SmHitObject ho) { return ho.w_orig; }\n"
       << "vec3 _sm_ho_get_w_dir(SmHitObject ho)  { return ho.w_dir; }\n"
       << "vec3 _sm_ho_get_o_orig(SmHitObject ho) { return ho.o_orig; }\n"
       << "vec3 _sm_ho_get_o_dir(SmHitObject ho)  { return ho.o_dir; }\n"
       << "mat4x3 _sm_ho_get_otw(SmHitObject ho)  { return ho.otw; }\n"
       << "mat4x3 _sm_ho_get_wto(SmHitObject ho)  { return ho.wto; }\n"
       << "int _sm_ho_get_inst_custom_idx(SmHitObject ho) { return ho.inst_custom; }\n"
       << "int _sm_ho_get_inst_id(SmHitObject ho)  { return ho.inst_id; }\n"
       << "int _sm_ho_get_geom_idx(SmHitObject ho) { return ho.geom_idx; }\n"
       << "int _sm_ho_get_prim_idx(SmHitObject ho) { return ho.prim_idx; }\n"
       << "uint _sm_ho_get_hit_kind(SmHitObject ho){ return ho.hit_kind; }\n"
       << "uint _sm_ho_get_sbt_idx(SmHitObject ho) { return ho.sbt_idx; }\n"
       << "uvec2 _sm_ho_get_sbt_rec(SmHitObject ho){ return unpackUint2x32(ho.sbt_rec_bda); }\n"
       << "void _sm_ho_exec(SmHitObject ho, int payLoc);\n\n";

    // Emit stage functions: non-RGEN stages first (so _sm_dispatch_* can call them cleanly without recursion),
    // wait: if RCHIT calls traceRayEXT, forward-declare _sm_trace_ray above and emit all stage bodies first?
    // GLSL forbids static recursion; RayGen -> TraceRay -> Hit/Miss is a clean DAG (depth 1) when Hit/Miss don't recurse!
    // Emit Hit/Miss/Callable stages first, then _sm_dispatch_*, then _sm_trace_ray & _sm_ho_*, then RayGen stages!
    for (uint32_t si = 0; si < ci.stageCount; ++si) {
        if (stages[si].stage != VK_SHADER_STAGE_RAYGEN_BIT_KHR) ss << stages[si].body << "\n";
    }

    // Group dispatch tables (handle_id = group_index + 1)
    ss << "void _sm_dispatch_miss(uint gid) {\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.generalShader < ci.stageCount &&
            stages[grp.generalShader].stage == VK_SHADER_STAGE_MISS_BIT_KHR) {
            ss << "    if (gid == " << (g + 1u) << "u) { " << stages[grp.generalShader].fn_name << "(); return; }\n";
        }
    }
    ss << "}\n";
    ss << "void _sm_dispatch_chit(uint gid) {\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type != VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.closestHitShader < ci.stageCount) {
            ss << "    if (gid == " << (g + 1u) << "u) { " << stages[grp.closestHitShader].fn_name << "(); return; }\n";
        }
    }
    ss << "}\n";
    ss << "bool _sm_has_ahit(uint gid) {\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type != VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.anyHitShader < ci.stageCount) {
            ss << "    if (gid == " << (g + 1u) << "u) return true;\n";
        }
    }
    ss << "    return false;\n}\n";
    ss << "void _sm_dispatch_ahit(uint gid) {\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type != VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.anyHitShader < ci.stageCount) {
            ss << "    if (gid == " << (g + 1u) << "u) { " << stages[grp.anyHitShader].fn_name << "(); return; }\n";
        }
    }
    ss << "}\n";
    ss << "void _sm_dispatch_isect(uint gid) {\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR && grp.intersectionShader < ci.stageCount) {
            ss << "    if (gid == " << (g + 1u) << "u) { " << stages[grp.intersectionShader].fn_name << "(); return; }\n";
        }
    }
    ss << "}\n";
    ss << "void _sm_exec_callable(uint idx, int loc) {\n"
       << "    if (_sm_rtp.call_addr == 0ul) return;\n"
       << "    uint64_t rec = _sm_rtp.call_addr + uint64_t(idx) * _sm_rtp.call_stride;\n"
       << "    uint gid = _SmRtU32RoRef(rec).d[0];\n"
       << "    uint64_t prev_rec = _sm_cur_sbt_rec_bda;\n"
       << "    _sm_cur_sbt_rec_bda = rec + 32ul;\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.generalShader < ci.stageCount &&
            stages[grp.generalShader].stage == VK_SHADER_STAGE_CALLABLE_BIT_KHR) {
            ss << "    if (gid == " << (g + 1u) << "u) { " << stages[grp.generalShader].fn_name << "(); _sm_cur_sbt_rec_bda = prev_rec; return; }\n";
        }
    }
    ss << "    _sm_cur_sbt_rec_bda = prev_rec;\n}\n";
    ss << "bool _sm_report_isect(float tHit, uint hitKind) {\n"
       << "    if (tHit >= _sm_rt_tmin && tHit < _sm_rt_tmax) { _sm_isect_hit = true; _sm_isect_t = tHit; _sm_isect_kind = hitKind; return true; }\n"
       << "    return false;\n}\n\n";

    // Core traversal helper shared by _sm_trace_ray and _sm_ho_trace_ray!
    ss << "void _sm_run_trace(inout SmHitObject ho, uint64_t tlas_bda, uint rayFlags, uint cullMask,\n"
       << "                   uint sbtOff, uint sbtStride, uint missIdx, vec3 orig, float tMin, vec3 dir, float tMax) {\n"
       << "    SmRayQuery rq;\n"
       << "    rayQueryInitializeEXT(rq, tlas_bda, rayFlags, cullMask, orig, tMin, dir, tMax);\n"
       << "    uint64_t saved_rec = _sm_cur_sbt_rec_bda;\n"
       << "    while (rayQueryProceedEXT(rq)) {\n"
       << "        uint ctype = rayQueryGetIntersectionTypeEXT(rq, false);\n"
       << "        uint hidx = sbtOff + uint(rayQueryGetIntersectionGeometryIndexEXT(rq, false)) * sbtStride\n"
       << "                  + rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, false);\n"
       << "        uint64_t hrec = (_sm_rtp.hit_addr != 0ul) ? (_sm_rtp.hit_addr + uint64_t(hidx) * _sm_rtp.hit_stride) : 0ul;\n"
       << "        uint hgid = (hrec != 0ul) ? _SmRtU32RoRef(hrec).d[0] : 0u;\n"
       << "        _sm_rt_w_orig = orig; _sm_rt_w_dir = dir; _sm_rt_tmin = tMin; _sm_rt_flags = rayFlags;\n"
       << "        _sm_rt_o_orig = rayQueryGetIntersectionObjectRayOriginEXT(rq, false);\n"
       << "        _sm_rt_o_dir  = rayQueryGetIntersectionObjectRayDirectionEXT(rq, false);\n"
       << "        _sm_rt_otw    = rayQueryGetIntersectionObjectToWorldEXT(rq, false);\n"
       << "        _sm_rt_wto    = rayQueryGetIntersectionWorldToObjectEXT(rq, false);\n"
       << "        _sm_rt_inst_custom = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);\n"
       << "        _sm_rt_inst_id     = rayQueryGetIntersectionInstanceIdEXT(rq, false);\n"
       << "        _sm_rt_geom_idx    = rayQueryGetIntersectionGeometryIndexEXT(rq, false);\n"
       << "        _sm_rt_prim_idx    = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);\n"
       << "        _sm_cur_sbt_rec_bda = (hrec != 0ul) ? (hrec + 32ul) : 0ul;\n"
       << "        if (ctype == gl_RayQueryCandidateIntersectionTriangleEXT) {\n"
       << "            _sm_rt_tmax = rayQueryGetIntersectionTEXT(rq, false);\n"
       << "            _sm_rt_hit_kind = rayQueryGetIntersectionFrontFaceEXT(rq, false) ? 0xFEu : 0xFFu;\n"
       << "            _sm_rt_hit_pos = _sm_rq_pos_fetch_impl(rq, false);\n";
    if (hit_attr_type == "vec2") ss << "            _sm_hit_attr = rayQueryGetIntersectionBarycentricsEXT(rq, false);\n";
    ss << "            _sm_ahit_state = 0u;\n"
       << "            if (_sm_has_ahit(hgid)) _sm_dispatch_ahit(hgid);\n"
       << "            if (_sm_ahit_state != 1u) rayQueryConfirmIntersectionEXT(rq);\n"
       << "            if (_sm_ahit_state == 2u) rayQueryTerminateEXT(rq);\n"
       << "        } else {\n"
       << "            _sm_rt_tmax = rq.t_max; _sm_isect_hit = false;\n"
       << "            _sm_dispatch_isect(hgid);\n"
       << "            if (_sm_isect_hit) {\n"
       << "                _sm_rt_tmax = _sm_isect_t; _sm_rt_hit_kind = _sm_isect_kind; _sm_ahit_state = 0u;\n"
       << "                if (_sm_has_ahit(hgid)) _sm_dispatch_ahit(hgid);\n"
       << "                if (_sm_ahit_state != 1u) rayQueryGenerateIntersectionEXT(rq, _sm_isect_t);\n"
       << "                if (_sm_ahit_state == 2u) rayQueryTerminateEXT(rq);\n"
       << "            }\n"
       << "        }\n"
       << "    }\n"
       << "    _sm_cur_sbt_rec_bda = saved_rec;\n"
       << "    ho.w_orig = orig; ho.w_dir = dir; ho.t_min = tMin; ho.flags = rayFlags; ho.miss_idx = missIdx;\n"
       << "    uint comm = rayQueryGetIntersectionTypeEXT(rq, true);\n"
       << "    if (comm != gl_RayQueryCommittedIntersectionNoneEXT) {\n"
       << "        ho.state = 1u;\n"
       << "        ho.t_max = rayQueryGetIntersectionTEXT(rq, true);\n"
       << "        ho.bary  = rayQueryGetIntersectionBarycentricsEXT(rq, true);\n"
       << "        ho.hit_kind = (comm == gl_RayQueryCommittedIntersectionTriangleEXT) ? (rayQueryGetIntersectionFrontFaceEXT(rq, true) ? 0xFEu : 0xFFu) : _sm_isect_kind;\n"
       << "        ho.inst_custom = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);\n"
       << "        ho.inst_id     = rayQueryGetIntersectionInstanceIdEXT(rq, true);\n"
       << "        ho.geom_idx    = rayQueryGetIntersectionGeometryIndexEXT(rq, true);\n"
       << "        ho.prim_idx    = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);\n"
       << "        ho.o_orig      = rayQueryGetIntersectionObjectRayOriginEXT(rq, true);\n"
       << "        ho.o_dir       = rayQueryGetIntersectionObjectRayDirectionEXT(rq, true);\n"
       << "        ho.otw         = rayQueryGetIntersectionObjectToWorldEXT(rq, true);\n"
       << "        ho.wto         = rayQueryGetIntersectionWorldToObjectEXT(rq, true);\n"
       << "        ho.hit_pos     = _sm_rq_pos_fetch_impl(rq, true);\n"
       << "        ho.sbt_idx     = sbtOff + uint(ho.geom_idx) * sbtStride + rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, true);\n"
       << "        ho.sbt_rec_bda = (_sm_rtp.hit_addr != 0ul) ? (_sm_rtp.hit_addr + uint64_t(ho.sbt_idx) * _sm_rtp.hit_stride + 32ul) : 0ul;\n"
       << "    } else {\n"
       << "        ho.state = 2u; ho.t_max = tMax; ho.sbt_idx = missIdx;\n"
       << "        ho.sbt_rec_bda = (_sm_rtp.miss_addr != 0ul) ? (_sm_rtp.miss_addr + uint64_t(missIdx) * _sm_rtp.miss_stride + 32ul) : 0ul;\n"
       << "    }\n"
       << "}\n\n"
       << "void _sm_ho_trace_ray(inout SmHitObject ho, uint64_t tlas_bda, uint rayFlags, uint cullMask,\n"
       << "                      uint sbtOff, uint sbtStride, uint missIdx, vec3 orig, float tMin, vec3 dir, float tMax, int payLoc) {\n"
       << "    _sm_run_trace(ho, tlas_bda, rayFlags, cullMask, sbtOff, sbtStride, missIdx, orig, tMin, dir, tMax);\n"
       << "}\n"
       << "void _sm_ho_exec(SmHitObject ho, int payLoc) {\n"
       << "    if (ho.state == 0u) return;\n"
       << "    uint64_t saved_rec = _sm_cur_sbt_rec_bda;\n"
       << "    _sm_rt_w_orig = ho.w_orig; _sm_rt_w_dir = ho.w_dir; _sm_rt_tmin = ho.t_min; _sm_rt_tmax = ho.t_max; _sm_rt_flags = ho.flags;\n"
       << "    if (ho.state == 1u) {\n"
       << "        if ((ho.flags & gl_RayFlagsSkipClosestHitShaderEXT) == 0u && _sm_rtp.hit_addr != 0ul) {\n"
       << "            uint64_t hrec = _sm_rtp.hit_addr + uint64_t(ho.sbt_idx) * _sm_rtp.hit_stride;\n"
       << "            uint hgid = _SmRtU32RoRef(hrec).d[0];\n"
       << "            _sm_cur_sbt_rec_bda = hrec + 32ul;\n"
       << "            _sm_rt_o_orig = ho.o_orig; _sm_rt_o_dir = ho.o_dir;\n"
       << "            _sm_rt_otw = ho.otw; _sm_rt_wto = ho.wto;\n"
       << "            _sm_rt_inst_custom = ho.inst_custom; _sm_rt_inst_id = ho.inst_id;\n"
       << "            _sm_rt_geom_idx = ho.geom_idx; _sm_rt_prim_idx = ho.prim_idx;\n"
       << "            _sm_rt_hit_kind = ho.hit_kind; _sm_rt_hit_pos = ho.hit_pos;\n";
    if (hit_attr_type == "vec2") ss << "            _sm_hit_attr = ho.bary;\n";
    ss << "            _sm_dispatch_chit(hgid);\n"
       << "        }\n"
       << "    } else if (ho.state == 2u && _sm_rtp.miss_addr != 0ul) {\n"
       << "        uint64_t mrec = _sm_rtp.miss_addr + uint64_t(ho.miss_idx) * _sm_rtp.miss_stride;\n"
       << "        uint mgid = _SmRtU32RoRef(mrec).d[0];\n"
       << "        _sm_cur_sbt_rec_bda = mrec + 32ul;\n"
       << "        _sm_dispatch_miss(mgid);\n"
       << "    }\n"
       << "    _sm_cur_sbt_rec_bda = saved_rec;\n"
       << "}\n"
       << "void _sm_trace_ray(uint64_t tlas_bda, uint rayFlags, uint cullMask, uint sbtOff, uint sbtStride, uint missIdx,\n"
       << "                   vec3 orig, float tMin, vec3 dir, float tMax, int payLoc) {\n"
       << "    SmHitObject ho;\n"
       << "    _sm_run_trace(ho, tlas_bda, rayFlags, cullMask, sbtOff, sbtStride, missIdx, orig, tMin, dir, tMax);\n"
       << "    _sm_ho_exec(ho, payLoc);\n"
       << "}\n\n";

    // Emit RayGen stages last (so they can call _sm_trace_ray and _sm_ho_* cleanly!)
    for (uint32_t si = 0; si < ci.stageCount; ++si) {
        if (stages[si].stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) ss << stages[si].body << "\n";
    }

    // Compute main()
    ss << "void main() {\n"
       << "    _sm_launch_id   = gl_GlobalInvocationID;\n"
       << "    _sm_launch_size = uvec3(_sm_rtp.width, _sm_rtp.height, _sm_rtp.depth);\n"
       << "    if (_sm_launch_id.x >= _sm_launch_size.x || _sm_launch_id.y >= _sm_launch_size.y || _sm_launch_id.z >= _sm_launch_size.z) return;\n"
       << "    if (_sm_rtp.rgen_addr == 0ul) return;\n"
       << "    uint rgid = _SmRtU32RoRef(_sm_rtp.rgen_addr).d[0];\n"
       << "    _sm_cur_sbt_rec_bda = _sm_rtp.rgen_addr + 32ul;\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.generalShader < ci.stageCount &&
            stages[grp.generalShader].stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) {
            ss << "    if (rgid == " << (g + 1u) << "u) { " << stages[grp.generalShader].fn_name << "(); return; }\n";
        }
    }
    ss << "}\n";

    std::vector<uint32_t> comp_spv;
    std::string err;
    if (!sm_compile_glsl_stage_to_spv(ss.str(), 5u /* compute */, "rt_pipe", comp_spv, err)) {
        fprintf(stderr, "[SMRast-RT] Failed to compile uber RT compute pipeline: %s\n", err.c_str());
        if (sm_config().rt_dbg) {
            FILE* df = fopen("/tmp/smrast_fail_rt_pipe.comp", "wb");
            if (df) { auto txt = ss.str(); fwrite(txt.data(), 1, txt.size(), df); fclose(df); }
        }
        return false;
    }
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, comp_spv.size() * 4, comp_spv.data()};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &mod) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr},
        sp->rt_comp_layout, VK_NULL_HANDLE, -1};
    VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &sp->real_compute_pipe);
    dev->fn.DestroyShaderModule(dev->real_dev, mod, nullptr);
    return r == VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateRayTracingPipelinesKHR(
        VkDevice d, VkDeferredOperationKHR, VkPipelineCache,
        uint32_t createInfoCount, const VkRayTracingPipelineCreateInfoKHR* pCreateInfos,
        const VkAllocationCallbacks*, VkPipeline* pPipelines) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!pCreateInfos || !pPipelines) return VK_ERROR_INITIALIZATION_FAILED;
    static const bool kRtDbgPipe = (sm_config().rt_dbg);
    for (uint32_t i = 0; i < createInfoCount; ++i) {
        auto* sp = new SmPipeline();
        sp->is_compute = true;
        sp->is_rt_pipe = true;
        sp->layout = reinterpret_cast<SmPipelineLayout*>(pCreateInfos[i].layout);
        if (sp->layout) sp->layout->ref_cnt.fetch_add(1, std::memory_order_relaxed);
        sp->rt_group_count = pCreateInfos[i].groupCount;
        if (kRtDbgPipe) {
            fprintf(stderr, "[SMRast-RT] CreateRayTracingPipelinesKHR[%u]: stages=%u groups=%u maxRec=%u\n",
                    i, pCreateInfos[i].stageCount, pCreateInfos[i].groupCount, pCreateInfos[i].maxPipelineRayRecursionDepth);
        }
        if (!sm_compile_rt_uber_pipeline(dev, pCreateInfos[i], sp)) {
            fprintf(stderr, "[SMRast-RT] ERROR: RT pipeline #%u compile failed (fail-closed)\n", i);
            if (sp->layout) {
                if (sp->layout->ref_cnt.fetch_sub(1, std::memory_order_acq_rel) == 1) delete sp->layout;
            }
            delete sp;
            pPipelines[i] = VK_NULL_HANDLE;
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        pPipelines[i] = reinterpret_cast<VkPipeline>(sp);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetRayTracingShaderGroupHandlesKHR(
        VkDevice, VkPipeline, uint32_t firstGroup, uint32_t groupCount,
        size_t dataSize, void* pData) {
    if (!pData || dataSize < (size_t)groupCount * 32u) return VK_ERROR_OUT_OF_HOST_MEMORY;
    memset(pData, 0, dataSize);
    auto* dst = reinterpret_cast<uint8_t*>(pData);
    for (uint32_t i = 0; i < groupCount; ++i) {
        uint32_t handle_id = firstGroup + i + 1u;
        memcpy(dst + (size_t)i * 32u, &handle_id, sizeof(uint32_t));
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL sm_GetRayTracingShaderGroupStackSizeKHR(
        VkDevice, VkPipeline, uint32_t, VkShaderGroupShaderKHR) {
    return 1024u;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer, uint32_t) {}

static void sm_rt_bind_rt_sets_and_push(SmCommandBuffer* scb, SmPipeline* pipe, uint32_t slot) {
    auto* dev = scb->dev;
    VkPipelineLayout pl = pipe->rt_comp_layout;
    for (uint32_t s = 0; s < pipe->rt_set_index && s < 16u; ++s) {
        if (scb->rt_set_mask & (1u << s)) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl,
                s, 1, &scb->rt_sets[s], scb->rt_dyn_counts[s],
                scb->rt_dyn_counts[s] ? scb->rt_dyn_offs[s] : nullptr);
        }
    }
    uint32_t psz = scb->rt_push_size ? scb->rt_push_size : scb->push_size;
    const uint8_t* pdata = scb->rt_push_size ? scb->rt_push_data : scb->push_data;
    if (psz > 0 && pipe->layout && !pipe->layout->push_ranges.empty()) {
        for (const auto& pr : pipe->layout->push_ranges) {
            if (pr.offset < psz) {
                uint32_t sz = std::min(pr.size, psz - pr.offset);
                if (sz > 0) dev->fn.CmdPushConstants(scb->real_cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, pdata + pr.offset);
            }
        }
    }
    uint32_t dyn_off = slot * (uint32_t)sizeof(SmRtDispatchParams);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl,
                                  pipe->rt_set_index, 1, &dev->rt.rt_params_ds, 1, &dyn_off);
}

static uint32_t sm_rt_alloc_dispatch_slot(SmDevice* dev) {
    std::lock_guard<std::mutex> lk(dev->rt.rt_mtx);
    uint32_t s = dev->rt.rt_dispatch_cursor % SmRtEngine::MAX_RT_DISPATCH_SLOTS;
    dev->rt.rt_dispatch_cursor++;
    return s;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdTraceRaysKHR(
        VkCommandBuffer cb,
        const VkStridedDeviceAddressRegionKHR* pRgen,
        const VkStridedDeviceAddressRegionKHR* pMiss,
        const VkStridedDeviceAddressRegionKHR* pHit,
        const VkStridedDeviceAddressRegionKHR* pCall,
        uint32_t width, uint32_t height, uint32_t depth) {
    static std::atomic<uint64_t> s_tr_calls{0};
    static const bool kRtDbgTr = (sm_config().rt_dbg);
    uint64_t tid = s_tr_calls.fetch_add(1, std::memory_order_relaxed);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    SmXrayGpuScope _xg_tr(scb, 3, "TraceRays(%ux%ux%u id=%llu)", width, height, depth, (unsigned long long)tid);
    if (kRtDbgTr && (tid < 10 || (tid % 200) == 0)) {
        fprintf(stderr, "[SMRast-RT] CmdTraceRaysKHR #%llu (%ux%ux%u, pipe=%p)\n",
                (unsigned long long)tid, width, height, depth,
                (void*)(scb && scb->cur_rt_pipe ? scb->cur_rt_pipe->real_compute_pipe : VK_NULL_HANDLE));
    }
    if (!scb || !scb->cur_rt_pipe || !scb->cur_rt_pipe->real_compute_pipe) {
        static std::atomic<uint64_t> s_skip_warn{0};
        if (s_skip_warn.fetch_add(1, std::memory_order_relaxed) < 8) {
            fprintf(stderr, "[SMRast-RT] ERROR: CmdTraceRaysKHR skipped due to invalid/uncompiled RT pipeline\n");
        }
        return;
    }
    if (width == 0u || height == 0u || depth == 0u) return;
    auto* dev = scb->dev;
    uint32_t slot = sm_rt_alloc_dispatch_slot(dev);
    SmRtDispatchParams p{};
    if (pRgen) { p.rgen_addr = pRgen->deviceAddress; p.rgen_size = pRgen->size; p.rgen_stride = pRgen->stride; }
    if (pMiss) { p.miss_addr = pMiss->deviceAddress; p.miss_size = pMiss->size; p.miss_stride = pMiss->stride; }
    if (pHit)  { p.hit_addr  = pHit->deviceAddress;  p.hit_size  = pHit->size;  p.hit_stride  = pHit->stride;  }
    if (pCall) { p.call_addr = pCall->deviceAddress; p.call_size = pCall->size; p.call_stride = pCall->stride; }
    p.width = width; p.height = height; p.depth = depth;
    dev->fn.CmdUpdateBuffer(scb->real_cb, dev->rt.rt_params_buf, (VkDeviceSize)slot * sizeof(SmRtDispatchParams), sizeof(SmRtDispatchParams), &p);
    sm_rt_barrier(scb);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->cur_rt_pipe->real_compute_pipe);
    sm_rt_bind_rt_sets_and_push(scb, scb->cur_rt_pipe, slot);
    dev->fn.CmdDispatch(scb->real_cb, (width + 7u) / 8u, (height + 7u) / 8u, depth);
    scb->comp_state_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdTraceRaysIndirectKHR(
        VkCommandBuffer cb,
        const VkStridedDeviceAddressRegionKHR* pRgen,
        const VkStridedDeviceAddressRegionKHR* pMiss,
        const VkStridedDeviceAddressRegionKHR* pHit,
        const VkStridedDeviceAddressRegionKHR* pCall,
        VkDeviceAddress indirectDeviceAddress) {
    static std::atomic<uint64_t> s_tri_calls{0};
    static const bool kRtDbgTri = (sm_config().rt_dbg);
    uint64_t tid = s_tri_calls.fetch_add(1, std::memory_order_relaxed);
    if (kRtDbgTri && (tid < 10 || (tid % 200) == 0)) {
        fprintf(stderr, "[SMRast-RT] CmdTraceRaysIndirectKHR #%llu\n", (unsigned long long)tid);
    }
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !scb->cur_rt_pipe || !scb->cur_rt_pipe->real_compute_pipe || indirectDeviceAddress == 0ull) return;
    auto* dev = scb->dev;
    if (!sm_rt_ensure_pipelines(dev) || !dev->rt.ind_pipe) return;
    uint32_t slot = sm_rt_alloc_dispatch_slot(dev);
    SmRtDispatchParams p{};
    if (pRgen) { p.rgen_addr = pRgen->deviceAddress; p.rgen_size = pRgen->size; p.rgen_stride = pRgen->stride; }
    if (pMiss) { p.miss_addr = pMiss->deviceAddress; p.miss_size = pMiss->size; p.miss_stride = pMiss->stride; }
    if (pHit)  { p.hit_addr  = pHit->deviceAddress;  p.hit_size  = pHit->size;  p.hit_stride  = pHit->stride;  }
    if (pCall) { p.call_addr = pCall->deviceAddress; p.call_size = pCall->size; p.call_stride = pCall->stride; }
    dev->fn.CmdUpdateBuffer(scb->real_cb, dev->rt.rt_params_buf, (VkDeviceSize)slot * sizeof(SmRtDispatchParams), sizeof(SmRtDispatchParams), &p);
    sm_rt_barrier(scb);
    struct { uint64_t src_ind_bda, dst_disp_bda, dst_params_bda; uint32_t mode, pad0; } ipc = {
        indirectDeviceAddress,
        dev->rt.rt_ind_disp_bda + (uint64_t)slot * 16ull,
        dev->rt.rt_params_bda + (uint64_t)slot * sizeof(SmRtDispatchParams),
        0u, 0u
    };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.ind_pipe);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
    dev->fn.CmdDispatch(scb->real_cb, 1u, 1u, 1u);
    sm_rt_barrier(scb);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->cur_rt_pipe->real_compute_pipe);
    sm_rt_bind_rt_sets_and_push(scb, scb->cur_rt_pipe, slot);
    dev->fn.CmdDispatchIndirect(scb->real_cb, dev->rt.rt_ind_disp_buf, (VkDeviceSize)slot * 16ull);
    scb->comp_state_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdTraceRaysIndirect2KHR(VkCommandBuffer cb, VkDeviceAddress indirectDeviceAddress) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !scb->cur_rt_pipe || !scb->cur_rt_pipe->real_compute_pipe || indirectDeviceAddress == 0ull) return;
    auto* dev = scb->dev;
    if (!sm_rt_ensure_pipelines(dev) || !dev->rt.ind_pipe) return;
    uint32_t slot = sm_rt_alloc_dispatch_slot(dev);
    struct { uint64_t src_ind_bda, dst_disp_bda, dst_params_bda; uint32_t mode, pad0; } ipc = {
        indirectDeviceAddress,
        dev->rt.rt_ind_disp_bda + (uint64_t)slot * 16ull,
        dev->rt.rt_params_bda + (uint64_t)slot * sizeof(SmRtDispatchParams),
        1u, 0u
    };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.ind_pipe);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
    dev->fn.CmdDispatch(scb->real_cb, 1u, 1u, 1u);
    sm_rt_barrier(scb);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->cur_rt_pipe->real_compute_pipe);
    sm_rt_bind_rt_sets_and_push(scb, scb->cur_rt_pipe, slot);
    dev->fn.CmdDispatchIndirect(scb->real_cb, dev->rt.rt_ind_disp_buf, (VkDeviceSize)slot * 16ull);
    scb->comp_state_dirty = true;
}
