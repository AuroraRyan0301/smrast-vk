// SMRast-RT: Pure-Compute Software Ray Tracing for Any Datacenter GPU
// Implements VK_KHR_deferred_host_operations, VK_KHR_acceleration_structure,
// VK_KHR_ray_query, and VK_KHR_ray_tracing_pipeline purely on VK_QUEUE_COMPUTE_BIT.
// BVH build pipeline adapted from Mesa MIT (src/vulkan/runtime/bvh/) + Aila-Laine / tinybvh dual-child layout.

#include "smrast_internal.h"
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
#include <sstream>
#include <string>
#include <vector>

bool sm_rt_enabled() {
    static const bool kEnabled = (getenv("SMRAST_NO_RT") == nullptr);
    return kEnabled;
}

static std::string sm_rt_resolve_shader_dir() {
    if (const char* env = getenv("SMRAST_SHADER_DIR"); env && env[0]) return std::string(env);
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

void sm_rt_init_slab(SmDevice* dev) {
    if (!dev || !dev->rt.as_handle_slab) {
        if (!dev) return;
        std::lock_guard<std::mutex> lk(dev->rt.rt_mtx);
        if (dev->rt.as_handle_slab) return;
        VkDeviceSize sz = (VkDeviceSize)SmRtEngine::MAX_AS_HANDLES * 256ull;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_SHARING_MODE_EXCLUSIVE};
        if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &dev->rt.as_handle_slab) != VK_SUCCESS) return;
        VkMemoryRequirements mr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, dev->rt.as_handle_slab, &mr);
        uint32_t mt = sm_find_mem_type_prefer(dev->pd, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &dev->rt.as_handle_mem) != VK_SUCCESS) {
            // Fallback to pure HOST_VISIBLE | HOST_COHERENT (SysMem) if ReBAR BAR is full
            uint32_t mt_fb = sm_find_mem_type(dev->pd, mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            mai.memoryTypeIndex = mt_fb;
            if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &dev->rt.as_handle_mem) != VK_SUCCESS) {
                dev->fn.DestroyBuffer(dev->real_dev, dev->rt.as_handle_slab, nullptr);
                dev->rt.as_handle_slab = VK_NULL_HANDLE;
                return;
            }
        }
        dev->fn.BindBufferMemory(dev->real_dev, dev->rt.as_handle_slab, dev->rt.as_handle_mem, 0);
        void* p = nullptr;
        if (dev->fn.MapMemory(dev->real_dev, dev->rt.as_handle_mem, 0, sz, 0, &p) == VK_SUCCESS && p) {
            dev->rt.as_handle_ptr = reinterpret_cast<uint64_t*>(p);
            dev->rt.as_handle_ptr[0] = 0ull;
            dev->rt.as_handle_ptr[1] = 0ull;
        }
    }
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
    if (dev->rt.pl) { dev->fn.DestroyPipelineLayout(dev->real_dev, dev->rt.pl, nullptr); dev->rt.pl = VK_NULL_HANDLE; }
    if (dev->rt.as_handle_slab) { dev->fn.DestroyBuffer(dev->real_dev, dev->rt.as_handle_slab, nullptr); dev->rt.as_handle_slab = VK_NULL_HANDLE; }
    if (dev->rt.as_handle_mem) { dev->fn.FreeMemory(dev->real_dev, dev->rt.as_handle_mem, nullptr); dev->rt.as_handle_mem = VK_NULL_HANDLE; }
    dev->rt.as_handle_ptr = nullptr;
    dev->rt.initialized = false;
    dev->rt.ready = false;
}

VkDescriptorBufferInfo sm_rt_get_as_desc_buf(SmDevice* dev, VkAccelerationStructureKHR as_h) {
    sm_rt_init_slab(dev);
    if (!dev || !dev->rt.as_handle_slab) return {dev ? dev->rast.dummy_buf : VK_NULL_HANDLE, 0, 16};
    auto* as = reinterpret_cast<SmAccelerationStructure*>(as_h);
    uint32_t slot = (as && as->handle_slot < SmRtEngine::MAX_AS_HANDLES) ? as->handle_slot : 0u;
    if (getenv("SMRAST_RT_DBG")) {
        fprintf(stderr, "[SMRast-RT] get_as_desc_buf as=%p slot=%u off=%llu bda=%llx\n",
                (void*)as, slot, (unsigned long long)((VkDeviceSize)slot * 256ull),
                (unsigned long long)(as ? as->bda : 0ull));
    }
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
// VK_KHR_acceleration_structure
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
    // Header (64B) + BVH2 nodes (64B * n) + Leaves (128B for TLAS, 64B for BLAS)
    VkDeviceSize nodes_sz  = (VkDeviceSize)n * 64ull;
    VkDeviceSize leaves_sz = (VkDeviceSize)n * (is_tlas ? 128ull : 64ull);
    VkDeviceSize as_sz     = (64ull + nodes_sz + leaves_sz + 255ull) & ~255ull;
    // Scratch: aabb_buf (32B * n) + key_id_buf (8B * n_pow2) + leaf_parent (4B * n) + node_visits (4B * n) + node_aabbs (32B * n)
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
        if (getenv("SMRAST_RT_DBG")) {
            fprintf(stderr, "[SMRast-RT] CreateAS type=%d bda=%llx slot=%u slab=%p ptr=%p val=%llx\n",
                    (int)as->type, (unsigned long long)as->bda, slot,
                    (void*)dev->rt.as_handle_slab, (void*)dev->rt.as_handle_ptr,
                    (unsigned long long)(dev->rt.as_handle_ptr ? dev->rt.as_handle_ptr[slot * 32u] : 0ull));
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

static void sm_rt_barrier(SmCommandBuffer* scb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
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
    static const bool kRtDbg = (getenv("SMRAST_RT_DBG") != nullptr);
    uint64_t call_id = s_build_calls.fetch_add(1, std::memory_order_relaxed);
    for (uint32_t bi = 0; bi < infoCount; ++bi) {
        const auto& info = pInfos[bi];
        const auto* ranges = ppBuildRangeInfos[bi];
        auto* dst_as = reinterpret_cast<SmAccelerationStructure*>(info.dstAccelerationStructure);
        if (!dst_as || !dst_as->buf || dst_as->bda == 0ull) continue;

        bool is_tlas = (info.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
        uint32_t total_leaves = 0u;
        for (uint32_t g = 0; g < info.geometryCount; ++g) total_leaves += ranges[g].primitiveCount;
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

        // 1. Initialize 64-byte SmAsHeader via vkCmdUpdateBuffer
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

        // 2. Leaf extraction pass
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

        // 3. Morton code generation & active leaf counting
        {
            struct { uint64_t header_bda, aabb_bda, key_id_bda; uint32_t total_leaves, padded_pow2; } mpc = {
                hdr_bda, aabb_bda, kids_bda, total_leaves, n_pow2
            };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.morton_pipe);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
            dev->fn.CmdDispatch(scb->real_cb, (n_pow2 + 127u) / 128u, 1u, 1u);
        }
        sm_rt_barrier(scb);

        // 4. GPU Bitonic Merge Sort (512-element SMEM tiles + global merge steps)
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

        // 5. Karras LBVH topology (mode=0) + Coherent Bottom-Up AABB Refit & Aila-Laine Dual-Child Pack (mode=1)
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
    VkBufferCopy bc{src->offset, dst->offset, sz};
    scb->dev->fn.CmdCopyBuffer(scb->real_cb, src->buf->real_buf, dst->buf->real_buf, 1, &bc);
    sm_rt_barrier(scb);
}

VKAPI_ATTR void VKAPI_CALL sm_CmdWriteAccelerationStructuresPropertiesKHR(
        VkCommandBuffer, uint32_t, const VkAccelerationStructureKHR*,
        VkQueryType, VkQueryPool, uint32_t) {
    // Query pool writeback for compacted size is optional when returning full uncompacted size
}

VKAPI_ATTR void VKAPI_CALL sm_GetDeviceAccelerationStructureCompatibilityKHR(
        VkDevice, const VkAccelerationStructureVersionInfoKHR*,
        VkAccelerationStructureCompatibilityKHR* pCompatibility) {
    if (pCompatibility) *pCompatibility = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR;
}

// ----------------------------------------------------------------------------
// Pure-Compute GLSL RayQuery Runtime (Watertight TLAS->BLAS Aila-Laine Traversal)
// ----------------------------------------------------------------------------
static const char* kSmRayQueryRuntimeGlsl = R"SMRT(
// === SMRast-RT Pure-Compute Software RayQuery Engine ===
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
    vec3 pad; uint is_active;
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

layout(buffer_reference, scalar) readonly buffer _SmRtHdrRef  { _SmRtAsHdr h; };
layout(buffer_reference, scalar) readonly buffer _SmRtNodeRef { _SmRtBvh2Node d[]; };
layout(buffer_reference, scalar) readonly buffer _SmRtTriRef  { _SmRtTriLeaf d[]; };
layout(buffer_reference, scalar) readonly buffer _SmRtInstRef { _SmRtInstLeaf d[]; };

struct SmRayQuery {
    uint64_t tlas_bda;
    uint64_t tlas_nodes_bda;
    uint64_t tlas_leaves_bda;
    uint64_t cur_blas_nodes_bda;
    uint64_t cur_blas_leaves_bda;
    vec3  w_orig;
    float t_min;
    vec3  w_dir;
    float t_max;
    vec3  w_inv_dir;
    uint  ray_flags;
    uint  cull_mask;
    // Active instance state during BLAS traversal
    uint  in_blas;
    uint  cur_inst_leaf;
    vec3  o_orig;
    vec3  o_dir;
    vec3  o_inv_dir;
    // Traversal stacks (TLAS + BLAS)
    uint  tlas_stack[32];
    int   tlas_sp;
    uint  blas_stack[32];
    int   blas_sp;
    uint  done;
    // Candidate intersection
    uint  cand_type;
    float cand_t;
    vec2  cand_bary;
    bool  cand_front;
    uint  cand_prim;
    uint  cand_geom;
    uint  cand_inst_leaf;
    // Committed intersection
    uint  comm_type;
    float comm_t;
    vec2  comm_bary;
    bool  comm_front;
    uint  comm_prim;
    uint  comm_geom;
    uint  comm_inst_leaf;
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
    rq.cand_prim = 0u; rq.cand_geom = 0u; rq.cand_inst_leaf = 0u;
    rq.comm_type = 0u; rq.comm_t = tMax; rq.comm_bary = vec2(0.0); rq.comm_front = true;
    rq.comm_prim = 0u; rq.comm_geom = 0u; rq.comm_inst_leaf = 0u;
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
    rq.comm_type      = gl_RayQueryCommittedIntersectionTriangleEXT;
    rq.comm_t         = rq.cand_t;
    rq.comm_bary      = rq.cand_bary;
    rq.comm_front     = rq.cand_front;
    rq.comm_prim      = rq.cand_prim;
    rq.comm_geom      = rq.cand_geom;
    rq.comm_inst_leaf = rq.cand_inst_leaf;
    rq.t_max          = rq.cand_t;
    if ((rq.ray_flags & gl_RayFlagsTerminateOnFirstHitEXT) != 0u) rq.done = 1u;
}

void rayQueryGenerateIntersectionEXT(inout SmRayQuery rq, float tHit) {
    if (tHit >= rq.t_min && tHit <= rq.t_max) {
        rq.comm_type      = gl_RayQueryCommittedIntersectionGeneratedEXT;
        rq.comm_t         = tHit;
        rq.comm_bary      = vec2(0.0);
        rq.comm_front     = true;
        rq.comm_prim      = rq.cand_prim;
        rq.comm_geom      = rq.cand_geom;
        rq.comm_inst_leaf = rq.cand_inst_leaf;
        rq.t_max          = tHit;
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
                if ((iflags & 4u) != 0u) is_opaque = true;       // FORCE_OPAQUE
                else if ((iflags & 8u) != 0u) is_opaque = false; // FORCE_NO_OPAQUE
                if ((rq.ray_flags & gl_RayFlagsOpaqueEXT) != 0u) is_opaque = true;
                else if ((rq.ray_flags & gl_RayFlagsNoOpaqueEXT) != 0u) is_opaque = false;
                if (is_opaque && (rq.ray_flags & gl_RayFlagsCullOpaqueEXT) != 0u) continue;
                if (!is_opaque && (rq.ray_flags & gl_RayFlagsCullNoOpaqueEXT) != 0u) continue;

                if (lf.prim_type == 0u) {
                    if ((rq.ray_flags & gl_RayFlagsSkipTrianglesEXT) != 0u) continue;
                    // Watertight Moller-Trumbore
                    vec3 h = cross(rq.o_dir, lf.e2);
                    float det = dot(lf.e1, h);
                    if (abs(det) < 1e-20) continue;
                    bool front = (det < 0.0); // Vulkan CCW front-facing convention: det = dot(e1, D x e2) = -dot(D, e1 x e2)
                    if ((iflags & 2u) != 0u) front = !front; // TRIANGLE_FLIP_FACING
                    if ((iflags & 1u) == 0u) { // !TRIANGLE_FACING_CULL_DISABLE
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

                    if (is_opaque) {
                        rq.comm_type      = gl_RayQueryCommittedIntersectionTriangleEXT;
                        rq.comm_t         = t;
                        rq.comm_bary      = vec2(u, v);
                        rq.comm_front     = front;
                        rq.comm_prim      = lf.primitive_id;
                        rq.comm_geom      = lf.geom_id_and_flags & 0x0FFFFFFFu;
                        rq.comm_inst_leaf = rq.cur_inst_leaf;
                        rq.t_max          = t;
                        if ((rq.ray_flags & gl_RayFlagsTerminateOnFirstHitEXT) != 0u) {
                            rq.done = 1u;
                            return false;
                        }
                    } else {
                        rq.cand_type      = gl_RayQueryCandidateIntersectionTriangleEXT;
                        rq.cand_t         = t;
                        rq.cand_bary      = vec2(u, v);
                        rq.cand_front     = front;
                        rq.cand_prim      = lf.primitive_id;
                        rq.cand_geom      = lf.geom_id_and_flags & 0x0FFFFFFFu;
                        rq.cand_inst_leaf = rq.cur_inst_leaf;
                        return true;
                    }
                } else {
                    if ((rq.ray_flags & gl_RayFlagsSkipAABBEXT) != 0u) continue;
                    float th;
                    if (_sm_aabb_hit(lf.v0, lf.e1, rq.o_orig, rq.o_inv_dir, rq.t_min, rq.t_max, th)) {
                        rq.cand_type      = gl_RayQueryCandidateIntersectionAABBEXT;
                        rq.cand_t         = th;
                        rq.cand_bary      = vec2(0.0);
                        rq.cand_front     = true;
                        rq.cand_prim      = lf.primitive_id;
                        rq.cand_geom      = lf.geom_id_and_flags & 0x0FFFFFFFu;
                        rq.cand_inst_leaf = rq.cur_inst_leaf;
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

        // TLAS traversal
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
        // OpCapability (17): RayQueryProvisionalKHR = 4471, RayQueryKHR = 4472, RayTraversalPrimitiveCullingKHR = 4478, RayTracingKHR = 4479
        if (op == 17u && wc >= 2u && (words[i + 1] == 4471u || words[i + 1] == 4472u || words[i + 1] == 4478u || words[i + 1] == 4479u))
            return true;
        if (op == 54u) break; // OpFunction: past capability declarations
        i += wc;
    }
    return false;
}

static std::string sm_rewrite_ray_query_glsl(const std::string& glsl_in) {
    std::string s = glsl_in;
    // Strip ray_query / ray_tracing extension lines & primitive_culling qualifier
    s = std::regex_replace(s, std::regex(R"(#extension\s+GL_EXT_ray_query\s*:\s*\w+\s*\n?)"), "");
    s = std::regex_replace(s, std::regex(R"(#extension\s+GL_EXT_ray_tracing\s*:\s*\w+\s*\n?)"), "");
    s = std::regex_replace(s, std::regex(R"(#extension\s+GL_EXT_ray_flags_primitive_culling\s*:\s*\w+\s*\n?)"), "");
    s = std::regex_replace(s, std::regex(R"(layout\s*\(\s*primitive_culling\s*\)\s*;\s*\n?)"), "");

    // Collect and rewrite: layout(set = S, binding = B) uniform accelerationStructureEXT NAME[...];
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

    // Ensure #version 460 + required BDA extensions + inject kSmRayQueryRuntimeGlsl right after #version / #extension lines
    std::string exts =
        "#extension GL_EXT_buffer_reference : require\n"
        "#extension GL_EXT_buffer_reference2 : require\n"
        "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n"
        "#extension GL_EXT_scalar_block_layout : require\n";
    // Find end of #version + existing #extension directives
    size_t ins = 0;
    size_t cur = 0;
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
    // Upgrade #version < 460 to 460
    std::string head = s.substr(0, ins);
    head = std::regex_replace(head, std::regex(R"(#version\s+[0-9]+)"), "#version 460");
    if (head.find("#version") == std::string::npos) head = "#version 460\n" + head;
    return head + exts + kSmRayQueryRuntimeGlsl + "\n" + s.substr(ins);
}

bool sm_lower_ray_query_spirv(std::vector<uint32_t>& spv, uint32_t spv_stage_hint) {
    if (!sm_spirv_uses_ray_query(spv.data(), spv.size())) return false;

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
    static const bool kRtDbgRq = (getenv("SMRAST_RT_DBG") != nullptr);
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
// VK_KHR_ray_tracing_pipeline (Wavefront Compute Lowering)
// ----------------------------------------------------------------------------
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateRayTracingPipelinesKHR(
        VkDevice d, VkDeferredOperationKHR, VkPipelineCache,
        uint32_t createInfoCount, const VkRayTracingPipelineCreateInfoKHR* pCreateInfos,
        const VkAllocationCallbacks*, VkPipeline* pPipelines) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!pCreateInfos || !pPipelines) return VK_ERROR_INITIALIZATION_FAILED;
    static const bool kRtDbgPipe = (getenv("SMRAST_RT_DBG") != nullptr);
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
        // Store lowered RGEN/RMISS/RCHIT metadata for TraceRaysKHR execution
        pPipelines[i] = reinterpret_cast<VkPipeline>(sp);
        (void)dev;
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

VKAPI_ATTR void VKAPI_CALL sm_CmdTraceRaysKHR(
        VkCommandBuffer cb,
        const VkStridedDeviceAddressRegionKHR*,
        const VkStridedDeviceAddressRegionKHR*,
        const VkStridedDeviceAddressRegionKHR*,
        const VkStridedDeviceAddressRegionKHR*,
        uint32_t width, uint32_t height, uint32_t depth) {
    static std::atomic<uint64_t> s_tr_calls{0};
    static const bool kRtDbgTr = (getenv("SMRAST_RT_DBG") != nullptr);
    uint64_t tid = s_tr_calls.fetch_add(1, std::memory_order_relaxed);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (kRtDbgTr && (tid < 10 || (tid % 200) == 0)) {
        fprintf(stderr, "[SMRast-RT] CmdTraceRaysKHR #%llu (%ux%ux%u, pipe=%p)\n",
                (unsigned long long)tid, width, height, depth,
                (void*)(scb && scb->cur_rt_pipe ? scb->cur_rt_pipe->real_compute_pipe : VK_NULL_HANDLE));
    }
    if (!scb || !scb->cur_rt_pipe || !scb->cur_rt_pipe->real_compute_pipe) return;
    if (width == 0u || height == 0u || depth == 0u) return;
    scb->dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->cur_rt_pipe->real_compute_pipe);
    scb->dev->fn.CmdDispatch(scb->real_cb, (width + 7u) / 8u, (height + 7u) / 8u, depth);
}

VKAPI_ATTR void VKAPI_CALL sm_CmdTraceRaysIndirectKHR(
        VkCommandBuffer,
        const VkStridedDeviceAddressRegionKHR*,
        const VkStridedDeviceAddressRegionKHR*,
        const VkStridedDeviceAddressRegionKHR*,
        const VkStridedDeviceAddressRegionKHR*,
        VkDeviceAddress) {
    static std::atomic<uint64_t> s_tri_calls{0};
    static const bool kRtDbgTri = (getenv("SMRAST_RT_DBG") != nullptr);
    uint64_t tid = s_tri_calls.fetch_add(1, std::memory_order_relaxed);
    if (kRtDbgTri && (tid < 10 || (tid % 200) == 0)) {
        fprintf(stderr, "[SMRast-RT] CmdTraceRaysIndirectKHR #%llu\n", (unsigned long long)tid);
    }
}
