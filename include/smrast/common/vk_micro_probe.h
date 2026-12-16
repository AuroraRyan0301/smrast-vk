#pragma once
// vk_micro_probe.h — Cached Category-2 startup GPU/PCIe/host-memory micro-probes.
// Runs at most once per (device_uuid, driver_version_str, icd_kind); subsequent launches
// hit the on-disk key=value cache in <0.1 ms. Opt-out via SMRAST_NO_MICROPROBE=1.
// All temporary Vulkan objects are destroyed before returning via RAII cleanup.

#include "smrast_caps.h"
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace smrast::common {

struct VkMicroProbeFns {
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkResetFences ResetFences = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueSubmit2 QueueSubmit2 = nullptr;
    PFN_vkCreateQueryPool CreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool DestroyQueryPool = nullptr;
    PFN_vkCmdResetQueryPool CmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp = nullptr;
    PFN_vkGetQueryPoolResults GetQueryPoolResults = nullptr;
    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
};

namespace detail {

// Validated SPIR-V 1.0 compute shader: layout(local_size_x=1,y=1,z=1) in; void main() {}
// Generated via glslangValidator -V --target-env vulkan1.0 and verified with spirv-val.
inline constexpr uint32_t kNoopComputeSpirv[70] = {
    0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000au, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0005000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000004u, 0x00000011u,
    0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
    0x6e69616du, 0x00000000u, 0x00040047u, 0x00000009u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u,
    0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u,
    0x00000007u, 0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x00000008u, 0x00000001u, 0x0006002cu,
    0x00000007u, 0x00000009u, 0x00000008u, 0x00000008u, 0x00000008u, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x000100fdu, 0x00010038u,
};

// Validated SPIR-V 1.0 grid-stride uvec4 compute copy shader (local_size_x=256).
// Generated via glslangValidator -V --target-env vulkan1.0.
inline constexpr uint32_t kCopyComputeSpirv[408] = {
    0x07230203u, 0x00010000u, 0x0008000bu, 0x0000003au, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u,
    0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000005u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x0000000bu, 0x00000011u, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000100u, 0x00000001u, 0x00000001u, 0x00030003u,
    0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x00000069u, 0x00080005u,
    0x0000000bu, 0x475f6c67u, 0x61626f6cu, 0x766e496cu, 0x7461636fu, 0x496e6f69u, 0x00000044u, 0x00040005u, 0x00000010u, 0x69727473u,
    0x00006564u, 0x00070005u, 0x00000011u, 0x4e5f6c67u, 0x6f576d75u, 0x72476b72u, 0x7370756fu, 0x00000000u, 0x00030005u, 0x0000001cu,
    0x00004350u, 0x00050006u, 0x0000001cu, 0x00000000u, 0x6e756f63u, 0x00000074u, 0x00030005u, 0x0000001eu, 0x00006370u, 0x00030005u,
    0x00000028u, 0x00747344u, 0x00040006u, 0x00000028u, 0x00000000u, 0x00747364u, 0x00030005u, 0x0000002au, 0x00000000u, 0x00030005u,
    0x0000002du, 0x00637253u, 0x00040006u, 0x0000002du, 0x00000000u, 0x00637273u, 0x00030005u, 0x0000002fu, 0x00000000u, 0x00040047u,
    0x0000000bu, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000011u, 0x0000000bu, 0x00000018u, 0x00030047u, 0x0000001cu, 0x00000002u,
    0x00050048u, 0x0000001cu, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000027u, 0x00000006u, 0x00000010u, 0x00030047u,
    0x00000028u, 0x00000003u, 0x00040048u, 0x00000028u, 0x00000000u, 0x00000019u, 0x00050048u, 0x00000028u, 0x00000000u, 0x00000023u,
    0x00000000u, 0x00030047u, 0x0000002au, 0x00000019u, 0x00040047u, 0x0000002au, 0x00000021u, 0x00000001u, 0x00040047u, 0x0000002au,
    0x00000022u, 0x00000000u, 0x00040047u, 0x0000002cu, 0x00000006u, 0x00000010u, 0x00030047u, 0x0000002du, 0x00000003u, 0x00040048u,
    0x0000002du, 0x00000000u, 0x00000018u, 0x00050048u, 0x0000002du, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x0000002fu,
    0x00000018u, 0x00040047u, 0x0000002fu, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000002fu, 0x00000022u, 0x00000000u, 0x00040047u,
    0x00000039u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u,
    0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u,
    0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu, 0x00000006u,
    0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u, 0x0004003bu, 0x0000000au, 0x00000011u, 0x00000001u,
    0x0004002bu, 0x00000006u, 0x00000014u, 0x00000100u, 0x0003001eu, 0x0000001cu, 0x00000006u, 0x00040020u, 0x0000001du, 0x00000009u,
    0x0000001cu, 0x0004003bu, 0x0000001du, 0x0000001eu, 0x00000009u, 0x00040015u, 0x0000001fu, 0x00000020u, 0x00000001u, 0x0004002bu,
    0x0000001fu, 0x00000020u, 0x00000000u, 0x00040020u, 0x00000021u, 0x00000009u, 0x00000006u, 0x00020014u, 0x00000024u, 0x00040017u,
    0x00000026u, 0x00000006u, 0x00000004u, 0x0003001du, 0x00000027u, 0x00000026u, 0x0003001eu, 0x00000028u, 0x00000027u, 0x00040020u,
    0x00000029u, 0x00000002u, 0x00000028u, 0x0004003bu, 0x00000029u, 0x0000002au, 0x00000002u, 0x0003001du, 0x0000002cu, 0x00000026u,
    0x0003001eu, 0x0000002du, 0x0000002cu, 0x00040020u, 0x0000002eu, 0x00000002u, 0x0000002du, 0x0004003bu, 0x0000002eu, 0x0000002fu,
    0x00000002u, 0x00040020u, 0x00000031u, 0x00000002u, 0x00000026u, 0x0004002bu, 0x00000006u, 0x00000038u, 0x00000001u, 0x0006002cu,
    0x00000009u, 0x00000039u, 0x00000014u, 0x00000038u, 0x00000038u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
    0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x0004003bu, 0x00000007u, 0x00000010u, 0x00000007u,
    0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x0003003eu,
    0x00000008u, 0x0000000fu, 0x00050041u, 0x0000000du, 0x00000012u, 0x00000011u, 0x0000000cu, 0x0004003du, 0x00000006u, 0x00000013u,
    0x00000012u, 0x00050084u, 0x00000006u, 0x00000015u, 0x00000013u, 0x00000014u, 0x0003003eu, 0x00000010u, 0x00000015u, 0x000200f9u,
    0x00000016u, 0x000200f8u, 0x00000016u, 0x000400f6u, 0x00000018u, 0x00000019u, 0x00000000u, 0x000200f9u, 0x0000001au, 0x000200f8u,
    0x0000001au, 0x0004003du, 0x00000006u, 0x0000001bu, 0x00000008u, 0x00050041u, 0x00000021u, 0x00000022u, 0x0000001eu, 0x00000020u,
    0x0004003du, 0x00000006u, 0x00000023u, 0x00000022u, 0x000500b0u, 0x00000024u, 0x00000025u, 0x0000001bu, 0x00000023u, 0x000400fau,
    0x00000025u, 0x00000017u, 0x00000018u, 0x000200f8u, 0x00000017u, 0x0004003du, 0x00000006u, 0x0000002bu, 0x00000008u, 0x0004003du,
    0x00000006u, 0x00000030u, 0x00000008u, 0x00060041u, 0x00000031u, 0x00000032u, 0x0000002fu, 0x00000020u, 0x00000030u, 0x0004003du,
    0x00000026u, 0x00000033u, 0x00000032u, 0x00060041u, 0x00000031u, 0x00000034u, 0x0000002au, 0x00000020u, 0x0000002bu, 0x0003003eu,
    0x00000034u, 0x00000033u, 0x000200f9u, 0x00000019u, 0x000200f8u, 0x00000019u, 0x0004003du, 0x00000006u, 0x00000035u, 0x00000010u,
    0x0004003du, 0x00000006u, 0x00000036u, 0x00000008u, 0x00050080u, 0x00000006u, 0x00000037u, 0x00000036u, 0x00000035u, 0x0003003eu,
    0x00000008u, 0x00000037u, 0x000200f9u, 0x00000016u, 0x000200f8u, 0x00000018u, 0x000100fdu, 0x00010038u,
};

inline uint32_t find_mem_type_filtered(const VkPhysicalDeviceMemoryProperties& mp,
                                       uint32_t bits,
                                       VkMemoryPropertyFlags req,
                                       VkMemoryPropertyFlags forbid) {
    for (uint32_t i = 0u; i < mp.memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
        const VkMemoryPropertyFlags pf = mp.memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && ((pf & req) == req) && ((pf & forbid) == 0u)) return i;
    }
    return UINT32_MAX;
}

inline double measure_seq_cpu_read_gbps(const void* ptr, size_t bytes, int iters) {
    if (!ptr || bytes < 64u || iters <= 0) return 0.0;
    const auto* p = static_cast<const uint64_t*>(ptr);
    const size_t n = bytes / sizeof(uint64_t);
    const size_t n4 = n & ~size_t(3u);
    volatile uint64_t sink = 0ull;
    // Warmup touch
    uint64_t acc = 0ull;
    for (size_t i = 0u; i < n4; i += 4u) acc ^= p[i] + p[i + 1u] + p[i + 2u] + p[i + 3u];
    sink = acc;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        acc = 0ull;
        for (size_t i = 0u; i < n4; i += 4u) {
            acc += p[i];
            acc ^= p[i + 1u];
            acc += p[i + 2u];
            acc ^= p[i + 3u];
        }
        sink = acc;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    (void)sink;
    if (sec <= 1e-9) return 0.0;
    return (static_cast<double>(n4 * sizeof(uint64_t)) * static_cast<double>(iters)) / (sec * 1e9);
}

} // namespace detail

inline SmMicroProbeResults run_or_load_vk_micro_probe(
    const VkMicroProbeFns& fn,
    VkDevice dev,
    VkQueue q,
    uint32_t qf_idx,
    const VkPhysicalDeviceMemoryProperties& mp,
    const SmDeviceCapabilities& caps,
    const std::string& uuid_hex,
    const std::string& driver_ver_str,
    float timestamp_period_ns,
    uint32_t timestamp_valid_bits) {
    SmMicroProbeResults out{};
    if (const char* e = std::getenv("SMRAST_NO_MICROPROBE"); e && *e && std::atoi(e) != 0) return out;
    if (!dev || !q) return out;

    const std::string cache_path = sm_micro_probe_default_cache_path();
    const std::string key = sm_micro_probe_make_key(uuid_hex, driver_ver_str, caps.is_sw_icd ? "sw" : "hw");
    const bool no_cache_env = (std::getenv("SMRAST_NO_MICROPROBE_CACHE") != nullptr &&
                               std::atoi(std::getenv("SMRAST_NO_MICROPROBE_CACHE")) != 0);
    const char* inst_layers = std::getenv("VK_INSTANCE_LAYERS");
    const bool under_vvl = (inst_layers != nullptr && std::strstr(inst_layers, "validation") != nullptr);
    const bool bypass_cache = no_cache_env || under_vvl;
    const bool force_refresh = bypass_cache ||
                               (std::getenv("SMRAST_REFRESH_MICROPROBE") != nullptr &&
                                std::atoi(std::getenv("SMRAST_REFRESH_MICROPROBE")) != 0);
    if (!force_refresh && !cache_path.empty() && !key.empty()) {
        if (sm_micro_probe_cache_load(cache_path, key, out)) {
            out.from_cache = true;
            out.probe_wall_ms = 0.0;
            return out;
        }
    }

    if (!fn.CreateCommandPool || !fn.DestroyCommandPool || !fn.AllocateCommandBuffers ||
        !fn.BeginCommandBuffer || !fn.EndCommandBuffer || !fn.ResetCommandBuffer ||
        !fn.CreateFence || !fn.DestroyFence || !fn.WaitForFences || !fn.ResetFences ||
        (!fn.QueueSubmit && !fn.QueueSubmit2)) {
        return out;
    }

    const auto wall_t0 = std::chrono::steady_clock::now();
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool qp = VK_NULL_HANDLE;
    std::vector<VkBuffer> bufs;
    std::vector<VkDeviceMemory> mems;
    VkShaderModule smod = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;

    struct Guard {
        const VkMicroProbeFns& fn;
        VkDevice dev;
        VkCommandPool& pool;
        VkFence& fence;
        VkQueryPool& qp;
        std::vector<VkBuffer>& bufs;
        std::vector<VkDeviceMemory>& mems;
        VkShaderModule& smod;
        VkPipelineLayout& pl;
        VkPipeline& pipe;
        ~Guard() {
            if (pipe && fn.DestroyPipeline) fn.DestroyPipeline(dev, pipe, nullptr);
            if (pl && fn.DestroyPipelineLayout) fn.DestroyPipelineLayout(dev, pl, nullptr);
            if (smod && fn.DestroyShaderModule) fn.DestroyShaderModule(dev, smod, nullptr);
            if (qp && fn.DestroyQueryPool) fn.DestroyQueryPool(dev, qp, nullptr);
            for (VkBuffer b : bufs) if (b && fn.DestroyBuffer) fn.DestroyBuffer(dev, b, nullptr);
            for (VkDeviceMemory m : mems) if (m && fn.FreeMemory) fn.FreeMemory(dev, m, nullptr);
            if (fence && fn.DestroyFence) fn.DestroyFence(dev, fence, nullptr);
            if (pool && fn.DestroyCommandPool) fn.DestroyCommandPool(dev, pool, nullptr);
        }
    } guard{fn, dev, pool, fence, qp, bufs, mems, smod, pl, pipe};

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
        VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
    if (fn.CreateCommandPool(dev, &cpci, nullptr, &pool) != VK_SUCCESS || !pool) return out;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
        pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
    if (fn.AllocateCommandBuffers(dev, &cbai, &cb) != VK_SUCCESS || !cb) return out;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    if (fn.CreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS || !fence) return out;

    const bool use_ts = (!caps.is_sw_icd && timestamp_period_ns > 0.0f && timestamp_valid_bits > 0u &&
                         fn.CreateQueryPool && fn.CmdResetQueryPool && fn.CmdWriteTimestamp && fn.GetQueryPoolResults);
    if (use_ts) {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2u, 0};
        if (fn.CreateQueryPool(dev, &qpci, nullptr, &qp) != VK_SUCCESS) qp = VK_NULL_HANDLE;
    }

    auto submit_wait = [&](VkCommandBuffer cmd, uint32_t count) -> bool {
        fn.ResetFences(dev, 1u, &fence);
        VkResult sr = VK_ERROR_UNKNOWN;
        if (fn.QueueSubmit2) {
            VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0u};
            VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0u, nullptr,
                count, count ? &cbsi : nullptr, 0u, nullptr};
            sr = fn.QueueSubmit2(q, 1u, &si2, fence);
        } else {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr,
                count, count ? &cmd : nullptr, 0u, nullptr};
            sr = fn.QueueSubmit(q, 1u, &si, fence);
        }
        if (sr != VK_SUCCESS) return false;
        return fn.WaitForFences(dev, 1u, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS;
    };

    auto alloc_buf = [&](VkDeviceSize sz, VkBufferUsageFlags usage, uint32_t mti,
                         VkBuffer& ob, VkDeviceMemory& om, void** mapped = nullptr) -> bool {
        if (!fn.CreateBuffer || !fn.GetBufferMemoryRequirements || !fn.AllocateMemory || !fn.BindBufferMemory) return false;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (fn.CreateBuffer(dev, &bci, nullptr, &ob) != VK_SUCCESS || !ob) return false;
        VkMemoryRequirements mr{};
        fn.GetBufferMemoryRequirements(dev, ob, &mr);
        if ((mr.memoryTypeBits & (1u << mti)) == 0u) { fn.DestroyBuffer(dev, ob, nullptr); ob = VK_NULL_HANDLE; return false; }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
        if (fn.AllocateMemory(dev, &mai, nullptr, &om) != VK_SUCCESS || !om ||
            fn.BindBufferMemory(dev, ob, om, 0) != VK_SUCCESS) {
            fn.DestroyBuffer(dev, ob, nullptr);
            if (om && fn.FreeMemory) fn.FreeMemory(dev, om, nullptr);
            ob = VK_NULL_HANDLE; om = VK_NULL_HANDLE;
            return false;
        }
        bufs.push_back(ob);
        mems.push_back(om);
        if (mapped && fn.MapMemory) {
            if (fn.MapMemory(dev, om, 0, sz, 0, mapped) != VK_SUCCESS) *mapped = nullptr;
        }
        return true;
    };

    // (a) VRAM->VRAM (sized to exceed L2 when VRAM permits) vs VRAM->HOST (PCIe D2H) bandwidth
    if (fn.CmdCopyBuffer && fn.CreateBuffer && fn.GetBufferMemoryRequirements) {
        const uint64_t avail_vram = (caps.has_memory_budget && caps.vram_budget_bytes > caps.vram_usage_bytes)
            ? (caps.vram_budget_bytes - caps.vram_usage_bytes)
            : caps.vram_total_bytes;
        VkDeviceSize vram_sz = 4ull << 20;
        if (caps.vram_total_bytes >= (32ull << 30) && avail_vram >= (2ull << 30)) {
            vram_sz = 128ull << 20;
        } else if (avail_vram >= (1ull << 30)) {
            vram_sz = 64ull << 20;
        } else if (avail_vram == 0ull || avail_vram >= (256ull << 20)) {
            vram_sz = 16ull << 20;
        }
        const VkDeviceSize pcie_sz = (avail_vram == 0ull || avail_vram >= (256ull << 20))
            ? (16ull << 20) : (4ull << 20);
        constexpr int kVramCopies = 2;
        constexpr int kPcieCopies = 3;
        VkBuffer probe_b = VK_NULL_HANDLE;
        VkBufferCreateInfo pbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, std::max(vram_sz, pcie_sz),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (fn.CreateBuffer(dev, &pbci, nullptr, &probe_b) == VK_SUCCESS && probe_b) {
            VkMemoryRequirements mr{};
            fn.GetBufferMemoryRequirements(dev, probe_b, &mr);
            fn.DestroyBuffer(dev, probe_b, nullptr);
            uint32_t dl_mti = detail::find_mem_type_filtered(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            if (dl_mti == UINT32_MAX) dl_mti = detail::find_mem_type_filtered(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u);
            uint32_t hv_mti = detail::find_mem_type_filtered(mp, mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0u);
            if (hv_mti == UINT32_MAX) hv_mti = detail::find_mem_type_filtered(mp, mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0u);

            VkBuffer dl_a = VK_NULL_HANDLE, dl_b = VK_NULL_HANDLE, hv_dst = VK_NULL_HANDLE;
            VkDeviceMemory ma = VK_NULL_HANDLE, mb = VK_NULL_HANDLE, mh = VK_NULL_HANDLE;
            const bool ok_a = (dl_mti != UINT32_MAX) && alloc_buf(vram_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dl_mti, dl_a, ma);
            const bool ok_b = ok_a && alloc_buf(vram_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dl_mti, dl_b, mb);
            const bool ok_h = ok_a && (hv_mti != UINT32_MAX) && alloc_buf(pcie_sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, hv_mti, hv_dst, mh);

            auto bench_copy = [&](VkBuffer src, VkBuffer dst, VkDeviceSize sz, int copies) -> double {
                VkBufferCopy reg{0, 0, sz};
                VkMemoryBarrier mb_tr{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                // Warmup 1 copy
                fn.ResetCommandBuffer(cb, 0);
                fn.BeginCommandBuffer(cb, &bi);
                fn.CmdCopyBuffer(cb, src, dst, 1u, &reg);
                fn.EndCommandBuffer(cb);
                if (!submit_wait(cb, 1u)) return 0.0;
                // Timed copies separated by TRANSFER barrier to prevent WAW hazard/coalescing
                fn.ResetCommandBuffer(cb, 0);
                fn.BeginCommandBuffer(cb, &bi);
                if (qp) {
                    fn.CmdResetQueryPool(cb, qp, 0u, 2u);
                    fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0u);
                }
                for (int i = 0; i < copies; ++i) {
                    fn.CmdCopyBuffer(cb, src, dst, 1u, &reg);
                    if (i + 1 < copies && fn.CmdPipelineBarrier) {
                        fn.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                              0u, 1u, &mb_tr, 0u, nullptr, 0u, nullptr);
                    }
                }
                if (qp) fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, qp, 1u);
                fn.EndCommandBuffer(cb);
                const auto ht0 = std::chrono::steady_clock::now();
                if (!submit_wait(cb, 1u)) return 0.0;
                const double host_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ht0).count();
                double sec = host_sec;
                if (qp) {
                    uint64_t ts[2]{0ull, 0ull};
                    if (fn.GetQueryPoolResults(dev, qp, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                        const uint64_t mask = (timestamp_valid_bits >= 64u) ? ~0ull : ((1ull << timestamp_valid_bits) - 1ull);
                        const uint64_t diff = (ts[1] - ts[0]) & mask;
                        const uint64_t half = (timestamp_valid_bits >= 64u) ? (1ull << 63) : (1ull << (timestamp_valid_bits - 1u));
                        const double gpu_sec = (diff < half)
                            ? (static_cast<double>(diff) * static_cast<double>(timestamp_period_ns) * 1e-9) : 0.0;
                        if (gpu_sec > 1e-8) sec = gpu_sec;
                    }
                }
                return (sec > 1e-8) ? (static_cast<double>(sz) * static_cast<double>(copies)) / (sec * 1e9) : 0.0;
            };

            auto bench_cs_copy = [&](VkBuffer src, VkBuffer dst, VkDeviceSize sz, int copies) -> double {
                if (!fn.CreateShaderModule || !fn.DestroyShaderModule || !fn.CreateDescriptorSetLayout ||
                    !fn.DestroyDescriptorSetLayout || !fn.CreatePipelineLayout || !fn.DestroyPipelineLayout ||
                    !fn.CreateComputePipelines || !fn.DestroyPipeline || !fn.CreateDescriptorPool ||
                    !fn.DestroyDescriptorPool || !fn.AllocateDescriptorSets || !fn.UpdateDescriptorSets ||
                    !fn.CmdBindPipeline || !fn.CmdBindDescriptorSets || !fn.CmdPushConstants || !fn.CmdDispatch)
                    return 0.0;
                const uint32_t vec_cnt = static_cast<uint32_t>(sz / 16ull);
                if (vec_cnt == 0u) return 0.0;
                VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
                VkPipelineLayout cpl = VK_NULL_HANDLE;
                VkShaderModule csm = VK_NULL_HANDLE;
                VkPipeline cpipe = VK_NULL_HANDLE;
                VkDescriptorPool dpool = VK_NULL_HANDLE;
                auto cleanup_cs = [&]() {
                    if (dpool) fn.DestroyDescriptorPool(dev, dpool, nullptr);
                    if (cpipe) fn.DestroyPipeline(dev, cpipe, nullptr);
                    if (csm) fn.DestroyShaderModule(dev, csm, nullptr);
                    if (cpl) fn.DestroyPipelineLayout(dev, cpl, nullptr);
                    if (dsl) fn.DestroyDescriptorSetLayout(dev, dsl, nullptr);
                };
                VkDescriptorSetLayoutBinding bs[2]{};
                bs[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                bs[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u, 2u, bs};
                VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(uint32_t)};
                VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u, 1u, &dsl, 1u, &pcr};
                VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u,
                                              sizeof(detail::kCopyComputeSpirv), detail::kCopyComputeSpirv};
                if (fn.CreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) != VK_SUCCESS || !dsl ||
                    fn.CreatePipelineLayout(dev, &plci, nullptr, &cpl) != VK_SUCCESS || !cpl ||
                    fn.CreateShaderModule(dev, &smci, nullptr, &csm) != VK_SUCCESS || !csm) {
                    cleanup_cs(); return 0.0;
                }
                VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0u,
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", nullptr},
                    cpl, VK_NULL_HANDLE, -1};
                if (fn.CreateComputePipelines(dev, VK_NULL_HANDLE, 1u, &cpci, nullptr, &cpipe) != VK_SUCCESS || !cpipe) {
                    cleanup_cs(); return 0.0;
                }
                VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u};
                VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 1u, 1u, &ps};
                VkDescriptorSet ds = VK_NULL_HANDLE;
                if (fn.CreateDescriptorPool(dev, &dpci, nullptr, &dpool) != VK_SUCCESS || !dpool) {
                    cleanup_cs(); return 0.0;
                }
                VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1u, &dsl};
                if (fn.AllocateDescriptorSets(dev, &dsai, &ds) != VK_SUCCESS || !ds) {
                    cleanup_cs(); return 0.0;
                }
                VkDescriptorBufferInfo dbis[2]{{src, 0u, sz}, {dst, 0u, sz}};
                VkWriteDescriptorSet ws[2]{};
                ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[0], nullptr};
                ws[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[1], nullptr};
                fn.UpdateDescriptorSets(dev, 2u, ws, 0u, nullptr);
                const uint32_t wg = std::max(1u, std::min<uint32_t>((vec_cnt + 255u) / 256u, 32768u));
                VkMemoryBarrier mb_cs{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                auto rec_disp = [&]() {
                    fn.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cpipe);
                    fn.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cpl, 0u, 1u, &ds, 0u, nullptr);
                    fn.CmdPushConstants(cb, cpl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(uint32_t), &vec_cnt);
                    fn.CmdDispatch(cb, wg, 1u, 1u);
                };
                fn.ResetCommandBuffer(cb, 0);
                fn.BeginCommandBuffer(cb, &bi);
                rec_disp();
                fn.EndCommandBuffer(cb);
                if (!submit_wait(cb, 1u)) { cleanup_cs(); return 0.0; }
                fn.ResetCommandBuffer(cb, 0);
                fn.BeginCommandBuffer(cb, &bi);
                if (qp) {
                    fn.CmdResetQueryPool(cb, qp, 0u, 2u);
                    fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0u);
                }
                for (int i = 0; i < copies; ++i) {
                    rec_disp();
                    if (i + 1 < copies && fn.CmdPipelineBarrier) {
                        fn.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                              0u, 1u, &mb_cs, 0u, nullptr, 0u, nullptr);
                    }
                }
                if (qp) fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1u);
                fn.EndCommandBuffer(cb);
                const auto ht0 = std::chrono::steady_clock::now();
                if (!submit_wait(cb, 1u)) { cleanup_cs(); return 0.0; }
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ht0).count();
                if (qp) {
                    uint64_t ts[2]{0ull, 0ull};
                    if (fn.GetQueryPoolResults(dev, qp, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                        const uint64_t mask = (timestamp_valid_bits >= 64u) ? ~0ull : ((1ull << timestamp_valid_bits) - 1ull);
                        const uint64_t diff = (ts[1] - ts[0]) & mask;
                        const uint64_t half = (timestamp_valid_bits >= 64u) ? (1ull << 63) : (1ull << (timestamp_valid_bits - 1u));
                        const double gpu_sec = (diff < half)
                            ? (static_cast<double>(diff) * static_cast<double>(timestamp_period_ns) * 1e-9) : 0.0;
                        if (gpu_sec > 1e-8) sec = gpu_sec;
                    }
                }
                cleanup_cs();
                return (sec > 1e-8) ? (static_cast<double>(sz) * static_cast<double>(copies)) / (sec * 1e9) : 0.0;
            };

            if (ok_b) {
                out.vram_ce_bw_gbps = bench_copy(dl_a, dl_b, vram_sz, kVramCopies);
                out.vram_cs_bw_gbps = bench_cs_copy(dl_a, dl_b, vram_sz, kVramCopies);
                out.vram_bw_gbps = std::max(out.vram_ce_bw_gbps, out.vram_cs_bw_gbps);
            }
            if (ok_h) out.pcie_d2h_bw_gbps = bench_copy(dl_a, hv_dst, std::min(vram_sz, pcie_sz), kPcieCopies);
            if (out.vram_bw_gbps > 0.0 && out.pcie_d2h_bw_gbps > 0.01) {
                out.vram_to_pcie_ratio = out.vram_bw_gbps / out.pcie_d2h_bw_gbps;
            }
        }
    }

    // (b) HOST_CACHED (4 MiB) vs HOST_COHERENT non-cached/WC (512 KiB) sequential CPU read speed
    if (fn.CreateBuffer && fn.GetBufferMemoryRequirements && fn.MapMemory) {
        VkBuffer probe_b = VK_NULL_HANDLE;
        VkBufferCreateInfo pbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 4ull << 20,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (fn.CreateBuffer(dev, &pbci, nullptr, &probe_b) == VK_SUCCESS && probe_b) {
            VkMemoryRequirements mr{};
            fn.GetBufferMemoryRequirements(dev, probe_b, &mr);
            fn.DestroyBuffer(dev, probe_b, nullptr);
            const uint32_t cached_mti = detail::find_mem_type_filtered(mp, mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0u);
            uint32_t wc_mti = detail::find_mem_type_filtered(mp, mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (wc_mti == UINT32_MAX) {
                wc_mti = detail::find_mem_type_filtered(mp, mr.memoryTypeBits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            }
            if (cached_mti != UINT32_MAX) {
                constexpr VkDeviceSize kCSz = 4ull << 20;
                VkBuffer cb_buf = VK_NULL_HANDLE; VkDeviceMemory cm = VK_NULL_HANDLE; void* cp = nullptr;
                if (alloc_buf(kCSz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, cached_mti, cb_buf, cm, &cp) && cp) {
                    std::memset(cp, 0x5A, static_cast<size_t>(kCSz));
                    out.host_cached_read_gbps = detail::measure_seq_cpu_read_gbps(cp, static_cast<size_t>(kCSz), 2);
                    if (fn.UnmapMemory) fn.UnmapMemory(dev, cm);
                }
            }
            if (wc_mti != UINT32_MAX && wc_mti != cached_mti) {
                constexpr VkDeviceSize kWSz = 512ull << 10;
                VkBuffer wb = VK_NULL_HANDLE; VkDeviceMemory wm = VK_NULL_HANDLE; void* wp = nullptr;
                if (alloc_buf(kWSz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, wc_mti, wb, wm, &wp) && wp) {
                    std::memset(wp, 0x3C, static_cast<size_t>(kWSz));
                    out.host_wc_read_gbps = detail::measure_seq_cpu_read_gbps(wp, static_cast<size_t>(kWSz), 1);
                    if (fn.UnmapMemory) fn.UnmapMemory(dev, wm);
                }
            }
        }
    }

    // (c) Empty QueueSubmit(2) latency (median of 8 after 1 warmup)
    if (submit_wait(VK_NULL_HANDLE, 0u)) {
        std::vector<double> us;
        us.reserve(8u);
        for (int i = 0; i < 8; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!submit_wait(VK_NULL_HANDLE, 0u)) break;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (!us.empty()) {
            std::sort(us.begin(), us.end());
            out.empty_submit_us = us[us.size() / 2u];
        }
    }

    // (d) Minimal SPIR-V compute pipeline JIT compile latency
    if (fn.CreateShaderModule && fn.CreatePipelineLayout && fn.CreateComputePipelines) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
            sizeof(detail::kNoopComputeSpirv), detail::kNoopComputeSpirv};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 0, nullptr};
        const auto jt0 = std::chrono::steady_clock::now();
        if (fn.CreateShaderModule(dev, &smci, nullptr, &smod) == VK_SUCCESS && smod &&
            fn.CreatePipelineLayout(dev, &plci, nullptr, &pl) == VK_SUCCESS && pl) {
            VkComputePipelineCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pci.stage.module = smod;
            pci.stage.pName = "main";
            pci.layout = pl;
            if (fn.CreateComputePipelines(dev, VK_NULL_HANDLE, 1u, &pci, nullptr, &pipe) == VK_SUCCESS && pipe) {
                out.spirv_jit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - jt0).count();
            }
        }
    }

    out.probe_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
    out.valid = (out.vram_bw_gbps > 0.0 || out.pcie_d2h_bw_gbps > 0.0 || out.empty_submit_us > 0.0 || out.spirv_jit_ms > 0.0);
    if (out.valid && !bypass_cache && !cache_path.empty() && !key.empty()) {
        (void)sm_micro_probe_cache_save(cache_path, key, out);
    }
    return out;
}

} // namespace smrast::common
