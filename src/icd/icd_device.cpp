// icd_device.cpp — Linear+STORAGE coherence probe, compute state/barrier coalescer, and CreateDevice
#include "icd_local.h"

// =============================================================================
// Device Creation (Maps ALL work to H20 Pure Compute Queue qf[2] + Int64 Atomics!)
// =============================================================================
static void sm_init_device_queues_and_dag(SmDevice* dev, SmPhysicalDevice* spd,
                                          VkDevice rdev, const uint32_t req_qf[3], uint32_t n_queues) {
    dev->queues.reserve(n_queues);
    for (uint32_t qi = 0; qi < n_queues; ++qi) {
        auto* sq = new SmQueue();
        set_loader_magic_value(sq);
        sq->dev = dev;
        sq->q_idx = qi;
        dev->fn.GetDeviceQueue(rdev, spd->backend_compute_qf, qi, &sq->real_q);
        dev->queues.push_back(sq);
    }
    uint32_t q_cursor = 0;
    for (uint32_t f = 0; f < 3u; ++f) {
        for (uint32_t k = 0; k < req_qf[f]; ++k) {
            uint32_t idx = (q_cursor < n_queues) ? q_cursor++ : (k % n_queues);
            dev->qf_queues[f].push_back(dev->queues[idx]);
        }
    }
    dev->main_queue = !dev->qf_queues[0].empty() ? dev->qf_queues[0][0] : dev->queues[0];
    // v1.9 Reserve remaining dedicated backend compute queues (qf[2] q[q_cursor..n_queues-1]) for internal Multi-Queue Async Compute DAG!
    for (uint32_t qi = q_cursor; qi < n_queues; ++qi) {
        dev->dag_async_queues.push_back(dev->queues[qi]);
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        dev->dag_lane_sem[i] = VK_NULL_HANDLE;
        dev->dag_lane_seq[i].store(0ULL, std::memory_order_relaxed);
    }
    if (!dev->dag_async_queues.empty() && dev->fn.QueueSubmit2 != nullptr) {
        uint32_t num_lanes = 1u + (uint32_t)std::min<size_t>(dev->dag_async_queues.size(), 7u);
        VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &stci, 0};
        bool ok_sems = true;
        for (uint32_t L = 0; L < num_lanes; ++L) {
            if (dev->fn.CreateSemaphore(dev->real_dev, &sci, nullptr, &dev->dag_lane_sem[L]) != VK_SUCCESS) {
                ok_sems = false;
                break;
            }
        }
        if (!ok_sems) {
            for (uint32_t L = 0; L < 8u; ++L) {
                if (dev->dag_lane_sem[L]) {
                    dev->fn.DestroySemaphore(dev->real_dev, dev->dag_lane_sem[L], nullptr);
                    dev->dag_lane_sem[L] = VK_NULL_HANDLE;
                }
            }
            dev->dag_async_queues.clear();
        }
    }

}

// Empirical hardware/driver conformance probe (zero driver-version checks):
// Verify whether VK_IMAGE_TILING_LINEAR + VK_IMAGE_USAGE_STORAGE_BIT writes via imageStore()
// land at pitch-linear offsets coherent with an aliased STORAGE_BUFFER on this GPU/driver.
static void sm_probe_linear_storage_coherence(SmDevice* dev, SmPhysicalDevice* spd) {
    dev->linear_storage_image_coherent = false;
    if (dev->pd->profile.enable_linear_aliasing &&
        !sm_config().disable_linear_alias &&
        true &&
        dev->main_queue != nullptr && dev->main_queue->real_q != VK_NULL_HANDLE) {
        static const uint32_t kLinearStorageProbeSpv[] = {
            0x07230203u, 0x00010300u, 0x0008000bu, 0x00000026u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0006000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00060010u, 0x00000004u,
            0x00000011u, 0x00000020u, 0x00000004u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001ccu, 0x00040005u,
            0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u, 0x00000070u, 0x00080005u, 0x0000000cu,
            0x475f6c67u, 0x61626f6cu, 0x766e496cu, 0x7461636fu, 0x496e6f69u, 0x00000044u, 0x00030005u, 0x00000011u,
            0x00676d69u, 0x00040047u, 0x0000000cu, 0x0000000bu, 0x0000001cu, 0x00030047u, 0x00000011u, 0x00000019u,
            0x00040047u, 0x00000011u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000011u, 0x00000022u, 0x00000000u,
            0x00040047u, 0x00000025u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
            0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000007u, 0x00000006u,
            0x00000002u, 0x00040020u, 0x00000008u, 0x00000007u, 0x00000007u, 0x00040017u, 0x0000000au, 0x00000006u,
            0x00000003u, 0x00040020u, 0x0000000bu, 0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu, 0x0000000cu,
            0x00000001u, 0x00090019u, 0x0000000fu, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u,
            0x00000002u, 0x00000021u, 0x00040020u, 0x00000010u, 0x00000000u, 0x0000000fu, 0x0004003bu, 0x00000010u,
            0x00000011u, 0x00000000u, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x00040017u, 0x00000015u,
            0x00000014u, 0x00000002u, 0x0004002bu, 0x00000006u, 0x00000017u, 0x00000001u, 0x00040020u, 0x00000018u,
            0x00000007u, 0x00000006u, 0x0004002bu, 0x00000006u, 0x0000001bu, 0x00000020u, 0x0004002bu, 0x00000006u,
            0x0000001du, 0x00000000u, 0x00040017u, 0x00000022u, 0x00000006u, 0x00000004u, 0x0004002bu, 0x00000006u,
            0x00000024u, 0x00000004u, 0x0006002cu, 0x0000000au, 0x00000025u, 0x0000001bu, 0x00000024u, 0x00000017u,
            0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu,
            0x00000008u, 0x00000009u, 0x00000007u, 0x0004003du, 0x0000000au, 0x0000000du, 0x0000000cu, 0x0007004fu,
            0x00000007u, 0x0000000eu, 0x0000000du, 0x0000000du, 0x00000000u, 0x00000001u, 0x0003003eu, 0x00000009u,
            0x0000000eu, 0x0004003du, 0x0000000fu, 0x00000012u, 0x00000011u, 0x0004003du, 0x00000007u, 0x00000013u,
            0x00000009u, 0x0004007cu, 0x00000015u, 0x00000016u, 0x00000013u, 0x00050041u, 0x00000018u, 0x00000019u,
            0x00000009u, 0x00000017u, 0x0004003du, 0x00000006u, 0x0000001au, 0x00000019u, 0x00050084u, 0x00000006u,
            0x0000001cu, 0x0000001au, 0x0000001bu, 0x00050041u, 0x00000018u, 0x0000001eu, 0x00000009u, 0x0000001du,
            0x0004003du, 0x00000006u, 0x0000001fu, 0x0000001eu, 0x00050080u, 0x00000006u, 0x00000020u, 0x0000001cu,
            0x0000001fu, 0x00050080u, 0x00000006u, 0x00000021u, 0x00000020u, 0x00000017u, 0x00070050u, 0x00000022u,
            0x00000023u, 0x00000021u, 0x0000001du, 0x0000001du, 0x0000001du, 0x00040063u, 0x00000012u, 0x00000016u,
            0x00000023u, 0x000100fdu, 0x00010038u,
        };
        constexpr uint32_t kPW = 32u, kPH = 4u;
        VkImage pimg = VK_NULL_HANDLE;
        VkBuffer pbuf = VK_NULL_HANDLE, rbuf = VK_NULL_HANDLE;
        VkDeviceMemory pmem = VK_NULL_HANDLE, rmem = VK_NULL_HANDLE;
        VkImageView piv = VK_NULL_HANDLE;
        VkDescriptorSetLayout pdsl = VK_NULL_HANDLE;
        VkPipelineLayout ppl = VK_NULL_HANDLE;
        VkShaderModule psm = VK_NULL_HANDLE;
        VkPipeline ppipe = VK_NULL_HANDLE;
        VkDescriptorPool pdp = VK_NULL_HANDLE;
        VkCommandPool pcp = VK_NULL_HANDLE;
        VkCommandBuffer pcb = VK_NULL_HANDLE;
        VkImageCreateInfo pimci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, VK_IMAGE_CREATE_ALIAS_BIT,
            VK_IMAGE_TYPE_2D, VK_FORMAT_R32_UINT, {kPW, kPH, 1u}, 1u, 1u, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_LINEAR,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        uint32_t mismatches = kPW * kPH;
        VkSubresourceLayout psl{};
        if (dev->fn.CreateImage(dev->real_dev, &pimci, nullptr, &pimg) == VK_SUCCESS) {
            VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
            dev->fn.GetImageSubresourceLayout(dev->real_dev, pimg, &sub, &psl);
            VkMemoryRequirements imr{};
            dev->fn.GetImageMemoryRequirements(dev->real_dev, pimg, &imr);
            if (psl.offset == 0 && psl.rowPitch >= kPW * 4u && (psl.rowPitch & 3u) == 0 && psl.rowPitch * kPH <= imr.size) {
                VkDeviceSize bsz = std::max<VkDeviceSize>(256, imr.size);
                VkBufferCreateInfo pbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_SHARING_MODE_EXCLUSIVE};
                VkBufferCreateInfo rbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
                if (dev->fn.CreateBuffer(dev->real_dev, &pbci, nullptr, &pbuf) == VK_SUCCESS &&
                    dev->fn.CreateBuffer(dev->real_dev, &rbci, nullptr, &rbuf) == VK_SUCCESS) {
                    VkMemoryRequirements bmr{}, rmr{};
                    dev->fn.GetBufferMemoryRequirements(dev->real_dev, pbuf, &bmr);
                    dev->fn.GetBufferMemoryRequirements(dev->real_dev, rbuf, &rmr);
                    uint32_t common = imr.memoryTypeBits & bmr.memoryTypeBits;
                    VkMemoryAllocateInfo pmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, std::max(imr.size, bmr.size),
                        sm_find_mem_type(dev->pd, common, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                    VkMemoryAllocateInfo rmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, rmr.size,
                        sm_find_mem_type(dev->pd, rmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, pimg,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_UINT, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    VkDescriptorSetLayoutBinding dlb{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dlb};
                    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(kLinearStorageProbeSpv), kLinearStorageProbeSpv};
                    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
                    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
                    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, spd->backend_compute_qf};
                    if (common != 0 &&
                        dev->fn.AllocateMemory(dev->real_dev, &pmai, nullptr, &pmem) == VK_SUCCESS &&
                        dev->fn.AllocateMemory(dev->real_dev, &rmai, nullptr, &rmem) == VK_SUCCESS &&
                        dev->fn.BindImageMemory(dev->real_dev, pimg, pmem, 0) == VK_SUCCESS &&
                        dev->fn.BindBufferMemory(dev->real_dev, pbuf, pmem, 0) == VK_SUCCESS &&
                        dev->fn.BindBufferMemory(dev->real_dev, rbuf, rmem, 0) == VK_SUCCESS &&
                        dev->fn.CreateImageView(dev->real_dev, &ivci, nullptr, &piv) == VK_SUCCESS &&
                        dev->fn.CreateDescriptorSetLayout(dev->real_dev, &dlci, nullptr, &pdsl) == VK_SUCCESS &&
                        dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &psm) == VK_SUCCESS &&
                        dev->fn.CreateDescriptorPool(dev->real_dev, &dpci, nullptr, &pdp) == VK_SUCCESS &&
                        dev->fn.CreateCommandPool(dev->real_dev, &cpci, nullptr, &pcp) == VK_SUCCESS) {
                        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &pdsl, 0, nullptr};
                        VkDescriptorSet pds = VK_NULL_HANDLE;
                        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pdp, 1, &pdsl};
                        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pcp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
                        if (dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &ppl) == VK_SUCCESS &&
                            dev->fn.AllocateDescriptorSets(dev->real_dev, &dsai, &pds) == VK_SUCCESS &&
                            dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, &pcb) == VK_SUCCESS) {
                            VkComputePipelineCreateInfo cci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, psm, "main", nullptr}, ppl};
                            if (dev->fn.CreateComputePipelines(dev->real_dev, VK_NULL_HANDLE, 1, &cci, nullptr, &ppipe) == VK_SUCCESS) {
                                VkDescriptorImageInfo dii{VK_NULL_HANDLE, piv, VK_IMAGE_LAYOUT_GENERAL};
                                VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pds, 0, 0, 1,
                                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii, nullptr, nullptr};
                                dev->fn.UpdateDescriptorSets(dev->real_dev, 1, &wds, 0, nullptr);
                                VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                                if (dev->fn.BeginCommandBuffer(pcb, &cbi) == VK_SUCCESS) {
                                    VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                        pimg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                                    dev->fn.CmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                               0, 0, nullptr, 0, nullptr, 1, &imb);
                                    dev->fn.CmdBindPipeline(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, ppipe);
                                    dev->fn.CmdBindDescriptorSets(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, ppl, 0, 1, &pds, 0, nullptr);
                                    dev->fn.CmdDispatch(pcb, 1, 1, 1);
                                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                                    dev->fn.CmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                               0, 1, &mb, 0, nullptr, 0, nullptr);
                                    VkBufferCopy bc{0, 0, psl.rowPitch * kPH};
                                    dev->fn.CmdCopyBuffer(pcb, pbuf, rbuf, 1, &bc);
                                    dev->fn.EndCommandBuffer(pcb);
                                    VkSubmitInfo subi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                                    subi.commandBufferCount = 1; subi.pCommandBuffers = &pcb;
                                    if (dev->fn.QueueSubmit(dev->main_queue->real_q, 1, &subi, VK_NULL_HANDLE) == VK_SUCCESS &&
                                        dev->fn.QueueWaitIdle(dev->main_queue->real_q) == VK_SUCCESS) {
                                        void* rp = nullptr;
                                        if (dev->fn.MapMemory(dev->real_dev, rmem, 0, psl.rowPitch * kPH, 0, &rp) == VK_SUCCESS && rp) {
                                            const uint32_t* w = reinterpret_cast<const uint32_t*>(rp);
                                            const uint32_t stride_u32 = (uint32_t)(psl.rowPitch / 4u);
                                            mismatches = 0;
                                            for (uint32_t y = 0; y < kPH; ++y) {
                                                for (uint32_t x = 0; x < kPW; ++x) {
                                                    if (w[y * stride_u32 + x] != y * kPW + x + 1u) ++mismatches;
                                                }
                                            }
                                            dev->fn.UnmapMemory(dev->real_dev, rmem);
                                            dev->linear_storage_image_coherent = (mismatches == 0u);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (ppipe) dev->fn.DestroyPipeline(dev->real_dev, ppipe, nullptr);
        if (ppl)   dev->fn.DestroyPipelineLayout(dev->real_dev, ppl, nullptr);
        if (psm)   dev->fn.DestroyShaderModule(dev->real_dev, psm, nullptr);
        if (pdp)   dev->fn.DestroyDescriptorPool(dev->real_dev, pdp, nullptr);
        if (pdsl)  dev->fn.DestroyDescriptorSetLayout(dev->real_dev, pdsl, nullptr);
        if (pcp)   dev->fn.DestroyCommandPool(dev->real_dev, pcp, nullptr);
        if (piv)   dev->fn.DestroyImageView(dev->real_dev, piv, nullptr);
        if (pimg)  dev->fn.DestroyImage(dev->real_dev, pimg, nullptr);
        if (pbuf)  dev->fn.DestroyBuffer(dev->real_dev, pbuf, nullptr);
        if (rbuf)  dev->fn.DestroyBuffer(dev->real_dev, rbuf, nullptr);
        if (pmem)  dev->fn.FreeMemory(dev->real_dev, pmem, nullptr);
        if (rmem)  dev->fn.FreeMemory(dev->real_dev, rmem, nullptr);
        fprintf(stderr, "[SmRast] Linear+STORAGE coherence probe: %s (rowPitch=%llu, mismatches=%u/%u)\n",
                dev->linear_storage_image_coherent ? "PASS (zero-copy LINEAR enabled)" : "FAIL (routing STORAGE RTs to OPTIMAL direct_storage)",
                (unsigned long long)psl.rowPitch, mismatches, kPW * kPH);
    }

}


// ============================================================================
// P1-3: Centralized SW ICD Backend Compute State Dedup & Barrier Coalescer
// ============================================================================
namespace {

struct SmBackendCbEntry {
    BackendDevFns* raw = nullptr;
    VkDevice real_dev = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    smrast::BackendCbFilterState st;
};

struct SmBackendFilterRegistry {
    std::mutex mtx;
    std::unordered_map<VkDevice, BackendDevFns*> dev_raw;
    std::unordered_map<VkCommandBuffer, std::unique_ptr<SmBackendCbEntry>> cbs;
    std::atomic<uint64_t> epoch{1ull};
    std::atomic<uint64_t> pipe_total{0ull};
    std::atomic<uint64_t> pipe_elided{0ull};
    std::atomic<uint64_t> ds_total{0ull};
    std::atomic<uint64_t> ds_elided{0ull};
    std::atomic<uint64_t> bar_total{0ull};
    std::atomic<uint64_t> bar_elided{0ull};
    std::atomic<bool> printed{false};
    void print_summary(bool force = false) {
        if (!sm_config().debug_cb_filter) return;
        if (!force && printed.exchange(true)) return;
        uint64_t pt = pipe_total.load(), pe = pipe_elided.load();
        uint64_t dt = ds_total.load(), de = ds_elided.load();
        uint64_t bt = bar_total.load(), be = bar_elided.load();
        if (pt == 0 && dt == 0 && bt == 0) return;
        fprintf(stderr,
                "[SmRast][CbFilter] pipe_bind=%llu/%llu (elided %.1f%%) ds_bind=%llu/%llu (elided %.1f%%) barriers=%llu/%llu (elided %.1f%%)\n",
                (unsigned long long)(pt - pe), (unsigned long long)pt, pt ? 100.0 * pe / pt : 0.0,
                (unsigned long long)(dt - de), (unsigned long long)dt, dt ? 100.0 * de / dt : 0.0,
                (unsigned long long)(bt - be), (unsigned long long)bt, bt ? 100.0 * be / bt : 0.0);
    }
    void print_summary_once() { print_summary(false); }
    ~SmBackendFilterRegistry() { print_summary_once(); }
};

SmBackendFilterRegistry& sm_cb_filter_reg() {
    static SmBackendFilterRegistry reg;
    return reg;
}

thread_local VkCommandBuffer t_sm_filter_last_cb = VK_NULL_HANDLE;
thread_local SmBackendCbEntry* t_sm_filter_last_ent = nullptr;
thread_local uint64_t t_sm_filter_last_epoch = 0ull;

static inline SmBackendCbEntry* sm_cb_filter_get(VkCommandBuffer cb) {
    auto& reg = sm_cb_filter_reg();
    const uint64_t ep = reg.epoch.load(std::memory_order_acquire);
    if (__builtin_expect(cb == t_sm_filter_last_cb && ep == t_sm_filter_last_epoch && t_sm_filter_last_ent != nullptr, 1)) {
        return t_sm_filter_last_ent;
    }
    std::lock_guard<std::mutex> lk(reg.mtx);
    auto it = reg.cbs.find(cb);
    if (it == reg.cbs.end()) return nullptr;
    t_sm_filter_last_cb = cb;
    t_sm_filter_last_ent = it->second.get();
    t_sm_filter_last_epoch = reg.epoch.load(std::memory_order_acquire);
    return t_sm_filter_last_ent;
}

static inline void sm_cb_filter_flush_stats(SmBackendCbEntry* ent) {
    auto& reg = sm_cb_filter_reg();
    auto& st = ent->st;
    if (st.pipe_total) { reg.pipe_total.fetch_add(st.pipe_total, std::memory_order_relaxed); st.pipe_total = 0; }
    if (st.pipe_elided) { reg.pipe_elided.fetch_add(st.pipe_elided, std::memory_order_relaxed); st.pipe_elided = 0; }
    if (st.ds_total) { reg.ds_total.fetch_add(st.ds_total, std::memory_order_relaxed); st.ds_total = 0; }
    if (st.ds_elided) { reg.ds_elided.fetch_add(st.ds_elided, std::memory_order_relaxed); st.ds_elided = 0; }
    if (st.bar_total) { reg.bar_total.fetch_add(st.bar_total, std::memory_order_relaxed); st.bar_total = 0; }
    if (st.bar_elided) { reg.bar_elided.fetch_add(st.bar_elided, std::memory_order_relaxed); st.bar_elided = 0; }
}

static inline void sm_cb_filter_flush_bar(VkCommandBuffer cb, SmBackendCbEntry* ent) {
    if (!ent || !ent->st.pend_bar_active) return;
    auto* raw = ent->raw;
    ent->st.flush_barrier([&](VkPipelineStageFlags ss, VkPipelineStageFlags ds, VkDependencyFlags dep,
                              uint32_t mbc, const VkMemoryBarrier* mbs,
                              uint32_t bbc, const VkBufferMemoryBarrier* bbs,
                              uint32_t ibc, const VkImageMemoryBarrier* ibs) {
        raw->CmdPipelineBarrier(cb, ss, ds, dep, mbc, mbs, bbc, bbs, ibc, ibs);
    });
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_flt_AllocateCommandBuffers(
    VkDevice dev, const VkCommandBufferAllocateInfo* ai, VkCommandBuffer* cbs) {
    auto& reg = sm_cb_filter_reg();
    BackendDevFns* raw = nullptr;
    {
        std::lock_guard<std::mutex> lk(reg.mtx);
        auto it = reg.dev_raw.find(dev);
        if (it != reg.dev_raw.end()) raw = it->second;
    }
    if (!raw || !raw->AllocateCommandBuffers) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = raw->AllocateCommandBuffers(dev, ai, cbs);
    if (r == VK_SUCCESS && ai && cbs) {
        std::lock_guard<std::mutex> lk(reg.mtx);
        for (uint32_t i = 0; i < ai->commandBufferCount; ++i) {
            auto e = std::make_unique<SmBackendCbEntry>();
            e->raw = raw;
            e->real_dev = dev;
            e->pool = ai->commandPool;
            reg.cbs[cbs[i]] = std::move(e);
        }
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_FreeCommandBuffers(
    VkDevice dev, VkCommandPool pool, uint32_t cnt, const VkCommandBuffer* cbs) {
    auto& reg = sm_cb_filter_reg();
    BackendDevFns* raw = nullptr;
    {
        std::lock_guard<std::mutex> lk(reg.mtx);
        auto it = reg.dev_raw.find(dev);
        if (it != reg.dev_raw.end()) raw = it->second;
        if (cbs) {
            for (uint32_t i = 0; i < cnt; ++i) {
                auto cit = reg.cbs.find(cbs[i]);
                if (cit != reg.cbs.end()) {
                    sm_cb_filter_flush_stats(cit->second.get());
                    reg.cbs.erase(cit);
                }
            }
        }
        reg.epoch.fetch_add(1ull, std::memory_order_release);
    }
    t_sm_filter_last_cb = VK_NULL_HANDLE;
    t_sm_filter_last_ent = nullptr;
    if (raw && raw->FreeCommandBuffers) raw->FreeCommandBuffers(dev, pool, cnt, cbs);
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_DestroyCommandPool(
    VkDevice dev, VkCommandPool pool, const VkAllocationCallbacks* alloc) {
    auto& reg = sm_cb_filter_reg();
    BackendDevFns* raw = nullptr;
    {
        std::lock_guard<std::mutex> lk(reg.mtx);
        auto it = reg.dev_raw.find(dev);
        if (it != reg.dev_raw.end()) raw = it->second;
        for (auto cit = reg.cbs.begin(); cit != reg.cbs.end(); ) {
            if (cit->second->real_dev == dev && cit->second->pool == pool) {
                sm_cb_filter_flush_stats(cit->second.get());
                cit = reg.cbs.erase(cit);
            } else {
                ++cit;
            }
        }
        reg.epoch.fetch_add(1ull, std::memory_order_release);
    }
    t_sm_filter_last_cb = VK_NULL_HANDLE;
    t_sm_filter_last_ent = nullptr;
    if (raw && raw->DestroyCommandPool) raw->DestroyCommandPool(dev, pool, alloc);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_flt_ResetCommandPool(
    VkDevice dev, VkCommandPool pool, VkCommandPoolResetFlags flags) {
    auto& reg = sm_cb_filter_reg();
    BackendDevFns* raw = nullptr;
    {
        std::lock_guard<std::mutex> lk(reg.mtx);
        auto it = reg.dev_raw.find(dev);
        if (it != reg.dev_raw.end()) raw = it->second;
        for (auto& kv : reg.cbs) {
            if (kv.second->real_dev == dev && kv.second->pool == pool) {
                sm_cb_filter_flush_stats(kv.second.get());
                kv.second->st.reset_state();
            }
        }
        reg.epoch.fetch_add(1ull, std::memory_order_release);
    }
    t_sm_filter_last_cb = VK_NULL_HANDLE;
    t_sm_filter_last_ent = nullptr;
    return (raw && raw->ResetCommandPool) ? raw->ResetCommandPool(dev, pool, flags) : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_flt_BeginCommandBuffer(
    VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        sm_cb_filter_flush_stats(ent);
        ent->st.reset_state();
        return ent->raw->BeginCommandBuffer(cb, bi);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_flt_EndCommandBuffer(VkCommandBuffer cb) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        sm_cb_filter_flush_bar(cb, ent);
        sm_cb_filter_flush_stats(ent);
        if (sm_config().debug_cb_filter) {
            static std::atomic<uint64_t> cb_ends{0};
            if ((cb_ends.fetch_add(1, std::memory_order_relaxed) % 2000ull) == 1999ull) {
                sm_cb_filter_reg().print_summary(true);
            }
        }
        ent->st.reset_state();
        auto fn = ent->raw->EndCommandBuffer;
        if (t_sm_filter_last_cb == cb) {
            t_sm_filter_last_cb = VK_NULL_HANDLE;
            t_sm_filter_last_ent = nullptr;
        }
        return fn(cb);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_flt_ResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags f) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        sm_cb_filter_flush_stats(ent);
        ent->st.reset_state();
        auto fn = ent->raw->ResetCommandBuffer;
        if (t_sm_filter_last_cb == cb) {
            t_sm_filter_last_cb = VK_NULL_HANDLE;
            t_sm_filter_last_ent = nullptr;
        }
        return fn(cb, f);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        if (!ent->st.should_emit_bind_pipeline(bp, p)) return;
        ent->raw->CmdBindPipeline(cb, bp, p);
    }
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdBindDescriptorSets(
    VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout lay,
    uint32_t first, uint32_t cnt, const VkDescriptorSet* sets,
    uint32_t dcnt, const uint32_t* doffs) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        if (!ent->st.should_emit_bind_ds(bp, lay, first, cnt, sets, dcnt)) return;
        ent->raw->CmdBindDescriptorSets(cb, bp, lay, first, cnt, sets, dcnt, doffs);
    }
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdPushConstants(
    VkCommandBuffer cb, VkPipelineLayout lay, VkShaderStageFlags stages, uint32_t off, uint32_t sz, const void* vals) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        ent->st.on_push_constants(lay);
        ent->raw->CmdPushConstants(cb, lay, stages, off, sz, vals);
    }
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdPushDescriptorSetKHR(
    VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout lay, uint32_t set,
    uint32_t cnt, const VkWriteDescriptorSet* writes) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        ent->st.on_push_descriptor_set(bp, lay, set);
        ent->raw->CmdPushDescriptorSetKHR(cb, bp, lay, set, cnt, writes);
    }
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdPipelineBarrier(
    VkCommandBuffer cb, VkPipelineStageFlags ss, VkPipelineStageFlags ds, VkDependencyFlags dep,
    uint32_t mbc, const VkMemoryBarrier* mbs,
    uint32_t bbc, const VkBufferMemoryBarrier* bbs,
    uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        auto* raw = ent->raw;
        ent->st.on_pipeline_barrier(ss, ds, dep, mbc, mbs, bbc, bbs, ibc, ibs,
            [&](VkPipelineStageFlags s2, VkPipelineStageFlags d2, VkDependencyFlags dep2,
                uint32_t m2c, const VkMemoryBarrier* m2s,
                uint32_t b2c, const VkBufferMemoryBarrier* b2s,
                uint32_t i2c, const VkImageMemoryBarrier* i2s) {
                raw->CmdPipelineBarrier(cb, s2, d2, dep2, m2c, m2s, b2c, b2s, i2c, i2s);
            });
    }
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        sm_cb_filter_flush_bar(cb, ent);
        ent->raw->CmdDispatch(cb, x, y, z);
    }
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdDispatchIndirect(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        sm_cb_filter_flush_bar(cb, ent);
        ent->raw->CmdDispatchIndirect(cb, buf, off);
    }
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdCuLaunchKernelNVX(VkCommandBuffer cb, const VkCuLaunchInfoNVX* info) {
    if (auto* ent = sm_cb_filter_get(cb)) {
        sm_cb_filter_flush_bar(cb, ent);
        ent->st.on_cu_launch();
        ent->raw->CmdCuLaunchKernelNVX(cb, info);
    }
}

static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdCopyBuffer(VkCommandBuffer cb, VkBuffer s, VkBuffer d, uint32_t rc, const VkBufferCopy* rs) {
    if (auto* ent = sm_cb_filter_get(cb)) { sm_cb_filter_flush_bar(cb, ent); ent->raw->CmdCopyBuffer(cb, s, d, rc, rs); }
}
static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t rc, const VkImageCopy* rs) {
    if (auto* ent = sm_cb_filter_get(cb)) { sm_cb_filter_flush_bar(cb, ent); ent->raw->CmdCopyImage(cb, s, sl, d, dl, rc, rs); }
}
static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer s, VkImage d, VkImageLayout dl, uint32_t rc, const VkBufferImageCopy* rs) {
    if (auto* ent = sm_cb_filter_get(cb)) { sm_cb_filter_flush_bar(cb, ent); ent->raw->CmdCopyBufferToImage(cb, s, d, dl, rc, rs); }
}
static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdCopyImageToBuffer(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkBuffer d, uint32_t rc, const VkBufferImageCopy* rs) {
    if (auto* ent = sm_cb_filter_get(cb)) { sm_cb_filter_flush_bar(cb, ent); ent->raw->CmdCopyImageToBuffer(cb, s, sl, d, rc, rs); }
}
static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize sz, uint32_t data) {
    if (auto* ent = sm_cb_filter_get(cb)) { sm_cb_filter_flush_bar(cb, ent); ent->raw->CmdFillBuffer(cb, b, o, sz, data); }
}
static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize sz, const void* data) {
    if (auto* ent = sm_cb_filter_get(cb)) { sm_cb_filter_flush_bar(cb, ent); ent->raw->CmdUpdateBuffer(cb, b, o, sz, data); }
}
static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdClearColorImage(VkCommandBuffer cb, VkImage img, VkImageLayout lay, const VkClearColorValue* c, uint32_t rc, const VkImageSubresourceRange* rs) {
    if (auto* ent = sm_cb_filter_get(cb)) { sm_cb_filter_flush_bar(cb, ent); ent->raw->CmdClearColorImage(cb, img, lay, c, rc, rs); }
}
static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits ps, VkQueryPool qp, uint32_t q) {
    if (auto* ent = sm_cb_filter_get(cb)) { sm_cb_filter_flush_bar(cb, ent); ent->raw->CmdWriteTimestamp(cb, ps, qp, q); }
}
static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdWriteTimestamp2(VkCommandBuffer cb, VkPipelineStageFlags2 ps, VkQueryPool qp, uint32_t q) {
    if (auto* ent = sm_cb_filter_get(cb)) { sm_cb_filter_flush_bar(cb, ent); ent->raw->CmdWriteTimestamp2(cb, ps, qp, q); }
}

#ifdef VK_NV_device_diagnostic_checkpoints
static VKAPI_ATTR void VKAPI_CALL sm_flt_CmdSetCheckpointNV(VkCommandBuffer cb, const void* marker) {
    if (auto* ent = sm_cb_filter_get(cb)) { sm_cb_filter_flush_bar(cb, ent); ent->raw->CmdSetCheckpointNV(cb, marker); }
}
#endif

} // anonymous namespace

void sm_install_backend_cb_filter(SmDevice* dev) {
    dev->raw_fn = dev->fn;
    
    auto& reg = sm_cb_filter_reg();
    {
        std::lock_guard<std::mutex> lk(reg.mtx);
        reg.dev_raw[dev->real_dev] = &dev->raw_fn;
    }
    dev->fn.AllocateCommandBuffers = sm_flt_AllocateCommandBuffers;
    dev->fn.FreeCommandBuffers     = sm_flt_FreeCommandBuffers;
    dev->fn.DestroyCommandPool     = sm_flt_DestroyCommandPool;
    dev->fn.ResetCommandPool       = sm_flt_ResetCommandPool;
    dev->fn.BeginCommandBuffer     = sm_flt_BeginCommandBuffer;
    dev->fn.EndCommandBuffer       = sm_flt_EndCommandBuffer;
    dev->fn.ResetCommandBuffer     = sm_flt_ResetCommandBuffer;
    dev->fn.CmdBindPipeline        = sm_flt_CmdBindPipeline;
    dev->fn.CmdBindDescriptorSets  = sm_flt_CmdBindDescriptorSets;
    dev->fn.CmdPushConstants       = sm_flt_CmdPushConstants;
    if (dev->raw_fn.CmdPushDescriptorSetKHR) dev->fn.CmdPushDescriptorSetKHR = sm_flt_CmdPushDescriptorSetKHR;
    dev->fn.CmdPipelineBarrier     = sm_flt_CmdPipelineBarrier;
    dev->fn.CmdDispatch            = sm_flt_CmdDispatch;
    dev->fn.CmdDispatchIndirect    = sm_flt_CmdDispatchIndirect;
    if (dev->raw_fn.CmdCuLaunchKernelNVX) dev->fn.CmdCuLaunchKernelNVX = sm_flt_CmdCuLaunchKernelNVX;
    dev->fn.CmdCopyBuffer          = sm_flt_CmdCopyBuffer;
    dev->fn.CmdCopyImage           = sm_flt_CmdCopyImage;
    dev->fn.CmdCopyBufferToImage   = sm_flt_CmdCopyBufferToImage;
    dev->fn.CmdCopyImageToBuffer   = sm_flt_CmdCopyImageToBuffer;
    dev->fn.CmdFillBuffer          = sm_flt_CmdFillBuffer;
    dev->fn.CmdUpdateBuffer        = sm_flt_CmdUpdateBuffer;
    dev->fn.CmdClearColorImage     = sm_flt_CmdClearColorImage;
    if (dev->raw_fn.CmdWriteTimestamp)  dev->fn.CmdWriteTimestamp  = sm_flt_CmdWriteTimestamp;
    if (dev->raw_fn.CmdWriteTimestamp2) dev->fn.CmdWriteTimestamp2 = sm_flt_CmdWriteTimestamp2;
#ifdef VK_NV_device_diagnostic_checkpoints
    if (dev->raw_fn.CmdSetCheckpointNV) dev->fn.CmdSetCheckpointNV = sm_flt_CmdSetCheckpointNV;
#endif
}

void sm_uninstall_backend_cb_filter(SmDevice* dev) {
    if (!dev) return;
    auto& reg = sm_cb_filter_reg();
    {
        std::lock_guard<std::mutex> lk(reg.mtx);
        for (auto cit = reg.cbs.begin(); cit != reg.cbs.end(); ) {
            if (cit->second->real_dev == dev->real_dev) {
                sm_cb_filter_flush_stats(cit->second.get());
                cit = reg.cbs.erase(cit);
            } else {
                ++cit;
            }
        }
        reg.dev_raw.erase(dev->real_dev);
        reg.epoch.fetch_add(1ull, std::memory_order_release);
    }
    t_sm_filter_last_cb = VK_NULL_HANDLE;
    t_sm_filter_last_ent = nullptr;
    reg.print_summary_once();
}

void sm_cb_filter_print_summary(bool force) {
    sm_cb_filter_reg().print_summary(force);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDevice(
        VkPhysicalDevice pd, const VkDeviceCreateInfo* pCreateInfo, const VkAllocationCallbacks*, VkDevice* pDevice) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    uint32_t max_q = std::max(1u, std::min(spd->backend_compute_qcount, 8u));
    uint32_t req_qf[3] = {0u, 0u, 0u};
    if (pCreateInfo && pCreateInfo->pQueueCreateInfos) {
        for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; ++i) {
            uint32_t qfi = pCreateInfo->pQueueCreateInfos[i].queueFamilyIndex;
            uint32_t qc  = pCreateInfo->pQueueCreateInfos[i].queueCount;
            if (qfi < 3u) req_qf[qfi] = std::max(req_qf[qfi], qc);
        }
    }
    if (req_qf[0] == 0u && req_qf[1] == 0u && req_qf[2] == 0u) req_qf[0] = 1u;
    static const bool kNoMultiQueue = (sm_config().single_queue);
    static const bool kSingleQueue = (sm_config().single_queue);
    uint32_t app_q = std::max(1u, std::min(req_qf[0] + req_qf[1] + req_qf[2], max_q));
    uint32_t n_queues = kSingleQueue ? 1u : (kNoMultiQueue ? app_q : max_q);
    float prios[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, spd->backend_compute_qf, n_queues, prios};

    // Enable shaderInt64 + shaderBufferInt64Atomics on backend device for CuRast 64-bit Visibility Buffer!
    // Walk app's pNext chain (DXVK/vkd3d pass VkPhysicalDeviceFeatures2 + Vulkan11/12/13 + EXT features) safely!
    VkPhysicalDeviceRobustness2FeaturesEXT r2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
    r2.robustBufferAccess2 = VK_TRUE;
    r2.robustImageAccess2 = VK_TRUE;
    r2.nullDescriptor = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &r2};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f11};
    f12.shaderBufferInt64Atomics = VK_TRUE;
    f12.timelineSemaphore = VK_TRUE;
    f12.descriptorIndexing = VK_TRUE;
    f12.shaderUniformBufferArrayNonUniformIndexing = VK_TRUE;
    f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    f12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 qf2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q12};
    if (spd->inst->fn.GetPhysicalDeviceFeatures2)
        spd->inst->fn.GetPhysicalDeviceFeatures2(spd->real_pd, &qf2);
    const bool tbuf_bl_ok = (q12.shaderUniformTexelBufferArrayNonUniformIndexing == VK_TRUE &&
                             q12.descriptorBindingUniformTexelBufferUpdateAfterBind == VK_TRUE);
    f12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    f12.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
    f12.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
    if (tbuf_bl_ok) {
        f12.shaderUniformTexelBufferArrayNonUniformIndexing = VK_TRUE;
        f12.descriptorBindingUniformTexelBufferUpdateAfterBind = VK_TRUE;
    }
    if (q12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE) {
        f12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
    }
    f12.descriptorBindingPartiallyBound = VK_TRUE;
    f12.runtimeDescriptorArray = VK_TRUE;
    f12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f12};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceCustomBorderColorFeaturesEXT cbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT vad{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT};
    VkPhysicalDeviceDepthClipEnableFeaturesEXT dce{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT};
    VkPhysicalDeviceTransformFeedbackFeaturesEXT tfb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};
    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mdt{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT};
    VkPhysicalDeviceBorderColorSwizzleFeaturesEXT bcs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT};
    VkPhysicalDeviceImage2DViewOf3DFeaturesEXT i2d3d{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT};
    VkPhysicalDeviceImageViewMinLodFeaturesEXT ivml{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT};
    VkPhysicalDeviceConditionalRenderingFeaturesEXT crf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
    VkPhysicalDeviceIndexTypeUint8FeaturesEXT iu8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT};
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT sia64{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT saf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT saf2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT};
    VkPhysicalDeviceShaderSMBuiltinsFeaturesNV ssmb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_FEATURES_NV};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesNV csd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmkhr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesNV cmnv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV};
    VkPhysicalDeviceShaderQuadControlFeaturesKHR sqc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR};
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR smr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR};
    VkPhysicalDeviceShaderFloatControls2FeaturesKHR sfc2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR};
    VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR ssr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR};
    VkPhysicalDeviceShaderExpectAssumeFeaturesKHR sea{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR};
    const bool force_a4_lower = (false);
    const bool be_has_cs_deriv_khr = !force_a4_lower && spd->caps.supports_extension(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
    const bool be_has_cs_deriv_nv  = spd->caps.supports_extension(VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
    const bool be_has_quad_ctrl    = !force_a4_lower && spd->caps.supports_extension(VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME);
    const bool be_has_max_reconv   = !force_a4_lower && spd->caps.supports_extension(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
    const bool be_has_fc2          = !force_a4_lower && spd->caps.supports_extension(VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME);
    const bool be_has_subgrp_rot   = !force_a4_lower && spd->caps.supports_extension(VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME);
    const bool be_has_expect       = !force_a4_lower && spd->caps.supports_extension(VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME);
    const bool be_has_coop_khr     = !force_a4_lower && spd->caps.supports_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool be_has_coop_nv      = spd->caps.supports_extension(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME);
    bool need_bext_cs_deriv_nv = false, need_bext_coop_nv = false;
    VkPhysicalDeviceShaderClockFeaturesKHR sclk{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wmel{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR ssucf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR};
    VkPhysicalDevice4444FormatsFeaturesEXT f4444{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT};
    VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT tba{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT};
    VkPhysicalDeviceDepthClipControlFeaturesEXT dcc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceDepthClampZeroOneFeaturesEXT dczo{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT};
    VkPhysicalDeviceProvokingVertexFeaturesEXT pv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT};
    VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT nscm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT};
    VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT isv3d{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT};
    VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT afll{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT};
    VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT ptlr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT eds1{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT eds2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
    void* tail_next = &r2;
    auto chain_tail = [&](void* s) {
        reinterpret_cast<VkBaseOutStructure*>(s)->pNext = nullptr;
        reinterpret_cast<VkBaseOutStructure*>(tail_next)->pNext = reinterpret_cast<VkBaseOutStructure*>(s);
        tail_next = s;
    };
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13};
    if (pCreateInfo && pCreateInfo->pEnabledFeatures) f2.features = *pCreateInfo->pEnabledFeatures;
    if (pCreateInfo && pCreateInfo->pNext) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
                f2.features = reinterpret_cast<const VkPhysicalDeviceFeatures2*>(n)->features;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) {
                f11 = *reinterpret_cast<const VkPhysicalDeviceVulkan11Features*>(n);
                if (f11.storageInputOutput16) f12.shaderFloat16 = VK_TRUE;
                f11.storageInputOutput16 = VK_FALSE; // emulated in lowered compute shaders; backend compute driver may not advertise it
                f11.pNext = &r2;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
                f12 = *reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(n);
                f12.pNext = &f11;
                f12.shaderBufferInt64Atomics = VK_TRUE;
                f12.timelineSemaphore = VK_TRUE;
                f12.descriptorIndexing = VK_TRUE;
                f12.shaderUniformBufferArrayNonUniformIndexing = VK_TRUE;
                f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
                f12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                f12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                f12.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
                f12.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                if (tbuf_bl_ok) {
                    f12.shaderUniformTexelBufferArrayNonUniformIndexing = VK_TRUE;
                    f12.descriptorBindingUniformTexelBufferUpdateAfterBind = VK_TRUE;
                }
                if (q12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE) {
                    f12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
                }
                f12.descriptorBindingPartiallyBound = VK_TRUE;
                f12.runtimeDescriptorArray = VK_TRUE;
                f12.bufferDeviceAddress = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) {
                f13 = *reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(n);
                f13.pNext = &f12;
                f13.dynamicRendering = VK_TRUE;
                f13.synchronization2 = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES) {
                const auto* di = reinterpret_cast<const VkPhysicalDeviceDescriptorIndexingFeatures*>(n);
                f12.descriptorIndexing = VK_TRUE;
                if (di->shaderInputAttachmentArrayDynamicIndexing) f12.shaderInputAttachmentArrayDynamicIndexing = VK_TRUE;
                if (di->shaderUniformTexelBufferArrayDynamicIndexing) f12.shaderUniformTexelBufferArrayDynamicIndexing = VK_TRUE;
                if (di->shaderStorageTexelBufferArrayDynamicIndexing) f12.shaderStorageTexelBufferArrayDynamicIndexing = VK_TRUE;
                if (di->shaderUniformBufferArrayNonUniformIndexing) f12.shaderUniformBufferArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderSampledImageArrayNonUniformIndexing) f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderStorageBufferArrayNonUniformIndexing) f12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderStorageImageArrayNonUniformIndexing) f12.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderInputAttachmentArrayNonUniformIndexing) f12.shaderInputAttachmentArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderUniformTexelBufferArrayNonUniformIndexing) f12.shaderUniformTexelBufferArrayNonUniformIndexing = VK_TRUE;
                if (di->shaderStorageTexelBufferArrayNonUniformIndexing) f12.shaderStorageTexelBufferArrayNonUniformIndexing = VK_TRUE;
                if (di->descriptorBindingUniformBufferUpdateAfterBind) f12.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingSampledImageUpdateAfterBind) f12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingStorageImageUpdateAfterBind) f12.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingStorageBufferUpdateAfterBind) f12.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingUniformTexelBufferUpdateAfterBind) f12.descriptorBindingUniformTexelBufferUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingStorageTexelBufferUpdateAfterBind) f12.descriptorBindingStorageTexelBufferUpdateAfterBind = VK_TRUE;
                if (di->descriptorBindingUpdateUnusedWhilePending) f12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
                if (di->descriptorBindingPartiallyBound) f12.descriptorBindingPartiallyBound = VK_TRUE;
                if (di->descriptorBindingVariableDescriptorCount) f12.descriptorBindingVariableDescriptorCount = VK_TRUE;
                if (di->runtimeDescriptorArray) f12.runtimeDescriptorArray = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) {
                const auto* bda = reinterpret_cast<const VkPhysicalDeviceBufferDeviceAddressFeatures*>(n);
                if (bda->bufferDeviceAddress) f12.bufferDeviceAddress = VK_TRUE;
                if (bda->bufferDeviceAddressCaptureReplay) f12.bufferDeviceAddressCaptureReplay = VK_TRUE;
                if (bda->bufferDeviceAddressMultiDevice) f12.bufferDeviceAddressMultiDevice = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES) {
                const auto* sa = reinterpret_cast<const VkPhysicalDeviceShaderAtomicInt64Features*>(n);
                if (sa->shaderBufferInt64Atomics) f12.shaderBufferInt64Atomics = VK_TRUE;
                if (sa->shaderSharedInt64Atomics) f12.shaderSharedInt64Atomics = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceShaderDrawParametersFeatures*>(n)->shaderDrawParameters)
                    f11.shaderDrawParameters = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceMaintenance4Features*>(n)->maintenance4)
                    f13.maintenance4 = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
                f12.timelineSemaphore = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceScalarBlockLayoutFeatures*>(n)->scalarBlockLayout) f12.scalarBlockLayout = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceShaderFloat16Int8Features*>(n);
                if (s->shaderFloat16) f12.shaderFloat16 = VK_TRUE;
                if (s->shaderInt8) f12.shaderInt8 = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDevice16BitStorageFeatures*>(n);
                if (s->storageBuffer16BitAccess) f11.storageBuffer16BitAccess = VK_TRUE;
                if (s->uniformAndStorageBuffer16BitAccess) f11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
                if (s->storagePushConstant16) f11.storagePushConstant16 = VK_TRUE;
                if (s->storageInputOutput16) f12.shaderFloat16 = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDevice8BitStorageFeatures*>(n);
                if (s->storageBuffer8BitAccess) f12.storageBuffer8BitAccess = VK_TRUE;
                if (s->uniformAndStorageBuffer8BitAccess) f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
                if (s->storagePushConstant8) f12.storagePushConstant8 = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures*>(n)->shaderSubgroupExtendedTypes)
                    f12.shaderSubgroupExtendedTypes = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceUniformBufferStandardLayoutFeatures*>(n)->uniformBufferStandardLayout)
                    f12.uniformBufferStandardLayout = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceVulkanMemoryModelFeatures*>(n);
                if (s->vulkanMemoryModel) f12.vulkanMemoryModel = VK_TRUE;
                if (s->vulkanMemoryModelDeviceScope) f12.vulkanMemoryModelDeviceScope = VK_TRUE;
                if (s->vulkanMemoryModelAvailabilityVisibilityChains) f12.vulkanMemoryModelAvailabilityVisibilityChains = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceHostQueryResetFeatures*>(n)->hostQueryReset) f12.hostQueryReset = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures*>(n)->separateDepthStencilLayouts)
                    f12.separateDepthStencilLayouts = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceImagelessFramebufferFeatures*>(n)->imagelessFramebuffer)
                    f12.imagelessFramebuffer = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures*>(n)->shaderDemoteToHelperInvocation)
                    f13.shaderDemoteToHelperInvocation = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceShaderTerminateInvocationFeatures*>(n)->shaderTerminateInvocation)
                    f13.shaderTerminateInvocation = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceSubgroupSizeControlFeatures*>(n);
                if (s->subgroupSizeControl) f13.subgroupSizeControl = VK_TRUE;
                if (s->computeFullSubgroups) f13.computeFullSubgroups = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceInlineUniformBlockFeatures*>(n);
                if (s->inlineUniformBlock) f13.inlineUniformBlock = VK_TRUE;
                if (s->descriptorBindingInlineUniformBlockUpdateAfterBind) f13.descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceShaderIntegerDotProductFeatures*>(n)->shaderIntegerDotProduct)
                    f13.shaderIntegerDotProduct = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures*>(n)->shaderZeroInitializeWorkgroupMemory)
                    f13.shaderZeroInitializeWorkgroupMemory = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDeviceImageRobustnessFeatures*>(n)->robustImageAccess)
                    f13.robustImageAccess = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDevicePipelineCreationCacheControlFeatures*>(n)->pipelineCreationCacheControl)
                    f13.pipelineCreationCacheControl = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES) {
                if (reinterpret_cast<const VkPhysicalDevicePrivateDataFeatures*>(n)->privateData)
                    f13.privateData = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceVariablePointersFeatures*>(n);
                if (s->variablePointersStorageBuffer) f11.variablePointersStorageBuffer = VK_TRUE;
                if (s->variablePointers) f11.variablePointers = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES) {
                const auto* s = reinterpret_cast<const VkPhysicalDeviceMultiviewFeatures*>(n);
                if (s->multiview) f11.multiview = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT) {
                cbc = *reinterpret_cast<const VkPhysicalDeviceCustomBorderColorFeaturesEXT*>(n); chain_tail(&cbc);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT) {
                vad = *reinterpret_cast<const VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT*>(n); chain_tail(&vad);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT) {
                dce = *reinterpret_cast<const VkPhysicalDeviceDepthClipEnableFeaturesEXT*>(n); chain_tail(&dce);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT) {
                tfb = *reinterpret_cast<const VkPhysicalDeviceTransformFeedbackFeaturesEXT*>(n); chain_tail(&tfb);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT) {
                mdt = *reinterpret_cast<const VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT*>(n); chain_tail(&mdt);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT) {
                bcs = *reinterpret_cast<const VkPhysicalDeviceBorderColorSwizzleFeaturesEXT*>(n); chain_tail(&bcs);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT) {
                i2d3d = *reinterpret_cast<const VkPhysicalDeviceImage2DViewOf3DFeaturesEXT*>(n); chain_tail(&i2d3d);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT) {
                ivml = *reinterpret_cast<const VkPhysicalDeviceImageViewMinLodFeaturesEXT*>(n); chain_tail(&ivml);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT) {
                crf = *reinterpret_cast<const VkPhysicalDeviceConditionalRenderingFeaturesEXT*>(n); chain_tail(&crf);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT) {
                iu8 = *reinterpret_cast<const VkPhysicalDeviceIndexTypeUint8FeaturesEXT*>(n); chain_tail(&iu8);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT) {
                sia64 = *reinterpret_cast<const VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT*>(n); chain_tail(&sia64);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT) {
                saf = *reinterpret_cast<const VkPhysicalDeviceShaderAtomicFloatFeaturesEXT*>(n); chain_tail(&saf);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT) {
                saf2 = *reinterpret_cast<const VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT*>(n); chain_tail(&saf2);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_FEATURES_NV) {
                ssmb = *reinterpret_cast<const VkPhysicalDeviceShaderSMBuiltinsFeaturesNV*>(n); chain_tail(&ssmb);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV) {
                csd = *reinterpret_cast<const VkPhysicalDeviceComputeShaderDerivativesFeaturesNV*>(n);
                if (be_has_cs_deriv_khr || be_has_cs_deriv_nv) chain_tail(&csd);
                if (!be_has_cs_deriv_khr && be_has_cs_deriv_nv) need_bext_cs_deriv_nv = true;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR) {
                const auto* src = reinterpret_cast<const VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(n);
                if (be_has_coop_khr) {
                    cmkhr = *src; chain_tail(&cmkhr);
                } else if (be_has_coop_nv) {
                    cmnv.cooperativeMatrix = src->cooperativeMatrix;
                    cmnv.cooperativeMatrixRobustBufferAccess = src->cooperativeMatrixRobustBufferAccess;
                    chain_tail(&cmnv);
                    need_bext_coop_nv = true;
                }
                if (q12.vulkanMemoryModel) f12.vulkanMemoryModel = VK_TRUE;
                if (q12.vulkanMemoryModelDeviceScope) f12.vulkanMemoryModelDeviceScope = VK_TRUE;
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV) {
                if (be_has_coop_nv) {
                    cmnv = *reinterpret_cast<const VkPhysicalDeviceCooperativeMatrixFeaturesNV*>(n); chain_tail(&cmnv);
                    need_bext_coop_nv = true;
                }
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR) {
                if (be_has_quad_ctrl) { sqc = *reinterpret_cast<const VkPhysicalDeviceShaderQuadControlFeaturesKHR*>(n); chain_tail(&sqc); }
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR) {
                if (be_has_max_reconv) { smr = *reinterpret_cast<const VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR*>(n); chain_tail(&smr); }
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR) {
                if (be_has_fc2) { sfc2 = *reinterpret_cast<const VkPhysicalDeviceShaderFloatControls2FeaturesKHR*>(n); chain_tail(&sfc2); }
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR) {
                if (be_has_subgrp_rot) { ssr = *reinterpret_cast<const VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR*>(n); chain_tail(&ssr); }
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR) {
                if (be_has_expect) { sea = *reinterpret_cast<const VkPhysicalDeviceShaderExpectAssumeFeaturesKHR*>(n); chain_tail(&sea); }
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR) {
                sclk = *reinterpret_cast<const VkPhysicalDeviceShaderClockFeaturesKHR*>(n); chain_tail(&sclk);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR) {
                wmel = *reinterpret_cast<const VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR*>(n); chain_tail(&wmel);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR) {
                ssucf = *reinterpret_cast<const VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR*>(n); chain_tail(&ssucf);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT) {
                f4444 = *reinterpret_cast<const VkPhysicalDevice4444FormatsFeaturesEXT*>(n); chain_tail(&f4444);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT) {
                tba = *reinterpret_cast<const VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT*>(n); chain_tail(&tba);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT) {
                dcc = *reinterpret_cast<const VkPhysicalDeviceDepthClipControlFeaturesEXT*>(n); chain_tail(&dcc);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT) {
                dczo = *reinterpret_cast<const VkPhysicalDeviceDepthClampZeroOneFeaturesEXT*>(n); chain_tail(&dczo);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT) {
                pv = *reinterpret_cast<const VkPhysicalDeviceProvokingVertexFeaturesEXT*>(n); chain_tail(&pv);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT) {
                nscm = *reinterpret_cast<const VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT*>(n); chain_tail(&nscm);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT) {
                isv3d = *reinterpret_cast<const VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT*>(n); chain_tail(&isv3d);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT) {
                afll = *reinterpret_cast<const VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT*>(n); chain_tail(&afll);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT) {
                ptlr = *reinterpret_cast<const VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT*>(n); chain_tail(&ptlr);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT) {
                eds1 = *reinterpret_cast<const VkPhysicalDeviceExtendedDynamicStateFeaturesEXT*>(n); chain_tail(&eds1);
            } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT) {
                eds2 = *reinterpret_cast<const VkPhysicalDeviceExtendedDynamicState2FeaturesEXT*>(n); chain_tail(&eds2);
            } else if (n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV &&
                       n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT &&
                       n->sType != VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO
#ifdef VK_EXT_descriptor_buffer
                       && n->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT
#endif
                       ) {
                fprintf(stderr, "[SmRast] NOTE: CreateDevice unhandled pNext sType=%u\n", (unsigned)n->sType);
            }
        }
    }
    f2.features.shaderInt64 = VK_TRUE;
    f2.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
    if (g_sm_calllog_enabled && q12.bufferDeviceAddressCaptureReplay)
        f12.bufferDeviceAddressCaptureReplay = VK_TRUE;
    if (qf2.features.imageCubeArray) f2.features.imageCubeArray = VK_TRUE;
    if (qf2.features.shaderStorageImageWriteWithoutFormat) f2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    if (qf2.features.shaderStorageImageReadWithoutFormat)  f2.features.shaderStorageImageReadWithoutFormat  = VK_TRUE;
    // Strip SmRast-emulated core graphics/query features so compute-only backends (e.g., H20) never fail vkCreateDevice!
    f2.features.alphaToOne &= qf2.features.alphaToOne;
    f2.features.variableMultisampleRate &= qf2.features.variableMultisampleRate;
    f2.features.pipelineStatisticsQuery &= qf2.features.pipelineStatisticsQuery;
    f2.features.inheritedQueries &= qf2.features.inheritedQueries;
    sm_sanitize_sparse_features(spd, &f2.features);

    std::vector<const char*> bexts;
    if (spd->caps.supports_extension(VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME))
        bexts.push_back(VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME);
    bool has_r2 = false, has_pd = false, req_dyn_rend_lr = false;
    if (pCreateInfo) {
        for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
            const char* e = pCreateInfo->ppEnabledExtensionNames[i];
            if (strcmp(e, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, "VK_KHR_swapchain_mutable_format") == 0) continue;
            if (strcmp(e, VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, "VK_KHR_load_store_op_none") == 0) continue;
            if (strcmp(e, VK_KHR_MAINTENANCE_5_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_MAINTENANCE_6_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, "VK_EXT_dynamic_rendering_unused_attachments") == 0) continue;
            if (strcmp(e, "VK_EXT_line_rasterization") == 0) continue;
            if (strcmp(e, "VK_KHR_line_rasterization") == 0) continue;
            if (strcmp(e, VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_MULTI_DRAW_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_PRIMITIVES_GENERATED_QUERY_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_NESTED_COMMAND_BUFFER_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_POST_DEPTH_COVERAGE_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_BLEND_OPERATION_ADVANCED_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME) == 0) { req_dyn_rend_lr = true; continue; }
            if (strcmp(e, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_MESH_SHADER_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME) == 0) continue;
            if (strcmp(e, VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME) == 0) {
                if (be_has_cs_deriv_khr) bexts.push_back(e);
                else if (be_has_cs_deriv_nv) need_bext_cs_deriv_nv = true;
                continue;
            }
            if (strcmp(e, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
                if (be_has_coop_khr) bexts.push_back(e);
                else if (be_has_coop_nv) need_bext_coop_nv = true;
                continue;
            }
            if (strcmp(e, VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME) == 0) { if (be_has_quad_ctrl) bexts.push_back(e); continue; }
            if (strcmp(e, VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME) == 0) { if (be_has_max_reconv) bexts.push_back(e); continue; }
            if (strcmp(e, VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME) == 0) { if (be_has_fc2) bexts.push_back(e); continue; }
            if (strcmp(e, VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME) == 0) { if (be_has_subgrp_rot) bexts.push_back(e); continue; }
            if (strcmp(e, VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME) == 0) { if (be_has_expect) bexts.push_back(e); continue; }
            if (strcmp(e, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME) == 0) has_r2 = true;
            if (strcmp(e, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) has_pd = true;
            bexts.push_back(e);
        }
    }
    if (!has_r2 && spd->caps.has_robustness2) bexts.push_back(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
    if (!has_pd && spd->caps.has_push_descriptor) bexts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    auto maybe_add_bext = [&](const char* name) -> bool {
        for (const char* e : bexts) if (strcmp(e, name) == 0) return true;
        if (spd->caps.supports_extension(name)) { bexts.push_back(name); return true; }
        return false;
    };
    if (need_bext_cs_deriv_nv) maybe_add_bext(VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
    if (need_bext_coop_nv)     maybe_add_bext(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME);
    maybe_add_bext(VK_NVX_BINARY_IMPORT_EXTENSION_NAME);
    static const bool kPipeStatsEn = (sm_config().pipe_stats);
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, nullptr, VK_TRUE};
    if (kPipeStatsEn && maybe_add_bext(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
        chain_tail(&pep_feat);
    }
    bool want_ext_mem = maybe_add_bext(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME) &&
                        maybe_add_bext(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    bool want_ext_sem = maybe_add_bext(VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME) &&
                        maybe_add_bext(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);

    bool want_dev_fault = false, want_nv_cp = false;
#ifdef VK_EXT_device_fault
    VkPhysicalDeviceFaultFeaturesEXT df_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT, nullptr, VK_TRUE, VK_FALSE};
    if (g_sm_dev_fault_en && maybe_add_bext(VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
        want_dev_fault = true;
        chain_tail(&df_feat);
    }
#endif
#ifdef VK_NV_device_diagnostic_checkpoints
    if (g_sm_dev_fault_en && maybe_add_bext(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME)) {
        want_nv_cp = true;
    }
#endif
#ifdef VK_NV_device_diagnostics_config
    VkPhysicalDeviceDiagnosticsConfigFeaturesNV dc_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DIAGNOSTICS_CONFIG_FEATURES_NV, nullptr, VK_TRUE};
    VkDeviceDiagnosticsConfigCreateInfoNV dc_ci{
        VK_STRUCTURE_TYPE_DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV, nullptr,
        VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_DEBUG_INFO_BIT_NV |
        VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_RESOURCE_TRACKING_BIT_NV |
        VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_AUTOMATIC_CHECKPOINTS_BIT_NV |
        VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_ERROR_REPORTING_BIT_NV};
    if (sm_config().device_fault >= 2 && maybe_add_bext(VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME)) {
        chain_tail(&dc_feat);
        chain_tail(&dc_ci);
    }
#endif
#ifdef VK_EXT_descriptor_buffer
    VkPhysicalDeviceDescriptorBufferFeaturesEXT db_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT};
    bool want_desc_buf = false;
    if (pCreateInfo) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT) {
                db_feat = *reinterpret_cast<const VkPhysicalDeviceDescriptorBufferFeaturesEXT*>(n);
                db_feat.pNext = nullptr;
                if (db_feat.descriptorBuffer) want_desc_buf = true;
            }
        }
    }
    bool has_desc_buf_enabled = false;
    if (want_desc_buf && maybe_add_bext(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)) {
        f12.bufferDeviceAddress = VK_TRUE;
        chain_tail(&db_feat);
        has_desc_buf_enabled = true;
    }
#endif
    (void)want_dev_fault; (void)want_nv_cp;
    VkDeviceCreateInfo bdci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci, 0, nullptr,
                            (uint32_t)bexts.size(), bexts.data(), nullptr};
    VkDevice rdev = VK_NULL_HANDLE;
    VkResult r = spd->inst->fn.CreateDevice(spd->real_pd, &bdci, nullptr, &rdev);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[SmRast] ERROR: backend vkCreateDevice(qf=%u) failed: %d\n", spd->backend_compute_qf, r);
        return r;
    }

    auto* dev = new SmDevice();
    set_loader_magic_value(dev);
    dev->pd = spd;
    dev->real_dev = rdev;
    dev->has_dyn_rend_local_read = req_dyn_rend_lr;
#ifdef VK_EXT_descriptor_buffer
    dev->has_descriptor_buffer = has_desc_buf_enabled;
#endif
    dev->has_storage_write_no_fmt = (f2.features.shaderStorageImageWriteWithoutFormat == VK_TRUE);
    dev->has_storage_read_no_fmt  = (f2.features.shaderStorageImageReadWithoutFormat  == VK_TRUE);
    dev->a4_lower_mask =
        (!be_has_cs_deriv_khr ? SM_A4_LOWER_CS_DERIV      : 0u) |
        (!be_has_quad_ctrl    ? SM_A4_LOWER_QUAD_CTRL     : 0u) |
        (!be_has_max_reconv   ? SM_A4_LOWER_MAX_RECONV    : 0u) |
        (!be_has_fc2          ? SM_A4_LOWER_FLOAT_CTRL2   : 0u) |
        (!be_has_subgrp_rot   ? SM_A4_LOWER_SUBGRP_ROT    : 0u) |
        (!be_has_expect       ? SM_A4_LOWER_EXPECT_ASSUME : 0u) |
        (!be_has_coop_khr     ? SM_A4_LOWER_COOP_MAT      : 0u);
    auto gdpa = spd->inst->fn.GetDeviceProcAddr;
#define LOAD_D(name) dev->fn.name = (PFN_vk##name)gdpa(rdev, "vk" #name)
    LOAD_D(DestroyDevice); LOAD_D(GetDeviceQueue); LOAD_D(DeviceWaitIdle);
    LOAD_D(QueueSubmit); LOAD_D(QueueSubmit2); LOAD_D(QueueBindSparse); LOAD_D(QueueWaitIdle);
    if (!dev->fn.QueueSubmit2) dev->fn.QueueSubmit2 = (PFN_vkQueueSubmit2)gdpa(rdev, "vkQueueSubmit2KHR");
    LOAD_D(AllocateMemory); LOAD_D(FreeMemory); LOAD_D(MapMemory); LOAD_D(UnmapMemory);
    LOAD_D(FlushMappedMemoryRanges); LOAD_D(InvalidateMappedMemoryRanges);
    LOAD_D(CreateBuffer); LOAD_D(DestroyBuffer); LOAD_D(GetBufferMemoryRequirements); LOAD_D(BindBufferMemory);
    LOAD_D(CreateImage); LOAD_D(DestroyImage); LOAD_D(GetImageMemoryRequirements); LOAD_D(BindImageMemory); LOAD_D(GetImageSubresourceLayout);
    LOAD_D(CreateImageView); LOAD_D(DestroyImageView); LOAD_D(CreateSampler); LOAD_D(DestroySampler);
    LOAD_D(CreateShaderModule); LOAD_D(DestroyShaderModule);
    LOAD_D(CreateDescriptorSetLayout); LOAD_D(DestroyDescriptorSetLayout);
    LOAD_D(CreatePipelineLayout); LOAD_D(DestroyPipelineLayout);
    LOAD_D(CreateComputePipelines); LOAD_D(DestroyPipeline);
    LOAD_D(CreatePipelineCache); LOAD_D(DestroyPipelineCache); LOAD_D(GetPipelineCacheData); LOAD_D(MergePipelineCaches);
    LOAD_D(CreateDescriptorPool); LOAD_D(DestroyDescriptorPool); LOAD_D(ResetDescriptorPool);
    LOAD_D(AllocateDescriptorSets); LOAD_D(FreeDescriptorSets); LOAD_D(UpdateDescriptorSets);
    LOAD_D(CreateCommandPool); LOAD_D(DestroyCommandPool); LOAD_D(ResetCommandPool);
    LOAD_D(AllocateCommandBuffers); LOAD_D(FreeCommandBuffers);
    LOAD_D(BeginCommandBuffer); LOAD_D(EndCommandBuffer); LOAD_D(ResetCommandBuffer);
    LOAD_D(CreateFence); LOAD_D(DestroyFence); LOAD_D(ResetFences); LOAD_D(GetFenceStatus); LOAD_D(WaitForFences);
    LOAD_D(CreateSemaphore); LOAD_D(DestroySemaphore);
    LOAD_D(GetSemaphoreCounterValue);
    if (!dev->fn.GetSemaphoreCounterValue) dev->fn.GetSemaphoreCounterValue = (PFN_vkGetSemaphoreCounterValue)gdpa(rdev, "vkGetSemaphoreCounterValueKHR");
    LOAD_D(WaitSemaphores);
    if (!dev->fn.WaitSemaphores) dev->fn.WaitSemaphores = (PFN_vkWaitSemaphores)gdpa(rdev, "vkWaitSemaphoresKHR");
    LOAD_D(SignalSemaphore);
    if (!dev->fn.SignalSemaphore) dev->fn.SignalSemaphore = (PFN_vkSignalSemaphore)gdpa(rdev, "vkSignalSemaphoreKHR");
    LOAD_D(CreateEvent); LOAD_D(DestroyEvent); LOAD_D(GetEventStatus); LOAD_D(SetEvent); LOAD_D(ResetEvent);
    LOAD_D(CreateQueryPool); LOAD_D(CreateBufferView); LOAD_D(DestroyBufferView);
    LOAD_D(CmdBindPipeline); LOAD_D(CmdBindDescriptorSets); LOAD_D(CmdPushConstants);
    LOAD_D(CmdPushDescriptorSetKHR);
    LOAD_D(CmdDispatch); LOAD_D(CmdDispatchIndirect);
    LOAD_D(CmdCopyBuffer); LOAD_D(CmdCopyImage); LOAD_D(CmdCopyBufferToImage); LOAD_D(CmdCopyImageToBuffer);
    LOAD_D(CmdFillBuffer); LOAD_D(CmdUpdateBuffer); LOAD_D(CmdClearColorImage); LOAD_D(CmdPipelineBarrier);
    LOAD_D(CmdWriteTimestamp); LOAD_D(CmdWriteTimestamp2);
    if (!dev->fn.CmdWriteTimestamp2) dev->fn.CmdWriteTimestamp2 = (PFN_vkCmdWriteTimestamp2)gdpa(rdev, "vkCmdWriteTimestamp2KHR");
    LOAD_D(GetBufferDeviceAddress);
    if (!dev->fn.GetBufferDeviceAddress) dev->fn.GetBufferDeviceAddress = (PFN_vkGetBufferDeviceAddress)gdpa(rdev, "vkGetBufferDeviceAddressKHR");
    LOAD_D(GetBufferOpaqueCaptureAddress);
    if (!dev->fn.GetBufferOpaqueCaptureAddress) dev->fn.GetBufferOpaqueCaptureAddress = (PFN_vkGetBufferOpaqueCaptureAddress)gdpa(rdev, "vkGetBufferOpaqueCaptureAddressKHR");
    LOAD_D(GetDeviceMemoryOpaqueCaptureAddress);
    if (!dev->fn.GetDeviceMemoryOpaqueCaptureAddress) dev->fn.GetDeviceMemoryOpaqueCaptureAddress = (PFN_vkGetDeviceMemoryOpaqueCaptureAddress)gdpa(rdev, "vkGetDeviceMemoryOpaqueCaptureAddressKHR");
    LOAD_D(CreateCuModuleNVX); LOAD_D(DestroyCuModuleNVX);
    LOAD_D(CreateCuFunctionNVX); LOAD_D(DestroyCuFunctionNVX);
    LOAD_D(CmdCuLaunchKernelNVX);
#ifdef VK_EXT_descriptor_buffer
    if (dev->has_descriptor_buffer) {
        LOAD_D(GetDescriptorSetLayoutSizeEXT);
        LOAD_D(GetDescriptorSetLayoutBindingOffsetEXT);
        LOAD_D(GetDescriptorEXT);
        LOAD_D(CmdBindDescriptorBuffersEXT);
        LOAD_D(CmdSetDescriptorBufferOffsetsEXT);
        LOAD_D(CmdBindDescriptorBufferEmbeddedSamplersEXT);
        LOAD_D(GetBufferOpaqueCaptureDescriptorDataEXT);
        LOAD_D(GetImageOpaqueCaptureDescriptorDataEXT);
        LOAD_D(GetImageViewOpaqueCaptureDescriptorDataEXT);
        LOAD_D(GetSamplerOpaqueCaptureDescriptorDataEXT);
        dev->db_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
        dev->db_props.pNext = nullptr;
        VkPhysicalDeviceProperties2 dbp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dev->db_props};
        if (spd->inst->fn.GetPhysicalDeviceProperties2)
            spd->inst->fn.GetPhysicalDeviceProperties2(spd->real_pd, &dbp2);
    }
#endif
    LOAD_D(GetMemoryFdKHR);
    LOAD_D(GetSemaphoreFdKHR);
    dev->hopper.has_ext_mem_fd = want_ext_mem && (dev->fn.GetMemoryFdKHR != nullptr);
    dev->hopper.has_ext_sem_fd = want_ext_sem && (dev->fn.GetSemaphoreFdKHR != nullptr);
    dev->has_bda = (dev->fn.GetBufferDeviceAddress != nullptr) && spd->profile.enable_bda;
    dev->has_bda_cr = dev->has_bda && (f12.bufferDeviceAddressCaptureReplay == VK_TRUE) &&
                      (dev->fn.GetDeviceMemoryOpaqueCaptureAddress != nullptr);
    dev->has_tbuf_bindless = tbuf_bl_ok && spd->profile.enable_bindless && (dev->fn.CreateBufferView != nullptr);
    dev->has_bl_update_unused_while_pending = (f12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE);
#ifdef VK_EXT_device_fault
    if (want_dev_fault) {
        LOAD_D(GetDeviceFaultInfoEXT);
        dev->has_device_fault = (dev->fn.GetDeviceFaultInfoEXT != nullptr);
    }
#endif
#ifdef VK_NV_device_diagnostic_checkpoints
    if (want_nv_cp) {
        LOAD_D(CmdSetCheckpointNV);
        LOAD_D(GetQueueCheckpointDataNV);
        dev->has_nv_checkpoints = (dev->fn.CmdSetCheckpointNV != nullptr && dev->fn.GetQueueCheckpointDataNV != nullptr);
    }
#endif
    if (g_sm_dev_fault_en) {
        fprintf(stderr, "[SmDeviceFault] enabled=%d ext_device_fault=%d nv_checkpoints=%d\n",
                sm_config().device_fault, (int)dev->has_device_fault, (int)dev->has_nv_checkpoints);
    }
#undef LOAD_D

    sm_install_backend_cb_filter(dev);

    sm_init_device_queues_and_dag(dev, spd, rdev, req_qf, n_queues);

    VkDescriptorSetLayoutCreateInfo edci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr};
    VkResult r_edsl = dev->fn.CreateDescriptorSetLayout(dev->real_dev, &edci, nullptr, &dev->empty_dsl);
    if (r_edsl != VK_SUCCESS) {
        fprintf(stderr, "[SmRast] ERROR: CreateDescriptorSetLayout(empty_dsl) failed (%d)\n", (int)r_edsl);
        for (uint32_t L = 0; L < 8u; ++L) {
            if (dev->dag_lane_sem[L]) dev->fn.DestroySemaphore(dev->real_dev, dev->dag_lane_sem[L], nullptr);
        }
        for (auto* sq : dev->queues) delete sq;
        sm_uninstall_backend_cb_filter(dev);
        dev->fn.DestroyDevice(dev->real_dev, nullptr);
        delete dev;
        return r_edsl;
    }

    sm_load_internal_pipe_cache(dev);

    {
        VkPhysicalDeviceDescriptorIndexingProperties dip{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES};
        VkPhysicalDeviceProperties2 qp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dip};
        if (spd->inst->fn.GetPhysicalDeviceProperties2) {
            spd->inst->fn.GetPhysicalDeviceProperties2(spd->real_pd, &qp2);
            uint32_t lim = std::min(dip.maxPerStageDescriptorUpdateAfterBindSampledImages,
                                    dip.maxDescriptorSetUpdateAfterBindSampledImages);
            if (lim > 0u) dev->max_uab_sampled_images = lim;
        }
    }

    if (!sm_init_raster_engine(dev)) {
        fprintf(stderr, "[SmRast] ERROR: sm_init_raster_engine failed!\n");
        if (dev->empty_dsl) dev->fn.DestroyDescriptorSetLayout(dev->real_dev, dev->empty_dsl, nullptr);
        for (uint32_t L = 0; L < 8u; ++L) {
            if (dev->dag_lane_sem[L]) dev->fn.DestroySemaphore(dev->real_dev, dev->dag_lane_sem[L], nullptr);
        }
        for (auto* sq : dev->queues) delete sq;
        sm_uninstall_backend_cb_filter(dev);
        dev->fn.DestroyDevice(dev->real_dev, nullptr);
        delete dev;
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    sm_probe_linear_storage_coherence(dev, spd);

    sm_start_async_compiler(dev);

    *pDevice = reinterpret_cast<VkDevice>(dev);
    return VK_SUCCESS;
}

