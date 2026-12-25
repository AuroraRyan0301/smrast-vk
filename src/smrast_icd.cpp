// smrast_icd.cpp — Core globals, ring retirement hooks, dispatch table, and vk_icd* exports
#include "icd/icd_local.h"

bool g_sm_prof_en = false;
bool g_sm_diag_en = false;
SmProfCounters g_sm_prof;
const bool g_sm_cpu_prof_env = (sm_config().cpu_prof);
SmCpuProf g_sm_cpu_prof;
std::atomic<uint32_t> g_sm_trace_cnt{0};
std::atomic<int> g_sm_xray_frames{0};
bool g_sm_xray_env = false;
bool g_sm_xray_quiet = false;
const bool g_sm_fault_trace_en = (sm_config().fault_trace);
const bool g_sm_dev_fault_en = (sm_config().device_fault > 0);
std::atomic<uint32_t> g_sm_comp_pipe_seq{0};
SmXrayGpuState g_xray_gpu;
const bool g_sm_tldiag_env = (sm_config().timeline_diag);
std::atomic<int> g_sm_tldiag_frames{0};
uint64_t g_sm_tldiag_t0_us = 0;
std::mutex g_sm_tldiag_mtx;
std::vector<SmTlEvt> g_sm_tldiag_evts;

void sm_fault_bc_ensure(SmDevice* dev) {
    if (g_xray_gpu.bc_buf && g_xray_gpu.bc_dev == dev->real_dev) return;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 64,
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    VkBuffer buf = VK_NULL_HANDLE;
    if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &buf) != VK_SUCCESS) return;
    VkMemoryRequirements mr{};
    dev->fn.GetBufferMemoryRequirements(dev->real_dev, buf, &mr);
    uint32_t mt = UINT32_MAX;
    for (uint32_t i = 0; i < dev->pd->mem_props.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) &&
            (dev->pd->mem_props.memoryTypes[i].propertyFlags &
             (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            mt = i; break;
        }
    }
    if (mt == UINT32_MAX) return;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &mem) != VK_SUCCESS) return;
    if (dev->fn.BindBufferMemory(dev->real_dev, buf, mem, 0) != VK_SUCCESS) return;
    void* p = nullptr;
    if (dev->fn.MapMemory(dev->real_dev, mem, 0, 64, 0, &p) != VK_SUCCESS || !p) return;
    memset(p, 0, 64);
    g_xray_gpu.bc_buf = buf;
    g_xray_gpu.bc_mem = mem;
    g_xray_gpu.bc_dev = dev->real_dev;
    g_xray_gpu.bc_ptr = reinterpret_cast<volatile uint32_t*>(p);
    static std::atomic<bool> s_wd_started{false};
    if (!s_wd_started.exchange(true)) {
        std::thread([]() {
            uint32_t last_s = 0, last_e = 0, same_ticks = 0, last_dumped = 0;
            while (true) {
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                volatile uint32_t* bp = g_xray_gpu.bc_ptr;
                if (!bp) continue;
                uint32_t s = bp[0], e = bp[1];
                if (s == 0u) continue;
                if (s == last_s && e == last_e) {
                    same_ticks++;
                    const bool in_scope = (s != e);
                    const uint32_t thresh = in_scope ? 4u : 12u; // 2s inside GPU scope, 6s between scopes
                    if (same_ticks == thresh && s != last_dumped && (in_scope || g_xray_gpu.bc_seq > s)) {
                        last_dumped = s;
                        void* target_cb = g_xray_gpu.bc_cb[s % SmXrayGpuState::BC_RING];
                        fprintf(stderr, "[SmFaultTrace] %s: s=#%u e=#%u rec_seq=%u cb=%p\n",
                                in_scope ? "HUNG_IN_SCOPE(2s)" : "STALLED_BETWEEN(6s)",
                                s, e, g_xray_gpu.bc_seq, target_cb);
                        uint32_t lo = (s > 128u) ? (s - 128u) : 1u;
                        uint32_t hi = std::min(g_xray_gpu.bc_seq, s + 64u);
                        int printed = 0;
                        for (uint32_t k = lo; k <= hi; ++k) {
                            if (g_xray_gpu.bc_cb[k % SmXrayGpuState::BC_RING] != target_cb && k != s && k != e) continue;
                            if (k < s && printed > 12) continue;
                            const char* tag = (k == s && k != e) ? " <<< HUNG INSIDE THIS SCOPE!" :
                                              (k == s) ? " <<< LAST STARTED & FINISHED" :
                                              (k == e) ? " <<< LAST FINISHED" : "";
                            fprintf(stderr, "  #%u [cb=%p]: %s%s\n", k,
                                    g_xray_gpu.bc_cb[k % SmXrayGpuState::BC_RING],
                                    g_xray_gpu.bc_desc[k % SmXrayGpuState::BC_RING], tag);
                            printed++;
                            if (k > s && printed >= 20) break;
                        }
                        fflush(stderr);
                    }
                } else {
                    last_s = s; last_e = e; same_ticks = 0; last_dumped = 0;
                }
            }
        }).detach();
    }
}

void sm_fault_bc_dump(const char* where, VkResult r) {
    if (!g_sm_fault_trace_en || !g_xray_gpu.bc_ptr) return;
    std::lock_guard<std::mutex> lk(g_xray_gpu.mtx);
    uint32_t s_id = g_xray_gpu.bc_ptr[0];
    uint32_t e_id = g_xray_gpu.bc_ptr[1];
    fprintf(stderr, "[SmFaultTrace] %s returned %d! GPU breadcrumb: last_started=#%u last_finished=#%u (rec_seq=%u)\n",
            where, (int)r, s_id, e_id, g_xray_gpu.bc_seq);
    uint32_t min_id = (e_id > 0u && e_id < s_id) ? e_id : s_id;
    uint32_t lo = (min_id > 5u) ? (min_id - 5u) : 1u;
    uint32_t hi = std::min(g_xray_gpu.bc_seq, s_id + 6u);
    for (uint32_t k = lo; k <= hi; ++k) {
        const char* tag = (k == s_id && k != e_id) ? " <<< FAULTED/HUNG HERE!" :
                          (k == s_id) ? " <<< LAST STARTED" :
                          (k == e_id) ? " <<< LAST FINISHED" : "";
        fprintf(stderr, "  #%u: %s%s\n", k, g_xray_gpu.bc_desc[k % SmXrayGpuState::BC_RING], tag);
    }
    fflush(stderr);
}


void sm_fault_bda_track(SmDevice* dev, VkBuffer real_buf, uint64_t addr, uint64_t size, const char* tag) {
    if (!dev || !real_buf || !addr || !g_sm_dev_fault_en) return;
    std::lock_guard<std::mutex> lk(dev->fault_bda_mtx);
    SmDevice::SmFaultBdaRec rec{};
    rec.addr = addr; rec.size = size; rec.seq = ++dev->fault_bda_seq;
    if (tag) { snprintf(rec.tag, sizeof(rec.tag), "%s", tag); }
    dev->fault_bda_live[(uint64_t)(uintptr_t)real_buf] = rec;
}

void sm_fault_bda_free(SmDevice* dev, VkBuffer real_buf) {
    if (!dev || !real_buf || !g_sm_dev_fault_en) return;
    std::lock_guard<std::mutex> lk(dev->fault_bda_mtx);
    auto it = dev->fault_bda_live.find((uint64_t)(uintptr_t)real_buf);
    if (it != dev->fault_bda_live.end()) {
        if (dev->fault_bda_freed.size() >= 65536u) {
            dev->fault_bda_freed.erase(dev->fault_bda_freed.begin(), dev->fault_bda_freed.begin() + 16384u);
        }
        dev->fault_bda_freed.push_back(it->second);
        dev->fault_bda_live.erase(it);
    }
}

void sm_dump_device_fault(SmDevice* dev, SmQueue* q, const char* where, VkResult r) {
    if (!dev) return;
    if (g_sm_fault_trace_en) sm_fault_bc_dump(where, r);
    if (!g_sm_dev_fault_en) return;
    uint32_t n_dump = dev->device_fault_dump_cnt.fetch_add(1u, std::memory_order_acq_rel);
    if (n_dump >= 3u) return;
    fprintf(stderr, "[SmDeviceFault] #%u %s returned %d (draw=%u ds_cache_gen=%llu rec_seq=%u)\n",
            n_dump, where ? where : "?", (int)r,
            dev->rast.draw_ring.current_offset(),
            (unsigned long long)dev->rast.ds_cache_gen.load(std::memory_order_relaxed),
            g_xray_gpu.bc_seq);
#ifdef VK_EXT_device_fault
    if (dev->has_device_fault && dev->fn.GetDeviceFaultInfoEXT) {
        VkDeviceFaultCountsEXT cnt{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT, nullptr, 0, 0, 0};
        VkResult fr = dev->fn.GetDeviceFaultInfoEXT(dev->real_dev, &cnt, nullptr);
        if (fr == VK_SUCCESS || fr == VK_INCOMPLETE) {
            std::vector<VkDeviceFaultAddressInfoEXT> addrs(cnt.addressInfoCount);
            std::vector<VkDeviceFaultVendorInfoEXT> vends(cnt.vendorInfoCount);
            std::vector<uint8_t> vbin(cnt.vendorBinarySize);
            VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT, nullptr, {},
                                      addrs.empty() ? nullptr : addrs.data(),
                                      vends.empty() ? nullptr : vends.data(),
                                      vbin.empty() ? nullptr : vbin.data()};
            fr = dev->fn.GetDeviceFaultInfoEXT(dev->real_dev, &cnt, &info);
            fprintf(stderr, "[SmDeviceFault] EXT_device_fault r=%d desc=\"%s\" addrs=%u vendors=%u vbin=%llu\n",
                    (int)fr, info.description, cnt.addressInfoCount, cnt.vendorInfoCount,
                    (unsigned long long)cnt.vendorBinarySize);
            for (uint32_t i = 0; i < cnt.addressInfoCount && i < (uint32_t)addrs.size(); ++i) {
                uint64_t a = addrs[i].reportedAddress;
                fprintf(stderr, "  ADDR[%u]: type=%d addr=0x%llx prec=0x%llx",
                        i, (int)addrs[i].addressType, (unsigned long long)a, (unsigned long long)addrs[i].addressPrecision);
                if (a >= 0x10000ull) {
                    std::lock_guard<std::mutex> lk(dev->fault_bda_mtx);
                    for (const auto& kv : dev->fault_bda_live) {
                        if (a >= kv.second.addr && a < kv.second.addr + kv.second.size) {
                            fprintf(stderr, " [LIVE %s +0x%llx/0x%llx seq=%u]", kv.second.tag,
                                    (unsigned long long)(a - kv.second.addr), (unsigned long long)kv.second.size, kv.second.seq);
                            break;
                        }
                    }
                    for (auto it = dev->fault_bda_freed.rbegin(); it != dev->fault_bda_freed.rend(); ++it) {
                        if (a >= it->addr && a < it->addr + it->size) {
                            fprintf(stderr, " [FREED %s +0x%llx/0x%llx seq=%u]", it->tag,
                                    (unsigned long long)(a - it->addr), (unsigned long long)it->size, it->seq);
                            break;
                        }
                    }
                }
                fprintf(stderr, "\n");
            }
            for (uint32_t i = 0; i < cnt.vendorInfoCount && i < (uint32_t)vends.size(); ++i) {
                fprintf(stderr, "  VEND[%u]: code=0x%llx data=0x%llx desc=\"%s\"\n",
                        i, (unsigned long long)vends[i].vendorFaultCode,
                        (unsigned long long)vends[i].vendorFaultData, vends[i].description);
            }
        }
    }
#endif
#ifdef VK_NV_device_diagnostic_checkpoints
    if (dev->has_nv_checkpoints && dev->fn.GetQueueCheckpointDataNV) {
        std::vector<SmQueue*> qs;
        auto add_q = [&](SmQueue* cand) {
            if (!cand || !cand->real_q) return;
            for (SmQueue* ex : qs) if (ex->real_q == cand->real_q) return;
            qs.push_back(cand);
        };
        add_q(q);
        add_q(dev->main_queue);
        for (SmQueue* eq : dev->queues) add_q(eq);
        for (SmQueue* aq : dev->dag_async_queues) add_q(aq);
        for (size_t qi = 0; qi < qs.size(); ++qi) {
            uint32_t qc = 0u;
            dev->fn.GetQueueCheckpointDataNV(qs[qi]->real_q, &qc, nullptr);
            if (qc == 0u) continue;
            std::vector<VkCheckpointDataNV> cps(qc, VkCheckpointDataNV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV, nullptr, (VkPipelineStageFlagBits)0, nullptr});
            dev->fn.GetQueueCheckpointDataNV(qs[qi]->real_q, &qc, cps.data());
            fprintf(stderr, "[SmDeviceFault] NV_checkpoints q[%zu] (%u entries):\n", qi, qc);
            uint32_t max_id = 0u, min_id = UINT32_MAX;
            for (uint32_t i = 0; i < qc; ++i) {
                uintptr_t raw = (uintptr_t)cps[i].pCheckpointMarker;
                uint32_t id = (uint32_t)(raw >> 1);
                bool is_end = (raw & 1u) != 0u;
                const char* desc = (id > 0u) ? g_xray_gpu.bc_desc[id % SmXrayGpuState::BC_RING] : "?";
                fprintf(stderr, "  CP[%u]: stage=0x%x %s #%u: %s\n", i, (unsigned)cps[i].stage, is_end ? "END  " : "BEGIN", id, desc);
                if (id > 0u) { max_id = std::max(max_id, id); min_id = std::min(min_id, id); }
            }
            if (max_id > 0u) {
                uint32_t lo = (min_id > 6u) ? (min_id - 6u) : 1u;
                uint32_t hi = std::min(g_xray_gpu.bc_seq, max_id + 12u);
                fprintf(stderr, "[SmDeviceFault] Recorded scopes [%u..%u] around checkpoints:\n", lo, hi);
                for (uint32_t k = lo; k <= hi; ++k) {
                    fprintf(stderr, "  #%u: %s\n", k, g_xray_gpu.bc_desc[k % SmXrayGpuState::BC_RING]);
                }
            }
        }
    }
#endif
    sm_rings_print_summary(dev);
    fflush(stderr);
}


static void sm_rings_apply_watermark(SmDevice* dev, const smrast::icd::RingWatermark& wm) {
    dev->rast.draw_ring.retire_up_to(wm.draw);
    dev->rast.batch_meta_ring.retire_up_to(wm.batch_meta);
    dev->rast.mega_meta_ring.retire_up_to(wm.mega_meta);
    dev->rast.xfb_meta_ring.retire_up_to(wm.xfb_meta);
    dev->rast.copy_desc_ring.retire_up_to(wm.copy_desc);
    dev->rt.rt_dispatch_ring.retire_up_to(wm.rt_dispatch);
}

static smrast::icd::RingWatermark sm_rings_snapshot(const SmDevice* dev) {
    smrast::icd::RingWatermark wm{};
    wm.draw = dev->rast.draw_ring.current_head();
    wm.batch_meta = dev->rast.batch_meta_ring.current_head();
    wm.mega_meta = dev->rast.mega_meta_ring.current_head();
    wm.xfb_meta = dev->rast.xfb_meta_ring.current_head();
    wm.copy_desc = dev->rast.copy_desc_ring.current_head();
    wm.rt_dispatch = dev->rt.rt_dispatch_ring.current_head();
    return wm;
}

static bool sm_rings_poll_fence(void* ctx, uint64_t fkey) {
    auto* dev = reinterpret_cast<SmDevice*>(ctx);
    if (!dev || !dev->fn.GetFenceStatus || !dev->real_dev || !fkey) return false;
    return dev->fn.GetFenceStatus(dev->real_dev, reinterpret_cast<VkFence>(static_cast<uintptr_t>(fkey))) == VK_SUCCESS;
}

static bool sm_rings_poll_sem(void* ctx, uint64_t skey, uint64_t target) {
    auto* dev = reinterpret_cast<SmDevice*>(ctx);
    if (!dev || !dev->fn.GetSemaphoreCounterValue || !dev->real_dev || !skey) return false;
    uint64_t cur = 0ull;
    if (dev->fn.GetSemaphoreCounterValue(dev->real_dev, reinterpret_cast<VkSemaphore>(static_cast<uintptr_t>(skey)), &cur) != VK_SUCCESS)
        return false;
    return cur >= target;
}

void sm_rings_try_reclaim(void* dev_ptr) {
    auto* dev = reinterpret_cast<SmDevice*>(dev_ptr);
    if (!dev) return;
    smrast::icd::RingWatermark wm{};
    if (dev->rast.ring_retire.poll_and_drain(sm_rings_poll_fence, sm_rings_poll_sem, dev, wm)) {
        sm_rings_apply_watermark(dev, wm);
    }
}

uint32_t sm_ring_alloc_range(SmDevice* dev, smrast::icd::MonotonicRing& ring, uint32_t count, bool contiguous) {
    return ring.alloc(count, contiguous, sm_rings_try_reclaim, dev).offset;
}

uint32_t sm_ring_alloc_one(SmDevice* dev, smrast::icd::MonotonicRing& ring) {
    return ring.alloc_single(nullptr, sm_rings_try_reclaim, dev);
}

void sm_rings_record_submit(SmDevice* dev, SmQueue* q, VkFence fence, VkSemaphore tl_sem, uint64_t tl_val) {
    if (!dev || !q) return;
    const uint64_t qk = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(q->real_q));
    const uint64_t fk = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fence));
    const uint64_t sk = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tl_sem));
    dev->rast.ring_retire.record(qk, fk, sk, tl_val, sm_rings_snapshot(dev));
}

void sm_rings_on_fence_done(SmDevice* dev, VkFence fence) {
    if (!dev || !fence) return;
    smrast::icd::RingWatermark wm{};
    if (dev->rast.ring_retire.complete_fence(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fence)), wm)) {
        sm_rings_apply_watermark(dev, wm);
    }
}

void sm_rings_on_timeline_done(SmDevice* dev, VkSemaphore sem, uint64_t val) {
    if (!dev || !sem) return;
    smrast::icd::RingWatermark wm{};
    if (dev->rast.ring_retire.complete_timeline(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sem)), val, wm)) {
        sm_rings_apply_watermark(dev, wm);
    }
}

void sm_rings_on_semaphore_destroy(SmDevice* dev, VkSemaphore sem) {
    if (!dev || !sem) return;
    dev->rast.ring_retire.detach_semaphore(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sem)));
}

void sm_rings_on_queue_idle(SmDevice* dev, SmQueue* q) {
    if (!dev || !q) return;
    smrast::icd::RingWatermark wm{};
    if (dev->rast.ring_retire.complete_queue(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(q->real_q)), wm)) {
        sm_rings_apply_watermark(dev, wm);
    }
}

void sm_rings_on_device_idle(SmDevice* dev) {
    if (!dev) return;
    dev->rast.draw_ring.retire_all();
    dev->rast.batch_meta_ring.retire_all();
    dev->rast.mega_meta_ring.retire_all();
    dev->rast.xfb_meta_ring.retire_all();
    dev->rast.copy_desc_ring.retire_all();
    dev->rt.rt_dispatch_ring.retire_all();
    dev->rast.ring_retire.clear();
}

bool sm_rings_any_overflow(const SmDevice* dev) {
    if (!dev) return false;
    return dev->rast.draw_ring.has_overflowed() ||
           dev->rast.batch_meta_ring.has_overflowed() ||
           dev->rast.mega_meta_ring.has_overflowed() ||
           dev->rast.xfb_meta_ring.has_overflowed() ||
           dev->rast.copy_desc_ring.has_overflowed() ||
           dev->rt.rt_dispatch_ring.has_overflowed();
}

void sm_rings_print_summary(const SmDevice* dev) {
    if (!dev) return;
    const smrast::icd::MonotonicRing* rs[6] = {
        &dev->rast.draw_ring, &dev->rast.batch_meta_ring,
        &dev->rast.mega_meta_ring, &dev->rast.xfb_meta_ring,
        &dev->rast.copy_desc_ring, &dev->rt.rt_dispatch_ring
    };
    fprintf(stderr, "[SmRast][RingSummary]");
    for (const auto* r : rs) {
        fprintf(stderr, " %s(head=%llu peak=%llu/%u wraps=%llu ovf=%llu)",
                r->name ? r->name : "?",
                (unsigned long long)r->current_head(),
                (unsigned long long)r->peak_in_flight.load(std::memory_order_relaxed),
                r->capacity,
                (unsigned long long)r->wrap_count.load(std::memory_order_relaxed),
                (unsigned long long)r->overflow_count.load(std::memory_order_relaxed));
    }
    fprintf(stderr, "\n");
}

void sm_xray_gpu_ensure(SmDevice* dev) {
    if (g_xray_gpu.qp && g_xray_gpu.qp_dev == dev->real_dev) return;
    auto gdpa = dev->pd->inst->fn.GetDeviceProcAddr;
    g_xray_gpu.pfnCreateQP = (PFN_vkCreateQueryPool)gdpa(dev->real_dev, "vkCreateQueryPool");
    g_xray_gpu.pfnResetQP  = (PFN_vkCmdResetQueryPool)gdpa(dev->real_dev, "vkCmdResetQueryPool");
    g_xray_gpu.pfnWriteTS  = (PFN_vkCmdWriteTimestamp)gdpa(dev->real_dev, "vkCmdWriteTimestamp");
    g_xray_gpu.pfnGetQPR   = (PFN_vkGetQueryPoolResults)gdpa(dev->real_dev, "vkGetQueryPoolResults");
    if (!g_xray_gpu.pfnCreateQP || !g_xray_gpu.pfnResetQP || !g_xray_gpu.pfnWriteTS || !g_xray_gpu.pfnGetQPR) return;
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, SmXrayGpuState::MAX_Q, 0};
    if (g_xray_gpu.pfnCreateQP(dev->real_dev, &qci, nullptr, &g_xray_gpu.qp) == VK_SUCCESS) {
        g_xray_gpu.qp_dev = dev->real_dev;
        g_xray_gpu.next_q = 0;
        g_xray_gpu.evts.clear();
    }
}


void sm_xray_gpu_dump(SmDevice* dev, bool final_frame) {
    std::lock_guard<std::mutex> lk(g_xray_gpu.mtx);
    if (!g_xray_gpu.qp || g_xray_gpu.next_q == 0 || g_xray_gpu.dump_start_evt >= g_xray_gpu.evts.size()) return;
    const size_t e0 = 0;
    const size_t e1 = g_xray_gpu.evts.size();
    if (!final_frame) return; // wait until final captured frame so pipelined CBs from frame 1..2 are 100% executed!
    std::vector<uint64_t> res(g_xray_gpu.next_q * 2, 0);
    VkResult r = g_xray_gpu.pfnGetQPR(dev->real_dev, g_xray_gpu.qp, 0, g_xray_gpu.next_q,
                                      res.size() * sizeof(uint64_t), res.data(), 16,
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    double ns_per_tick = dev->pd->props.limits.timestampPeriod > 0.0f ? (double)dev->pd->props.limits.timestampPeriod : 1.0;
    double cat_ms[8] = {0}, small_ms[8] = {0};
    int    cat_cnt[8] = {0}, small_cnt[8] = {0};
    double sub_ms[12] = {0}; int sub_cnt[12] = {0};
    static const char* kSubNames[12] = {"IndPrep","IdxScan","VS","Bin","Fine","FS","DepthOnly","HiZ","FusedIP","Q.VS","Q.FS","OtherSub"};
    uint64_t t_min = UINT64_MAX, t_max = 0;
    for (size_t i = e0; i < e1; ++i) {
        const auto& ev = g_xray_gpu.evts[i];
        if (res[ev.q0 * 2 + 1] == 0 || res[ev.q1 * 2 + 1] == 0) continue;
        uint64_t t0 = res[ev.q0 * 2], t1 = res[ev.q1 * 2];
        if (ev.cat < 7) {
            if (t0 < t_min) t_min = t0;
            if (t1 > t_max) t_max = t1;
        }
    }
    fprintf(stderr, "[SmXRay-GPU] === GPU TIMESTAMP BREAKDOWN (r=%d, evts=%zu..%zu, period=%.2fns) ===\n",
            (int)r, e0, e1, ns_per_tick);
    for (size_t i = e0; i < e1; ++i) {
        const auto& ev = g_xray_gpu.evts[i];
        uint64_t a0 = res[ev.q0 * 2 + 1], a1 = res[ev.q1 * 2 + 1];
        if (a0 == 0 || a1 == 0) continue;
        uint64_t t0 = res[ev.q0 * 2], t1 = res[ev.q1 * 2];
        double ms = (t1 >= t0) ? ((double)(t1 - t0) * ns_per_tick / 1e6) : 0.0;
        if (ev.cat < 8) {
            cat_ms[ev.cat] += ms; cat_cnt[ev.cat]++;
            if (ms < 0.08) { small_ms[ev.cat] += ms; small_cnt[ev.cat]++; }
        }
        if (ev.cat == 7) {
            int si = 11;
            if (strstr(ev.desc, "FusedIP")) si = 8;
            else if (strstr(ev.desc, "Q.VS(")) si = 9;
            else if (strstr(ev.desc, "Q.FS(")) si = 10;
            else if (strstr(ev.desc, "IndPrep")) si = 0;
            else if (strstr(ev.desc, "IdxScan")) si = 1;
            else if (strstr(ev.desc, ".VS(") || strstr(ev.desc, "-> VS(")) si = 2;
            else if (strstr(ev.desc, ".Bin(") || strstr(ev.desc, "-> Bin(")) si = 3;
            else if (strstr(ev.desc, ".Fine(") || strstr(ev.desc, "-> Fine(")) si = 4;
            else if (strstr(ev.desc, ".FS(") || strstr(ev.desc, "-> FS(")) si = 5;
            else if (strstr(ev.desc, "DepthOnly") || strstr(ev.desc, "DepOnly")) si = 6;
            else if (strstr(ev.desc, "HiZ")) si = 7;
            sub_ms[si] += ms; sub_cnt[si]++;
        }
        const double kMinTopMs = sm_config().xray_min_top_ms;
        const double kMinSubMs = sm_config().xray_min_sub_ms;
        if (ms >= kMinTopMs || (ev.cat == 7 && ms >= kMinSubMs)) {
            double r0 = (t0 >= t_min && t_min != UINT64_MAX) ? ((double)(t0 - t_min) * ns_per_tick / 1e6) : 0.0;
            double r1 = (t1 >= t_min && t_min != UINT64_MAX) ? ((double)(t1 - t_min) * ns_per_tick / 1e6) : 0.0;
            fprintf(stderr, "[SmXRay-GPU] #%03zu %6.2f ms [%5.2f..%5.2f] | %s\n", i - e0, ms, r0, r1, ev.desc);
        }
    }
    double sum_top = cat_ms[0] + cat_ms[1] + cat_ms[2] + cat_ms[3] + cat_ms[4] + cat_ms[5] + cat_ms[6];
    double wall_ms = (t_max >= t_min && t_min != UINT64_MAX) ? ((double)(t_max - t_min) * ns_per_tick / 1e6) : 0.0;
    fprintf(stderr, "[SmXRay-GPU] TOTALS: Draw3D=%.2fms(%d) DrawInd=%.2fms(%d) DrawQuad=%.2fms(%d) AppCS=%.2fms(%d) SyncA2I=%.2fms(%d) SyncI2A=%.2fms(%d) Clear=%.2fms(%d) | SUM=%.2fms WALL=%.2fms GAP=%.2fms\n",
            cat_ms[0], cat_cnt[0], cat_ms[1], cat_cnt[1], cat_ms[2], cat_cnt[2],
            cat_ms[3], cat_cnt[3], cat_ms[4], cat_cnt[4], cat_ms[5], cat_cnt[5], cat_ms[6], cat_cnt[6],
            sum_top, wall_ms, std::max(0.0, wall_ms - sum_top));
    fprintf(stderr, "[SmXRay-GPU] SMALL(<0.08ms): Draw3D=%.2fms(%d) DrawInd=%.2fms(%d) DrawQuad=%.2fms(%d) AppCS=%.2fms(%d) SyncA2I=%.2fms(%d) SyncI2A=%.2fms(%d) Clear=%.2fms(%d)\n",
            small_ms[0], small_cnt[0], small_ms[1], small_cnt[1], small_ms[2], small_cnt[2],
            small_ms[3], small_cnt[3], small_ms[4], small_cnt[4], small_ms[5], small_cnt[5], small_ms[6], small_cnt[6]);
    if (cat_cnt[7] > 0) {
        fprintf(stderr, "[SmXRay-GPU] SUBSTAGES:");
        for (int s = 0; s < 12; ++s) if (sub_cnt[s] > 0) fprintf(stderr, " %s=%.2fms(%d)", kSubNames[s], sub_ms[s], sub_cnt[s]);
        fprintf(stderr, "\n");
    }
    fflush(stderr);
    g_xray_gpu.dump_start_evt = e1;
    if (final_frame) {
        g_xray_gpu.next_q = 0;
        g_xray_gpu.dump_start_evt = 0;
        g_xray_gpu.evts.clear();
    }
}

void sm_tldiag_dump_and_clear() {
    std::lock_guard<std::mutex> lk(g_sm_tldiag_mtx);
    fprintf(stderr, "[SmTlDiag] === DUMP %zu events ===\n", g_sm_tldiag_evts.size());
    for (const auto& e : g_sm_tldiag_evts) {
        fprintf(stderr, "[SmTlDiag] t=%7.2fms dur=%6.2fms tid=%5u %-10s a=%llu b=%llu c=%llu\n",
                e.t_us / 1000.0, e.dur_us / 1000.0, e.tid, e.tag,
                (unsigned long long)e.a, (unsigned long long)e.b, (unsigned long long)e.c);
    }
    fflush(stderr);
    g_sm_tldiag_evts.clear();
    g_sm_tldiag_t0_us = 0;
}


uint32_t sanitize_stage_mask(VkPipelineStageFlags m) {
    // VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT is valid and REQUIRED on compute queues for vkCmdDispatchIndirect!
    // Also OR COMPUTE_SHADER_BIT because SmRast executes vkCmdDrawIndirect via compute shader ind_prep.
    const uint32_t gfx = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
                         VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT |
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT |
                         VK_PIPELINE_STAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
                         VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT |
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                         VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
    uint32_t out = m & ~gfx;
    if (m & (gfx | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT)) out |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (m & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) out |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    if (out == 0) out = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    return out;
}

VkPipelineStageFlags2 sanitize_stage_mask2(VkPipelineStageFlags2 m) {
    const VkPipelineStageFlags2 gfx =
        VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
        VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
        VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
        VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
        VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |
        VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
        VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT;
    VkPipelineStageFlags2 out = m & ~gfx;
    if (m & (gfx | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)) out |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    if (m & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) out |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    if (out == 0) out = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    return out;
}

VkPipelineStageFlags sanitize_stage2_to_stage1(VkPipelineStageFlags2 m) {
    VkPipelineStageFlags out = 0u;
    constexpr VkPipelineStageFlags2 kGfx2 =
        VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
        VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
        VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
        VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
        VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |
        VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
        VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT;
    constexpr VkPipelineStageFlags2 kXfer2 =
        VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
        VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
        VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    if (m & (kGfx2 | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT))
        out |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (m & (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT))
        out |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    if (m & kXfer2)
        out |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (m & VK_PIPELINE_STAGE_2_HOST_BIT)
        out |= VK_PIPELINE_STAGE_HOST_BIT;
    if (m & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
        out |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    if (m & VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)
        out |= VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (m & VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)
        out |= VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    return out;
}

void ensure_stage_covers_access(VkPipelineStageFlags& st, VkAccessFlags ac) {
    if (ac & (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT))
        st |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (ac & (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT))
        st |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (ac & VK_ACCESS_INDIRECT_COMMAND_READ_BIT)
        st |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    if (ac & (VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT))
        st |= VK_PIPELINE_STAGE_HOST_BIT;
}

VkAccessFlags sanitize_access_mask(VkAccessFlags m) {
    // Preserve VK_ACCESS_INDIRECT_COMMAND_READ_BIT for hardware vkCmdDispatchIndirect on qf[2],
    // while also exposing SHADER_READ for compute-emulated DrawIndirect (ind_prep) & conditional rendering!
    const VkAccessFlags gfx = VK_ACCESS_INDEX_READ_BIT |
                              VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INPUT_ATTACHMENT_READ_BIT |
                              VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                              VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT |
                              VK_ACCESS_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
                              VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                              VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    VkAccessFlags out = m & ~gfx;
    if (m & gfx) out |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    if (m & VK_ACCESS_INDIRECT_COMMAND_READ_BIT) out |= VK_ACCESS_SHADER_READ_BIT;
    return out;
}

VkAccessFlags sanitize_access_mask2(VkAccessFlags2 m) {
    // Preserve high 64-bit sync2 access flags (bits 32..34) that truncate to 0 if cast directly to VkAccessFlags!
    VkAccessFlags out = sanitize_access_mask((VkAccessFlags)(m & 0xFFFFFFFFULL));
    if (m & (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
             VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR | VK_ACCESS_2_MICROMAP_READ_BIT_EXT))
        out |= VK_ACCESS_SHADER_READ_BIT;
    if (m & (VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_MICROMAP_WRITE_BIT_EXT))
        out |= VK_ACCESS_SHADER_WRITE_BIT;
    return out;
}

VkImageLayout sanitize_layout(VkImageLayout l) {
    if (l == VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR) return VK_IMAGE_LAYOUT_GENERAL;
    switch (l) {
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT:
        case VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR:
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
            return VK_IMAGE_LAYOUT_GENERAL;
        default:
            return l;
    }
}

bool sm_img_always_general(const SmImage* si) {
    return si && (si->linear_aliased || ((si->direct_storage_ok || si->compute_sync_ok) && !si->is_swapchain && !si->is_depth));
}

void sm_ensure_always_general_inited(SmCommandBuffer* scb, SmImage* img) {
    if (!img || !img->real_img || img->real_layout_inited || !sm_img_always_general(img)) return;
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &bar);
    img->real_layout_inited = true;
}

uint32_t pack_clear_color(const VkClearColorValue& c, VkFormat fmt) {
    float r = std::clamp(c.float32[0], 0.0f, 1.0f);
    float g = std::clamp(c.float32[1], 0.0f, 1.0f);
    float b = std::clamp(c.float32[2], 0.0f, 1.0f);
    float a = std::clamp(c.float32[3], 0.0f, 1.0f);
    bool bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    uint32_t ur = (uint32_t)std::nearbyint(r * 255.0f);
    uint32_t ug = (uint32_t)std::nearbyint(g * 255.0f);
    uint32_t ub = (uint32_t)std::nearbyint(b * 255.0f);
    uint32_t ua = (uint32_t)std::nearbyint(a * 255.0f);
    return bgra ? (ub | (ug << 8) | (ur << 16) | (ua << 24))
                : (ur | (ug << 8) | (ub << 16) | (ua << 24));
}

// =============================================================================
// Dispatch Table & Official Khronos Vulkan ICD Entry Points
// =============================================================================
static PFN_vkVoidFunction sm_lookup_fn(const char* name) {
    if (!name) return nullptr;
#define MAP(n) if (strcmp(name, "vk" #n) == 0) return (PFN_vkVoidFunction)sm_##n
    MAP(EnumerateInstanceExtensionProperties);
    MAP(EnumerateInstanceLayerProperties);
    MAP(EnumerateInstanceVersion);
    MAP(CreateInstance);
    MAP(DestroyInstance);
    MAP(EnumeratePhysicalDevices);
    MAP(EnumeratePhysicalDeviceGroups);
    MAP(GetPhysicalDeviceProperties);
    MAP(GetPhysicalDeviceProperties2);
    MAP(GetPhysicalDeviceFeatures);
    MAP(GetPhysicalDeviceFeatures2);
    MAP(GetPhysicalDeviceQueueFamilyProperties);
    MAP(GetPhysicalDeviceQueueFamilyProperties2);
    MAP(GetPhysicalDeviceMemoryProperties);
    MAP(GetPhysicalDeviceMemoryProperties2);
    MAP(GetPhysicalDeviceFormatProperties);
    MAP(GetPhysicalDeviceFormatProperties2);
    MAP(GetPhysicalDeviceImageFormatProperties);
    MAP(GetPhysicalDeviceImageFormatProperties2);
    MAP(GetPhysicalDeviceSparseImageFormatProperties);
    MAP(GetPhysicalDeviceSparseImageFormatProperties2);
    MAP(GetPhysicalDeviceExternalBufferProperties);
    MAP(GetPhysicalDeviceExternalFenceProperties);
    MAP(GetPhysicalDeviceExternalSemaphoreProperties);
    MAP(GetPhysicalDeviceToolProperties);
    MAP(EnumerateDeviceExtensionProperties);
    MAP(EnumerateDeviceLayerProperties);
    MAP(CreateDevice);
    MAP(DestroyDevice);
    MAP(GetDeviceQueue);
    MAP(GetDeviceQueue2);
    MAP(DeviceWaitIdle);
    MAP(QueueWaitIdle);
    MAP(QueueSubmit);
    MAP(AllocateMemory);
    MAP(FreeMemory);
    MAP(MapMemory);
    MAP(UnmapMemory);
    MAP(FlushMappedMemoryRanges);
    MAP(InvalidateMappedMemoryRanges);
    MAP(CreateBuffer);
    MAP(DestroyBuffer);
    MAP(GetBufferMemoryRequirements);
    MAP(GetBufferMemoryRequirements2);
    MAP(BindBufferMemory);
    MAP(BindBufferMemory2);
    MAP(CreateImage);
    MAP(DestroyImage);
    MAP(GetImageMemoryRequirements);
    MAP(GetImageMemoryRequirements2);
    MAP(BindImageMemory);
    MAP(BindImageMemory2);
    MAP(GetImageSubresourceLayout);
    MAP(CreateImageView);
    MAP(DestroyImageView);
    MAP(CreateSampler);
    MAP(DestroySampler);
    MAP(CreateShaderModule);
    MAP(DestroyShaderModule);
    MAP(CreateDescriptorSetLayout);
    MAP(DestroyDescriptorSetLayout);
    MAP(CreateDescriptorPool);
    MAP(DestroyDescriptorPool);
    MAP(ResetDescriptorPool);
    MAP(AllocateDescriptorSets);
    MAP(FreeDescriptorSets);
    MAP(UpdateDescriptorSets);
    MAP(CreatePipelineLayout);
    MAP(DestroyPipelineLayout);
    MAP(CreateRenderPass);
    MAP(CreateRenderPass2);
    MAP(DestroyRenderPass);
    MAP(CreateFramebuffer);
    MAP(DestroyFramebuffer);
    MAP(CreatePipelineCache);
    MAP(DestroyPipelineCache);
    MAP(GetPipelineCacheData);
    MAP(CreateComputePipelines);
    MAP(CreateGraphicsPipelines);
    MAP(DestroyPipeline);
    MAP(CreateCommandPool);
    MAP(DestroyCommandPool);
    MAP(ResetCommandPool);
    MAP(AllocateCommandBuffers);
    MAP(FreeCommandBuffers);
    MAP(BeginCommandBuffer);
    MAP(EndCommandBuffer);
    MAP(ResetCommandBuffer);
    MAP(CreateFence);
    MAP(DestroyFence);
    MAP(ResetFences);
    MAP(GetFenceStatus);
    MAP(WaitForFences);
    MAP(CreateSemaphore);
    MAP(DestroySemaphore);
    MAP(GetSemaphoreCounterValue);
    MAP(WaitSemaphores);
    MAP(SignalSemaphore);
    MAP(CreateEvent);
    MAP(DestroyEvent);
    MAP(GetEventStatus);
    MAP(SetEvent);
    MAP(ResetEvent);
    MAP(CreateQueryPool);
    MAP(DestroyQueryPool);
    MAP(GetQueryPoolResults);
    MAP(ResetQueryPool);
    MAP(CreateBufferView);
    MAP(DestroyBufferView);
    MAP(GetBufferDeviceAddress);
    MAP(CreateDescriptorUpdateTemplate);
    MAP(DestroyDescriptorUpdateTemplate);
    MAP(UpdateDescriptorSetWithTemplate);
    MAP(GetDeviceBufferMemoryRequirements);
    MAP(GetDeviceImageMemoryRequirements);
    MAP(QueueSubmit2);
    MAP(CmdResetQueryPool);
    MAP(CmdBeginQuery);
    MAP(CmdEndQuery);
    MAP(CmdWriteTimestamp);
    MAP(CmdWriteTimestamp2);
    MAP(CmdCopyQueryPoolResults);
    MAP(CmdCopyBuffer2);
    MAP(CmdCopyImage2);
    MAP(CmdCopyBufferToImage2);
    MAP(CmdCopyImageToBuffer2);
    MAP(CmdBlitImage2);
    MAP(CmdResolveImage);
    MAP(CmdResolveImage2);
    MAP(CmdClearAttachments);
    MAP(CmdDrawIndirect);
    MAP(CmdDrawIndexedIndirect);
    MAP(CmdDrawIndirectCount);
    MAP(CmdDrawIndexedIndirectCount);
    MAP(CmdSetEvent);
    MAP(CmdResetEvent);
    MAP(CmdWaitEvents);
    MAP(CmdSetEvent2);
    MAP(CmdResetEvent2);
    MAP(CmdWaitEvents2);
    MAP(CmdBeginQueryIndexedEXT);
    MAP(CmdEndQueryIndexedEXT);
    MAP(MergePipelineCaches);
    MAP(GetDeviceMemoryCommitment);
    MAP(GetRenderAreaGranularity);
    MAP(GetImageSparseMemoryRequirements);
    MAP(GetImageSparseMemoryRequirements2);
    MAP(QueueBindSparse);
    MAP(SetDebugUtilsObjectNameEXT);
    MAP(SetDebugUtilsObjectTagEXT);
    MAP(CmdBeginDebugUtilsLabelEXT);
    MAP(CmdEndDebugUtilsLabelEXT);
    MAP(CmdInsertDebugUtilsLabelEXT);
    MAP(QueueBeginDebugUtilsLabelEXT);
    MAP(QueueEndDebugUtilsLabelEXT);
    MAP(QueueInsertDebugUtilsLabelEXT);
    MAP(CreateDebugUtilsMessengerEXT);
    MAP(DestroyDebugUtilsMessengerEXT);
    MAP(SubmitDebugUtilsMessageEXT);
    MAP(CmdExecuteCommands);
    MAP(CmdBeginRenderPass);
    MAP(CmdBeginRenderPass2);
    MAP(CmdEndRenderPass);
    MAP(CmdEndRenderPass2);
    MAP(CmdNextSubpass);
    MAP(CmdNextSubpass2);
    MAP(CmdBeginRendering);
    MAP(CmdEndRendering);
    MAP(GetDescriptorSetLayoutSupport);
    MAP(TrimCommandPool);
    MAP(GetDeviceGroupPeerMemoryFeatures);
    MAP(CmdSetDeviceMask);
    MAP(CmdDispatchBase);
    MAP(GetBufferOpaqueCaptureAddress);
    MAP(GetDeviceMemoryOpaqueCaptureAddress);
    MAP(GetDeviceImageSparseMemoryRequirements);
    MAP(CreatePrivateDataSlot);
    MAP(DestroyPrivateDataSlot);
    MAP(SetPrivateData);
    MAP(GetPrivateData);
    MAP(AcquireNextImage2KHR);
    MAP(CmdPushDescriptorSet2KHR);
    MAP(CmdPushDescriptorSetWithTemplate2KHR);
    MAP(CmdBindPipeline);
    MAP(CmdBindDescriptorSets);
    MAP(CmdPushConstants);
    MAP(CmdPushDescriptorSetKHR);
    MAP(CmdPushDescriptorSetWithTemplateKHR);
    MAP(CmdBeginConditionalRenderingEXT);
    MAP(CmdEndConditionalRenderingEXT);
    MAP(CmdSetViewport);
    MAP(CmdSetViewportWithCount);
    MAP(CmdSetScissor);
    MAP(CmdSetScissorWithCount);
    MAP(CmdSetCullMode);
    MAP(CmdSetFrontFace);
    MAP(CmdSetPrimitiveTopology);
    MAP(CmdSetDepthTestEnable);
    MAP(CmdSetDepthWriteEnable);
    MAP(CmdSetDepthCompareOp);
    MAP(CmdSetDepthBoundsTestEnable);
    MAP(CmdSetStencilTestEnable);
    MAP(CmdSetStencilOp);
    MAP(CmdSetLineWidth);
    MAP(CmdSetDepthBias);
    MAP(CmdSetBlendConstants);
    MAP(CmdSetDepthBounds);
    MAP(CmdSetStencilCompareMask);
    MAP(CmdSetStencilWriteMask);
    MAP(CmdSetStencilReference);
    MAP(CmdBindVertexBuffers);
    MAP(CmdBindVertexBuffers2);
    MAP(CmdBindIndexBuffer);
    MAP(CmdDraw);
    MAP(CmdDrawIndexed);
    MAP(CmdDispatch);
    MAP(CmdDispatchIndirect);
    MAP(CmdCopyBuffer);
    MAP(CmdCopyImage);
    MAP(CmdCopyBufferToImage);
    MAP(CmdCopyImageToBuffer);
    MAP(CmdBlitImage);
    MAP(CmdFillBuffer);
    MAP(CmdUpdateBuffer);
    MAP(CmdClearColorImage);
    MAP(CmdClearDepthStencilImage);
    MAP(CmdPipelineBarrier);
    MAP(CmdPipelineBarrier2);
    MAP(CreateXcbSurfaceKHR);
    MAP(CreateXlibSurfaceKHR);
    MAP(DestroySurfaceKHR);
    MAP(GetPhysicalDeviceXcbPresentationSupportKHR);
    MAP(GetPhysicalDeviceXlibPresentationSupportKHR);
    MAP(GetPhysicalDeviceSurfaceSupportKHR);
    MAP(GetPhysicalDeviceSurfaceCapabilitiesKHR);
    MAP(GetPhysicalDeviceSurfaceCapabilities2KHR);
    MAP(GetPhysicalDeviceSurfaceFormatsKHR);
    MAP(GetPhysicalDeviceSurfaceFormats2KHR);
    MAP(GetPhysicalDeviceSurfacePresentModesKHR);
    MAP(CreateSwapchainKHR);
    MAP(DestroySwapchainKHR);
    MAP(GetSwapchainImagesKHR);
    MAP(AcquireNextImageKHR);
    MAP(QueuePresentKHR);
#undef MAP
    // Aliases for KHR physical device & device queries
    if (strcmp(name, "vkGetPhysicalDeviceProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceProperties2;
    if (strcmp(name, "vkGetPhysicalDeviceFeatures2KHR") == 0)   return (PFN_vkVoidFunction)sm_GetPhysicalDeviceFeatures2;
    if (strcmp(name, "vkGetPhysicalDeviceMemoryProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceMemoryProperties2;
    if (strcmp(name, "vkGetPhysicalDeviceQueueFamilyProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceQueueFamilyProperties2;
    if (strcmp(name, "vkGetPhysicalDeviceFormatProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceFormatProperties2;
    if (strcmp(name, "vkGetPhysicalDeviceImageFormatProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceImageFormatProperties2;
    if (strcmp(name, "vkGetPhysicalDeviceSparseImageFormatProperties2KHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceSparseImageFormatProperties2;
    if (strcmp(name, "vkEnumeratePhysicalDeviceGroupsKHR") == 0) return (PFN_vkVoidFunction)sm_EnumeratePhysicalDeviceGroups;
    if (strcmp(name, "vkGetPhysicalDeviceExternalBufferPropertiesKHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceExternalBufferProperties;
    if (strcmp(name, "vkGetPhysicalDeviceExternalFencePropertiesKHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceExternalFenceProperties;
    if (strcmp(name, "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceExternalSemaphoreProperties;
    if (strcmp(name, "vkGetPhysicalDeviceToolPropertiesEXT") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceToolProperties;
    if (strcmp(name, "vkGetBufferMemoryRequirements2KHR") == 0) return (PFN_vkVoidFunction)sm_GetBufferMemoryRequirements2;
    if (strcmp(name, "vkGetImageMemoryRequirements2KHR") == 0) return (PFN_vkVoidFunction)sm_GetImageMemoryRequirements2;
    if (strcmp(name, "vkBindBufferMemory2KHR") == 0) return (PFN_vkVoidFunction)sm_BindBufferMemory2;
    if (strcmp(name, "vkBindImageMemory2KHR") == 0) return (PFN_vkVoidFunction)sm_BindImageMemory2;
    if (strcmp(name, "vkCreateRenderPass2KHR") == 0) return (PFN_vkVoidFunction)sm_CreateRenderPass2;
    if (strcmp(name, "vkCmdBeginRenderPass2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdBeginRenderPass2;
    if (strcmp(name, "vkCmdEndRenderPass2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdEndRenderPass2;
    if (strcmp(name, "vkCmdNextSubpass2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdNextSubpass2;
    if (strcmp(name, "vkCmdBeginRenderingKHR") == 0) return (PFN_vkVoidFunction)sm_CmdBeginRendering;
    if (strcmp(name, "vkCmdEndRenderingKHR") == 0) return (PFN_vkVoidFunction)sm_CmdEndRendering;
    if (strcmp(name, "vkCmdPipelineBarrier2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdPipelineBarrier2;
    if (strcmp(name, "vkQueueSubmit2KHR") == 0) return (PFN_vkVoidFunction)sm_QueueSubmit2;
    if (strcmp(name, "vkCmdSetCullModeEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetCullMode;
    if (strcmp(name, "vkCmdSetFrontFaceEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetFrontFace;
    if (strcmp(name, "vkCmdSetPrimitiveTopologyEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetPrimitiveTopology;
    if (strcmp(name, "vkCmdSetViewportWithCountEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetViewportWithCount;
    if (strcmp(name, "vkCmdSetScissorWithCountEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetScissorWithCount;
    if (strcmp(name, "vkCmdBindVertexBuffers2EXT") == 0) return (PFN_vkVoidFunction)sm_CmdBindVertexBuffers2;
    if (strcmp(name, "vkCmdSetDepthTestEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthTestEnable;
    if (strcmp(name, "vkCmdSetDepthWriteEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthWriteEnable;
    if (strcmp(name, "vkCmdSetDepthCompareOpEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthCompareOp;
    if (strcmp(name, "vkCmdSetDepthBoundsTestEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthBoundsTestEnable;
    if (strcmp(name, "vkCmdSetStencilTestEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetStencilTestEnable;
    if (strcmp(name, "vkCmdSetStencilOpEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetStencilOp;
    if (strcmp(name, "vkCmdSetRasterizerDiscardEnable") == 0 || strcmp(name, "vkCmdSetRasterizerDiscardEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetRasterizerDiscardEnable;
    if (strcmp(name, "vkCmdSetDepthBiasEnable") == 0 || strcmp(name, "vkCmdSetDepthBiasEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthBiasEnable;
    if (strcmp(name, "vkCmdSetPrimitiveRestartEnable") == 0 || strcmp(name, "vkCmdSetPrimitiveRestartEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetPrimitiveRestartEnable;
    if (strcmp(name, "vkCmdSetLineStippleEXT") == 0 || strcmp(name, "vkCmdSetLineStippleKHR") == 0) return (PFN_vkVoidFunction)sm_CmdSetLineStippleEXT;
    if (strcmp(name, "vkCmdSetDepthBias2EXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDepthBias2EXT;
    if (strcmp(name, "vkCmdSetColorWriteEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetColorWriteEnableEXT;
    if (strcmp(name, "vkCmdDrawMultiEXT") == 0) return (PFN_vkVoidFunction)sm_CmdDrawMultiEXT;
    if (strcmp(name, "vkCmdDrawMultiIndexedEXT") == 0) return (PFN_vkVoidFunction)sm_CmdDrawMultiIndexedEXT;
    if (strcmp(name, "vkCmdSetDiscardRectangleEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDiscardRectangleEXT;
    if (strcmp(name, "vkCmdSetDiscardRectangleEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDiscardRectangleEnableEXT;
    if (strcmp(name, "vkCmdSetDiscardRectangleModeEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDiscardRectangleModeEXT;
    if (strcmp(name, "vkCmdSetVertexInputEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetVertexInputEXT;
    if (strcmp(name, "vkGetPhysicalDeviceMultisamplePropertiesEXT") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceMultisamplePropertiesEXT;
    if (strcmp(name, "vkCmdSetSampleLocationsEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetSampleLocationsEXT;
    if (strcmp(name, "vkCmdSetSampleLocationsEnableEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetSampleLocationsEnableEXT;
    if (strcmp(name, "vkGetPhysicalDeviceFragmentShadingRatesKHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceFragmentShadingRatesKHR;
    if (strcmp(name, "vkCmdSetFragmentShadingRateKHR") == 0) return (PFN_vkVoidFunction)sm_CmdSetFragmentShadingRateKHR;
    if (strcmp(name, "vkCmdSetRenderingAttachmentLocationsKHR") == 0 || strcmp(name, "vkCmdSetRenderingAttachmentLocations") == 0) return (PFN_vkVoidFunction)sm_CmdSetRenderingAttachmentLocationsKHR;
    if (strcmp(name, "vkCmdSetRenderingInputAttachmentIndicesKHR") == 0 || strcmp(name, "vkCmdSetRenderingInputAttachmentIndices") == 0) return (PFN_vkVoidFunction)sm_CmdSetRenderingInputAttachmentIndicesKHR;
    if (strcmp(name, "vkCmdBeginTransformFeedbackEXT") == 0) return (PFN_vkVoidFunction)sm_CmdBeginTransformFeedbackEXT;
    if (strcmp(name, "vkCmdEndTransformFeedbackEXT") == 0) return (PFN_vkVoidFunction)sm_CmdEndTransformFeedbackEXT;
    if (strcmp(name, "vkCmdBindTransformFeedbackBuffersEXT") == 0) return (PFN_vkVoidFunction)sm_CmdBindTransformFeedbackBuffersEXT;
    if (strcmp(name, "vkCmdDrawIndirectByteCountEXT") == 0) return (PFN_vkVoidFunction)sm_CmdDrawIndirectByteCountEXT;
    if (strcmp(name, "vkGetSemaphoreCounterValueKHR") == 0) return (PFN_vkVoidFunction)sm_GetSemaphoreCounterValue;
    if (strcmp(name, "vkWaitSemaphoresKHR") == 0) return (PFN_vkVoidFunction)sm_WaitSemaphores;
    if (strcmp(name, "vkSignalSemaphoreKHR") == 0) return (PFN_vkVoidFunction)sm_SignalSemaphore;
    if (strcmp(name, "vkGetBufferDeviceAddressKHR") == 0) return (PFN_vkVoidFunction)sm_GetBufferDeviceAddress;
    if (strcmp(name, "vkResetQueryPoolEXT") == 0) return (PFN_vkVoidFunction)sm_ResetQueryPool;
    if (strcmp(name, "vkCreateDescriptorUpdateTemplateKHR") == 0) return (PFN_vkVoidFunction)sm_CreateDescriptorUpdateTemplate;
    if (strcmp(name, "vkDestroyDescriptorUpdateTemplateKHR") == 0) return (PFN_vkVoidFunction)sm_DestroyDescriptorUpdateTemplate;
    if (strcmp(name, "vkUpdateDescriptorSetWithTemplateKHR") == 0) return (PFN_vkVoidFunction)sm_UpdateDescriptorSetWithTemplate;
    if (strcmp(name, "vkCmdCopyBuffer2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdCopyBuffer2;
    if (strcmp(name, "vkCmdCopyImage2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdCopyImage2;
    if (strcmp(name, "vkCmdCopyBufferToImage2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdCopyBufferToImage2;
    if (strcmp(name, "vkCmdCopyImageToBuffer2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdCopyImageToBuffer2;
    if (strcmp(name, "vkCmdBlitImage2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdBlitImage2;
    if (strcmp(name, "vkCmdResolveImage2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdResolveImage2;
    if (strcmp(name, "vkCmdWriteTimestamp2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdWriteTimestamp2;
    if (strcmp(name, "vkCmdDrawIndirectCountKHR") == 0) return (PFN_vkVoidFunction)sm_CmdDrawIndirectCount;
    if (strcmp(name, "vkCmdDrawIndexedIndirectCountKHR") == 0) return (PFN_vkVoidFunction)sm_CmdDrawIndexedIndirectCount;
    if (strcmp(name, "vkGetDeviceBufferMemoryRequirementsKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceBufferMemoryRequirements;
    if (strcmp(name, "vkGetDeviceImageMemoryRequirementsKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceImageMemoryRequirements;
    if (strcmp(name, "vkCmdSetEvent2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdSetEvent2;
    if (strcmp(name, "vkCmdResetEvent2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdResetEvent2;
    if (strcmp(name, "vkCmdWaitEvents2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdWaitEvents2;
    if (strcmp(name, "vkGetImageSparseMemoryRequirements2KHR") == 0) return (PFN_vkVoidFunction)sm_GetImageSparseMemoryRequirements2;
    if (strcmp(name, "vkCmdBindIndexBuffer2KHR") == 0 || strcmp(name, "vkCmdBindIndexBuffer2") == 0) return (PFN_vkVoidFunction)sm_CmdBindIndexBuffer2KHR;
    if (strcmp(name, "vkCmdBindDescriptorSets2KHR") == 0 || strcmp(name, "vkCmdBindDescriptorSets2") == 0) return (PFN_vkVoidFunction)sm_CmdBindDescriptorSets2KHR;
    if (strcmp(name, "vkCmdPushConstants2KHR") == 0 || strcmp(name, "vkCmdPushConstants2") == 0) return (PFN_vkVoidFunction)sm_CmdPushConstants2KHR;
    if (strcmp(name, "vkGetRenderingAreaGranularityKHR") == 0 || strcmp(name, "vkGetRenderingAreaGranularity") == 0) return (PFN_vkVoidFunction)sm_GetRenderingAreaGranularityKHR;
    if (strcmp(name, "vkGetImageSubresourceLayout2KHR") == 0 || strcmp(name, "vkGetImageSubresourceLayout2EXT") == 0 || strcmp(name, "vkGetImageSubresourceLayout2") == 0) return (PFN_vkVoidFunction)sm_GetImageSubresourceLayout2KHR;
    if (strcmp(name, "vkGetDeviceImageSubresourceLayoutKHR") == 0 || strcmp(name, "vkGetDeviceImageSubresourceLayout") == 0) return (PFN_vkVoidFunction)sm_GetDeviceImageSubresourceLayoutKHR;
    if (strcmp(name, "vkGetDescriptorSetLayoutSupportKHR") == 0) return (PFN_vkVoidFunction)sm_GetDescriptorSetLayoutSupport;
    if (strcmp(name, "vkTrimCommandPoolKHR") == 0) return (PFN_vkVoidFunction)sm_TrimCommandPool;
    if (strcmp(name, "vkGetDeviceGroupPeerMemoryFeaturesKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceGroupPeerMemoryFeatures;
    if (strcmp(name, "vkCmdSetDeviceMaskKHR") == 0) return (PFN_vkVoidFunction)sm_CmdSetDeviceMask;
    if (strcmp(name, "vkCmdDispatchBaseKHR") == 0) return (PFN_vkVoidFunction)sm_CmdDispatchBase;
    if (strcmp(name, "vkGetBufferOpaqueCaptureAddressKHR") == 0) return (PFN_vkVoidFunction)sm_GetBufferOpaqueCaptureAddress;
    if (strcmp(name, "vkGetDeviceMemoryOpaqueCaptureAddressKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceMemoryOpaqueCaptureAddress;
    if (strcmp(name, "vkGetDeviceImageSparseMemoryRequirementsKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceImageSparseMemoryRequirements;
    if (strcmp(name, "vkCreatePrivateDataSlotEXT") == 0) return (PFN_vkVoidFunction)sm_CreatePrivateDataSlot;
    if (strcmp(name, "vkDestroyPrivateDataSlotEXT") == 0) return (PFN_vkVoidFunction)sm_DestroyPrivateDataSlot;
    if (strcmp(name, "vkSetPrivateDataEXT") == 0) return (PFN_vkVoidFunction)sm_SetPrivateData;
    if (strcmp(name, "vkGetPrivateDataEXT") == 0) return (PFN_vkVoidFunction)sm_GetPrivateData;
    if (strcmp(name, "vkCmdPushDescriptorSet") == 0) return (PFN_vkVoidFunction)sm_CmdPushDescriptorSetKHR;
    if (strcmp(name, "vkCmdPushDescriptorSetWithTemplate") == 0) return (PFN_vkVoidFunction)sm_CmdPushDescriptorSetWithTemplateKHR;
    if (strcmp(name, "vkCmdPushDescriptorSet2") == 0) return (PFN_vkVoidFunction)sm_CmdPushDescriptorSet2KHR;
    if (strcmp(name, "vkCmdPushDescriptorSetWithTemplate2") == 0) return (PFN_vkVoidFunction)sm_CmdPushDescriptorSetWithTemplate2KHR;
    // SMRast-RT: Pure-Compute Software Ray Tracing entrypoints
    if (strcmp(name, "vkCreateDeferredOperationKHR") == 0) return (PFN_vkVoidFunction)sm_CreateDeferredOperationKHR;
    if (strcmp(name, "vkDestroyDeferredOperationKHR") == 0) return (PFN_vkVoidFunction)sm_DestroyDeferredOperationKHR;
    if (strcmp(name, "vkGetDeferredOperationMaxConcurrencyKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeferredOperationMaxConcurrencyKHR;
    if (strcmp(name, "vkGetDeferredOperationResultKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeferredOperationResultKHR;
    if (strcmp(name, "vkDeferredOperationJoinKHR") == 0) return (PFN_vkVoidFunction)sm_DeferredOperationJoinKHR;
    if (strcmp(name, "vkGetAccelerationStructureBuildSizesKHR") == 0) return (PFN_vkVoidFunction)sm_GetAccelerationStructureBuildSizesKHR;
    if (strcmp(name, "vkCreateAccelerationStructureKHR") == 0) return (PFN_vkVoidFunction)sm_CreateAccelerationStructureKHR;
    if (strcmp(name, "vkDestroyAccelerationStructureKHR") == 0) return (PFN_vkVoidFunction)sm_DestroyAccelerationStructureKHR;
    if (strcmp(name, "vkGetAccelerationStructureDeviceAddressKHR") == 0) return (PFN_vkVoidFunction)sm_GetAccelerationStructureDeviceAddressKHR;
    if (strcmp(name, "vkCmdBuildAccelerationStructuresKHR") == 0) return (PFN_vkVoidFunction)sm_CmdBuildAccelerationStructuresKHR;
    if (strcmp(name, "vkCmdBuildAccelerationStructuresIndirectKHR") == 0) return (PFN_vkVoidFunction)sm_CmdBuildAccelerationStructuresIndirectKHR;
    if (strcmp(name, "vkCmdCopyAccelerationStructureKHR") == 0) return (PFN_vkVoidFunction)sm_CmdCopyAccelerationStructureKHR;
    if (strcmp(name, "vkCmdWriteAccelerationStructuresPropertiesKHR") == 0) return (PFN_vkVoidFunction)sm_CmdWriteAccelerationStructuresPropertiesKHR;
    if (strcmp(name, "vkGetDeviceAccelerationStructureCompatibilityKHR") == 0) return (PFN_vkVoidFunction)sm_GetDeviceAccelerationStructureCompatibilityKHR;
    if (strcmp(name, "vkCreateRayTracingPipelinesKHR") == 0) return (PFN_vkVoidFunction)sm_CreateRayTracingPipelinesKHR;
    if (strcmp(name, "vkGetRayTracingShaderGroupHandlesKHR") == 0) return (PFN_vkVoidFunction)sm_GetRayTracingShaderGroupHandlesKHR;
    if (strcmp(name, "vkGetRayTracingCaptureReplayShaderGroupHandlesKHR") == 0) return (PFN_vkVoidFunction)sm_GetRayTracingShaderGroupHandlesKHR;
    if (strcmp(name, "vkGetRayTracingShaderGroupStackSizeKHR") == 0) return (PFN_vkVoidFunction)sm_GetRayTracingShaderGroupStackSizeKHR;
    if (strcmp(name, "vkCmdSetRayTracingPipelineStackSizeKHR") == 0) return (PFN_vkVoidFunction)sm_CmdSetRayTracingPipelineStackSizeKHR;
    if (strcmp(name, "vkCmdTraceRaysKHR") == 0) return (PFN_vkVoidFunction)sm_CmdTraceRaysKHR;
    if (strcmp(name, "vkCmdTraceRaysIndirectKHR") == 0) return (PFN_vkVoidFunction)sm_CmdTraceRaysIndirectKHR;
    if (strcmp(name, "vkCmdTraceRaysIndirect2KHR") == 0) return (PFN_vkVoidFunction)sm_CmdTraceRaysIndirect2KHR;
    if (strcmp(name, "vkCmdDrawMeshTasksEXT") == 0) return (PFN_vkVoidFunction)sm_CmdDrawMeshTasksEXT;
    if (strcmp(name, "vkCmdDrawMeshTasksIndirectEXT") == 0) return (PFN_vkVoidFunction)sm_CmdDrawMeshTasksIndirectEXT;
    if (strcmp(name, "vkCmdDrawMeshTasksIndirectCountEXT") == 0) return (PFN_vkVoidFunction)sm_CmdDrawMeshTasksIndirectCountEXT;
    if (strcmp(name, "vkCreateMicromapEXT") == 0) return (PFN_vkVoidFunction)sm_CreateMicromapEXT;
    if (strcmp(name, "vkDestroyMicromapEXT") == 0) return (PFN_vkVoidFunction)sm_DestroyMicromapEXT;
    if (strcmp(name, "vkCmdBuildMicromapsEXT") == 0) return (PFN_vkVoidFunction)sm_CmdBuildMicromapsEXT;
    if (strcmp(name, "vkBuildMicromapsEXT") == 0) return (PFN_vkVoidFunction)sm_BuildMicromapsEXT;
    if (strcmp(name, "vkCopyMicromapEXT") == 0) return (PFN_vkVoidFunction)sm_CopyMicromapEXT;
    if (strcmp(name, "vkCopyMicromapToMemoryEXT") == 0) return (PFN_vkVoidFunction)sm_CopyMicromapToMemoryEXT;
    if (strcmp(name, "vkCopyMemoryToMicromapEXT") == 0) return (PFN_vkVoidFunction)sm_CopyMemoryToMicromapEXT;
    if (strcmp(name, "vkWriteMicromapsPropertiesEXT") == 0) return (PFN_vkVoidFunction)sm_WriteMicromapsPropertiesEXT;
    if (strcmp(name, "vkCmdCopyMicromapEXT") == 0) return (PFN_vkVoidFunction)sm_CmdCopyMicromapEXT;
    if (strcmp(name, "vkCmdCopyMicromapToMemoryEXT") == 0) return (PFN_vkVoidFunction)sm_CmdCopyMicromapToMemoryEXT;
    if (strcmp(name, "vkCmdCopyMemoryToMicromapEXT") == 0) return (PFN_vkVoidFunction)sm_CmdCopyMemoryToMicromapEXT;
    if (strcmp(name, "vkCmdWriteMicromapsPropertiesEXT") == 0) return (PFN_vkVoidFunction)sm_CmdWriteMicromapsPropertiesEXT;
    if (strcmp(name, "vkGetDeviceMicromapCompatibilityEXT") == 0) return (PFN_vkVoidFunction)sm_GetDeviceMicromapCompatibilityEXT;
    if (strcmp(name, "vkGetMicromapBuildSizesEXT") == 0) return (PFN_vkVoidFunction)sm_GetMicromapBuildSizesEXT;
#ifdef VK_EXT_descriptor_buffer
    if (strcmp(name, "vkGetDescriptorSetLayoutSizeEXT") == 0) return (PFN_vkVoidFunction)sm_GetDescriptorSetLayoutSizeEXT;
    if (strcmp(name, "vkGetDescriptorSetLayoutBindingOffsetEXT") == 0) return (PFN_vkVoidFunction)sm_GetDescriptorSetLayoutBindingOffsetEXT;
    if (strcmp(name, "vkGetDescriptorEXT") == 0) return (PFN_vkVoidFunction)sm_GetDescriptorEXT;
    if (strcmp(name, "vkCmdBindDescriptorBuffersEXT") == 0) return (PFN_vkVoidFunction)sm_CmdBindDescriptorBuffersEXT;
    if (strcmp(name, "vkCmdSetDescriptorBufferOffsetsEXT") == 0) return (PFN_vkVoidFunction)sm_CmdSetDescriptorBufferOffsetsEXT;
    if (strcmp(name, "vkCmdBindDescriptorBufferEmbeddedSamplersEXT") == 0) return (PFN_vkVoidFunction)sm_CmdBindDescriptorBufferEmbeddedSamplersEXT;
    if (strcmp(name, "vkGetBufferOpaqueCaptureDescriptorDataEXT") == 0) return (PFN_vkVoidFunction)sm_GetBufferOpaqueCaptureDescriptorDataEXT;
    if (strcmp(name, "vkGetImageOpaqueCaptureDescriptorDataEXT") == 0) return (PFN_vkVoidFunction)sm_GetImageOpaqueCaptureDescriptorDataEXT;
    if (strcmp(name, "vkGetImageViewOpaqueCaptureDescriptorDataEXT") == 0) return (PFN_vkVoidFunction)sm_GetImageViewOpaqueCaptureDescriptorDataEXT;
    if (strcmp(name, "vkGetSamplerOpaqueCaptureDescriptorDataEXT") == 0) return (PFN_vkVoidFunction)sm_GetSamplerOpaqueCaptureDescriptorDataEXT;
#endif
    if (strcmp(name, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    if (strcmp(name, "vkGetPhysicalDeviceCooperativeMatrixPropertiesNV") == 0) return (PFN_vkVoidFunction)sm_GetPhysicalDeviceCooperativeMatrixPropertiesNV;
    if (sm_config().log_missing) fprintf(stderr, "[SmRast] MISSING FN: %s\n", name);
    return nullptr;
}

static bool sm_is_global_cmd(const char* name) {
    return strcmp(name, "vkCreateInstance") == 0 ||
           strcmp(name, "vkEnumerateInstanceExtensionProperties") == 0 ||
           strcmp(name, "vkEnumerateInstanceLayerProperties") == 0 ||
           strcmp(name, "vkEnumerateInstanceVersion") == 0 ||
           strcmp(name, "vkGetInstanceProcAddr") == 0;
}

static bool sm_is_physdev_cmd(const char* name) {
    return strncmp(name, "vkGetPhysicalDevice", 19) == 0 ||
           strcmp(name, "vkEnumerateDeviceExtensionProperties") == 0 ||
           strcmp(name, "vkEnumerateDeviceLayerProperties") == 0 ||
           strcmp(name, "vkCreateDevice") == 0;
}

static bool sm_is_non_device_cmd(const char* name) {
    if (sm_is_global_cmd(name) || sm_is_physdev_cmd(name)) return true;
    if (strcmp(name, "vkDestroyInstance") == 0 ||
        strncmp(name, "vkEnumeratePhysicalDevice", 25) == 0 ||
        strcmp(name, "vkDestroySurfaceKHR") == 0 ||
        strcmp(name, "vkCreateDebugUtilsMessengerEXT") == 0 ||
        strcmp(name, "vkDestroyDebugUtilsMessengerEXT") == 0 ||
        strcmp(name, "vkSubmitDebugUtilsMessageEXT") == 0 ||
        strcmp(name, "vkCreateDebugReportCallbackEXT") == 0 ||
        strcmp(name, "vkDestroyDebugReportCallbackEXT") == 0 ||
        strcmp(name, "vkDebugReportMessageEXT") == 0) return true;
    if (strncmp(name, "vkCreate", 8) == 0 && strstr(name, "Surface") != nullptr) return true;
    return false;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL sm_GetDeviceProcAddr(VkDevice device, const char* name) {
    if (!device || !name || sm_is_non_device_cmd(name)) return nullptr;
    if (strcmp(name, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)sm_GetDeviceProcAddr;
    return sm_lookup_fn(name);
}

SM_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance inst, const char* name) {
    if (!name) return nullptr;
    if (inst == VK_NULL_HANDLE && !sm_is_global_cmd(name)) return nullptr;
    if (strcmp(name, "vkGetInstanceProcAddr") == 0) return (PFN_vkVoidFunction)vk_icdGetInstanceProcAddr;
    if (strcmp(name, "vkGetDeviceProcAddr") == 0)   return (PFN_vkVoidFunction)sm_GetDeviceProcAddr;
    return sm_lookup_fn(name);
}

SM_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetPhysicalDeviceProcAddr(VkInstance inst, const char* name) {
    if (!inst || !name || !sm_is_physdev_cmd(name)) return nullptr;
    return sm_lookup_fn(name);
}

SM_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t* pVersion) {
    if (*pVersion > 5) *pVersion = 5;
    return VK_SUCCESS;
}
