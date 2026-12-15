// smrast_icd.cpp — Core SMRast-VK ICD: Instance, PhysicalDevice, Device, Queue, Sync, Memory, Image, WSI & Dispatch
#include "smrast_icd_internal.h"
#include "smrast/backend_cb_filter.h"
#include "smrast/replay/alloc_policy.h"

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
    fflush(stderr);
}


static void sm_rings_apply_watermark(SmDevice* dev, const smrast::icd::RingWatermark& wm) {
    dev->rast.draw_ring.retire_up_to(wm.draw);
    dev->rast.batch_meta_ring.retire_up_to(wm.batch_meta);
    dev->rast.mega_meta_ring.retire_up_to(wm.mega_meta);
    dev->rast.xfb_meta_ring.retire_up_to(wm.xfb_meta);
}

static smrast::icd::RingWatermark sm_rings_snapshot(const SmDevice* dev) {
    smrast::icd::RingWatermark wm{};
    wm.draw = dev->rast.draw_ring.current_head();
    wm.batch_meta = dev->rast.batch_meta_ring.current_head();
    wm.mega_meta = dev->rast.mega_meta_ring.current_head();
    wm.xfb_meta = dev->rast.xfb_meta_ring.current_head();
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
    dev->rast.ring_retire.clear();
}

bool sm_rings_any_overflow(const SmDevice* dev) {
    if (!dev) return false;
    return dev->rast.draw_ring.has_overflowed() ||
           dev->rast.batch_meta_ring.has_overflowed() ||
           dev->rast.mega_meta_ring.has_overflowed() ||
           dev->rast.xfb_meta_ring.has_overflowed();
}

void sm_rings_print_summary(const SmDevice* dev) {
    if (!dev) return;
    const smrast::icd::MonotonicRing* rs[4] = {
        &dev->rast.draw_ring, &dev->rast.batch_meta_ring,
        &dev->rast.mega_meta_ring, &dev->rast.xfb_meta_ring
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
// Instance & PhysicalDevice API
// =============================================================================
static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceExtensionProperties(
        const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProps) {
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    static const VkExtensionProperties exts[] = {
        { VK_KHR_SURFACE_EXTENSION_NAME, 25 },
        { VK_KHR_XCB_SURFACE_EXTENSION_NAME, 6 },
        { VK_KHR_XLIB_SURFACE_EXTENSION_NAME, 6 },
        { VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, 2 },
        { VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_FENCE_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_DEVICE_GROUP_CREATION_EXTENSION_NAME, 1 },
        { VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME, 4 },
        { VK_EXT_DEBUG_UTILS_EXTENSION_NAME, 2 },
    };
    const uint32_t n = sizeof(exts) / sizeof(exts[0]);
    if (!pProps) { *pCount = n; return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, n);
    memcpy(pProps, exts, copy * sizeof(VkExtensionProperties));
    *pCount = copy;
    return (copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceVersion(uint32_t* pApiVersion) {
    *pApiVersion = VK_API_VERSION_1_3;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateInstance(
        const VkInstanceCreateInfo* pCreateInfo, const VkAllocationCallbacks*, VkInstance* pInstance) {
    if (sm_config().xray) {
        g_sm_xray_env = true;
        g_sm_xray_quiet = (sm_config().xray_quiet);
    }
    if (sm_config().prof) {
        g_sm_prof_en = true;
    }
    if (sm_config().diag) {
        g_sm_diag_en = true;
        g_sm_prof_en = true;
    }
    sm_tap_init_env();
    sm_calllog_init_env();
    const char* backend_path = sm_config().backend_icd.empty() ? nullptr : sm_config().backend_icd.c_str();
    void* dl = nullptr;
    if (backend_path && backend_path[0]) {
        dl = dlopen(backend_path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    } else {
        static const char* kCandidates[] = {
            "libGLX_nvidia.so.0",
            "/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0",
            "/usr/lib64/libGLX_nvidia.so.0",
            "libvulkan_radeon.so",
            "/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so",
        };
        for (const char* cand : kCandidates) {
            dl = dlopen(cand, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
            if (dl) { backend_path = cand; break; }
        }
    }
    if (!dl) {
        fprintf(stderr, "[SmRast] ERROR: failed to load backend Vulkan ICD (set SMRAST_BACKEND_ICD=/path/to/backend_icd.so): %s\n", dlerror());
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto gipa = (PFN_vkGetInstanceProcAddr)dlsym(dl, "vk_icdGetInstanceProcAddr");
    if (!gipa) gipa = (PFN_vkGetInstanceProcAddr)dlsym(dl, "vkGetInstanceProcAddr");
    if (!gipa) return VK_ERROR_INITIALIZATION_FAILED;

    auto create_inst = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!create_inst) return VK_ERROR_INITIALIZATION_FAILED;

    // Create headless compute-only backend instance (strip WSI surface extensions so backend never touches X11!)
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "SmRastBackend", 1, "SmRast", 1, VK_API_VERSION_1_3};
    if (pCreateInfo && pCreateInfo->pApplicationInfo) {
        ai = *pCreateInfo->pApplicationInfo;
        if (ai.apiVersion < VK_API_VERSION_1_3) ai.apiVersion = VK_API_VERSION_1_3;
    }
    VkInstanceCreateInfo bci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VkInstance real_inst = VK_NULL_HANDLE;
    VkResult r = create_inst(&bci, nullptr, &real_inst);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[SmRast] ERROR: backend vkCreateInstance failed: %d\n", r);
        return r;
    }

    auto* inst = new SmInstance();
    set_loader_magic_value(inst);
    inst->backend_dl = dl;
    inst->real_inst = real_inst;
    inst->fn.gipa = gipa;
#define LOAD_I(name) inst->fn.name = (PFN_vk##name)gipa(real_inst, "vk" #name)
    LOAD_I(DestroyInstance);
    LOAD_I(EnumeratePhysicalDevices);
    LOAD_I(GetPhysicalDeviceProperties);
    LOAD_I(GetPhysicalDeviceProperties2);
    LOAD_I(GetPhysicalDeviceFeatures);
    LOAD_I(GetPhysicalDeviceFeatures2);
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties2);
    LOAD_I(GetPhysicalDeviceMemoryProperties);
    LOAD_I(GetPhysicalDeviceMemoryProperties2);
    LOAD_I(GetPhysicalDeviceFormatProperties);
    LOAD_I(GetPhysicalDeviceFormatProperties2);
    LOAD_I(GetPhysicalDeviceImageFormatProperties);
    LOAD_I(EnumerateDeviceExtensionProperties);
    LOAD_I(CreateDevice);
    LOAD_I(GetDeviceProcAddr);
    LOAD_I(GetPhysicalDeviceCooperativeMatrixPropertiesKHR);
    LOAD_I(GetPhysicalDeviceCooperativeMatrixPropertiesNV);
#undef LOAD_I

    uint32_t nd = 0;
    inst->fn.EnumeratePhysicalDevices(real_inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> rpds(nd);
    inst->fn.EnumeratePhysicalDevices(real_inst, &nd, rpds.data());
    if (sm_config().gpu_index >= 0) {
        uint32_t want = (uint32_t)sm_config().gpu_index;
        if (want < rpds.size()) rpds = {rpds[want]};
    }
    for (VkPhysicalDevice rpd : rpds) {
        auto* spd = new SmPhysicalDevice();
        set_loader_magic_value(spd);
        spd->inst = inst;
        spd->real_pd = rpd;
        inst->fn.GetPhysicalDeviceProperties(rpd, &spd->props);
        inst->fn.GetPhysicalDeviceMemoryProperties(rpd, &spd->mem_props);

        // Dynamic GPU capability probing & cross-vendor Backend Profile (removes H20 hardcoding!)
        spd->caps = sm_probe_device_capabilities(inst, rpd, spd->props);
        spd->profile = sm_build_backend_profile(spd->caps);
        spd->backend_compute_qf = spd->caps.compute_qf;
        spd->backend_compute_qcount = spd->caps.compute_qcount;
        spd->backend_has_sparse = spd->caps.has_sparse_binding;

        // Disable DEVICE_LOCAL|HOST_VISIBLE (BAR1/HVV) CPU mapping only on Hopper datacenter GPUs where BAR1 page-faults!
        if (spd->profile.disable_bar1_hvv && !sm_config().allow_bar1_hvv) {
            for (uint32_t mt = 0; mt < spd->mem_props.memoryTypeCount; ++mt) {
                VkMemoryPropertyFlags& pf = spd->mem_props.memoryTypes[mt].propertyFlags;
                if ((pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                    pf = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                }
            }
        }

        // When Nsight Systems traces Vulkan GPU workloads, NSYS_VK_vkCreateDevice treats vendorID 0x10DE
        // as a native libnvidia-eglcore VkDevice and hands our SmDevice* to NvEglDevtoolsQuery (SIGSEGV).
        // Nsight Systems 2025.6+ preloads libToolsInjectionProxy64.so and dlopens the Vulkan layer with
        // RTLD_LOCAL, so dlsym(RTLD_DEFAULT, ...) returns nullptr; also check the injection env variables.
        auto nsys_vk_active = []() -> bool {
            if (dlsym(RTLD_DEFAULT, "NSYS_VK_vkCreateDevice") != nullptr) return true;
            if (const char* layers = std::getenv("VK_INSTANCE_LAYERS")) {
                if (std::strstr(layers, "VK_LAYER_NV_nsight-sys") != nullptr) return true;
            }
            if (const char* proxy = std::getenv("QUADD_INJECTION_PROXY")) {
                if (std::strstr(proxy, "Vulkan") != nullptr) return true;
            }
            return false;
        };
        if (spd->props.vendorID == 0x10DEu && nsys_vk_active()) {
            spd->props.vendorID = 0x10006u;
        }
        char new_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
        snprintf(new_name, sizeof(new_name), "%.200s (SmRast-VK Compute Rasterizer)", spd->props.deviceName);
        strncpy(spd->props.deviceName, new_name, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1);
        spd->props.deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1] = 0;
        fprintf(stderr, "[SmRast] Initialized on %s (backend %s compute qf=%u queues=%u sparse=%d path=%s)\n",
                spd->props.deviceName,
                spd->caps.compute_qf_is_dedicated ? "pure" : "shared",
                spd->backend_compute_qf,
                std::min(spd->backend_compute_qcount, 8u),
                spd->backend_has_sparse ? 1 : 0,
                sm_raster_path_mode_name(sm_get_raster_path_mode()));
        sm_log_device_capabilities(spd->caps, spd->profile, sm_config().debug_caps);
        inst->phys_devs.push_back(spd);
    }

    *pInstance = reinterpret_cast<VkInstance>(inst);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL sm_DestroyInstance(VkInstance instance, const VkAllocationCallbacks*) {
    auto* inst = reinterpret_cast<SmInstance*>(instance);
    if (!inst) return;
    for (auto* pd : inst->phys_devs) delete pd;
    if (inst->fn.DestroyInstance && inst->real_inst) inst->fn.DestroyInstance(inst->real_inst, nullptr);
    delete inst;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumeratePhysicalDevices(
        VkInstance instance, uint32_t* pCount, VkPhysicalDevice* pDevices) {
    auto* inst = reinterpret_cast<SmInstance*>(instance);
    uint32_t n = (uint32_t)inst->phys_devs.size();
    if (!pDevices) { *pCount = n; return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, n);
    for (uint32_t i = 0; i < copy; ++i) pDevices[i] = reinterpret_cast<VkPhysicalDevice>(inst->phys_devs[i]);
    *pCount = copy;
    return (copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceProperties(VkPhysicalDevice pd, VkPhysicalDeviceProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    *p = spd->props;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceProperties2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceProperties2(spd->real_pd, p);
    p->properties = spd->props;
    for (auto* next = reinterpret_cast<VkBaseOutStructure*>(p->pNext); next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR) {
            auto* m5 = reinterpret_cast<VkPhysicalDeviceMaintenance5PropertiesKHR*>(next);
            m5->earlyFragmentMultisampleCoverageAfterSampleCounting = VK_FALSE;
            m5->earlyFragmentSampleMaskTestBeforeSampleCounting = VK_FALSE;
            m5->depthStencilSwizzleOneSupport = VK_TRUE;
            m5->polygonModePointSize = VK_TRUE;
            m5->nonStrictSinglePixelWideLinesUseParallelogram = VK_FALSE;
            m5->nonStrictWideLinesUseParallelogram = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR) {
            auto* m6 = reinterpret_cast<VkPhysicalDeviceMaintenance6PropertiesKHR*>(next);
            m6->blockTexelViewCompatibleMultipleLayers = VK_TRUE;
            m6->maxCombinedImageSamplerDescriptorCount = 1;
            m6->fragmentShadingRateClampCombinerInputs = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR) {
            auto* pdp = reinterpret_cast<VkPhysicalDevicePushDescriptorPropertiesKHR*>(next);
            if (pdp->maxPushDescriptors == 0) pdp->maxPushDescriptors = 32;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT) {
            auto* tfp = reinterpret_cast<VkPhysicalDeviceTransformFeedbackPropertiesEXT*>(next);
            tfp->maxTransformFeedbackStreams = 4;
            tfp->maxTransformFeedbackBuffers = 4;
            tfp->maxTransformFeedbackBufferSize = (1ULL << 30);
            tfp->maxTransformFeedbackStreamDataSize = 512;
            tfp->maxTransformFeedbackBufferDataSize = 512;
            tfp->maxTransformFeedbackBufferDataStride = 512;
            tfp->transformFeedbackQueries = VK_TRUE;
            tfp->transformFeedbackStreamsLinesTriangles = VK_TRUE;
            tfp->transformFeedbackRasterizationStreamSelect = VK_TRUE;
            tfp->transformFeedbackDraw = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_EXT) {
            reinterpret_cast<VkPhysicalDeviceLineRasterizationPropertiesEXT*>(next)->lineSubPixelPrecisionBits = 8u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_PROPERTIES_KHR) {
            reinterpret_cast<VkPhysicalDeviceFragmentShaderBarycentricPropertiesKHR*>(next)->triStripVertexOrderIndependentOfProvokingVertex = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT) {
            reinterpret_cast<VkPhysicalDeviceMultiDrawPropertiesEXT*>(next)->maxMultiDrawCount = 2048u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT) {
            reinterpret_cast<VkPhysicalDeviceDiscardRectanglePropertiesEXT*>(next)->maxDiscardRectangles = 8u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_PROPERTIES_EXT) {
            reinterpret_cast<VkPhysicalDeviceNestedCommandBufferPropertiesEXT*>(next)->maxCommandBufferNestingLevel = 64u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT) {
            auto* crp = reinterpret_cast<VkPhysicalDeviceConservativeRasterizationPropertiesEXT*>(next);
            crp->primitiveOverestimationSize = 0.0f;
            crp->maxExtraPrimitiveOverestimationSize = 0.75f;
            crp->extraPrimitiveOverestimationSizeGranularity = 0.25f;
            crp->primitiveUnderestimation = VK_TRUE;
            crp->conservativePointAndLineRasterization = VK_FALSE;
            crp->degenerateTrianglesRasterized = VK_FALSE;
            crp->degenerateLinesRasterized = VK_FALSE;
            crp->fullyCoveredFragmentShaderInputVariable = VK_TRUE;
            crp->conservativeRasterizationPostDepthCoverage = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT) {
            auto* slp = reinterpret_cast<VkPhysicalDeviceSampleLocationsPropertiesEXT*>(next);
            slp->sampleLocationSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
            slp->maxSampleLocationGridSize = {1u, 1u};
            slp->sampleLocationCoordinateRange[0] = 0.0f;
            slp->sampleLocationCoordinateRange[1] = 0.9375f;
            slp->sampleLocationSubPixelBits = 4u;
            slp->variableSampleLocations = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR) {
            auto* fsrp = reinterpret_cast<VkPhysicalDeviceFragmentShadingRatePropertiesKHR*>(next);
            fsrp->minFragmentShadingRateAttachmentTexelSize = {8u, 8u};
            fsrp->maxFragmentShadingRateAttachmentTexelSize = {32u, 32u};
            fsrp->maxFragmentShadingRateAttachmentTexelSizeAspectRatio = 1u;
            fsrp->primitiveFragmentShadingRateWithMultipleViewports = VK_TRUE;
            fsrp->layeredShadingRateAttachments = VK_FALSE;
            fsrp->fragmentShadingRateNonTrivialCombinerOps = VK_TRUE;
            fsrp->maxFragmentSize = {4u, 4u};
            fsrp->maxFragmentSizeAspectRatio = 4u;
            fsrp->maxFragmentShadingRateCoverageSamples = 16u;
            fsrp->maxFragmentShadingRateRasterizationSamples = VK_SAMPLE_COUNT_4_BIT;
            fsrp->fragmentShadingRateWithShaderDepthStencilWrites = VK_TRUE;
            fsrp->fragmentShadingRateWithSampleMask = VK_TRUE;
            fsrp->fragmentShadingRateWithShaderSampleMask = VK_TRUE;
            fsrp->fragmentShadingRateWithConservativeRasterization = VK_TRUE;
            fsrp->fragmentShadingRateWithFragmentShaderInterlock = VK_TRUE;
            fsrp->fragmentShadingRateWithCustomSampleLocations = VK_TRUE;
            fsrp->fragmentShadingRateStrictMultiplyCombiner = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_PROPERTIES_EXT) {
            auto* bap = reinterpret_cast<VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT*>(next);
            bap->advancedBlendMaxColorAttachments = SM_MAX_MRT;
            bap->advancedBlendIndependentBlend = VK_TRUE;
            bap->advancedBlendNonPremultipliedSrcColor = VK_TRUE;
            bap->advancedBlendNonPremultipliedDstColor = VK_TRUE;
            bap->advancedBlendCorrelatedOverlap = VK_TRUE;
            bap->advancedBlendAllOperations = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR && sm_rt_enabled()) {
            auto* asp = reinterpret_cast<VkPhysicalDeviceAccelerationStructurePropertiesKHR*>(next);
            asp->maxGeometryCount = (1ULL << 24);
            asp->maxInstanceCount = (1ULL << 24);
            asp->maxPrimitiveCount = (1ULL << 29);
            asp->maxPerStageDescriptorAccelerationStructures = 16;
            asp->maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 500000;
            asp->maxDescriptorSetAccelerationStructures = 16;
            asp->maxDescriptorSetUpdateAfterBindAccelerationStructures = 500000;
            asp->minAccelerationStructureScratchOffsetAlignment = 256;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR && sm_rt_enabled()) {
            auto* rtp = reinterpret_cast<VkPhysicalDeviceRayTracingPipelinePropertiesKHR*>(next);
            rtp->shaderGroupHandleSize = 32;
            rtp->maxRayRecursionDepth = 4;
            rtp->maxShaderGroupStride = 4096;
            rtp->shaderGroupBaseAlignment = 64;
            rtp->shaderGroupHandleCaptureReplaySize = 32;
            rtp->maxRayDispatchInvocationCount = (1u << 30);
            rtp->shaderGroupHandleAlignment = 32;
            rtp->maxRayHitAttributeSize = 32;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT) {
            auto* msp = reinterpret_cast<VkPhysicalDeviceMeshShaderPropertiesEXT*>(next);
            msp->maxTaskWorkGroupTotalCount            = 4194304u;
            msp->maxTaskWorkGroupCount[0]              = 65535u;
            msp->maxTaskWorkGroupCount[1]              = 65535u;
            msp->maxTaskWorkGroupCount[2]              = 65535u;
            msp->maxTaskWorkGroupInvocations           = 128u;
            msp->maxTaskWorkGroupSize[0]               = 128u;
            msp->maxTaskWorkGroupSize[1]               = 128u;
            msp->maxTaskWorkGroupSize[2]               = 128u;
            msp->maxTaskPayloadSize                    = 16384u;
            msp->maxTaskSharedMemorySize               = 32768u;
            msp->maxTaskPayloadAndSharedMemorySize     = 32768u;
            msp->maxMeshWorkGroupTotalCount            = 4194304u;
            msp->maxMeshWorkGroupCount[0]              = 65535u;
            msp->maxMeshWorkGroupCount[1]              = 65535u;
            msp->maxMeshWorkGroupCount[2]              = 65535u;
            msp->maxMeshWorkGroupInvocations           = 128u;
            msp->maxMeshWorkGroupSize[0]               = 128u;
            msp->maxMeshWorkGroupSize[1]               = 128u;
            msp->maxMeshWorkGroupSize[2]               = 128u;
            msp->maxMeshSharedMemorySize               = 28672u;
            msp->maxMeshPayloadAndSharedMemorySize     = 28672u;
            msp->maxMeshOutputMemorySize               = 32768u;
            msp->maxMeshPayloadAndOutputMemorySize     = 48128u;
            msp->maxMeshOutputComponents               = 128u;
            msp->maxMeshOutputVertices                 = 256u;
            msp->maxMeshOutputPrimitives               = 256u;
            msp->maxMeshOutputLayers                   = 2048u;
            msp->maxMeshMultiviewViewCount             = 4u;
            msp->meshOutputPerVertexGranularity        = 32u;
            msp->meshOutputPerPrimitiveGranularity     = 32u;
            msp->maxPreferredTaskWorkGroupInvocations  = 32u;
            msp->maxPreferredMeshWorkGroupInvocations  = 32u;
            msp->prefersLocalInvocationVertexOutput    = VK_FALSE;
            msp->prefersLocalInvocationPrimitiveOutput = VK_FALSE;
            msp->prefersCompactVertexOutput            = VK_TRUE;
            msp->prefersCompactPrimitiveOutput         = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_PROPERTIES_EXT && sm_rt_enabled()) {
            auto* omp = reinterpret_cast<VkPhysicalDeviceOpacityMicromapPropertiesEXT*>(next);
            omp->maxOpacity2StateSubdivisionLevel = 12u;
            omp->maxOpacity4StateSubdivisionLevel = 12u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_NV && sm_rt_enabled()) {
            auto* srp = reinterpret_cast<VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV*>(next);
            srp->rayTracingInvocationReorderReorderingHint = VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_NV;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_EXT && sm_rt_enabled()) {
            auto* srp = reinterpret_cast<VkPhysicalDeviceRayTracingInvocationReorderPropertiesEXT*>(next);
            srp->rayTracingInvocationReorderReorderingHint = VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_EXT;
            srp->maxShaderBindingTableRecordIndex = 65535u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES) {
            auto* sgp = reinterpret_cast<VkPhysicalDeviceSubgroupProperties*>(next);
            sgp->supportedOperations |= (VkSubgroupFeatureFlags)(VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR | VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR);
            if (spd->caps.supports_extension(VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME))
                sgp->supportedOperations |= (VkSubgroupFeatureFlags)VK_SUBGROUP_FEATURE_PARTITIONED_BIT_NV;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR) {
            reinterpret_cast<VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR*>(next)->meshAndTaskShaderDerivatives = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR) {
            auto* cmp = reinterpret_cast<VkPhysicalDeviceCooperativeMatrixPropertiesKHR*>(next);
            if (!spd->caps.supports_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
                spd->caps.supports_extension(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
                VkPhysicalDeviceCooperativeMatrixPropertiesNV nv_cmp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_NV};
                VkPhysicalDeviceProperties2 q2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &nv_cmp};
                spd->inst->fn.GetPhysicalDeviceProperties2(spd->real_pd, &q2);
                cmp->cooperativeMatrixSupportedStages = nv_cmp.cooperativeMatrixSupportedStages ? nv_cmp.cooperativeMatrixSupportedStages : (VkShaderStageFlags)VK_SHADER_STAGE_COMPUTE_BIT;
            }
        }
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
        VkPhysicalDevice pd, uint32_t* pPropertyCount, VkCooperativeMatrixPropertiesKHR* pProperties) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    if (spd->caps.supports_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
        spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        return spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(spd->real_pd, pPropertyCount, pProperties);
    }
    if (spd->caps.supports_extension(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
        spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesNV) {
        uint32_t nv_cnt = 0u;
        VkResult r = spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesNV(spd->real_pd, &nv_cnt, nullptr);
        if (r != VK_SUCCESS) return r;
        if (!pProperties) { *pPropertyCount = nv_cnt; return VK_SUCCESS; }
        std::vector<VkCooperativeMatrixPropertiesNV> nv_props(nv_cnt);
        for (auto& e : nv_props) e.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_NV;
        r = spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesNV(spd->real_pd, &nv_cnt, nv_props.data());
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) return r;
        uint32_t copy = std::min(*pPropertyCount, nv_cnt);
        for (uint32_t i = 0; i < copy; ++i) {
            pProperties[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            pProperties[i].MSize = nv_props[i].MSize;
            pProperties[i].NSize = nv_props[i].NSize;
            pProperties[i].KSize = nv_props[i].KSize;
            pProperties[i].AType = nv_props[i].AType;
            pProperties[i].BType = nv_props[i].BType;
            pProperties[i].CType = nv_props[i].CType;
            pProperties[i].ResultType = nv_props[i].DType;
            pProperties[i].saturatingAccumulation = VK_FALSE;
            pProperties[i].scope = nv_props[i].scope;
        }
        *pPropertyCount = copy;
        return (copy < nv_cnt) ? VK_INCOMPLETE : VK_SUCCESS;
    }
    *pPropertyCount = 0u;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceCooperativeMatrixPropertiesNV(
        VkPhysicalDevice pd, uint32_t* pPropertyCount, VkCooperativeMatrixPropertiesNV* pProperties) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    if (spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesNV) {
        return spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesNV(spd->real_pd, pPropertyCount, pProperties);
    }
    *pPropertyCount = 0u;
    return VK_SUCCESS;
}

static void sm_sanitize_sparse_features(const SmPhysicalDevice* spd, VkPhysicalDeviceFeatures* f) {
    if (!spd->backend_has_sparse) {
        f->sparseBinding = VK_FALSE;
        f->sparseResidencyBuffer = VK_FALSE;
        f->sparseResidencyImage2D = VK_FALSE;
        f->sparseResidencyImage3D = VK_FALSE;
        f->sparseResidency2Samples = VK_FALSE;
        f->sparseResidency4Samples = VK_FALSE;
        f->sparseResidency8Samples = VK_FALSE;
        f->sparseResidency16Samples = VK_FALSE;
        f->sparseResidencyAliased = VK_FALSE;
    }
}

static void sm_sanitize_features(const SmPhysicalDevice* spd, VkPhysicalDeviceFeatures* f) {
    sm_sanitize_sparse_features(spd, f);
    // Truthful advertisement of genuinely implemented SmRast-VK v1.2 Compute Rasterizer features:
    f->geometryShader                  = VK_TRUE;
    f->dualSrcBlend                    = VK_TRUE;
    f->independentBlend                = VK_TRUE;
    f->logicOp                         = VK_TRUE;
    f->depthClamp                      = VK_TRUE;
    f->depthBiasClamp                  = VK_TRUE;
    f->depthBounds                     = VK_TRUE;
    f->fillModeNonSolid                = VK_TRUE;
    f->wideLines                       = VK_TRUE;
    f->largePoints                     = VK_TRUE;
    f->multiDrawIndirect               = VK_TRUE;
    f->drawIndirectFirstInstance       = VK_TRUE;
    f->multiViewport                   = VK_TRUE;
    f->shaderClipDistance              = VK_TRUE;
    f->shaderCullDistance              = VK_TRUE;
    f->occlusionQueryPrecise           = VK_TRUE;
    f->fragmentStoresAndAtomics        = VK_TRUE;
    f->vertexPipelineStoresAndAtomics  = VK_TRUE;
    f->fullDrawIndexUint32             = VK_TRUE;
    f->imageCubeArray                  = VK_TRUE;
    f->sampleRateShading               = VK_TRUE;  // 100% exact at 1x sample count (gl_SampleID/Position/MaskIn lowered)
    f->tessellationShader              = VK_TRUE;  // v1.2 Compute-Emulated TCS + Fixed-Function GPU Patch Tessellator + TES!
    // Wave A1: Genuine 1:1 spec-compliant compute implementations
    f->alphaToOne                      = VK_TRUE;
    f->pipelineStatisticsQuery         = VK_TRUE;
    f->variableMultisampleRate         = VK_TRUE;
    f->inheritedQueries                = VK_TRUE;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFeatures(VkPhysicalDevice pd, VkPhysicalDeviceFeatures* f) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceFeatures(spd->real_pd, f);
    sm_sanitize_features(spd, f);
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFeatures2(VkPhysicalDevice pd, VkPhysicalDeviceFeatures2* f) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceFeatures2(spd->real_pd, f);
    sm_sanitize_features(spd, &f->features);
    for (auto* next = reinterpret_cast<VkBaseOutStructure*>(f->pNext); next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) {
            auto* v11 = reinterpret_cast<VkPhysicalDeviceVulkan11Features*>(next);
            v11->multiview = VK_TRUE;
            v11->multiviewGeometryShader = VK_TRUE;
            v11->multiviewTessellationShader = VK_TRUE;
            v11->storageInputOutput16 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES) {
            reinterpret_cast<VkPhysicalDevice16BitStorageFeatures*>(next)->storageInputOutput16 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES) {
            auto* mv = reinterpret_cast<VkPhysicalDeviceMultiviewFeatures*>(next);
            mv->multiview = VK_TRUE;
            mv->multiviewGeometryShader = VK_TRUE;
            mv->multiviewTessellationShader = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT) {
            auto* pv = reinterpret_cast<VkPhysicalDeviceProvokingVertexFeaturesEXT*>(next);
            pv->provokingVertexLast = VK_TRUE;
            pv->transformFeedbackPreservesProvokingVertex = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT) {
            auto* tf = reinterpret_cast<VkPhysicalDeviceTransformFeedbackFeaturesEXT*>(next);
            tf->transformFeedback = VK_TRUE;
            tf->geometryStreams = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT) {
            auto* cr = reinterpret_cast<VkPhysicalDeviceConditionalRenderingFeaturesEXT*>(next);
            cr->conditionalRendering = VK_TRUE;
            cr->inheritedConditionalRendering = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceDepthClipEnableFeaturesEXT*>(next)->depthClipEnable = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceMaintenance5FeaturesKHR*>(next)->maintenance5 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceMaintenance6FeaturesKHR*>(next)->maintenance6 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceExtendedDynamicStateFeaturesEXT*>(next)->extendedDynamicState = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT) {
            auto* eds2 = reinterpret_cast<VkPhysicalDeviceExtendedDynamicState2FeaturesEXT*>(next);
            eds2->extendedDynamicState2 = VK_TRUE;
            eds2->extendedDynamicState2LogicOp = VK_FALSE;
            eds2->extendedDynamicState2PatchControlPoints = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceIndexTypeUint8FeaturesEXT*>(next)->indexTypeUint8 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT*>(next)->dynamicRenderingUnusedAttachments = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT) {
            auto* lr = reinterpret_cast<VkPhysicalDeviceLineRasterizationFeaturesEXT*>(next);
            lr->rectangularLines         = VK_TRUE;
            lr->bresenhamLines           = VK_TRUE;
            lr->smoothLines              = VK_TRUE;
            lr->stippledRectangularLines = VK_TRUE;
            lr->stippledBresenhamLines   = VK_TRUE;
            lr->stippledSmoothLines      = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR*>(next)->fragmentShaderBarycentric = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT) {
            auto* dbc = reinterpret_cast<VkPhysicalDeviceDepthBiasControlFeaturesEXT*>(next);
            dbc->depthBiasControl = VK_TRUE;
            dbc->leastRepresentableValueForceUnormRepresentation = VK_TRUE;
            dbc->floatRepresentation = VK_TRUE;
            dbc->depthBiasExact = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceColorWriteEnableFeaturesEXT*>(next)->colorWriteEnable = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceMultiDrawFeaturesEXT*>(next)->multiDraw = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT) {
            auto* pgq = reinterpret_cast<VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT*>(next);
            pgq->primitivesGeneratedQuery = VK_TRUE;
            pgq->primitivesGeneratedQueryWithRasterizerDiscard = VK_TRUE;
            pgq->primitivesGeneratedQueryWithNonZeroStreams = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT) {
            auto* ncb = reinterpret_cast<VkPhysicalDeviceNestedCommandBufferFeaturesEXT*>(next);
            ncb->nestedCommandBuffer = VK_TRUE;
            ncb->nestedCommandBufferRendering = VK_TRUE;
            ncb->nestedCommandBufferSimultaneousUse = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT*>(next)->vertexInputDynamicState = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT) {
            auto* fsi = reinterpret_cast<VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT*>(next);
            fsi->fragmentShaderSampleInterlock = VK_TRUE;
            fsi->fragmentShaderPixelInterlock = VK_TRUE;
            fsi->fragmentShaderShadingRateInterlock = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR) {
            auto* fsr = reinterpret_cast<VkPhysicalDeviceFragmentShadingRateFeaturesKHR*>(next);
            fsr->pipelineFragmentShadingRate = VK_TRUE;
            fsr->primitiveFragmentShadingRate = VK_TRUE;
            fsr->attachmentFragmentShadingRate = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceBlendOperationAdvancedFeaturesEXT*>(next)->advancedBlendCoherentOperations = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR*>(next)->dynamicRenderingLocalRead = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR && sm_rt_enabled()) {
            auto* asf = reinterpret_cast<VkPhysicalDeviceAccelerationStructureFeaturesKHR*>(next);
            asf->accelerationStructure = VK_TRUE;
            asf->accelerationStructureCaptureReplay = VK_FALSE;
            asf->accelerationStructureIndirectBuild = VK_TRUE;
            asf->accelerationStructureHostCommands = VK_FALSE;
            asf->descriptorBindingAccelerationStructureUpdateAfterBind = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR && sm_rt_enabled()) {
            reinterpret_cast<VkPhysicalDeviceRayQueryFeaturesKHR*>(next)->rayQuery = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR && sm_rt_enabled()) {
            auto* rtf = reinterpret_cast<VkPhysicalDeviceRayTracingPipelineFeaturesKHR*>(next);
            rtf->rayTracingPipeline = VK_TRUE;
            rtf->rayTracingPipelineShaderGroupHandleCaptureReplay = VK_FALSE;
            rtf->rayTracingPipelineShaderGroupHandleCaptureReplayMixed = VK_FALSE;
            rtf->rayTracingPipelineTraceRaysIndirect = VK_TRUE;
            rtf->rayTraversalPrimitiveCulling = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT) {
            auto* msf = reinterpret_cast<VkPhysicalDeviceMeshShaderFeaturesEXT*>(next);
            msf->taskShader = VK_TRUE;
            msf->meshShader = VK_TRUE;
            msf->multiviewMeshShader = VK_TRUE;
            msf->primitiveFragmentShadingRateMeshShader = VK_TRUE;
            msf->meshShaderQueries = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR && sm_rt_enabled()) {
            auto* rtm = reinterpret_cast<VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR*>(next);
            rtm->rayTracingMaintenance1 = VK_TRUE;
            rtm->rayTracingPipelineTraceRaysIndirect2 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR && sm_rt_enabled()) {
            reinterpret_cast<VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR*>(next)->rayTracingPositionFetch = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT && sm_rt_enabled()) {
            auto* omf = reinterpret_cast<VkPhysicalDeviceOpacityMicromapFeaturesEXT*>(next);
            omf->micromap = VK_TRUE;
            omf->micromapCaptureReplay = VK_FALSE;
            omf->micromapHostCommands = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV && sm_rt_enabled()) {
            reinterpret_cast<VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV*>(next)->rayTracingInvocationReorder = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT && sm_rt_enabled()) {
            reinterpret_cast<VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT*>(next)->rayTracingInvocationReorder = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceShaderQuadControlFeaturesKHR*>(next)->shaderQuadControl = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR*>(next)->shaderMaximalReconvergence = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceShaderFloatControls2FeaturesKHR*>(next)->shaderFloatControls2 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR) {
            auto* srf = reinterpret_cast<VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR*>(next);
            srf->shaderSubgroupRotate = VK_TRUE;
            srf->shaderSubgroupRotateClustered = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceShaderExpectAssumeFeaturesKHR*>(next)->shaderExpectAssume = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR) {
            auto* cmf = reinterpret_cast<VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(next);
            if (!spd->caps.supports_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
                spd->caps.supports_extension(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
                VkPhysicalDeviceCooperativeMatrixFeaturesNV nv_cmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV};
                VkPhysicalDeviceFeatures2 qf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &nv_cmf};
                spd->inst->fn.GetPhysicalDeviceFeatures2(spd->real_pd, &qf);
                cmf->cooperativeMatrix = nv_cmf.cooperativeMatrix;
                cmf->cooperativeMatrixRobustBufferAccess = nv_cmf.cooperativeMatrixRobustBufferAccess;
            }
        }
    }
}

bool is_depth_format(VkFormat f) {
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
           f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_X8_D24_UNORM_PACK32 ||
           f == VK_FORMAT_S8_UINT;
}
static inline bool is_stencil_format(VkFormat f) {
    return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
           f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_S8_UINT;
}

static inline uint32_t sm_virtual_qf_count(const SmPhysicalDevice* spd) {
    static const bool kSingleQueue = (sm_config().single_queue);
    if (kSingleQueue) return 1u;
    if (spd->backend_compute_qcount >= 3u) return 3u;
    return (spd->backend_compute_qcount >= 2u) ? 2u : 1u;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceQueueFamilyProperties(
        VkPhysicalDevice pd, uint32_t* pCount, VkQueueFamilyProperties* pProps) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    // Expose virtual queue families backed by independent hardware compute queues,
    // matching standard NVIDIA topology so RTX-recorded DX12/vkd3d traces replay with 0 dropped families:
    //   qf[0]: GRAPHICS | COMPUTE | TRANSFER [| SPARSE_BINDING]
    //   qf[1]: TRANSFER [| SPARSE_BINDING] (or COMPUTE | TRANSFER when nqf == 2)
    //   qf[2]: COMPUTE | TRANSFER [| SPARSE_BINDING] (when nqf == 3)
    static const bool kSingleQueue = (sm_config().single_queue);
    uint32_t nqf = sm_virtual_qf_count(spd);
    if (!pProps) { *pCount = nqf; return; }
    uint32_t total_q = kSingleQueue ? 1u : std::max(1u, std::min(spd->backend_compute_qcount, 8u));
    VkQueueFlags sp_bit = spd->backend_has_sparse ? (VkQueueFlags)VK_QUEUE_SPARSE_BINDING_BIT : (VkQueueFlags)0;
    uint32_t copy = std::min(*pCount, nqf);
    if (copy >= 1u) {
        pProps[0].queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | sp_bit;
        pProps[0].queueCount = (nqf >= 2u) ? std::max(4u, total_q / 2u) : total_q;
        pProps[0].timestampValidBits = 64;
        pProps[0].minImageTransferGranularity = {1, 1, 1};
    }
    if (copy >= 2u) {
        pProps[1].queueFlags = (nqf >= 3u) ? (VK_QUEUE_TRANSFER_BIT | sp_bit)
                                           : (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | sp_bit);
        pProps[1].queueCount = (nqf >= 3u) ? 2u : std::max(1u, total_q - std::max(1u, total_q / 2u));
        pProps[1].timestampValidBits = 64;
        pProps[1].minImageTransferGranularity = {1, 1, 1};
    }
    if (copy >= 3u) {
        pProps[2].queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | sp_bit;
        pProps[2].queueCount = std::max(4u, total_q / 2u);
        pProps[2].timestampValidBits = 64;
        pProps[2].minImageTransferGranularity = {1, 1, 1};
    }
    *pCount = copy;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceQueueFamilyProperties2(
        VkPhysicalDevice pd, uint32_t* pCount, VkQueueFamilyProperties2* pProps) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    uint32_t nqf = sm_virtual_qf_count(spd);
    if (!pProps) { *pCount = nqf; return; }
    VkQueueFamilyProperties tmp[3]{};
    uint32_t copy = std::min(*pCount, nqf);
    uint32_t tmp_n = copy;
    sm_GetPhysicalDeviceQueueFamilyProperties(pd, &tmp_n, tmp);
    for (uint32_t i = 0; i < tmp_n; ++i) {
        pProps[i].queueFamilyProperties = tmp[i];
    }
    *pCount = tmp_n;
}

static inline void sm_apply_vram_cap(VkPhysicalDeviceMemoryProperties& mp, VkPhysicalDeviceMemoryBudgetPropertiesEXT* mb = nullptr) {
    const uint64_t kVramCapBytes = sm_config().vram_cap_bytes;
    if (!kVramCapBytes) return;
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            if (mp.memoryHeaps[i].size > kVramCapBytes) mp.memoryHeaps[i].size = kVramCapBytes;
            if (mb && mb->heapBudget[i] > kVramCapBytes) mb->heapBudget[i] = kVramCapBytes;
        }
    }
}
static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMemoryProperties(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties* m) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    *m = spd->mem_props;
    sm_apply_vram_cap(*m);
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties2* m) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceMemoryProperties2(spd->real_pd, m);
    m->memoryProperties = spd->mem_props;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT* mb = nullptr;
    for (auto* p = reinterpret_cast<VkBaseOutStructure*>(m->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
            mb = reinterpret_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(p);
            break;
        }
    }
    sm_apply_vram_cap(m->memoryProperties, mb);
}

static inline bool sm_format_is_srgb_vertex(VkFormat f) {
    return f == VK_FORMAT_R8_SRGB || f == VK_FORMAT_R8G8_SRGB ||
           f == VK_FORMAT_R8G8B8_SRGB || f == VK_FORMAT_B8G8R8_SRGB ||
           f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_B8G8R8A8_SRGB ||
           f == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}

bool sm_pd_supports_native_a8(SmPhysicalDevice* spd) {
    static std::mutex s_mtx;
    static std::unordered_map<VkPhysicalDevice, bool> s_cache;
    if (!spd || !spd->inst || !spd->inst->fn.GetPhysicalDeviceFormatProperties) return false;
    std::lock_guard<std::mutex> lk(s_mtx);
    auto it = s_cache.find(spd->real_pd);
    if (it != s_cache.end()) return it->second;
    VkFormatProperties fp{};
    spd->inst->fn.GetPhysicalDeviceFormatProperties(spd->real_pd, SM_VK_FORMAT_A8_UNORM, &fp);
    bool ok = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0u;
    s_cache[spd->real_pd] = ok;
    return ok;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFormatProperties(VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    VkFormat qfmt = (fmt == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(spd)) ? VK_FORMAT_R8_UNORM : fmt;
    spd->inst->fn.GetPhysicalDeviceFormatProperties(spd->real_pd, qfmt, p);
    // Truthfully gate COLOR_ATTACHMENT_BIT on actually implemented RT formats (all 33!) and BLEND on non-integer formats!
    p->optimalTilingFeatures &= ~(VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
    if (sm_format_is_supported_color_rt(fmt)) {
        p->optimalTilingFeatures |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        if (!sm_format_is_integer(fmt))
            p->optimalTilingFeatures |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
    }
    p->optimalTilingFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D16_UNORM ||
        fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || fmt == VK_FORMAT_D16_UNORM_S8_UINT ||
        fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_S8_UINT)
        p->optimalTilingFeatures |= VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (fmt == VK_FORMAT_R8_UINT)
        p->optimalTilingFeatures |= VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
    if (sm_format_is_srgb_vertex(fmt))
        p->bufferFeatures |= VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties2* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    VkFormat qfmt = (fmt == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(spd)) ? VK_FORMAT_R8_UNORM : fmt;
    if (spd->inst->fn.GetPhysicalDeviceFormatProperties2) {
        spd->inst->fn.GetPhysicalDeviceFormatProperties2(spd->real_pd, qfmt, p);
    } else {
        spd->inst->fn.GetPhysicalDeviceFormatProperties(spd->real_pd, qfmt, &p->formatProperties);
    }
    p->formatProperties.optimalTilingFeatures &= ~(VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
    VkFormatFeatureFlags extra = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                 VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT |
                                 VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (sm_format_is_supported_color_rt(fmt)) {
        extra |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        if (!sm_format_is_integer(fmt))
            extra |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    }
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D16_UNORM ||
        fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || fmt == VK_FORMAT_D16_UNORM_S8_UINT ||
        fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_S8_UINT)
        extra |= VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (fmt == VK_FORMAT_R8_UINT)
        extra |= VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
    p->formatProperties.optimalTilingFeatures |= extra;
    if (sm_format_is_srgb_vertex(fmt))
        p->formatProperties.bufferFeatures |= VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    for (auto* next = reinterpret_cast<VkBaseOutStructure*>(p->pNext); next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3) {
            auto* fp3 = reinterpret_cast<VkFormatProperties3*>(next);
            fp3->optimalTilingFeatures &= ~((VkFormatFeatureFlags2)VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
            fp3->optimalTilingFeatures |= (VkFormatFeatureFlags2)extra | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
            if (fmt == VK_FORMAT_R8_UINT)
                fp3->optimalTilingFeatures |= VK_FORMAT_FEATURE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
            if (sm_format_is_srgb_vertex(fmt))
                fp3->bufferFeatures |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;
        }
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceImageFormatProperties(
        VkPhysicalDevice pd, VkFormat fmt, VkImageType type, VkImageTiling tiling,
        VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    VkImageUsageFlags bu = (usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
                         | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
        bu |= VK_IMAGE_USAGE_SAMPLED_BIT;
    VkFormat bfmt = fmt;
    VkImageCreateFlags bflags = flags;
    if (is_depth_format(fmt)) {
        bfmt = (fmt == VK_FORMAT_S8_UINT) ? VK_FORMAT_R8_UINT : VK_FORMAT_R32_SFLOAT;
        bflags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    } else if (fmt == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(spd)) {
        bfmt = VK_FORMAT_R8_UNORM;
        bflags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }
    return spd->inst->fn.GetPhysicalDeviceImageFormatProperties(spd->real_pd, bfmt, type, tiling, bu, bflags, p);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceImageFormatProperties2(
        VkPhysicalDevice pd, const VkPhysicalDeviceImageFormatInfo2* info, VkImageFormatProperties2* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    VkPhysicalDeviceImageFormatInfo2 bi = *info;
    bi.usage = (bi.usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
             | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (info->usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
        bi.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (is_depth_format(bi.format)) {
        bi.format = (bi.format == VK_FORMAT_S8_UINT) ? VK_FORMAT_R8_UINT : VK_FORMAT_R32_SFLOAT;
        bi.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    } else if (bi.format == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(spd)) {
        bi.format = VK_FORMAT_R8_UNORM;
        bi.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }
    auto fn = (PFN_vkGetPhysicalDeviceImageFormatProperties2)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceImageFormatProperties2");
    if (fn) return fn(spd->real_pd, &bi, p);
    return sm_GetPhysicalDeviceImageFormatProperties(pd, bi.format, bi.type, bi.tiling, bi.usage, bi.flags, &p->imageFormatProperties);
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceSparseImageFormatProperties(
        VkPhysicalDevice pd, VkFormat fmt, VkImageType type, VkSampleCountFlagBits samples,
        VkImageUsageFlags usage, VkImageTiling tiling, uint32_t* count, VkSparseImageFormatProperties* props) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceSparseImageFormatProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceSparseImageFormatProperties");
    if (fn) { fn(spd->real_pd, fmt, type, samples, usage, tiling, count, props); return; }
    *count = 0;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceSparseImageFormatProperties2(
        VkPhysicalDevice pd, const VkPhysicalDeviceSparseImageFormatInfo2* info, uint32_t* count, VkSparseImageFormatProperties2* props) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceSparseImageFormatProperties2)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceSparseImageFormatProperties2");
    if (fn) { fn(spd->real_pd, info, count, props); return; }
    *count = 0;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumeratePhysicalDeviceGroups(
        VkInstance instance, uint32_t* pCount, VkPhysicalDeviceGroupProperties* pProps) {
    auto* inst = reinterpret_cast<SmInstance*>(instance);
    uint32_t n = (uint32_t)inst->phys_devs.size();
    if (!pProps) { *pCount = n; return VK_SUCCESS; }
    uint32_t c = std::min(*pCount, n);
    for (uint32_t i = 0; i < c; ++i) {
        pProps[i].sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
        pProps[i].physicalDeviceCount = 1;
        pProps[i].physicalDevices[0] = reinterpret_cast<VkPhysicalDevice>(inst->phys_devs[i]);
        pProps[i].subsetAllocation = VK_FALSE;
    }
    *pCount = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalBufferProperties(
        VkPhysicalDevice pd, const VkPhysicalDeviceExternalBufferInfo* info, VkExternalBufferProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceExternalBufferProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceExternalBufferProperties");
    if (fn) fn(spd->real_pd, info, p);
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalFenceProperties(
        VkPhysicalDevice pd, const VkPhysicalDeviceExternalFenceInfo* info, VkExternalFenceProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceExternalFenceProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceExternalFenceProperties");
    if (fn) fn(spd->real_pd, info, p);
}

static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalSemaphoreProperties(
        VkPhysicalDevice pd, const VkPhysicalDeviceExternalSemaphoreInfo* info, VkExternalSemaphoreProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceExternalSemaphoreProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceExternalSemaphoreProperties");
    if (fn) fn(spd->real_pd, info, p);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceToolProperties(
        VkPhysicalDevice, uint32_t* pCount, VkPhysicalDeviceToolProperties*) {
    *pCount = 0;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceLayerProperties(uint32_t* pCount, VkLayerProperties*) {
    *pCount = 0;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateDeviceLayerProperties(VkPhysicalDevice, uint32_t* pCount, VkLayerProperties*) {
    *pCount = 0;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateDeviceExtensionProperties(
        VkPhysicalDevice pd, const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProps) {
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    uint32_t bn = 0;
    spd->inst->fn.EnumerateDeviceExtensionProperties(spd->real_pd, nullptr, &bn, nullptr);
    std::vector<VkExtensionProperties> raw_exts(bn);
    spd->inst->fn.EnumerateDeviceExtensionProperties(spd->real_pd, nullptr, &bn, raw_exts.data());
    // Strict allowlist of device extensions fully supported or emulated by SmRast-VK (prevents null fn ptr calls!)
    auto is_allowed = [](const char* n) {
        static const char* kAllow[] = {
            "VK_KHR_swapchain",
            "VK_KHR_swapchain_mutable_format",
            "VK_KHR_load_store_op_none",
            "VK_KHR_maintenance1", "VK_KHR_maintenance2", "VK_KHR_maintenance3", "VK_KHR_maintenance4",
            "VK_KHR_maintenance5", "VK_KHR_maintenance6",
            "VK_KHR_push_descriptor",
            "VK_KHR_shader_atomic_int64",
            "VK_KHR_shader_float16_int8",
            "VK_KHR_16bit_storage",
            "VK_KHR_8bit_storage",
            "VK_KHR_shader_subgroup_extended_types",
            "VK_KHR_shader_subgroup_uniform_control_flow",
            "VK_KHR_shader_integer_dot_product",
            "VK_KHR_shader_non_semantic_info",
            "VK_KHR_shader_terminate_invocation",
            "VK_KHR_shader_clock",
            "VK_KHR_workgroup_memory_explicit_layout",
            "VK_KHR_format_feature_flags2",
            "VK_KHR_dynamic_rendering",
            "VK_KHR_synchronization2",
            "VK_KHR_create_renderpass2",
            "VK_KHR_timeline_semaphore",
            "VK_KHR_buffer_device_address",
            "VK_KHR_descriptor_update_template",
            "VK_KHR_copy_commands2",
            "VK_KHR_draw_indirect_count",
            "VK_KHR_get_memory_requirements2",
            "VK_KHR_bind_memory2",
            "VK_KHR_dedicated_allocation",
            "VK_KHR_sampler_mirror_clamp_to_edge",
            "VK_KHR_image_format_list",
            "VK_KHR_driver_properties",
            "VK_KHR_shader_float_controls",
            "VK_KHR_spirv_1_4",
            "VK_KHR_shader_draw_parameters",
            "VK_KHR_storage_buffer_storage_class",
            "VK_KHR_uniform_buffer_standard_layout",
            "VK_KHR_vulkan_memory_model",
            "VK_KHR_separate_depth_stencil_layouts",
            "VK_KHR_imageless_framebuffer",
            "VK_KHR_depth_stencil_resolve",
            "VK_KHR_zero_initialize_workgroup_memory",
            "VK_EXT_descriptor_indexing",
            "VK_EXT_index_type_uint8",
            "VK_EXT_mutable_descriptor_type",
            "VK_EXT_shader_subgroup_ballot",
            "VK_EXT_shader_subgroup_vote",
            "VK_EXT_conditional_rendering",
            "VK_EXT_transform_feedback",
            "VK_EXT_border_color_swizzle",
            "VK_EXT_image_2d_view_of_3d",
            "VK_EXT_image_view_min_lod",
            "VK_EXT_texel_buffer_alignment",
            "VK_EXT_robustness2",
            "VK_EXT_extended_dynamic_state",
            "VK_EXT_extended_dynamic_state2",
            "VK_EXT_vertex_attribute_divisor",
            "VK_EXT_custom_border_color",
            "VK_EXT_depth_clip_enable",
            "VK_EXT_memory_budget",
            "VK_EXT_scalar_block_layout",
            "VK_EXT_sampler_filter_minmax",
            "VK_EXT_shader_viewport_index_layer",
            "VK_EXT_host_query_reset",
            "VK_EXT_subgroup_size_control",
            "VK_EXT_inline_uniform_block",
            "VK_EXT_pipeline_creation_cache_control",
            "VK_EXT_shader_demote_to_helper_invocation",
            "VK_EXT_dynamic_rendering_unused_attachments",
            "VK_EXT_4444_formats",
            "VK_EXT_shader_image_atomic_int64",
            "VK_EXT_shader_atomic_float",
            "VK_EXT_shader_atomic_float2",
            "VK_NV_compute_shader_derivatives",
            "VK_KHR_compute_shader_derivatives",
            "VK_KHR_shader_quad_control",
            "VK_KHR_shader_maximal_reconvergence",
            "VK_KHR_shader_float_controls2",
            "VK_KHR_shader_subgroup_rotate",
            "VK_KHR_shader_expect_assume",
            "VK_KHR_cooperative_matrix",
            "VK_NV_cooperative_matrix",
            "VK_NV_shader_subgroup_partitioned",
            "VK_NV_shader_sm_builtins",
            "VK_EXT_image_robustness",
            "VK_EXT_image_sliced_view_of_3d",
            "VK_EXT_non_seamless_cube_map",
            "VK_EXT_load_store_op_none",
            "VK_EXT_separate_stencil_usage",
            "VK_EXT_primitive_topology_list_restart",
            "VK_EXT_depth_clip_control",
            "VK_EXT_depth_range_unrestricted",
            "VK_EXT_depth_clamp_zero_one",
            "VK_EXT_provoking_vertex",
            "VK_EXT_attachment_feedback_loop_layout",
            "VK_EXT_pipeline_creation_feedback",
            "VK_EXT_private_data",
            "VK_EXT_tooling_info",
            "VK_EXT_pci_bus_info",
            "VK_KHR_relaxed_block_layout",
            "VK_KHR_variable_pointers",
            "VK_KHR_multiview",
            "VK_KHR_device_group",
        };
        for (const char* a : kAllow) if (strcmp(n, a) == 0) return true;
        return false;
    };
    std::vector<VkExtensionProperties> exts;
    exts.reserve(64);
    bool has_sc = false, has_scm = false, has_lson = false, has_m5 = false, has_m6 = false, has_drua = false;
    bool has_lr_ext = false, has_lr_khr = false;
    for (const auto& e : raw_exts) {
        if (!is_allowed(e.extensionName)) continue;
        if (strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) has_sc = true;
        if (strcmp(e.extensionName, "VK_KHR_swapchain_mutable_format") == 0) has_scm = true;
        if (strcmp(e.extensionName, "VK_KHR_load_store_op_none") == 0) has_lson = true;
        if (strcmp(e.extensionName, VK_KHR_MAINTENANCE_5_EXTENSION_NAME) == 0) has_m5 = true;
        if (strcmp(e.extensionName, VK_KHR_MAINTENANCE_6_EXTENSION_NAME) == 0) has_m6 = true;
        if (strcmp(e.extensionName, "VK_EXT_dynamic_rendering_unused_attachments") == 0) has_drua = true;
        if (strcmp(e.extensionName, "VK_EXT_line_rasterization") == 0) has_lr_ext = true;
        if (strcmp(e.extensionName, "VK_KHR_line_rasterization") == 0) has_lr_khr = true;
        exts.push_back(e);
    }
    auto add_ext = [&](const char* name, uint32_t ver) {
        for (const auto& ex : exts) if (strcmp(ex.extensionName, name) == 0) return;
        VkExtensionProperties ep{};
        strncpy(ep.extensionName, name, VK_MAX_EXTENSION_NAME_SIZE - 1);
        ep.specVersion = ver;
        exts.push_back(ep);
    };
    if (!has_sc)     add_ext(VK_KHR_SWAPCHAIN_EXTENSION_NAME, 70);
    if (!has_scm)    add_ext("VK_KHR_swapchain_mutable_format", 1);
    if (!has_lson)   add_ext("VK_KHR_load_store_op_none", 1);
    if (!has_m5)     add_ext(VK_KHR_MAINTENANCE_5_EXTENSION_NAME, 1);
    if (!has_m6)     add_ext(VK_KHR_MAINTENANCE_6_EXTENSION_NAME, 1);
    if (!has_drua)   add_ext("VK_EXT_dynamic_rendering_unused_attachments", 1);
    if (!has_lr_ext) add_ext("VK_EXT_line_rasterization", 1);
    if (!has_lr_khr) add_ext("VK_KHR_line_rasterization", 1);
    // Wave A1: Compute-Emulated Raster / Query / Dynamic-State Extensions (work identically on RTX 595 & H20 535!)
    add_ext(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME, 1);
    add_ext(VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME, 1);
    add_ext(VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME, 1);
    add_ext(VK_EXT_MULTI_DRAW_EXTENSION_NAME, 1);
    add_ext(VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME, 2);
    add_ext(VK_EXT_PRIMITIVES_GENERATED_QUERY_EXTENSION_NAME, 1);
    add_ext(VK_EXT_NESTED_COMMAND_BUFFER_EXTENSION_NAME, 1);
    add_ext(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME, 1);
    // Wave A2: Compute-Emulated Conservative Rast / Sample Locations / ROV Interlock / Post-Depth Cov / VRS / Adv Blend / Local Read
    add_ext(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME, 1);
    add_ext(VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME, 1);
    add_ext(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME, 1);
    add_ext(VK_EXT_POST_DEPTH_COVERAGE_EXTENSION_NAME, 1);
    add_ext(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME, 2);
    add_ext(VK_EXT_BLEND_OPERATION_ADVANCED_EXTENSION_NAME, 2);
    add_ext(VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME, 1);
    // Wave A3: Compute-Emulated Mesh Shaders + RT Maintenance1 / PositionFetch / OMM / Invocation Reorder
    add_ext(VK_EXT_MESH_SHADER_EXTENSION_NAME, 1);
    if (sm_rt_enabled()) {
        add_ext(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME, 4);
        add_ext(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, 13);
        add_ext(VK_KHR_RAY_QUERY_EXTENSION_NAME, 1);
        add_ext(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, 1);
        add_ext(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME, 1);
        add_ext(VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME, 1);
        add_ext(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME, 1);
        add_ext(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME, 2);
        add_ext(VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME, 1);
        add_ext(VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME, 1);
    }
    // Wave A4: SM 6.6-6.8 / VK 1.4 Compute & SPIR-V Extensions (native on 595; 1:1 SPIR-V lowered on H20 535!)
    if (spd->caps.supports_extension(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME) ||
        spd->caps.supports_extension(VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) {
        add_ext(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME, 1);
    }
    if (spd->caps.supports_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) ||
        spd->caps.supports_extension(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        add_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, 2);
    }
    add_ext(VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME, 1);
    add_ext(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME, 1);
    add_ext(VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME, 1);
    add_ext(VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME, 2);
    add_ext(VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME, 1);
    if (!pProps) { *pCount = (uint32_t)exts.size(); return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, (uint32_t)exts.size());
    memcpy(pProps, exts.data(), copy * sizeof(VkExtensionProperties));
    *pCount = copy;
    return (copy < exts.size()) ? VK_INCOMPLETE : VK_SUCCESS;
}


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
        !sm_config().no_linear_alias &&
        !sm_config().no_storage_linear_alias &&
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

static void sm_install_backend_cb_filter(SmDevice* dev) {
    dev->raw_fn = dev->fn;
    if (sm_config().no_cb_filter) return;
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

static void sm_uninstall_backend_cb_filter(SmDevice* dev) {
    if (!dev || sm_config().no_cb_filter) return;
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

} // namespace

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDevice(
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
    static const bool kNoMultiQueue = (sm_config().no_multi_queue);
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
    const bool force_a4_lower = (sm_config().force_a4_lower);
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
                       n->sType != VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO) {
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
    LOAD_D(CreatePipelineCache); LOAD_D(DestroyPipelineCache); LOAD_D(GetPipelineCacheData);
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
    LOAD_D(GetMemoryFdKHR);
    LOAD_D(GetSemaphoreFdKHR);
    dev->hopper.has_ext_mem_fd = want_ext_mem && (dev->fn.GetMemoryFdKHR != nullptr);
    dev->hopper.has_ext_sem_fd = want_ext_sem && (dev->fn.GetSemaphoreFdKHR != nullptr);
    dev->has_bda = (dev->fn.GetBufferDeviceAddress != nullptr) && spd->profile.enable_bda;
    dev->has_bda_cr = dev->has_bda && (f12.bufferDeviceAddressCaptureReplay == VK_TRUE) &&
                      (dev->fn.GetDeviceMemoryOpaqueCaptureAddress != nullptr);
    dev->has_tbuf_bindless = tbuf_bl_ok && spd->profile.enable_bindless && (dev->fn.CreateBufferView != nullptr);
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

static VKAPI_ATTR void VKAPI_CALL sm_DestroyDevice(VkDevice device, const VkAllocationCallbacks*) {
    auto* dev = reinterpret_cast<SmDevice*>(device);
    if (!dev) return;
    sm_stop_async_compiler(dev);
    if (dev->fn.DeviceWaitIdle && dev->real_dev) dev->fn.DeviceWaitIdle(dev->real_dev);
    sm_rt_destroy(dev);
    sm_tap_destroy_device(dev);
    sm_save_internal_pipe_cache(dev);
    sm_print_shader_stats_summary();
    if (sm_config().ring_stats || sm_rings_any_overflow(dev)) sm_rings_print_summary(dev);
    if (sm_config().debug_dispatch) {
        fprintf(stderr,
                "[SmRast][DispatchSummary] mode=%s opt=%llu ref=%llu (forced_ref=%llu side_fx=%llu interlock=%llu blend=%llu stencil=%llu frag_depth=%llu other=%llu)\n",
                sm_raster_path_mode_name(sm_get_raster_path_mode()),
                (unsigned long long)g_sm_prof.dispatch_optimized.load(),
                (unsigned long long)g_sm_prof.dispatch_reference.load(),
                (unsigned long long)g_sm_prof.fb_forced_ref.load(),
                (unsigned long long)g_sm_prof.fb_side_effects.load(),
                (unsigned long long)g_sm_prof.fb_interlock.load(),
                (unsigned long long)g_sm_prof.fb_blend.load(),
                (unsigned long long)g_sm_prof.fb_stencil.load(),
                (unsigned long long)g_sm_prof.fb_frag_depth.load(),
                (unsigned long long)g_sm_prof.fb_other.load());
    }
    for (auto& kv : dev->vs_pipe_cache) {
        if (kv.second) dev->fn.DestroyPipeline(dev->real_dev, kv.second, nullptr);
    }
    dev->vs_pipe_cache.clear();
    for (auto& kv : dev->vs_layout_cache) {
        if (kv.second) dev->fn.DestroyPipelineLayout(dev->real_dev, kv.second, nullptr);
    }
    dev->vs_layout_cache.clear();
    for (auto& kv : dev->fs_pipe_cache) {
        if (kv.second) {
            for (int m = 0; m < 6; ++m)
                if (kv.second->pipe[m]) dev->fn.DestroyPipeline(dev->real_dev, kv.second->pipe[m], nullptr);
            for (int v = 0; v < 64; ++v)
                if (kv.second->m4_vars[v]) dev->fn.DestroyPipeline(dev->real_dev, kv.second->m4_vars[v], nullptr);
            if (kv.second->m4_mod) dev->fn.DestroyShaderModule(dev->real_dev, kv.second->m4_mod, nullptr);
            if (kv.second->mod) dev->fn.DestroyShaderModule(dev->real_dev, kv.second->mod, nullptr);
            delete kv.second;
        }
    }
    dev->fs_pipe_cache.clear();
    dev->fs_cached_by_pipe.clear();
    for (auto& kv : dev->fs_layout_cache) {
        if (kv.second) dev->fn.DestroyPipelineLayout(dev->real_dev, kv.second, nullptr);
    }
    dev->fs_layout_cache.clear();
    if (dev->empty_dsl) {
        dev->fn.DestroyDescriptorSetLayout(dev->real_dev, dev->empty_dsl, nullptr);
        dev->empty_dsl = VK_NULL_HANDLE;
    }
    if (dev->internal_pipe_cache) {
        dev->fn.DestroyPipelineCache(dev->real_dev, dev->internal_pipe_cache, nullptr);
        dev->internal_pipe_cache = VK_NULL_HANDLE;
    }
    sm_destroy_raster_engine(dev);
    for (uint32_t L = 0; L < 8u; ++L) {
        if (dev->dag_lane_sem[L]) {
            dev->fn.DestroySemaphore(dev->real_dev, dev->dag_lane_sem[L], nullptr);
            dev->dag_lane_sem[L] = VK_NULL_HANDLE;
        }
    }
    dev->dag_async_queues.clear();
    for (auto& kv : dev->ds_meta_map) delete kv.second;
    dev->ds_meta_map.clear();
    for (auto* m : dev->ds_meta_free) delete m;
    dev->ds_meta_free.clear();
    sm_uninstall_backend_cb_filter(dev);
    dev->fn.DestroyDevice(dev->real_dev, nullptr);
    for (auto* sq : dev->queues) delete sq;
    dev->queues.clear();
    dev->main_queue = nullptr;
    delete dev;
}

static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue) {
    auto* dev = reinterpret_cast<SmDevice*>(device);
    SmQueue* sq = dev->main_queue;
    if (queueFamilyIndex < 3u && !dev->qf_queues[queueFamilyIndex].empty()) {
        const auto& qv = dev->qf_queues[queueFamilyIndex];
        sq = qv[queueIndex % qv.size()];
    } else if (!dev->queues.empty()) {
        sq = dev->queues[queueIndex % dev->queues.size()];
    }
    *pQueue = reinterpret_cast<VkQueue>(sq);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_DeviceWaitIdle(VkDevice device) {
    if (sm_config().debug_cb_filter) sm_cb_filter_reg().print_summary(true);
    SM_TRACE_SYNC("DeviceWaitIdle enter");
    auto* dev = reinterpret_cast<SmDevice*>(device);
    VkResult r = dev->fn.DeviceWaitIdle(dev->real_dev);
    if (r == VK_SUCCESS) sm_rings_on_device_idle(dev);
    if (r == VK_ERROR_DEVICE_LOST) sm_dump_device_fault(dev, nullptr, "DeviceWaitIdle", r);
    SM_TRACE_SYNC("DeviceWaitIdle -> %d", (int)r);
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_QueueWaitIdle(VkQueue queue) {
    SM_TRACE_SYNC("QueueWaitIdle(q=%p) enter", (void*)queue);
    auto* q = reinterpret_cast<SmQueue*>(queue);
    std::lock_guard<std::mutex> qlk(q->mtx);
    VkResult r = q->dev->fn.QueueWaitIdle(q->real_q);
    if (r == VK_SUCCESS) sm_rings_on_queue_idle(q->dev, q);
    if (r == VK_ERROR_DEVICE_LOST) sm_dump_device_fault(q->dev, q, "QueueWaitIdle", r);
    SM_TRACE_SYNC("QueueWaitIdle(q=%p) -> %d", (void*)queue, (int)r);
    return r;
}

// v1.9 Multi-Queue Async Compute DAG Submission Engine (H20 8x qf[2] + Hardware Timeline Semaphore!)
VkResult sm_dag_execute_submit2(SmQueue* q, uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
    SmDevice* dev = q->dev;
    constexpr uint32_t MAX_DAG_LANES = 8u;
    const uint32_t num_lanes = 1u + (uint32_t)std::min<size_t>(dev->dag_async_queues.size(), MAX_DAG_LANES - 1u);
    std::lock_guard<std::mutex> dlk(dev->dag_submit_mtx);

    std::vector<VkSubmitInfo2> lane_subs[MAX_DAG_LANES];
    std::deque<std::vector<VkSemaphoreSubmitInfo>> all_waits, all_sigs;
    std::deque<VkCommandBufferSubmitInfo> all_cbs;

    for (uint32_t si = 0; si < count; ++si) {
        const auto& S = submits[si];
        std::vector<VkSemaphoreSubmitInfo> app_waits, app_sigs;
        if (S.waitSemaphoreInfoCount > 0 && S.pWaitSemaphoreInfos) {
            app_waits.assign(S.pWaitSemaphoreInfos, S.pWaitSemaphoreInfos + S.waitSemaphoreInfoCount);
            for (auto& ws : app_waits) ws.stageMask = sanitize_stage_mask2(ws.stageMask);
        }
        if (S.signalSemaphoreInfoCount > 0 && S.pSignalSemaphoreInfos) {
            app_sigs.assign(S.pSignalSemaphoreInfos, S.pSignalSemaphoreInfos + S.signalSemaphoreInfoCount);
            for (auto& ss : app_sigs) ss.stageMask = sanitize_stage_mask2(ss.stageMask);
        }
        if (S.commandBufferInfoCount == 0u || !S.pCommandBufferInfos) {
            all_waits.push_back(std::move(app_waits));
            all_sigs.push_back(std::move(app_sigs));
            const auto& wv = all_waits.back();
            const auto& sv = all_sigs.back();
            lane_subs[0].push_back(VkSubmitInfo2{
                VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, S.flags,
                (uint32_t)wv.size(), wv.empty() ? nullptr : wv.data(),
                0u, nullptr,
                (uint32_t)sv.size(), sv.empty() ? nullptr : sv.data()
            });
            continue;
        }
        for (uint32_t ci = 0; ci < S.commandBufferInfoCount; ++ci) {
            auto* scb = reinterpret_cast<SmCommandBuffer*>(S.pCommandBufferInfos[ci].commandBuffer);
            const bool is_first_cb = (ci == 0u);
            const bool is_last_cb  = (ci + 1u == S.commandBufferInfoCount);
            const uint32_t dmask   = S.pCommandBufferInfos[ci].deviceMask;
            if (scb->dag_segs.empty()) {
                all_waits.emplace_back();
                all_sigs.emplace_back();
                if (is_first_cb) all_waits.back() = app_waits;
                if (is_last_cb)  all_sigs.back()  = app_sigs;
                all_cbs.push_back(VkCommandBufferSubmitInfo{
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, scb->real_cb, dmask
                });
                const auto& wv = all_waits.back();
                const auto& sv = all_sigs.back();
                lane_subs[0].push_back(VkSubmitInfo2{
                    VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, S.flags,
                    (uint32_t)wv.size(), wv.empty() ? nullptr : wv.data(),
                    1u, &all_cbs.back(),
                    (uint32_t)sv.size(), sv.empty() ? nullptr : sv.data()
                });
                continue;
            }
            const uint32_t M = (uint32_t)scb->dag_segs.size();
            const uint32_t N = M + 1u;
            std::vector<SmDagSeg> segs(N);
            for (uint32_t k = 0; k < M; ++k) {
                segs[k] = scb->dag_segs[k];
                if (segs[k].lane >= num_lanes) segs[k].lane = 0u;
            }
            segs[M].cb = scb->real_cb;
            segs[M].lane = 0u;
            segs[M].pred_cnt = scb->dag_cur_pred_cnt;
            for (uint32_t p = 0; p < scb->dag_cur_pred_cnt && p < 8u; ++p) segs[M].preds[p] = scb->dag_cur_preds[p];

            std::vector<uint8_t> need_sig(N, 0u);
            for (uint32_t k = 0; k < N; ++k) {
                for (uint32_t pi = 0; pi < segs[k].pred_cnt && pi < 8u; ++pi) {
                    uint32_t p = segs[k].preds[pi];
                    if (p < k && segs[p].lane != segs[k].lane) need_sig[p] = 1u;
                }
            }
            std::vector<uint64_t> tv(N, 0ULL);
            for (uint32_t k = 0; k < N; ++k) {
                if (need_sig[k]) {
                    const uint32_t Lk = segs[k].lane;
                    tv[k] = dev->dag_lane_seq[Lk].fetch_add(1, std::memory_order_relaxed) + 1ULL;
                }
            }
            for (uint32_t k = 0; k < N; ++k) {
                const uint32_t L = segs[k].lane;
                all_waits.emplace_back();
                auto& wv = all_waits.back();
                if (is_first_cb && k == 0u && !app_waits.empty())
                    wv.insert(wv.end(), app_waits.begin(), app_waits.end());
                for (uint32_t pi = 0; pi < segs[k].pred_cnt && pi < 8u; ++pi) {
                    uint32_t p = segs[k].preds[pi];
                    if (p < k && segs[p].lane != L && tv[p] != 0ULL) {
                        wv.push_back(VkSemaphoreSubmitInfo{
                            VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                            dev->dag_lane_sem[segs[p].lane], tv[p],
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            0u
                        });
                    }
                }
                all_sigs.emplace_back();
                auto& sv = all_sigs.back();
                if (need_sig[k] && tv[k] != 0ULL) {
                    sv.push_back(VkSemaphoreSubmitInfo{
                        VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                        dev->dag_lane_sem[L], tv[k],
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        0u
                    });
                }
                if (is_last_cb && k == M && !app_sigs.empty())
                    sv.insert(sv.end(), app_sigs.begin(), app_sigs.end());
                all_cbs.push_back(VkCommandBufferSubmitInfo{
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, segs[k].cb, dmask
                });
                lane_subs[L].push_back(VkSubmitInfo2{
                    VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, S.flags,
                    (uint32_t)wv.size(), wv.empty() ? nullptr : wv.data(),
                    1u, &all_cbs.back(),
                    (uint32_t)sv.size(), sv.empty() ? nullptr : sv.data()
                });
            }
        }
    }

    VkResult r = VK_SUCCESS;
    {
        std::lock_guard<std::mutex> qlk(q->mtx);
        r = dev->fn.QueueSubmit2(q->real_q, (uint32_t)lane_subs[0].size(),
                                 lane_subs[0].empty() ? nullptr : lane_subs[0].data(), fence);
    }
    if (r != VK_SUCCESS) {
        if (r == VK_ERROR_DEVICE_LOST) { dev->device_lost.store(true, std::memory_order_release); sm_dump_device_fault(dev, q, "DAG_QueueSubmit2_L0", r); }
        fprintf(stderr, "[SmRast] ERROR: DAG QueueSubmit2(lane=0, n=%zu) failed: %d\n", lane_subs[0].size(), (int)r);
        return r;
    }
    for (uint32_t L = 1u; L < num_lanes; ++L) {
        if (lane_subs[L].empty()) continue;
        SmQueue* aq = dev->dag_async_queues[L - 1u];
        std::lock_guard<std::mutex> aqlk(aq->mtx);
        VkResult ar = dev->fn.QueueSubmit2(aq->real_q, (uint32_t)lane_subs[L].size(), lane_subs[L].data(), VK_NULL_HANDLE);
        if (ar != VK_SUCCESS) {
            if (ar == VK_ERROR_DEVICE_LOST) { dev->device_lost.store(true, std::memory_order_release); sm_dump_device_fault(dev, aq, "DAG_QueueSubmit2_LA", ar); }
            fprintf(stderr, "[SmRast] ERROR: DAG QueueSubmit2(lane=%u, n=%zu) failed: %d\n", L, lane_subs[L].size(), (int)ar);
            return ar;
        }
    }
    return VK_SUCCESS;
}

void sm_xray_on_submit(SmQueue* q) {
    if (!__builtin_expect(g_sm_xray_env, 0) || !q || !q->dev) return;
    const int kXraySubStart = sm_config().xray_sub_start;
    const int kXraySubEnd   = sm_config().xray_sub_end;
    if (kXraySubEnd <= kXraySubStart || kXraySubStart <= 0) return;
    static std::atomic<int> s_sub_seq{0};
    int seq = s_sub_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    if (seq == kXraySubStart) {
        { std::lock_guard<std::mutex> qlk(q->mtx); q->dev->fn.QueueWaitIdle(q->real_q); }
        {
            std::lock_guard<std::mutex> lk(g_xray_gpu.mtx);
            g_xray_gpu.next_q = 0; g_xray_gpu.dump_start_evt = 0; g_xray_gpu.evts.clear();
        }
        g_sm_xray_frames.store(1, std::memory_order_relaxed);
    } else if (seq == kXraySubEnd && g_sm_xray_frames.load(std::memory_order_relaxed) > 0) {
        g_sm_xray_frames.store(0, std::memory_order_relaxed);
        { std::lock_guard<std::mutex> qlk(q->mtx); q->dev->fn.QueueWaitIdle(q->real_q); }
        sm_xray_gpu_dump(q->dev, true);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_QueueSubmit(
        VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence) {
    SM_TRACE_SYNC("QueueSubmit(q=%p, n=%u, fence=%p) enter", (void*)queue, submitCount, (void*)fence);
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_sfence(); // Flush CPU Write-Combining buffers to HBM3 BAR1 before GPU doorbell!
#endif
    auto* q = reinterpret_cast<SmQueue*>(queue);
    if (sm_graph_dump_active()) {
        for (uint32_t i = 0; i < submitCount; ++i) {
            fprintf(stderr, "[SmGraph] SUBMIT1(sub=%u/%u ncb=%u wait=%u sig=%u fence=%p cbs=",
                    i, submitCount, pSubmits[i].commandBufferCount, pSubmits[i].waitSemaphoreCount,
                    pSubmits[i].signalSemaphoreCount, (void*)fence);
            for (uint32_t j = 0; j < pSubmits[i].commandBufferCount; ++j)
                fprintf(stderr, "%s%p", j ? "," : "", (void*)pSubmits[i].pCommandBuffers[j]);
            fprintf(stderr, ")\n");
        }
    }
    bool has_cluster_segs = false;
    bool has_dag_segs = false;
    if (__builtin_expect(g_sm_tap_enabled, 0)) {
        for (uint32_t i = 0; i < submitCount; ++i) {
            if (pSubmits[i].commandBufferCount > 0 && pSubmits[i].pCommandBuffers) {
                sm_tap_on_submit(reinterpret_cast<SmCommandBuffer* const*>(pSubmits[i].pCommandBuffers),
                                 pSubmits[i].commandBufferCount);
            }
        }
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0)) {
        for (uint32_t i = 0; i < submitCount; ++i) {
            if (pSubmits[i].commandBufferCount > 0 && pSubmits[i].pCommandBuffers) {
                sm_calllog_on_submit(reinterpret_cast<void* const*>(pSubmits[i].pCommandBuffers),
                                     pSubmits[i].commandBufferCount);
            }
        }
    }
    for (uint32_t i = 0; i < submitCount; ++i) {
        for (uint32_t j = 0; j < pSubmits[i].commandBufferCount; ++j) {
            auto* scb = reinterpret_cast<SmCommandBuffer*>(pSubmits[i].pCommandBuffers[j]);
            if (!scb->cluster_segs.empty()) has_cluster_segs = true;
            if (!scb->dag_segs.empty())     has_dag_segs = true;
        }
    }
    if (has_dag_segs && !has_cluster_segs && q->dev->fn.QueueSubmit2 != nullptr) {
        std::vector<VkSubmitInfo2> s2(submitCount);
        std::deque<std::vector<VkSemaphoreSubmitInfo>> ws2, ss2;
        std::deque<std::vector<VkCommandBufferSubmitInfo>> cb2;
        for (uint32_t i = 0; i < submitCount; ++i) {
            const auto& S = pSubmits[i];
            const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(S.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                    break;
                }
            }
            ws2.emplace_back();
            for (uint32_t w = 0; w < S.waitSemaphoreCount; ++w) {
                uint64_t val = (tsi && w < tsi->waitSemaphoreValueCount && tsi->pWaitSemaphoreValues) ? tsi->pWaitSemaphoreValues[w] : 0ULL;
                VkPipelineStageFlags2 st = S.pWaitDstStageMask ? sanitize_stage_mask2((VkPipelineStageFlags2)S.pWaitDstStageMask[w]) : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                ws2.back().push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, S.pWaitSemaphores[w], val, st, 0u});
            }
            cb2.emplace_back();
            for (uint32_t c = 0; c < S.commandBufferCount; ++c)
                cb2.back().push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, S.pCommandBuffers[c], 0u});
            ss2.emplace_back();
            for (uint32_t s = 0; s < S.signalSemaphoreCount; ++s) {
                uint64_t val = (tsi && s < tsi->signalSemaphoreValueCount && tsi->pSignalSemaphoreValues) ? tsi->pSignalSemaphoreValues[s] : 0ULL;
                ss2.back().push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, S.pSignalSemaphores[s], val, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0u});
            }
            s2[i] = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0u,
                     (uint32_t)ws2.back().size(), ws2.back().empty() ? nullptr : ws2.back().data(),
                     (uint32_t)cb2.back().size(), cb2.back().empty() ? nullptr : cb2.back().data(),
                     (uint32_t)ss2.back().size(), ss2.back().empty() ? nullptr : ss2.back().data()};
        }
        VkResult r = sm_dag_execute_submit2(q, submitCount, s2.data(), fence);
        if (r == VK_SUCCESS) {
            VkSemaphore tl_s = VK_NULL_HANDLE; uint64_t tl_v = 0ull;
            for (uint32_t si = submitCount; si > 0u && !tl_s; --si) {
                const auto& sb = s2[si - 1u];
                for (uint32_t k = 0u; k < sb.signalSemaphoreInfoCount && sb.pSignalSemaphoreInfos; ++k) {
                    if (sb.pSignalSemaphoreInfos[k].semaphore && sb.pSignalSemaphoreInfos[k].value > 0ull) {
                        tl_s = sb.pSignalSemaphoreInfos[k].semaphore; tl_v = sb.pSignalSemaphoreInfos[k].value;
                    }
                }
            }
            sm_rings_record_submit(q->dev, q, fence, tl_s, tl_v);
        }
        if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
        sm_xray_on_submit(q);
        return r;
    }
    if (has_cluster_segs) {
        std::lock_guard<std::mutex> qlk(q->mtx);
        VkResult r = VK_SUCCESS;
        for (uint32_t i = 0; i < submitCount; ++i) {
            const auto& S = pSubmits[i];
            std::vector<VkSemaphore> cur_waits(S.pWaitSemaphores, S.pWaitSemaphores + S.waitSemaphoreCount);
            std::vector<VkPipelineStageFlags> cur_stages;
            cur_stages.reserve(S.waitSemaphoreCount);
            for (uint32_t w = 0; w < S.waitSemaphoreCount; ++w)
                cur_stages.push_back(S.pWaitDstStageMask ? sanitize_stage_mask(S.pWaitDstStageMask[w]) : (VkPipelineStageFlags)VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            for (uint32_t j = 0; j < S.commandBufferCount; ++j) {
                auto* scb = reinterpret_cast<SmCommandBuffer*>(S.pCommandBuffers[j]);
                for (const auto& seg : scb->cluster_segs) {
                    VkSemaphore cu_done = VK_NULL_HANDLE;
                    if (!sm_hopper_cluster_exec_supertile_bin_fine(
                            q->dev, q->real_q, seg.pre_cb,
                            seg.cu_tris_ptr, seg.cu_vis_ptr, seg.cu_depth_ptr, seg.cu_hiz_ptr,
                            seg.total_tris, seg.W, seg.H, seg.tx, seg.ty,
                            seg.fine_flags, seg.fine_flags2, seg.min_db, seg.max_db,
                            &cu_done, (uint32_t)cur_waits.size(),
                            cur_waits.empty() ? nullptr : cur_waits.data(),
                            cur_stages.empty() ? nullptr : cur_stages.data())) {
                        return VK_ERROR_DEVICE_LOST;
                    }
                    cur_waits.clear(); cur_stages.clear();
                    if (cu_done != VK_NULL_HANDLE) {
                        cur_waits.push_back(cu_done);
                        cur_stages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    }
                }
                bool is_last_cb = (j + 1u == S.commandBufferCount);
                bool is_last_sub = (i + 1u == submitCount);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr,
                                (uint32_t)cur_waits.size(),
                                cur_waits.empty() ? nullptr : cur_waits.data(),
                                cur_stages.empty() ? nullptr : cur_stages.data(),
                                1, &scb->real_cb,
                                is_last_cb ? S.signalSemaphoreCount : 0u,
                                is_last_cb ? S.pSignalSemaphores : nullptr};
                r = q->dev->fn.QueueSubmit(q->real_q, 1, &si, (is_last_cb && is_last_sub) ? fence : VK_NULL_HANDLE);
                if (r != VK_SUCCESS) return r;
                cur_waits.clear(); cur_stages.clear();
            }
            if (S.commandBufferCount == 0u) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr,
                                (uint32_t)cur_waits.size(),
                                cur_waits.empty() ? nullptr : cur_waits.data(),
                                cur_stages.empty() ? nullptr : cur_stages.data(),
                                0, nullptr, S.signalSemaphoreCount, S.pSignalSemaphores};
                r = q->dev->fn.QueueSubmit(q->real_q, 1, &si, (i + 1u == submitCount) ? fence : VK_NULL_HANDLE);
                if (r != VK_SUCCESS) return r;
            }
        }
        if (r == VK_SUCCESS) sm_rings_record_submit(q->dev, q, fence, VK_NULL_HANDLE, 0ull);
        if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
        return r;
    }
    std::vector<VkSubmitInfo> mod(submitCount);
    std::vector<std::vector<VkCommandBuffer>> cbs(submitCount);
    std::vector<std::vector<VkPipelineStageFlags>> stages(submitCount);
    for (uint32_t i = 0; i < submitCount; ++i) {
        mod[i] = pSubmits[i];
        cbs[i].resize(pSubmits[i].commandBufferCount);
        for (uint32_t j = 0; j < pSubmits[i].commandBufferCount; ++j)
            cbs[i][j] = reinterpret_cast<SmCommandBuffer*>(pSubmits[i].pCommandBuffers[j])->real_cb;
        mod[i].pCommandBuffers = cbs[i].data();
        if (pSubmits[i].waitSemaphoreCount && pSubmits[i].pWaitDstStageMask) {
            stages[i].resize(pSubmits[i].waitSemaphoreCount);
            for (uint32_t j = 0; j < pSubmits[i].waitSemaphoreCount; ++j)
                stages[i][j] = sanitize_stage_mask(pSubmits[i].pWaitDstStageMask[j]);
            mod[i].pWaitDstStageMask = stages[i].data();
        }
    }
    if (__builtin_expect(sm_config().ring_strict && sm_rings_any_overflow(q->dev), 0)) {
        sm_rings_print_summary(q->dev);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkResult r;
    {
        std::lock_guard<std::mutex> qlk(q->mtx);
        r = q->dev->fn.QueueSubmit(q->real_q, submitCount, mod.data(), fence);
    }
    if (r == VK_SUCCESS) {
        VkSemaphore tl_s = VK_NULL_HANDLE; uint64_t tl_v = 0ull;
        for (uint32_t si = submitCount; si > 0u && !tl_s; --si) {
            const auto& sb = pSubmits[si - 1u];
            if (!sb.signalSemaphoreCount || !sb.pSignalSemaphores) continue;
            for (const auto* pn = reinterpret_cast<const VkBaseInStructure*>(sb.pNext); pn; pn = pn->pNext) {
                if (pn->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    const auto* tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(pn);
                    for (uint32_t k = 0u; k < sb.signalSemaphoreCount && k < tsi->signalSemaphoreValueCount && tsi->pSignalSemaphoreValues; ++k) {
                        if (sb.pSignalSemaphores[k] && tsi->pSignalSemaphoreValues[k] > 0ull) {
                            tl_s = sb.pSignalSemaphores[k]; tl_v = tsi->pSignalSemaphoreValues[k];
                        }
                    }
                    break;
                }
            }
        }
        sm_rings_record_submit(q->dev, q, fence, tl_s, tl_v);
    }
    if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
    sm_xray_on_submit(q);
    SM_TRACE("QueueSubmit(n=%u, fence=%p) -> %d", submitCount, (void*)fence, (int)r);
    if (r == VK_ERROR_DEVICE_LOST) { q->dev->device_lost.store(true, std::memory_order_release); sm_dump_device_fault(q->dev, q, "QueueSubmit", r); }
    if (r != VK_SUCCESS) fprintf(stderr, "[SmRast] ERROR: QueueSubmit returned %d\n", (int)r);
    return r;
}

// =============================================================================
// Memory, Buffer, Image, ImageView, Sampler (Native H20 HBM3 + TMUs!)
// =============================================================================
static inline uint32_t sm_next_idx_cache_epoch(SmDevice* dev) {
    uint32_t g = dev->idx_cache_epoch.fetch_add(1, std::memory_order_relaxed) & 0x7FFFFFFFu;
    if (g == 0u) g = dev->idx_cache_epoch.fetch_add(1, std::memory_order_relaxed) & 0x7FFFFFFFu;
    return g ? g : 1u;
}
static inline void sm_publish_idx_snap(SmDevice* dev, SmBuffer* sb) {
    if (!dev || !sb || !dev->rast.idx_snap_ptr) return;
    while (sb->idx_snap_lock.test_and_set(std::memory_order_acquire)) {}
    if (!sb->idx_cache_eligible.load(std::memory_order_acquire)) {
        sb->idx_snap_slot.store(0u, std::memory_order_release);
        sb->idx_snap_lock.clear(std::memory_order_release);
        return;
    }
    uint32_t slot = (dev->rast.idx_snap_cursor.fetch_add(1u, std::memory_order_relaxed) % (SmRasterEngine::IDX_SNAP_SLOTS - 1u)) + 1u;
    uint32_t* dst = dev->rast.idx_snap_ptr + (size_t)slot * 64u;
    uint64_t dis = sb->idx_chunk_disabled_mask.load(std::memory_order_acquire);
    uint32_t tmp[64];
    for (uint32_t c = 0u; c < 64u; ++c) {
        tmp[c] = ((dis & (1ULL << c)) != 0ULL) ? 0u : (sb->idx_chunk_gen[c].load(std::memory_order_acquire) & 0x7FFFFFFFu);
    }
    memcpy(dst, tmp, sizeof(tmp));
    sb->idx_snap_slot.store(slot, std::memory_order_release);
    sb->idx_snap_lock.clear(std::memory_order_release);
}

static inline void sm_idx_chunk_bounds(const SmBuffer* sb, VkDeviceSize off, VkDeviceSize rng, uint32_t& c0, uint32_t& c1) {
    if (!sb || sb->size == 0 || rng == 0) { c0 = 1u; c1 = 0u; return; }
    uint32_t sh = sb->idx_chunk_shift;
    if (off >= sb->size) { c0 = 63u; c1 = 63u; return; }
    c0 = (uint32_t)std::min<uint64_t>(off >> sh, 63ULL);
    if (rng == VK_WHOLE_SIZE || rng >= sb->size - off) { c1 = 63u; return; }
    VkDeviceSize end = off + rng;
    c1 = (uint32_t)std::min<uint64_t>((end - 1ULL) >> sh, 63ULL);
}
void sm_bump_idx_cache_gen_range(SmDevice* dev, SmBuffer* sb, VkDeviceSize off, VkDeviceSize rng) {
    if (!sb || !sb->idx_cache_eligible.load(std::memory_order_relaxed)) return;
    uint32_t ep = sm_next_idx_cache_epoch(dev);
    uint32_t c0 = 0u, c1 = 63u;
    sm_idx_chunk_bounds(sb, off, rng, c0, c1);
    for (uint32_t c = c0; c <= c1; ++c) sb->idx_chunk_gen[c].store(ep, std::memory_order_release);
    if (c0 == 0u && c1 == 63u) sb->idx_cache_gen.store(ep, std::memory_order_release);
    sm_publish_idx_snap(dev, sb);
}
void sm_bump_idx_cache_gen(SmDevice* dev, SmBuffer* sb, SmCommandBuffer* /*scb*/) {
    sm_bump_idx_cache_gen_range(dev, sb, 0, VK_WHOLE_SIZE);
}
void sm_disable_idx_cache(SmDevice* dev, SmBuffer* sb, const char* /*why*/, VkDeviceSize off, VkDeviceSize rng) {
    if (!sb) return;
    if (rng != 0 && rng != VK_WHOLE_SIZE && sb->size > 0 && sb->idx_cache_eligible.load(std::memory_order_acquire)) {
        uint32_t c0 = 1u, c1 = 0u;
        sm_idx_chunk_bounds(sb, off, rng, c0, c1);
        if (c0 <= c1) {
            uint32_t cnt = c1 - c0 + 1u;
            uint64_t m = (cnt >= 64u) ? ~0ULL : (((1ULL << cnt) - 1ULL) << c0);
            uint64_t prev = sb->idx_chunk_disabled_mask.fetch_or(m, std::memory_order_acq_rel);
            if ((prev | m) == ~0ULL) {
                sb->idx_cache_eligible.store(false, std::memory_order_release);
                sb->idx_cache_gen.store(0u, std::memory_order_release);
            }
            sm_publish_idx_snap(dev, sb);
            return;
        }
    }
    sb->idx_chunk_disabled_mask.store(~0ULL, std::memory_order_release);
    if (sb->idx_cache_eligible.exchange(false, std::memory_order_acq_rel)) {
        sb->idx_cache_gen.store(0u, std::memory_order_release);
    }
    sb->idx_snap_slot.store(0u, std::memory_order_release);
}
uint32_t sm_query_idx_cache_gen(SmDevice* dev, const SmCommandBuffer* scb, const SmPipeline* pipe,
                                              const SmBuffer* sb, VkDeviceSize off, VkDeviceSize rng) {
    if (!sb || !scb->one_time_submit || !sb->idx_cache_eligible.load(std::memory_order_acquire) || pipe->bda_write_mode != 0u)
        return 0u;
    uint32_t c0 = 1u, c1 = 0u;
    sm_idx_chunk_bounds(sb, off, rng, c0, c1);
    if (c0 > c1) return 0u;
    uint32_t cnt = c1 - c0 + 1u;
    uint64_t m = (cnt >= 64u) ? ~0ULL : (((1ULL << cnt) - 1ULL) << c0);
    if ((sb->idx_chunk_disabled_mask.load(std::memory_order_acquire) & m) != 0ULL) return 0u;
    uint32_t ic_gen = 0u;
    if (c0 == c1) {
        ic_gen = sb->idx_chunk_gen[c0].load(std::memory_order_acquire) & 0x7FFFFFFFu;
    } else {
        uint32_t h = 2166136261u;
        for (uint32_t c = c0; c <= c1; ++c) {
            uint32_t g = sb->idx_chunk_gen[c].load(std::memory_order_acquire);
            if (g == 0u) return 0u;
            h = (h ^ g) * 16777619u;
        }
        ic_gen = h & 0x7FFFFFFFu;
        if (ic_gen == 0u) ic_gen = 1u;
    }
    if (ic_gen != 0u && sb->app_bda_queried.load(std::memory_order_acquire)) {
        uint32_t be = dev->bda_write_epoch.load(std::memory_order_acquire);
        ic_gen = ((ic_gen * 0x9E3779B1u) ^ (be * 0x85EBCA6Bu)) & 0x7FFFFFFFu;
        if (ic_gen == 0u) ic_gen = 1u;
    }
    return ic_gen;
}
uint32_t sm_query_idx_cache_gen_indirect(SmDevice* dev, const SmCommandBuffer* scb, const SmPipeline* pipe,
                                                       const SmBuffer* sb, VkDeviceSize off, uint32_t& out_bda_epoch) {
    out_bda_epoch = 0u;
    if (!sb || !scb->one_time_submit || !sb->idx_cache_eligible.load(std::memory_order_acquire) || pipe->bda_write_mode != 0u)
        return 0u;
    static const bool kNoIdxSnap = (sm_config().no_idx_snap);
    if (!kNoIdxSnap && dev->hopper.ready && dev->hopper.fn_fused_ip && dev->rast.idx_snap_bda != 0ULL) {
        uint32_t snap = sb->idx_snap_slot.load(std::memory_order_acquire);
        if (snap != 0u) {
            if (sb->app_bda_queried.load(std::memory_order_acquire)) {
                uint32_t be = dev->bda_write_epoch.load(std::memory_order_acquire);
                out_bda_epoch = (be == 0u) ? 1u : be;
            }
            return 0x80000000u | ((snap & 0x3FFFu) << 6u) | (sb->idx_chunk_shift & 0x3Fu);
        }
    }
    return sm_query_idx_cache_gen(dev, scb, pipe, sb, off, VK_WHOLE_SIZE);
}
static inline void sm_record_mem_props(SmDevice* dev, const VkMemoryAllocateInfo* a, VkDeviceMemory m,
                                       uint32_t alloc_flags = 0u, VkImage orig_ded_img = VK_NULL_HANDLE, VkBuffer orig_ded_buf = VK_NULL_HANDLE) {
    if (!dev || !dev->pd || !a || m == VK_NULL_HANDLE) return;
    VkMemoryPropertyFlags pf = 0;
    if (a->memoryTypeIndex < dev->pd->mem_props.memoryTypeCount) {
        pf = dev->pd->mem_props.memoryTypes[a->memoryTypeIndex].propertyFlags;
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->mem_props_map[m] = pf;
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0)) {
        uint64_t oca = 0ULL;
        if (dev->has_bda_cr && (alloc_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) &&
            dev->fn.GetDeviceMemoryOpaqueCaptureAddress) {
            VkDeviceMemoryOpaqueCaptureAddressInfo oai{VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO, nullptr, m};
            oca = dev->fn.GetDeviceMemoryOpaqueCaptureAddress(dev->real_dev, &oai);
        }
        sm_calllog_on_alloc_memory(m, a->allocationSize, a->memoryTypeIndex,
            (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? 1u : 0u,
            alloc_flags, oca, orig_ded_img, orig_ded_buf);
    }
}

static inline uint32_t sm_calllog_upgrade_host_cached_mti(SmDevice* dev, uint32_t mti, bool /*is_image_dedicated*/) {
    if (!g_sm_calllog_enabled || !dev || !dev->pd) return mti;
    const auto& mp = dev->pd->mem_props;
    if (mti >= mp.memoryTypeCount) return mti;
    VkMemoryPropertyFlags pf = mp.memoryTypes[mti].propertyFlags;
    if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !(pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((mp.memoryTypes[i].propertyFlags & want) == want) return i;
        }
    }
    return mti;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_AllocateMemory(VkDevice d, const VkMemoryAllocateInfo* a, const VkAllocationCallbacks* c, VkDeviceMemory* m) {
    if (!d || !m) return VK_ERROR_INITIALIZATION_FAILED;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!a) return dev->fn.AllocateMemory(dev->real_dev, a, c, m);
    if (!a->pNext) {
        VkMemoryAllocateInfo mai = *a;
        mai.memoryTypeIndex = sm_calllog_upgrade_host_cached_mti(dev, mai.memoryTypeIndex, false);
        if (!dev->has_bda) {
            VkResult r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
            if (r == VK_SUCCESS && m) sm_record_mem_props(dev, &mai, *m);
            return r;
        }
        VkMemoryAllocateFlags af = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        if (g_sm_calllog_enabled && dev->has_bda_cr) af |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, af, 0};
        mai.pNext = &afi;
        if (mai.allocationSize > 0 && (mai.allocationSize & 0xFFFFULL) != 0)
            mai.allocationSize = (mai.allocationSize + 0xFFFFULL) & ~0xFFFFULL;
        VkResult r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
        if (r != VK_SUCCESS && (afi.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
            afi.flags &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
            r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
        }
        if (r != VK_SUCCESS) {
            // Retry without synthetically injected BDA flag (e.g. image-only memory types or driver 535 strict checks)
            VkMemoryAllocateInfo mai_plain = *a;
            mai_plain.memoryTypeIndex = sm_calllog_upgrade_host_cached_mti(dev, mai_plain.memoryTypeIndex, false);
            r = dev->fn.AllocateMemory(dev->real_dev, &mai_plain, c, m);
            if (r != VK_SUCCESS && mai_plain.memoryTypeIndex != a->memoryTypeIndex) {
                mai_plain.memoryTypeIndex = a->memoryTypeIndex;
                r = dev->fn.AllocateMemory(dev->real_dev, &mai_plain, c, m);
            }
            if (r != VK_SUCCESS) {
                fprintf(stderr, "[SmRast] WARN: AllocateMemory(no-pNext) failed r=%d sz=%llu mti=%u\n",
                        (int)r, (unsigned long long)mai_plain.allocationSize, mai_plain.memoryTypeIndex);
            }
            if (r == VK_SUCCESS && m) sm_record_mem_props(dev, &mai_plain, *m);
            return r;
        }
        if (r == VK_SUCCESS && m) sm_record_mem_props(dev, &mai, *m, afi.flags);
        return r;
    }
    // Unwrap VkMemoryDedicatedAllocateInfo (SmImage*/SmBuffer* -> real Vulkan handle, and omit for linear_aliased
    // images whose VkDeviceMemory is private/dedicated!) and ensure BDA flag is set on non-import allocations.
    bool has_bda = false;
    bool has_imp = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) {
            if (reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(n)->flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)
                has_bda = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
            has_imp = true;
        }
    }
    const bool orig_has_bda = has_bda;
    VkMemoryAllocateInfo mai = *a;
    VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    VkMemoryPriorityAllocateInfoEXT prio{VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT};
    VkMemoryOpaqueCaptureAddressAllocateInfo oca{VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO};
    VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    bool use_dai = false, use_afi = false, use_prio = false, use_oca = false, use_exp = false, use_imp = false;
    bool dai_was_image = false;
    VkImage orig_ded_img = VK_NULL_HANDLE;
    VkBuffer orig_ded_buf = VK_NULL_HANDLE;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) {
            dai = *reinterpret_cast<const VkMemoryDedicatedAllocateInfo*>(n);
            dai.pNext = nullptr;
            orig_ded_img = dai.image;
            orig_ded_buf = dai.buffer;
            bool skip_dai = false;
            if (dai.image != VK_NULL_HANDLE) {
                dai_was_image = true;
                auto* si = from_h<SmImage>(dai.image);
                if (si && (si->linear_aliased || si->msaa_scale > 1u)) {
                    skip_dai = true;
                } else {
                    dai.image = si ? si->real_img : VK_NULL_HANDLE;
                }
            }
            if (dai.buffer != VK_NULL_HANDLE) {
                auto* sb = from_h<SmBuffer>(dai.buffer);
                dai.buffer = sb ? sb->real_buf : VK_NULL_HANDLE;
            }
            if (!skip_dai && (dai.image != VK_NULL_HANDLE || dai.buffer != VK_NULL_HANDLE)) use_dai = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) {
            afi = *reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(n); afi.pNext = nullptr; use_afi = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT) {
            prio = *reinterpret_cast<const VkMemoryPriorityAllocateInfoEXT*>(n); prio.pNext = nullptr; use_prio = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO) {
            oca = *reinterpret_cast<const VkMemoryOpaqueCaptureAddressAllocateInfo*>(n); oca.pNext = nullptr; use_oca = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO) {
            exp = *reinterpret_cast<const VkExportMemoryAllocateInfo*>(n); exp.pNext = nullptr; use_exp = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
            imp = *reinterpret_cast<const VkImportMemoryFdInfoKHR*>(n); imp.pNext = nullptr; use_imp = true;
        }
    }
    bool injected_bda = false;
    if (dev->has_bda && !has_imp && !dai_was_image && !(use_dai && dai.image != VK_NULL_HANDLE)) {
        if (!(afi.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)) injected_bda = true;
        afi.flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        use_afi = true;
        has_bda = true;
    }
    if (g_sm_calllog_enabled && dev->has_bda_cr && has_bda && !has_imp && !use_oca) {
        afi.flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        use_afi = true;
    }
    // P0-2: Dedicated images and non-capture non-OCA replay allocations MUST NOT carry CAPTURE_REPLAY_BIT,
    // otherwise stripping dai for linear_aliased images causes NVIDIA to place them in the 0xe000000000+ CR
    // aperture, colliding with subsequent OCA allocs and poisoning heap0 >=16MB allocations to r=-2!
    if (!use_oca && (dai_was_image || !g_sm_calllog_enabled) &&
        (afi.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
        afi.flags &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        if (afi.flags == 0u && afi.deviceMask == 0u) use_afi = false;
    }
    if (has_bda && !use_dai && mai.allocationSize > 0 && (mai.allocationSize & 0xFFFFULL) != 0) {
        mai.allocationSize = (mai.allocationSize + 0xFFFFULL) & ~0xFFFFULL;
    }
    auto rebuild_pnext = [&](bool inc_dai, bool inc_afi, bool inc_oca) {
        mai.pNext = nullptr;
        auto link_m = [&](void* s) {
            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(mai.pNext));
            mai.pNext = s;
        };
        if (inc_dai)  link_m(&dai);
        if (inc_afi)  link_m(&afi);
        if (use_prio) link_m(&prio);
        if (inc_oca)  link_m(&oca);
        if (use_exp)  link_m(&exp);
        if (use_imp)  link_m(&imp);
    };
    rebuild_pnext(use_dai, use_afi, use_oca);
    uint32_t orig_mti = mai.memoryTypeIndex;
    mai.memoryTypeIndex = sm_calllog_upgrade_host_cached_mti(dev, orig_mti, (use_dai && dai.image != VK_NULL_HANDLE));
    VkResult r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    if (r != VK_SUCCESS && mai.memoryTypeIndex != orig_mti) {
        mai.memoryTypeIndex = orig_mti;
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    }
    if (r != VK_SUCCESS && injected_bda) {
        afi.flags &= ~(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT | VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT);
        bool keep_afi = (afi.flags != 0 || afi.deviceMask != 0);
        mai.allocationSize = a->allocationSize;
        rebuild_pnext(use_dai, keep_afi, use_oca);
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    }
    if (r != VK_SUCCESS && use_dai && dai.image != VK_NULL_HANDLE) {
        // If real_img dedicated allocation requirements shifted (e.g. OPTIMAL direct_storage vs driver 535),
        // retry as non-dedicated allocation of at least real_img's size.
        VkMemoryRequirements imr{};
        dev->fn.GetImageMemoryRequirements(dev->real_dev, dai.image, &imr);
        if (imr.size > mai.allocationSize) mai.allocationSize = imr.size;
        use_dai = false; orig_ded_img = VK_NULL_HANDLE; orig_ded_buf = VK_NULL_HANDLE;
        rebuild_pnext(false, orig_has_bda ? use_afi : false, use_oca);
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    }
    static std::atomic<uint64_t> g_alloc_cnt{0}, g_alloc_bytes{0};
    if (r != VK_SUCCESS && (use_oca || (afi.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT))) {
        afi.flags &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        bool keep_afi = (afi.flags != 0 || afi.deviceMask != 0);
        rebuild_pnext(use_dai, keep_afi, false);
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
        if (r != VK_SUCCESS && use_dai) {
            use_dai = false; orig_ded_img = VK_NULL_HANDLE; orig_ded_buf = VK_NULL_HANDLE;
            rebuild_pnext(false, keep_afi, false);
            r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
        }
    }
    if (r != VK_SUCCESS && use_prio) {
        use_prio = false;
        use_dai = false; orig_ded_img = VK_NULL_HANDLE; orig_ded_buf = VK_NULL_HANDLE;
        bool keep_afi = (afi.flags != 0 || afi.deviceMask != 0);
        rebuild_pnext(false, keep_afi, false);
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    }
    if (r != VK_SUCCESS) {
        VkMemoryAllocateInfo bare = *a;
        bare.pNext = nullptr;
        VkResult rb = dev->fn.AllocateMemory(dev->real_dev, &bare, c, m);
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
        if (dev->pd && dev->pd->inst && dev->pd->inst->fn.GetPhysicalDeviceMemoryProperties2)
            dev->pd->inst->fn.GetPhysicalDeviceMemoryProperties2(dev->pd->real_pd, &mp2);
        VkMemoryAllocateInfo bare2 = bare; bare2.memoryTypeIndex = 2;
        VkDeviceMemory m2 = VK_NULL_HANDLE;
        VkResult rb2 = (rb != VK_SUCCESS) ? dev->fn.AllocateMemory(dev->real_dev, &bare2, c, &m2) : VK_SUCCESS;
        if (m2) dev->fn.FreeMemory(dev->real_dev, m2, c);
        fprintf(stderr, "[SmRast] WARN: AllocateMemory failed r=%d bare_r=%d bare_mt2_r=%d sz=%llu mti=%u(a_mti=%u) dai=%d afi=%d(fl=0x%x) oca=%d ok_cnt=%llu ok_MB=%llu heap0_use=%lluMB/%lluMB heap1_use=%lluMB/%lluMB\n",
                (int)r, (int)rb, (int)rb2, (unsigned long long)mai.allocationSize, mai.memoryTypeIndex, a->memoryTypeIndex,
                (int)use_dai, (int)use_afi, (unsigned)afi.flags, (int)use_oca,
                (unsigned long long)g_alloc_cnt.load(), (unsigned long long)(g_alloc_bytes.load() >> 20),
                (unsigned long long)(mb.heapUsage[0] >> 20), (unsigned long long)(mb.heapBudget[0] >> 20),
                (unsigned long long)(mb.heapUsage[1] >> 20), (unsigned long long)(mb.heapBudget[1] >> 20));
        if (rb == VK_SUCCESS) { r = rb; mai = bare; afi.flags = 0u; orig_ded_img = VK_NULL_HANDLE; orig_ded_buf = VK_NULL_HANDLE; }
    }
    if (r == VK_SUCCESS && m) {
        g_alloc_cnt.fetch_add(1, std::memory_order_relaxed);
        g_alloc_bytes.fetch_add(mai.allocationSize, std::memory_order_relaxed);
        sm_record_mem_props(dev, &mai, *m, use_afi ? afi.flags : 0u, orig_ded_img, orig_ded_buf);
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL sm_FreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* c) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (__builtin_expect(g_sm_calllog_enabled, 0) && m != VK_NULL_HANDLE) sm_calllog_on_free_memory(m);
    if (m != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->mem_props_map.erase(m);
        dev->mem_mapped_map.erase(m);
        if (!dev->bda_queried_ranges.empty()) {
            dev->bda_queried_ranges.erase(
                std::remove_if(dev->bda_queried_ranges.begin(), dev->bda_queried_ranges.end(),
                               [m](const SmDevice::SmMemRange& r) { return r.mem == m; }),
                dev->bda_queried_ranges.end());
        }
    }
    dev->fn.FreeMemory(dev->real_dev, m, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_MapMemory(VkDevice d, VkDeviceMemory m, VkDeviceSize o, VkDeviceSize s, VkMemoryMapFlags f, void** p) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkResult r = dev->fn.MapMemory(dev->real_dev, m, o, s, f, p);
    if (r == VK_SUCCESS && p && *p) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->mem_mapped_map[m] = {*p, o};
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0) && r == VK_SUCCESS && p && *p) sm_calllog_on_map_memory(m, *p, o, s);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL sm_UnmapMemory(VkDevice d, VkDeviceMemory m) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_unmap_memory(m);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->mem_mapped_map.erase(m);
    }
    dev->fn.UnmapMemory(dev->real_dev, m);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_FlushMappedMemoryRanges(VkDevice d, uint32_t n, const VkMappedMemoryRange* r) {
    return reinterpret_cast<SmDevice*>(d)->fn.FlushMappedMemoryRanges(reinterpret_cast<SmDevice*>(d)->real_dev, n, r);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_InvalidateMappedMemoryRanges(VkDevice d, uint32_t n, const VkMappedMemoryRange* r) {
    return reinterpret_cast<SmDevice*>(d)->fn.InvalidateMappedMemoryRanges(reinterpret_cast<SmDevice*>(d)->real_dev, n, r);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateBuffer(VkDevice d, const VkBufferCreateInfo* ci, const VkAllocationCallbacks*, VkBuffer* out) {
    if (!d || !ci || !out) return VK_ERROR_INITIALIZATION_FAILED;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkBufferCreateInfo bci = *ci;
    bool has_usage2 = false;
    VkExternalMemoryBufferCreateInfo ext_mem_copy{};
    bool has_ext_mem = false;
    VkBufferOpaqueCaptureAddressCreateInfo oca_copy{};
    bool has_oca = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            bci.usage |= (VkBufferUsageFlags)reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n)->usage;
            has_usage2 = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO) {
            ext_mem_copy = *reinterpret_cast<const VkExternalMemoryBufferCreateInfo*>(n);
            ext_mem_copy.pNext = nullptr;
            has_ext_mem = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO) {
            oca_copy = *reinterpret_cast<const VkBufferOpaqueCaptureAddressCreateInfo*>(n);
            oca_copy.pNext = nullptr;
            has_oca = true;
        }
    }
    if (has_usage2) {
        const void* rebuilt = nullptr;
        if (has_oca)     { oca_copy.pNext = rebuilt;     rebuilt = &oca_copy; }
        if (has_ext_mem) { ext_mem_copy.pNext = rebuilt; rebuilt = &ext_mem_copy; }
        bci.pNext = rebuilt;
    }
    VkBufferUsageFlags app_usage = bci.usage;
    // Every vertex/index/uniform buffer must also be readable as a STORAGE_BUFFER (+ BDA for Bindless UBO Mega-Batching!)
    // Strip emulated RT buffer usage bits before forwarding to compute-only backend device!
    bci.usage &= ~(VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                   VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
                   VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT |
                   VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT);
    bci.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (dev->has_bda) bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    // Pad physical VkBuffer size to 16-byte alignment (while preserving logical sb->size = ci->size)
    // so 32-bit BDA fetches of 8-bit/16-bit index buffers (e.g. 6-byte u16 or 3-byte u8 buffers) can NEVER read OOB!
    if (bci.size > 0 && bci.size <= (UINT64_MAX - 15ULL)) {
        VkDeviceSize padded = (bci.size + 15ULL) & ~15ULL;
        VkDeviceSize max_bsz = dev->pd->props.limits.maxStorageBufferRange;
        if (max_bsz == 0 || padded <= max_bsz || bci.size < 4096ULL) bci.size = padded;
    }
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bci.queueFamilyIndexCount = 0; bci.pQueueFamilyIndices = nullptr;
    if (g_sm_calllog_enabled && dev->has_bda_cr && (bci.flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) != 0u &&
        (bci.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u) {
        bci.flags |= VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
    }
    VkBuffer rb = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &rb);
    if (r != VK_SUCCESS && (bci.flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) != 0u &&
        (ci->flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) == 0u) {
        bci.flags &= ~VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        r = dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &rb);
    }
    if (r != VK_SUCCESS) return r;
    auto* sb = new (std::nothrow) SmBuffer();
    if (!sb) {
        dev->fn.DestroyBuffer(dev->real_dev, rb, nullptr);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    sb->real_buf = rb;
    sb->size = ci->size;
    sb->usage = bci.usage;
    sb->bda_addr = 0;
    uint64_t buf_oca = 0ULL;
    if ((ci->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) != 0u &&
        dev->has_bda && (bci.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
        VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, rb};
        sb->bda_addr = dev->fn.GetBufferDeviceAddress(dev->real_dev, &ai);
        if ((bci.flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) != 0u && dev->fn.GetBufferOpaqueCaptureAddress) {
            buf_oca = dev->fn.GetBufferOpaqueCaptureAddress(dev->real_dev, &ai);
        }
        if (buf_oca == 0ULL && (bci.flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) != 0u)
            buf_oca = sb->bda_addr;
    }
    sb->app_usage = app_usage;
    sb->res_id = dev->next_res_id.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->live_buf_id[rb] = sb->res_id;
    }
    *out = to_h<VkBuffer>(sb);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_buffer(*out, ci, app_usage, buf_oca);
    return VK_SUCCESS;
}
void sm_invalidate_ds_caches(SmDevice* dev) {
    std::unique_lock<std::shared_mutex> dlk(dev->rast.ds_pool_mtx);
    dev->rast.vs_ds_cache.clear();
    dev->rast.gs_ds_cache.clear();
    dev->rast.fs_ds_cache.clear();
    dev->rast.bin_ds_cache.clear();
    dev->rast.fine_ds_cache.clear();
    dev->rast.dep_ds_cache.clear();
    dev->rast.hiz_ds_cache.clear();
    dev->rast.ind_prep_ds_cache.clear();
    dev->rast.img_sync_ds_cache.clear();
    dev->rast.ds_cache_gen.fetch_add(1, std::memory_order_release);
}
uint64_t sm_hash_bufs(const VkBuffer* b, uint32_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t v = (uint64_t)(uintptr_t)b[i];
        h ^= v; h *= 1099511628211ULL;
        h ^= (v >> 32); h *= 1099511628211ULL;
    }
    return h;
}
uint64_t sm_ds_bind_key(VkDescriptorSet ds, uint32_t binding) {
    return ((uint64_t)(uintptr_t)ds * 11400714819323198485ULL) ^ ((uint64_t)binding * 0x9E3779B97F4A7C15ULL);
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks*) {
    if (!b) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_BUF, (uint64_t)(uintptr_t)b);
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(b);
    sm_invalidate_ds_caches(dev);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        // v2.0 O(1) resource invalidation (zero O(N) scan of ds_res_bindings / ds_dyn_ubo_bindings / buf_view_map!)
        dev->live_buf_id.erase(sb->real_buf);
        for (VkBufferView bv : sb->live_bviews) {
            dev->buf_view_meta.erase(bv);
            if (dev->rast.has_bindless_tbuf) {
                uint32_t bh = (uint32_t)((((uintptr_t)bv >> 4) * 2654435761u) & 63u);
                if (dev->tbuf_bl_cache[bh].bv == bv) { dev->tbuf_bl_cache[bh].bv = VK_NULL_HANDLE; dev->tbuf_bl_cache[bh].slot = 0u; }
                for (int k = 0; k < 3; ++k) {
                    auto tit = dev->rast.bl_tbuf_map[k].find(bv);
                    if (tit != dev->rast.bl_tbuf_map[k].end()) {
                        if (tit->second != 0u) dev->rast.bl_tbuf_free[k].push_back(tit->second);
                        dev->rast.bl_tbuf_map[k].erase(tit);
                    }
                }
            }
        }
        sb->live_bviews.clear();
        dev->idx_cache_bufs.erase(std::remove(dev->idx_cache_bufs.begin(), dev->idx_cache_bufs.end(), sb), dev->idx_cache_bufs.end());
        dev->ds_res_gen.fetch_add(1, std::memory_order_release);
        dev->ds_destroy_gen.fetch_add(1, std::memory_order_release);
        dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
    }
    if (__builtin_expect(g_sm_dev_fault_en, 0)) sm_fault_bda_free(dev, sb->real_buf);
    dev->fn.DestroyBuffer(dev->real_dev, sb->real_buf, nullptr);
    delete sb;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetBufferMemoryRequirements(VkDevice d, VkBuffer b, VkMemoryRequirements* mr) {
    reinterpret_cast<SmDevice*>(d)->fn.GetBufferMemoryRequirements(reinterpret_cast<SmDevice*>(d)->real_dev, from_h<SmBuffer>(b)->real_buf, mr);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_BindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(b);
    VkResult r = dev->fn.BindBufferMemory(dev->real_dev, sb->real_buf, m, o);
    if (r == VK_SUCCESS) {
        if (dev->has_bda && (sb->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sb->real_buf};
            sb->bda_addr = dev->fn.GetBufferDeviceAddress(dev->real_dev, &ai);
            if (__builtin_expect(g_sm_dev_fault_en, 0) && sb->bda_addr) sm_fault_bda_track(dev, sb->real_buf, sb->bda_addr, sb->size, "SmBuf");
        }
        sb->bound_mem = m;
        sb->bound_off = o;
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_bind_buffer_mem(b, m, sb->usage, o, sb->size);
        sb->idx_cache_eligible.store(false, std::memory_order_relaxed);
        sb->idx_cache_gen.store(0u, std::memory_order_relaxed);
        sb->idx_chunk_disabled_mask.store(0ULL, std::memory_order_relaxed);
        {
            uint32_t sh = 12u;
            while (sh < 30u && sb->size > (64ULL << sh)) ++sh;
            sb->idx_chunk_shift = sh;
            for (uint32_t c = 0u; c < 64u; ++c) sb->idx_chunk_gen[c].store(0u, std::memory_order_relaxed);
        }
        // Any non-HOST_VISIBLE DEVICE_LOCAL buffer with INDEX_BUFFER_BIT starts eligible; runtime hooks
        // immediately disable caching on SSBO/storage-texel/XFB bindings and track exact memory-range BDA aliasing
        // so non-BDA static index buffers stay 100% L2-hot in the lock-free Seqlock index-scan cache!
        if ((sb->app_usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) != 0 && m != VK_NULL_HANDLE) {
            VkMemoryPropertyFlags pf = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            bool aliased_bda = sb->app_bda_queried.load(std::memory_order_acquire);
            {
                std::lock_guard<std::mutex> lk(dev->mtx);
                auto it = dev->mem_props_map.find(m);
                if (it != dev->mem_props_map.end()) pf = it->second;
                if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
                    const VkDeviceSize s0 = o, e0 = o + sb->size;
                    for (const auto& rr : dev->bda_queried_ranges) {
                        if (rr.mem == m && rr.start < e0 && s0 < rr.end) { aliased_bda = true; break; }
                    }
                    if (std::find(dev->idx_cache_bufs.begin(), dev->idx_cache_bufs.end(), sb) == dev->idx_cache_bufs.end())
                        dev->idx_cache_bufs.push_back(sb);
                }
            }
            if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
                if (aliased_bda) {
                    sb->app_bda_queried.store(true, std::memory_order_release);
                    dev->idx_cache_any_bda_queried.store(true, std::memory_order_release);
                }
                uint32_t init_ep = sm_next_idx_cache_epoch(dev);
                for (uint32_t c = 0u; c < 64u; ++c) sb->idx_chunk_gen[c].store(init_ep, std::memory_order_relaxed);
                sb->idx_cache_gen.store(init_ep, std::memory_order_release);
                sb->idx_cache_eligible.store(true, std::memory_order_release);
                sm_publish_idx_snap(dev, sb);
            }
        }
    }
    return r;
}

static VkFormatFeatureFlags sm_get_linear_fmt_feats(SmDevice* dev, VkFormat fmt) {
    uint32_t k = (uint32_t)fmt;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = dev->linear_fmt_feats.find(k);
        if (it != dev->linear_fmt_feats.end()) return it->second;
    }
    VkFormatProperties fp{};
    if (dev->pd && dev->pd->inst && dev->pd->inst->fn.GetPhysicalDeviceFormatProperties)
        dev->pd->inst->fn.GetPhysicalDeviceFormatProperties(dev->pd->real_pd, fmt, &fp);
    std::lock_guard<std::mutex> lk(dev->mtx);
    dev->linear_fmt_feats[k] = fp.linearTilingFeatures;
    return fp.linearTilingFeatures;
}

VkFormatFeatureFlags sm_get_optimal_fmt_feats(SmDevice* dev, VkFormat fmt) {
    uint32_t k = (uint32_t)fmt;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = dev->optimal_fmt_feats.find(k);
        if (it != dev->optimal_fmt_feats.end()) return it->second;
    }
    VkFormatProperties fp{};
    if (dev->pd && dev->pd->inst && dev->pd->inst->fn.GetPhysicalDeviceFormatProperties)
        dev->pd->inst->fn.GetPhysicalDeviceFormatProperties(dev->pd->real_pd, fmt, &fp);
    std::lock_guard<std::mutex> lk(dev->mtx);
    dev->optimal_fmt_feats[k] = fp.optimalTilingFeatures;
    return fp.optimalTilingFeatures;
}

bool sm_dx12_barrier_sync_enabled() {
    static const bool en = (!sm_config().no_dx12_barrier_sync);
    return en;
}

bool sm_is_direct_storage_fmt(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R8_SNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
            // Note: UINT/SINT formats require uimage2D/iimage2D (not float image2D) and must NOT
            // enter direct_storage_ok until integer imageStore descriptors are bound separately.
            return true;
        default:
            return false;
    }
}

VkFormat sm_raw_uint_sync_fmt(VkFormat fmt) {
    if (is_depth_format(fmt)) return VK_FORMAT_UNDEFINED;
    uint32_t eb = sm_format_exact_bpp(fmt);
    if (eb == 0u || eb != sm_format_bpp(fmt)) return VK_FORMAT_UNDEFINED;
    if (eb == 4u)  return VK_FORMAT_R32_UINT;
    if (eb == 8u)  return VK_FORMAT_R32G32_UINT;
    if (eb == 16u) return VK_FORMAT_R32G32B32A32_UINT;
    return VK_FORMAT_UNDEFINED;
}

VkImageView sm_get_compute_sync_view(SmDevice* dev, SmImage* img, VkFormat raw_fmt, uint32_t mip, uint32_t layer, bool is_3d) {
    if (!dev || !img || !img->real_img || !img->compute_sync_ok || raw_fmt == VK_FORMAT_UNDEFINED) return VK_NULL_HANDLE;
    uint32_t eff_layer = is_3d ? 0u : layer;
    uint64_t key = (is_3d ? (1ULL << 63) : (1ULL << 62)) | ((uint64_t)(uint32_t)raw_fmt << 32) | ((uint64_t)(mip & 0xFFFFu) << 16) | (uint64_t)(eff_layer & 0xFFFFu);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = img->direct_img_views.find(key);
        if (it != img->direct_img_views.end()) return it->second;
    }
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0,
                               img->real_img, is_3d ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D, raw_fmt, {},
                               {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1u, eff_layer, 1u}};
    VkImageView view = VK_NULL_HANDLE;
    if (dev->fn.CreateImageView(dev->real_dev, &ivci, nullptr, &view) != VK_SUCCESS || !view)
        return VK_NULL_HANDLE;
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto [it, ins] = img->direct_img_views.emplace(key, view);
    if (!ins) {
        dev->fn.DestroyImageView(dev->real_dev, view, nullptr);
        return it->second;
    }
    return view;
}

VkImageView sm_get_direct_storage_view(SmDevice* dev, SmImage* img, VkFormat fmt, uint32_t mip, uint32_t layer) {
    if (!dev || !img || !img->real_img || !img->direct_storage_ok) return VK_NULL_HANDLE;
    uint64_t key = ((uint64_t)(uint32_t)fmt << 32) | ((uint64_t)(mip & 0xFFFFu) << 16) | (uint64_t)(layer & 0xFFFFu);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = img->direct_img_views.find(key);
        if (it != img->direct_img_views.end()) return it->second;
    }
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0,
                               img->real_img, VK_IMAGE_VIEW_TYPE_2D, fmt, {},
                               {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, layer, 1}};
    VkImageView view = VK_NULL_HANDLE;
    if (dev->fn.CreateImageView(dev->real_dev, &ivci, nullptr, &view) != VK_SUCCESS || !view)
        return VK_NULL_HANDLE;
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto [it, ins] = img->direct_img_views.emplace(key, view);
    if (!ins) {
        dev->fn.DestroyImageView(dev->real_dev, view, nullptr);
        return it->second;
    }
    return view;
}

bool sm_can_linear_alias(SmDevice* dev, const VkImageCreateInfo* ci) {
    // v1.3 Safe Dedicated-Memory Zero-Copy Linear-Aliasing (ENABLED BY DEFAULT!):
    //   Backed by a private SmRast-owned VkDeviceMemory (ZERO OPTIMAL images in that allocation ->
    //   0% bufferImageGranularity L2 PTE corruption even when app uses suballocated heaps!),
    //   and permanently resident in VK_IMAGE_LAYOUT_GENERAL -> ZERO SyncA2I, ZERO SyncI2A, ZERO layout transitions!
    static const bool kEnableLinearAlias = (!sm_config().no_linear_alias);
    if (!kEnableLinearAlias || !ci) return false;
    auto reject = [&](const char* why) -> bool {
        if (g_sm_diag_en && (ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && ci->extent.width >= 64) {
            static std::atomic<int> diag_rt_cnt{0};
            if (diag_rt_cnt.fetch_add(1, std::memory_order_relaxed) < 40) {
                fprintf(stderr, "[SmRast-DIAG-RT] REJECT(%s): %ux%u fmt=%d mips=%u lay=%u samp=%u usage=0x%x flags=0x%x til=%d\n",
                        why, ci->extent.width, ci->extent.height, (int)ci->format, ci->mipLevels, ci->arrayLayers,
                        (unsigned)ci->samples, (unsigned)ci->usage, (unsigned)ci->flags, (int)ci->tiling);
                fflush(stderr);
            }
        }
        return false;
    };
    bool is_dep = is_depth_format(ci->format);
    if (is_dep) {
        static const bool kEnableDepthLin = (!sm_config().no_depth_alias);
        if (!kEnableDepthLin || (ci->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0) return false;
        if (ci->samples != VK_SAMPLE_COUNT_1_BIT || ci->imageType != VK_IMAGE_TYPE_2D ||
            ci->mipLevels != 1 || ci->arrayLayers != 1 || ci->extent.depth != 1 ||
            ci->extent.width < 64 || ci->extent.height < 64 || ci->tiling != VK_IMAGE_TILING_OPTIMAL) return false;
        static const bool kAllowAliasRtLin = (!sm_config().no_alias_rt_linear);
        if ((ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                          VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT |
                          (kAllowAliasRtLin ? 0u : (uint32_t)VK_IMAGE_CREATE_ALIAS_BIT))) != 0) return false;
        if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) return false;
        VkFormatFeatureFlags lf = sm_get_linear_fmt_feats(dev, VK_FORMAT_R32_SFLOAT);
        VkFormatFeatureFlags req_lf = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        return (lf & req_lf) == req_lf;
    }
    if ((ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) return false;
    if (ci->imageType != VK_IMAGE_TYPE_2D || ci->mipLevels != 1 || ci->arrayLayers != 1 || ci->extent.depth != 1) return reject("dims_mip_lay");
    if (ci->samples != VK_SAMPLE_COUNT_1_BIT) {
        // v1.6 Tight-pitch 1x-emulated MSAA RTs (real_img is already 1x!): linear-alias when row pitch has 0 padding!
        uint32_t bpp_ms = sm_format_exact_bpp(ci->format);
        if (bpp_ms == 0 || ((ci->extent.width * bpp_ms) & 255u) != 0u) return reject("msaa");
    }
    if (ci->extent.width == 0 || ci->extent.height == 0) return false;
    if (ci->tiling != VK_IMAGE_TILING_OPTIMAL) return reject("tiling");
    // Opt 14.4 + Opt 17.3a: DX12 Placed Resources (VK_IMAGE_CREATE_ALIAS_BIT) >= 32x32 (including STORAGE_BIT when
    // linear_storage_image_coherent==true!) use private dedicated alias_priv_mem -> zero SyncI2A/SyncA2I copies!
    static const bool kAllowAliasRtLinCol = (!sm_config().no_alias_rt_linear);
    const bool allow_alias_col = kAllowAliasRtLinCol && ci->extent.width >= 32u && ci->extent.height >= 32u;
    if ((ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT |
                      (allow_alias_col ? 0u : (uint32_t)VK_IMAGE_CREATE_ALIAS_BIT))) != 0) return reject("flags");
    if (sm_format_bpp(ci->format) != sm_format_exact_bpp(ci->format)) return reject("bpp");
    VkFormatFeatureFlags lf = sm_get_linear_fmt_feats(dev, ci->format);
    VkFormatFeatureFlags req_lf = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
        static const bool kNoStorageAliasRt = (sm_config().no_storage_alias_rt);
        const bool alias_storage_ok = allow_alias_col && !kNoStorageAliasRt;
        if (!dev->linear_storage_image_coherent ||
            (!alias_storage_ok && (ci->flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0) ||
            sm_config().no_storage_linear_alias)
            return reject("storage_lin");
        req_lf |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    }
    if ((lf & req_lf) != req_lf) return reject("lin_feats");
    // If MUTABLE_FORMAT_BIT with format list (e.g. DXVK _TYPELESS UNORM/SRGB G-Buffers), verify all view formats support LINEAR sampling + identical bpp
    if (ci->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) {
        uint32_t base_bpp = sm_format_exact_bpp(ci->format);
        VkFormatFeatureFlags mreq = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) mreq |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                const auto* fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(n);
                for (uint32_t i = 0; i < fl->viewFormatCount && fl->pViewFormats; ++i) {
                    VkFormat vf = fl->pViewFormats[i];
                    if (sm_format_exact_bpp(vf) != base_bpp) return reject("mut_bpp");
                    const bool vf_srgb = (vf == VK_FORMAT_R8G8B8A8_SRGB || vf == VK_FORMAT_B8G8R8A8_SRGB ||
                                          vf == VK_FORMAT_A8B8G8R8_SRGB_PACK32 || vf == VK_FORMAT_R8_SRGB || vf == VK_FORMAT_R8G8_SRGB);
                    VkFormatFeatureFlags vreq = vf_srgb ? (VkFormatFeatureFlags)VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT : mreq;
                    if ((sm_get_linear_fmt_feats(dev, vf) & vreq) != vreq) return reject("mut_feats");
                }
            }
        }
    }
    if (g_sm_diag_en) {
        static std::atomic<int> diag_ok_cnt{0};
        if (diag_ok_cnt.fetch_add(1, std::memory_order_relaxed) < 40) {
            fprintf(stderr, "[SmRast-DIAG-RT] ACCEPT: %ux%u fmt=%d usage=0x%x flags=0x%x\n",
                    ci->extent.width, ci->extent.height, (int)ci->format, (unsigned)ci->usage, (unsigned)ci->flags);
            fflush(stderr);
        }
    }
    return true;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateImage(VkDevice d, const VkImageCreateInfo* ci, const VkAllocationCallbacks*, VkImage* out) {
    if (!d || !ci || !out) return VK_ERROR_INITIALIZATION_FAILED;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkImageCreateInfo ici = *ci;
    bool depth = is_depth_format(ci->format);
    bool stencil = is_stencil_format(ci->format);
    static const bool kNoMsaa4 = (sm_config().no_msaa4);
    uint32_t msaa_scale = 1u;
    if (!kNoMsaa4 &&
        (ci->samples == VK_SAMPLE_COUNT_2_BIT || ci->samples == VK_SAMPLE_COUNT_4_BIT) &&
        ci->imageType == VK_IMAGE_TYPE_2D && ci->mipLevels == 1u &&
        ci->arrayLayers == 1u && ci->extent.depth == 1u &&
        (ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT)) == 0u &&
        ci->extent.width <= 4096u && ci->extent.height <= 4096u) {
        msaa_scale = 2u;
    }
    // Strip GRAPHICS attachment bits & MSAA samples when creating real H20 image; add transfer bits for clean Compute interop!
    ici.usage = (ci->usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
              | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (ci->usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
        ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.extent.width  *= msaa_scale;
    ici.extent.height *= msaa_scale;
    bool a8_emulated = (ci->format == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(dev->pd));
    if (depth) {
        // Store depth in real H20 image as R32_SFLOAT if sampled/transfer, and linear attach_buf for rasterizer
        ici.format = VK_FORMAT_R32_SFLOAT;
        ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ici.pNext = nullptr; // avoid VkImageFormatListCreateInfo format mismatch with R32_SFLOAT
        ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    } else if (a8_emulated) {
        // 1:1 bit-exact VK_FORMAT_A8_UNORM emulation on Vulkan 1.3 backends without VK_KHR_maintenance5:
        // identical 1-byte/texel storage in R8_UNORM + (ZERO, ZERO, ZERO, R) swizzle in CreateImageView!
        ici.format = VK_FORMAT_R8_UNORM;
        ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ici.pNext = nullptr;
    }
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.queueFamilyIndexCount = 0; ici.pQueueFamilyIndices = nullptr;

    VkImageCreateInfo ci_phys = *ci;
    ci_phys.extent = ici.extent;
    ci_phys.samples = VK_SAMPLE_COUNT_1_BIT;

    // v1.3 Safe Dedicated-Memory Zero-Copy Linear-Aliased Color G-Buffer Fast-Path:
    //   Back LINEAR real_img + attach_buf on a private dedicated SmRast-owned VkDeviceMemory
    //   (ZERO OPTIMAL images share this memory -> 0% bufferImageGranularity PTE hazard!),
    //   and keep permanently resident in VK_IMAGE_LAYOUT_GENERAL -> ZERO SyncA2I & ZERO SyncI2A copies!
    VkImage ri = VK_NULL_HANDLE;
    VkBuffer alias_buf = VK_NULL_HANDLE;
    VkDeviceMemory alias_priv_mem = VK_NULL_HANDLE;
    VkDeviceSize alias_priv_sz = 0;
    bool alias_exported_fd = false;
    bool linear_aliased = false;
    uint32_t row_stride_px = 0;
    VkDeviceSize row_pitch_bytes = 0;

    if (dev->pd->profile.enable_linear_aliasing && sm_can_linear_alias(dev, &ci_phys)) {
            bool want_dep_exp = depth && dev->hopper.has_ext_mem_fd &&
                                (sm_config().hopper_cluster || sm_config().hopper_cluster_init);
            VkExternalMemoryImageCreateInfo emici{
                VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, nullptr,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            };
            VkImageCreateInfo lci = ici;
            lci.tiling = VK_IMAGE_TILING_LINEAR;
            lci.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
            if (lci.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) lci.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            lci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (want_dep_exp) { emici.pNext = lci.pNext; lci.pNext = &emici; }
            VkImage limg = VK_NULL_HANDLE;
            if (dev->fn.CreateImage(dev->real_dev, &lci, nullptr, &limg) == VK_SUCCESS) {
                VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
                VkSubresourceLayout sl{};
                dev->fn.GetImageSubresourceLayout(dev->real_dev, limg, &sub, &sl);
                VkMemoryRequirements imr{};
                dev->fn.GetImageMemoryRequirements(dev->real_dev, limg, &imr);
                uint32_t bpp = depth ? 4u : sm_format_bpp(ci->format);
                bool pitch_ok = depth ? (sl.rowPitch == (VkDeviceSize)ici.extent.width * 4u)
                                      : (sl.rowPitch >= (VkDeviceSize)ici.extent.width * bpp);
                if (sl.offset == 0 && pitch_ok &&
                    (sl.rowPitch % bpp) == 0 && (sl.rowPitch % 4) == 0 &&
                    sl.rowPitch * ici.extent.height <= imr.size) {
                    VkDeviceSize bsz = std::max<VkDeviceSize>(256, std::max(imr.size, sl.rowPitch * ici.extent.height));
                    VkBufferUsageFlags lbuf_u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    if (dev->has_bda) lbuf_u |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                    VkExternalMemoryBufferCreateInfo embci{
                        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr,
                        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                    };
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, want_dep_exp ? &embci : nullptr, 0, bsz,
                        lbuf_u,
                        VK_SHARING_MODE_EXCLUSIVE};
                    VkBuffer lbuf = VK_NULL_HANDLE;
                    if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &lbuf) == VK_SUCCESS) {
                        VkMemoryRequirements bmr{};
                        dev->fn.GetBufferMemoryRequirements(dev->real_dev, lbuf, &bmr);
                        uint32_t common_bits = imr.memoryTypeBits & bmr.memoryTypeBits;
                        VkDeviceSize alloc_sz = std::max(imr.size, bmr.size);
                        const uint64_t kAliasPrivCapBytes = sm_config().alias_priv_cap_bytes;
                        const bool is_alias_ci = ((ci->flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0);
                        const bool alias_cap_ok = (!is_alias_ci) ||
                            (dev->alias_priv_bytes.load(std::memory_order_relaxed) + alloc_sz <= kAliasPrivCapBytes);
                        VkDeviceMemory pmem = VK_NULL_HANDLE;
                        if (common_bits != 0 && alias_cap_ok) {
                            VkExportMemoryAllocateInfo pemai{
                                VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, nullptr,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                            };
                            VkMemoryAllocateFlagsInfo pafi{
                                VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                                want_dep_exp ? (void*)&pemai : nullptr,
                                VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0
                            };
                            void* pmai_next = dev->has_bda ? (void*)&pafi : (want_dep_exp ? (void*)&pemai : nullptr);
                            VkMemoryAllocateInfo pmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, pmai_next, alloc_sz,
                                sm_find_mem_type(dev->pd, common_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                            if (dev->fn.AllocateMemory(dev->real_dev, &pmai, nullptr, &pmem) == VK_SUCCESS) {
                                if (dev->fn.BindImageMemory(dev->real_dev, limg, pmem, 0) == VK_SUCCESS &&
                                    dev->fn.BindBufferMemory(dev->real_dev, lbuf, pmem, 0) == VK_SUCCESS) {
                                    ri = limg;
                                    alias_buf = lbuf;
                                    alias_priv_mem = pmem;
                                    alias_priv_sz = alloc_sz;
                                    alias_exported_fd = want_dep_exp;
                                    linear_aliased = true;
                                    row_pitch_bytes = sl.rowPitch;
                                    row_stride_px = (uint32_t)(sl.rowPitch / bpp);
                                } else {
                                    dev->fn.FreeMemory(dev->real_dev, pmem, nullptr);
                                    dev->fn.DestroyBuffer(dev->real_dev, lbuf, nullptr);
                                    dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                                }
                            } else {
                                dev->fn.DestroyBuffer(dev->real_dev, lbuf, nullptr);
                                dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                            }
                        } else {
                            dev->fn.DestroyBuffer(dev->real_dev, lbuf, nullptr);
                            dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                        }
                    } else {
                        dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                    }
                } else {
                    dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                }
            }
    }

    bool direct_storage_ok = false;
    bool compute_sync_ok = false;
    if (ri == VK_NULL_HANDLE) {
        static const bool kNoDirectStorage = (sm_config().no_direct_storage_rt);
        static const bool kNoComputeImgSync = (sm_config().no_compute_img_sync);
        bool want_ds = (!kNoDirectStorage && dev->has_storage_write_no_fmt && !depth &&
                        (ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u &&
                        ci->imageType == VK_IMAGE_TYPE_2D && ci->tiling == VK_IMAGE_TILING_OPTIMAL &&
                        (ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT)) == 0u &&
                        sm_is_direct_storage_fmt(ci->format) &&
                        (sm_get_optimal_fmt_feats(dev, ci->format) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0u);
        VkFormat raw_sync_fmt = sm_raw_uint_sync_fmt(ci->format);
        bool want_csync = (!kNoComputeImgSync && dev->has_bda && dev->has_storage_write_no_fmt && dev->has_storage_read_no_fmt &&
                           (ci->imageType == VK_IMAGE_TYPE_3D ? dev->rast.img_sync_3d_pipe : dev->rast.img_sync_2d_pipe) != VK_NULL_HANDLE &&
                           !depth && !a8_emulated && ci->pNext == nullptr &&
                           (ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u &&
                           (ci->imageType == VK_IMAGE_TYPE_2D || ci->imageType == VK_IMAGE_TYPE_3D) &&
                           ci->tiling == VK_IMAGE_TILING_OPTIMAL &&
                           (ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT)) == 0u &&
                           raw_sync_fmt != VK_FORMAT_UNDEFINED &&
                           (sm_get_optimal_fmt_feats(dev, raw_sync_fmt) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0u);
        if (want_csync) {
            VkImageCreateInfo dci = ici;
            dci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            dci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            VkImage cand = VK_NULL_HANDLE, base = VK_NULL_HANDLE;
            if (dev->fn.CreateImage(dev->real_dev, &dci, nullptr, &cand) == VK_SUCCESS && cand) {
                bool mr_ok = true;
                if (dev->fn.CreateImage(dev->real_dev, &ici, nullptr, &base) == VK_SUCCESS && base) {
                    VkMemoryRequirements cmr{}, bmr{};
                    dev->fn.GetImageMemoryRequirements(dev->real_dev, cand, &cmr);
                    dev->fn.GetImageMemoryRequirements(dev->real_dev, base, &bmr);
                    mr_ok = (cmr.size <= bmr.size && cmr.alignment <= bmr.alignment &&
                             (bmr.memoryTypeBits & ~cmr.memoryTypeBits) == 0u);
                    dev->fn.DestroyImage(dev->real_dev, base, nullptr);
                }
                if (mr_ok) {
                    ri = cand;
                    compute_sync_ok = true;
                    direct_storage_ok = want_ds;
                } else {
                    dev->fn.DestroyImage(dev->real_dev, cand, nullptr);
                }
            }
        }
        if (ri == VK_NULL_HANDLE && want_ds) {
            VkImageCreateInfo dci = ici;
            dci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            if (dci.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) dci.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            if (dev->fn.CreateImage(dev->real_dev, &dci, nullptr, &ri) == VK_SUCCESS) {
                direct_storage_ok = true;
            }
        }
        if (ri == VK_NULL_HANDLE) {
            VkResult r = dev->fn.CreateImage(dev->real_dev, &ici, nullptr, &ri);
            if (r != VK_SUCCESS) {
                fprintf(stderr, "[SmRast] WARN: CreateImage failed r=%d fmt=%d ici_fmt=%d %ux%u\n", (int)r, (int)ci->format, (int)ici.format, ici.extent.width, ici.extent.height);
                return r;
            }
        }
    }
    auto* si = new (std::nothrow) SmImage();
    if (!si) {
        if (alias_buf != VK_NULL_HANDLE) dev->fn.DestroyBuffer(dev->real_dev, alias_buf, nullptr);
        if (ri != VK_NULL_HANDLE) dev->fn.DestroyImage(dev->real_dev, ri, nullptr);
        if (alias_priv_mem != VK_NULL_HANDLE) dev->fn.FreeMemory(dev->real_dev, alias_priv_mem, nullptr);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    si->real_img = ri;
    si->direct_storage_ok = direct_storage_ok;
    si->compute_sync_ok = compute_sync_ok;
    si->image_type = ci->imageType;
    si->format = ci->format;
    si->extent = ici.extent;
    si->mip_levels = ci->mipLevels;
    si->array_layers = ci->arrayLayers;
    si->usage = ci->usage;
    si->samples = ci->samples;
    si->msaa_scale = msaa_scale;
    si->is_depth = depth;
    si->has_stencil = stencil;
    {
        auto dfn = (PFN_vkGetDeviceImageMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceImageMemoryRequirements");
        if (dfn && ci) {
            VkImageCreateInfo qci = *ci;
            qci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            qci.queueFamilyIndexCount = 0; qci.pQueueFamilyIndices = nullptr;
            VkDeviceImageMemoryRequirements dimr{VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, nullptr, &qci, (VkImageAspectFlagBits)0};
            VkMemoryDedicatedRequirements qdr{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, nullptr, VK_FALSE, VK_FALSE};
            VkMemoryRequirements2 qmr{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &qdr, {}};
            dfn(dev->real_dev, &dimr, &qmr);
            if (qmr.memoryRequirements.size > 0) {
                si->orig_mr       = qmr.memoryRequirements;
                si->orig_pref_ded = (qdr.prefersDedicatedAllocation == VK_TRUE);
                si->orig_req_ded  = (qdr.requiresDedicatedAllocation == VK_TRUE);
            }
        }
    }
    si->a8_emulated = a8_emulated;
    si->is_aliased = ((ci->flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0);
    if (linear_aliased) {
        si->linear_aliased = true;
        si->row_pitch_bytes = row_pitch_bytes;
        si->row_stride_px = row_stride_px;
        si->attach_buf = alias_buf;
        si->attach_mem = VK_NULL_HANDLE;
        if (dev->has_bda && dev->fn.GetBufferDeviceAddress && alias_buf) {
            VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, alias_buf};
            si->attach_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
        }
        si->real_img_mem = alias_priv_mem;
        if (si->is_aliased && alias_priv_sz > 0) {
            si->alias_priv_tracked_sz = (uint64_t)alias_priv_sz;
            dev->alias_priv_bytes.fetch_add(si->alias_priv_tracked_sz, std::memory_order_relaxed);
        }
        if (alias_exported_fd && dev->hopper.cluster_ext_ready) {
            sm_hopper_cluster_export_and_import_mem(dev, alias_priv_mem, alias_priv_sz,
                                                    &si->attach_cu_ptr, &si->attach_cu_ext);
        }
        si->attach_dirty = true;
        si->attach_mip = 0;
        si->attach_layer = 0;
        si->real_img_dirty_external = false;
        if (depth) sm_ensure_image_attach_buf(dev, si); // allocates hiz_buf while keeping alias_buf!
    } else if (msaa_scale > 1u && ri != VK_NULL_HANDLE) {
        // Always back spatial-packed 2Wx2H MSAA images on private SmRast-owned VkDeviceMemory so
        // .gfxr replays (whose recorded app allocations may be sized for 1x) never OOB-bind!
        VkMemoryRequirements imr{};
        dev->fn.GetImageMemoryRequirements(dev->real_dev, ri, &imr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, imr.size,
            sm_find_mem_type(dev->pd, imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        VkDeviceMemory pmem = VK_NULL_HANDLE;
        if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &pmem) == VK_SUCCESS) {
            if (dev->fn.BindImageMemory(dev->real_dev, ri, pmem, 0) == VK_SUCCESS) {
                si->real_img_mem = pmem;
            } else {
                dev->fn.FreeMemory(dev->real_dev, pmem, nullptr);
            }
        }
    }
    if (ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->storage_images.push_back(si);
    }
    if (!linear_aliased && (ci->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))) {
        sm_ensure_image_attach_buf(dev, si);
        if (stencil) sm_ensure_image_stencil_buf(dev, si);
    }
    SM_TRACE("CreateImage(%ux%u mips=%u lay=%u fmt=%d usage=0x%x til=%d alias=%d stride=%u)",
             ci->extent.width, ci->extent.height, ci->mipLevels, ci->arrayLayers,
             (int)ci->format, (unsigned)ci->usage, (int)ci->tiling, (int)linear_aliased, row_stride_px);
    *out = to_h<VkImage>(si);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_image(*out, ci);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyImage(VkDevice d, VkImage i, const VkAllocationCallbacks*) {
    if (!i) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_IMG, (uint64_t)(uintptr_t)i);
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        if (si->usage & VK_IMAGE_USAGE_STORAGE_BIT) {
            auto& v = dev->storage_images;
            v.erase(std::remove(v.begin(), v.end(), si), v.end());
        }
        if (si->is_aliased) {
            auto& v = dev->aliased_images;
            v.erase(std::remove(v.begin(), v.end(), si), v.end());
        }
        for (auto& kv : dev->ds_meta_map) {
            auto& v = kv.second->imgs;
            if (!v.empty()) v.erase(std::remove(v.begin(), v.end(), si), v.end());
        }
    }
    if (si->attach_buf || si->hiz_buf || si->stencil_buf || !si->direct_img_views.empty()) sm_invalidate_ds_caches(dev);
    for (auto& kv : si->direct_img_views) {
        if (kv.second) dev->fn.DestroyImageView(dev->real_dev, kv.second, nullptr);
    }
    si->direct_img_views.clear();
    if (si->attach_cu_ext || si->attach_cu_ptr) {
        sm_hopper_cluster_free_imported_mem(dev, si->attach_cu_ext, si->attach_cu_ptr);
        si->attach_cu_ext = nullptr; si->attach_cu_ptr = 0;
    }
    if (si->hiz_cu_ext || si->hiz_cu_ptr) {
        sm_hopper_cluster_free_imported_mem(dev, si->hiz_cu_ext, si->hiz_cu_ptr);
        si->hiz_cu_ext = nullptr; si->hiz_cu_ptr = 0;
    }
    if (si->attach_buf)       { dev->fn.DestroyBuffer(dev->real_dev, si->attach_buf, nullptr);  if (si->attach_mem) dev->fn.FreeMemory(dev->real_dev, si->attach_mem, nullptr); }
    if (si->hiz_buf)          { dev->fn.DestroyBuffer(dev->real_dev, si->hiz_buf, nullptr);     dev->fn.FreeMemory(dev->real_dev, si->hiz_mem, nullptr); }
    if (si->stencil_buf)      { dev->fn.DestroyBuffer(dev->real_dev, si->stencil_buf, nullptr); if (si->stencil_mem) dev->fn.FreeMemory(dev->real_dev, si->stencil_mem, nullptr); }
    if (si->real_stencil_img) { dev->fn.DestroyImage(dev->real_dev, si->real_stencil_img, nullptr); if (si->real_stencil_mem) dev->fn.FreeMemory(dev->real_dev, si->real_stencil_mem, nullptr); }
    if (si->host_buf)         { dev->fn.DestroyBuffer(dev->real_dev, si->host_buf, nullptr);    dev->fn.FreeMemory(dev->real_dev, si->host_mem, nullptr); }
    if (si->real_img)         dev->fn.DestroyImage(dev->real_dev, si->real_img, nullptr);
    if (si->real_img_mem)     dev->fn.FreeMemory(dev->real_dev, si->real_img_mem, nullptr);
    if (si->alias_priv_tracked_sz > 0) {
        dev->alias_priv_bytes.fetch_sub(si->alias_priv_tracked_sz, std::memory_order_relaxed);
        si->alias_priv_tracked_sz = 0;
    }
    delete si;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetImageMemoryRequirements(VkDevice d, VkImage i, VkMemoryRequirements* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    dev->fn.GetImageMemoryRequirements(dev->real_dev, si->real_img, mr);
    if (si->real_img_mem != VK_NULL_HANDLE) {
        smrast::replay::adjust_private_image_mem_reqs(dev->pd->mem_props, si->orig_mr, *mr);
        return;
    }
    if (si->linear_aliased && si->attach_buf) {
        VkMemoryRequirements bmr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, si->attach_buf, &bmr);
        if (bmr.size > mr->size) mr->size = bmr.size;
        if (bmr.alignment > mr->alignment) mr->alignment = bmr.alignment;
        if (mr->memoryTypeBits & bmr.memoryTypeBits) mr->memoryTypeBits &= bmr.memoryTypeBits;
    }
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_BindImageMemory(VkDevice d, VkImage i, VkDeviceMemory m, VkDeviceSize o) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    // v1.3/v2.0 Safe Dedicated-Memory Linear-Aliasing / MSAA4: real_img is ALREADY bound to private si->real_img_mem!
    if (si->real_img_mem != VK_NULL_HANDLE) {
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_bind_image_mem(i, m, o);
        return VK_SUCCESS;
    }
    VkResult r = dev->fn.BindImageMemory(dev->real_dev, si->real_img, m, o);
    if (r == VK_SUCCESS && si->linear_aliased && si->attach_buf) {
        r = dev->fn.BindBufferMemory(dev->real_dev, si->attach_buf, m, o);
    }
    if (r == VK_SUCCESS && si->is_aliased && m != VK_NULL_HANDLE) {
        VkMemoryRequirements mr{};
        dev->fn.GetImageMemoryRequirements(dev->real_dev, si->real_img, &mr);
        si->bound_mem = m;
        si->bound_off = o;
        si->bound_size = mr.size;
        VkDeviceSize s0 = o, e0 = o + mr.size;
        std::lock_guard<std::mutex> lk(dev->mtx);
        bool ovl = false;
        for (SmImage* other : dev->aliased_images) {
            if (!other || other == si || other->bound_mem != m) continue;
            if (other->bound_off < e0 && s0 < other->bound_off + other->bound_size) {
                ovl = true;
                other->has_mem_alias_overlap = true;
                if (!other->linear_aliased) {
                    other->attach_dirty = false;
                    other->real_img_dirty_external = true;
                }
            }
        }
        si->has_mem_alias_overlap = ovl;
        if (std::find(dev->aliased_images.begin(), dev->aliased_images.end(), si) == dev->aliased_images.end())
            dev->aliased_images.push_back(si);
    }
    if (r == VK_SUCCESS && __builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_bind_image_mem(i, m, o);
    return r;
}
VKAPI_ATTR void VKAPI_CALL sm_GetImageSubresourceLayout(VkDevice d, VkImage i, const VkImageSubresource* sr, VkSubresourceLayout* l) {
    reinterpret_cast<SmDevice*>(d)->fn.GetImageSubresourceLayout(reinterpret_cast<SmDevice*>(d)->real_dev, from_h<SmImage>(i)->real_img, sr, l);
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateImageView(VkDevice d, const VkImageViewCreateInfo* ci, const VkAllocationCallbacks*, VkImageView* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(ci->image);
    VkImageViewCreateInfo ivci = *ci;
    ivci.image = si->real_img;
    // Sanitize VkImageViewUsageCreateInfo (strip COLOR_ATTACHMENT/DEPTH_STENCIL_ATTACHMENT bits stripped from real_img!)
    VkImageViewUsageCreateInfo san_ivu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    VkImageViewMinLodCreateInfoEXT san_minlod{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
    VkImageViewSlicedCreateInfoEXT san_sliced{VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT};
    bool has_ivu = false, has_minlod = false, has_sliced = false;
    if (ci->pNext) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO) {
                san_ivu = *reinterpret_cast<const VkImageViewUsageCreateInfo*>(n);
                san_ivu.pNext = nullptr;
                bool had_inp = (san_ivu.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) != 0;
                san_ivu.usage &= ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
                if (had_inp) san_ivu.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
                if (san_ivu.usage == 0) san_ivu.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                has_ivu = true;
            } else if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT) {
                san_minlod = *reinterpret_cast<const VkImageViewMinLodCreateInfoEXT*>(n);
                san_minlod.pNext = nullptr;
                has_minlod = true;
            } else if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT) {
                san_sliced = *reinterpret_cast<const VkImageViewSlicedCreateInfoEXT*>(n);
                san_sliced.pNext = nullptr;
                has_sliced = true;
            }
        }
        if (has_ivu) {
            ivci.pNext = nullptr;
            auto link = [&](void* s) {
                reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(ivci.pNext));
                ivci.pNext = s;
            };
            link(&san_ivu);
            if (has_minlod) link(&san_minlod);
            if (has_sliced) link(&san_sliced);
        }
    }
    bool is_stn_view = false;
    if (si->has_stencil &&
        (ci->subresourceRange.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) &&
        !(ci->subresourceRange.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        // Sampled Stencil Aspect SRV -> route to companion R32_UINT shadow VkImage (preserves ivci.components swizzle!)
        sm_ensure_image_stencil_buf(dev, si);
        if (si->real_stencil_img != VK_NULL_HANDLE) {
            ivci.image = si->real_stencil_img;
            ivci.format = VK_FORMAT_R32_UINT;
            ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            ivci.pNext = nullptr;
            is_stn_view = true;
        }
    } else if (si->is_depth) {
        ivci.format = VK_FORMAT_R32_SFLOAT;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.pNext = nullptr;
    } else if (si->a8_emulated || (ci->format == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(dev->pd))) {
        ivci.format = VK_FORMAT_R8_UNORM;
        auto map_a8_sw = [](VkComponentSwizzle sw, VkComponentSwizzle id_sw) -> VkComponentSwizzle {
            if (sw == VK_COMPONENT_SWIZZLE_IDENTITY) sw = id_sw;
            if (sw == VK_COMPONENT_SWIZZLE_A) return VK_COMPONENT_SWIZZLE_R;
            if (sw == VK_COMPONENT_SWIZZLE_R || sw == VK_COMPONENT_SWIZZLE_G || sw == VK_COMPONENT_SWIZZLE_B)
                return VK_COMPONENT_SWIZZLE_ZERO;
            return sw; // ZERO or ONE
        };
        ivci.components.r = map_a8_sw(ci->components.r, VK_COMPONENT_SWIZZLE_R);
        ivci.components.g = map_a8_sw(ci->components.g, VK_COMPONENT_SWIZZLE_G);
        ivci.components.b = map_a8_sw(ci->components.b, VK_COMPONENT_SWIZZLE_B);
        ivci.components.a = map_a8_sw(ci->components.a, VK_COMPONENT_SWIZZLE_A);
    }
    VkImageView rv = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateImageView(dev->real_dev, &ivci, nullptr, &rv);
    if (r != VK_SUCCESS) return r;
    auto* sv = new (std::nothrow) SmImageView{rv, si, ci->format,
                               ci->subresourceRange.baseMipLevel, ci->subresourceRange.levelCount,
                               ci->subresourceRange.baseArrayLayer, ci->subresourceRange.layerCount,
                               is_stn_view,
                               has_sliced ? san_sliced.sliceOffset : 0u,
                               has_sliced ? san_sliced.sliceCount : 1u,
                               ci->components, ci->viewType,
                               dev->next_res_id.fetch_add(1, std::memory_order_relaxed)};
    if (!sv) {
        dev->fn.DestroyImageView(dev->real_dev, rv, nullptr);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->live_iview_id[rv] = sv->res_id;
    }
    *out = to_h<VkImageView>(sv);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_image_view(*out, ci);
    return VK_SUCCESS;
}

// =============================================================================
// WSI Surface & Swapchain Implementation (XCB + Xlib -> Xvfb!)
// =============================================================================
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateXcbSurfaceKHR(VkInstance, const VkXcbSurfaceCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSurfaceKHR* out) {
    auto* s = new SmSurface();
    s->is_xcb = true; s->xcb_conn = ci->connection; s->xcb_win = ci->window;
    *out = to_h<VkSurfaceKHR>(s);
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateXlibSurfaceKHR(VkInstance, const VkXlibSurfaceCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSurfaceKHR* out) {
    auto* s = new SmSurface();
    s->is_xcb = false; s->xlib_dpy = ci->dpy; s->xlib_win = ci->window;
    *out = to_h<VkSurfaceKHR>(s);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroySurfaceKHR(VkInstance, VkSurfaceKHR s, const VkAllocationCallbacks*) {
    if (s) delete from_h<SmSurface>(s);
}
static VKAPI_ATTR VkBool32 VKAPI_CALL sm_GetPhysicalDeviceXcbPresentationSupportKHR(VkPhysicalDevice, uint32_t, xcb_connection_t*, xcb_visualid_t) {
    return VK_TRUE;
}
static VKAPI_ATTR VkBool32 VKAPI_CALL sm_GetPhysicalDeviceXlibPresentationSupportKHR(VkPhysicalDevice, uint32_t, Display*, VisualID) {
    return VK_TRUE;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32* sup) {
    *sup = VK_TRUE; return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice, VkSurfaceKHR s, VkSurfaceCapabilitiesKHR* cap) {
    auto* surf = from_h<SmSurface>(s);
    uint32_t w = 800, h = 600;
    if (surf && surf->is_xcb && surf->xcb_conn) {
        auto cookie = xcb_get_geometry(surf->xcb_conn, surf->xcb_win);
        if (auto* g = xcb_get_geometry_reply(surf->xcb_conn, cookie, nullptr)) {
            w = g->width; h = g->height; free(g);
        }
    } else if (surf && !surf->is_xcb && surf->xlib_dpy) {
        XWindowAttributes wa{};
        if (XGetWindowAttributes(surf->xlib_dpy, surf->xlib_win, &wa)) { w = wa.width; h = wa.height; }
    }
    memset(cap, 0, sizeof(*cap));
    cap->minImageCount = 3u;
    cap->maxImageCount = 6u;
    cap->currentExtent = {w, h};
    cap->minImageExtent = {1, 1};
    cap->maxImageExtent = {4096, 4096};
    cap->maxImageArrayLayers = 1;
    cap->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    cap->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    cap->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    // Do NOT advertise STORAGE_BIT on swapchain so DXVK Presenter uses Graphics/Transfer path -> SmRast attach_buf!
    cap->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkSurfaceFormatKHR* fmts) {
    static const VkSurfaceFormatKHR list[] = {
        { VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
        { VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
        { VK_FORMAT_B8G8R8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
        { VK_FORMAT_R8G8B8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
    };
    uint32_t n = 4;
    if (!fmts) { *count = n; return VK_SUCCESS; }
    uint32_t c = std::min(*count, n);
    memcpy(fmts, list, c * sizeof(VkSurfaceFormatKHR));
    *count = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkPresentModeKHR* modes) {
    static const VkPresentModeKHR list[] = { VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR };
    uint32_t n = 3;
    if (!modes) { *count = n; return VK_SUCCESS; }
    uint32_t c = std::min(*count, n);
    memcpy(modes, list, c * sizeof(VkPresentModeKHR));
    *count = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSwapchainKHR(VkDevice d, const VkSwapchainCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSwapchainKHR* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sc = new SmSwapchain();
    sc->dev = dev;
    sc->surface = from_h<SmSurface>(ci->surface);
    sc->format = ci->imageFormat;
    sc->extent = ci->imageExtent;

    uint32_t n = std::max(3u, ci->minImageCount);
    VkDeviceSize sz = (VkDeviceSize)sc->extent.width * sc->extent.height * 4;
    bool host_is_cached = false;
    auto cleanup_swapchain_fail = [&]() {
        for (int p = 0; p < 2; ++p) {
            if (sc->present_fences[p]) dev->fn.DestroyFence(dev->real_dev, sc->present_fences[p], nullptr);
            if (sc->present_pools[p])  dev->fn.DestroyCommandPool(dev->real_dev, sc->present_pools[p], nullptr);
        }
        for (auto* simg : sc->images) sm_DestroyImage(d, to_h<VkImage>(simg), nullptr);
        delete sc;
        *out = VK_NULL_HANDLE;
    };

    for (uint32_t i = 0; i < n; ++i) {
        auto* img = new SmImage();
        img->format = sc->format;
        img->extent = {sc->extent.width, sc->extent.height, 1};
        img->usage = ci->imageUsage;
        img->is_swapchain = true;
        sc->images.push_back(img);
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_swapchain_image(to_h<VkImage>(img), sc->format, sc->extent.width, sc->extent.height);

        // Backing VkImage (MUTABLE_FORMAT for VK_KHR_swapchain_mutable_format UNORM/SRGB views!) + linear attach_buf + host staging
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_TYPE_2D, sc->format,
                              img->extent, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                              VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        VkResult r = dev->fn.CreateImage(dev->real_dev, &ici, nullptr, &img->real_img);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        VkMemoryRequirements mr{};
        dev->fn.GetImageMemoryRequirements(dev->real_dev, img->real_img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                 sm_find_mem_type(dev->pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &img->real_img_mem);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        r = dev->fn.BindImageMemory(dev->real_dev, img->real_img, img->real_img_mem, 0);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }

        sm_ensure_image_attach_buf(dev, img);
        VkBufferCreateInfo hbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        r = dev->fn.CreateBuffer(dev->real_dev, &hbci, nullptr, &img->host_buf);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        VkMemoryRequirements hmr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, img->host_buf, &hmr);
        // CRITICAL: Use HOST_CACHED (write-back system RAM, ~30 GB/s CPU read!) instead of uncached WC PCIe (~40 MB/s = 85ms/frame!)
        uint32_t host_mt = UINT32_MAX;
        VkMemoryPropertyFlags want_cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t m = 0; m < dev->pd->mem_props.memoryTypeCount; ++m) {
            if ((hmr.memoryTypeBits & (1u << m)) && ((dev->pd->mem_props.memoryTypes[m].propertyFlags & want_cached) == want_cached)) {
                host_mt = m; host_is_cached = true; break;
            }
        }
        if (host_mt == UINT32_MAX) {
            host_mt = sm_find_mem_type(dev->pd, hmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        VkMemoryAllocateInfo hmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, hmr.size, host_mt};
        r = dev->fn.AllocateMemory(dev->real_dev, &hmai, nullptr, &img->host_mem);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        r = dev->fn.BindBufferMemory(dev->real_dev, img->host_buf, img->host_mem, 0);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        r = dev->fn.MapMemory(dev->real_dev, img->host_mem, 0, sz, 0, &img->host_ptr);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
    }

    for (int p = 0; p < 2; ++p) {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, dev->pd->backend_compute_qf};
        VkResult r = dev->fn.CreateCommandPool(dev->real_dev, &cpci, nullptr, &sc->present_pools[p]);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, sc->present_pools[p], VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        r = dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, &sc->present_cmds[p]);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        r = dev->fn.CreateFence(dev->real_dev, &fci, nullptr, &sc->present_fences[p]);
        if (r != VK_SUCCESS) { cleanup_swapchain_fail(); return r; }
    }

    // Zero host staging buffers on CPU (never QueueWaitIdle during CreateSwapchain so vkd3d-proton timeline submits never deadlock!)
    for (auto* img : sc->images) {
        if (img->host_ptr) memset(img->host_ptr, 0, (size_t)sz);
    }

    fprintf(stderr, "[SmRast-WSI] Created swapchain %ux%u fmt=%d imgs=%u host_cached=%d\n",
            sc->extent.width, sc->extent.height, (int)sc->format, n, host_is_cached ? 1 : 0);
    fflush(stderr);
    *out = to_h<VkSwapchainKHR>(sc);
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroySwapchainKHR(VkDevice d, VkSwapchainKHR s, const VkAllocationCallbacks*) {
    if (!s) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sc = from_h<SmSwapchain>(s);
    dev->fn.DeviceWaitIdle(dev->real_dev);
    sm_wsi_cleanup_swapchain(sc);
    for (int p = 0; p < 2; ++p) {
        if (sc->present_fences[p]) dev->fn.DestroyFence(dev->real_dev, sc->present_fences[p], nullptr);
        if (sc->present_pools[p]) dev->fn.DestroyCommandPool(dev->real_dev, sc->present_pools[p], nullptr);
    }
    for (auto* img : sc->images) sm_DestroyImage(d, to_h<VkImage>(img), nullptr);
    delete sc;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetSwapchainImagesKHR(VkDevice, VkSwapchainKHR s, uint32_t* count, VkImage* imgs) {
    auto* sc = from_h<SmSwapchain>(s);
    uint32_t n = (uint32_t)sc->images.size();
    if (!imgs) { *count = n; return VK_SUCCESS; }
    uint32_t c = std::min(*count, n);
    for (uint32_t i = 0; i < c; ++i) imgs[i] = to_h<VkImage>(sc->images[i]);
    *count = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_AcquireNextImageKHR(
        VkDevice d, VkSwapchainKHR s, uint64_t, VkSemaphore sem, VkFence fence, uint32_t* idx) {
    uint64_t t0_a = g_sm_tldiag_env ? sm_prof_now_us() : 0;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sc = from_h<SmSwapchain>(s);
    *idx = sc->next_image % (uint32_t)sc->images.size();
    sc->next_image++;
    // Signal semaphore/fence immediately via empty submit on compute queue so app sync never blocks!
    if (sem != VK_NULL_HANDLE || fence != VK_NULL_HANDLE) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 0, nullptr,
                        (sem != VK_NULL_HANDLE) ? 1u : 0u, (sem != VK_NULL_HANDLE) ? &sem : nullptr};
        std::lock_guard<std::mutex> qlk(dev->main_queue->mtx);
        dev->fn.QueueSubmit(dev->main_queue->real_q, 1, &si, fence);
    }
    if (g_sm_tldiag_env) sm_tldiag_rec("ACQUIRE", t0_a, sm_prof_now_us() - t0_a, *idx, sem != VK_NULL_HANDLE, fence != VK_NULL_HANDLE);
    SM_TRACE("AcquireNextImageKHR -> idx=%u sem=%p fence=%p", *idx, (void*)sem, (void*)fence);
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pi) {
    uint64_t t0_p = g_sm_tldiag_env ? sm_prof_now_us() : 0;
    auto* q = reinterpret_cast<SmQueue*>(queue);
    // v0.9: Fuse waitSemaphores directly into the first swapchain's DMA QueueSubmit (eliminates 1 empty QueueSubmit/frame!)
    bool sem_fused = false;
    for (uint32_t i = 0; i < pi->swapchainCount; ++i) {
        auto* sc = from_h<SmSwapchain>(pi->pSwapchains[i]);
        uint32_t idx = pi->pImageIndices[i];
        if (idx < sc->images.size()) {
            uint32_t wc = (!sem_fused && pi->waitSemaphoreCount > 0 && pi->waitSemaphoreCount <= 8u) ? pi->waitSemaphoreCount : 0u;
            if (wc > 0) sem_fused = true;
            sm_wsi_blit_to_surface(sc, sc->images[idx], q, wc, wc ? pi->pWaitSemaphores : nullptr);
            if (__builtin_expect(g_sm_tap_enabled, 0)) sm_tap_on_present(q, sc, sc->images[idx]);
            if (__builtin_expect(g_sm_calllog_enabled, 0)) {
                auto* pimg = sc->images[idx];
                sm_calllog_on_present(sc->present_frames, to_h<VkImage>(pimg),
                                      pimg ? pimg->extent.width : 0u, pimg ? pimg->extent.height : 0u,
                                      pimg ? pimg->format : VK_FORMAT_UNDEFINED);
            }
        }
        if (pi->pResults) pi->pResults[i] = VK_SUCCESS;
        SM_GRAPH("PRESENT");
        if (g_sm_cpu_prof_env) {
            uint64_t nf = g_sm_cpu_prof.frames.fetch_add(1, std::memory_order_relaxed) + 1u;
            if ((nf % 30u) == 0u) {
                auto tk = [](std::atomic<uint64_t>& a) { return a.exchange(0, std::memory_order_relaxed); };
                double inv = 1.0 / 30.0e6; // ns -> ms/frame
                double inc = 1.0 / 30.0;
                fprintf(stderr,
                    "[SmCpuProf] F#%llu: draw=%.2fms(%.0f fast=%.0f | ds=%.2f mat=%.2f[h=%.0f m=%.0f nm=%.0f] ubo=%.2f) flush=%.2fms(%.0f | wfl=%.2f/%.0f) updDS=%.2fms(%.0f cp=%.0f w16=%.0f nlk=%.0f lk=%.0f slow=%.0f | real=%.2f) bindDS=%.2fms(%.0f) bar2=%.2fms(%.0f) rp=%.2fms(%.0f) endCB=%.2fms(%.0f)\n",
                    (unsigned long long)sc->present_frames,
                    tk(g_sm_cpu_prof.draw_ns) * inv, tk(g_sm_cpu_prof.draw_n) * inc, tk(g_sm_cpu_prof.draw_fast_n) * inc,
                    tk(g_sm_cpu_prof.draw_ds_ns) * inv, tk(g_sm_cpu_prof.draw_mat_ns) * inv,
                    tk(g_sm_cpu_prof.mat_hit_n) * inc, tk(g_sm_cpu_prof.mat_miss_n) * inc, tk(g_sm_cpu_prof.mat_nomru_n) * inc,
                    tk(g_sm_cpu_prof.draw_ubo_ns) * inv,
                    tk(g_sm_cpu_prof.flush_ns) * inv, tk(g_sm_cpu_prof.flush_n) * inc,
                    tk(g_sm_cpu_prof.wave_fl_ns) * inv, tk(g_sm_cpu_prof.wave_fl_n) * inc,
                    tk(g_sm_cpu_prof.upd_ds_ns) * inv, tk(g_sm_cpu_prof.upd_ds_n) * inc,
                    tk(g_sm_cpu_prof.upd_ds_cp_fast_n) * inc, tk(g_sm_cpu_prof.upd_ds_w16_fast_n) * inc,
                    tk(g_sm_cpu_prof.upd_ds_fnlk_n) * inc, tk(g_sm_cpu_prof.upd_ds_flk_n) * inc,
                    tk(g_sm_cpu_prof.upd_ds_slow_n) * inc, tk(g_sm_cpu_prof.upd_ds_real_ns) * inv,
                    tk(g_sm_cpu_prof.bind_ds_ns) * inv, tk(g_sm_cpu_prof.bind_ds_n) * inc,
                    tk(g_sm_cpu_prof.bar_ns) * inv, tk(g_sm_cpu_prof.bar_n) * inc,
                    tk(g_sm_cpu_prof.rp_ns) * inv, tk(g_sm_cpu_prof.rp_n) * inc,
                    tk(g_sm_cpu_prof.endcb_ns) * inv, tk(g_sm_cpu_prof.endcb_n) * inc);
                fflush(stderr);
            }
        }
        if (g_sm_tldiag_env) {
            sm_tldiag_rec("PRESENT", t0_p, sm_prof_now_us() - t0_p, idx, sc->present_frames, pi->waitSemaphoreCount);
            if (g_sm_tldiag_frames.load(std::memory_order_relaxed) > 0) {
                if (g_sm_tldiag_frames.fetch_sub(1, std::memory_order_relaxed) - 1 <= 0) {
                    sm_tldiag_dump_and_clear();
                }
            } else if (access("/tmp/smrast_tldiag.trigger", F_OK) == 0) {
                unlink("/tmp/smrast_tldiag.trigger");
                {
                    std::lock_guard<std::mutex> lk(g_sm_tldiag_mtx);
                    g_sm_tldiag_evts.clear();
                    g_sm_tldiag_t0_us = 0;
                }
                g_sm_tldiag_frames.store(3, std::memory_order_relaxed);
            }
        }
        if (g_sm_xray_env) {
            if (g_sm_xray_frames.load(std::memory_order_relaxed) > 0) {
                int rem = g_sm_xray_frames.fetch_sub(1, std::memory_order_relaxed) - 1;
                {
                    std::lock_guard<std::mutex> qlk(q->mtx);
                    q->dev->fn.QueueWaitIdle(q->real_q);
                }
                sm_xray_gpu_dump(q->dev, rem <= 0);
                fprintf(stderr, "[SmXRay] === PRESENT FRAME #%llu (rem=%d | vs_cache=%zu/%u fs_cache=%zu/%u) ===\n",
                        (unsigned long long)sc->present_frames, rem,
                        q->dev->vs_pipe_cache.size(), q->dev->vs_pipe_cache_hits,
                        q->dev->fs_pipe_cache.size(), q->dev->fs_pipe_cache_hits);
                fflush(stderr);
            } else if (access("/tmp/smrast_xray.trigger", F_OK) == 0) {
                unlink("/tmp/smrast_xray.trigger");
                {
                    std::lock_guard<std::mutex> qlk(q->mtx);
                    q->dev->fn.QueueWaitIdle(q->real_q);
                }
                {
                    std::lock_guard<std::mutex> lk(g_xray_gpu.mtx);
                    g_xray_gpu.next_q = 0;
                    g_xray_gpu.dump_start_evt = 0;
                    g_xray_gpu.evts.clear();
                }
                g_sm_xray_frames.store(3, std::memory_order_relaxed);
            }
        }
    }
    if (!sem_fused && pi->waitSemaphoreCount > 0) {
        std::vector<VkPipelineStageFlags> st(pi->waitSemaphoreCount, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, pi->waitSemaphoreCount, pi->pWaitSemaphores, st.data()};
        std::lock_guard<std::mutex> qlk(q->mtx);
        q->dev->fn.QueueSubmit(q->real_q, 1, &si, VK_NULL_HANDLE);
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceCapabilities2KHR(
        VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* info, VkSurfaceCapabilities2KHR* caps) {
    return sm_GetPhysicalDeviceSurfaceCapabilitiesKHR(pd, info->surface, &caps->surfaceCapabilities);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceFormats2KHR(
        VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* info, uint32_t* count, VkSurfaceFormat2KHR* fmts) {
    if (!fmts) return sm_GetPhysicalDeviceSurfaceFormatsKHR(pd, info->surface, count, nullptr);
    std::vector<VkSurfaceFormatKHR> tmp(*count);
    VkResult r = sm_GetPhysicalDeviceSurfaceFormatsKHR(pd, info->surface, count, tmp.data());
    for (uint32_t i = 0; i < *count; ++i) {
        fmts[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
        fmts[i].surfaceFormat = tmp[i];
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceQueue2(VkDevice d, const VkDeviceQueueInfo2* info, VkQueue* q) {
    sm_GetDeviceQueue(d, info->queueFamilyIndex, info->queueIndex, q);
}
static VKAPI_ATTR void VKAPI_CALL sm_GetBufferMemoryRequirements2(VkDevice d, const VkBufferMemoryRequirementsInfo2* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(info->buffer);
    auto fn = (PFN_vkGetBufferMemoryRequirements2)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetBufferMemoryRequirements2");
    if (fn && sb) {
        VkBufferMemoryRequirementsInfo2 m = *info;
        m.buffer = sb->real_buf;
        fn(dev->real_dev, &m, mr);
        return;
    }
    sm_GetBufferMemoryRequirements(d, info->buffer, &mr->memoryRequirements);
}
static VKAPI_ATTR void VKAPI_CALL sm_GetImageMemoryRequirements2(VkDevice d, const VkImageMemoryRequirementsInfo2* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(info->image);
    auto fn = (PFN_vkGetImageMemoryRequirements2)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetImageMemoryRequirements2");
    if (fn && si) {
        VkImageMemoryRequirementsInfo2 m = *info;
        m.image = si->real_img;
        fn(dev->real_dev, &m, mr);
        if (si->real_img_mem != VK_NULL_HANDLE) {
            smrast::replay::adjust_private_image_mem_reqs(dev->pd->mem_props, si->orig_mr, mr->memoryRequirements);
        } else if (si->linear_aliased && si->attach_buf) {
            VkMemoryRequirements bmr{};
            dev->fn.GetBufferMemoryRequirements(dev->real_dev, si->attach_buf, &bmr);
            if (bmr.size > mr->memoryRequirements.size) mr->memoryRequirements.size = bmr.size;
            if (bmr.alignment > mr->memoryRequirements.alignment) mr->memoryRequirements.alignment = bmr.alignment;
            if (mr->memoryRequirements.memoryTypeBits & bmr.memoryTypeBits)
                mr->memoryRequirements.memoryTypeBits &= bmr.memoryTypeBits;
        }
        for (auto* n = reinterpret_cast<VkBaseOutStructure*>(mr->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
                auto* dr = reinterpret_cast<VkMemoryDedicatedRequirements*>(n);
                dr->prefersDedicatedAllocation = si->orig_pref_ded ? VK_TRUE : VK_FALSE;
                dr->requiresDedicatedAllocation = si->orig_req_ded ? VK_TRUE : VK_FALSE;
            }
        }
        return;
    }
    sm_GetImageMemoryRequirements(d, info->image, &mr->memoryRequirements);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_BindBufferMemory2(VkDevice d, uint32_t count, const VkBindBufferMemoryInfo* infos) {
    for (uint32_t i = 0; i < count; ++i) {
        VkResult r = sm_BindBufferMemory(d, infos[i].buffer, infos[i].memory, infos[i].memoryOffset);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_BindImageMemory2(VkDevice d, uint32_t count, const VkBindImageMemoryInfo* infos) {
    for (uint32_t i = 0; i < count; ++i) {
        VkResult r = sm_BindImageMemory(d, infos[i].image, infos[i].memory, infos[i].memoryOffset);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetLineWidth(VkCommandBuffer cb, float w) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_LW; c.f[0] = w; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_line_width = true; scb->dyn_line_width = std::max(1.0f, w); scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetLineStippleEXT(VkCommandBuffer cb, uint32_t factor, uint16_t pattern) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_LSTIP; c.u[0] = factor; c.u[1] = pattern;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    scb->has_dyn_line_stipple = true;
    scb->dyn_line_stipple_factor = std::clamp(factor, 1u, 256u);
    scb->dyn_line_stipple_pattern = pattern;
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBias(VkCommandBuffer cb, float c, float cl, float sl) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd sc{}; sc.type = SmSecCmd::SET_DBIAS; sc.f[0] = c; sc.f[1] = cl; sc.f[2] = sl; scb->sec_cmds.push_back(std::move(sc)); return; }
    scb->has_dyn_depth_bias = true;
    scb->dyn_depth_bias_const = c;
    scb->dyn_depth_bias_clamp = cl;
    scb->dyn_depth_bias_slope = sl;
    scb->has_dyn_depth_bias_repr = false;
    scb->dyn_depth_bias_repr = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    scb->dyn_depth_bias_exact = false;
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBias2EXT(VkCommandBuffer cb, const VkDepthBiasInfoEXT* info) {
    if (!info) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    VkDepthBiasRepresentationEXT repr = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    bool exact = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(info->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT) {
            const auto* ri = reinterpret_cast<const VkDepthBiasRepresentationInfoEXT*>(n);
            repr = ri->depthBiasRepresentation;
            exact = (ri->depthBiasExact == VK_TRUE);
        }
    }
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_DBIAS2;
        sc.f[0] = info->depthBiasConstantFactor; sc.f[1] = info->depthBiasClamp; sc.f[2] = info->depthBiasSlopeFactor;
        sc.u[0] = (uint32_t)repr; sc.u[1] = exact ? 1u : 0u;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_depth_bias = true;
    scb->dyn_depth_bias_const = info->depthBiasConstantFactor;
    scb->dyn_depth_bias_clamp = info->depthBiasClamp;
    scb->dyn_depth_bias_slope = info->depthBiasSlopeFactor;
    scb->has_dyn_depth_bias_repr = true;
    scb->dyn_depth_bias_repr = repr;
    scb->dyn_depth_bias_exact = exact;
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetColorWriteEnableEXT(VkCommandBuffer cb, uint32_t count, const VkBool32* enables) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_CWE; sc.u[0] = std::min(count, SM_MAX_MRT);
        uint32_t mask = 0u;
        for (uint32_t i = 0; i < sc.u[0] && enables; ++i) if (enables[i] == VK_TRUE) mask |= (1u << i);
        sc.u[1] = mask;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_cwe = true;
    scb->dyn_cwe_cnt = std::min(count, SM_MAX_MRT);
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i)
        scb->dyn_cwe[i] = (i < scb->dyn_cwe_cnt && enables) ? (enables[i] == VK_TRUE) : true;
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDiscardRectangleEXT(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkRect2D* rects) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!rects || count == 0) return;
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_DRECT; sc.u[0] = first; sc.u[1] = count;
        sc.blob.resize((size_t)count * sizeof(VkRect2D));
        memcpy(sc.blob.data(), rects, (size_t)count * sizeof(VkRect2D));
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_drect = true;
    for (uint32_t i = 0; i < count && (first + i) < 8u; ++i) {
        scb->dyn_drects[first + i] = rects[i];
        scb->dyn_drect_mask |= (1u << (first + i));
    }
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDiscardRectangleEnableEXT(VkCommandBuffer cb, VkBool32 enable) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_DRECT_EN; sc.u[0] = (enable == VK_TRUE) ? 1u : 0u;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_drect_en = true;
    scb->dyn_drect_en = (enable == VK_TRUE);
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDiscardRectangleModeEXT(VkCommandBuffer cb, VkDiscardRectangleModeEXT mode) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_DRECT_MODE; sc.u[0] = (uint32_t)mode;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_drect_mode = true;
    scb->dyn_drect_mode = mode;
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetVertexInputEXT(
        VkCommandBuffer cb,
        uint32_t bindingCount, const VkVertexInputBindingDescription2EXT* pBindings,
        uint32_t attrCount, const VkVertexInputAttributeDescription2EXT* pAttrs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_VTX_IN; sc.u[0] = bindingCount; sc.u[1] = attrCount;
        size_t bsz = (size_t)bindingCount * sizeof(VkVertexInputBindingDescription2EXT);
        size_t asz = (size_t)attrCount * sizeof(VkVertexInputAttributeDescription2EXT);
        sc.blob.resize(bsz + asz);
        if (bsz && pBindings) memcpy(sc.blob.data(), pBindings, bsz);
        if (asz && pAttrs)    memcpy(sc.blob.data() + bsz, pAttrs, asz);
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_vtx_input = true;
    scb->dyn_vtx_input.bindings.clear();
    scb->dyn_vtx_input.attrs.clear();
    for (uint32_t k = 0; k < SM_MAX_VTX_BINDINGS; ++k) {
        scb->dyn_vtx_input.divisors[k] = 1u;
        scb->dyn_vtx_input_strides[k] = 16u;
    }
    scb->dyn_vtx_input_inst_mask = 0u;
    scb->dyn_vtx_input_vb_mask = 0u;
    uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 0x100000001b3ULL; };
    mix(bindingCount); mix(attrCount);
    for (uint32_t i = 0; i < bindingCount && pBindings; ++i) {
        VkVertexInputBindingDescription bd{};
        bd.binding   = pBindings[i].binding;
        bd.stride    = pBindings[i].stride;
        bd.inputRate = pBindings[i].inputRate;
        scb->dyn_vtx_input.bindings.push_back(bd);
        if (bd.binding < SM_MAX_VTX_BINDINGS) {
            scb->dyn_vtx_input.divisors[bd.binding] = pBindings[i].divisor;
            scb->dyn_vtx_input_strides[bd.binding]  = bd.stride;
            scb->dyn_vtx_input_vb_mask |= (1u << bd.binding);
            if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
                scb->dyn_vtx_input_inst_mask |= (1u << bd.binding);
        }
        mix(bd.binding); mix(bd.stride); mix((uint64_t)bd.inputRate); mix(pBindings[i].divisor);
    }
    for (uint32_t i = 0; i < attrCount && pAttrs; ++i) {
        VkVertexInputAttributeDescription ad{};
        ad.location = pAttrs[i].location;
        ad.binding  = pAttrs[i].binding;
        ad.format   = pAttrs[i].format;
        ad.offset   = pAttrs[i].offset;
        scb->dyn_vtx_input.attrs.push_back(ad);
        mix(ad.location); mix(ad.binding); mix((uint64_t)ad.format); mix(ad.offset);
    }
    scb->dyn_vtx_input_hash = h;
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMultisamplePropertiesEXT(
        VkPhysicalDevice, VkSampleCountFlagBits samples, VkMultisamplePropertiesEXT* props) {
    if (!props) return;
    if (samples == VK_SAMPLE_COUNT_1_BIT || samples == VK_SAMPLE_COUNT_2_BIT || samples == VK_SAMPLE_COUNT_4_BIT)
        props->maxSampleLocationGridSize = {1u, 1u};
    else
        props->maxSampleLocationGridSize = {0u, 0u};
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetSampleLocationsEXT(
        VkCommandBuffer cb, const VkSampleLocationsInfoEXT* info) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!info) return;
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_SAMPLE_LOCS;
        uint32_t cnt = std::min(info->sampleLocationsCount, 4u);
        sc.u[0] = cnt;
        sc.u[1] = (uint32_t)info->sampleLocationsPerPixel;
        sc.blob.resize(cnt * sizeof(VkSampleLocationEXT));
        if (cnt > 0u && info->pSampleLocations)
            memcpy(sc.blob.data(), info->pSampleLocations, cnt * sizeof(VkSampleLocationEXT));
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_sample_locs = true;
    scb->dyn_sample_locs_cnt = std::min(info->sampleLocationsCount, 4u);
    for (uint32_t k = 0; k < 4u; ++k) {
        if (k < scb->dyn_sample_locs_cnt && info->pSampleLocations) {
            scb->dyn_sample_locs[k][0] = info->pSampleLocations[k].x;
            scb->dyn_sample_locs[k][1] = info->pSampleLocations[k].y;
        } else {
            scb->dyn_sample_locs[k][0] = 0.5f;
            scb->dyn_sample_locs[k][1] = 0.5f;
        }
    }
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetSampleLocationsEnableEXT(VkCommandBuffer cb, VkBool32 enable) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_SAMPLE_LOCS;
        sc.u[0] = 0xFFFFFFFFu;
        sc.u[1] = (enable == VK_TRUE) ? 1u : 0u;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_sample_locs_en = true;
    scb->dyn_sample_locs_en = (enable == VK_TRUE);
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceFragmentShadingRatesKHR(
        VkPhysicalDevice, uint32_t* pCount, VkPhysicalDeviceFragmentShadingRateKHR* pRates) {
    static const VkPhysicalDeviceFragmentShadingRateKHR kRates[] = {
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {4u, 4u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {4u, 2u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {2u, 4u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {4u, 1u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {1u, 4u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {2u, 2u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {2u, 1u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, {1u, 2u}},
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, nullptr, ~0u, {1u, 1u}},
    };
    const uint32_t n = (uint32_t)(sizeof(kRates) / sizeof(kRates[0]));
    if (!pRates) { *pCount = n; return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, n);
    for (uint32_t i = 0; i < copy; ++i) {
        void* pn = pRates[i].pNext;
        pRates[i] = kRates[i];
        pRates[i].pNext = pn;
    }
    *pCount = copy;
    return (copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetFragmentShadingRateKHR(
        VkCommandBuffer cb, const VkExtent2D* pFragmentSize, const VkFragmentShadingRateCombinerOpKHR combinerOps[2]) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    uint32_t w = pFragmentSize ? std::clamp(pFragmentSize->width, 1u, 4u) : 1u;
    uint32_t h = pFragmentSize ? std::clamp(pFragmentSize->height, 1u, 4u) : 1u;
    VkFragmentShadingRateCombinerOpKHR c0 = combinerOps ? combinerOps[0] : VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    VkFragmentShadingRateCombinerOpKHR c1 = combinerOps ? combinerOps[1] : VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_VRS;
        sc.u[0] = w; sc.u[1] = h; sc.u[2] = (uint32_t)c0; sc.u[3] = (uint32_t)c1;
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_vrs = true;
    scb->dyn_vrs_w = w;
    scb->dyn_vrs_h = h;
    scb->dyn_vrs_comb[0] = c0;
    scb->dyn_vrs_comb[1] = c1;
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetRenderingAttachmentLocationsKHR(
        VkCommandBuffer cb, const VkRenderingAttachmentLocationInfoKHR* info) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!info) return;
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_REND_ATT_LOCS;
        uint32_t nc = std::min(info->colorAttachmentCount, SM_MAX_MRT);
        sc.u[0] = nc;
        sc.u[1] = (info->pColorAttachmentLocations != nullptr) ? 1u : 0u;
        if (nc > 0u && info->pColorAttachmentLocations) {
            sc.blob.resize(nc * sizeof(uint32_t));
            memcpy(sc.blob.data(), info->pColorAttachmentLocations, nc * sizeof(uint32_t));
        }
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    sm_flush_draw_batch(scb);
    scb->has_dyn_att_locs = true;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) scb->dyn_att_locs[i] = i;
    if (info->pColorAttachmentLocations) {
        uint32_t nc = std::min(info->colorAttachmentCount, SM_MAX_MRT);
        for (uint32_t i = 0; i < nc; ++i)
            scb->dyn_att_locs[i] = info->pColorAttachmentLocations[i];
    }
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetRenderingInputAttachmentIndicesKHR(
        VkCommandBuffer cb, const VkRenderingInputAttachmentIndexInfoKHR* info) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!info) return;
    if (scb->is_secondary) {
        SmSecCmd sc{}; sc.type = SmSecCmd::SET_REND_IN_ATT_IDXS;
        uint32_t nc = std::min(info->colorAttachmentCount, SM_MAX_MRT);
        sc.u[0] = nc;
        sc.u[1] = (info->pColorAttachmentInputIndices != nullptr) ? 1u : 0u;
        if (nc > 0u && info->pColorAttachmentInputIndices) {
            sc.blob.resize(nc * sizeof(uint32_t));
            memcpy(sc.blob.data(), info->pColorAttachmentInputIndices, nc * sizeof(uint32_t));
        }
        scb->sec_cmds.push_back(std::move(sc));
        return;
    }
    scb->has_dyn_in_att_idxs = true;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) scb->dyn_in_att_idxs[i] = i;
    if (info->pColorAttachmentInputIndices) {
        uint32_t nc = std::min(info->colorAttachmentCount, SM_MAX_MRT);
        for (uint32_t i = 0; i < nc; ++i)
            scb->dyn_in_att_idxs[i] = info->pColorAttachmentInputIndices[i];
    }
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetBlendConstants(VkCommandBuffer cb, const float c[4]) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd sc{}; sc.type = SmSecCmd::SET_BCONST; for (int k = 0; k < 4; ++k) sc.f[k] = c[k]; scb->sec_cmds.push_back(std::move(sc)); return; }
    scb->has_dyn_blend_const = true;
    for (int k = 0; k < 4; ++k) scb->dyn_blend_const[k] = c[k];
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBounds(VkCommandBuffer cb, float minB, float maxB) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DB; c.f[0] = minB; c.f[1] = maxB; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_bounds = true;
    scb->dyn_min_depth_bounds = minB;
    scb->dyn_max_depth_bounds = maxB;
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilCompareMask(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t cmpMask) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_SCMASK; c.u[0] = mask; c.u[1] = cmpMask; scb->sec_cmds.push_back(std::move(c)); return; }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_cmask[0] = true; scb->dyn_stencil_cmask[0] = cmpMask & 0xFFu; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_cmask[1] = true; scb->dyn_stencil_cmask[1] = cmpMask & 0xFFu; }
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilWriteMask(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t wMask) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_SWMASK; c.u[0] = mask; c.u[1] = wMask; scb->sec_cmds.push_back(std::move(c)); return; }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_wmask[0] = true; scb->dyn_stencil_wmask[0] = wMask & 0xFFu; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_wmask[1] = true; scb->dyn_stencil_wmask[1] = wMask & 0xFFu; }
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilReference(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t ref) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_SREF; c.u[0] = mask; c.u[1] = ref; scb->sec_cmds.push_back(std::move(c)); return; }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_ref[0] = true; scb->dyn_stencil_ref[0] = ref & 0xFFu; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_ref[1] = true; scb->dyn_stencil_ref[1] = ref & 0xFFu; }
    scb->fast_ind.valid = false;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDescriptorSetLayoutSupport(
        VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, VkDescriptorSetLayoutSupport* sup) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDescriptorSetLayoutSupport)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDescriptorSetLayoutSupport");
    if (!fn || !ci) { if (sup) sup->supported = VK_TRUE; return; }
    std::vector<VkDescriptorSetLayoutBinding> b(ci->bindingCount);
    for (uint32_t i = 0; i < ci->bindingCount; ++i) {
        b[i] = ci->pBindings[i];
        b[i].stageFlags = (VkShaderStageFlags)VK_SHADER_STAGE_COMPUTE_BIT;
        if (b[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && b[i].descriptorCount > 1u)
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    VkDescriptorSetLayoutCreateInfo mci = *ci;
    mci.pBindings = b.data();
    fn(dev->real_dev, &mci, sup);
}
static VKAPI_ATTR void VKAPI_CALL sm_TrimCommandPool(VkDevice d, VkCommandPool p, VkCommandPoolTrimFlags f) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkTrimCommandPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkTrimCommandPool");
    if (fn) fn(dev->real_dev, p, f);
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceGroupPeerMemoryFeatures(
        VkDevice, uint32_t, uint32_t, uint32_t, VkPeerMemoryFeatureFlags* f) {
    if (f) *f = VK_PEER_MEMORY_FEATURE_COPY_SRC_BIT | VK_PEER_MEMORY_FEATURE_COPY_DST_BIT |
                VK_PEER_MEMORY_FEATURE_GENERIC_SRC_BIT | VK_PEER_MEMORY_FEATURE_GENERIC_DST_BIT;
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdSetDeviceMask(VkCommandBuffer, uint32_t) {}
static VKAPI_ATTR void VKAPI_CALL sm_CmdDispatchBase(VkCommandBuffer cb, uint32_t, uint32_t, uint32_t, uint32_t x, uint32_t y, uint32_t z) {
    sm_CmdDispatch(cb, x, y, z);
}
static VKAPI_ATTR uint64_t VKAPI_CALL sm_GetBufferOpaqueCaptureAddress(VkDevice d, const VkBufferDeviceAddressInfo* info) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetBufferOpaqueCaptureAddress)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetBufferOpaqueCaptureAddress");
    if (!fn || !info) return 0;
    VkBufferDeviceAddressInfo m = *info; m.buffer = from_h<SmBuffer>(info->buffer)->real_buf;
    return fn(dev->real_dev, &m);
}
static VKAPI_ATTR uint64_t VKAPI_CALL sm_GetDeviceMemoryOpaqueCaptureAddress(VkDevice d, const VkDeviceMemoryOpaqueCaptureAddressInfo* info) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceMemoryOpaqueCaptureAddress)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceMemoryOpaqueCaptureAddress");
    return (fn && info) ? fn(dev->real_dev, info) : 0;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageSparseMemoryRequirements(
        VkDevice d, const VkDeviceImageMemoryRequirements* info, uint32_t* count, VkSparseImageMemoryRequirements2* reqs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceImageSparseMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceImageSparseMemoryRequirements");
    if (fn && info && info->pCreateInfo) {
        VkImageCreateInfo ici = *info->pCreateInfo;
        ici.usage = (ici.usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
                  | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (info->pCreateInfo->usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
            ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        if (is_depth_format(ici.format)) { ici.format = VK_FORMAT_R32_SFLOAT; ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT; ici.pNext = nullptr; ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT; }
        else if (ici.format == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(dev->pd)) { ici.format = VK_FORMAT_R8_UNORM; ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT; ici.pNext = nullptr; }
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.queueFamilyIndexCount = 0; ici.pQueueFamilyIndices = nullptr;
        VkDeviceImageMemoryRequirements m = *info; m.pCreateInfo = &ici;
        fn(dev->real_dev, &m, count, reqs);
        return;
    }
    if (count) *count = 0;
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_CreatePrivateDataSlot(VkDevice, const VkPrivateDataSlotCreateInfo*, const VkAllocationCallbacks*, VkPrivateDataSlot* out) {
    if (out) *out = (VkPrivateDataSlot)(uintptr_t)(new std::unordered_map<uint64_t, uint64_t>());
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_DestroyPrivateDataSlot(VkDevice, VkPrivateDataSlot s, const VkAllocationCallbacks*) {
    if (s) delete reinterpret_cast<std::unordered_map<uint64_t, uint64_t>*>((uintptr_t)s);
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_SetPrivateData(VkDevice, VkObjectType, uint64_t obj, VkPrivateDataSlot s, uint64_t data) {
    if (s) (*reinterpret_cast<std::unordered_map<uint64_t, uint64_t>*>((uintptr_t)s))[obj] = data;
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL sm_GetPrivateData(VkDevice, VkObjectType, uint64_t obj, VkPrivateDataSlot s, uint64_t* out) {
    if (!out) return;
    *out = 0;
    if (s) {
        auto* m = reinterpret_cast<std::unordered_map<uint64_t, uint64_t>*>((uintptr_t)s);
        auto it = m->find(obj);
        if (it != m->end()) *out = it->second;
    }
}
static VKAPI_ATTR VkResult VKAPI_CALL sm_AcquireNextImage2KHR(VkDevice d, const VkAcquireNextImageInfoKHR* info, uint32_t* idx) {
    return sm_AcquireNextImageKHR(d, info->swapchain, info->timeout, info->semaphore, info->fence, idx);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSet2KHR(VkCommandBuffer cb, const VkPushDescriptorSetInfoKHR* info) {
    if (!info) return;
    if (info->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_VERTEX_BIT |
                            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                            VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                            VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT))
        sm_CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, info->layout, info->set, info->descriptorWriteCount, info->pDescriptorWrites);
    if (info->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
        sm_CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, info->layout, info->set, info->descriptorWriteCount, info->pDescriptorWrites);
}
static VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSetWithTemplate2KHR(VkCommandBuffer cb, const VkPushDescriptorSetWithTemplateInfoKHR* info) {
    if (!info) return;
    sm_CmdPushDescriptorSetWithTemplateKHR(cb, info->descriptorUpdateTemplate, info->layout, info->set, info->pData);
}

extern void sm_flush_layered_stack(SmCommandBuffer* scb);
VKAPI_ATTR void VKAPI_CALL sm_CmdNextSubpass(VkCommandBuffer cb, VkSubpassContents) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_layered_stack(scb);
    sm_flush_draw_batch(scb);
    sm_resolve_subpass_attachments(scb);
    emit_compute_barrier(scb);
    if (scb->cur_rp && scb->cur_subpass + 1u < scb->cur_rp->subpasses.size()) {
        scb->cur_subpass++;
        const auto& sp = scb->cur_rp->subpasses[scb->cur_subpass];
        scb->cur_view_mask = sp.view_mask;
        sm_sync_subpass_inputs(scb);
    }
}

void sm_replay_cmds_vec(SmCommandBuffer* primary, const std::vector<SmSecCmd>& cmds, uint32_t depth) {
    if (depth >= 64u) return;
    VkCommandBuffer pcb = reinterpret_cast<VkCommandBuffer>(primary);
    for (const auto& c : cmds) {
        switch (c.type) {
            case SmSecCmd::BIND_PIPE:
                sm_CmdBindPipeline(pcb, (VkPipelineBindPoint)c.u[0], (VkPipeline)(uintptr_t)c.h[0]); break;
            case SmSecCmd::BIND_DS:
                sm_CmdBindDescriptorSets(pcb, (VkPipelineBindPoint)c.u[0], (VkPipelineLayout)(uintptr_t)c.h[0],
                    c.u[1], c.u[2], c.blob.empty() ? nullptr : reinterpret_cast<const VkDescriptorSet*>(c.blob.data()),
                    (uint32_t)c.dyn_offs.size(), c.dyn_offs.empty() ? nullptr : c.dyn_offs.data()); break;
            case SmSecCmd::PUSH_CONST:
                sm_CmdPushConstants(pcb, (VkPipelineLayout)(uintptr_t)c.h[0], c.u[0], c.u[1], c.u[2],
                    c.blob.empty() ? nullptr : c.blob.data()); break;
            case SmSecCmd::SET_VP:
                sm_CmdSetViewport(pcb, c.u[0], c.u[1], reinterpret_cast<const VkViewport*>(c.blob.data())); break;
            case SmSecCmd::SET_SC:
                sm_CmdSetScissor(pcb, c.u[0], c.u[1], reinterpret_cast<const VkRect2D*>(c.blob.data())); break;
            case SmSecCmd::SET_CULL:
                sm_CmdSetCullMode(pcb, (VkCullModeFlags)c.u[0]); break;
            case SmSecCmd::SET_FF:
                sm_CmdSetFrontFace(pcb, (VkFrontFace)c.u[0]); break;
            case SmSecCmd::SET_TOPO:
                sm_CmdSetPrimitiveTopology(pcb, (VkPrimitiveTopology)c.u[0]); break;
            case SmSecCmd::SET_DTEST:
                sm_CmdSetDepthTestEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DWRITE:
                sm_CmdSetDepthWriteEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DOP:
                sm_CmdSetDepthCompareOp(pcb, (VkCompareOp)c.u[0]); break;
            case SmSecCmd::SET_DB_EN:
                sm_CmdSetDepthBoundsTestEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DB:
                sm_CmdSetDepthBounds(pcb, c.f[0], c.f[1]); break;
            case SmSecCmd::SET_STEST:
                sm_CmdSetStencilTestEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_SOP:
                sm_CmdSetStencilOp(pcb, c.u[0], (VkStencilOp)c.u[1], (VkStencilOp)c.u[2], (VkStencilOp)c.u[3], (VkCompareOp)c.u[4]); break;
            case SmSecCmd::SET_SREF:
                sm_CmdSetStencilReference(pcb, c.u[0], c.u[1]); break;
            case SmSecCmd::SET_SCMASK:
                sm_CmdSetStencilCompareMask(pcb, c.u[0], c.u[1]); break;
            case SmSecCmd::SET_SWMASK:
                sm_CmdSetStencilWriteMask(pcb, c.u[0], c.u[1]); break;
            case SmSecCmd::SET_DBIAS_EN:
                sm_CmdSetDepthBiasEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_DBIAS:
                sm_CmdSetDepthBias(pcb, c.f[0], c.f[1], c.f[2]); break;
            case SmSecCmd::SET_DBIAS2: {
                VkDepthBiasRepresentationInfoEXT ri{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT, nullptr,
                    (VkDepthBiasRepresentationEXT)c.u[0], c.u[1] ? VK_TRUE : VK_FALSE};
                VkDepthBiasInfoEXT dbi{VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT, &ri, c.f[0], c.f[1], c.f[2]};
                sm_CmdSetDepthBias2EXT(pcb, &dbi);
                break;
            }
            case SmSecCmd::SET_RDISC:
                sm_CmdSetRasterizerDiscardEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_PREST:
                sm_CmdSetPrimitiveRestartEnable(pcb, c.u[0]); break;
            case SmSecCmd::SET_LW:
                sm_CmdSetLineWidth(pcb, c.f[0]); break;
            case SmSecCmd::SET_LSTIP:
                sm_CmdSetLineStippleEXT(pcb, c.u[0], (uint16_t)c.u[1]); break;
            case SmSecCmd::SET_BCONST:
                sm_CmdSetBlendConstants(pcb, c.f); break;
            case SmSecCmd::CLEAR_ATT: {
                const auto* atts = reinterpret_cast<const VkClearAttachment*>(c.blob.data());
                const auto* rects = reinterpret_cast<const VkClearRect*>(c.blob.data() + c.u[0] * sizeof(VkClearAttachment));
                sm_CmdClearAttachments(pcb, c.u[0], atts, c.u[1], rects); break;
            }
            case SmSecCmd::BARRIER: {
                if (c.u[6] == 1u) {
                    uint32_t mbc = c.u[3], bbc = c.u[4], ibc = c.u[5];
                    size_t need = mbc * sizeof(VkMemoryBarrier) + bbc * sizeof(VkBufferMemoryBarrier) + ibc * sizeof(VkImageMemoryBarrier);
                    if (c.blob.size() >= need) {
                        const uint8_t* p = c.blob.data();
                        const auto* mbs = mbc ? reinterpret_cast<const VkMemoryBarrier*>(p) : nullptr;
                        p += mbc * sizeof(VkMemoryBarrier);
                        const auto* bbs = bbc ? reinterpret_cast<const VkBufferMemoryBarrier*>(p) : nullptr;
                        p += bbc * sizeof(VkBufferMemoryBarrier);
                        const auto* ibs = ibc ? reinterpret_cast<const VkImageMemoryBarrier*>(p) : nullptr;
                        sm_CmdPipelineBarrier(pcb, (VkPipelineStageFlags)c.u[0], (VkPipelineStageFlags)c.u[1],
                                              (VkDependencyFlags)c.u[2], mbc, mbs, bbc, bbs, ibc, ibs);
                        break;
                    }
                } else if (c.u[6] == 2u) {
                    uint32_t mbc = c.u[3], bbc = c.u[4], ibc = c.u[5];
                    size_t need = mbc * sizeof(VkMemoryBarrier2) + bbc * sizeof(VkBufferMemoryBarrier2) + ibc * sizeof(VkImageMemoryBarrier2);
                    if (c.blob.size() >= need) {
                        const uint8_t* p = c.blob.data();
                        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                        di.dependencyFlags = (VkDependencyFlags)c.u[2];
                        di.memoryBarrierCount = mbc;
                        di.pMemoryBarriers = mbc ? reinterpret_cast<const VkMemoryBarrier2*>(p) : nullptr;
                        p += mbc * sizeof(VkMemoryBarrier2);
                        di.bufferMemoryBarrierCount = bbc;
                        di.pBufferMemoryBarriers = bbc ? reinterpret_cast<const VkBufferMemoryBarrier2*>(p) : nullptr;
                        p += bbc * sizeof(VkBufferMemoryBarrier2);
                        di.imageMemoryBarrierCount = ibc;
                        di.pImageMemoryBarriers = ibc ? reinterpret_cast<const VkImageMemoryBarrier2*>(p) : nullptr;
                        sm_CmdPipelineBarrier2(pcb, &di);
                        break;
                    }
                }
                sm_flush_draw_batch(primary);
                if (primary->in_render_pass) sm_sync_subpass_inputs(primary);
                emit_compute_barrier(primary);
                break;
            }
            case SmSecCmd::BEGIN_REND: {
                VkRenderingInfo ri{};
                size_t off = 0;
                memcpy(&ri, c.blob.data() + off, sizeof(VkRenderingInfo)); off += sizeof(VkRenderingInfo);
                ri.pNext = nullptr;
                uint32_t nc = c.u[0], has_dep = c.u[1], has_stn = c.u[2];
                ri.colorAttachmentCount = nc;
                ri.pColorAttachments = nc ? reinterpret_cast<const VkRenderingAttachmentInfo*>(c.blob.data() + off) : nullptr;
                off += nc * sizeof(VkRenderingAttachmentInfo);
                ri.pDepthAttachment = has_dep ? reinterpret_cast<const VkRenderingAttachmentInfo*>(c.blob.data() + off) : nullptr;
                off += has_dep * sizeof(VkRenderingAttachmentInfo);
                ri.pStencilAttachment = has_stn ? reinterpret_cast<const VkRenderingAttachmentInfo*>(c.blob.data() + off) : nullptr;
                sm_CmdBeginRendering(pcb, &ri); break;
            }
            case SmSecCmd::END_REND:
                sm_CmdEndRendering(pcb); break;
            case SmSecCmd::BEGIN_RP: {
                VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                rbi.renderPass = (VkRenderPass)(uintptr_t)c.h[0];
                rbi.framebuffer = (VkFramebuffer)(uintptr_t)c.h[1];
                rbi.renderArea = {{c.i[0], c.i[1]}, {c.u[0], c.u[1]}};
                rbi.clearValueCount = c.u[2];
                rbi.pClearValues = (c.u[2] && c.blob.size() >= c.u[2] * sizeof(VkClearValue))
                    ? reinterpret_cast<const VkClearValue*>(c.blob.data()) : nullptr;
                sm_CmdBeginRenderPass(pcb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                break;
            }
            case SmSecCmd::END_RP:
                sm_CmdEndRenderPass(pcb); break;
            case SmSecCmd::COPY_BUF_TO_IMG:
                sm_CmdCopyBufferToImage(pcb, (VkBuffer)(uintptr_t)c.h[0], (VkImage)(uintptr_t)c.h[1],
                    (VkImageLayout)c.u[0], c.u[1], reinterpret_cast<const VkBufferImageCopy*>(c.blob.data())); break;
            case SmSecCmd::COPY_IMG_TO_BUF:
                sm_CmdCopyImageToBuffer(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    (VkBuffer)(uintptr_t)c.h[1], c.u[1], reinterpret_cast<const VkBufferImageCopy*>(c.blob.data())); break;
            case SmSecCmd::BIND_VB: {
                const VkBuffer* bs = reinterpret_cast<const VkBuffer*>(c.blob.data());
                const VkDeviceSize* os = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + c.u[1] * sizeof(VkBuffer));
                sm_CmdBindVertexBuffers(pcb, c.u[0], c.u[1], bs, os); break;
            }
            case SmSecCmd::BIND_IB:
                sm_CmdBindIndexBuffer(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkIndexType)c.u[0]); break;
            case SmSecCmd::DRAW:
                if (c.u[4] != 0u) sm_execute_draw_core(primary, c.u[0], c.u[1], c.u[2], 0, c.u[3], false, nullptr, 0, nullptr, 0, c.u[4]);
                else              sm_CmdDraw(pcb, c.u[0], c.u[1], c.u[2], c.u[3]);
                break;
            case SmSecCmd::DRAW_IDX:
                if (c.u[4] != 0u) sm_execute_draw_core(primary, c.u[0], c.u[1], c.u[2], c.i[0], c.u[3], true, nullptr, 0, nullptr, 0, c.u[4]);
                else              sm_CmdDrawIndexed(pcb, c.u[0], c.u[1], c.u[2], c.i[0], c.u[3]);
                break;
            case SmSecCmd::DRAW_IND:
                sm_CmdDrawIndirect(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.u[0], c.u[1]); break;
            case SmSecCmd::DRAW_IDX_IND:
                sm_CmdDrawIndexedIndirect(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.u[0], c.u[1]); break;
            case SmSecCmd::DRAW_IND_CNT:
                sm_CmdDrawIndirectCount(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0],
                    (VkBuffer)(uintptr_t)c.h[1], c.off[1], c.u[0], c.u[1]); break;
            case SmSecCmd::DRAW_IDX_IND_CNT:
                sm_CmdDrawIndexedIndirectCount(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0],
                    (VkBuffer)(uintptr_t)c.h[1], c.off[1], c.u[0], c.u[1]); break;
            case SmSecCmd::BEGIN_COND_REND: {
                VkConditionalRenderingBeginInfoEXT cr{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT, nullptr,
                    (VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkConditionalRenderingFlagsEXT)c.u[0]};
                sm_CmdBeginConditionalRenderingEXT(pcb, &cr); break;
            }
            case SmSecCmd::END_COND_REND:
                sm_CmdEndConditionalRenderingEXT(pcb); break;
            case SmSecCmd::BEGIN_Q:
                sm_CmdBeginQuery(pcb, (VkQueryPool)(uintptr_t)c.h[0], c.u[0], c.u[1]); break;
            case SmSecCmd::END_Q:
                sm_CmdEndQuery(pcb, (VkQueryPool)(uintptr_t)c.h[0], c.u[0]); break;
            case SmSecCmd::DISPATCH:
                sm_CmdDispatch(pcb, c.u[0], c.u[1], c.u[2]); break;
            case SmSecCmd::DISPATCH_IND:
                sm_CmdDispatchIndirect(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0]); break;
            case SmSecCmd::COPY_BUF:
                sm_CmdCopyBuffer(pcb, (VkBuffer)(uintptr_t)c.h[0], (VkBuffer)(uintptr_t)c.h[1],
                    c.u[0], reinterpret_cast<const VkBufferCopy*>(c.blob.data())); break;
            case SmSecCmd::FILL_BUF:
                sm_CmdFillBuffer(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.off[1], c.u[0]); break;
            case SmSecCmd::UPD_BUF:
                sm_CmdUpdateBuffer(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.off[1], c.blob.data()); break;
            case SmSecCmd::CLR_COL:
                sm_CmdClearColorImage(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    reinterpret_cast<const VkClearColorValue*>(c.blob.data()), c.u[1],
                    c.u[1] ? reinterpret_cast<const VkImageSubresourceRange*>(c.blob.data() + sizeof(VkClearColorValue)) : nullptr); break;
            case SmSecCmd::CLR_DEP:
                sm_CmdClearDepthStencilImage(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    reinterpret_cast<const VkClearDepthStencilValue*>(c.blob.data()), c.u[1],
                    c.u[1] ? reinterpret_cast<const VkImageSubresourceRange*>(c.blob.data() + sizeof(VkClearDepthStencilValue)) : nullptr); break;
            case SmSecCmd::BLIT_IMG:
                sm_CmdBlitImage(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    (VkImage)(uintptr_t)c.h[1], (VkImageLayout)c.u[1], c.u[2],
                    reinterpret_cast<const VkImageBlit*>(c.blob.data()), (VkFilter)c.u[3]); break;
            case SmSecCmd::COPY_IMG:
                sm_CmdCopyImage(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    (VkImage)(uintptr_t)c.h[1], (VkImageLayout)c.u[1], c.u[2],
                    reinterpret_cast<const VkImageCopy*>(c.blob.data())); break;
            case SmSecCmd::RESOLVE_IMG:
                sm_CmdResolveImage(pcb, (VkImage)(uintptr_t)c.h[0], (VkImageLayout)c.u[0],
                    (VkImage)(uintptr_t)c.h[1], (VkImageLayout)c.u[1], c.u[2],
                    reinterpret_cast<const VkImageResolve*>(c.blob.data())); break;
            case SmSecCmd::BIND_VB2_STRIDE: {
                bool has_strides = (c.u[2] != 0u || (c.u[2] == 0u && c.u[3] == 0u));
                if (has_strides && c.blob.size() >= c.u[1] * sizeof(VkDeviceSize)) {
                    const auto* strides = reinterpret_cast<const VkDeviceSize*>(c.blob.data());
                    for (uint32_t i = 0; i < c.u[1] && (c.u[0] + i) < SM_MAX_VTX_BINDINGS; ++i) {
                        primary->dyn_vtx_strides[c.u[0] + i] = (uint32_t)strides[i];
                        primary->has_dyn_vtx_stride[c.u[0] + i] = true;
                    }
                    primary->fast_ind.valid = false;
                }
                break;
            }
            case SmSecCmd::PUSH_DESC: {
                uint32_t wc = c.u[2];
                std::vector<VkWriteDescriptorSet> ws(wc);
                memcpy(ws.data(), c.blob.data(), wc * sizeof(VkWriteDescriptorSet));
                size_t off = wc * sizeof(VkWriteDescriptorSet);
                for (uint32_t i = 0; i < wc; ++i) {
                    ws[i].pNext = nullptr;
                    if (ws[i].pImageInfo) { ws[i].pImageInfo = reinterpret_cast<const VkDescriptorImageInfo*>(c.blob.data() + off); off += ws[i].descriptorCount * sizeof(VkDescriptorImageInfo); }
                    if (ws[i].pBufferInfo) { ws[i].pBufferInfo = reinterpret_cast<const VkDescriptorBufferInfo*>(c.blob.data() + off); off += ws[i].descriptorCount * sizeof(VkDescriptorBufferInfo); }
                    if (ws[i].pTexelBufferView) { ws[i].pTexelBufferView = reinterpret_cast<const VkBufferView*>(c.blob.data() + off); off += ws[i].descriptorCount * sizeof(VkBufferView); }
                }
                sm_CmdPushDescriptorSetKHR(pcb, (VkPipelineBindPoint)c.u[0], (VkPipelineLayout)(uintptr_t)c.h[0], c.u[1], wc, ws.data());
                break;
            }
            case SmSecCmd::SET_CWE: {
                VkBool32 en[SM_MAX_MRT];
                uint32_t cnt = std::min(c.u[0], SM_MAX_MRT);
                for (uint32_t k = 0; k < cnt; ++k) en[k] = ((c.u[1] & (1u << k)) != 0u) ? VK_TRUE : VK_FALSE;
                sm_CmdSetColorWriteEnableEXT(pcb, cnt, en);
                break;
            }
            case SmSecCmd::SET_DRECT:
                if (c.blob.size() >= (size_t)c.u[1] * sizeof(VkRect2D))
                    sm_CmdSetDiscardRectangleEXT(pcb, c.u[0], c.u[1], reinterpret_cast<const VkRect2D*>(c.blob.data()));
                break;
            case SmSecCmd::SET_DRECT_EN:
                sm_CmdSetDiscardRectangleEnableEXT(pcb, c.u[0] ? VK_TRUE : VK_FALSE);
                break;
            case SmSecCmd::SET_DRECT_MODE:
                sm_CmdSetDiscardRectangleModeEXT(pcb, (VkDiscardRectangleModeEXT)c.u[0]);
                break;
            case SmSecCmd::SET_VTX_IN: {
                size_t bsz = (size_t)c.u[0] * sizeof(VkVertexInputBindingDescription2EXT);
                size_t asz = (size_t)c.u[1] * sizeof(VkVertexInputAttributeDescription2EXT);
                if (c.blob.size() >= bsz + asz) {
                    const auto* bs = c.u[0] ? reinterpret_cast<const VkVertexInputBindingDescription2EXT*>(c.blob.data()) : nullptr;
                    const auto* as = c.u[1] ? reinterpret_cast<const VkVertexInputAttributeDescription2EXT*>(c.blob.data() + bsz) : nullptr;
                    sm_CmdSetVertexInputEXT(pcb, c.u[0], bs, c.u[1], as);
                }
                break;
            }
            case SmSecCmd::EXEC_CMDS: {
                uint32_t cnt = c.u[0];
                if (c.blob.size() >= (size_t)cnt * sizeof(VkCommandBuffer)) {
                    const auto* child_cbs = reinterpret_cast<const VkCommandBuffer*>(c.blob.data());
                    for (uint32_t k = 0; k < cnt; ++k) {
                        auto* child = reinterpret_cast<SmCommandBuffer*>(child_cbs[k]);
                        if (child && child->is_secondary) sm_replay_secondary_cb(primary, child, depth + 1u);
                    }
                }
                break;
            }
            case SmSecCmd::BEGIN_Q_IDX:
                sm_CmdBeginQueryIndexedEXT(pcb, (VkQueryPool)(uintptr_t)c.h[0], c.u[0], c.u[1], c.u[2]);
                break;
            case SmSecCmd::END_Q_IDX:
                sm_CmdEndQueryIndexedEXT(pcb, (VkQueryPool)(uintptr_t)c.h[0], c.u[0], c.u[1]);
                break;
            case SmSecCmd::SET_SAMPLE_LOCS: {
                if (c.u[0] == 0xFFFFFFFFu) {
                    sm_CmdSetSampleLocationsEnableEXT(pcb, c.u[1] ? VK_TRUE : VK_FALSE);
                } else {
                    VkSampleLocationsInfoEXT sli{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr,
                        (VkSampleCountFlagBits)c.u[1], {1u, 1u}, c.u[0],
                        c.u[0] > 0u && c.blob.size() >= c.u[0] * sizeof(VkSampleLocationEXT)
                            ? reinterpret_cast<const VkSampleLocationEXT*>(c.blob.data()) : nullptr};
                    sm_CmdSetSampleLocationsEXT(pcb, &sli);
                }
                break;
            }
            case SmSecCmd::SET_VRS: {
                VkExtent2D fs{c.u[0], c.u[1]};
                VkFragmentShadingRateCombinerOpKHR ops[2] = {
                    (VkFragmentShadingRateCombinerOpKHR)c.u[2],
                    (VkFragmentShadingRateCombinerOpKHR)c.u[3]
                };
                sm_CmdSetFragmentShadingRateKHR(pcb, &fs, ops);
                break;
            }
            case SmSecCmd::SET_REND_ATT_LOCS: {
                VkRenderingAttachmentLocationInfoKHR li{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, nullptr,
                    c.u[0], (c.u[1] && c.blob.size() >= c.u[0] * sizeof(uint32_t))
                                ? reinterpret_cast<const uint32_t*>(c.blob.data()) : nullptr};
                sm_CmdSetRenderingAttachmentLocationsKHR(pcb, &li);
                break;
            }
            case SmSecCmd::SET_REND_IN_ATT_IDXS: {
                VkRenderingInputAttachmentIndexInfoKHR ii{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR, nullptr,
                    c.u[0], (c.u[1] && c.blob.size() >= c.u[0] * sizeof(uint32_t))
                                ? reinterpret_cast<const uint32_t*>(c.blob.data()) : nullptr, nullptr, nullptr};
                sm_CmdSetRenderingInputAttachmentIndicesKHR(pcb, &ii);
                break;
            }
            case SmSecCmd::DRAW_MESH_TASKS:
                sm_CmdDrawMeshTasksEXT(pcb, c.u[0], c.u[1], c.u[2]);
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND:
                sm_CmdDrawMeshTasksIndirectEXT(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0], c.u[0], c.u[1]);
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                sm_CmdDrawMeshTasksIndirectCountEXT(pcb, (VkBuffer)(uintptr_t)c.h[0], c.off[0],
                                                    (VkBuffer)(uintptr_t)c.h[1], c.off[1], c.u[0], c.u[1]);
                break;
            default: break;
        }
    }
}
void sm_replay_secondary_cb(SmCommandBuffer* primary, SmCommandBuffer* sec, uint32_t depth) {
    sm_replay_cmds_vec(primary, sec->sec_cmds, depth);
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
