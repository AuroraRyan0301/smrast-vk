#pragma once
// Full Standalone Vulkan Replay Engine (Section 5.6 — libsmrast_replay).
#include "smrast_calllog.h"
#include "smrast_seccmd.h"
#include "smrast_replay_tap.h"
#include "smrast_asset_index.h"
#include "smrast_trace_compiler.h"
#include "smrast_spirv_ir.h"
#include "smrast/sync/sync_graph.h"
#include "smrast/sync/runtime_scheduler.h"
#include "smrast/sync/retirement_queue.h"
#include "smrast/trace/trace_scanner.h"
#include "smrast/common/checked_math.h"
#include "smrast/common/cache_key.h"
#include "smrast/tap/visibility_provider.h"
#include "smrast/tap/async_writer.h"
#include "smrast/tap/output_pipeline.h"
#include "smrast/tap/tap_epoch.h"
#include <optional>
#include "smrast/asset/smas02_reader.h"
#include "smrast/asset/resolver_context.h"
#include "smrast/replay/zstd_pool.h"
#include "smrast/replay/image_io.h"
#include "smrast/replay/vk_device_ctx.h"
#include "smrast/common/ts_interval.h"
#include "smrast/replay/alloc_policy.h"
#include "smrast/replay/trace_verify.h"
#include "smrast/replay/cow_map.h"
#include "smrast/replay/resource_version.h"
#include "smrast/replay/bda_relocator.h"
#include "smrast/replay/replay_vvl_helpers.h"
#include "smrast/replay/image_layout_tracker.h"
#include "smrast/replay/checkpoint.h"
#include "smrast/replay/snapshot.h"
#include "smrast/replay/ds_rename.h"
#include "smrast/replay/upload_merge.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <dirent.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#include <sys/stat.h>

namespace smrast::replay {

using Cursor = smrast::trace::CheckedCursor;

struct SecCmdRecCtx;

struct VkReplayEngine : public smrast::replay::VkDeviceCtx {
    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandBuffer aux_cb = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> cb_pool;
    size_t cb_used = 0;
    bool in_suspended_rp = false;

    // Zero-stall 3-slot frame pipelining + GPU-pipelined staging ring
    bool sync_mode = false;
    static constexpr size_t NUM_SLOTS = 3;
    struct DeferredDestroys {
        std::vector<VkBuffer> bufs;
        std::vector<VkImage> imgs;
        std::vector<VkImageView> iviews;
        std::vector<VkBufferView> bviews;
        std::vector<VkSampler> samps;
        std::vector<VkPipeline> pipes;
        std::vector<VkDescriptorSetLayout> dsls;
        std::vector<VkFramebuffer> fbs;
        std::vector<VkRenderPass> rpasses;
        std::vector<VkQueryPool> qpools;
        std::vector<VkSemaphore> sems;
        std::vector<std::pair<VkDeviceMemory, bool>> mems; // (mem, was_mapped)
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        std::vector<VkAccelerationStructureKHR> asses;
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        std::vector<VkMicromapEXT> micromaps;
#endif
        bool empty() const {
            return bufs.empty() && imgs.empty() && iviews.empty() && bviews.empty() && samps.empty() &&
                   pipes.empty() && dsls.empty() && fbs.empty() && rpasses.empty() && qpools.empty() && sems.empty() && mems.empty()
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                   && asses.empty()
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                   && micromaps.empty()
#endif
                   ;
        }
    };
    struct FrameSlot {
        VkCommandPool cp = VK_NULL_HANDLE;
        std::vector<VkCommandBuffer> cbs;
        size_t cb_used = 0;
        size_t cb_submitted = 0;
        VkFence fence = VK_NULL_HANDLE;
        bool in_flight = false;
        uint64_t submit_seq = 0;
        uint64_t staging_start = 0;
        uint64_t staging_end = 0;
        bool has_staging = false;
        DeferredDestroys destroys;
    };
    FrameSlot slots[NUM_SLOTS];
    size_t cur_slot = 0;
    uint64_t global_submit_seq = 0;

    // Native Multi-Queue 1:1 Replay (.smcl v4.1): up to 4 hardware queues on qf_idx (inherited from VkDeviceCtx)
    bool seen_mq = false;
    bool schedule_single_queue = false;
    VkSemaphore upload_sem = VK_NULL_HANDLE;
    uint64_t upload_sem_val = 0;
    uint64_t upload_completed_val = 0;
    uint64_t last_upload_waited[4]{};
    // Per-lane completion timeline semaphores + deadlock-free DAG reachability tracker
    // Guarantees q_slots[3] (upload) NEVER overwrites memory still being read by resolved submits on q_slots[0..2]!
    VkSemaphore lane_done_sem[3]{};
    uint64_t lane_done_val[3]{};
    uint64_t lane_completed_val[3]{};
    uint64_t lane_cp_reset_val[3]{};
    uint64_t last_lane_waited_by_upload[3]{};
    // Dedicated readback timeline semaphore & lane (lane 4 -> q_readback), decoupling D2H from upload_sem.
    static constexpr uint8_t kMqReadbackLane = 4u;
    VkSemaphore tap_rb_sem = VK_NULL_HANDLE;
    uint64_t tap_rb_sem_val = 0ull;
    uint64_t last_lane_waited_by_rb[3]{};
    uint64_t last_upload_waited_by_rb = 0ull;
    uint64_t pending_render_rb_wait = 0ull;
    uint64_t pending_upload_rb_wait = 0ull;
    uint64_t last_rb_waited[4]{};
    uint64_t taint_rb_ticket = 0ull;
    std::unordered_map<VkImage, uint64_t> present_img_rb_ticket;
    VkSemaphore readback_sem() const noexcept { return tap_rb_sem ? tap_rb_sem : upload_sem; }
    void require_render_rb_wait(uint64_t ticket) noexcept {
        if (ticket > pending_render_rb_wait && ticket > last_present_waited_val) pending_render_rb_wait = ticket;
    }
    void require_upload_rb_wait(uint64_t ticket) noexcept {
        if (ticket > pending_upload_rb_wait && ticket > last_present_waited_val) pending_upload_rb_wait = ticket;
    }
    void check_present_img_rb_wait(VkImage im) noexcept {
        if (!im || present_img_rb_ticket.empty()) return;
        auto it = present_img_rb_ticket.find(im);
        if (it == present_img_rb_ticket.end()) return;
        if (it->second <= last_present_waited_val) {
            present_img_rb_ticket.erase(it);
            return;
        }
        require_render_rb_wait(it->second);
        require_upload_rb_wait(it->second);
    }
    // Incremental O(log N) DAG tracker + cross-frame dynamic wait-before-signal reorderer + interval WAR tracker
    smrast::sync::IncrementalDagTracker dag_tracker;
    smrast::sync::PendingMqReorderQueue mq_reorderer;
    smrast::sync::IntervalHazardTracker hazard_tracker;
    std::vector<smrast::sync::IntervalHazardTracker::MemSpan> pending_upload_spans;
    bool mq_dynamic_reorder = true;
    uint64_t lane_resolved_val(uint8_t l) const noexcept { return dag_tracker.lane_resolved(l); }
    VkFence mq_present_fences[NUM_SLOTS]{};
    bool mq_present_inflight[NUM_SLOTS]{};
    uint64_t mq_present_lane_val[NUM_SLOTS][3]{};
    uint64_t mq_present_upload_val[NUM_SLOTS]{};
    uint64_t mq_present_rb_val[NUM_SLOTS]{};
    struct LastLaneSubmitDiag {
        const char* kind = "none";
        uint64_t val = 0, mq_seq = 0, sparse_seq = 0;
        uint32_t n_subs = 0, n_cbs = 0;
        struct W { VkSemaphore sem = VK_NULL_HANDLE; uint64_t id = 0, val = 0; uint8_t is_tl = 0; };
        std::vector<W> waits;
        std::vector<W> sigs;
    };
    LastLaneSubmitDiag last_lane_sub[3]{};
    VkFence aux_fence = VK_NULL_HANDLE;
    struct MqExecSlot {
        VkCommandPool cp = VK_NULL_HANDLE;
        std::vector<VkCommandBuffer> cbs;
        VkFence fence = VK_NULL_HANDLE;
        uint64_t lane_seq = 0;
        VkQueryPool ts_pool = VK_NULL_HANDLE;
        uint32_t ts_pool_pairs = 0u;
        std::vector<VkCommandBuffer> ts_cbs;
        uint32_t ts_active_pairs = 0u;
        uint64_t ts_fid = 0ull;
    };
    std::vector<MqExecSlot> mq_free[5];
    std::deque<MqExecSlot> mq_inflight[5];
    std::unordered_map<uint64_t, VkSemaphore> sems;
    std::unordered_set<uint64_t> bin_sem_gpu_signaled;
    uint64_t stat_mq_submits = 0;
    uint64_t stat_submit_chunks_split = 0;
    bool gpu_ts_enabled = false;
    uint64_t cur_bench_fid = 0ull;
    std::vector<smrast::common::SmGpuTsRawTick> bench_gpu_ts_raw;
    std::vector<smrast::common::SmGpuTsInterval> bench_gpu_ts_intervals;
    std::vector<VkQueryPool> abandoned_ts_pools;
    smrast::common::SmGpuTsSummary bench_gpu_ts_summary{};
    void reset_gpu_ts_samples() {
        bench_gpu_ts_raw.clear();
        bench_gpu_ts_intervals.clear();
        bench_gpu_ts_summary = {};
    }
    bool prepare_slot_gpu_ts(MqExecSlot& ms, uint64_t fid, uint32_t num_pairs = 1u);
    void flush_gpu_ts_samples();

    // Inline zero-VA-shift GPU updates (vkCmdUpdateBuffer) for zero-stall HOST_VISIBLE updates
    struct PendingUpd {
        VkBuffer dst;
        size_t data_off;
        VkDeviceSize dst_off;
        VkDeviceSize size;
    };
    struct PendingQReset {
        VkQueryPool qp;
        uint32_t first;
        uint32_t count;
    };
    std::vector<PendingUpd> pending_upds;
    std::vector<uint8_t> pending_upd_bytes;
    std::vector<PendingQReset> pending_qresets;
    // Persistent 64 MB mapped HOST_VISIBLE staging ring + batched vkCmdCopyBuffer (v4.2 fast-path)
    struct PendingCopyGroup {
        VkBuffer dst = VK_NULL_HANDLE;
        std::vector<VkBufferCopy> regions;
        bool disjoint = false;
    };
    struct StagingRelease {
        VkSemaphore sem = VK_NULL_HANDLE;
        uint64_t sem_val = 0;
        uint64_t new_tail = 0;
        uint32_t new_scatter_tail = UINT32_MAX;
    };
    struct ScatterCopyChunk {
        uint32_t src_dw = 0u;
        uint32_t dst_dw = 0u;
        uint32_t dw_cnt = 0u;
        uint32_t pad    = 0u;
    };
    VkDescriptorSetLayout scatter_dsl = VK_NULL_HANDLE;
    VkPipelineLayout      scatter_pl  = VK_NULL_HANDLE;
    VkPipeline            scatter_pipe = VK_NULL_HANDLE;
    VkBuffer              scatter_desc_buf = VK_NULL_HANDLE;
    VkDeviceMemory        scatter_desc_mem = VK_NULL_HANDLE;
    ScatterCopyChunk*     scatter_desc_ptr = nullptr;
    uint32_t              scatter_desc_cap = 0u;
    uint32_t              scatter_desc_head = 0u;
    uint32_t              scatter_desc_tail = 0u;
    bool                  scatter_init_tried = false;
    std::vector<ScatterCopyChunk> scratch_scatter_chunks;
    std::vector<VkBufferCopy>     scratch_scatter_fb_regs;
    std::unordered_set<VkBuffer>  ssbo_capable_bufs;
    bool ensure_scatter_copy_pipe();
    VkBuffer staging_ring_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_ring_mem = VK_NULL_HANDLE;
    uint8_t* staging_ring_ptr = nullptr;
    uint64_t staging_ring_cap = 0;
    uint64_t staging_head = 0;
    uint64_t staging_tail = 0;
    bool staging_ring_failed = false;
    bool has_staging_in_batch = false;
    uint8_t pending_war_lane_mask = 0u;
    std::deque<StagingRelease> staging_inflight;
    std::vector<PendingCopyGroup> pending_copy_groups;
    std::vector<VkCopyDescriptorSet> scratch_cps;
    // Compiled trace pipeline-hint & lazy frame-fence retirement state
    bool seen_compiled_hint = false;
    uint16_t cur_frame_safe_depth = 1u;
    uint64_t replay_frame_seq = 1ull;
    bool cur_exec_is_init = true;
    size_t cur_frame_last_submit_off = 0u;
    bool pending_lazy_retire = false;
    std::unordered_map<uint64_t, VkBuffer> mem_alias_bufs;
    std::unordered_map<uint64_t, VkDeviceSize> mem_alias_sizes;
    std::unordered_map<uint64_t, uint64_t> mem_ded_buf_id;
    std::unordered_map<uint64_t, uint64_t> mem_full_buf_id; // existing app buffer covering (mid, 0..mem_size) with TRANSFER_DST
    std::unordered_set<uint64_t> mem_alias_failed;
    std::unordered_map<uint64_t, bool> ds_is_uab;
    std::unordered_map<uint64_t, bool> ds_is_uab_uwp; // UAB + VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT
    // Per-(dsid, binding) frame write generation for UAB sets (capped at 4M slots/binding).
    static constexpr uint32_t kMaxTrackedUabSlots = 4u << 20;
    std::unordered_map<uint64_t, std::unordered_map<uint32_t, std::vector<uint32_t>>> uab_slot_write_gen;
    std::vector<uint64_t> scratch_mutated_uab_prev_ds;
    FrameEpochWatermark frame_watermarks[16]{};
    bool is_ds_uab(uint64_t dsid) const noexcept {
        auto it = ds_is_uab.find(dsid);
        return it != ds_is_uab.end() && it->second;
    }
    bool is_ds_uab_uwp(uint64_t dsid) const noexcept {
        auto it = ds_is_uab_uwp.find(dsid);
        return it != ds_is_uab_uwp.end() && it->second;
    }
    bool uab_range_written_this_frame(uint64_t dsid, uint32_t binding, uint32_t ae, uint32_t cnt, uint32_t gen) const noexcept {
        if (cnt == 0u) return false;
        if (ae > kMaxTrackedUabSlots || cnt > kMaxTrackedUabSlots - ae) return true;
        auto dit = uab_slot_write_gen.find(dsid);
        if (dit == uab_slot_write_gen.end()) return false;
        auto bit = dit->second.find(binding);
        if (bit == dit->second.end()) return false;
        const auto& v = bit->second;
        const size_t end = std::min<size_t>(v.size(), (size_t)ae + cnt);
        for (size_t i = ae; i < end; ++i) {
            if (v[i] == gen) return true;
        }
        return false;
    }
    void uab_mark_range_written(uint64_t dsid, uint32_t binding, uint32_t ae, uint32_t cnt, uint32_t gen) {
        if (cnt == 0u || ae > kMaxTrackedUabSlots || cnt > kMaxTrackedUabSlots - ae) return;
        auto& v = uab_slot_write_gen[dsid][binding];
        const size_t need = (size_t)ae + cnt;
        if (v.size() < need) v.resize(std::max<size_t>(need, std::min<size_t>(kMaxTrackedUabSlots, v.size() ? v.size() * 2u : 1024u)), 0u);
        for (size_t i = ae; i < need; ++i) v[i] = gen;
    }
    const std::vector<uint32_t>* uab_find_gen_vec(uint64_t dsid, uint32_t binding) const noexcept {
        auto dit = uab_slot_write_gen.find(dsid);
        if (dit == uab_slot_write_gen.end()) return nullptr;
        auto bit = dit->second.find(binding);
        return (bit != dit->second.end()) ? &bit->second : nullptr;
    }
    void uab_copy_range_gen(uint64_t src_id, uint32_t sb, uint32_t sae,
                            uint64_t dst_id, uint32_t db, uint32_t dae, uint32_t cnt) {
        if (cnt == 0u || dae > kMaxTrackedUabSlots || cnt > kMaxTrackedUabSlots - dae) return;
        const auto* sv = uab_find_gen_vec(src_id, sb);
        if (!sv || sae >= sv->size()) {
            // Source range has generation 0 (never authored in a tracked frame): zero destination slots only if present.
            auto dit = uab_slot_write_gen.find(dst_id);
            if (dit == uab_slot_write_gen.end()) return;
            auto bit = dit->second.find(db);
            if (bit == dit->second.end()) return;
            auto& dv = bit->second;
            const size_t end = std::min<size_t>(dv.size(), (size_t)dae + cnt);
            for (size_t i = dae; i < end; ++i) dv[i] = 0u;
            return;
        }
        const size_t s_avail = std::min<size_t>(cnt, sv->size() - sae);
        if (src_id == dst_id && sb == db) {
            auto& dv = uab_slot_write_gen[dst_id][db];
            const size_t need = (size_t)dae + s_avail;
            if (dv.size() < need) dv.resize(std::max<size_t>(need, std::min<size_t>(kMaxTrackedUabSlots, dv.size() * 2u)), 0u);
            if (s_avail > 0u) std::memmove(dv.data() + dae, dv.data() + sae, s_avail * sizeof(uint32_t));
            const size_t zend = std::min<size_t>(dv.size(), (size_t)dae + cnt);
            for (size_t i = need; i < zend; ++i) dv[i] = 0u;
            return;
        }
        bool any_nz = false;
        for (size_t k = 0u; k < s_avail; ++k) { if ((*sv)[sae + k] != 0u) { any_nz = true; break; } }
        if (!any_nz) {
            auto dit = uab_slot_write_gen.find(dst_id);
            if (dit == uab_slot_write_gen.end()) return;
            auto bit = dit->second.find(db);
            if (bit == dit->second.end()) return;
            auto& dv = bit->second;
            const size_t end = std::min<size_t>(dv.size(), (size_t)dae + cnt);
            for (size_t i = dae; i < end; ++i) dv[i] = 0u;
            return;
        }
        auto& dv = uab_slot_write_gen[dst_id][db];
        const size_t need = (size_t)dae + s_avail;
        if (dv.size() < need) dv.resize(std::max<size_t>(need, std::min<size_t>(kMaxTrackedUabSlots, dv.size() ? dv.size() * 2u : 1024u)), 0u);
        std::memcpy(dv.data() + dae, sv->data() + sae, s_avail * sizeof(uint32_t));
        const size_t zend = std::min<size_t>(dv.size(), (size_t)dae + cnt);
        for (size_t i = need; i < zend; ++i) dv[i] = 0u;
    }
    // Scratch buffers for BARRIER decoding in record_cb_blob_into (avoid per-barrier heap allocs).
    std::vector<VkMemoryBarrier> scratch_mb1;
    std::vector<VkBufferMemoryBarrier> scratch_bb1;
    std::vector<VkImageMemoryBarrier> scratch_ib1;
    std::vector<VkMemoryBarrier2> scratch_mb2;
    std::vector<VkBufferMemoryBarrier2> scratch_bb2;
    std::vector<VkImageMemoryBarrier2> scratch_ib2;
    std::unordered_map<uint64_t, DsBindEpoch> bound_non_uab_ds;
    uint64_t retired_submit_seq = 0ull;
    bool cur_rec_is_mq = false;
    uint8_t cur_rec_mq_lane = 0u;
    uint64_t cur_rec_mq_target_val = 0ull;
    std::vector<uint64_t> scratch_mutated_ds;
    std::vector<uint8_t> scratch_reloc_buf;
    std::vector<uint64_t> scratch_w_dsids;
    std::vector<uint64_t> scratch_cp_dst_dsids;
    std::vector<VkCopyDescriptorSet> scratch_rename_copies;
    std::vector<DsInitSpan> scratch_ds_ovw;
    std::vector<DsInitSpan> scratch_ds_unmod;
    std::vector<uint64_t> scratch_still_mut_ds;
    std::vector<VkBufferCopy> scratch_copy_regs;
    DsRenameTracker ds_renamer;
    DsRecyclePool ds_recycler;
    uint64_t ds_recycle_last_poll_frame = 0ull;

    void reap_ds_recycler() {
        if (device_lost || sync_faulted || sync_mode) return;
        if (ds_recycler.retired_count() == 0u) return;
        ds_recycler.reap(retired_submit_seq, lane_cp_reset_val);
    }
    void reap_all_ds_recycler() {
        if (device_lost || sync_faulted || sync_mode) return;
        if (ds_recycler.retired_count() == 0u) return;
        if (mq_reorderer.pending_count() > 0u || !pending_v2_commits.empty() || dag_tracker.unresolved_count() > 0u) return;
        if (!mq_inflight[0].empty() || !mq_inflight[1].empty() || !mq_inflight[2].empty()) return;
        ds_recycler.reap_all();
    }

    static bool ds_rename_enabled() noexcept {
        static const bool en = (getenv("SMRAST_NO_DS_RENAME") == nullptr || atoi(getenv("SMRAST_NO_DS_RENAME")) == 0);
        return en;
    }

    void resolve_ds_hazards(const std::vector<uint64_t>& mutated_ds, bool prev_frame_only = false);
    void wait_frame_epoch_watermark(uint64_t target_frame_seq);
    void resolve_or_rename_ds_hazards(bool is_copy);
    struct CoalescedMqSub {
        std::vector<VkSemaphoreSubmitInfo> w_infos;
        std::vector<VkCommandBufferSubmitInfo> cb_infos;
        std::vector<VkSemaphoreSubmitInfo> s_infos;
        std::vector<SmClSemOpV2> dag_w;
        std::vector<SmClSemOpV2> dag_s;
    };
    bool coal_active = false;
    bool in_coal_recording = false;
    uint8_t coal_lane = 0u;
    MqExecSlot coal_ms{};
    uint64_t coal_cand_lane_val = 0ull;
    uint64_t coal_new_upload_waited = 0ull;
    bool coal_inline_had_pre = false;
    bool coal_inline_had_staging = false;
    uint64_t coal_inline_staging_end = 0ull;
    uint64_t last_inline_upload_lane0_val = 0ull;
    uint64_t last_lane0_upload_waited[4] = {0ull, 0ull, 0ull, 0ull};
    uint64_t coal_new_lane0_up_waited = 0ull;
    size_t coal_total_cbs = 0u;
    std::vector<CoalescedMqSub> coal_subs;
    void flush_coalesced_mq();

    // Reusable hot-path scratch buffers to eliminate per-command heap allocations
    SmSecCmd scratch_cmd;
    std::vector<VkDescriptorSet> scratch_ds;
    std::vector<VkBuffer> scratch_vb;
    std::vector<VkDeviceSize> scratch_vbo;
    std::vector<VkRenderingAttachmentInfo> scratch_cols;
    std::vector<VkWriteDescriptorSet> scratch_ws;
    std::vector<VkDescriptorBufferInfo> scratch_bis;
    std::vector<VkDescriptorImageInfo> scratch_iis;
    std::vector<VkBufferView> scratch_tvs;
    struct ScratchWsRef { uint8_t kind; size_t off; };
    std::vector<ScratchWsRef> scratch_wrefs;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    std::vector<VkAccelerationStructureKHR> scratch_as;
    std::vector<VkWriteDescriptorSetAccelerationStructureKHR> scratch_as_w;
#endif
    // Flat reusable scratch for PUSH_DESC (0 heap allocs per command)
    std::vector<VkWriteDescriptorSet> scratch_pd_ws;
    std::vector<VkWriteDescriptorSet> scratch_pd_out_ws;
    std::vector<ScratchWsRef> scratch_pd_refs;
    std::vector<VkDescriptorBufferInfo> scratch_pd_bis;
    std::vector<VkDescriptorImageInfo> scratch_pd_iis;
    std::vector<VkBufferView> scratch_pd_tvs;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    std::vector<VkAccelerationStructureKHR> scratch_pd_as;
    std::vector<VkWriteDescriptorSetAccelerationStructureKHR> scratch_pd_asw;
#endif
    // Flat reusable scratch for SMCL_OP_UPLOAD_BATCH (0 nested vector allocs)
    struct ScratchUbSpan { uint64_t off; uint32_t len; };
    struct ScratchUbGrp  { uint64_t mid; uint32_t span_off; uint32_t span_cnt; };
    std::vector<ScratchUbGrp>  scratch_ub_grps;
    std::vector<ScratchUbSpan> scratch_ub_spans;
    struct BurstDeltaSpan { uint64_t mid; uint64_t lo; uint64_t hi; };
    std::vector<BurstDeltaSpan> scratch_burst_spans;
    void flush_buf_delta_burst();
    // Reusable per-CB recording context (avoids constructing 32 vectors per CB)
    SecCmdRecCtx* scratch_rec_ctx = nullptr;
    static void destroy_rec_ctx(SecCmdRecCtx* p);

    // Shared blob caches + current prefetched frame (set by main loop)
    SharedBlobCache* shared_cb_cache = nullptr;
    SharedBlobCache* shared_chunk_cache = nullptr;
    const PrefetchedFrame* cur_prefetched = nullptr;

    // Per-stage timing accumulators (ms) & structural perf telemetry
    enum class DrainReason : uint8_t {
        Unknown = 0,
        InitBoundary = 1,
        BenchBegin = 2,
        BenchEnd = 3,
        Eof = 4,
        MemHazard = 5,
        DsHazard = 6,
        FrameSlot = 7,
        TapBoundary = 8,
        Checkpoint = 9,
        Other = 10,
    };
    double prof_mem_ms = 0.0;
    double prof_pipe_ms = 0.0;
    double prof_ds_ms = 0.0;
    double prof_cb_rec_ms = 0.0;
    double prof_submit_ms = 0.0;
    double prof_wait_ms = 0.0;
    double prof_tap_freeze_ms = 0.0;
    double prof_tap_resolve_ms = 0.0;
    std::atomic<uint64_t> prof_tap_resolve_ns{0};
    double prof_tap_harvest_wait_ms = 0.0;
    bool in_steady_state = false;
    uint64_t stat_drains = 0;
    uint64_t stat_drains_steady = 0;
    uint64_t stat_drains_by_reason[11]{};
    uint64_t stat_wait_mq_lanes = 0;
    uint64_t stat_drain_mem = 0, stat_drain_ds = 0, stat_drain_frame = 0, stat_drain_other = 0;
    uint64_t stat_staging_copies = 0;
    uint64_t stat_staging_bytes = 0;
    uint64_t stat_batches_submitted = 0;
    // Tap dual-slot & concurrency telemetry
    uint64_t stat_tap_slot_submits[2]{};
    uint64_t stat_tap_slot_alternations = 0;
    int32_t  tap_last_submit_slot = -1;
    uint32_t stat_tap_max_pending_epochs = 0;
    uint64_t stat_tap_immediate_harvests = 0;

    std::vector<VkDescriptorPool> dp_list;
    std::vector<VkDescriptorPool> dp_uab_list;
    std::vector<VkDescriptorPool> dp_custom_list;
    struct DslMeta {
        bool is_uab = false;
        bool is_uab_uwp = false;
        bool is_host_only = false;
        bool has_mutable = false;
        bool has_var_cnt = false;
        bool has_inline_uniform = false;
        int32_t var_binding = -1;
        std::vector<std::vector<VkDescriptorType>> mut_lists;
        std::vector<std::pair<VkDescriptorType, uint32_t>> bindings;
        std::vector<std::pair<uint32_t, uint32_t>> binding_counts;
        VkDescriptorPool cached_pool = VK_NULL_HANDLE;
        bool fits_binding(uint32_t b, uint32_t start, uint32_t count, uint32_t var_cnt) const noexcept {
            for (const auto& kv : binding_counts) {
                if (kv.first == b) {
                    const uint32_t lim = (has_var_cnt && var_binding >= 0 && b == static_cast<uint32_t>(var_binding))
                                             ? std::min(kv.second, var_cnt)
                                             : kv.second;
                    return static_cast<uint64_t>(start) + static_cast<uint64_t>(count) <= static_cast<uint64_t>(lim);
                }
            }
            return false;
        }
    };
    std::unordered_map<uint64_t, DslMeta> dsl_metas;

    // VVL-clean compute descriptor numeric-type compatibility resolver (e.g. DXVK ClearUAVFloat on R32_UINT,
    // ClearUAVUint on R32_SFLOAT): creates bit-exact same-width alias views + cached compat DS on demand.
    struct CompImgBinding {
        uint32_t set = 0u;
        uint32_t binding = 0u;
        uint8_t is_buffer = 0u; // 0 = ImageView, 1 = BufferView (Dim==Buffer)
        uint8_t num_type = 3u;  // 0 = FLOAT, 1 = UINT, 2 = SINT
    };
    struct ImgViewCreateRec {
        uint64_t iid = 0ull;
        VkImageViewCreateInfo vci{};
        uint8_t ext_mask = 0u;
        VkImageUsageFlags ext_usage = 0u;
        float ext_min_lod = 0.0f;
        uint32_t ext_slice_off = 0u;
        uint32_t ext_slice_cnt = 0u;
    };
    struct BufViewCreateRec {
        uint64_t bid = 0ull;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkDeviceSize offset = 0ull;
        VkDeviceSize range = 0ull;
        uint64_t usage2 = 0ull;
    };
    struct DsSlotView {
        VkDescriptorType desc_type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
        uint64_t view_id = 0ull; // ImageView id or BufferView id
        uint64_t samp_id = 0ull;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };
    std::unordered_map<uint64_t, std::vector<CompImgBinding>> spv_comp_img_bindings;
    std::unordered_map<uint64_t, uint64_t> comp_pipe_spv_key;
    std::unordered_map<uint64_t, ImgViewCreateRec> img_view_recs;
    std::unordered_map<uint64_t, BufViewCreateRec> buf_view_recs;
    std::unordered_map<uint64_t, uint64_t> ds_to_dsl;
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, DsSlotView>> ds_slot_views; // dsid -> ((binding<<32)|elem) -> slot
    std::unordered_map<uint64_t, std::unordered_map<uint32_t, VkImageView>> compat_iviews;  // vid -> fmt -> alias VkImageView
    std::unordered_map<uint64_t, std::unordered_map<uint32_t, VkBufferView>> compat_bviews; // bvid -> fmt -> alias VkBufferView
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, VkDescriptorSet>> compat_ds_cache; // dsid -> pipe_key -> compat VkDescriptorSet

    static uint8_t format_numeric_type(VkFormat fmt) noexcept;
    static VkFormat twin_format_for_numeric_type(VkFormat fmt, uint8_t want_type) noexcept;
    static std::vector<CompImgBinding> extract_comp_img_bindings(const uint32_t* words, size_t nwords);
    VkImageView get_or_create_compat_iview(uint64_t vid, VkFormat twin_fmt);
    VkBufferView get_or_create_compat_bview(uint64_t bvid, VkFormat twin_fmt);
    struct CompDsRestore { uint32_t set; VkPipelineLayout pl; VkDescriptorSet orig_ds; };
    void prepare_compat_comp_ds(VkCommandBuffer cb, uint64_t comp_pipe_id,
                                const VkPipelineLayout* set_pls, const uint64_t* set_dsids,
                                std::vector<CompDsRestore>& restores);

    // Dummy fallback descriptors (only used if a non-zero handle is unexpectedly missing, or null sampler)
    VkBuffer dummy_buf = VK_NULL_HANDLE;
    VkDeviceMemory dummy_buf_mem = VK_NULL_HANDLE;
    VkBufferView dummy_bview = VK_NULL_HANDLE;
    VkImage dummy_img = VK_NULL_HANDLE;
    VkDeviceMemory dummy_img_mem = VK_NULL_HANDLE;
    VkImageView dummy_view = VK_NULL_HANDLE;
    VkSampler dummy_samp = VK_NULL_HANDLE;

    // Readback staging buffer
    struct ReadbackSlot {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint8_t* ptr = nullptr;
        VkDeviceSize cap = 0;
    };
    static constexpr uint32_t kTapRbSlots = 16u;
    uint32_t active_tap_rb_slots = kTapRbSlots;
    ReadbackSlot rb_ring[kTapRbSlots]{};
    ReadbackSlot tap_ib_miss_ring[kTapRbSlots]{};
    std::unordered_set<uint64_t> tap_dyn_ind_ib_bufs;
    struct TapResolveScratch {
        std::vector<uint32_t> draw_ids;
        std::vector<uint64_t> pixel_asset_hashes;
        std::vector<uint8_t>  pixel_prov_u8;
        std::vector<uint32_t> pixel_asset_ids;
        std::vector<uint32_t> pixel_group_ids;
        std::vector<uint64_t> pixel_img_ids;
    };
    std::mutex tap_resolve_pool_mu;
    std::vector<std::unique_ptr<TapResolveScratch>> tap_resolve_pool;
    uint32_t rb_ring_idx = 0u;
    uint32_t pending_ind_ib_epochs = 0u;
    void flush_pending_ind_ib_for_buf(uint64_t buf_id);
    void flush_pending_ind_ib_for_mem(uint64_t mem_id);
    // Declared strictly BEFORE tap_writer so reverse destruction never tears down slot guards while workers run.
    mutable std::mutex tap_slot_mtx_;
    std::condition_variable tap_slot_cv_;
    uint32_t rb_refs[kTapRbSlots]{};
    static constexpr uint32_t kTapStagingSlots = 12u;
    uint32_t active_tap_staging_slots = kTapStagingSlots;
    uint32_t staging_refs[kTapStagingSlots]{};
    static constexpr uint32_t kPresentRbSlots = 12u;
    uint32_t present_refs[kPresentRbSlots]{};
    ReadbackSlot present_rb_ring[kPresentRbSlots]{}; // dedicated present PPM ring (isolated from asset Tap ring; N01)
    struct PendingPresentReadback {
        bool pending = false;
        bool faulted = false;
        bool log_frame = false;
        uint64_t fid = 0ull;
        uint64_t wait_sem_val = 0ull;
        uint32_t w = 0u, h = 0u;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        size_t bpp = 4u;
        size_t bytes = 0u;
        std::string out_path;
    };
    PendingPresentReadback present_pending[kPresentRbSlots]{};
    uint32_t present_rb_idx = 0u;
    uint64_t last_present_fid = UINT64_MAX;
    uint64_t last_present_sem_val = 0ull;
    uint64_t last_present_waited_val = 0ull;
    smrast::tap::AsyncTapWriter tap_writer;
    VkBuffer rb_buf = VK_NULL_HANDLE;
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    uint8_t* rb_ptr = nullptr;
    VkDeviceSize rb_cap = 0;

    // Buffered SMCL_OP_SUBMIT_MQ_V2 awaiting SMCL_OP_SUBMIT_COMMIT (N02: failed commits discarded with 0 GPU side effects)
    struct PendingV2Commit {
        uint64_t submit_id = 0;
        uint64_t fid = 0;
        uint8_t qslot = 0;
        std::vector<SmClSemOpV2> waits;
        std::vector<SmClSemOpV2> sigs;
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> blobs;
    };
    std::unordered_map<uint64_t, PendingV2Commit> pending_v2_commits;
    std::deque<uint64_t> pending_v2_order;
    struct RegisteredQueueRec { uint32_t family = 0; uint32_t index = 0; uint8_t qslot = 0; };
    std::unordered_map<uint64_t, RegisteredQueueRec> registered_queues;

    // Fail-closed counters
    uint64_t stat_img_ovl_dedicated = 0;
    uint64_t stat_img_fit_size = 0;
    uint64_t stat_img_fit_align = 0;
    uint64_t stat_img_fit_mti = 0;
    uint64_t stat_img_bind_fail = 0;
    uint64_t stat_img_alias_broken = 0;
    uint64_t stat_iview_fail = 0;
    uint64_t stat_bview_fail = 0;
    uint64_t stat_samp_fail = 0;
    uint64_t stat_mod_fail = 0;
    uint64_t stat_pl_fail = 0;
    uint64_t stat_bda_exact = 0;
    uint64_t stat_bda_reloc = 0;
    uint64_t stat_bda_cr_fallback = 0;
    uint64_t stat_sparse_binds = 0;
    uint64_t stat_sparse_fail = 0;
    uint64_t stat_mem_fail = 0;
    uint64_t stat_buf_fail = 0;
    uint64_t stat_buf_bind_fail = 0;
    uint64_t stat_img_fail = 0;
    uint64_t stat_pipe_fail = 0;
    uint64_t stat_ds_fail = 0;
    uint64_t stat_dsl_fail = 0;
    uint64_t stat_missing_handle = 0;
    uint64_t stat_destroys = 0;
    uint64_t stat_suspended_batches = 0;
    uint64_t stat_pipes_deferred = 0;
    uint64_t stat_pipes_compiled = 0;
    uint64_t stat_mem_write_miss = 0;
    uint64_t stat_xor_ops = 0;
    uint64_t stat_submit_fail = 0;
    uint64_t stat_chunks_replayed = 0;
    uint64_t stat_as_built = 0;
    uint64_t stat_trace_rays = 0;
    uint64_t stat_sbt_patched = 0;
    uint64_t stat_qpool_ops = 0;
    bool device_lost = false;
    VkPipelineCache pcache = VK_NULL_HANDLE;
    std::string pcache_path;
    smrast::common::PcacheFileState pcache_state_{};
    std::mutex pcache_save_mtx_;
    std::atomic<uint32_t> stat_first_pipes_cnt{0};
    double first_10_pipes_compile_ms = 0.0;
    std::mutex first_pipes_mtx_;
    bool warmup_parallel_ = false;
    std::mutex pipe_maps_mtx_;
    struct LazyPipeRec {
        uint8_t op = 0;
        std::vector<uint8_t> payload;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkRenderPass rp = VK_NULL_HANDLE;
        std::vector<VkShaderModule> stage_mods;
        std::vector<uint64_t> stage_spv_keys; // content-addressed SPIR-V key (immune to VkShaderModule handle reuse!)
    };
    std::unordered_map<uint64_t, uint64_t> mod_spv_key;
    std::unordered_map<uint64_t, LazyPipeRec> lazy_pipes;
    std::unordered_map<uint64_t, LazyPipeRec> tap_saved_gfx_pipes;
    std::unordered_map<uint64_t, LazyPipeRec> tap_saved_comp_pipes;
    std::vector<VkShaderModule> deferred_mods;
    std::vector<VkPipelineLayout> deferred_pls;
    std::vector<VkRenderPass> deferred_rps;
    std::string cur_pool_dir;
    const ZstdDec* cur_zstd = nullptr;

    // Unified Replay Data Export (GBuffer / Pre-UI / ID-Pass / Auto-ROI / Dual-Pass Hide)
    SmReplayTapConfig tap_cfg;
    // Track B: Universal O(1) Asset-Side Path & Semantic Index (SMAS01) + upload-time tagging caches
    SmAssetIndex asset_index;
    smrast::asset::Smas02MmapIndex smas02_index;
    uint64_t stat_asset_ambiguous = 0;
    bool asset_tag_active = false;
    struct BufMemBind { uint64_t mem_id = 0; uint64_t off = 0; };
    std::unordered_map<uint64_t, BufMemBind> buf_bind_mem;
    std::unordered_map<uint64_t, std::vector<uint8_t>> buf_cpu_shadows; // static IB/staging copies for O(1) IB slice hashing
    std::unordered_map<uint64_t, uint32_t> img_asset_id;               // img_id -> unique asset_id (0 if ambiguous/miss)
    std::unordered_map<uint64_t, SmAssetLookupTag> img_asset_tag;      // img_id -> full lossless SMAS02/SMAS01 lookup tag (N11)
    std::unordered_map<uint64_t, uint64_t> img_content_hash;           // img_id -> stable BCn/pixel mip content hash (Track B universal provenance)
    std::unordered_map<uint64_t, uint32_t> img_content_hash_dim;       // img_id -> min(w,h) of chosen stable mip (prefers lowest >= 64)
    std::unordered_map<uint64_t, uint8_t>  img_content_hash_degen;     // img_id -> 1 if stored mip is constant/zero placeholder
    std::unordered_map<uint64_t, uint64_t> view_to_img_id;             // view_id -> img_id (O(1) CPU mirror)
    struct FrozenImgRec {
        uint32_t fmt = 0u, w = 0u, h = 0u, write_ops = 0u;
        uint64_t content_hash = 0ull;
        uint32_t asset_id = 0u;
        SmAssetLookupTag asset_tag{};
        bool has_meta = false;
    };
    CowHashMap<CowDsBindings> ds_img_views;                            // ds_id -> binding -> paged COW array of view_id
    CowHashMap<uint64_t> cow_view_to_img;                              // O(1)-snapshot mirror of view_to_img_id (when asset_tag_active)
    CowHashMap<FrozenImgRec> cow_img_rec;                              // O(1)-snapshot mirror of img_metas/hash/asset (when asset_tag_active)
    inline void cow_sync_img_meta_fields(uint64_t iid, uint32_t fmt, uint32_t w, uint32_t h, uint32_t write_ops) {
        FrozenImgRec& r = cow_img_rec.get_or_emplace(iid);
        r.fmt = fmt; r.w = w; r.h = h; r.write_ops = write_ops; r.has_meta = true;
    }
    inline void cow_erase_img_meta(uint64_t iid) {
        const FrozenImgRec* c = cow_img_rec.find(iid);
        if (!c) return;
        if (c->content_hash == 0ull && c->asset_id == 0u && !c->asset_tag.hit) {
            cow_img_rec.erase(iid);
        } else {
            FrozenImgRec& r = cow_img_rec.get_or_emplace(iid);
            r.fmt = 0u; r.w = 0u; r.h = 0u; r.write_ops = 0u; r.has_meta = false;
        }
    }
    inline void cow_sync_img_hash(uint64_t iid, uint64_t h) {
        const FrozenImgRec* c = cow_img_rec.find(iid);
        if (c && c->content_hash == h) return;
        cow_img_rec.get_or_emplace(iid).content_hash = h;
    }
    inline void cow_sync_img_tag(uint64_t iid, const SmAssetLookupTag& tag) {
        cow_img_rec.get_or_emplace(iid).asset_tag = tag;
    }
    inline void cow_sync_img_asset_id(uint64_t iid, uint32_t aid) {
        const FrozenImgRec* c = cow_img_rec.find(iid);
        if (c && c->asset_id == aid) return;
        cow_img_rec.get_or_emplace(iid).asset_id = aid;
    }
    struct SmDsBufBinding { uint64_t buf_id = 0; uint64_t off = 0; uint64_t rng = 0; };
    std::unordered_map<uint64_t, std::unordered_map<uint32_t, std::vector<SmDsBufBinding>>> ds_bufs;

    // Universal GPU Render-Graph Shadow Taint Propagation (Zero Heuristics, BDA, Budgeted P2-03)
    // Default budget: 64 MiB (vs legacy fixed 296 MiB = 4.6x VRAM reduction); override via SMRAST_TAINT_BUDGET_MB.
    uint32_t taint_ds_cap          = 262144u;   // 256K descriptor slots (2 MiB HOST_VISIBLE at 64 MiB budget)
    uint32_t taint_pages_cap       = 1048576u;  // 1M x 4KB pages = 4 GB GPU SSBO space (4 MiB DEVICE_LOCAL)
    uint32_t taint_img_lut_cap     = 262144u;   // 256K image slots x 16B (4 MiB HOST_VISIBLE)
    uint32_t taint_img_prov_words  = 13631488u; // ~52 MiB DEVICE_LOCAL (~6.5 full-1080p RTs)
    uint64_t stat_taint_page_overflow = 0ull;
    uint64_t stat_taint_img_overflow  = 0ull;
    struct TaintImgSlice { uint32_t base_word = 0u, w = 0u, h = 0u; };
    bool taint_ready = false;
    bool taint_failed = false;
    VkBuffer taint_ds_buf = VK_NULL_HANDLE;
    VkDeviceMemory taint_ds_mem = VK_NULL_HANDLE;
    uint32_t* taint_ds_ptr = nullptr;
    uint64_t taint_ds_bda = 0ull;
    VkBuffer taint_pages_buf = VK_NULL_HANDLE;
    VkDeviceMemory taint_pages_mem = VK_NULL_HANDLE;
    uint64_t taint_pages_bda = 0ull;
    VkBuffer taint_img_lut_buf = VK_NULL_HANDLE;
    VkDeviceMemory taint_img_lut_mem = VK_NULL_HANDLE;
    uint32_t* taint_img_lut_ptr = nullptr;
    uint64_t taint_img_lut_bda = 0ull;
    VkBuffer taint_img_prov_buf = VK_NULL_HANDLE;
    VkDeviceMemory taint_img_prov_mem = VK_NULL_HANDLE;
    uint64_t taint_img_prov_bda = 0ull;
    VkBuffer taint_cur_out_rt_buf = VK_NULL_HANDLE;
    VkDeviceMemory taint_cur_out_rt_mem = VK_NULL_HANDLE;
    uint64_t taint_cur_out_rt_bda = 0ull;
    uint32_t taint_next_page = 1u;
    uint32_t taint_next_img_word = 1u;
    uint32_t taint_prev_max_img_word = 0u;
    uint32_t taint_static_buf_hits = 0u;
    std::unordered_set<uint64_t> taint_bound_ds_ids;
    std::unordered_map<uint64_t, uint32_t> taint_buf_base_page;
    struct RawBufCacheKey {
        uint64_t bid = 0ull;
        uint64_t off = 0ull;
        uint64_t rng = 0ull;
        uint64_t ver = 0ull;
        bool operator==(const RawBufCacheKey& o) const noexcept {
            return bid == o.bid && off == o.off && rng == o.rng && ver == o.ver;
        }
    };
    struct RawBufCacheKeyHash {
        size_t operator()(const RawBufCacheKey& k) const noexcept {
            uint64_t h = (k.bid * 0x9E3779B97F4A7C15ull) ^ (k.off * 0xBF58476D1CE4E5B9ull) ^
                         (k.rng * 0x94D049BB133111EBull) ^ (k.ver * 0x517CC1B727220A95ull);
            h ^= h >> 33u; h *= 0xff51afd7ed558ccdull; h ^= h >> 33u;
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<RawBufCacheKey, uint32_t, RawBufCacheKeyHash> taint_raw_buf_cache;
    std::unordered_map<uint64_t, TaintImgSlice> taint_img_slices;
    std::unordered_map<uint32_t, uint32_t> taint_slice_ref_cnt;
    std::vector<uint32_t> taint_img_lut_dirty_slots;
    std::unordered_set<uint64_t> taint_dirty_gpu_bufs;
    std::unordered_set<uint64_t> taint_dirty_imgs;
    std::unordered_set<uint32_t> taint_static_slot_set;
    std::vector<uint32_t> taint_static_slots_sorted;
    bool taint_static_slots_dirty = false;
    struct TaintPipeReflect {
        bool ready = false;
        SmSpirvTaintReflect cs_ref;
        SmSpirvTaintReflect vs_ref;
        SmSpirvTaintReflect fs_ref;
    };
    std::unordered_map<uint64_t, TaintPipeReflect> taint_pipe_reflects;
    std::unordered_map<uint64_t, VkPipeline> taint_comp_pipes;
    std::unordered_map<uint64_t, VkPipeline> taint_gfx_pipes;
    std::vector<VkShaderModule> taint_patched_mods;
    struct IbSliceKey {
        uint64_t ib_id = 0ull;
        uint64_t byte_off = 0ull;
        uint32_t idx_cnt = 0u;
        uint32_t idx_type = 0u; // 0=UINT16, 1=UINT32
        uint64_t content_ver = 0ull;
        bool operator==(const IbSliceKey& o) const {
            return ib_id == o.ib_id && byte_off == o.byte_off && idx_cnt == o.idx_cnt &&
                   idx_type == o.idx_type && content_ver == o.content_ver;
        }
    };
    struct IbSliceKeyHash {
        size_t operator()(const IbSliceKey& k) const {
            uint64_t h = k.ib_id ^ (k.byte_off * 0x9E3779B97F4A7C15ull) ^
                         ((uint64_t)k.idx_cnt << 32u) ^ ((uint64_t)(k.idx_type & 1u) << 63u) ^
                         (k.content_ver * 0xBF58476D1CE4E5B9ull);
            h ^= h >> 33u; h *= 0xff51afd7ed558ccdull; h ^= h >> 33u;
            return static_cast<size_t>(h);
        }
    };
    smrast::replay::ResourceVersionTable res_versions;
    uint64_t get_buf_content_ver(uint64_t bid) const {
        const auto st = res_versions.buf_stamp(bid);
        return st.content_version ^ (static_cast<uint64_t>(st.generation) * 0x9E3779B97F4A7C15ull);
    }
    struct IbSliceTag { uint64_t hash = 0; uint32_t asset_id = 0; SmAssetLookupTag lookup{}; };
    void apply_ib_tag_to_draw(SmReplayTapDrawMeta& dm, const IbSliceTag& itag) const {
        dm.ib_slice_hash = itag.hash;
        dm.asset_id = itag.lookup.hit ? itag.lookup.unique_asset_id : itag.asset_id;
        if (itag.lookup.hit) {
            dm.canonical_group_id = itag.lookup.canonical_group_id;
            dm.asset_cand_count = itag.lookup.cand_count;
            dm.asset_evidence = itag.lookup.asset_evidence;
            dm.group_evidence = itag.lookup.group_evidence;
            dm.asset_group_hash = itag.lookup.canonical_group_hash;
        }
        if (dm.asset_group_hash == 0ull && dm.asset_id != 0u) {
            if (const SmAssetEntry* ae = asset_index.get(dm.asset_id)) dm.asset_group_hash = ae->group_hash;
        }
    }
    std::unordered_map<IbSliceKey, IbSliceTag, IbSliceKeyHash> ib_slice_cache; // (ib_id, byte_off, cnt, type) -> cached O(1) tag
    std::unordered_set<uint64_t> ib_slice_cached_bufs;                         // buf_ids with active ib_slice_cache entries
    struct AssetUploadLogRec {
        uint64_t hash = 0;
        uint64_t obj_id = 0;
        uint32_t fmt = 0, w = 0, h = 0;
        uint32_t asset_id = 0;
        bool is_ib = false;
    };
    std::vector<AssetUploadLogRec> asset_upload_log;
    uint64_t stat_asset_tex_hashed = 0, stat_asset_tex_hits = 0;
    uint64_t stat_asset_ib_hashed = 0, stat_asset_ib_hits = 0;
    enum class TapPassMode : uint8_t { OFF = 0, NORMAL = 1, ID_PASS = 2, HIDE = 3 };
    ReadbackSlot tap_staging_ring[kTapStagingSlots]{};
    uint32_t tap_staging_idx = 0u;
    bool tap_staging_dirty = false;
    bool tap_staging_gpu_unwaited = false;
    // Aliases to the currently active tap_staging_ring[tap_staging_idx] slot.
    VkBuffer tap_staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory tap_staging_mem = VK_NULL_HANDLE;
    uint8_t* tap_staging_ptr = nullptr;
    VkDeviceSize tap_staging_cap = 0;
    // Double-buffered DEVICE_LOCAL scratch for overwritten GBuffer/PreUI copies (VRAM + hysteresis gated).
    struct TapDevScratchSlot {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize cap = 0;
        uint64_t last_rb_ticket = 0ull;
    };
    TapDevScratchSlot tap_dev_scratch[2]{};
    uint32_t tap_dev_scratch_idx = 0u;
    bool tap_dev_scratch_active = false;
    uint32_t tap_dev_scratch_idle_streak = 0u;
    uint64_t stat_tap_dev_scratch_frames = 0ull;
    uint64_t stat_tap_dev_scratch_overwrites = 0ull;

    VkShaderModule tap_id_fs_mod = VK_NULL_HANDLE;
    VkImage tap_id_img = VK_NULL_HANDLE;
    VkDeviceMemory tap_id_mem = VK_NULL_HANDLE;
    VkImageView tap_id_view = VK_NULL_HANDLE;
    VkImage tap_id_depth_img = VK_NULL_HANDLE;
    VkDeviceMemory tap_id_depth_mem = VK_NULL_HANDLE;
    VkImageView tap_id_depth_view = VK_NULL_HANDLE;
    VkRenderPass tap_id_rp = VK_NULL_HANDLE;
    VkFramebuffer tap_id_fb = VK_NULL_HANDLE;
    uint32_t tap_id_w = 0, tap_id_h = 0;
    VkFormat tap_id_depth_fmt = VK_FORMAT_UNDEFINED;
    struct TapIdTarget {
        uint32_t w = 0, h = 0;
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImage depth_img = VK_NULL_HANDLE;
        VkDeviceMemory depth_mem = VK_NULL_HANDLE;
        VkImageView depth_view = VK_NULL_HANDLE;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
    };
    std::vector<TapIdTarget> tap_id_target_cache;
    struct TapIdAuxDepth {
        uint32_t w = 0, h = 0, slot = 0;
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        VkImage depth_img = VK_NULL_HANDLE;
        VkDeviceMemory depth_mem = VK_NULL_HANDLE;
        VkImageView depth_view = VK_NULL_HANDLE;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkImageView fb_color_view = VK_NULL_HANDLE;
    };
    std::vector<TapIdAuxDepth> tap_id_aux_depth_cache;
    struct TapIdDepthSnap {
        VkImage img = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkRenderPass legacy_rp = VK_NULL_HANDLE;
        VkFramebuffer legacy_fb = VK_NULL_HANDLE;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint32_t w = 0, h = 0;
    };
    std::unordered_map<uint64_t, VkPipeline> tap_id_pipes;
    std::unordered_map<uint64_t, std::vector<uint64_t>> tap_id_pipe_keys_by_oid;

    // Track B: Single-Pass Inline Pixel-Level Asset Provenance + DrawID MRTs via SPIR-V IR (zero heuristics!)
    VkImage tap_asset_img = VK_NULL_HANDLE;
    VkDeviceMemory tap_asset_mem = VK_NULL_HANDLE;
    VkImageView tap_asset_view = VK_NULL_HANDLE;
    VkImage tap_asset_draw_img = VK_NULL_HANDLE;
    VkDeviceMemory tap_asset_draw_mem = VK_NULL_HANDLE;
    VkImageView tap_asset_draw_view = VK_NULL_HANDLE;
    uint32_t tap_asset_w = 0, tap_asset_h = 0;
    struct TapAssetTargetSlot {
        VkImage asset_img = VK_NULL_HANDLE;
        VkDeviceMemory asset_mem = VK_NULL_HANDLE;
        VkImageView asset_view = VK_NULL_HANDLE;
        VkImage draw_img = VK_NULL_HANDLE;
        VkDeviceMemory draw_mem = VK_NULL_HANDLE;
        VkImageView draw_view = VK_NULL_HANDLE;
        uint32_t w = 0u, h = 0u;
        uint64_t last_rb_ticket = 0ull;
    };
    TapAssetTargetSlot tap_asset_ring[2]{};
    uint32_t tap_asset_idx = 0u;
    struct TapAssetPipeKey {
        uint64_t pipe_id = 0;
        uint32_t nc = 0;
        bool draw_only = false;
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        VkFormat stencil_fmt = VK_FORMAT_UNDEFINED;
        std::array<VkFormat, 8> col_fmts{};
        bool operator==(const TapAssetPipeKey& o) const noexcept {
            return pipe_id == o.pipe_id && nc == o.nc && draw_only == o.draw_only && depth_fmt == o.depth_fmt &&
                   stencil_fmt == o.stencil_fmt && col_fmts == o.col_fmts;
        }
    };
    struct TapAssetPipeKeyHash {
        size_t operator()(const TapAssetPipeKey& k) const noexcept {
            uint64_t h = k.pipe_id ^ (static_cast<uint64_t>(k.nc) << 32u) ^ (k.draw_only ? 0xD4A001ull : 0ull) ^
                         (static_cast<uint64_t>(k.depth_fmt) * 0x9E3779B97F4A7C15ull) ^
                         (static_cast<uint64_t>(k.stencil_fmt) * 0xBF58476D1CE4E5B9ull);
            for (uint32_t i = 0; i < 8u; ++i) {
                h ^= static_cast<uint64_t>(k.col_fmts[i]) + 0x9E3779B97F4A7C15ull + (h << 6u) + (h >> 2u);
            }
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<TapAssetPipeKey, VkPipeline, TapAssetPipeKeyHash> tap_asset_pipes;
    // GPU-side Unique-(asset_raw, draw_id) lock-free compute reducer (P2-03 / N12)
    struct TapReduceHeader {
        uint32_t total_covered_px;
        uint32_t unique_entry_count;
        uint32_t table_overflow_px;
        uint32_t table_mask;
        uint32_t draw_covered_px;
        uint32_t prov_covered_px;
        uint32_t reserved0;
        uint32_t reserved1;
    };
    static_assert(sizeof(TapReduceHeader) == 32u, "TapReduceHeader must be 32 bytes (std430 aligned for uint64_t keys[])");
    static constexpr uint32_t kTapReduceSlots = 65536u;
    static constexpr VkDeviceSize kTapReduceKeysOff   = sizeof(TapReduceHeader);
    static constexpr VkDeviceSize kTapReduceKeysBytes = (VkDeviceSize)kTapReduceSlots * sizeof(uint64_t);
    static constexpr VkDeviceSize kTapReduceCntsOff   = kTapReduceKeysOff + kTapReduceKeysBytes;
    static constexpr VkDeviceSize kTapReduceCntsBytes = (VkDeviceSize)kTapReduceSlots * sizeof(uint32_t);
    static constexpr VkDeviceSize kTapReduceBufBytes  = kTapReduceCntsOff + kTapReduceCntsBytes;
    bool tap_reduce_tried = false;
    bool tap_reduce_ready = false;
    VkDescriptorSetLayout tap_reduce_dsl = VK_NULL_HANDLE;
    VkPipelineLayout tap_reduce_pl = VK_NULL_HANDLE;
    VkPipeline tap_reduce_pipe = VK_NULL_HANDLE;
    VkDescriptorPool tap_reduce_dp = VK_NULL_HANDLE;
    VkDescriptorSet tap_reduce_ds[kTapRbSlots]{};
    struct PendingDrawIbRec { uint32_t draw_vec_idx = 0u; IbSliceKey key{}; };
    struct PendingIndIbRec {
        uint32_t draw_vec_idx = 0u;
        uint64_t ib_buf_id = 0ull;
        uint64_t ib_off = 0ull;
        uint32_t ib_type = 0u;
        uint64_t ib_buf_ver = 0ull;
        VkDeviceSize rb_off = 0ull;
    };
    struct IbMissCopyRec {
        IbSliceKey key{};
        VkBuffer vk_buf = VK_NULL_HANDLE;
        uint32_t head_n = 0u;
        uint32_t tail_start = 0u;
        uint32_t tail_n = 0u;
        VkDeviceSize rb_off = 0ull;
    };
    struct PendingTapAssetEpoch {
        bool pending = false;
        smrast::tap::TapEpochState state = smrast::tap::TapEpochState::Free;
        uint64_t fid = 0;
        uint64_t wait_sem_val = 0;
        uint32_t w = 0, h = 0;
        size_t draw_off = 0;
        bool run_gpu_reduce = false;
        bool write_draws_jsonl = false;
        std::string tap_dir;
        uint32_t inline_id_rps = 0;
        uint64_t inline_id_draws = 0, id_pipes_ok = 0, id_pipes_fail = 0;
        std::vector<SmReplayTapDrawMeta> draws;
        std::unordered_map<uint64_t, CowDsBindings> ds_snaps;
        std::vector<uint32_t> draw_ids_7mrt;
        std::unordered_map<uint64_t, VkDeviceSize> rt_img_rb_off;
        std::vector<IbMissCopyRec> ib_miss_copies;
        std::vector<PendingDrawIbRec> pending_ib_draws;
        std::vector<PendingIndIbRec> pending_ind_ib;
        bool ib_miss_from_aux = false;
        size_t ib_miss_total = 0u;
        std::unordered_set<uint64_t> pending_ind_ib_bufs;
        std::unordered_map<uint64_t, uint64_t> ib_rb_snap_off;
        std::unordered_set<uint64_t> pending_ind_ib_mems;
        // Section 5.2 (v2:309): O(1) persistent COW epoch snapshots captured at frame submit time
        // so delayed readback harvest NEVER reads mutated state from frame N+1 or copies DX12 heaps!
        CowHashMap<CowDsBindings> frozen_ds_snap;
        CowHashMap<uint64_t> frozen_view_to_img_snap;
        CowHashMap<FrozenImgRec> frozen_img_rec_snap;
        bool use_manuka = false;
    };
    PendingTapAssetEpoch pending_tap_epochs[kTapRbSlots]{};
    smrast::asset::ResolverContext resolver_ctx;
    smrast::asset::BatchAssetResolver batch_resolver;
    smrast::sync::RetirementQueue retirement_queue;
    VkBuffer tap_reduce_buf[kTapRbSlots]{};
    VkDeviceMemory tap_reduce_mem[kTapRbSlots]{};
    uint8_t* tap_reduce_ptr[kTapRbSlots]{};
    uint32_t tap_reduce_bound_w = 0, tap_reduce_bound_h = 0;
    VkImageView tap_reduce_bound_asset_view[kTapRbSlots]{};
    VkImageView tap_reduce_bound_draw_view[kTapRbSlots]{};
    struct PatchedFsEntry { VkShaderModule mod = VK_NULL_HANDLE; bool has_asset_tex = false; };
    struct TapAssetFsKey {
        uint64_t skey = 0;
        uint32_t nc = 0;
        bool has_draw_mrt = false;
        bool draw_only = false;
        std::array<uint32_t, 8> col_fmts{};
        bool operator==(const TapAssetFsKey& o) const {
            return skey == o.skey && nc == o.nc && has_draw_mrt == o.has_draw_mrt && draw_only == o.draw_only && col_fmts == o.col_fmts;
        }
    };
    struct TapAssetFsKeyHash {
        size_t operator()(const TapAssetFsKey& k) const noexcept {
            uint64_t h = k.skey ^ (static_cast<uint64_t>(k.nc) << 32u) ^ (k.has_draw_mrt ? 0xA55E7001ull : 0xA55E7002ull) ^ (k.draw_only ? 0xD4A001ull : 0ull);
            for (uint32_t i = 0; i < 8u; ++i) {
                h ^= static_cast<uint64_t>(k.col_fmts[i]) + 0x9E3779B97F4A7C15ull + (h << 6u) + (h >> 2u);
            }
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<TapAssetFsKey, PatchedFsEntry, TapAssetFsKeyHash> tap_asset_fs_cache;
    bool sync_faulted = false;
    bool strict_replay = false;
    uint64_t stat_decode_errors = 0;
    std::unordered_map<uint64_t, std::vector<uint32_t>> mod_spv_words;
    std::unordered_map<uint64_t, std::vector<uint32_t>> inline_mod_spv_words;
    std::unordered_map<uint64_t, SmSpirvFsNormalInfo> tap_fs_normal_info;
    std::vector<VkShaderModule> tap_asset_patched_mods;

    struct TapImgCopyReq {
        uint32_t rp_idx = 0u;
        uint32_t att_idx = 0u;
        const char* tag = "";
        uint64_t view_id = 0ull;
        VkImageLayout cur_lay = VK_IMAGE_LAYOUT_UNDEFINED;
        bool is_depth = false;
        bool overwrite_gbuf_slot = false;
    };
    struct DeferredTapGbuf {
        bool active = false;
        uint64_t img_id = 0ull;
        TapImgCopyReq req{};
        std::string tag;
    };
    struct TapCbSpan {
        uint32_t first_rp = 0u;
        uint32_t end_rp = 0u;
        uint32_t end_draw_id = 0u;
        bool susp_in = false;
        bool susp_out = false;
        bool has_buf_side_effect = false;
    };
    struct TapCopyRec {
        uint32_t rp_idx = 0;
        uint32_t att_idx = 0;
        std::string tag;
        uint32_t w = 0, h = 0;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint32_t bpp = 4;
        uint64_t staging_off = 0;
        uint64_t bytes = 0;
        bool in_dev_scratch = false;
    };
    struct PendingTapStaging {
        bool pending = false;
        bool faulted = false;
        uint64_t fid = 0ull;
        uint64_t wait_sem_val = 0ull;
        bool export_previews = false;
        std::string tap_dir;
        std::vector<TapCopyRec> copies;
        bool has_normal_copy = false;
        TapCopyRec normal_copy{};
        bool has_inline_id = false;
        uint32_t inline_id_rp = 0u;
        uint32_t inline_id_w = 0u, inline_id_h = 0u;
        uint64_t inline_id_off = 0ull;
    };
    PendingTapStaging tap_staging_pending[kTapStagingSlots]{};
    struct TapSubmitRec {
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> cbs;
    };
    struct TapFrameState {
        bool active = false;
        TapPassMode pass_mode = TapPassMode::OFF;
        uint64_t fid = 0;
        uint32_t next_rp_idx = 0;
        uint32_t next_draw_id = 0;
        bool in_rp = false;
        bool cur_rp_is_dynamic = false;
        bool cur_rp_suspended = false;
        bool cur_rp_inline_id = false;
        bool cur_rp_inline_draw_only = false;
        bool inline_id_cleared = false;
        bool inline_asset_cleared = false;
        bool inline_draw_cleared = false;
        bool inline_7mrt_shadow_done = false;
        bool inline_has_7mrt = false;
        std::unordered_set<uint32_t> inline_7mrt_rps;
        bool inline_draw_only_used = false;
        std::unordered_set<uint32_t> inline_draw_only_rps;
        VkImage inline_draw_only_img = VK_NULL_HANDLE;
        VkImageView inline_draw_only_view = VK_NULL_HANDLE;
        uint32_t inline_draw_only_w = 0, inline_draw_only_h = 0;
        uint64_t inline_primary_dep_img = 0;
        uint64_t inline_primary_gbuf_col0_img = 0;
        uint32_t cur_rp_orig_nc = 0;
        VkFormat cur_rp_orig_fmts[SM_REPLAY_TAP_MAX_MRT]{};
        VkFormat cur_rp_dep_fmt = VK_FORMAT_UNDEFINED;
        VkFormat cur_rp_stn_fmt = VK_FORMAT_UNDEFINED;
        uint32_t inline_id_rps = 0;
        uint64_t inline_id_draws = 0;
        uint32_t cur_rp_idx = 0;
        uint32_t cur_rp_w = 0, cur_rp_h = 0;
        uint32_t cur_col_cnt = 0;
        uint64_t cur_col_views[SM_REPLAY_TAP_MAX_MRT]{};
        VkImageLayout cur_col_layouts[SM_REPLAY_TAP_MAX_MRT]{};
        uint64_t cur_dep_view = 0;
        VkImageLayout cur_dep_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool preui_captured = false;
        uint32_t id_target_rp = UINT32_MAX;
        uint32_t id_target_draws = 0;
        uint32_t id_target_max_cc = 0;
        uint64_t id_target_dep_img_id = 0;
        uint64_t id_target_col0_img_id = 0;
        bool id_target_gbuf_closed = false;
        bool id_target_is_dynamic = true;
        uint32_t id_target_w = 0, id_target_h = 0;
        VkFormat id_target_depth_fmt = VK_FORMAT_UNDEFINED;
        VkFormat cur_id_depth_fmt = VK_FORMAT_UNDEFINED;
        uint64_t id_depth_copy_idx = UINT64_MAX;
        bool id_color_cleared = false;
        uint32_t id_max_rp = 0;
        uint64_t id_draws_exec = 0;
        uint64_t id_pipes_ok = 0;
        uint64_t id_pipes_fail = 0;
        uint32_t id_aux_depth_next_slot = 0;
        std::unordered_map<uint64_t, TapIdDepthSnap> id_depth_snaps;
        std::unordered_map<uint64_t, uint32_t> id_aux_depth_slots;
        std::unordered_set<uint32_t> id_target_rps;
        std::unordered_map<uint32_t, size_t> gbuf_copy_slot; // att_idx -> copies[] index (overwrite in-place across multi-bucket GBuffer RPs)
        uint64_t cur_gfx_pipe_id = 0;
        uint64_t cur_comp_pipe_id = 0;
        uint64_t cur_vb0_id = 0;
        uint64_t cur_vb0_off = 0;
        uint64_t cur_ib_id = 0;
        uint64_t cur_ib_off = 0;
        uint32_t cur_ib_type = 0; // VK_INDEX_TYPE_UINT16=0, UINT32=1
        uint8_t cur_pc[256]{};
        uint32_t cur_pc_len = 0;
        uint64_t cur_bound_ds[4]{};
        uint64_t cur_comp_bound_ds[4]{};
        bool cur_comp_pipe_tainted = false;
        bool cur_gfx_pipe_tainted = false;
        bool cur_rp_tainted = false;
        bool cur_rp_any_sw = false;
        TaintImgSlice cur_rp_out_slice{};
        bool cur_rp_out_slice_fresh = false;
        uint32_t cur_rp_out_img_cnt = 0;
        uint64_t cur_rp_out_imgs[SM_REPLAY_TAP_MAX_MRT]{};
        struct TapIndRead {
            uint32_t draw_idx = 0;
            uint64_t buf_id = 0;
            VkDeviceSize off = 0;
            uint32_t stride = 20u;
            uint32_t cnt = 1u;
            uint8_t is_indexed = 1u;
        };
        std::vector<TapIndRead> ind_reads;
        struct ActiveIndCopy {
            uint32_t draw_idx = 0;
            uint32_t rp_idx = 0;
            VkBuffer buf = VK_NULL_HANDLE;
            VkDeviceSize src_off = 0;
            VkDeviceSize dst_off = 0;
            uint32_t copy_bytes = 0;
            uint32_t cmd_stride = 20u;
            uint32_t n_cmds = 1u;
            uint8_t is_indexed = 1u;
            bool copied = false;
        };
        std::vector<ActiveIndCopy> id_ind_copies;
        std::unordered_set<uint32_t> id_ind_copied_rps;
        // Track B: Amortized O(1) live indirect + DEVICE_LOCAL direct Mesh IB provenance capture
        struct TapIndIbDraw {
            uint32_t draw_vec_idx = 0u;
            uint64_t ib_buf_id = 0ull;
            uint64_t ib_off = 0ull;
            uint32_t ib_type = 0u;
            uint64_t ind_buf_id = 0ull;
            uint64_t ind_off = 0ull;
            VkDeviceSize staging_off = 0ull;
        };
        struct TapDirectIbDraw {
            uint32_t draw_vec_idx = 0u;
            uint64_t ib_buf_id = 0ull;
            uint64_t byte_off = 0ull;
            uint32_t idx_cnt = 0u;
            uint32_t ib_type = 0u;
        };
        std::vector<TapIndIbDraw> cur_rp_ind_ib_draws;
        std::vector<TapIndIbDraw> ind_ib_copies;
        std::vector<TapDirectIbDraw> direct_gpu_ib_draws;
        uint64_t staging_cursor = 0;
        std::vector<SmReplayTapRpLog> rps;
        std::vector<SmReplayTapDrawMeta> draws;
        // Per-frame Copy-on-Write DS image-view snapshots (exact for DX11/DXVK mid-frame DS reuse & PushDescriptorSet!)
        std::unordered_map<uint64_t, CowDsBindings> ds_snaps;
        std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint8_t>>> ds_ref_draws;
        uint64_t ds_snap_seq = 0ull;
        std::vector<TapCopyRec> copies;
        DeferredTapGbuf deferred_gbuf[SM_REPLAY_TAP_MAX_MRT + 1u]{};
        uint32_t deferred_gbuf_cnt = 0u;
        uint32_t deferred_gbuf_col_cnt = 0u, deferred_gbuf_w = 0u, deferred_gbuf_h = 0u;
        uint64_t deferred_gbuf_dep_img_id = 0ull, deferred_gbuf_col0_img_id = 0ull;
        std::vector<TapSubmitRec> frame_submits;
        std::unordered_map<uint64_t, TapCbSpan> cb_spans;
        std::unordered_set<uint32_t> auto_skip_draws;
        std::unordered_set<uint64_t> auto_skip_vb0;
        std::unordered_set<uint64_t> auto_skip_ib;
        std::unordered_set<uint64_t> auto_skip_ind;
        uint64_t hide_skipped_draws = 0;
        uint64_t overwrite_count = 0ull;
        uint64_t overwrite_bytes = 0ull;
        bool has_dev_scratch_copies = false;

        void reset_pass(TapPassMode m) {
            pass_mode = m;
            next_rp_idx = 0;
            next_draw_id = 0;
            in_rp = false;
            cur_rp_is_dynamic = false;
            cur_rp_suspended = false;
            cur_rp_inline_id = false;
            cur_rp_inline_draw_only = false;
            cur_rp_orig_nc = 0;
            cur_rp_dep_fmt = VK_FORMAT_UNDEFINED;
            cur_rp_stn_fmt = VK_FORMAT_UNDEFINED;
            cur_id_depth_fmt = VK_FORMAT_UNDEFINED;
            cur_rp_idx = 0;
            cur_rp_w = 0; cur_rp_h = 0;
            cur_col_cnt = 0;
            std::memset(cur_col_views, 0, sizeof(cur_col_views));
            std::memset(cur_col_layouts, 0, sizeof(cur_col_layouts));
            cur_dep_view = 0;
            cur_dep_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            cur_gfx_pipe_id = 0;
            cur_comp_pipe_id = 0;
            cur_vb0_id = 0; cur_vb0_off = 0;
            cur_ib_id = 0; cur_ib_off = 0;
            cur_pc_len = 0;
            std::memset(cur_bound_ds, 0, sizeof(cur_bound_ds));
            std::memset(cur_comp_bound_ds, 0, sizeof(cur_comp_bound_ds));
            cur_comp_pipe_tainted = false;
            cur_gfx_pipe_tainted = false;
            cur_rp_tainted = false;
            cur_rp_any_sw = false;
            cur_rp_out_slice = {};
            cur_rp_out_slice_fresh = false;
            cur_rp_out_img_cnt = 0;
            std::memset(cur_rp_out_imgs, 0, sizeof(cur_rp_out_imgs));
            cur_rp_ind_ib_draws.clear();
            id_color_cleared = false;
        }
        void reset_frame(uint64_t frame_id) {
            active = true;
            fid = frame_id;
            preui_captured = false;
            inline_id_cleared = false;
            inline_asset_cleared = false;
            inline_draw_cleared = false;
            inline_7mrt_shadow_done = false;
            inline_has_7mrt = false;
            inline_7mrt_rps.clear();
            cur_rp_inline_draw_only = false;
            inline_draw_only_used = false;
            inline_draw_only_rps.clear();
            inline_draw_only_img = VK_NULL_HANDLE;
            inline_draw_only_view = VK_NULL_HANDLE;
            inline_draw_only_w = 0; inline_draw_only_h = 0;
            id_draws_exec = 0;
            id_pipes_ok = 0;
            id_pipes_fail = 0;
            inline_primary_dep_img = 0;
            inline_primary_gbuf_col0_img = 0;
            inline_id_rps = 0;
            inline_id_draws = 0;
            id_target_rp = UINT32_MAX;
            id_target_draws = 0;
            id_target_max_cc = 0;
            id_target_dep_img_id = 0;
            id_target_col0_img_id = 0;
            id_target_gbuf_closed = false;
            id_target_is_dynamic = true;
            id_target_w = 0; id_target_h = 0;
            id_target_depth_fmt = VK_FORMAT_UNDEFINED;
            cur_id_depth_fmt = VK_FORMAT_UNDEFINED;
            id_depth_copy_idx = UINT64_MAX;
            id_aux_depth_next_slot = 0;
            id_depth_snaps.clear();
            id_aux_depth_slots.clear();
            id_target_rps.clear();
            gbuf_copy_slot.clear();
            for (auto& dg : deferred_gbuf) { dg.active = false; dg.img_id = 0ull; }
            deferred_gbuf_cnt = 0u;
            deferred_gbuf_col_cnt = deferred_gbuf_w = deferred_gbuf_h = 0u;
            deferred_gbuf_dep_img_id = deferred_gbuf_col0_img_id = 0ull;
            cb_spans.clear();
            staging_cursor = 0;
            rps.clear();
            draws.clear();
            ds_snaps.clear();
            ds_ref_draws.clear();
            ds_snap_seq = 0ull;
            ind_reads.clear();
            id_ind_copies.clear();
            id_ind_copied_rps.clear();
            cur_rp_ind_ib_draws.clear();
            ind_ib_copies.clear();
            direct_gpu_ib_draws.clear();
            copies.clear();
            frame_submits.clear();
            auto_skip_draws.clear();
            auto_skip_vb0.clear();
            auto_skip_ib.clear();
            auto_skip_ind.clear();
            hide_skipped_draws = 0;
            overwrite_count = 0ull;
            overwrite_bytes = 0ull;
            has_dev_scratch_copies = false;
            reset_pass(TapPassMode::NORMAL);
        }
    } tap_frame;

    // Vulkan function pointers inherited from smrast::replay::VkDeviceCtx

    // Recorded handle -> Live handle maps
    std::unordered_map<uint64_t, VkDeviceMemory> mems;
    std::unordered_map<uint64_t, uint8_t*> mapped_ptrs;
    std::unordered_map<uint64_t, std::vector<uint8_t>> mem_shadows;
    std::unordered_map<uint64_t, VkDeviceSize> mem_sizes;
    std::unordered_map<uint64_t, uint32_t> mem_mtis;
    std::unordered_set<uint64_t> mem_is_ded_img;
    std::unordered_set<uint64_t> mem_zero_filled;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> live_oca_ranges;
    std::unordered_map<uint64_t, VkBuffer> bufs;
    std::unordered_map<uint64_t, VkDeviceSize> buf_sizes;
    std::unordered_map<uint64_t, VkImage> imgs;
    std::unordered_map<uint64_t, VkImageCreateFlags> img_flags;
    struct ImgMeta {
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint32_t mips = 1;
        uint32_t layers = 1;
        bool can_xfer_dst = false;
        uint32_t w = 0;
        uint32_t h = 0;
        uint32_t d = 1;
        uint32_t samples = 1;
        bool is_swapchain = false;
        bool can_xfer_src = false;
        uint32_t orig_usage = 0;
        uint32_t orig_flags = 0;
        uint32_t write_ops = 0; // bit0=CpyBufToImg, 1=CpyImg, 2=Blit, 3=Resolve, 4=RT, 5=StorageImg, 6=ClearCol, 7=Sparse, 8=HostMem
        uint32_t last_fail_reason = 0; // 1=fmt_unsupported, 2=no_cpu_buf, 3=oob, 4=hash0
        VkImageType image_type = VK_IMAGE_TYPE_2D;
        VkImageTiling tiling = VK_IMAGE_TILING_OPTIMAL;
        bool can_sample = false;
    };
    std::unordered_map<uint64_t, ImgMeta> img_metas;
    inline void cow_sync_img_meta(uint64_t iid, const ImgMeta& m) {
        if (__builtin_expect(asset_tag_active, 0)) cow_sync_img_meta_fields(iid, (uint32_t)m.fmt, m.w, m.h, m.write_ops);
    }
    inline void mark_img_write_ops(uint64_t iid, ImgMeta& m, uint32_t bits) {
        const uint32_t nw = m.write_ops | bits;
        if (nw == m.write_ops) return;
        m.write_ops = nw;
        if (__builtin_expect(asset_tag_active, 0)) cow_sync_img_meta_fields(iid, (uint32_t)m.fmt, m.w, m.h, nw);
    }
    struct ViewMeta {
        uint64_t img_id = 0;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t base_mip = 0;
        uint32_t base_layer = 0;
    };
    std::unordered_map<uint64_t, ViewMeta> view_metas;
    struct RpMeta {
        std::vector<VkFormat> att_fmts;
        std::vector<VkImageLayout> att_final_layouts;
        std::vector<int32_t> col_idxs;
        int32_t dep_idx = -1;
    };
    std::unordered_map<uint64_t, RpMeta> rp_metas;
    std::unordered_map<uint64_t, std::vector<VkImageLayout>> rp_final_layouts;
    std::unordered_map<uint64_t, std::vector<uint64_t>> fb_att_views;
    std::unordered_map<uint64_t, bool> sem_is_timeline;
    std::unordered_map<uint64_t, bool> buf_can_xfer_src;
    std::unordered_map<VkImage, std::pair<uint32_t, uint32_t>> live_img_dims;
    struct FbMeta {
        uint32_t w = 0;
        uint32_t h = 0;
        std::vector<uint64_t> view_ids;
    };
    std::unordered_map<uint64_t, FbMeta> fb_metas;
    std::unordered_map<uint64_t, uint64_t> mod_spv_hash;
    std::unordered_map<uint64_t, uint64_t> inline_mod_spv_hash;
    struct PipeMeta {
        uint64_t vs_hash = 0;
        uint64_t fs_hash = 0;
        bool blend0 = false;
        bool depth_write = false;
        bool is_mesh = false;
    };
    std::unordered_map<uint64_t, PipeMeta> pipe_metas;
    struct ImgMemBind { uint64_t mid; VkDeviceSize lo; VkDeviceSize hi; VkDeviceMemory ded_mem; };
    std::unordered_map<uint64_t, ImgMemBind> img_bound_mem;
    std::unordered_map<uint64_t, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> mem_img_ranges;
    std::unordered_map<uint64_t, VkImageView> views;
    std::unordered_map<uint64_t, VkBufferView> bviews;
    std::unordered_map<uint64_t, VkSampler> samps;
    std::unordered_map<uint64_t, VkShaderModule> mods;
    std::unordered_map<uint64_t, VkShaderModule> inline_mods;
    std::unordered_map<uint64_t, VkDescriptorSetLayout> dsls;
    std::unordered_map<uint64_t, VkPipelineLayout> pls;
    std::unordered_map<uint64_t, VkRenderPass> rps;
    std::unordered_map<uint64_t, VkFramebuffer> fbs;
    std::unordered_map<uint64_t, VkPipeline> pipes;
    std::unordered_map<uint64_t, VkSampleCountFlagBits> pipe_dyn_samples;
    std::unordered_map<uint64_t, VkDescriptorSet> dss;
    struct QueryPoolMeta {
        VkQueryType type = VK_QUERY_TYPE_OCCLUSION;
        uint32_t count = 0u;
        VkQueryPipelineStatisticFlags pstats = 0u;
    };
    struct SnapQueryPoolSaved {
        uint32_t vals_per_slot = 0u;
        std::unordered_map<uint32_t, uint32_t> slot_to_idx;
        std::vector<uint64_t> values;
    };
    std::unordered_map<uint64_t, VkQueryPool> qpools;
    std::unordered_map<uint64_t, QueryPoolMeta> qpool_metas;
    smrast::replay::QueryPoolDirtyTracker qpool_dirty;
    std::unordered_map<uint64_t, std::unordered_set<uint32_t>> snap_qpool_deferred_reset;
    std::unordered_map<uint64_t, SnapQueryPoolSaved> snap_qpool_avail;
    inline void clear_snap_qpool_slots(uint64_t qid, uint32_t first, uint32_t count) {
        if (__builtin_expect(snap_qpool_avail.empty(), 1)) return;
        auto it = snap_qpool_avail.find(qid);
        if (it == snap_qpool_avail.end()) return;
        if (first == 0u && count == UINT32_MAX) {
            snap_qpool_avail.erase(it);
            return;
        }
        const uint64_t end = static_cast<uint64_t>(first) + static_cast<uint64_t>(count);
        auto& m = it->second.slot_to_idx;
        if (count <= 64u) {
            for (uint32_t k = 0u; k < count; ++k) m.erase(first + k);
        } else {
            for (auto sit = m.begin(); sit != m.end(); ) {
                if (sit->first >= first && static_cast<uint64_t>(sit->first) < end) sit = m.erase(sit);
                else ++sit;
            }
        }
        if (m.empty()) snap_qpool_avail.erase(it);
    }
    inline void clear_snap_qpool_deferred(uint64_t qid, uint32_t first, uint32_t count) {
        if (__builtin_expect(snap_qpool_deferred_reset.empty(), 1)) return;
        auto it = snap_qpool_deferred_reset.find(qid);
        if (it == snap_qpool_deferred_reset.end()) return;
        const uint64_t end = static_cast<uint64_t>(first) + static_cast<uint64_t>(count);
        auto& s = it->second;
        if (count <= 64u) {
            for (uint32_t k = 0u; k < count; ++k) s.erase(first + k);
        } else {
            for (auto sit = s.begin(); sit != s.end(); ) {
                if (*sit >= first && static_cast<uint64_t>(*sit) < end) sit = s.erase(sit);
                else ++sit;
            }
        }
        if (s.empty()) snap_qpool_deferred_reset.erase(it);
    }
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    std::unordered_map<uint64_t, VkAccelerationStructureKHR> asses;
    std::unordered_map<uint64_t, uint64_t> as_sizes;
    std::unordered_map<uint64_t, uint32_t> as_types;
    std::unordered_map<uint64_t, uint64_t> as_buf_ids;
    std::unordered_map<uint64_t, uint64_t> as_buf_offs;
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    std::unordered_map<uint64_t, VkMicromapEXT> micromaps;
#endif
    // Cross-GPU BDA + SBT relocation table (extracted to smrast/replay/bda_relocator.h)
    smrast::replay::BdaRelocator bda_reloc;
    // Growable target-sized scratch buffer for cross-ICD AS builds (never overruns!)
    VkBuffer rt_scratch_buf = VK_NULL_HANDLE;
    VkDeviceMemory rt_scratch_mem = VK_NULL_HANDLE;
    VkDeviceSize rt_scratch_cap = 0;
    VkDeviceAddress rt_scratch_bda = 0;

    VkDeviceAddress ensure_rt_scratch(VkDeviceSize need) {
        if (need == 0) return 0;
        need = (need + 4095ull) & ~4095ull;
        if (rt_scratch_cap >= need && rt_scratch_bda) return rt_scratch_bda;
        if (!sync_mode && has_gpu_work_inflight()) {
            if (rt_scratch_buf) { slots[cur_slot].destroys.bufs.push_back(rt_scratch_buf); rt_scratch_buf = VK_NULL_HANDLE; }
            if (rt_scratch_mem) { slots[cur_slot].destroys.mems.push_back({rt_scratch_mem, false}); rt_scratch_mem = VK_NULL_HANDLE; }
        } else {
            flush_pending_cbs();
            if (rt_scratch_buf) { DestroyBuffer(dev, rt_scratch_buf, nullptr); rt_scratch_buf = VK_NULL_HANDLE; }
            if (rt_scratch_mem) { FreeMemory(dev, rt_scratch_mem, nullptr); rt_scratch_mem = VK_NULL_HANDLE; }
        }
        rt_scratch_cap = 0; rt_scratch_bda = 0;
        VkDeviceSize alloc_sz = std::max<VkDeviceSize>(need, 16ull * 1024ull * 1024ull);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, alloc_sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (CreateBuffer(dev, &bci, nullptr, &rt_scratch_buf) != VK_SUCCESS) return 0;
        VkMemoryRequirements mr{}; GetBufferMemoryRequirements(dev, rt_scratch_buf, &mr);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        if (AllocateMemory(dev, &mai, nullptr, &rt_scratch_mem) != VK_SUCCESS) return 0;
        if (BindBufferMemory(dev, rt_scratch_buf, rt_scratch_mem, 0) != VK_SUCCESS) return 0;
        if (GetBufferDeviceAddress) {
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, rt_scratch_buf};
            rt_scratch_bda = GetBufferDeviceAddress(dev, &ai);
        }
        rt_scratch_cap = alloc_sz;
        return rt_scratch_bda;
    }

    void patch_sbt_handles(uint8_t* data, size_t len) {
        stat_sbt_patched += bda_reloc.patch_sbt_handles(data, len);
    }

    std::unordered_map<uint64_t, std::vector<uint8_t>> cb_cache;
    smrast::replay::ImageLayoutTracker layout_tracker;
    void set_img_layout_range(VkImage im, const VkImageSubresourceRange& r, VkImageLayout nl) {
        check_present_img_rb_wait(im);
        auto dit = live_img_dims.find(im);
        if (dit != live_img_dims.end()) {
            VkImageSubresourceRange adj = r;
            if (dit->second.second == 1u) {
                adj.baseArrayLayer = 0u;
                adj.layerCount = 1u;
            }
            layout_tracker.set_range(im, adj, nl, dit->second.first, dit->second.second);
        } else {
            layout_tracker.set_range(im, r, nl);
        }
    }
    VkImageLayout get_img_layout_subres(VkImage im, uint32_t mip, uint32_t layer, VkImageLayout fallback) const {
        return layout_tracker.get_subres(im, mip, layer, fallback);
    }
    void erase_img_layouts(VkImage im) { layout_tracker.erase(im); live_img_dims.erase(im); }

    void register_bda(uint64_t rec_bda, uint64_t sz, uint64_t live_bda) {
        bda_reloc.register_bda(rec_bda, sz, live_bda);
    }
    void relocate_bda_bytes(uint8_t* data, size_t len) const {
        (void)bda_reloc.relocate_bda_bytes(data, len);
    }
    void copy_and_relocate_mem(uint8_t* dst, const uint8_t* src, size_t len) {
        if (len == 0) return;
        if (!bda_reloc.has_any()) {
            if (dst != src) std::memcpy(dst, src, len);
            return;
        }
        if (bda_reloc.sbt_empty()) {
            (void)bda_reloc.copy_and_relocate_bda_bytes(dst, src, len);
            return;
        }
        if (scratch_reloc_buf.size() < len) scratch_reloc_buf.resize(len);
        (void)bda_reloc.copy_and_relocate_bda_bytes(scratch_reloc_buf.data(), src, len);
        patch_sbt_handles(scratch_reloc_buf.data(), len);
        std::memcpy(dst, scratch_reloc_buf.data(), len);
    }

    // find_mem_type / find_mem_type_readback inherited from smrast::replay::VkDeviceCtx

    bool init_asset_index();

    SmAssetLookupTag smas02_result_to_tag(const smrast::asset::Smas02LookupResult& r);

    SmAssetLookupTag lookup_tex_tag_o1(uint64_t h);

    SmAssetLookupTag lookup_ib_tag_o1(uint64_t h);

    uint32_t lookup_tex_asset_o1(uint64_t h);

    uint32_t lookup_ib_asset_o1(uint64_t h);

    const uint8_t* get_buf_cpu_bytes(uint64_t bid, size_t& out_avail) const;

    static bool is_degenerate_mip_bytes(const uint8_t* src, size_t src_bytes,
                                        uint32_t mw, uint32_t mh, uint32_t bw, uint32_t bh,
                                        uint32_t bbytes, uint32_t row_pitch_bytes);

    static bool should_replace_content_hash(uint32_t old_dim, uint8_t old_degen,
                                            uint32_t new_dim, uint8_t new_degen);

    void tag_copy_buf_to_img_assets(uint64_t src_buf_id, uint64_t dst_img_id, uint32_t reg_cnt, const VkBufferImageCopy* regs);

    IbSliceTag resolve_ib_slice_asset(uint64_t ib_id, uint64_t ib_off, uint32_t first_idx, uint32_t cnt, uint32_t idx_type);

    void invalidate_ib_slice_cache_range(uint64_t dst_buf_id, uint64_t dst_off, uint64_t sz);

    void dump_asset_catalog_if_needed() const;

    bool init(const std::string& icd_path, uint32_t gpu_index = 0, const std::string& calllog_dir = "");

    void destroy_aliases();

    void init_pcache(const std::string& path);

    void save_pcache();

    bool has_gpu_work_inflight() const;

    bool ensure_staging_ring();

    void reclaim_staging_ring();

    bool alloc_staging_slice(size_t bytes, uint64_t& out_off);

    void ensure_lazy_retire_for_hazard();

    void exec_destroys(DeferredDestroys& d);

    void reap_mq_slot(uint8_t lane);

    VkResult submit_aux_cb_wait(VkQueue target_q);

    MqExecSlot acquire_mq_slot(uint8_t lane, size_t need_cbs);

    VkResult wait_resolved_mq_lanes();

    void flush_mq_uploads();

    template<typename Fn>
    std::optional<uint64_t> submit_mq_upload_cmd(Fn&& fn, bool wait_all_lanes = false) {
        if (device_lost) return std::nullopt;
        if (coal_active) flush_coalesced_mq();
        static bool war_sync = (getenv("SMRAST_MQ_WAR_SYNC") == nullptr || atoi(getenv("SMRAST_MQ_WAR_SYNC")) != 0);
        const bool had_staging = has_staging_in_batch;
        const uint64_t batch_staging_end = staging_head;
        has_staging_in_batch = false;
        pending_war_lane_mask = 0u;
        std::vector<smrast::sync::IntervalHazardTracker::MemSpan> batch_spans;
        batch_spans.swap(pending_upload_spans);
        MqExecSlot ms = acquire_mq_slot(3u, 1u);
        if (ms.cbs.empty()) return std::nullopt;
        VkCommandBuffer cb = ms.cbs[0];
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(cb, &bi);
        emit_pending_preamble(cb);
        fn(cb);
        EndCommandBuffer(cb);
        const uint64_t cand_val = upload_sem_val + 1ull;
        uint64_t cand_waited[3] = {last_lane_waited_by_upload[0], last_lane_waited_by_upload[1], last_lane_waited_by_upload[2]};
        VkResult sr = VK_SUCCESS;
        if (QueueSubmit2 && upload_sem) {
            VkSemaphoreSubmitInfo w_infos[4];
            uint32_t wcnt = 0;
            uint64_t cand_rb_w = last_rb_waited[3];
            if (tap_rb_sem && pending_upload_rb_wait > cand_rb_w && pending_upload_rb_wait > last_present_waited_val) {
                w_infos[wcnt++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                    tap_rb_sem, pending_upload_rb_wait, VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0};
                cand_rb_w = pending_upload_rb_wait;
            }
            if (war_sync || wait_all_lanes) {
                uint64_t war_req[3] = {0, 0, 0};
                if (!wait_all_lanes) hazard_tracker.query_war(batch_spans, war_req);
                for (int l = 0; l < 3; ++l) {
                    const uint64_t rv = wait_all_lanes
                        ? lane_resolved_val(static_cast<uint8_t>(l))
                        : std::min(lane_resolved_val(static_cast<uint8_t>(l)), war_req[l]);
                    if (lane_done_sem[l] && rv > cand_waited[l]) {
                        w_infos[wcnt++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                            lane_done_sem[l], rv,
                            wait_all_lanes ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0};
                        cand_waited[l] = rv;
                    }
                }
            }
            VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0};
            VkSemaphoreSubmitInfo sigi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, upload_sem, cand_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
            VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, wcnt, wcnt ? w_infos : nullptr, 1, &cbsi, 1, &sigi};
            sr = QueueSubmit2(q_slots[3], 1, &si2, ms.fence);
        } else {
            VkSemaphore w_sems[4]; uint64_t w_vals[4]; VkPipelineStageFlags w_stages[4];
            uint32_t wcnt = 0;
            uint64_t cand_rb_w_q1 = last_rb_waited[3];
            if (tap_rb_sem && pending_upload_rb_wait > cand_rb_w_q1 && pending_upload_rb_wait > last_present_waited_val) {
                w_sems[wcnt] = tap_rb_sem; w_vals[wcnt] = pending_upload_rb_wait;
                w_stages[wcnt] = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                wcnt++;
                cand_rb_w_q1 = pending_upload_rb_wait;
            }
            if (war_sync || wait_all_lanes) {
                uint64_t war_req[3] = {0, 0, 0};
                if (!wait_all_lanes) hazard_tracker.query_war(batch_spans, war_req);
                for (int l = 0; l < 3; ++l) {
                    const uint64_t rv = wait_all_lanes
                        ? lane_resolved_val(static_cast<uint8_t>(l))
                        : std::min(lane_resolved_val(static_cast<uint8_t>(l)), war_req[l]);
                    if (lane_done_sem[l] && rv > cand_waited[l]) {
                        w_sems[wcnt] = lane_done_sem[l];
                        w_vals[wcnt] = rv;
                        w_stages[wcnt] = wait_all_lanes ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT;
                        wcnt++;
                        cand_waited[l] = rv;
                    }
                }
            }
            VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
                wcnt, wcnt ? w_vals : nullptr,
                upload_sem ? 1u : 0u, upload_sem ? &cand_val : nullptr};
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, (upload_sem || wcnt) ? (void*)&tsi : nullptr,
                wcnt, wcnt ? w_sems : nullptr, wcnt ? w_stages : nullptr,
                1, &cb, upload_sem ? 1u : 0u, upload_sem ? &upload_sem : nullptr};
            sr = QueueSubmit(q_slots[3], 1, &si, ms.fence);
        }
        if (sr == VK_SUCCESS) {
            upload_sem_val = cand_val;
            for (int l = 0; l < 3; ++l) last_lane_waited_by_upload[l] = cand_waited[l];
            if (tap_rb_sem && pending_upload_rb_wait > last_rb_waited[3]) last_rb_waited[3] = pending_upload_rb_wait;
            if (had_staging) {
                staging_inflight.push_back({upload_sem, cand_val, batch_staging_end});
            }
            mq_inflight[3].push_back(std::move(ms));
            return cand_val;
        } else {
            stat_submit_fail++;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: submit_mq_upload_cmd QueueSubmit failed r=%d\n", (int)sr);
            if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
            if (ms.cp && ResetCommandPool) ResetCommandPool(dev, ms.cp, 0);
            mq_free[3].push_back(std::move(ms));
            return std::nullopt;
        }
    }

    // Submit a readback-only command buffer on q_readback (lane 4), signaling tap_rb_sem so it NEVER blocks upload_sem.
    template<typename Fn>
    std::optional<uint64_t> submit_mq_readback_cmd(Fn&& fn, bool wait_all_lanes = true) {
        if (!tap_rb_sem) return submit_mq_upload_cmd(std::forward<Fn>(fn), wait_all_lanes);
        if (device_lost) return std::nullopt;
        if (coal_active) flush_coalesced_mq();
        // Flush any pending uploads on upload_sem first so upload_sem stays the sole upload timeline.
        if (!pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty()) {
            flush_mq_uploads();
            if (device_lost) return std::nullopt;
        }
        MqExecSlot ms = acquire_mq_slot(kMqReadbackLane, 1u);
        if (ms.cbs.empty()) return std::nullopt;
        VkCommandBuffer cb = ms.cbs[0];
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(cb, &bi);
        fn(cb);
        EndCommandBuffer(cb);
        const uint64_t cand_val = tap_rb_sem_val + 1ull;
        uint64_t cand_waited[3] = {last_lane_waited_by_rb[0], last_lane_waited_by_rb[1], last_lane_waited_by_rb[2]};
        uint64_t cand_up_w = last_upload_waited_by_rb;
        VkQueue target_q = q_readback ? q_readback : q_slots[3];
        VkResult sr = VK_SUCCESS;
        if (QueueSubmit2) {
            VkSemaphoreSubmitInfo w_infos[4];
            uint32_t wcnt = 0u;
            if (upload_sem && upload_sem_val > cand_up_w) {
                w_infos[wcnt++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                    upload_sem, upload_sem_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
                cand_up_w = upload_sem_val;
            }
            if (wait_all_lanes) {
                for (int l = 0; l < 3; ++l) {
                    const uint64_t rv = lane_resolved_val(static_cast<uint8_t>(l));
                    if (lane_done_sem[l] && rv > cand_waited[l]) {
                        w_infos[wcnt++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                            lane_done_sem[l], rv, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
                        cand_waited[l] = rv;
                    }
                }
            }
            VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0};
            VkSemaphoreSubmitInfo sigi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, tap_rb_sem, cand_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
            VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, wcnt, wcnt ? w_infos : nullptr, 1, &cbsi, 1, &sigi};
            sr = QueueSubmit2(target_q, 1, &si2, ms.fence);
        } else {
            VkSemaphore w_sems[4]; uint64_t w_vals[4]; VkPipelineStageFlags w_stages[4];
            uint32_t wcnt = 0u;
            if (upload_sem && upload_sem_val > cand_up_w) {
                w_sems[wcnt] = upload_sem; w_vals[wcnt] = upload_sem_val;
                w_stages[wcnt] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                wcnt++;
                cand_up_w = upload_sem_val;
            }
            if (wait_all_lanes) {
                for (int l = 0; l < 3; ++l) {
                    const uint64_t rv = lane_resolved_val(static_cast<uint8_t>(l));
                    if (lane_done_sem[l] && rv > cand_waited[l]) {
                        w_sems[wcnt] = lane_done_sem[l]; w_vals[wcnt] = rv;
                        w_stages[wcnt] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                        wcnt++;
                        cand_waited[l] = rv;
                    }
                }
            }
            VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
                wcnt, wcnt ? w_vals : nullptr, 1u, &cand_val};
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &tsi,
                wcnt, wcnt ? w_sems : nullptr, wcnt ? w_stages : nullptr,
                1, &cb, 1u, &tap_rb_sem};
            sr = QueueSubmit(target_q, 1, &si, ms.fence);
        }
        if (sr == VK_SUCCESS) {
            tap_rb_sem_val = cand_val;
            for (int l = 0; l < 3; ++l) last_lane_waited_by_rb[l] = cand_waited[l];
            last_upload_waited_by_rb = cand_up_w;
            mq_inflight[kMqReadbackLane].push_back(std::move(ms));
            return cand_val;
        }
        stat_submit_fail++;
        sync_faulted = true;
        fprintf(stderr, "[replay] ERROR: submit_mq_readback_cmd QueueSubmit failed r=%d\n", (int)sr);
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        if (!device_lost) {
            if (ms.cp && ResetCommandPool) ResetCommandPool(dev, ms.cp, 0);
            mq_free[kMqReadbackLane].push_back(std::move(ms));
        } else if (ms.ts_pool != VK_NULL_HANDLE) {
            abandoned_ts_pools.push_back(ms.ts_pool);
            ms.ts_pool = VK_NULL_HANDLE;
        }
        return std::nullopt;
    }

    VkResult wait_rb_ticket_bounded(uint64_t ticket_val, const char* tag) {
        VkSemaphore rsem = readback_sem();
        if (ticket_val == 0ull || !rsem || ticket_val <= last_present_waited_val) return VK_SUCCESS;
        VkResult r = wait_timeline_sem_bounded(WaitSemaphores, dev, rsem, ticket_val,
                                               sync_faulted, device_lost, stat_submit_fail, tag);
        if (r == VK_SUCCESS && ticket_val > last_present_waited_val) last_present_waited_val = ticket_val;
        return r;
    }

    VkResult wait_upload_ticket_bounded(uint64_t ticket_val, const char* tag) {
        if (ticket_val == 0ull || ticket_val <= upload_completed_val) return VK_SUCCESS;
        VkResult r = wait_timeline_sem_bounded(WaitSemaphores, dev, upload_sem, ticket_val,
                                               sync_faulted, device_lost, stat_submit_fail, tag);
        if (r == VK_SUCCESS && ticket_val > upload_completed_val) upload_completed_val = ticket_val;
        return r;
    }

    void retire_slot(size_t s);

    void begin_frame();

    VkCommandBuffer acquire_cb();

    void emit_pending_preamble(VkCommandBuffer cb);

    void submit_current_batch(bool with_fence);

    bool drain_all_gpu(DrainReason reason = DrainReason::Other);

    void flush_pending_cbs();

    VkBuffer ensure_mem_alias_buf(uint64_t mid);

    void apply_host_mem_write(uint64_t mid, uint64_t off, const uint8_t* src, size_t len);

    bool add_desc_pool(bool uab);

    VkDescriptorPool create_custom_dsl_pool(const DslMeta& meta, uint32_t var_cnt, uint32_t max_sets);

    VkDescriptorSet alloc_ds(uint64_t dsl_id, uint32_t var_cnt = 0);

    void init_dummies();

    VkShaderModule get_or_create_inline_mod(uint64_t h0, uint64_t h1, const std::string& pool_dir, const ZstdDec& zstd);

    bool ensure_slot_buf(ReadbackSlot& s, VkDeviceSize bytes);

    bool ensure_present_readback(uint32_t slot, VkDeviceSize bytes);

    bool rotate_readback_slot();

    bool ensure_readback(VkDeviceSize bytes);

    template<typename M>
    static typename M::mapped_type lookup(const M& m, uint64_t k) {
        auto it = m.find(k);
        return (it != m.end()) ? it->second : VK_NULL_HANDLE;
    }

    VkPipeline resolve_pipe(uint64_t id);
    uint32_t warmup_compile_all_lazy_pipes(uint32_t num_threads, const std::string& pool_dir, ZstdDec& zstd, const std::vector<uint64_t>* filter_ids = nullptr, uint32_t flush_every = 32u);
    uint32_t precompile_lazy_pipe_subset(const std::vector<uint64_t>& cand_ids, uint32_t num_threads, const std::string& pool_dir, ZstdDec& zstd);
    std::vector<uint64_t> init_chunk_bind_pipes;
    bool warmup_metadata_only = false;
    const std::unordered_set<uint64_t>* warmup_live_pipe_filter = nullptr;
    uint32_t precompile_init_chunk_pipes(const std::string& pool_dir, const ZstdDec& zstd);

    static VkImageAspectFlags tap_full_aspect(VkFormat fmt, bool is_depth);

    bool ensure_tap_staging(VkDeviceSize need);
    bool ensure_tap_dev_scratch(VkDeviceSize need);

    bool ensure_tap_id_fs();

    bool ensure_tap_id_targets(uint32_t w, uint32_t h, VkFormat depth_fmt, bool need_legacy_rp);

    bool ensure_tap_id_aux_depth(uint32_t w, uint32_t h, VkFormat depth_fmt, uint32_t slot,
                                 bool need_legacy_rp, TapIdDepthSnap& out);

    VkPipeline get_or_create_id_pipe(uint64_t pipe_id, VkFormat depth_fmt, bool is_dynamic);

    bool ensure_tap_inline_asset_targets(uint32_t w, uint32_t h);

    bool ensure_tap_gpu_reducer(uint32_t slot);

    VkPipeline get_or_create_inline_asset_pipe(uint64_t pipe_id, const VkFormat* col_fmts, uint32_t nc,
                                               VkFormat depth_fmt, VkFormat stencil_fmt, bool draw_only = false);

    // =========================================================================
    // Universal GPU Render-Graph Shadow Taint Manager (Zero Heuristics, BDA)
    // =========================================================================
    bool taint_buf_is_device_local(uint64_t bid) const;

    uint32_t taint_resolve_raw_buf_asset(uint64_t bid, uint64_t off, uint64_t rng);

    uint32_t taint_alloc_buf_pages(uint64_t bid);

    void taint_sync_buf_slot(uint32_t slot, const SmDsBufBinding& b);

    void taint_sync_img_slot(uint32_t slot, uint64_t view_id);

    void taint_broadcast_img_slice(uint64_t img_id, const TaintImgSlice& sl);

    void taint_assign_img_slice(uint64_t img_id, const TaintImgSlice& sl);

    TaintImgSlice taint_ensure_img_slice(uint64_t img_id);

    void taint_on_img_clear(VkCommandBuffer cb, uint64_t img_id, bool active_cr,
                            const VkConditionalRenderingBeginInfoEXT* cur_cr);

    void taint_sync_bound_ds(uint64_t dsid);

    bool ensure_taint_buffers();

    void taint_begin_frame();

    const TaintPipeReflect& taint_get_comp_reflect(uint64_t pipe_id);

    const TaintPipeReflect& taint_get_gfx_reflect(uint64_t pipe_id);

    bool taint_eval_desc_slot(const SmSpirvDescRef& ref, uint32_t& out_slot) const;

    bool taint_has_static_slot_in_range(uint32_t lo, uint32_t hi_excl);

    bool taint_refs_touch_buf(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4],
                              bool check_static, bool check_dirty_dyn);

    void taint_mark_ref_write_bufs_dirty(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4]);

    bool taint_refs_touch_dirty_img(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4]) const;

    void taint_ensure_ref_write_imgs_dirty(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4]);

    static int32_t spv_max_io_location(const std::vector<uint32_t>& spv, uint32_t storage_class);

    VkPipeline get_or_create_taint_comp_pipe(uint64_t pipe_id);

    VkPipeline get_or_create_taint_gfx_pipe(uint64_t pipe_id, bool want_vs, bool want_out_rt);

    void tap_record_img_copies(VkCommandBuffer cb, const TapImgCopyReq* reqs, size_t count);
    void tap_flush_deferred_gbuf_mask(VkCommandBuffer cb, uint32_t mask, bool pause_cr = false, const VkConditionalRenderingBeginInfoEXT* cr = nullptr);
    void tap_flush_deferred_gbuf_img(VkCommandBuffer cb, uint64_t img_id, bool pause_cr = false, const VkConditionalRenderingBeginInfoEXT* cr = nullptr);
    void tap_record_img_copy(VkCommandBuffer cb, uint32_t rp_idx, uint32_t att_idx, const char* tag,
                             uint64_t view_id, VkImageLayout cur_lay, bool is_depth, bool overwrite_gbuf_slot = false);

    void tap_snapshot_ds_before_mutate(uint64_t dsid);

    void tap_copy_depth_for_id(VkCommandBuffer cb, uint32_t rp_idx, uint32_t draw_count, uint32_t color_count,
                               bool is_dynamic, uint64_t dep_view_id, VkImageLayout dep_lay,
                               bool update_primary_meta = true, uint64_t col0_img_id = 0ull);

    void tap_on_rp_end(VkCommandBuffer cb);

    bool record_cb_blob_into(VkCommandBuffer cb, const std::vector<uint8_t>& bin, bool do_preamble);
    bool record_seccmd_render_pass(VkCommandBuffer cb, const SmSecCmd& cmd, struct SecCmdRecCtx& ctx);
    bool record_seccmd_transfer_sync_rt(VkCommandBuffer cb, const SmSecCmd& cmd, struct SecCmdRecCtx& ctx);

    void replay_cb_blob(const std::vector<uint8_t>& bin);

    void signal_binary_sem_gpu(uint64_t sem_id, uint8_t lane);
    void consume_binary_sems_gpu(const std::vector<uint64_t>& sem_ids, uint8_t lane);

    void submit_mq_batch(uint8_t qslot,
                         const std::vector<SmClSemOpV2>& waits,
                         const std::vector<const std::vector<uint8_t>*>& cb_blobs,
                         const std::vector<SmClSemOpV2>& sigs);

    bool dump_present_ppm(uint64_t rec_img, uint32_t w, uint32_t h, VkFormat fmt,
                          const std::string& out_path, double& out_mean,
                          bool sync_wait = true, uint64_t fid = 0ull, bool log_frame = false);
    std::shared_ptr<void> acquire_present_slot_guard(uint32_t slot);
    void wait_present_slot_cpu_idle(uint32_t slot);
    void poll_completed_present_readbacks();
    bool harvest_pending_present_readback(uint32_t slot, double* opt_out_mean = nullptr);
    bool flush_all_pending_present_readbacks();

    void shutdown_icd_async_and_save(bool drain_queue) {
        if (!lib || !dev) return;
        using PfnIcdShutdown = void (*)(VkDevice, int);
        auto fn = reinterpret_cast<PfnIcdShutdown>(dlsym(lib, "smrast_icd_shutdown_async_and_save_pcache"));
        if (fn) fn(dev, drain_queue ? 1 : 0);
    }

    ~VkReplayEngine() {
        if (dev) {
            if (scatter_pipe && DestroyPipeline) { DestroyPipeline(dev, scatter_pipe, nullptr); scatter_pipe = VK_NULL_HANDLE; }
            if (scatter_pl && DestroyPipelineLayout) { DestroyPipelineLayout(dev, scatter_pl, nullptr); scatter_pl = VK_NULL_HANDLE; }
            if (scatter_dsl && DestroyDescriptorSetLayout) { DestroyDescriptorSetLayout(dev, scatter_dsl, nullptr); scatter_dsl = VK_NULL_HANDLE; }
            if (scatter_desc_buf && DestroyBuffer) { DestroyBuffer(dev, scatter_desc_buf, nullptr); scatter_desc_buf = VK_NULL_HANDLE; }
            if (scatter_desc_mem && FreeMemory) {
                if (scatter_desc_ptr && UnmapMemory) UnmapMemory(dev, scatter_desc_mem);
                FreeMemory(dev, scatter_desc_mem, nullptr);
                scatter_desc_mem = VK_NULL_HANDLE;
                scatter_desc_ptr = nullptr;
            }
        }
        destroy_rec_ctx(scratch_rec_ctx);
        scratch_rec_ctx = nullptr;
        tap_writer.stop();
        shutdown_icd_async_and_save(false);
        if (dev && DestroyQueryPool) {
            bool any_inflight_ts = false;
            for (int l = 0; l < 5 && !any_inflight_ts; ++l) {
                for (const auto& ms : mq_inflight[l]) {
                    if (ms.ts_pool != VK_NULL_HANDLE) { any_inflight_ts = true; break; }
                }
            }
            if (any_inflight_ts && !device_lost && DeviceWaitIdle) {
                (void)DeviceWaitIdle(dev);
            }
            auto drop_ts = [&](MqExecSlot& ms) {
                if (ms.ts_pool != VK_NULL_HANDLE) {
                    DestroyQueryPool(dev, ms.ts_pool, nullptr);
                    ms.ts_pool = VK_NULL_HANDLE;
                }
            };
            drop_ts(coal_ms);
            for (int l = 0; l < 5; ++l) {
                for (auto& ms : mq_free[l]) drop_ts(ms);
                for (auto& ms : mq_inflight[l]) drop_ts(ms);
            }
            for (VkQueryPool qp : abandoned_ts_pools) {
                if (qp != VK_NULL_HANDLE) DestroyQueryPool(dev, qp, nullptr);
            }
            abandoned_ts_pools.clear();
        }
    }

    std::shared_ptr<void> acquire_rb_slot_guard(uint32_t slot);
    void wait_rb_slot_cpu_idle(uint32_t slot);
    void poll_completed_tap_epochs();

    std::shared_ptr<void> acquire_staging_slot_guard(uint32_t slot);
    void wait_staging_slot_cpu_idle(uint32_t slot);
    bool rotate_tap_staging_slot();
    bool harvest_pending_tap_staging(uint32_t slot);
    void poll_completed_tap_staging();

    bool harvest_pending_tap_epoch(uint32_t slot, bool async_offload = true, bool allow_defer = false);

    bool flush_all_pending_tap_epochs();

    void tap_begin_frame(uint64_t fid, bool want_tap);

    static bool tap_convert_depth_to_f32(const uint8_t* src, size_t bytes, VkFormat fmt, uint32_t w, uint32_t h,
                                         std::vector<float>& out_f32);

    bool tap_run_id_pass_and_roi(const std::string& tap_dir, std::vector<uint32_t>* opt_out_draw_ids = nullptr);

    bool tap_run_hide_pass(uint64_t iid, uint32_t w, uint32_t h, VkFormat fmt, const std::string& tap_dir);

    void tap_finish_frame(uint64_t fid, uint64_t iid, uint32_t w, uint32_t h, VkFormat fmt, const std::string& render_out);

    void dispatch_v2_submit(PendingV2Commit&& pc);

    void flush_uncommitted_v2_submits();

    bool exec_op_resources(uint8_t op, Cursor& c, uint64_t fid);
    bool exec_op_pipelines(uint8_t op, Cursor& c, const std::string& pool_dir, const ZstdDec& zstd);
    bool exec_op_descriptors(uint8_t op, Cursor& c, const std::string& pool_dir, const ZstdDec& zstd, uint64_t fid);
    bool exec_op_submit(uint8_t op, Cursor& c, const std::string& pool_dir, const ZstdDec& zstd,
                        const std::string& render_out, uint64_t fid, size_t& rendered_cnt,
                        uint64_t dump_from, const std::unordered_set<uint64_t>* dump_set, double* out_dump_ms);
    bool exec_stream(Cursor& c, const std::string& pool_dir, const ZstdDec& zstd,
                     const std::string& render_out, uint64_t fid, size_t& rendered_cnt, uint64_t dump_from = 0,
                     const std::unordered_set<uint64_t>* dump_set = nullptr, double* out_dump_ms = nullptr);

    // Section 5.5 / R3-17: GOP-boundary checkpoint export & fail-closed restore
    size_t init_watermark_mems = 0u;
    size_t init_watermark_bufs = 0u;
    size_t init_watermark_imgs = 0u;
    size_t init_watermark_pipes = 0u;
    size_t init_watermark_dss = 0u;
    uint64_t post_init_lifecycle_ops = 0u;
    bool init_watermark_recorded = false;
    std::string trace_content_sha256;
    void mark_init_phase_complete() noexcept {
        init_watermark_mems = mems.size();
        init_watermark_bufs = bufs.size();
        init_watermark_imgs = imgs.size();
        init_watermark_pipes = pipes.size();
        init_watermark_dss = dss.size();
        post_init_lifecycle_ops = 0u;
        init_watermark_recorded = true;
    }
    inline void note_post_init_op(uint8_t op) noexcept {
        if (!init_watermark_recorded) return;
        switch (op) {
            case SMCL_OP_ALLOC_MEM:
            case SMCL_OP_ALLOC_MEM_V2:
            case SMCL_OP_FREE_MEM:
            case SMCL_OP_DESTROY_OBJ:
            case SMCL_OP_CREATE_BUFFER:
            case SMCL_OP_CREATE_BUFFER_V2:
            case SMCL_OP_CREATE_IMAGE:
            case SMCL_OP_CREATE_IMAGE_V2:
            case SMCL_OP_CREATE_SWAPCHAIN_IMG:
            case SMCL_OP_CREATE_IMG_VIEW:
            case SMCL_OP_CREATE_IMG_VIEW_V2:
            case SMCL_OP_CREATE_BUF_VIEW:
            case SMCL_OP_CREATE_BUF_VIEW_V2:
            case SMCL_OP_CREATE_SAMPLER:
            case SMCL_OP_CREATE_SAMPLER_V2:
            case SMCL_OP_SHADER_MODULE:
            case SMCL_OP_CREATE_DSL:
            case SMCL_OP_CREATE_DSL_V2:
            case SMCL_OP_CREATE_PIPE_LAYOUT:
            case SMCL_OP_CREATE_RENDER_PASS:
            case SMCL_OP_CREATE_RENDER_PASS_V2:
            case SMCL_OP_CREATE_FRAMEBUFFER:
            case SMCL_OP_CREATE_GFX_PIPE:
            case SMCL_OP_CREATE_GFX_PIPE_V2:
            case SMCL_OP_CREATE_COMP_PIPE:
            case SMCL_OP_ALLOC_DS:
            case SMCL_OP_ALLOC_DS_V2:
            case SMCL_OP_CREATE_QUERY_POOL:
            case SMCL_OP_CREATE_AS:
            case SMCL_OP_CREATE_RT_PIPE:
            case SMCL_OP_CREATE_RT_PIPE_V2:
            case SMCL_OP_CREATE_MICROMAP:
            case SMCL_OP_CREATE_SEMAPHORE:
                post_init_lifecycle_ops++;
                break;
            default:
                break;
        }
    }
    bool export_gop_checkpoint(const std::string& path, uint64_t fid, std::string* err_out = nullptr);
    bool restore_gop_checkpoint(const std::string& path, uint64_t& out_fid, std::string* err_out = nullptr,
                                bool allow_partial_checkpoint = false);

    // Full GPU & Vulkan-object Init-Prefix Snapshot ("SMSN01")
    bool snapshot_recording = false;
    bool restoring_snapshot = false;
    SnapshotObjectTracker snap_tracker;
    std::unordered_map<uint64_t, SnapBdaVerifyEntry> snap_buf_bda_recs;
    std::unordered_map<uint64_t, SnapBdaVerifyEntry> snap_as_bda_recs;
    std::unordered_set<uint64_t> snap_as_built_ids;
    std::unordered_map<uint64_t, uint64_t> snap_as_build_seq;
    uint64_t snap_as_build_seq_cur = 0ull;
    std::string snap_unsupported_reason;
    bool export_init_snapshot(const std::string& path, uint64_t fid, uint32_t init_chunk_count,
                              std::string* err_out = nullptr);
    bool restore_init_snapshot(const std::string& path, const std::string& pool_dir, const ZstdDec& zstd,
                               uint64_t& out_fid, std::string* err_out = nullptr,
                               bool* out_is_mid_session = nullptr);
};

inline constexpr const char* kMidSessionTraceDigest = "MID_SESSION_LIVE";

// Returns true iff `hdr` represents a live mid-session capture snapshot ("MID_SESSION_LIVE").
bool is_mid_session_snapshot_header(const SnapshotHeader& hdr) noexcept;

// Resolves the pool directory for a trace/clip directory: prefers `<trace_dir>/pool` when it
// exists and is non-empty, otherwise falls back to `<trace_dir>/../pool` if present (shared pool).
std::string resolve_clip_pool_dir(const std::string& trace_dir);

// Resolves the pool directory for restoring a snapshot file: prefers `primary_pool_dir` when
// non-empty, otherwise checks `<snap_dir>/pool`, `<snap_dir>/../pool`, and `<primary>/../../pool`.
std::string resolve_snapshot_pool_dir(const std::string& primary_pool_dir, const std::string& snap_path);

} // namespace smrast::replay
