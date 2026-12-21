// batch_local.h — Internal declarations shared across split smrast_batch.cpp units
#pragma once

#include "smrast_icd_internal.h"


#pragma GCC visibility push(hidden)

static constexpr uint32_t SM_FS_SP_K_MASK = (7u << 12u) | (7u << 20u);

struct SmWaveVsRun { uint32_t r0, len, verts, ws_vs_idx; };

struct SmWaveStage1State {
    bool is_nanite = false;
    bool any_ind = false;
    bool use_mega_idx_reuse = false;
    bool need_mat_slots = false;
    bool used_xfer = false;
    bool can_defer_rt = false;
    uint32_t slot_id = 0u;
    uint32_t meta_base = 0u;
    uint32_t bp_base = 0u;
    uint32_t K = 0u;
    std::vector<SmWaveVsRun> vs_runs;
    std::vector<const SmBatchedDraw*> dptrs;
    SmWaveRtJob rt_job;
};
struct SmWaveFsDsRef {
    VkDescriptorSet ds = VK_NULL_HANDLE;
    uint32_t set_idx = 0u;
    const SmPipeline* pipe = nullptr;
    uint32_t dyn_cnt = 0u;
    uint32_t dyn_min[SmBatchedDraw::MAX_DYN] = {0};
    uint32_t dyn_max[SmBatchedDraw::MAX_DYN] = {0};
    bool     dyn_unknown = false;
};
struct SmBatchRasterCtx {
    SmCommandBuffer* scb = nullptr;
    SmCommandBuffer* sub_cb = nullptr;
    SmDevice* dev = nullptr;
    SmDrawBatch* B = nullptr;
    SmRasterSlot* S = nullptr;
    const SmBatchPlanDecision* plan = nullptr;
    uint32_t K = 0u;
    uint32_t cap_tiles = 0u;
    uint32_t max_pers_wgs = 0u;
    uint32_t tile_wgs = 0u;
    uint32_t b_max_tpt = 0u;
    uint32_t b_stn_fl = 0u;
    uint32_t bp_base = 0u;
    uint32_t fuse_bits = 0u;
    VkDeviceSize pers_tile_ind_off = 0u;
    uint64_t dep_bda = 0ULL;
    uint64_t hiz_bda = 0ULL;
    bool pers_fine = false;
    bool pers_fs = false;
    bool pers_dh = false;
    bool is_single_small = false;
    bool occ_small_coop = false;
    bool b_is_msaa = false;
    bool has_fs = false;
    bool batch_early_stn = false;
    bool batch_compact_stn = false;
    bool need_mat_slots = false;
    bool can_fuse_dep = false;
    bool m_bin_direct_depth = false;
    bool hopper_uber_mega_done = false;
    bool hopper_cluster_done = false;
    bool m_ind_bar_done = true;
    bool fused_dep_hiz_done = false;

    void ensure_m_ind_bar() {
        if (!m_ind_bar_done) {
            emit_bin_to_indirect_barrier(scb);
            m_ind_bar_done = true;
        }
    }

    void bind_batch_fs(uint32_t fs_slot_idx, bool use_pers, VkPipeline override_pipe = VK_NULL_HANDLE) {
        auto* fp = B->fs_owner_pipe;
        VkPipelineLayout fpl = fp->fs_canon_layout ? fp->fs_canon_layout : fp->layout->sm_fs_layout;
        uint32_t fs_dyn_off = fs_slot_idx * (uint32_t)sizeof(SmFsParamsUBO);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                override_pipe ? override_pipe : (use_pers ? sm_get_fs_mode_pipe(dev, fp, 1u) : fp->fs_comp_pipe));
        uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
        for (uint32_t s = 0u; s < fp->layout->sm_set_index && s < 8u; ++s) {
            if ((B->fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                              s, 1, &B->fs_app_sets[s], B->fs_app_dyn_cnt[s],
                                              B->fs_app_dyn_cnt[s] ? B->fs_app_dyn_off[s] : nullptr);
            }
        }
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                      fp->layout->sm_set_index, 1, &B->fs_ds, 1, &fs_dyn_off);
        if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                          fp->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
        }
        if (!fp->fs_batched_push_ok && fp->fs_uses_push_constants && B->fs_push_size > 0u && !fp->layout->push_ranges.empty()) {
            for (const auto& pr : fp->layout->push_ranges) {
                if (pr.offset < B->fs_push_size) {
                    uint32_t sz = std::min(pr.size, B->fs_push_size - pr.offset);
                    if (sz > 0u)
                        dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, B->fs_push_data + pr.offset);
                }
            }
        }
    }
};

const uint8_t* sm_bd_push_ptr(const SmCommandBuffer* scb, const SmBatchedDraw& d);
const SmBindlessMatEntry* sm_bd_mat_ptr(const SmCommandBuffer* scb, const SmBatchedDraw& d);
bool sm_vs_run_same(const SmBatchedDraw& a, const SmBatchedDraw& b, const uint8_t* push_base);
bool sm_vs_run_less(const SmBatchedDraw& a, const SmBatchedDraw& b, const uint8_t* push_base);
int sm_stn_writeonly_mode(bool eff_stest, uint32_t front_cfg, uint32_t back_cfg);
bool sm_stn_ro_depth_ok(bool eff_stest, uint32_t front_cfg, uint32_t back_cfg);
bool sm_mode5_enabled();
void sm_wave_emit_one_bin(SmCommandBuffer* scb, const SmWaveRtJob& J, size_t wave_n, uint32_t max_pers_wgs, uint32_t bin_ctas_per_sm, uint32_t wave_split_ctas, bool& out_dpx_ok, bool disable_curast = false);
void sm_wave_emit_one_hiz(SmCommandBuffer* scb, const SmWaveRtJob& J, size_t wave_n, uint32_t max_pers_wgs, bool pers_dh, uint32_t wave_split_ctas, bool eff_do_hiz);
void sm_wave_exec_stage2_wave(SmCommandBuffer* scb, const std::vector<SmWaveRtJob*>& wave, bool skip_bin = false, std::vector<SmWaveRtJob*>* defer_hiz_out = nullptr);
void sm_wave_push_fs_ds_ref(std::vector<SmWaveFsDsRef>& v, VkDescriptorSet ds, uint32_t set_idx, const SmPipeline* pipe, uint32_t dyn_cnt, const uint32_t* dyn_offs);
void sm_wave_collect_job_fs_read_bufs(SmDevice* dev, SmWaveRtJob& job, const std::vector<SmWaveFsDsRef>& fs_refs);
void sm_wave_push_u_ds(std::vector<VkDescriptorSet>& v, VkDescriptorSet ds);
void sm_wave_check_vs_img_hazards(SmCommandBuffer* scb, const std::vector<VkDescriptorSet>& vs_img_ds);
void sm_wave_emit_vs_runs(SmCommandBuffer* scb, const SmWaveStage1State& st, VkPipeline& last_vp, VkPipelineLayout& last_vpl, VkDescriptorSet last_sets[8]);
bool sm_wave_prep_fip_one(SmCommandBuffer* scb, SmDrawBatch& B, SmWaveStage1State& st, std::vector<VkDescriptorSet>& out_vs_img_ds);
bool sm_wave_prep_fip_nanite(SmCommandBuffer* scb, const std::vector<SmDrawBatch*>& mats, SmWaveStage1State& st, std::vector<VkDescriptorSet>& out_vs_img_ds);
void sm_batch_emit_occ_direct(SmBatchRasterCtx& ctx);
void sm_batch_emit_blend_peel(SmBatchRasterCtx& ctx);
void sm_batch_emit_discard_peel(SmBatchRasterCtx& ctx);
void sm_batch_emit_standard_fine_fs(SmBatchRasterCtx& ctx);
bool sm_dag_enabled(SmDevice* dev, SmCommandBuffer* scb);
void sm_flush_nanite_multi_fs(SmCommandBuffer* scb, const std::vector<SmDrawBatch*>& mats, const std::vector<std::pair<uint16_t, uint16_t>>* order = nullptr);

template <typename RecordFn>
static bool sm_dag_fork_and_join(SmCommandBuffer* scb, uint32_t want_lanes, RecordFn&& record_lane) {
    SmDevice* dev = scb->dev;
    const uint32_t max_lanes = 1u + (uint32_t)std::min<size_t>(dev->dag_async_queues.size(), 7u);
    const uint32_t L = std::min(want_lanes, max_lanes);
    if (L < 2u || !sm_dag_enabled(dev, scb)) return false;

    VkCommandBuffer alloc_cbs[9] = {};
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                     scb->owner_real_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, L + 1u};
    if (dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, alloc_cbs) != VK_SUCCESS) return false;

    if (dev->fn.EndCommandBuffer(scb->real_cb) != VK_SUCCESS) {
        dev->fn.FreeCommandBuffers(dev->real_dev, scb->owner_real_pool, L + 1u, alloc_cbs);
        return false;
    }

    SmDagSeg pre_seg{};
    pre_seg.cb = scb->real_cb;
    pre_seg.lane = 0u;
    pre_seg.pred_cnt = scb->dag_cur_pred_cnt;
    for (uint32_t p = 0; p < scb->dag_cur_pred_cnt && p < 8u; ++p) pre_seg.preds[p] = scb->dag_cur_preds[p];
    const uint32_t pre_idx = (uint32_t)scb->dag_segs.size();
    scb->dag_segs.push_back(pre_seg);
    scb->extra_real_cbs.push_back(scb->real_cb);

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    uint32_t worker_idxs[8] = {};
    for (uint32_t lane = 0; lane < L; ++lane) {
        VkCommandBuffer wcb = alloc_cbs[lane];
        dev->fn.BeginCommandBuffer(wcb, &cbbi);
        record_lane(lane, L, wcb);
        dev->fn.EndCommandBuffer(wcb);
        SmDagSeg wseg{};
        wseg.cb = wcb;
        wseg.lane = lane;
        wseg.pred_cnt = 1u;
        wseg.preds[0] = pre_idx;
        worker_idxs[lane] = (uint32_t)scb->dag_segs.size();
        scb->dag_segs.push_back(wseg);
        scb->extra_real_cbs.push_back(wcb);
    }

    VkCommandBuffer cont_cb = alloc_cbs[L];
    dev->fn.BeginCommandBuffer(cont_cb, &cbbi);
    scb->real_cb = cont_cb;
    scb->dag_cur_pred_cnt = L;
    for (uint32_t lane = 0; lane < L; ++lane) scb->dag_cur_preds[lane] = worker_idxs[lane];
    scb->comp_state_dirty = true;
    return true;
}

#pragma GCC visibility pop
