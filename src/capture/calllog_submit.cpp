#include <dlfcn.h>
#include "smrast/capture/calllog_internal.h"
#include "skip_render.h"
#include "smrast/common/host_quota.h"
#include "smrast/capture/serialize_arena.h"

using namespace smrast::capture;

// =============================================================================
// Full SmSecCmd CB Serialization & Content-Addressed Pool Dedup
// =============================================================================
void sm_calllog_register_cb(void* cb_key, const std::vector<SmSecCmd>& cmds) {
    if (!g_sm_calllog_enabled || !cb_key) return;
    thread_local std::vector<uint8_t> bin;
    smrast::capture::serialize_seccmd_stream(cmds, bin);
    CallLogState::CbScanMeta meta{};
    const bool need_legacy_meta = (g_cl.dirty_mode == DirtyMode::MEMCMP) || g_cl.touched_mode_enabled;

    VkBuffer cur_vb[16]{};
    VkDeviceSize cur_vb_off[16]{};
    VkDeviceSize cur_vb_stride[16]{};
    VkDeviceSize cur_vb_size[16]{};
    uint32_t cur_vb_mask = 0u;
    bool has_dyn_vtx_in = false;
    VkPipeline cur_pipe = VK_NULL_HANDLE;
    VkBuffer cur_ib = VK_NULL_HANDLE;
    VkDeviceSize cur_ib_off = 0;
    uint32_t cur_ib_type = 0;
    struct PendingDrawVb {
        VkPipeline pipe; uint32_t binding;
        VkBuffer vb; VkDeviceSize vb_off; VkDeviceSize vb_stride;
        uint64_t max_el;
    };
    struct PendingDrawIdxVb {
        VkPipeline pipe; uint32_t binding;
        VkBuffer vb; VkDeviceSize vb_off; VkDeviceSize vb_stride;
        VkBuffer ib; VkDeviceSize ib_off; uint32_t ib_type;
        uint32_t idx_cnt; uint32_t inst_cnt; uint32_t first_idx; int32_t vtx_off; uint32_t first_inst;
        bool dyn_vtx_in;
    };
    thread_local std::vector<PendingDrawVb> pending_draw;
    thread_local std::vector<PendingDrawIdxVb> pending_didx;
    thread_local std::vector<VkPipeline> bound_pipes;
    pending_draw.clear();
    pending_didx.clear();
    bound_pipes.clear();

    for (const auto& c : cmds) {

        switch (c.type) {
            case SmSecCmd::DRAW:
            case SmSecCmd::DRAW_IDX:
            case SmSecCmd::DRAW_IND:
            case SmSecCmd::DRAW_IDX_IND:
            case SmSecCmd::DRAW_IND_CNT:
            case SmSecCmd::DRAW_IDX_IND_CNT:
            case SmSecCmd::DRAW_MESH_TASKS:
            case SmSecCmd::DRAW_MESH_TASKS_IND:
            case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                meta.draw_cnt++;
                meta.has_gpu_work = true;
                break;
            case SmSecCmd::DISPATCH:
            case SmSecCmd::DISPATCH_IND:
            case SmSecCmd::TRACE_RAYS:
            case SmSecCmd::TRACE_RAYS_IND:
            case SmSecCmd::TRACE_RAYS_IND2:
            case SmSecCmd::BUILD_AS:
            case SmSecCmd::BUILD_AS_IND:
                meta.dispatch_cnt++;
                meta.has_gpu_work = true;
                break;
            case SmSecCmd::COPY_BUF: {
                uint32_t rc = c.u[0];
                if (c.h[0] && c.h[1] && rc && c.blob.size() >= rc * sizeof(VkBufferCopy)) {
                    const auto* rgs = reinterpret_cast<const VkBufferCopy*>(c.blob.data());
                    for (uint32_t k = 0; k < rc; ++k) {
                        if (rgs[k].size > 0) {
                            CallLogState::CbBufWrite bw{};
                            bw.kind = 0u;
                            bw.src = (VkBuffer)(uintptr_t)c.h[0];
                            bw.dst = (VkBuffer)(uintptr_t)c.h[1];
                            bw.src_off = rgs[k].srcOffset;
                            bw.dst_off = rgs[k].dstOffset;
                            bw.size = rgs[k].size;
                            meta.dst_buf_writes.push_back(std::move(bw));
                        }
                    }
                }
                break;
            }
            case SmSecCmd::UPD_BUF: {
                if (c.h[0] && c.off[1] > 0 && c.blob.size() >= (size_t)c.off[1]) {
                    CallLogState::CbBufWrite bw{};
                    bw.kind = 1u;
                    bw.dst = (VkBuffer)(uintptr_t)c.h[0];
                    bw.dst_off = c.off[0];
                    bw.size = c.off[1];
                    bw.data.assign(c.blob.begin(), c.blob.begin() + (ptrdiff_t)c.off[1]);
                    meta.dst_buf_writes.push_back(std::move(bw));
                }
                break;
            }
            case SmSecCmd::FILL_BUF: {
                if (c.h[0] && c.off[1] > 0) {
                    CallLogState::CbBufWrite bw{};
                    bw.kind = 2u;
                    bw.dst = (VkBuffer)(uintptr_t)c.h[0];
                    bw.dst_off = c.off[0];
                    bw.size = c.off[1];
                    bw.fill_val = c.u[0];
                    meta.dst_buf_writes.push_back(std::move(bw));
                }
                break;
            }
            default: break;
        }
        if (!need_legacy_meta) continue;

        switch (c.type) {
            case SmSecCmd::BIND_PIPE: {
                VkPipeline bp = (VkPipeline)(uintptr_t)c.h[0];
                if (bp) bound_pipes.push_back(bp);
                if (c.u[0] == (uint32_t)VK_PIPELINE_BIND_POINT_GRAPHICS) cur_pipe = bp;
                break;
            }
            case SmSecCmd::SET_VTX_IN:
                has_dyn_vtx_in = true;
                for (uint32_t b = 0; b < 16; ++b) cur_vb_stride[b] = 0u;
                break;
            case SmSecCmd::BUILD_AS:
            case SmSecCmd::BUILD_AS_IND:
            case SmSecCmd::TRACE_RAYS:
            case SmSecCmd::TRACE_RAYS_IND:
            case SmSecCmd::TRACE_RAYS_IND2:
            case SmSecCmd::BUILD_MICROMAP:
                meta.uses_bda_pipe = true;
                break;
            case SmSecCmd::DRAW: {
                uint64_t max_el = (uint64_t)c.u[2] + (uint64_t)c.u[0] + (uint64_t)c.u[3] + (uint64_t)c.u[1];
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        if (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE) {
                            meta.slices.push_back({cur_vb[b], cur_vb_off[b], cur_vb_size[b], true});
                        } else if (has_dyn_vtx_in) {
                            meta.slices.push_back({cur_vb[b], cur_vb_off[b], 0ull, false});
                        } else {
                            pending_draw.push_back({cur_pipe, b, cur_vb[b], cur_vb_off[b], cur_vb_stride[b], max_el});
                        }
                    }
                }
                break;
            }
            case SmSecCmd::DRAW_IDX: {
                if (cur_ib) {
                    VkDeviceSize ib_es = (cur_ib_type == VK_INDEX_TYPE_UINT16) ? 2ull :
                                         (cur_ib_type == 1000265000u /* VK_INDEX_TYPE_UINT8_EXT */) ? 1ull : 4ull;
                    VkDeviceSize ib_sz = ((uint64_t)c.u[2] + (uint64_t)c.u[0]) * ib_es;
                    meta.slices.push_back({cur_ib, cur_ib_off, std::max<VkDeviceSize>(4096ull, ib_sz), true});
                }
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        if (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE) {
                            meta.slices.push_back({cur_vb[b], cur_vb_off[b], cur_vb_size[b], true});
                        } else {
                            pending_didx.push_back({cur_pipe, b, cur_vb[b], cur_vb_off[b], cur_vb_stride[b],
                                                    cur_ib, cur_ib_off, cur_ib_type,
                                                    c.u[0], c.u[1], c.u[2], c.i[0], c.u[3], has_dyn_vtx_in});
                        }
                    }
                }
                break;
            }
            case SmSecCmd::DRAW_IND:
            case SmSecCmd::DRAW_IDX_IND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(16u, c.u[1]), true});
                if (cur_ib) meta.slices.push_back({cur_ib, cur_ib_off, 0ull, false});
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        bool has_sz = (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE);
                        meta.slices.push_back({cur_vb[b], cur_vb_off[b], has_sz ? cur_vb_size[b] : 0ull, has_sz});
                    }
                }
                break;
            case SmSecCmd::DRAW_IND_CNT:
            case SmSecCmd::DRAW_IDX_IND_CNT:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(16u, c.u[1]), true});
                if (c.h[1]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[1], c.off[1], 4ull, true});
                if (cur_ib) meta.slices.push_back({cur_ib, cur_ib_off, 0ull, false});
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        bool has_sz = (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE);
                        meta.slices.push_back({cur_vb[b], cur_vb_off[b], has_sz ? cur_vb_size[b] : 0ull, has_sz});
                    }
                }
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(12u, c.u[1]), true});
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(12u, c.u[1]), true});
                if (c.h[1]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[1], c.off[1], 4ull, true});
                break;
            case SmSecCmd::BEGIN_COND_REND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], 4ull, true});
                break;
            case SmSecCmd::DISPATCH_IND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], 16ull, true});
                break;
            case SmSecCmd::BIND_VB: {
                uint32_t first = c.u[0], cnt = c.u[1];
                if (cnt && c.blob.size() >= cnt * 16u) {
                    const uint64_t* bs = reinterpret_cast<const uint64_t*>(c.blob.data());
                    const VkDeviceSize* os = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + cnt * 8u);
                    for (uint32_t k = 0; k < cnt && (first + k) < 16u; ++k) {
                        cur_vb[first + k] = (VkBuffer)(uintptr_t)bs[k];
                        cur_vb_off[first + k] = os[k];
                        cur_vb_size[first + k] = 0ull;
                        if (bs[k]) cur_vb_mask |= (1u << (first + k));
                        else cur_vb_mask &= ~(1u << (first + k));
                    }
                }
                break;
            }
            case SmSecCmd::BIND_VB2_STRIDE: {
                uint32_t first = c.u[0], cnt = c.u[1];
                bool has_st = (c.u[2] != 0u || (c.u[2] == 0u && c.u[3] == 0u));
                bool has_sz = (c.u[3] != 0u);
                size_t off = 0u;
                if (has_st && cnt && c.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                    const VkDeviceSize* st = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + off);
                    for (uint32_t k = 0; k < cnt && (first + k) < 16u; ++k) cur_vb_stride[first + k] = st[k];
                    off += cnt * sizeof(VkDeviceSize);
                }
                if (has_sz && cnt && c.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                    const VkDeviceSize* sz = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + off);
                    for (uint32_t k = 0; k < cnt && (first + k) < 16u; ++k) cur_vb_size[first + k] = sz[k];
                }
                break;
            }
            case SmSecCmd::BIND_IB:
                cur_ib = (VkBuffer)(uintptr_t)c.h[0];
                cur_ib_off = c.off[0];
                cur_ib_type = c.u[0];
                break;
            case SmSecCmd::BIND_DS: {
                uint32_t cnt = c.u[2];
                if (cnt && c.blob.size() >= cnt * 8u) {
                    const uint64_t* sets = reinterpret_cast<const uint64_t*>(c.blob.data());
                    CallLogState::CbDsBind dsb;
                    dsb.sets.reserve(cnt);
                    for (uint32_t k = 0; k < cnt; ++k) dsb.sets.push_back((VkDescriptorSet)(uintptr_t)sets[k]);
                    dsb.dyn_offs = c.dyn_offs;
                    meta.ds_binds.push_back(std::move(dsb));
                }
                break;
            }
            case SmSecCmd::PUSH_DESC: {
                uint32_t wc = c.u[2];
                if (wc && c.blob.size() >= wc * sizeof(VkWriteDescriptorSet)) {
                    const auto* ws = reinterpret_cast<const VkWriteDescriptorSet*>(c.blob.data());
                    size_t off = wc * sizeof(VkWriteDescriptorSet);
                    for (uint32_t k = 0; k < wc; ++k) {
                        uint32_t dc = ws[k].descriptorCount;
                        if (ws[k].pImageInfo && off + dc * sizeof(VkDescriptorImageInfo) <= c.blob.size()) {
                            const auto* ii = reinterpret_cast<const VkDescriptorImageInfo*>(c.blob.data() + off);
                            for (uint32_t j = 0; j < dc; ++j) if (ii[j].imageView) meta.iv_binds.push_back(ii[j].imageView);
                            off += dc * sizeof(VkDescriptorImageInfo);
                        } else if (ws[k].pBufferInfo && off + dc * sizeof(VkDescriptorBufferInfo) <= c.blob.size()) {
                            const auto* bi = reinterpret_cast<const VkDescriptorBufferInfo*>(c.blob.data() + off);
                            for (uint32_t j = 0; j < dc; ++j) {
                                if (bi[j].buffer) meta.slices.push_back({bi[j].buffer, bi[j].offset, bi[j].range, bi[j].range != VK_WHOLE_SIZE});
                            }
                            off += dc * sizeof(VkDescriptorBufferInfo);
                        } else if (ws[k].pTexelBufferView && off + dc * sizeof(VkBufferView) <= c.blob.size()) {
                            const auto* bvs = reinterpret_cast<const VkBufferView*>(c.blob.data() + off);
                            for (uint32_t j = 0; j < dc; ++j) if (bvs[j]) meta.bv_binds.push_back(bvs[j]);
                            off += dc * sizeof(VkBufferView);
                        } else if (ws[k].pNext == (const void*)(uintptr_t)1u && off + dc * sizeof(uint64_t) <= c.blob.size()) {
                            off += dc * sizeof(uint64_t);
                        }
                    }
                }
                break;
            }
            case SmSecCmd::COPY_IMG:
            case SmSecCmd::COPY_IMG_TO_BUF:
            case SmSecCmd::BLIT_IMG:
            case SmSecCmd::RESOLVE_IMG:
                if (c.h[0]) meta.img_binds.push_back((VkImage)(uintptr_t)c.h[0]);
                break;
            case SmSecCmd::COPY_BUF: {
                uint32_t rc = c.u[0];
                if (c.h[0] && rc && c.blob.size() >= rc * sizeof(VkBufferCopy)) {
                    const auto* rgs = reinterpret_cast<const VkBufferCopy*>(c.blob.data());
                    for (uint32_t k = 0; k < rc; ++k) {
                        if (rgs[k].size > 0) meta.copy_buf_slices.push_back({(VkBuffer)(uintptr_t)c.h[0], rgs[k].srcOffset, rgs[k].size, true});
                    }
                }
                break;
            }
            case SmSecCmd::COPY_BUF_TO_IMG: {
                uint32_t rc = c.u[1];
                if (c.h[0] && c.h[1] && rc && c.blob.size() >= rc * sizeof(VkBufferImageCopy)) {
                    const auto* rgs = reinterpret_cast<const VkBufferImageCopy*>(c.blob.data());
                    for (uint32_t k = 0; k < rc; ++k) {
                        meta.copy_img_slices.push_back({(VkBuffer)(uintptr_t)c.h[0], (VkImage)(uintptr_t)c.h[1], rgs[k]});
                    }
                }
                break;
            }
            default: break;
        }
    }
    // Pre-hash CB blob OUTSIDE g_cl.mtx on the game's parallel command-recording worker threads!
    meta.pre_hash = hash128(bin.data(), bin.size());
    meta.has_pre_hash = true;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (need_legacy_meta) {
        for (VkPipeline p : bound_pipes) {
            if (g_cl.bda_pipes.count(p)) { meta.uses_bda_pipe = true; break; }
        }
        for (const auto& pd : pending_draw) {
            VkDeviceSize stride = pd.vb_stride;
            auto pit = g_cl.pipe_vtx_info.find(pd.pipe);
            if (pit != g_cl.pipe_vtx_info.end() && pd.binding < 16u && pit->second.strides[pd.binding] > stride) {
                stride = pit->second.strides[pd.binding];
            }
            if (stride == 0 && pit == g_cl.pipe_vtx_info.end()) {
                meta.slices.push_back({pd.vb, pd.vb_off, 0ull, false});
            } else {
                VkDeviceSize bsz = std::max<VkDeviceSize>(4096ull, pd.max_el * std::max<VkDeviceSize>(stride, 256ull));
                meta.slices.push_back({pd.vb, pd.vb_off, bsz, true});
            }
        }
        for (const auto& pd : pending_didx) {
            if (pd.dyn_vtx_in) {
                meta.slices.push_back({pd.vb, pd.vb_off, 0ull, false});
                continue;
            }
            auto pit = g_cl.pipe_vtx_info.find(pd.pipe);
            if (pit == g_cl.pipe_vtx_info.end() || pd.binding >= 16u) {
                // Unknown pipeline vertex rate (e.g. secondary CB): fail-closed to full bound VB.
                meta.slices.push_back({pd.vb, pd.vb_off, 0ull, false});
                continue;
            }
            VkDeviceSize stride = pd.vb_stride;
            if (stride == 0 && pit->second.strides[pd.binding] > 0) stride = pit->second.strides[pd.binding];
            bool is_inst = (pit->second.inst_mask & (1u << pd.binding)) != 0u;
            if (is_inst) {
                VkDeviceSize es = std::max<VkDeviceSize>(stride, 256ull);
                VkDeviceSize sz = std::max<VkDeviceSize>(4096ull, ((uint64_t)pd.first_inst + (uint64_t)pd.inst_cnt) * es);
                meta.slices.push_back({pd.vb, pd.vb_off, sz, true});
            } else {
                meta.draw_idx_vbs.push_back({pd.vb, pd.vb_off, stride, pd.ib, pd.ib_off, pd.ib_type,
                                             pd.idx_cnt, pd.first_idx, pd.vtx_off});
            }
        }
    }
    auto& dst_bin = g_cl.cb_blobs[cb_key];
    dst_bin.resize(bin.size());
    if (!bin.empty()) std::memcpy(dst_bin.data(), bin.data(), bin.size());
    g_cl.cb_meta[cb_key] = std::move(meta);
}

void sm_calllog_on_reset_cb(void* cb_key) {
    if (!g_sm_calllog_enabled || !cb_key) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.cb_blobs.erase(cb_key);
    g_cl.cb_meta.erase(cb_key);
}

void sm_calllog_on_begin_rendering(void* cb_key, const VkRenderingInfo* ri) {
    if (!g_sm_calllog_enabled || !ri) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    if (g_cl.in_rp_block && g_cl.rp_owner != cb_key) return;
    g_cl.in_rp_block = true;
    g_cl.rp_owner = cb_key;
    g_cl.active_rp_buf.clear();
    append_u8(g_cl.active_rp_buf, SMCL_OP_BEGIN_RENDERING);
    append_u32(g_cl.active_rp_buf, ri->renderArea.extent.width);
    append_u32(g_cl.active_rp_buf, ri->renderArea.extent.height);
    append_u32(g_cl.active_rp_buf, ri->colorAttachmentCount);
}

void sm_calllog_on_end_rendering(void* cb_key) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.in_rp_block || g_cl.rp_owner != cb_key) return;
    append_u8(g_cl.active_rp_buf, SMCL_OP_END_RENDERING);
    Hash128 h = hash128(g_cl.active_rp_buf.data(), g_cl.active_rp_buf.size());
    uint64_t bh = h.h0 ^ h.h1;
    if (g_cl.prev_frame_rp_hashes.count(bh)) {
        append_u8(g_cl.cur_stream, SMCL_OP_REPEAT_RP_BLOCK);
        append_u64(g_cl.cur_stream, bh);
        append_u32(g_cl.cur_stream, (uint32_t)g_cl.active_rp_buf.size());
        g_cl.frame_rp_repeats++;
    } else {
        append_bytes(g_cl.cur_stream, g_cl.active_rp_buf.data(), g_cl.active_rp_buf.size());
    }
    g_cl.cur_rp_blocks.push_back({bh});
    g_cl.active_rp_buf.clear();
    g_cl.in_rp_block = false;
    g_cl.rp_owner = nullptr;
}

void sm_calllog_on_bind_pipe(void* cb_key, VkPipelineBindPoint bp, VkPipeline pipe) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, SMCL_OP_BIND_PIPE);
    append_u8(s, (uint8_t)bp);
    append_u64(s, (uint64_t)(uintptr_t)pipe);
}

void sm_calllog_on_draw(void* cb_key, uint8_t op, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e, uint64_t ind_buf, uint64_t ind_off) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, op);
    append_u32(s, a); append_u32(s, b); append_u32(s, c); append_i32(s, d); append_u32(s, e);
    if (op == SMCL_OP_DRAW_IND || op == SMCL_OP_DRAW_IDX_IND) {
        append_u64(s, ind_buf);
        append_u64(s, ind_off);
    }
    g_cl.frame_draws++;
}

void sm_calllog_on_dispatch(void* cb_key, uint32_t gx, uint32_t gy, uint32_t gz, uint64_t ind_buf, uint64_t ind_off) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    if (ind_buf) {
        append_u8(s, SMCL_OP_DISPATCH_IND);
        append_u64(s, ind_buf);
        append_u64(s, ind_off);
    } else {
        append_u8(s, SMCL_OP_DISPATCH);
        append_u32(s, gx); append_u32(s, gy); append_u32(s, gz);
    }
    g_cl.frame_dispatches++;
}

// Restored from e758f8a (SmCallLog v3.0): exact CB touched-range batch slice collector.
// Scans ONLY slabs tracked in SlabTrackMode::TOUCHED_RANGE (never double-scanning UFFD/WW slabs),
// feeding merged byte ranges into scan_mapped_ranges_locked() (async DirtyArena + MOVNTDQA + FastCDC).
static void harvest_touched_range_locked(void* const* cb_keys, uint32_t cb_cnt, std::vector<uint8_t>& sink) {
    if (g_cl.touched_slabs_active == 0u) return;
    struct timespec dp_t0{};
    if (__builtin_expect(g_cl.profile_dirty, 0)) clock_gettime(CLOCK_MONOTONIC, &dp_t0);
    const uint64_t bytes_before = g_cl.touched_scan_bytes;
    auto dp_finish = [&]() {
        if (__builtin_expect(g_cl.profile_dirty, 0)) {
            struct timespec dp_t1{};
            clock_gettime(CLOCK_MONOTONIC, &dp_t1);
            g_cl.dp_touched_ns += (uint64_t)(dp_t1.tv_sec - dp_t0.tv_sec) * 1000000000ull +
                                  (uint64_t)(dp_t1.tv_nsec - dp_t0.tv_nsec);
            g_cl.dp_touched_bytes += (g_cl.touched_scan_bytes - bytes_before);
        }
    };

    // Fail-closed: if caller has no CB list (e.g. calllog.req start, forced drain, or unit test),
    // flush all TOUCHED_RANGE slabs completely so zero bytes can ever be missed.
    if (!cb_keys || cb_cnt == 0u) {
        for (auto& kv : g_cl.mapped) {
            if (kv.second.track_mode == SlabTrackMode::TOUCHED_RANGE && kv.second.host_ptr && kv.second.size > 0) {
                std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)kv.second.size}};
                scan_mapped_ranges_locked(kv.first, kv.second, full, sink);
                g_cl.touched_scan_bytes += kv.second.size;
            }
        }
        dp_finish();
        return;
    }

    g_cl.touched_submits++;
    std::unordered_map<VkDeviceMemory, std::vector<std::pair<size_t, size_t>>> per_mem;
    auto add_buf_range = [&](VkBuffer buf, VkDeviceSize boff, VkDeviceSize bsz, bool bounded) {
        auto bit = g_cl.buf_bindings.find(buf);
        if (bit == g_cl.buf_bindings.end()) return;
        const auto& bb = bit->second;
        auto mpit = g_cl.mapped.find(bb.mem);
        if (mpit == g_cl.mapped.end() || !mpit->second.host_ptr ||
            mpit->second.track_mode != SlabTrackMode::TOUCHED_RANGE) return;
        const auto& r = mpit->second;
        VkDeviceSize abs_lo = bb.off + boff;
        VkDeviceSize abs_hi = (bounded && bsz != VK_WHOLE_SIZE)
            ? std::min<VkDeviceSize>(bb.off + bb.size, abs_lo + bsz)
            : (bb.off + bb.size);
        if (abs_hi <= r.offset || abs_lo >= r.offset + r.size) return;
        size_t lo = (abs_lo > r.offset) ? (size_t)(abs_lo - r.offset) : 0u;
        size_t hi = (size_t)std::min<VkDeviceSize>(abs_hi - r.offset, r.size);
        if (lo < hi) per_mem[bb.mem].push_back({lo, hi});
    };
    auto add_img_range = [&](VkImage img) {
        auto iit = g_cl.img_bindings.find(img);
        if (iit == g_cl.img_bindings.end()) return;
        const auto& ib = iit->second;
        auto mpit = g_cl.mapped.find(ib.mem);
        if (mpit == g_cl.mapped.end() || !mpit->second.host_ptr ||
            mpit->second.track_mode != SlabTrackMode::TOUCHED_RANGE) return;
        const auto& r = mpit->second;
        VkDeviceSize abs_lo = ib.off, abs_hi = ib.off + ib.size;
        if (abs_hi <= r.offset || abs_lo >= r.offset + r.size) return;
        size_t lo = (abs_lo > r.offset) ? (size_t)(abs_lo - r.offset) : 0u;
        size_t hi = (size_t)std::min<VkDeviceSize>(abs_hi - r.offset, r.size);
        if (lo < hi) per_mem[ib.mem].push_back({lo, hi});
    };
    auto add_iv_range = [&](VkImageView iv) {
        auto vit = g_cl.iview_imgs.find(iv);
        if (vit != g_cl.iview_imgs.end() && vit->second) add_img_range(vit->second);
    };

    bool any_bda_pipe = false;
    bool any_missing_meta = false;
    std::unordered_set<VkDescriptorSet> scanned_static_ds;
    std::vector<uint8_t> ib_scratch;

    for (uint32_t i = 0; i < cb_cnt; ++i) {
        auto mit = g_cl.cb_meta.find(cb_keys[i]);
        if (mit == g_cl.cb_meta.end()) {
            any_missing_meta = true;
            continue;
        }
        const auto& m = mit->second;
        // 1. Exact submit-time staging copy slices (exact VkFormat byte size!)
        for (const auto& cs : m.copy_buf_slices) {
            add_buf_range(cs.buf, cs.off, cs.size, true);
        }
        for (const auto& ci : m.copy_img_slices) {
            auto fit = g_cl.img_formats.find(ci.dst);
            VkFormat fmt = (fit != g_cl.img_formats.end()) ? fit->second : VK_FORMAT_UNDEFINED;
            uint32_t rw = ci.reg.bufferRowLength ? ci.reg.bufferRowLength : ci.reg.imageExtent.width;
            uint32_t rh = ci.reg.bufferImageHeight ? ci.reg.bufferImageHeight : ci.reg.imageExtent.height;
            uint32_t layers = ci.reg.imageSubresource.layerCount;
            bool exact_ok = (fit != g_cl.img_formats.end());
            if (layers == VK_REMAINING_ARRAY_LAYERS) {
                auto iit = g_cl.img_infos.find(ci.dst);
                if (iit != g_cl.img_infos.end() && iit->second.layers > ci.reg.imageSubresource.baseArrayLayer) {
                    layers = iit->second.layers - ci.reg.imageSubresource.baseArrayLayer;
                } else {
                    exact_ok = false;
                }
            }
            if (exact_ok) {
                VkDeviceSize exact_sz = cl_vk_format_copy_bytes(fmt, rw, rh, ci.reg.imageExtent.depth, layers);
                add_buf_range(ci.src, ci.reg.bufferOffset, exact_sz, true);
            } else {
                add_buf_range(ci.src, ci.reg.bufferOffset, 0ull, false);
            }
        }
        for (VkImage im : m.img_binds) add_img_range(im);

        // 2. Exact GPU-work bound buffer / descriptor / HOST_VISIBLE image / texel-buffer slices
        if (m.has_gpu_work) {
            for (const auto& sl : m.slices) add_buf_range(sl.buf, sl.off, sl.size, sl.bounded);
            for (const auto& dv : m.draw_idx_vbs) {
                auto vbit = g_cl.buf_bindings.find(dv.vb);
                if (vbit == g_cl.buf_bindings.end()) continue;
                auto vmp = g_cl.mapped.find(vbit->second.mem);
                if (vmp == g_cl.mapped.end() || vmp->second.track_mode != SlabTrackMode::TOUCHED_RANGE) continue;
                bool bounded_ok = false;
                if (dv.ib && dv.idx_cnt > 0 && dv.idx_cnt <= 262144u && dv.vb_stride > 0 &&
                    (dv.ib_type == VK_INDEX_TYPE_UINT16 || dv.ib_type == VK_INDEX_TYPE_UINT32 || dv.ib_type == 1000265000u)) {
                    auto ibit = g_cl.buf_bindings.find(dv.ib);
                    if (ibit != g_cl.buf_bindings.end()) {
                        auto imp = g_cl.mapped.find(ibit->second.mem);
                        if (imp != g_cl.mapped.end() && imp->second.host_ptr) {
                            VkDeviceSize es = (dv.ib_type == VK_INDEX_TYPE_UINT16) ? 2ull :
                                              (dv.ib_type == 1000265000u) ? 1ull : 4ull;
                            VkDeviceSize ib_abs = ibit->second.off + dv.ib_off + (uint64_t)dv.first_idx * es;
                            VkDeviceSize ib_bytes = (uint64_t)dv.idx_cnt * es;
                            if (ib_abs >= imp->second.offset && ib_abs + ib_bytes <= imp->second.offset + imp->second.size) {
                                const uint8_t* raw_ip = imp->second.host_ptr + (ib_abs - imp->second.offset);
                                ib_scratch.resize((size_t)ib_bytes);
                                cl_snapshot_copy(ib_scratch.data(), raw_ip, (size_t)ib_bytes, imp->second.is_device_local);
                                const uint8_t* ip = ib_scratch.data();
                                uint32_t mn = 0xFFFFFFFFu, mx = 0u;
                                if (es == 1ull) {
                                    for (uint32_t k = 0; k < dv.idx_cnt; ++k) {
                                        uint32_t v = ip[k];
                                        if (v == 0xFFu) continue;
                                        if (v < mn) mn = v;
                                        if (v > mx) mx = v;
                                    }
                                } else if (es == 2ull) {
                                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ip);
                                    for (uint32_t k = 0; k < dv.idx_cnt; ++k) {
                                        uint32_t v = p16[k];
                                        if (v == 0xFFFFu) continue;
                                        if (v < mn) mn = v;
                                        if (v > mx) mx = v;
                                    }
                                } else {
                                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ip);
                                    for (uint32_t k = 0; k < dv.idx_cnt; ++k) {
                                        uint32_t v = p32[k];
                                        if (v == 0xFFFFFFFFu) continue;
                                        if (v < mn) mn = v;
                                        if (v > mx) mx = v;
                                    }
                                }
                                if (mn <= mx) {
                                    int64_t v0 = std::max<int64_t>(0, (int64_t)mn + (int64_t)dv.vtx_off);
                                    int64_t v1 = std::max<int64_t>(v0 + 1, (int64_t)mx + (int64_t)dv.vtx_off + 1);
                                    add_buf_range(dv.vb, dv.vb_off + (VkDeviceSize)v0 * dv.vb_stride,
                                                  (VkDeviceSize)(v1 - v0) * dv.vb_stride, true);
                                    bounded_ok = true;
                                }
                            }
                        }
                    }
                }
                if (!bounded_ok) add_buf_range(dv.vb, dv.vb_off, 0ull, false);
            }
            for (VkImageView iv : m.iv_binds) add_iv_range(iv);
            for (VkBufferView bv : m.bv_binds) {
                auto bvit = g_cl.bview_slices.find(bv);
                if (bvit != g_cl.bview_slices.end() && bvit->second.buf)
                    add_buf_range(bvit->second.buf, bvit->second.off, bvit->second.range, bvit->second.range != VK_WHOLE_SIZE);
            }
            for (const auto& db : m.ds_binds) {
                size_t dyn_base = 0;
                const bool has_dyn = !db.dyn_offs.empty();
                bool dyn_corrupt = false;
                for (VkDescriptorSet ds : db.sets) {
                    if (!ds) continue;
                    std::shared_ptr<const CallLogState::DslDynLayout> dlay;
                    if (has_dyn) {
                        auto lit = g_cl.ds_dyn_layouts.find(ds);
                        if (lit != g_cl.ds_dyn_layouts.end()) dlay = lit->second;
                    }
                    const bool ds_has_dyn = has_dyn && (dyn_corrupt || !dlay || dlay->total_dyn > 0u);
                    if (!ds_has_dyn && !scanned_static_ds.insert(ds).second) continue;
                    auto dit = g_cl.ds_bufs.find(ds);
                    if (dit != g_cl.ds_bufs.end()) {
                        if (has_dyn && !dyn_corrupt && dlay && dyn_base + dlay->total_dyn <= db.dyn_offs.size()) {
                            for (const auto& kv : dit->second) {
                                const auto& e = kv.second;
                                if (!e.buf) continue;
                                VkDeviceSize off = e.off;
                                bool bounded = (e.range != VK_WHOLE_SIZE);
                                if (e.is_dyn) {
                                    const uint32_t b = (uint32_t)(kv.first >> 32);
                                    const uint32_t elem = (uint32_t)(kv.first & 0xFFFFFFFFu);
                                    bool matched = false;
                                    for (const auto& dbind : dlay->bindings) {
                                        if (dbind.binding == b && elem < dbind.count) {
                                            off += db.dyn_offs[dyn_base + dbind.dyn_base + elem];
                                            matched = true;
                                            break;
                                        }
                                    }
                                    if (!matched) {
                                        off = 0ull;
                                        bounded = false;
                                    }
                                }
                                add_buf_range(e.buf, off, e.range, bounded);
                            }
                        } else if (has_dyn) {
                            // Fail-closed: missing DSL layout or dynamic offset count mismatch -> scan whole dynamic buffers.
                            for (const auto& kv : dit->second) {
                                const auto& e = kv.second;
                                if (!e.buf) continue;
                                if (e.is_dyn) add_buf_range(e.buf, 0ull, 0ull, false);
                                else add_buf_range(e.buf, e.off, e.range, e.range != VK_WHOLE_SIZE);
                            }
                        } else {
                            for (const auto& kv : dit->second) {
                                const auto& e = kv.second;
                                if (e.buf) add_buf_range(e.buf, e.off, e.range, e.range != VK_WHOLE_SIZE);
                            }
                        }
                    }
                    if (has_dyn) {
                        if (dlay) dyn_base += dlay->total_dyn;
                        else dyn_corrupt = true;
                    }
                    if (!g_cl.ds_imgs.empty()) {
                        auto iit = g_cl.ds_imgs.find(ds);
                        if (iit != g_cl.ds_imgs.end()) {
                            for (const auto& kv : iit->second) add_iv_range(kv.second);
                        }
                    }
                }
            }
            if (m.uses_bda_pipe) any_bda_pipe = true;
        }
    }

    if (any_missing_meta) {
        // Fail-closed: if any submitted CB was not found in cb_meta, scan all TOUCHED_RANGE slabs.
        for (auto& kv : g_cl.mapped) {
            if (kv.second.track_mode == SlabTrackMode::TOUCHED_RANGE && kv.second.host_ptr && kv.second.size > 0) {
                per_mem[kv.first].push_back({0u, (size_t)kv.second.size});
            }
        }
    } else if (any_bda_pipe) {
        activate_real_bda_locked();
        for (const auto& kv : g_cl.mem_bda_ranges) {
            auto mpit = g_cl.mapped.find(kv.first);
            if (mpit == g_cl.mapped.end() || !mpit->second.host_ptr ||
                mpit->second.track_mode != SlabTrackMode::TOUCHED_RANGE) continue;
            const auto& r = mpit->second;
            for (const auto& rg : kv.second) {
                if (rg.second <= r.offset || rg.first >= r.offset + r.size) continue;
                size_t lo = (rg.first > r.offset) ? (size_t)(rg.first - r.offset) : 0u;
                size_t hi = (size_t)std::min<VkDeviceSize>(rg.second - r.offset, r.size);
                if (lo < hi) per_mem[kv.first].push_back({lo, hi});
            }
        }
    }

    for (auto& kv : per_mem) {
        auto mpit = g_cl.mapped.find(kv.first);
        if (mpit == g_cl.mapped.end()) continue;
        auto& rgs = kv.second;
        std::sort(rgs.begin(), rgs.end());
        std::vector<std::pair<size_t, size_t>> merged;
        merged.reserve(rgs.size());
        for (const auto& rg : rgs) {
            if (merged.empty() || rg.first > merged.back().second) merged.push_back(rg);
            else if (rg.second > merged.back().second) merged.back().second = rg.second;
        }
        for (const auto& rg : merged) g_cl.touched_scan_bytes += (rg.second - rg.first);
        scan_mapped_ranges_locked(kv.first, mpit->second, merged, sink);
    }
    dp_finish();
}

static void disarm_vclock_on_fail_closed() {
    using PfnVclockSetArmed = void(*)(int);
    if (auto fn = reinterpret_cast<PfnVclockSetArmed>(dlsym(RTLD_DEFAULT, "smrast_vclock_set_armed"))) {
        fn(0);
    }
    if (const char* af = getenv("SMRAST_VCLOCK_ARM_FILE"); af && *af) {
        (void)unlink(af);
    }
}

static void harvest_dirty_locked(void* const* cb_keys = nullptr, uint32_t cb_cnt = 0) {
    if (!g_cl.recording) {
        if (g_cl.post_stop_idle || g_cl.snapshot_mode) {
            flush_shadow_writebacks_idle_locked();
            return;
        }
        if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
            harvest_all_hw_dirty_locked(g_cl.init_stream);
            harvest_touched_range_locked(cb_keys, cb_cnt, g_cl.init_stream);
            mirror_gpu_buf_writes_locked(cb_keys, cb_cnt, g_cl.init_stream);
            g_cl.init_dirty = true;
            maybe_auto_flush_init_locked(false);
        } else if (g_cl.shadowed_slab_count.load(std::memory_order_acquire) > 0u) {
            flush_shadow_writebacks_idle_locked();
        }
        return;
    }
    uint64_t st0 = cl_now_us();
    bool any_memcmp_slab = false;
    if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
        harvest_all_hw_dirty_locked(g_cl.cur_stream);
        harvest_touched_range_locked(cb_keys, cb_cnt, g_cl.cur_stream);
        for (const auto& kv : g_cl.mapped) {
            if (kv.second.track_mode == SlabTrackMode::MEMCMP) { any_memcmp_slab = true; break; }
        }
    } else {
        any_memcmp_slab = true;
    }
    if (any_memcmp_slab) {
        for (auto& kv : g_cl.mapped) {
            if (kv.second.track_mode == SlabTrackMode::MEMCMP) {
                struct timespec ts0{}, ts1{};
                if (__builtin_expect(g_cl.profile_dirty, 0)) clock_gettime(CLOCK_MONOTONIC, &ts0);
                std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)kv.second.size}};
                scan_mapped_ranges_locked(kv.first, kv.second, full, g_cl.cur_stream);
                if (__builtin_expect(g_cl.profile_dirty, 0)) {
                    clock_gettime(CLOCK_MONOTONIC, &ts1);
                    g_cl.dp_memcmp_ns += (uint64_t)(ts1.tv_sec - ts0.tv_sec)*1000000000ull + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
                    g_cl.dp_memcmp_bytes += (uint64_t)kv.second.size;
                }
            }
        }
    }
    mirror_gpu_buf_writes_locked(cb_keys, cb_cnt, g_cl.cur_stream);
    g_cl.frame_scan_us += (cl_now_us() - st0);
}

static void emit_cbs_locked(void* const* cb_keys, uint32_t count) {
    flush_ds_pending_locked();
    if (!cb_keys || count == 0) return;
    if (!g_cl.recording) {
        if (g_cl.post_stop_idle || g_cl.snapshot_mode) return;
        if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
            g_cl.init_dirty = true;
            for (uint32_t i = 0; i < count; ++i) {
                auto it = g_cl.cb_blobs.find(cb_keys[i]);
                if (it == g_cl.cb_blobs.end() || it->second.empty()) continue;
                const auto& blob = it->second;
                Hash128 h = store_pool_blob_locked(blob.data(), blob.size(), "cb");
                append_u8(g_cl.init_stream, SMCL_OP_SUBMIT_CB_POOL);
                append_u64(g_cl.init_stream, h.h0);
                append_u64(g_cl.init_stream, h.h1);
                append_u32(g_cl.init_stream, (uint32_t)blob.size());
            }
        }
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        auto mit = g_cl.cb_meta.find(cb_keys[i]);
        if (mit != g_cl.cb_meta.end()) {
            g_cl.frame_draws += mit->second.draw_cnt;
            g_cl.frame_dispatches += mit->second.dispatch_cnt;
        }
        auto it = g_cl.cb_blobs.find(cb_keys[i]);
        if (it == g_cl.cb_blobs.end() || it->second.empty()) continue;
        const auto& blob = it->second;
        Hash128 h = store_pool_blob_locked(blob.data(), blob.size(), "cb");
        append_u8(g_cl.cur_stream, SMCL_OP_SUBMIT_CB_POOL);
        append_u64(g_cl.cur_stream, h.h0);
        append_u64(g_cl.cur_stream, h.h1);
        append_u32(g_cl.cur_stream, (uint32_t)blob.size());
    }
}

bool sm_calllog_snapshot_cb_ref(void* cb_key, SmClCbRef& out_ref) {
    if (!g_sm_calllog_enabled || !cb_key) return false;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto it = g_cl.cb_blobs.find(cb_key);
    if (it == g_cl.cb_blobs.end() || it->second.empty()) return false;
    const auto& blob = it->second;
    auto mit = g_cl.cb_meta.find(cb_key);
    Hash128 h = (mit != g_cl.cb_meta.end() && mit->second.has_pre_hash)
        ? store_pool_blob_prehashed(blob.data(), blob.size(), "cb", mit->second.pre_hash)
        : store_pool_blob_locked(blob.data(), blob.size(), "cb");
    out_ref.h0 = h.h0;
    out_ref.h1 = h.h1;
    out_ref.raw_len = (uint32_t)blob.size();
    out_ref.draws = 0;
    out_ref.dispatches = 0;
    if (mit != g_cl.cb_meta.end()) {
        out_ref.draws = mit->second.draw_cnt;
        out_ref.dispatches = mit->second.dispatch_cnt;
    }
    return true;
}

void sm_calllog_emit_cb_refs(const SmClCbRef* refs, uint32_t count) {
    if (!g_sm_calllog_enabled || !refs || count == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    flush_ds_pending_locked();
    if (!g_cl.recording) {
        if (g_cl.post_stop_idle || g_cl.snapshot_mode) return;
        if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
            g_cl.init_dirty = true;
            for (uint32_t i = 0; i < count; ++i) {
                append_u8(g_cl.init_stream, SMCL_OP_SUBMIT_CB_POOL);
                append_u64(g_cl.init_stream, refs[i].h0);
                append_u64(g_cl.init_stream, refs[i].h1);
                append_u32(g_cl.init_stream, refs[i].raw_len);
            }
        }
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        g_cl.frame_draws += refs[i].draws;
        g_cl.frame_dispatches += refs[i].dispatches;
        append_u8(g_cl.cur_stream, SMCL_OP_SUBMIT_CB_POOL);
        append_u64(g_cl.cur_stream, refs[i].h0);
        append_u64(g_cl.cur_stream, refs[i].h1);
        append_u32(g_cl.cur_stream, refs[i].raw_len);
    }
}

void sm_calllog_on_create_semaphore(VkSemaphore sem, uint8_t sem_type, uint64_t initial_val) {
    if (!g_sm_calllog_enabled || !sem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_CREATE_SEMAPHORE);
    append_u64(dst, (uint64_t)(uintptr_t)sem);
    append_u8(dst, sem_type);
    append_u64(dst, initial_val);
    mid_snap_notify_create_locked(MID_SNAP_SEMAPHORE, (uint64_t)(uintptr_t)sem, dst, snap_op_off);
}

void sm_calllog_on_host_signal_sem(VkSemaphore sem, uint64_t value) {
    if (!g_sm_calllog_enabled || !sem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.snapshot_mode && !g_cl.recording) return;
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_HOST_SIGNAL_SEM);
    append_u64(dst, (uint64_t)(uintptr_t)sem);
    append_u64(dst, value);
}

static std::atomic<uint64_t> g_next_submit_id{1ull};

void sm_calllog_on_register_queue(uint64_t queue_id, uint32_t family, uint32_t index,
                                  uint32_t create_flags, uint32_t qfam_flags, uint8_t compat_slot) {
    if (!g_sm_calllog_enabled || queue_id == 0ull) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = g_cl.snapshot_mode ? obj_sink_locked() : g_cl.init_stream;
    if (!g_cl.snapshot_mode) g_cl.init_dirty = true;
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_REGISTER_QUEUE);
    append_u64(dst, queue_id);
    append_u32(dst, family);
    append_u32(dst, index);
    append_u32(dst, create_flags);
    append_u32(dst, qfam_flags);
    append_u8(dst, compat_slot);
    mid_snap_notify_create_locked(MID_SNAP_QUEUE, queue_id, dst, snap_op_off);
}

uint64_t sm_calllog_emit_submit_mq_v2(uint64_t queue_id, uint8_t compat_slot, uint8_t flags,
                                      const SmClSemOpV2* waits, uint32_t wait_cnt,
                                      const SmClCbRef* cbs, uint32_t cb_cnt,
                                      const SmClSemOpV2* sigs, uint32_t sig_cnt) {
    if (!g_sm_calllog_enabled) return 0ull;
    if (wait_cnt == 0 && cb_cnt == 0 && sig_cnt == 0) return 0ull;
    const uint64_t submit_id = g_next_submit_id.fetch_add(1ull, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = nullptr;
    if (!g_cl.recording) {
        if (g_cl.post_stop_idle || g_cl.snapshot_mode || g_cl.dirty_mode == DirtyMode::MEMCMP) return 0ull;
        g_cl.init_dirty = true;
        dst_p = &g_cl.init_stream;
    } else {
        dst_p = &g_cl.cur_stream;
        for (uint32_t i = 0; i < cb_cnt; ++i) {
            g_cl.frame_draws += cbs[i].draws;
            g_cl.frame_dispatches += cbs[i].dispatches;
        }
    }
    auto& dst = *dst_p;
    flush_ds_pending_locked();
    append_u8(dst, SMCL_OP_SUBMIT_MQ_V2);
    append_u64(dst, submit_id);
    append_u64(dst, queue_id);
    append_u8(dst, compat_slot);
    append_u8(dst, flags);
    append_u32(dst, wait_cnt);
    for (uint32_t i = 0; i < wait_cnt; ++i) {
        append_u64(dst, waits[i].sem_id);
        append_u64(dst, waits[i].value);
        append_u64(dst, waits[i].stage_mask);
        append_u8(dst, waits[i].is_timeline);
    }
    append_u32(dst, cb_cnt);
    for (uint32_t i = 0; i < cb_cnt; ++i) {
        append_u64(dst, cbs[i].h0);
        append_u64(dst, cbs[i].h1);
        append_u32(dst, cbs[i].raw_len);
    }
    append_u32(dst, sig_cnt);
    for (uint32_t i = 0; i < sig_cnt; ++i) {
        append_u64(dst, sigs[i].sem_id);
        append_u64(dst, sigs[i].value);
        append_u64(dst, sigs[i].stage_mask);
        append_u8(dst, sigs[i].is_timeline);
    }
    return submit_id;
}

void sm_calllog_emit_submit_commit(uint64_t submit_id, int32_t vk_result) {
    if (!g_sm_calllog_enabled || submit_id == 0ull) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.post_stop_idle || g_cl.snapshot_mode || g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_SUBMIT_COMMIT);
    append_u64(dst, submit_id);
    append_u32(dst, static_cast<uint32_t>(vk_result));
    if (vk_result != VK_SUCCESS) {
        g_cl.capture_errors.fetch_add(1u, std::memory_order_relaxed);
    }
}

void sm_calllog_on_host_wait_sync(uint8_t wait_kind, uint64_t obj_id, uint64_t value_or_count, int32_t vk_result) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.post_stop_idle || g_cl.snapshot_mode || g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_HOST_WAIT_SYNC);
    append_u8(dst, wait_kind);
    append_u64(dst, obj_id);
    append_u64(dst, value_or_count);
    append_u32(dst, static_cast<uint32_t>(vk_result));
}

void sm_calllog_on_acquire_sync(uint64_t swapchain_id, uint32_t img_idx, uint64_t sem_id, uint64_t fence_id, int32_t vk_result) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.post_stop_idle || g_cl.snapshot_mode || g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_ACQUIRE_SYNC);
    append_u64(dst, swapchain_id);
    append_u32(dst, img_idx);
    append_u64(dst, sem_id);
    append_u64(dst, fence_id);
    append_u32(dst, static_cast<uint32_t>(vk_result));
}

void sm_calllog_on_present_sync(uint64_t queue_id, uint64_t swapchain_id, uint32_t img_idx,
                                const uint64_t* wait_sems, uint32_t wait_cnt, int32_t vk_result) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.post_stop_idle || g_cl.snapshot_mode || g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_PRESENT_SYNC);
    append_u64(dst, queue_id);
    append_u64(dst, swapchain_id);
    append_u32(dst, img_idx);
    append_u32(dst, static_cast<uint32_t>(vk_result));
    const uint32_t n = wait_sems ? wait_cnt : 0u;
    append_u32(dst, n);
    for (uint32_t i = 0; i < n; ++i) append_u64(dst, wait_sems[i]);
}

void sm_calllog_emit_submit_mq(uint8_t queue_slot,
                               const SmClSemOp* waits, uint32_t wait_cnt,
                               const SmClCbRef* cbs, uint32_t cb_cnt,
                               const SmClSemOp* sigs, uint32_t sig_cnt) {
    if (!g_sm_calllog_enabled) return;
    if (wait_cnt == 0 && cb_cnt == 0 && sig_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = nullptr;
    if (!g_cl.recording) {
        if (g_cl.post_stop_idle || g_cl.snapshot_mode || g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
        dst_p = &g_cl.init_stream;
    } else {
        dst_p = &g_cl.cur_stream;
        for (uint32_t i = 0; i < cb_cnt; ++i) {
            g_cl.frame_draws += cbs[i].draws;
            g_cl.frame_dispatches += cbs[i].dispatches;
        }
    }
    auto& dst = *dst_p;
    flush_ds_pending_locked();
    append_u8(dst, SMCL_OP_SUBMIT_MQ);
    append_u8(dst, queue_slot);
    append_u32(dst, wait_cnt);
    for (uint32_t i = 0; i < wait_cnt; ++i) {
        append_u64(dst, waits[i].sem_id);
        append_u64(dst, waits[i].value);
        append_u64(dst, waits[i].stage_mask);
    }
    append_u32(dst, cb_cnt);
    for (uint32_t i = 0; i < cb_cnt; ++i) {
        append_u64(dst, cbs[i].h0);
        append_u64(dst, cbs[i].h1);
        append_u32(dst, cbs[i].raw_len);
    }
    append_u32(dst, sig_cnt);
    for (uint32_t i = 0; i < sig_cnt; ++i) {
        append_u64(dst, sigs[i].sem_id);
        append_u64(dst, sigs[i].value);
        append_u64(dst, sigs[i].stage_mask);
    }
}

void sm_calllog_emit_bind_sparse_mq(uint8_t queue_slot,
                                    const SmClSemOp* waits, uint32_t wait_cnt,
                                    const SmClSemOp* sigs, uint32_t sig_cnt,
                                    uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
    if (!g_sm_calllog_enabled || !infos || bind_info_cnt == 0u) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.snapshot_mode && g_cl.mid_snap_hook.on_sparse_bind) {
        g_cl.mid_snap_hook.on_sparse_bind(bind_info_cnt, infos);
    }
    if (g_cl.snapshot_mode && !g_cl.recording) return;
    std::vector<uint8_t> sp_pkt;
    if (!serialize_bind_sparse_locked(sp_pkt, bind_info_cnt, infos) || sp_pkt.size() <= 1) return;
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_BIND_SPARSE_MQ);
    append_u8(dst, queue_slot);
    append_u32(dst, wait_cnt);
    for (uint32_t i = 0; i < wait_cnt; ++i) {
        append_u64(dst, waits[i].sem_id);
        append_u64(dst, waits[i].value);
    }
    append_u32(dst, sig_cnt);
    for (uint32_t i = 0; i < sig_cnt; ++i) {
        append_u64(dst, sigs[i].sem_id);
        append_u64(dst, sigs[i].value);
    }
    // Embed exact payload after the leading SMCL_OP_QUEUE_BIND_SPARSE opcode byte
    append_bytes(dst, sp_pkt.data() + 1, sp_pkt.size() - 1);
}

void sm_calllog_harvest_dirty(void* const* cb_keys, uint32_t cb_cnt) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    harvest_dirty_locked(cb_keys, cb_cnt);
}

bool sm_calllog_has_shadowed_slabs() {
    return g_cl.shadowed_slab_count.load(std::memory_order_acquire) > 0u;
}

void sm_calllog_flush_shadow_writebacks_idle() {
    if (!g_sm_calllog_enabled || g_cl.shadowed_slab_count.load(std::memory_order_acquire) == 0u) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) {
        flush_shadow_writebacks_idle_locked();
    }
}

void sm_calllog_on_flush_mapped_memory_ranges(uint32_t range_cnt, const VkMappedMemoryRange* ranges) {
    if (!g_sm_calllog_enabled || !ranges || range_cnt == 0u ||
        g_cl.shadowed_slab_count.load(std::memory_order_acquire) == 0u) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    flush_shadow_writebacks_for_ranges_locked(range_cnt, ranges);
}

void sm_calllog_on_submit(void* const* cb_keys, uint32_t count) {
    if (!g_sm_calllog_enabled || !cb_keys || count == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    harvest_dirty_locked(cb_keys, count);
    emit_cbs_locked(cb_keys, count);
}

static void mkdir_p_clip(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) {
            (void)mkdir(cur.c_str(), 0755);
        }
    }
    (void)mkdir(path.c_str(), 0755);
}

// Snapshot shadow_sync, mapped_lookup, and spv_flush are wired inside hook_take_snapshot()

static void stop_snapshot_clip_locked(uint64_t frame_id) {
    flush_ds_pending_locked();
    g_cl.recording = false;
    smrast::capture::skip_render().on_recording_stop(frame_id);
    drain_writer();
    {
        std::lock_guard<std::mutex> ilk(g_cl.index_mtx);
        if (g_cl.index_f) {
            fflush(g_cl.index_f);
            fclose(g_cl.index_f);
            g_cl.index_f = nullptr;
        }
    }
    // Race-free cleanup after encoder/writer drain: 0 idle RAM, 0 idle SIGSEGV faults
    g_cl.cur_stream.clear();
    g_cl.cur_cuts.clear();
    g_cl.cur_arena.clear();
    g_cl.cur_rp_blocks.clear();
    g_cl.prev_frame_rp_hashes.clear();
    g_cl.snap_scratch_stream.clear();
    {
        std::lock_guard<std::mutex> dlk(g_cl.ds_pending_mtx);
        g_cl.ds_pending_buf.clear();
    }
    g_cl.ds_tracker = SmDescStateTracker{};
    g_cl.shadows.clear();
    ww_set_idle_disarmed_locked(true, /*zero_overflow=*/false);
    g_cl.post_stop_idle = false;
    fprintf(stderr, "[SmCallLog] Mid-session clip STOPPED at frame %llu (dir=%s frames=%llu, WRITEWATCH disarmed -> 0 faults)\n",
            (unsigned long long)frame_id, g_cl.dir.c_str(), (unsigned long long)g_cl.present_frames);
}

static bool start_snapshot_clip_locked(uint64_t frame_id, const std::string& requested_dir) {
    if (g_cl.recording) {
        stop_snapshot_clip_locked(frame_id);
    } else {
        drain_writer();
    }
    std::string clip_dir = requested_dir;
    const uint32_t seq = ++g_cl.clip_seq;
    if (clip_dir.empty()) {
        char cbuf[512];
        snprintf(cbuf, sizeof(cbuf), "%s/clip_%04u", g_cl.base_dir.c_str(), seq);
        clip_dir = cbuf;
    }
    mkdir_p_clip(clip_dir);
    mkdir_p_clip(g_cl.pool_dir);

    // Ensure <clip_dir>/pool resolves to shared g_cl.pool_dir (so smrast_replay <clip_dir> finds all .spv/.cb/.mem blobs)
    const std::string clip_pool = clip_dir + "/pool";
    if (clip_pool != g_cl.pool_dir && access(clip_pool.c_str(), F_OK) != 0) {
        std::string link_target = g_cl.pool_dir;
        const std::string expected_parent = g_cl.base_dir + "/";
        if (g_cl.pool_dir == g_cl.base_dir + "/pool" &&
            clip_dir.rfind(expected_parent, 0) == 0 &&
            clip_dir.find('/', expected_parent.size()) == std::string::npos) {
            link_target = "../pool";
        }
        if (symlink(link_target.c_str(), clip_pool.c_str()) != 0) {
            fprintf(stderr, "[SmCallLog] WARN: symlink(%s -> %s) failed: %s\n",
                    clip_pool.c_str(), link_target.c_str(), strerror(errno));
        }
    }

    // Idle-cached .spv shader blobs are flushed into g_cl.pool_dir by on_take_snapshot()

    // Write cached app_info.json into clip_dir
    if (!g_cl.app_info_json.empty()) {
        std::string ai_path = clip_dir + "/app_info.json";
        FILE* af = fopen(ai_path.c_str(), "w");
        if (af) {
            fwrite(g_cl.app_info_json.data(), 1, g_cl.app_info_json.size(), af);
            fclose(af);
        }
    }

    // Rotate active clip output directory & reset per-clip stream/shadow/DS state
    g_cl.dir = clip_dir;
    if (!g_cl.live_dir.empty()) {
        g_cl.live_dir = g_cl.dir + "/live_frames";
        mkdir(g_cl.live_dir.c_str(), 0755);
    }
    g_cl.present_frames = 0ull;
    g_cl.init_chunk_seq = 0u;
    g_cl.init_dirty = false;
    g_cl.init_stream.clear();
    g_cl.init_cuts.clear();
    g_cl.init_arena.clear();
    g_cl.cur_stream.clear();
    g_cl.cur_cuts.clear();
    g_cl.cur_arena.clear();
    g_cl.cur_rp_blocks.clear();
    g_cl.prev_frame_rp_hashes.clear();
    g_cl.snap_scratch_stream.clear();
    g_cl.frame_draws = 0u;
    g_cl.frame_dispatches = 0u;
    g_cl.frame_rp_repeats = 0u;
    g_cl.frame_scan_us = 0ull;
    g_cl.ds_tracker = SmDescStateTracker{};
    g_cl.shadows.clear();
    {
        std::lock_guard<std::mutex> dlk(g_cl.ds_pending_mtx);
        g_cl.ds_pending_buf.clear();
    }

    const std::string snap_path = clip_dir + "/snapshot.smsn";
    if (!g_cl.mid_snap_hook.on_take_snapshot) {
        fprintf(stderr, "[SmCallLog] ERROR: SMRAST_CALLLOG_SNAPSHOT_MODE=1 requires mid_snap_hook.on_take_snapshot (fail-closed)\n");
        g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
        g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
        disarm_vclock_on_fail_closed();
        return false;
    }
    // Flush any live DDR5 shadow (UFFD_WP / ww_shadow) writes into real_ptr BEFORE taking snapshot.smsn
    // AND re-arm WP/PROT_READ cleanly so any writes occurring during/after snapshot are caught in f000001!
    flush_shadow_writebacks_idle_locked();
    std::string snap_err;
    bool ok = false;
    {
        struct VclockSnapshotPauseGuard {
            using PfnSetPaused = void(*)(int);
            PfnSetPaused fn = nullptr;
            VclockSnapshotPauseGuard() {
                fn = reinterpret_cast<PfnSetPaused>(dlsym(RTLD_DEFAULT, "smrast_vclock_set_snapshot_paused"));
                if (fn) fn(1);
            }
            ~VclockSnapshotPauseGuard() {
                if (fn) fn(0);
            }
            VclockSnapshotPauseGuard(const VclockSnapshotPauseGuard&) = delete;
            VclockSnapshotPauseGuard& operator=(const VclockSnapshotPauseGuard&) = delete;
        } vclock_snap_guard;
        smrast::capture::SkipRenderController::SnapshotGuard snap_guard(smrast::capture::skip_render());
        ok = g_cl.mid_snap_hook.on_take_snapshot(snap_path, &snap_err);
    }
    if (!ok) {
        fprintf(stderr, "[SmCallLog] ERROR: Mid-session snapshot export FAILED (%s): %s — fail-closed, staying disarmed\n",
                snap_path.c_str(), snap_err.c_str());
        g_cl.shadows.clear();
        g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
        g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
        disarm_vclock_on_fail_closed();
        return false;
    }

    // Open fresh <clip_dir>/index.jsonl
    {
        std::lock_guard<std::mutex> ilk(g_cl.index_mtx);
        if (g_cl.index_f) {
            fflush(g_cl.index_f);
            fclose(g_cl.index_f);
            g_cl.index_f = nullptr;
        }
        std::string idx_path = clip_dir + "/index.jsonl";
        g_cl.index_f = fopen(idx_path.c_str(), "w");
        if (!g_cl.index_f) {
            fprintf(stderr, "[SmCallLog] ERROR: failed to open %s: %s\n", idx_path.c_str(), strerror(errno));
            g_cl.shadows.clear();
            g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
            g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
            disarm_vclock_on_fail_closed();
            return false;
        }
    }

    // Arm WRITEWATCH with zero_overflow=true & mark UFFD_WP initial baseline done so ONLY pages
    // dirtied AFTER snapshot.smsn are recorded in f000001+!
    g_cl.post_stop_idle = false;
    ww_set_idle_disarmed_locked(false, /*zero_overflow=*/true);
    for (auto& kv : g_cl.mapped) {
        if (kv.second.track_mode == SlabTrackMode::UFFD_WP) {
            kv.second.uffd_initial_done = true;
            kv.second.uffd_cold_streak = 0u;
        }
    }
    g_cl.recording = true;
    g_cl.snapshot_auto_pending = false;
    smrast::capture::skip_render().on_recording_start();
    fprintf(stderr, "[SmCallLog] Mid-session clip #%u STARTED at frame %llu -> %s (snapshot=%s, WRITEWATCH armed zero_overflow=1)\n",
            seq, (unsigned long long)frame_id, clip_dir.c_str(), snap_path.c_str());
    return true;
}

static std::string parse_start_clip_dir(const char* buf) {
    // Supports "start", "start <clip_dir>", "start:<clip_dir>"
    const char* p = buf + 5;
    if (*p == ':') ++p;
    while (*p == ' ' || *p == '\t') ++p;
    std::string out(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ' || out.back() == '\t')) {
        out.pop_back();
    }
    return out;
}

void sm_calllog_on_present(uint64_t frame_id, VkImage present_img, uint32_t w, uint32_t h, VkFormat fmt,
                           uint64_t vclock_ns, uint64_t audio_sample_start, uint32_t audio_sample_count) {
    if (!g_sm_calllog_enabled) return;
    std::unique_lock<std::mutex> lk(g_cl.mtx);

    // Handle auto-start in snapshot mode (when SMRAST_CALLLOG_RECORDING=1 was set at launch)
    if (g_cl.snapshot_mode && g_cl.snapshot_auto_pending && !g_cl.recording) {
        g_cl.snapshot_auto_pending = false;
        (void)start_snapshot_clip_locked(frame_id, "");
        return; // Snapshot captured end-of-frame N; clip f000001 starts cleanly on frame N+1!
    }

    // Always poll calllog.req in base_dir (original SMRAST_CALLLOG_DIR) so clip rotation never breaks control!
    const std::string& ctrl_dir = g_cl.base_dir.empty() ? g_cl.dir : g_cl.base_dir;
    std::string req = ctrl_dir + "/calllog.req";
    if (access(req.c_str(), F_OK) == 0) {
        FILE* rf = fopen(req.c_str(), "r");
        char buf[512]{};
        if (rf) { if (fgets(buf, sizeof(buf), rf)) {} fclose(rf); }
        // Leave "snap*" requests intact for sm_calllog_should_dump_live_frame() on the next Present!
        if (strncmp(buf, "snap", 4) != 0) {
            unlink(req.c_str());
            if (strncmp(buf, "start", 5) == 0 && (buf[5] == '\0' || buf[5] == '\n' || buf[5] == '\r' || buf[5] == ' ' || buf[5] == '\t' || buf[5] == ':')) {
                if (g_cl.snapshot_mode) {
                    const std::string req_clip_dir = parse_start_clip_dir(buf);
                    (void)start_snapshot_clip_locked(frame_id, req_clip_dir);
                    // Snapshot captured end-of-frame N; clip f000001 records everything starting from frame N+1!
                    return;
                }
                flush_ds_pending_locked();
                if (g_cl.post_stop_idle) {
                    g_cl.post_stop_idle = false;
                    if (g_cl.ww_idle_disarmed) ww_set_idle_disarmed_locked(false);
                } else if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
                    harvest_all_hw_dirty_locked(g_cl.init_stream);
                    harvest_touched_range_locked(nullptr, 0u, g_cl.init_stream);
                    g_cl.init_dirty = true;
                    enqueue_init_flush_locked();
                }
                g_cl.recording = true;
                smrast::capture::skip_render().on_recording_start();
                g_cl.cur_stream.clear(); g_cl.cur_cuts.clear(); g_cl.cur_arena.clear(); g_cl.cur_rp_blocks.clear(); g_cl.prev_frame_rp_hashes.clear();
                fprintf(stderr, "[SmCallLog] Recording STARTED at frame %llu (init_chunks=%u)\n",
                        (unsigned long long)frame_id, g_cl.init_chunk_seq);
            } else if (strncmp(buf, "stop", 4) == 0) {
                if (g_cl.snapshot_mode) {
                    if (g_cl.recording) {
                        stop_snapshot_clip_locked(frame_id);
                    }
                    return;
                }
                flush_ds_pending_locked();
                g_cl.recording = false;
                smrast::capture::skip_render().on_recording_stop(frame_id);
                if (g_cl.present_frames == 0ull) enqueue_init_flush_locked();
                drain_writer();
                if (g_cl.index_f) fflush(g_cl.index_f);
                if (g_cl.present_frames > 0ull) {
                    g_cl.post_stop_idle = true;
                    ww_set_idle_disarmed_locked(true);
                }
                fprintf(stderr, "[SmCallLog] Recording STOPPED at frame %llu (async queue drained, post_stop_idle=%d)\n",
                        (unsigned long long)frame_id, (int)g_cl.post_stop_idle);
            }
        }
    }
    if (!g_cl.recording) {
        if (g_cl.snapshot_mode) {
            if (!g_cl.snap_scratch_stream.empty()) g_cl.snap_scratch_stream.clear();
            return;
        }
        if (g_cl.post_stop_idle) {
            flush_ds_pending_locked();
            if (!g_cl.init_stream.empty()) g_cl.init_stream.clear();
            if (!g_cl.init_cuts.empty()) g_cl.init_cuts.clear();
            if (g_cl.init_arena.size > 0u) g_cl.init_arena.clear();
            g_cl.init_dirty = false;
            return;
        }
        maybe_auto_flush_init_locked(true);
        return;
    }
    uint64_t pt0 = cl_now_us();
    uint64_t scan_us = g_cl.frame_scan_us;
    if (__builtin_expect(g_cl.profile_dirty, 0)) {
        g_cl.dp_frames++;
        if ((g_cl.dp_frames % 120u) == 0u) {
            uint32_t nu=0, nw=0, nt=0, nm=0, nrb=0; double u_mb=0, w_mb=0, t_mb=0, m_mb=0, rb_mb=0;
            uint64_t cur_ww_f = 0, cur_ww_hot = 0;
            std::unordered_map<uint64_t, std::pair<uint32_t, double>> usage_hist;
            for (const auto& kv : g_cl.mapped) {
                double mb = (double)kv.second.size / 1048576.0;
                uint32_t u = 0;
                auto uit = g_cl.mem_usage.find(kv.first);
                if (uit != g_cl.mem_usage.end()) u = uit->second;
                uint64_t hk = ((uint64_t)kv.second.track_mode << 40) | ((uint64_t)kv.second.is_cached << 32) | (uint64_t)u;
                usage_hist[hk].first++;
                usage_hist[hk].second += mb;
                if (kv.second.track_mode == SlabTrackMode::UFFD_WP) { nu++; u_mb += mb; }
                else if (kv.second.track_mode == SlabTrackMode::WRITEWATCH) {
                    nw++; w_mb += mb;
                    cur_ww_hot += kv.second.ww_hot_pages.size();
                    if (kv.second.ww_slot >= 0) cur_ww_f += g_ww_slabs[kv.second.ww_slot].fault_hits.load(std::memory_order_relaxed);
                } else if (kv.second.track_mode == SlabTrackMode::TOUCHED_RANGE) {
                    nt++; t_mb += mb;
                } else if (kv.second.track_mode == SlabTrackMode::READBACK_SKIP) {
                    nrb++; rb_mb += mb;
                } else { nm++; m_mb += mb; }
            }
            uint64_t dfaults = (cur_ww_f >= g_cl.dp_prev_ww_faults) ? (cur_ww_f - g_cl.dp_prev_ww_faults) : cur_ww_f;
            g_cl.dp_prev_ww_faults = cur_ww_f;
            fprintf(stderr, "[SmCallLog-DirtyProf] f=%llu | UFFD(%u,%.0fMB): scan=%.2fms copy=%.2fms wb=%.2fms %.1fKB/f | WW(%u,%.0fMB,hot=%llu): mprot=%.2fms(%.0f/f) copy=%.2fms wb=%.2fms faults=%.0f/f %.1fKB/f | SKIP_RB(%u,%.0fMB) | TOUCHED(%u,%.0fMB): %.2fms %.1fKB/f | MEMCMP(%u,%.0fMB): %.2fms %.1fMB/f\n",
                    (unsigned long long)g_cl.dp_frames,
                    nu, u_mb, g_cl.dp_uffd_scan_ns/120e6, g_cl.dp_uffd_copy_ns/120e6, g_cl.dp_uffd_wb_ns/120e6, g_cl.dp_uffd_bytes/(120.0*1024.0),
                    nw, w_mb, (unsigned long long)cur_ww_hot, g_cl.dp_ww_mprot_ns/120e6, g_cl.dp_ww_mprot_calls/120.0, g_cl.dp_ww_copy_ns/120e6, g_cl.dp_ww_wb_ns/120e6, dfaults/120.0, g_cl.dp_ww_bytes/(120.0*1024.0),
                    nrb, rb_mb,
                    nt, t_mb, g_cl.dp_touched_ns/120e6, g_cl.dp_touched_bytes/(120.0*1024.0),
                    nm, m_mb, g_cl.dp_memcmp_ns/120e6, g_cl.dp_memcmp_bytes/(120.0*1048576.0));
            std::vector<std::pair<double, uint64_t>> top_u;
            for (const auto& uh : usage_hist) top_u.push_back({uh.second.second, uh.first});
            std::sort(top_u.begin(), top_u.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            fprintf(stderr, "[SmCallLog-SlabAudit] f=%llu:", (unsigned long long)g_cl.dp_frames);
            for (size_t ui = 0; ui < top_u.size() && ui < 6u; ++ui) {
                uint64_t hk = top_u[ui].second;
                auto cnt = usage_hist[hk].first;
                fprintf(stderr, " [m=%u c=%u u=0x%x: %u/%.0fMB]",
                        (unsigned)(hk >> 40), (unsigned)((hk >> 32) & 1u), (unsigned)(hk & 0xFFFFFFFFu), cnt, top_u[ui].first);
            }
            fprintf(stderr, "\n");
            g_cl.dp_uffd_scan_ns=g_cl.dp_uffd_copy_ns=g_cl.dp_uffd_wb_ns=g_cl.dp_uffd_pages=g_cl.dp_uffd_bytes=0;
            g_cl.dp_ww_mprot_ns=g_cl.dp_ww_copy_ns=g_cl.dp_ww_wb_ns=g_cl.dp_ww_pages=g_cl.dp_ww_bytes=g_cl.dp_ww_mprot_calls=0;
            g_cl.dp_touched_ns=g_cl.dp_touched_bytes=0;
            g_cl.dp_memcmp_ns=g_cl.dp_memcmp_bytes=0;
        }
    }

    if (present_img != VK_NULL_HANDLE) {
        if (vclock_ns != 0 || audio_sample_count != 0) {
            append_u8(g_cl.cur_stream, SMCL_OP_PRESENT_V2);
            append_u64(g_cl.cur_stream, (uint64_t)(uintptr_t)present_img);
            append_u32(g_cl.cur_stream, w);
            append_u32(g_cl.cur_stream, h);
            append_u32(g_cl.cur_stream, (uint32_t)fmt);
            append_u64(g_cl.cur_stream, vclock_ns);
            append_u64(g_cl.cur_stream, audio_sample_start);
            append_u32(g_cl.cur_stream, audio_sample_count);
        } else {
            append_u8(g_cl.cur_stream, SMCL_OP_PRESENT);
            append_u64(g_cl.cur_stream, (uint64_t)(uintptr_t)present_img);
            append_u32(g_cl.cur_stream, w);
            append_u32(g_cl.cur_stream, h);
            append_u32(g_cl.cur_stream, (uint32_t)fmt);
        }
    }
    flush_ds_pending_locked();
    if (g_cl.cur_stream.empty() && g_cl.cur_cuts.empty()) return;
    uint64_t mono_fid = ++g_cl.present_frames;
    smrast::capture::skip_render().on_frame_presented(mono_fid);
    if ((mono_fid % 300u) == 0u) {
        uint64_t ww_f = 0;
        for (uint32_t i = 0; i < kMaxWwSlabs; ++i) ww_f += g_ww_slabs[i].fault_hits.load(std::memory_order_relaxed);
        fprintf(stderr, "[SmCallLog] DirtyStats(f=%llu): uffd_slabs=%llu uffd_scans=%llu ww_faults=%llu touched_active=%llu touched_created=%llu touched_upgraded=%llu touched_submits=%llu touched_mb=%.2f real_bda=%d\n",
                (unsigned long long)mono_fid,
                (unsigned long long)g_cl.uffd_slabs_created, (unsigned long long)g_cl.uffd_scans,
                (unsigned long long)ww_f,
                (unsigned long long)g_cl.touched_slabs_active, (unsigned long long)g_cl.touched_slabs_created,
                (unsigned long long)g_cl.touched_slabs_upgraded, (unsigned long long)g_cl.touched_submits,
                (double)g_cl.touched_scan_bytes / (1024.0 * 1024.0), (int)g_cl.has_real_bda_shader);
    }

    enqueue_init_flush_locked();

    bool is_gop = (g_cl.gop_interval > 0 && (mono_fid % g_cl.gop_interval) == 0);
    char fpath[512];
    snprintf(fpath, sizeof(fpath), "%s/f%06llu.smcl%s",
             g_cl.dir.c_str(), (unsigned long long)mono_fid, g_cl.zstd.ready() ? ".zst" : "");

    const bool use_async = (g_cl.async_diff && g_cl.w_started);
    EncodeJob ej;
    WriteJob job;
    if (use_async) {
        ej.is_init = false;
        ej.frame_id = mono_fid;
        ej.is_gop = is_gop;
        ej.path = fpath;
        ej.raw_ops = std::move(g_cl.cur_stream);
        ej.cuts = std::move(g_cl.cur_cuts);
        ej.arena = std::move(g_cl.cur_arena);
        ej.draws = g_cl.frame_draws;
        ej.dispatches = g_cl.frame_dispatches;
        ej.rp_cnt = g_cl.cur_rp_blocks.size();
        ej.rp_rep = g_cl.frame_rp_repeats;
        ej.scan_us = scan_us;
        ej.vclock_ns = vclock_ns;
        ej.aud_start = audio_sample_start;
        ej.aud_cnt = audio_sample_count;
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
        {
            std::lock_guard<std::mutex> elk(g_cl.e_mtx);
            if (!g_cl.free_arenas.empty()) {
                g_cl.cur_arena = std::move(g_cl.free_arenas.back());
                g_cl.free_arenas.pop_back();
            }
        }
        g_cl.e_inflight_enq.fetch_add(1u, std::memory_order_acq_rel);
    } else {
        std::vector<uint8_t> pkt;
        pkt.reserve(g_cl.cur_stream.size() + 32);
        append_u64(pkt, 0x0031304C434D53ull); // "SMCL01\0"
        append_u64(pkt, mono_fid);
        append_u32(pkt, is_gop ? 1u : 0u);
        append_u32(pkt, g_cl.frame_draws);
        append_u32(pkt, g_cl.frame_dispatches);
        append_bytes(pkt, g_cl.cur_stream.data(), g_cl.cur_stream.size());

        job.frame_id = mono_fid;
        job.is_gop = is_gop;
        job.path = fpath;
        job.pkt = std::move(pkt);
        job.delta_b = g_cl.frame_buf_delta_bytes;
        job.draws = g_cl.frame_draws;
        job.dispatches = g_cl.frame_dispatches;
        job.rp_cnt = g_cl.cur_rp_blocks.size();
        job.rp_rep = g_cl.frame_rp_repeats;
        job.scan_us = scan_us;
        job.pool_hits = g_cl.pool_hits.load(std::memory_order_relaxed);
        job.pool_misses = g_cl.pool_misses.load(std::memory_order_relaxed);
        job.pool_disk_b = g_cl.pool_disk_bytes.load(std::memory_order_relaxed);
        job.vclock_ns = vclock_ns;
        job.aud_start = audio_sample_start;
        job.aud_cnt = audio_sample_count;
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
        g_cl.w_inflight_enq.fetch_add(1u, std::memory_order_acq_rel);
    }

    g_cl.prev_frame_rp_hashes.clear();
    if (!is_gop) {
        for (const auto& b : g_cl.cur_rp_blocks) g_cl.prev_frame_rp_hashes.insert(b.hash);
    }
    g_cl.cur_rp_blocks.clear();
    g_cl.frame_buf_delta_bytes = 0;
    g_cl.frame_scan_us = 0;
    g_cl.frame_draws = 0;
    g_cl.frame_dispatches = 0;
    g_cl.frame_rp_repeats = 0;

    // Release g_cl.mtx BEFORE any encoder/writer backpressure wait so other Vulkan threads never freeze!
    lk.unlock();

    if (use_async) {
        {
            std::unique_lock<std::mutex> elk(g_cl.e_mtx);
            if (g_cl.e_queue.size() >= 64u) {
                g_cl.e_drain_cv.wait(elk, [] { return g_cl.e_queue.size() < 32u || g_cl.e_stop; });
            }
            ej.present_us = cl_now_us() - pt0;
            g_cl.e_queue.push_back(std::move(ej));
            g_cl.e_inflight_enq.fetch_sub(1u, std::memory_order_acq_rel);
        }
        g_cl.e_cv.notify_one();
    } else {
        {
            std::unique_lock<std::mutex> wlk(g_cl.w_mtx);
            if (g_cl.w_queue.size() >= 256u) {
                g_cl.w_drain_cv.wait(wlk, [] { return g_cl.w_queue.size() < 128u || g_cl.w_stop; });
            }
            job.present_us = cl_now_us() - pt0;
            g_cl.w_queue.push_back(std::move(job));
            g_cl.w_inflight_enq.fetch_sub(1u, std::memory_order_acq_rel);
        }
        g_cl.w_cv.notify_one();
    }
}
