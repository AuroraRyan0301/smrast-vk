#include "smrast/capture/calllog_internal.h"
#include "smrast/common/host_quota.h"
#include "smrast/capture/serialize_arena.h"

using namespace smrast::capture;

static bool append_shader_stage_extras_locked(std::vector<uint8_t>& out, const VkPipelineShaderStageCreateInfo& st) {
    bool stage_uses_bda = (st.module != VK_NULL_HANDLE && g_cl.bda_mods.count((uint64_t)(uintptr_t)st.module) != 0);
    const VkShaderModuleCreateInfo* inline_sm = nullptr;
    uint32_t req_sg_size = 0u;
    if (st.pNext) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(st.pNext); n; n = n->pNext) {
            if (st.module == VK_NULL_HANDLE && n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                inline_sm = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
            } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) {
                req_sg_size = reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(n)->requiredSubgroupSize;
            }
        }
    }
    bool has_inline = (inline_sm && inline_sm->pCode && inline_sm->codeSize >= 4);
    uint8_t ext_mask = (has_inline ? 1u : 0u) | (st.flags ? 2u : 0u) | (req_sg_size ? 4u : 0u);
    append_u8(out, ext_mask);
    if (has_inline) {
        if (spirv_uses_physical_storage_buffer(inline_sm->pCode, inline_sm->codeSize)) {
            stage_uses_bda = true;
            activate_real_bda_locked();
        }
        Hash128 h = store_spv_blob_locked(inline_sm->pCode, inline_sm->codeSize);
        append_u64(out, h.h0);
        append_u64(out, h.h1);
    }
    if (ext_mask & 2u) append_u32(out, (uint32_t)st.flags);
    if (ext_mask & 4u) append_u32(out, req_sg_size);
    const VkSpecializationInfo* spec = st.pSpecializationInfo;
    if (spec && spec->mapEntryCount > 0 && spec->pMapEntries && spec->dataSize > 0 && spec->pData) {
        append_u8(out, 1u);
        append_u32(out, spec->mapEntryCount);
        append_bytes(out, spec->pMapEntries, spec->mapEntryCount * sizeof(VkSpecializationMapEntry));
        append_u32(out, (uint32_t)spec->dataSize);
        append_bytes(out, spec->pData, spec->dataSize);
    } else {
        append_u8(out, 0u);
    }
    return stage_uses_bda;
}

void sm_calllog_on_create_gfx_pipe(VkPipeline pipe, const VkGraphicsPipelineCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_CREATE_GFX_PIPE_V2);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u64(dst, (uint64_t)(uintptr_t)ci->layout);
    append_u64(dst, (uint64_t)(uintptr_t)ci->renderPass);
    append_u32(dst, ci->subpass);
    uint32_t stc = (ci->pStages) ? ci->stageCount : 0u;
    append_u32(dst, stc);
    bool pipe_bda = false;
    for (uint32_t i = 0; i < stc; ++i) {
        append_u32(dst, (uint32_t)ci->pStages[i].stage);
        append_u64(dst, (uint64_t)(uintptr_t)ci->pStages[i].module);
        append_str(dst, ci->pStages[i].pName);
        if (append_shader_stage_extras_locked(dst, ci->pStages[i])) pipe_bda = true;
    }
    if (pipe_bda) g_cl.bda_pipes.insert(pipe);
    else g_cl.bda_pipes.erase(pipe);
    uint32_t vbc = (ci->pVertexInputState && ci->pVertexInputState->pVertexBindingDescriptions) ? ci->pVertexInputState->vertexBindingDescriptionCount : 0u;
    uint32_t vac = (ci->pVertexInputState && ci->pVertexInputState->pVertexAttributeDescriptions) ? ci->pVertexInputState->vertexAttributeDescriptionCount : 0u;
    CallLogState::PipeVtxInfo pvi{};
    for (uint32_t i = 0; i < vbc; ++i) {
        const auto& bd = ci->pVertexInputState->pVertexBindingDescriptions[i];
        if (bd.binding < 16u) {
            pvi.strides[bd.binding] = bd.stride;
            if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE) pvi.inst_mask |= (1u << bd.binding);
        }
    }
    g_cl.pipe_vtx_info[pipe] = pvi;
    append_u32(dst, vbc);
    if (vbc) append_bytes(dst, ci->pVertexInputState->pVertexBindingDescriptions, vbc * sizeof(VkVertexInputBindingDescription));
    append_u32(dst, vac);
    if (vac) append_bytes(dst, ci->pVertexInputState->pVertexAttributeDescriptions, vac * sizeof(VkVertexInputAttributeDescription));
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    if (ci->pInputAssemblyState) { ia = *ci->pInputAssemblyState; ia.pNext = nullptr; }
    append_bytes(dst, &ia, sizeof(ia));
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    if (ci->pRasterizationState) { rs = *ci->pRasterizationState; rs.pNext = nullptr; }
    append_bytes(dst, &rs, sizeof(rs));
    uint32_t has_ds = ci->pDepthStencilState ? 1u : 0u;
    append_u32(dst, has_ds);
    if (has_ds) {
        VkPipelineDepthStencilStateCreateInfo ds = *ci->pDepthStencilState; ds.pNext = nullptr;
        append_bytes(dst, &ds, sizeof(ds));
    }
    uint32_t cbc = (ci->pColorBlendState && ci->pColorBlendState->pAttachments) ? ci->pColorBlendState->attachmentCount : 0u;
    append_u32(dst, cbc);
    if (cbc) append_bytes(dst, ci->pColorBlendState->pAttachments, cbc * sizeof(VkPipelineColorBlendAttachmentState));
    float bconst[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t lop_en = 0u, lop = (uint32_t)VK_LOGIC_OP_COPY;
    if (ci->pColorBlendState) {
        std::memcpy(bconst, ci->pColorBlendState->blendConstants, sizeof(bconst));
        lop_en = (uint32_t)ci->pColorBlendState->logicOpEnable;
        lop = (uint32_t)ci->pColorBlendState->logicOp;
    }
    append_bytes(dst, bconst, sizeof(bconst));
    append_u32(dst, lop_en);
    append_u32(dst, lop);
    uint32_t has_svp = (ci->pViewportState && ci->pViewportState->viewportCount > 0 && ci->pViewportState->pViewports) ? 1u : 0u;
    append_u32(dst, has_svp);
    if (has_svp) append_bytes(dst, &ci->pViewportState->pViewports[0], sizeof(VkViewport));
    uint32_t has_ssc = (ci->pViewportState && ci->pViewportState->scissorCount > 0 && ci->pViewportState->pScissors) ? 1u : 0u;
    append_u32(dst, has_ssc);
    if (has_ssc) append_bytes(dst, &ci->pViewportState->pScissors[0], sizeof(VkRect2D));
    uint32_t dsc = (ci->pDynamicState && ci->pDynamicState->pDynamicStates) ? ci->pDynamicState->dynamicStateCount : 0u;
    append_u32(dst, dsc);
    if (dsc) append_bytes(dst, ci->pDynamicState->pDynamicStates, dsc * sizeof(VkDynamicState));
    const VkPipelineRenderingCreateInfo* pri = nullptr;
    for (const auto* n = (const VkBaseInStructure*)ci->pNext; n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
            pri = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(n);
            break;
        }
    }
    if (pri) {
        uint32_t dc = (pri->pColorAttachmentFormats) ? pri->colorAttachmentCount : 0u;
        append_u32(dst, 1u);
        append_u32(dst, dc);
        if (dc) append_bytes(dst, pri->pColorAttachmentFormats, dc * sizeof(VkFormat));
        append_u32(dst, (uint32_t)pri->depthAttachmentFormat);
        append_u32(dst, (uint32_t)pri->stencilAttachmentFormat);
    } else {
        append_u32(dst, 0u);
    }
    uint32_t ext_mask = 0u;
    const VkPipelineVertexInputDivisorStateCreateInfoEXT* vdiv = nullptr;
    if (ci->pVertexInputState) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pVertexInputState->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT) {
                vdiv = reinterpret_cast<const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(n);
                break;
            }
        }
    }
    const VkPipelineRasterizationDepthClipStateCreateInfoEXT* dclip = nullptr;
    const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT* pvert = nullptr;
    const VkPipelineRasterizationLineStateCreateInfoEXT* lstate = nullptr;
    const VkPipelineRasterizationConservativeStateCreateInfoEXT* crast = nullptr;
    const VkDepthBiasRepresentationInfoEXT* dbrep = nullptr;
    if (ci->pRasterizationState) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pRasterizationState->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT)
                dclip = reinterpret_cast<const VkPipelineRasterizationDepthClipStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT)
                pvert = reinterpret_cast<const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT)
                lstate = reinterpret_cast<const VkPipelineRasterizationLineStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT)
                crast = reinterpret_cast<const VkPipelineRasterizationConservativeStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT)
                dbrep = reinterpret_cast<const VkDepthBiasRepresentationInfoEXT*>(n);
        }
    }
    const VkPipelineFragmentShadingRateStateCreateInfoKHR* fsr = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR) {
            fsr = reinterpret_cast<const VkPipelineFragmentShadingRateStateCreateInfoKHR*>(n);
            break;
        }
    }
    const VkPipelineViewportDepthClipControlCreateInfoEXT* vp_dcc = nullptr;
    if (ci->pViewportState) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pViewportState->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT) {
                vp_dcc = reinterpret_cast<const VkPipelineViewportDepthClipControlCreateInfoEXT*>(n);
                break;
            }
        }
    }
    if (ci->pMultisampleState) ext_mask |= (1u << 0);
    if (ci->pTessellationState && ci->pTessellationState->patchControlPoints > 0) ext_mask |= (1u << 1);
    if (vdiv && vdiv->vertexBindingDivisorCount > 0 && vdiv->pVertexBindingDivisors) ext_mask |= (1u << 2);
    if (dclip) ext_mask |= (1u << 3);
    if (pvert) ext_mask |= (1u << 4);
    if (vp_dcc) ext_mask |= (1u << 5);
    ext_mask |= (1u << 6);
    if (lstate) ext_mask |= (1u << 7);
    if (crast) ext_mask |= (1u << 8);
    if (fsr) ext_mask |= (1u << 9);
    if (dbrep) ext_mask |= (1u << 10);
    append_u32(dst, ext_mask);
    if (ext_mask & (1u << 0)) {
        VkPipelineMultisampleStateCreateInfo ms = *ci->pMultisampleState;
        uint32_t smask = ms.pSampleMask ? ms.pSampleMask[0] : 0xFFFFFFFFu;
        uint8_t has_smask = ms.pSampleMask ? 1u : 0u;
        ms.pNext = nullptr; ms.pSampleMask = nullptr;
        append_bytes(dst, &ms, sizeof(ms));
        append_u8(dst, has_smask);
        append_u32(dst, smask);
    }
    if (ext_mask & (1u << 1)) {
        append_u32(dst, ci->pTessellationState->patchControlPoints);
    }
    if (ext_mask & (1u << 2)) {
        append_u32(dst, vdiv->vertexBindingDivisorCount);
        append_bytes(dst, vdiv->pVertexBindingDivisors, vdiv->vertexBindingDivisorCount * sizeof(VkVertexInputBindingDivisorDescriptionEXT));
    }
    if (ext_mask & (1u << 3)) append_u32(dst, (uint32_t)dclip->depthClipEnable);
    if (ext_mask & (1u << 4)) append_u32(dst, (uint32_t)pvert->provokingVertexMode);
    if (ext_mask & (1u << 5)) append_u32(dst, (uint32_t)vp_dcc->negativeOneToOne);
    if (ext_mask & (1u << 6)) {
        append_u32(dst, pri ? pri->viewMask : 0u);
        append_u32(dst, ci->pViewportState ? ci->pViewportState->viewportCount : 0u);
        append_u32(dst, ci->pViewportState ? ci->pViewportState->scissorCount : 0u);
    }
    if (ext_mask & (1u << 7)) {
        append_u32(dst, (uint32_t)lstate->lineRasterizationMode);
        append_u32(dst, (uint32_t)lstate->stippledLineEnable);
        append_u32(dst, lstate->lineStippleFactor);
        append_u32(dst, (uint32_t)lstate->lineStipplePattern);
    }
    if (ext_mask & (1u << 8)) {
        append_u32(dst, (uint32_t)crast->conservativeRasterizationMode);
        append_bytes(dst, &crast->extraPrimitiveOverestimationSize, sizeof(float));
    }
    if (ext_mask & (1u << 9)) {
        append_u32(dst, fsr->fragmentSize.width);
        append_u32(dst, fsr->fragmentSize.height);
        append_u32(dst, (uint32_t)fsr->combinerOps[0]);
        append_u32(dst, (uint32_t)fsr->combinerOps[1]);
    }
    if (ext_mask & (1u << 10)) {
        append_u32(dst, (uint32_t)dbrep->depthBiasRepresentation);
        append_u32(dst, (uint32_t)dbrep->depthBiasExact);
    }
    if (g_cl.snapshot_mode) {
        std::vector<uint8_t> dk;
        std::vector<uint64_t> di;
        if (ci->layout) { dk.push_back(MID_SNAP_PIPE_LAYOUT); di.push_back((uint64_t)(uintptr_t)ci->layout); }
        if (ci->renderPass) { dk.push_back(MID_SNAP_RENDER_PASS); di.push_back((uint64_t)(uintptr_t)ci->renderPass); }
        for (uint32_t i = 0; i < stc; ++i) {
            if (ci->pStages[i].module) {
                dk.push_back(MID_SNAP_SHADER_MODULE);
                di.push_back((uint64_t)(uintptr_t)ci->pStages[i].module);
            }
        }
        mid_snap_notify_create_locked(MID_SNAP_PIPELINE, (uint64_t)(uintptr_t)pipe, dst, snap_op_off,
                                      dk.data(), di.data(), dk.size());
    }
}

void sm_calllog_on_create_comp_pipe(VkPipeline pipe, const VkComputePipelineCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_CREATE_COMP_PIPE);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u64(dst, (uint64_t)(uintptr_t)ci->layout);
    append_u64(dst, (uint64_t)(uintptr_t)ci->stage.module);
    append_str(dst, ci->stage.pName);
    if (append_shader_stage_extras_locked(dst, ci->stage)) g_cl.bda_pipes.insert(pipe);
    else g_cl.bda_pipes.erase(pipe);
    if (g_cl.snapshot_mode) {
        std::vector<uint8_t> dk;
        std::vector<uint64_t> di;
        if (ci->layout) { dk.push_back(MID_SNAP_PIPE_LAYOUT); di.push_back((uint64_t)(uintptr_t)ci->layout); }
        if (ci->stage.module) { dk.push_back(MID_SNAP_SHADER_MODULE); di.push_back((uint64_t)(uintptr_t)ci->stage.module); }
        mid_snap_notify_create_locked(MID_SNAP_PIPELINE, (uint64_t)(uintptr_t)pipe, dst, snap_op_off,
                                      dk.data(), di.data(), dk.size());
    }
}

void sm_calllog_on_alloc_ds(VkDescriptorSet ds, VkDescriptorSetLayout dsl, uint32_t var_desc_cnt, VkDescriptorPool pool) {
    if (!g_sm_calllog_enabled || !ds || !dsl) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.ds_bufs.empty()) g_cl.ds_bufs.erase(ds);
    if (!g_cl.ds_imgs.empty()) g_cl.ds_imgs.erase(ds);
    auto lit = g_cl.dsl_dyn_layouts.find(dsl);
    if (lit != g_cl.dsl_dyn_layouts.end()) {
        g_cl.ds_dyn_layouts[ds] = lit->second;
    } else {
        g_cl.ds_dyn_layouts.erase(ds);
    }
    auto old_pit = g_cl.ds_to_pool.find(ds);
    if (old_pit != g_cl.ds_to_pool.end() && old_pit->second != pool) {
        auto sit = g_cl.pool_ds_sets.find(old_pit->second);
        if (sit != g_cl.pool_ds_sets.end()) {
            sit->second.erase(ds);
            if (sit->second.empty()) g_cl.pool_ds_sets.erase(sit);
        }
        g_cl.ds_to_pool.erase(old_pit);
    }
    if (pool != VK_NULL_HANDLE) {
        g_cl.ds_to_pool[ds] = pool;
        g_cl.pool_ds_sets[pool].insert(ds);
    }
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    if (var_desc_cnt > 0u) {
        append_u8(dst, SMCL_OP_ALLOC_DS_V2);
        append_u64(dst, (uint64_t)(uintptr_t)ds);
        append_u64(dst, (uint64_t)(uintptr_t)dsl);
        append_u32(dst, var_desc_cnt);
    } else {
        append_u8(dst, SMCL_OP_ALLOC_DS);
        append_u64(dst, (uint64_t)(uintptr_t)ds);
        append_u64(dst, (uint64_t)(uintptr_t)dsl);
    }
    const uint8_t dk = MID_SNAP_DSL;
    const uint64_t di = (uint64_t)(uintptr_t)dsl;
    mid_snap_notify_create_locked(MID_SNAP_DESCRIPTOR_SET, (uint64_t)(uintptr_t)ds, dst, snap_op_off, &dk, &di, 1u);
}

void sm_calllog_on_update_ds(uint32_t write_cnt, const VkWriteDescriptorSet* writes, uint32_t copy_cnt, const VkCopyDescriptorSet* copies) {
    if (!g_sm_calllog_enabled) return;
    if ((!writes || write_cnt == 0u) && (!copies || copy_cnt == 0u)) return;

    // Mirror DS writes/copies into O(live) MidSessionTracker (even while idle in snapshot mode!)
    if (g_cl.snapshot_mode) {
        if (g_cl.mid_snap_hook.on_ds_update_batch) {
            g_cl.mid_snap_hook.on_ds_update_batch(write_cnt, writes, copy_cnt, copies);
        }
        if (!g_cl.recording && !g_cl.touched_mode_enabled) return;
    }

    const bool snap_idle_only = (g_cl.snapshot_mode && !g_cl.recording);
    bool need_touched_lock = false;
    if (g_cl.touched_mode_enabled) {
        if (copies && copy_cnt > 0u && g_cl.ds_tracked_any.load(std::memory_order_acquire)) {
            need_touched_lock = true;
        } else if (writes && write_cnt > 0u) {
            const bool may_hv_img = (g_cl.hv_img_count_atomic.load(std::memory_order_acquire) > 0u);
            for (uint32_t i = 0u; i < write_cnt; ++i) {
                const uint8_t kind = smrast::capture::classify_ds_write_kind(writes[i]);
                if (kind == 1u || kind == 3u || (kind == 2u && may_hv_img)) {
                    need_touched_lock = true;
                    break;
                }
            }
        }
    }
    if (snap_idle_only && !need_touched_lock) return;

    thread_local std::vector<uint8_t> t_ds_bin;
    uint32_t kept_cnt = write_cnt;
    if (!snap_idle_only) {
        kept_cnt = smrast::capture::serialize_update_ds_ops(write_cnt, writes, copy_cnt, copies, t_ds_bin);
        if (t_ds_bin.empty()) return;

        if (!need_touched_lock) {
            std::lock_guard<std::mutex> dlk(g_cl.ds_pending_mtx);
            const size_t old_sz = g_cl.ds_pending_buf.size();
            const size_t add_sz = t_ds_bin.size();
            if (g_cl.ds_pending_buf.capacity() < old_sz + add_sz) {
                g_cl.ds_pending_buf.reserve(std::max<size_t>(std::max<size_t>(g_cl.ds_pending_buf.capacity() * 2u, 65536u), old_sz + add_sz));
            }
            g_cl.ds_pending_buf.resize(old_sz + add_sz);
            std::memcpy(g_cl.ds_pending_buf.data() + old_sz, t_ds_bin.data(), add_sz);
            return;
        }
    }

    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!snap_idle_only) {
        auto& dst = obj_sink_locked();
        const size_t old_sz = dst.size();
        const size_t add_sz = t_ds_bin.size();
        if (dst.capacity() < old_sz + add_sz) {
            dst.reserve(std::max(dst.capacity() * 2u, old_sz + add_sz));
        }
        dst.resize(old_sz + add_sz);
        std::memcpy(dst.data() + old_sz, t_ds_bin.data(), add_sz);
    }

    // Touched-mode descriptor binding tracking (kept live even during snapshot_mode idle so TOUCHED_RANGE sees pre-arm DS bindings)
    if (kept_cnt > 0u && writes && write_cnt > 0u) {
        const bool track_img = (g_cl.hv_img_count > 0u || !g_cl.ds_imgs.empty());
        const bool any_hv_buf = !g_cl.hv_bufs.empty();
        for (uint32_t i = 0u; i < write_cnt; ++i) {
            const auto& w = writes[i];
            const uint8_t kind = smrast::capture::classify_ds_write_kind(w);
            if (kind == 1u) {
                const bool is_dyn = (w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                                     w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
                auto dit_cur = g_cl.ds_bufs.find(w.dstSet);
                if (!is_dyn && !any_hv_buf && dit_cur == g_cl.ds_bufs.end()) continue;
                VkBuffer last_b = VK_NULL_HANDLE;
                bool last_b_hv = false;
                for (uint32_t k = 0u; k < w.descriptorCount; ++k) {
                    VkBuffer b = w.pBufferInfo[k].buffer;
                    bool b_hv = false;
                    if (!is_dyn && b && any_hv_buf) {
                        if (b == last_b) b_hv = last_b_hv;
                        else { last_b = b; last_b_hv = buf_is_hv_locked(b); b_hv = last_b_hv; }
                    }
                    if (is_dyn || b_hv) {
                        uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                        if (dit_cur == g_cl.ds_bufs.end()) {
                            dit_cur = g_cl.ds_bufs.emplace(w.dstSet, std::unordered_map<uint64_t, CallLogState::DsBufEntry>{}).first;
                            g_cl.ds_tracked_any.store(true, std::memory_order_release);
                        }
                        dit_cur->second[dk] = {b, w.pBufferInfo[k].offset, w.pBufferInfo[k].range, is_dyn};
                    } else if (dit_cur != g_cl.ds_bufs.end()) {
                        uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                        dit_cur->second.erase(dk);
                    }
                }
            } else if (kind == 2u && track_img) {
                auto iit_cur = g_cl.ds_imgs.find(w.dstSet);
                if (g_cl.hv_img_count == 0u && iit_cur == g_cl.ds_imgs.end()) continue;
                for (uint32_t k = 0u; k < w.descriptorCount; ++k) {
                    VkImageView iv = w.pImageInfo[k].imageView;
                    if (iv && iview_is_hv_locked(iv)) {
                        uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                        if (iit_cur == g_cl.ds_imgs.end()) {
                            iit_cur = g_cl.ds_imgs.emplace(w.dstSet, std::unordered_map<uint64_t, VkImageView>{}).first;
                            g_cl.ds_tracked_any.store(true, std::memory_order_release);
                        }
                        iit_cur->second[dk] = iv;
                    } else if (iit_cur != g_cl.ds_imgs.end()) {
                        uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                        iit_cur->second.erase(dk);
                    }
                }
            } else if (kind == 3u) {
                auto dit_cur = g_cl.ds_bufs.find(w.dstSet);
                if (!any_hv_buf && dit_cur == g_cl.ds_bufs.end()) continue;
                for (uint32_t k = 0u; k < w.descriptorCount; ++k) {
                    VkBufferView bv = w.pTexelBufferView[k];
                    auto bvit = any_hv_buf ? g_cl.bview_slices.find(bv) : g_cl.bview_slices.end();
                    if (bvit != g_cl.bview_slices.end() && bvit->second.buf && buf_is_hv_locked(bvit->second.buf)) {
                        uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                        if (dit_cur == g_cl.ds_bufs.end()) {
                            dit_cur = g_cl.ds_bufs.emplace(w.dstSet, std::unordered_map<uint64_t, CallLogState::DsBufEntry>{}).first;
                            g_cl.ds_tracked_any.store(true, std::memory_order_release);
                        }
                        dit_cur->second[dk] = {bvit->second.buf, bvit->second.off, bvit->second.range, false};
                    } else if (dit_cur != g_cl.ds_bufs.end()) {
                        uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                        dit_cur->second.erase(dk);
                    }
                }
            }
        }
    }
    if (copies && copy_cnt > 0u) {
        const bool track_copy_buf = !g_cl.ds_bufs.empty();
        const bool track_copy_img = !g_cl.ds_imgs.empty();
        thread_local std::vector<std::pair<bool, CallLogState::DsBufEntry>> t_buf_snap;
        thread_local std::vector<std::pair<bool, VkImageView>> t_img_snap;
        for (uint32_t i = 0u; i < copy_cnt; ++i) {
            const auto& cp = copies[i];
            if (track_copy_buf) {
                auto sbit = g_cl.ds_bufs.find(cp.srcSet);
                auto dbit = g_cl.ds_bufs.find(cp.dstSet);
                if (sbit != g_cl.ds_bufs.end() || dbit != g_cl.ds_bufs.end()) {
                    bool any_src_hit = false;
                    t_buf_snap.assign(cp.descriptorCount, {false, {}});
                    if (sbit != g_cl.ds_bufs.end() && !sbit->second.empty()) {
                        for (uint32_t k = 0u; k < cp.descriptorCount; ++k) {
                            uint64_t sk = ((uint64_t)cp.srcBinding << 32) | (uint64_t)(cp.srcArrayElement + k);
                            auto se = sbit->second.find(sk);
                            if (se != sbit->second.end()) { t_buf_snap[k] = {true, se->second}; any_src_hit = true; }
                        }
                    }
                    if (any_src_hit || (dbit != g_cl.ds_bufs.end() && !dbit->second.empty())) {
                        auto* dmap = (dbit != g_cl.ds_bufs.end()) ? &dbit->second : nullptr;
                        for (uint32_t k = 0u; k < cp.descriptorCount; ++k) {
                            uint64_t dk = ((uint64_t)cp.dstBinding << 32) | (uint64_t)(cp.dstArrayElement + k);
                            if (t_buf_snap[k].first) {
                                if (!dmap) dmap = &g_cl.ds_bufs[cp.dstSet];
                                (*dmap)[dk] = t_buf_snap[k].second;
                            } else if (dmap) {
                                dmap->erase(dk);
                            }
                        }
                    }
                }
            }
            if (track_copy_img) {
                auto siit = g_cl.ds_imgs.find(cp.srcSet);
                auto diit = g_cl.ds_imgs.find(cp.dstSet);
                if (siit != g_cl.ds_imgs.end() || diit != g_cl.ds_imgs.end()) {
                    bool any_src_hit = false;
                    t_img_snap.assign(cp.descriptorCount, {false, VK_NULL_HANDLE});
                    if (siit != g_cl.ds_imgs.end() && !siit->second.empty()) {
                        for (uint32_t k = 0u; k < cp.descriptorCount; ++k) {
                            uint64_t sk = ((uint64_t)cp.srcBinding << 32) | (uint64_t)(cp.srcArrayElement + k);
                            auto se = siit->second.find(sk);
                            if (se != siit->second.end()) { t_img_snap[k] = {true, se->second}; any_src_hit = true; }
                        }
                    }
                    if (any_src_hit || (diit != g_cl.ds_imgs.end() && !diit->second.empty())) {
                        auto* dmap = (diit != g_cl.ds_imgs.end()) ? &diit->second : nullptr;
                        for (uint32_t k = 0u; k < cp.descriptorCount; ++k) {
                            uint64_t dk = ((uint64_t)cp.dstBinding << 32) | (uint64_t)(cp.dstArrayElement + k);
                            if (t_img_snap[k].first) {
                                if (!dmap) dmap = &g_cl.ds_imgs[cp.dstSet];
                                (*dmap)[dk] = t_img_snap[k].second;
                            } else if (dmap) {
                                dmap->erase(dk);
                            }
                        }
                    }
                }
            }
        }
    }
}

void sm_calllog_on_create_query_pool(VkQueryPool qp, const VkQueryPoolCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !qp || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_CREATE_QUERY_POOL);
    append_u64(dst, (uint64_t)(uintptr_t)qp);
    append_u32(dst, (uint32_t)ci->flags);
    append_u32(dst, (uint32_t)ci->queryType);
    append_u32(dst, ci->queryCount);
    append_u32(dst, (uint32_t)ci->pipelineStatistics);
    mid_snap_notify_create_locked(MID_SNAP_QUERY_POOL, (uint64_t)(uintptr_t)qp, dst, snap_op_off);
}

void sm_calllog_on_host_reset_query_pool(VkQueryPool qp, uint32_t first_query, uint32_t query_count) {
    if (!g_sm_calllog_enabled || !qp || query_count == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_HOST_RESET_QPOOL);
    append_u64(dst, (uint64_t)(uintptr_t)qp);
    append_u32(dst, first_query);
    append_u32(dst, query_count);
}

#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
void sm_calllog_on_create_as(VkAccelerationStructureKHR as, const VkAccelerationStructureCreateInfoKHR* ci, uint64_t as_bda) {
    if (!g_sm_calllog_enabled || !as || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.obj_gen[(uint64_t)(uintptr_t)as] = ++g_cl.next_obj_gen;
    g_cl.as_sizes[(uint64_t)(uintptr_t)as] = ci->size;
    activate_real_bda_locked();
    if (ci->buffer) {
        auto bit = g_cl.buf_bindings.find(ci->buffer);
        if (bit != g_cl.buf_bindings.end()) upgrade_touched_slab_to_ww_locked(bit->second.mem);
    }
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_CREATE_AS);
    append_u64(dst, (uint64_t)(uintptr_t)as);
    append_u32(dst, (uint32_t)ci->createFlags);
    append_u64(dst, (uint64_t)(uintptr_t)ci->buffer);
    append_u64(dst, ci->offset);
    append_u64(dst, ci->size);
    append_u32(dst, (uint32_t)ci->type);
    append_u64(dst, as_bda ? as_bda : ci->deviceAddress);
    const uint8_t dk = MID_SNAP_BUFFER;
    const uint64_t di = (uint64_t)(uintptr_t)ci->buffer;
    mid_snap_notify_create_locked(MID_SNAP_ACCEL_STRUCT, (uint64_t)(uintptr_t)as, dst, snap_op_off,
                                  ci->buffer ? &dk : nullptr, ci->buffer ? &di : nullptr, ci->buffer ? 1u : 0u);
}

void sm_calllog_on_get_as_bda(VkAccelerationStructureKHR as, VkDeviceAddress bda) {
    if (!g_sm_calllog_enabled || !as || !bda) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    uint64_t as_id = (uint64_t)(uintptr_t)as;
    uint64_t sz = 0;
    auto sit = g_cl.as_sizes.find(as_id);
    if (sit != g_cl.as_sizes.end()) sz = sit->second;
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_GET_AS_BDA);
    append_u64(dst, as_id);
    append_u64(dst, (uint64_t)bda);
    append_u64(dst, sz);
    mid_snap_notify_attach_locked(MID_SNAP_ACCEL_STRUCT, as_id, dst, snap_op_off);
}
#endif

#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
void sm_calllog_on_create_rt_pipe(VkPipeline pipe, const VkRayTracingPipelineCreateInfoKHR* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    const bool has_iface = (ci->pLibraryInterface != nullptr);
    const uint32_t lib_cnt = (ci->pLibraryInfo && ci->pLibraryInfo->pLibraries) ? ci->pLibraryInfo->libraryCount : 0u;
    const bool is_v2 = has_iface || (lib_cnt > 0u);
    append_u8(dst, is_v2 ? SMCL_OP_CREATE_RT_PIPE_V2 : SMCL_OP_CREATE_RT_PIPE);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u32(dst, (uint32_t)ci->flags);
    append_u64(dst, (uint64_t)(uintptr_t)ci->layout);
    append_u32(dst, ci->maxPipelineRayRecursionDepth);
    uint32_t stc = ci->pStages ? ci->stageCount : 0u;
    append_u32(dst, stc);
    bool pipe_bda = false;
    for (uint32_t i = 0; i < stc; ++i) {
        append_u32(dst, (uint32_t)ci->pStages[i].stage);
        append_u64(dst, (uint64_t)(uintptr_t)ci->pStages[i].module);
        append_str(dst, ci->pStages[i].pName);
        if (append_shader_stage_extras_locked(dst, ci->pStages[i])) pipe_bda = true;
    }
    uint32_t grc = ci->pGroups ? ci->groupCount : 0u;
    append_u32(dst, grc);
    for (uint32_t i = 0; i < grc; ++i) {
        const auto& g = ci->pGroups[i];
        append_u32(dst, (uint32_t)g.type);
        append_u32(dst, g.generalShader);
        append_u32(dst, g.closestHitShader);
        append_u32(dst, g.anyHitShader);
        append_u32(dst, g.intersectionShader);
    }
    uint32_t dsc = (ci->pDynamicState && ci->pDynamicState->pDynamicStates) ? ci->pDynamicState->dynamicStateCount : 0u;
    append_u32(dst, dsc);
    if (dsc) append_bytes(dst, ci->pDynamicState->pDynamicStates, dsc * sizeof(VkDynamicState));
    if (is_v2) {
        append_u8(dst, has_iface ? 1u : 0u);
        if (has_iface) {
            append_u32(dst, ci->pLibraryInterface->maxPipelineRayPayloadSize);
            append_u32(dst, ci->pLibraryInterface->maxPipelineRayHitAttributeSize);
        }
        append_u32(dst, lib_cnt);
        for (uint32_t i = 0; i < lib_cnt; ++i) {
            VkPipeline lp = ci->pLibraryInfo->pLibraries[i];
            append_u64(dst, (uint64_t)(uintptr_t)lp);
            if (g_cl.bda_pipes.count(lp)) pipe_bda = true;
        }
    }
    if (pipe_bda) g_cl.bda_pipes.insert(pipe);
    if (g_cl.snapshot_mode) {
        std::vector<uint8_t> dk;
        std::vector<uint64_t> di;
        if (ci->layout) { dk.push_back(MID_SNAP_PIPE_LAYOUT); di.push_back((uint64_t)(uintptr_t)ci->layout); }
        for (uint32_t i = 0; i < stc; ++i) {
            if (ci->pStages[i].module) { dk.push_back(MID_SNAP_SHADER_MODULE); di.push_back((uint64_t)(uintptr_t)ci->pStages[i].module); }
        }
        for (uint32_t i = 0; i < lib_cnt; ++i) {
            if (ci->pLibraryInfo->pLibraries[i]) { dk.push_back(MID_SNAP_PIPELINE); di.push_back((uint64_t)(uintptr_t)ci->pLibraryInfo->pLibraries[i]); }
        }
        mid_snap_notify_create_locked(MID_SNAP_PIPELINE, (uint64_t)(uintptr_t)pipe, dst, snap_op_off,
                                      dk.data(), di.data(), dk.size());
    }
}

void sm_calllog_on_rt_group_handles(VkPipeline pipe, uint32_t first_group, uint32_t group_count, uint32_t handle_size, const void* data) {
    if (!g_sm_calllog_enabled || !pipe || !data || group_count == 0 || handle_size == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_RT_GROUP_HANDLES);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u32(dst, first_group);
    append_u32(dst, group_count);
    append_u32(dst, handle_size);
    append_bytes(dst, data, (size_t)group_count * (size_t)handle_size);
    mid_snap_notify_attach_locked(MID_SNAP_PIPELINE, (uint64_t)(uintptr_t)pipe, dst, snap_op_off);
}
#endif

#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
void sm_calllog_on_create_micromap(VkMicromapEXT mm, const VkMicromapCreateInfoEXT* ci, uint64_t mm_bda) {
    if (!g_sm_calllog_enabled || !mm || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    activate_real_bda_locked();
    if (ci->buffer) {
        auto bit = g_cl.buf_bindings.find(ci->buffer);
        if (bit != g_cl.buf_bindings.end()) upgrade_touched_slab_to_ww_locked(bit->second.mem);
    }
    auto& dst = obj_sink_locked();
    const size_t snap_op_off = dst.size();
    append_u8(dst, SMCL_OP_CREATE_MICROMAP);
    append_u64(dst, (uint64_t)(uintptr_t)mm);
    append_u32(dst, (uint32_t)ci->createFlags);
    append_u64(dst, (uint64_t)(uintptr_t)ci->buffer);
    append_u64(dst, ci->offset);
    append_u64(dst, ci->size);
    append_u32(dst, (uint32_t)ci->type);
    append_u64(dst, mm_bda ? mm_bda : ci->deviceAddress);
    const uint8_t dk = MID_SNAP_BUFFER;
    const uint64_t di = (uint64_t)(uintptr_t)ci->buffer;
    mid_snap_notify_create_locked(MID_SNAP_MICROMAP, (uint64_t)(uintptr_t)mm, dst, snap_op_off,
                                  ci->buffer ? &dk : nullptr, ci->buffer ? &di : nullptr, ci->buffer ? 1u : 0u);
}
#endif

// =============================================================================
// Memory Map / Unmap (with Hardware Dirty-Page Arming!) & Transfer Hooks
// =============================================================================
void sm_calllog_on_map_memory(VkDeviceMemory mem, void* host_ptr, VkDeviceSize offset, VkDeviceSize size,
                              bool is_device_local, uint32_t mem_prop_flags, void** out_app_ptr) {
    if (!g_sm_calllog_enabled || !mem || !host_ptr) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.hv_mems.insert(mem).second) {
        for (const auto& bkv : g_cl.buf_bindings) {
            if (bkv.second.mem == mem) g_cl.hv_bufs.insert(bkv.first);
        }
    }
    if (size == VK_WHOLE_SIZE) {
        auto it = g_cl.alloc_sizes.find(mem);
        size = (it != g_cl.alloc_sizes.end() && it->second > offset) ? (it->second - offset) : 0;
    }
    if (size == 0) return;

    auto old_it = g_cl.mapped.find(mem);
    if (old_it != g_cl.mapped.end()) {
        const bool old_shadowed = (old_it->second.host_ptr && old_it->second.real_ptr &&
                                   old_it->second.host_ptr != old_it->second.real_ptr);
        if (old_it->second.ww_slot >= 0) {
            ww_unregister_slab(old_it->second.ww_slot);
            old_it->second.ww_slot = -1;
        }
        ww_release_shadow(old_it->second, true);
        if (old_it->second.track_mode == SlabTrackMode::UFFD_WP) {
            uffd_wp_unregister_slab(old_it->second, true);
        }
        if (old_shadowed && g_cl.shadowed_slab_count.load(std::memory_order_relaxed) > 0u) {
            g_cl.shadowed_slab_count.fetch_sub(1u, std::memory_order_release);
        }
        if (old_it->second.track_mode == SlabTrackMode::TOUCHED_RANGE && g_cl.touched_slabs_active > 0) {
            g_cl.touched_slabs_active--;
        }
    }

    MappedRegion r{};
    r.host_ptr = reinterpret_cast<uint8_t*>(host_ptr);
    r.real_ptr = reinterpret_cast<uint8_t*>(host_ptr);
    r.offset = offset;
    r.size = size;
    // Uncached HOST_VISIBLE heaps (both BAR1 DEVICE_LOCAL and WC sysmem !HOST_CACHED) are Write-Combined
    // on x86-64 NVIDIA Linux drivers; mark them WC so any unshadowed reads use MOVNTDQA instead of slow memcpy.
    const bool is_wc_mem = (is_device_local || ((mem_prop_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) == 0u));
    r.is_device_local = is_wc_mem;
    r.track_mode = SlabTrackMode::MEMCMP;
    r.ww_slot = -1;

    const ClPageGeom& pg_geom = cl_page_geom();
    uintptr_t raw_lo = (uintptr_t)host_ptr;
    uintptr_t raw_hi = raw_lo + (size_t)size;
    uintptr_t p_lo = (raw_lo + pg_geom.mask) & ~static_cast<uintptr_t>(pg_geom.mask);
    uintptr_t p_hi = raw_hi & ~static_cast<uintptr_t>(pg_geom.mask);

    bool is_cached = (mem_prop_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u;
    r.is_cached = is_cached;
    auto uit_map = g_cl.mem_usage.find(mem);
    VkBufferUsageFlags bound_usage = (uit_map != g_cl.mem_usage.end()) ? uit_map->second : 0u;
    // Uncached (!is_cached) HOST_VISIBLE heaps are CPU->GPU upload rings (DXVK tags dynamic VB/IB/CBs
    // with TRANSFER_DST_BIT for CopyResource/UpdateSubresource, never for CPU readback); only exclude
    // STORAGE_BUFFER from AUTO UFFD_WP so DXVK upload heaps keep zero-fault UFFD_WP (~4 ms vs 800 ms).
    const bool may_gpu_write = (bound_usage & (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) != 0u;
    // Uncached (!is_cached) HOST_VISIBLE slabs (BAR1 pf=0x7 & WC upload pf=0x6) are CPU write-only in D3D11/D3D12/Vulkan
    // (DXVK sub-allocator tags all heaps with usage=0x219ff incl. STORAGE_BUFFER_BIT, but CPU never reads back from BAR1).
    // Shadowing them in cached DDR5 + byte-selective writeback (when may_gpu_write) eliminates 237 MB/s BAR1 readbacks
    // while never clobbering any GPU-written bytes on the same page!
    bool want_uffd = (g_cl.dirty_mode == DirtyMode::UFFD_WP || g_cl.dirty_mode == DirtyMode::AUTO) &&
                     g_cl.uffd_wp_ready && out_app_ptr != nullptr && !is_cached && size >= 65536u &&
                     size <= 1024ull * 1024ull * 1024ull;
    auto bit_bda = g_cl.mem_bda_ranges.find(mem);
    const bool has_bda = g_cl.has_real_bda_shader &&
                         (bit_bda != g_cl.mem_bda_ranges.end() && !bit_bda->second.empty());
    const bool has_touched_deny = (bound_usage & kTouchedDenyUsage) != 0u;
    bool touched_bar1 = (g_cl.dirty_mode == DirtyMode::TOUCHED);
    if (const char* tb = getenv("SMRAST_CALLLOG_TOUCHED_BAR1"); tb && *tb) touched_bar1 = (atoi(tb) != 0);
    const bool ww_shadow_en_mode = ww_shadow_enabled_for_mode_locked();
    bool ww_shadow_avail = (ww_shadow_en_mode && !is_cached && out_app_ptr != nullptr &&
                            size >= 65536u && size <= 1024ull * 1024ull * 1024ull);
    // In AUTO mode without UFFD_WP: uncached WC BAR1 uses DDR5 ww_shadow + VecWB (eliminating 237 MB/s PCIe reads),
    // while HOST_CACHED and small non-BDA slabs use zero-SIGSEGV TOUCHED_RANGE (unless TOUCHED_BAR1=1 or DIRTY_MODE=touched).
    const bool defer_bar1_to_ww_shadow = (g_cl.dirty_mode == DirtyMode::AUTO) && ww_shadow_avail && !touched_bar1;
    const bool want_touched = g_cl.touched_mode_enabled && !has_bda && !has_touched_deny && !defer_bar1_to_ww_shadow;
    bool want_ww = (g_cl.dirty_mode == DirtyMode::AUTO || g_cl.dirty_mode == DirtyMode::WRITEWATCH ||
                    g_cl.dirty_mode == DirtyMode::UFFD_WP || g_cl.dirty_mode == DirtyMode::TOUCHED);
    bool want_sd = (g_cl.dirty_mode == DirtyMode::SOFTDIRTY);

#ifdef __linux__
    if (want_uffd) {
        size_t aligned_sz = ((size_t)size + pg_geom.mask) & ~pg_geom.mask;
        void* sh = mmap(nullptr, aligned_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (sh != MAP_FAILED) {
            // Preserve existing contents (if remapped) AND fault-in PTEs before arming WP
            cl_snapshot_copy(reinterpret_cast<uint8_t*>(sh), reinterpret_cast<const uint8_t*>(host_ptr), (size_t)size, is_wc_mem);
            struct uffdio_register reg{};
            reg.range.start = (uint64_t)(uintptr_t)sh;
            reg.range.len = (uint64_t)aligned_sz;
            reg.mode = UFFDIO_REGISTER_MODE_WP;
            struct uffdio_writeprotect wp{};
            wp.range.start = (uint64_t)(uintptr_t)sh;
            wp.range.len = (uint64_t)aligned_sz;
            wp.mode = UFFDIO_WRITEPROTECT_MODE_WP;
            if (ioctl(g_cl.uffd_fd, UFFDIO_REGISTER, &reg) == 0 &&
                ioctl(g_cl.uffd_fd, UFFDIO_WRITEPROTECT, &wp) == 0) {
                r.host_ptr = reinterpret_cast<uint8_t*>(sh);
                r.real_ptr = reinterpret_cast<uint8_t*>(host_ptr);
                r.uffd_len = aligned_sz;
                r.is_device_local = false; // shadow is fast cached RAM (no WC streaming load needed!)
                r.track_mode = SlabTrackMode::UFFD_WP;
                r.uffd_initial_done = (g_cl.snapshot_mode && !g_cl.recording);
                r.uffd_may_gpu_write = may_gpu_write;
                if (may_gpu_write) {
                    r.uffd_submit_shadow.assign(reinterpret_cast<const uint8_t*>(sh),
                                                reinterpret_cast<const uint8_t*>(sh) + (size_t)size);
                }
                r.wb_initialized.assign(aligned_sz >> pg_geom.shift, 0u);
                *out_app_ptr = sh;
                g_cl.uffd_slabs_created++;
                g_cl.shadowed_slab_count.fetch_add(1u, std::memory_order_release);
            } else {
                struct uffdio_range urg{(uint64_t)(uintptr_t)sh, (uint64_t)aligned_sz};
                ioctl(g_cl.uffd_fd, UFFDIO_UNREGISTER, &urg);
                munmap(sh, aligned_sz);
            }
        }
    }
#endif

    const bool sd_vma_ok = (want_sd && !is_device_local && g_cl.clear_refs_fd >= 0 && g_cl.pagemap_fd >= 0 &&
                            vma_supports_softdirty((uintptr_t)host_ptr));
    if (want_sd && !is_device_local && !sd_vma_ok) {
        static std::atomic<bool> warned_pfn{false};
        if (!warned_pfn.exchange(true)) {
            fprintf(stderr, "[SmCallLog] WARN: softdirty unsupported on VM_PFNMAP/VM_IO VMA (e.g. NVIDIA vkMapMemory); failing closed to VMA-safe writewatch\n");
        }
    }
    if (r.track_mode == SlabTrackMode::MEMCMP && g_cl.skip_readback_enabled && is_cached &&
        g_cl.mem_has_any_bind[mem] && g_cl.mem_has_image.count(mem) == 0u &&
        is_pure_readback_usage(bound_usage)) {
        r.track_mode = SlabTrackMode::READBACK_SKIP;
    } else if (r.track_mode == SlabTrackMode::MEMCMP && sd_vma_ok) {
        // Harvest existing soft-dirty pages BEFORE clearing clear_refs for the new mapping
        if (g_cl.recording || !g_cl.snapshot_mode) {
            auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
            harvest_softdirty_all_locked(sink);
            if (!g_cl.recording) g_cl.init_dirty = true;
        }
        r.track_mode = SlabTrackMode::SOFTDIRTY;
        r.sd_dirty_ever = true;
    } else if (r.track_mode == SlabTrackMode::MEMCMP && want_touched) {
        r.track_mode = SlabTrackMode::TOUCHED_RANGE;
        g_cl.touched_slabs_active++;
        g_cl.touched_slabs_created++;
    } else if (r.track_mode == SlabTrackMode::MEMCMP && (want_ww || (want_sd && !sd_vma_ok))) {
        // Anonymous cached-RAM shadow for uncached WC (!is_cached) non-GPU-write slabs under WRITEWATCH:
        // eliminates slow PCIe BAR1 / WC readbacks AND avoids mprotect on NVIDIA VM_PFNMAP VMAs!
        const bool want_ww_shadow = ww_shadow_en_mode && !is_cached && out_app_ptr != nullptr &&
                                    size >= 65536u && size <= 1024ull * 1024ull * 1024ull;
        if (want_ww_shadow) {
            size_t aligned_sz = ((size_t)size + pg_geom.mask) & ~pg_geom.mask;
            void* sh = mmap(nullptr, aligned_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (sh != MAP_FAILED) {
                cl_snapshot_copy(reinterpret_cast<uint8_t*>(sh), reinterpret_cast<const uint8_t*>(host_ptr), (size_t)size, is_wc_mem);
                void* hsh = mmap(nullptr, aligned_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                uintptr_t sh_lo = (uintptr_t)sh;
                uintptr_t sh_hi = sh_lo + aligned_sz;
                int slot = ww_register_slab(sh_lo, sh_hi, /*force_armed=*/true, /*init_overflow=*/!(g_cl.snapshot_mode && !g_cl.recording));
                if (slot >= 0) {
                    r.host_ptr = reinterpret_cast<uint8_t*>(sh);
                    r.real_ptr = reinterpret_cast<uint8_t*>(host_ptr);
                    r.uffd_len = aligned_sz;
                    r.is_device_local = false; // shadow is cached DDR5 RAM!
                    r.uffd_may_gpu_write = may_gpu_write;
                    r.track_mode = SlabTrackMode::WRITEWATCH;
                    r.ww_slot = slot;
                    r.page_lo = sh_lo;
                    r.page_hi = sh_hi;
                    r.head_unaligned = 0u;
                    r.tail_off = aligned_sz;
                    r.tail_unaligned = 0u;
                    r.wb_initialized.assign((size_t)g_ww_slabs[slot].num_pages, 0u);
                    if (hsh != MAP_FAILED) {
                        std::memcpy(hsh, sh, (size_t)size);
                        r.ww_hot_shadow = reinterpret_cast<uint8_t*>(hsh);
                        r.ww_hot_shadow_len = aligned_sz;
                        r.ww_hot_ttl.assign((size_t)g_ww_slabs[slot].num_pages, 0u);
                    }
                    *out_app_ptr = sh;
                    g_cl.shadowed_slab_count.fetch_add(1u, std::memory_order_release);
                } else {
                    if (hsh != MAP_FAILED) munmap(hsh, aligned_sz);
                    munmap(sh, aligned_sz);
                }
            }
        }
        if (r.track_mode == SlabTrackMode::MEMCMP && p_hi > p_lo) {
            int slot = ww_register_slab(p_lo, p_hi);
            if (slot >= 0) {
                r.track_mode = SlabTrackMode::WRITEWATCH;
                r.ww_slot = slot;
                r.page_lo = p_lo;
                r.page_hi = p_hi;
                r.head_unaligned = (size_t)(p_lo - raw_lo);
                r.tail_off = (size_t)(p_hi - raw_lo);
                r.tail_unaligned = (size_t)(raw_hi - p_hi);
                const bool ww_hot_en = ww_hot_enabled_default();
                size_t hlen = (size_t)(p_hi - p_lo);
                if (ww_hot_en && hlen > 0u) {
                    void* hsh = mmap(nullptr, hlen, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (hsh != MAP_FAILED) {
                        cl_snapshot_copy(reinterpret_cast<uint8_t*>(hsh), reinterpret_cast<const uint8_t*>(p_lo), hlen, r.is_device_local);
                        r.ww_hot_shadow = reinterpret_cast<uint8_t*>(hsh);
                        r.ww_hot_shadow_len = hlen;
                        r.ww_hot_ttl.assign((size_t)g_ww_slabs[slot].num_pages, 0u);
                    }
                }
            } else {
                static int s_wwf_log = 0;
                if (size >= 1024u * 1024u && s_wwf_log < 10) {
                    s_wwf_log++;
                    fprintf(stderr, "[SmCallLog] WARN: ww_register_slab failed for %.1f MB slab (dl=%d pf=0x%x u=0x%x), fallback TOUCHED_RANGE\n",
                            (double)size / (1024.0 * 1024.0), (int)is_device_local, (unsigned)mem_prop_flags, (unsigned)bound_usage);
                }
                if (g_cl.dirty_mode == DirtyMode::AUTO || g_cl.dirty_mode == DirtyMode::UFFD_WP || g_cl.dirty_mode == DirtyMode::TOUCHED) {
                    r.track_mode = SlabTrackMode::TOUCHED_RANGE;
                    g_cl.touched_slabs_active++;
                    g_cl.touched_slabs_created++;
                }
            }
        }
    }
    if (size >= 4u * 1024u * 1024u && getenv("SMRAST_CALLLOG_DEBUG")) {
        static int s_map_log = 0;
        if (s_map_log < 32) {
            s_map_log++;
            fprintf(stderr, "[SmCallLog] Map %.1f MB mem=%p dl=%d mode=%d ww_slot=%d\n",
                    (double)size / (1024.0 * 1024.0), (void*)mem, (int)is_device_local, (int)r.track_mode, r.ww_slot);
        }
    }

    g_cl.mapped[mem] = r;
}

void sm_calllog_on_unmap_memory(VkDeviceMemory mem) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto it = g_cl.mapped.find(mem);
    if (it != g_cl.mapped.end()) {
        if (g_cl.recording || (!g_cl.snapshot_mode && !g_cl.post_stop_idle)) {
            auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
            if (it->second.track_mode != SlabTrackMode::READBACK_SKIP) scan_single_mapped_locked(mem, it->second, sink, /*is_unmap=*/true);
            if (!g_cl.recording) g_cl.init_dirty = true;
        } else if (it->second.host_ptr && it->second.real_ptr && it->second.host_ptr != it->second.real_ptr) {
            flush_single_shadow_writeback_locked(it->second, /*rearm=*/false);
        }
        const bool was_shadowed = (it->second.host_ptr && it->second.real_ptr &&
                                   it->second.host_ptr != it->second.real_ptr);
        if (it->second.ww_slot >= 0) {
            ww_unregister_slab(it->second.ww_slot);
            it->second.ww_slot = -1;
        }
        ww_release_shadow(it->second, true);
        if (it->second.track_mode == SlabTrackMode::UFFD_WP) {
            uffd_wp_unregister_slab(it->second, true);
        }
        if (was_shadowed && g_cl.shadowed_slab_count.load(std::memory_order_relaxed) > 0u) {
            g_cl.shadowed_slab_count.fetch_sub(1u, std::memory_order_release);
        }
        if (it->second.track_mode == SlabTrackMode::TOUCHED_RANGE && g_cl.touched_slabs_active > 0) {
            g_cl.touched_slabs_active--;
        }
        g_cl.mapped.erase(it);
    }
}

void sm_calllog_on_copy_buf(void* cb_key, VkBuffer src, VkBuffer dst, uint32_t region_cnt, const VkBufferCopy* regions) {
    if (!g_sm_calllog_enabled || !src || !dst || !regions || region_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, SMCL_OP_COPY_BUF);
    append_u64(s, (uint64_t)(uintptr_t)src);
    append_u64(s, (uint64_t)(uintptr_t)dst);
    append_u32(s, region_cnt);
    for (uint32_t i = 0; i < region_cnt; ++i) {
        append_u64(s, regions[i].srcOffset);
        append_u64(s, regions[i].dstOffset);
        append_u64(s, regions[i].size);
    }
}

void sm_calllog_on_copy_buf_to_img(void* cb_key, VkBuffer src, VkImage dst, uint32_t region_cnt, const VkBufferImageCopy* regions) {
    if (!g_sm_calllog_enabled || !src || !dst || !regions || region_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, SMCL_OP_COPY_BUF_TO_IMG);
    append_u64(s, (uint64_t)(uintptr_t)src);
    append_u64(s, (uint64_t)(uintptr_t)dst);
    append_u32(s, region_cnt);
    for (uint32_t i = 0; i < region_cnt; ++i) {
        append_u64(s, regions[i].bufferOffset);
        append_u32(s, regions[i].imageExtent.width);
        append_u32(s, regions[i].imageExtent.height);
        append_u32(s, regions[i].imageSubresource.mipLevel);
    }
}

